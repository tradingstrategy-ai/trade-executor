"""Maanually repair broken states.

- Recover from failed trades

Trade failure modes may include

- Broadcasted but not confirmed

- Broadcasted, confirmed, but not marked as executed

- Executed, failed

Failure trades may be

- Buy e.g. first trade failed: open position -> closed position, allocated capital returned

- Sell e.g. closing trade failed: position stays open, the assets are marked to be available
  for the future sell


"""
import datetime
import logging
from dataclasses import dataclass
from decimal import Decimal
from itertools import chain
from eth_defi.compat import native_datetime_utc_now

from tradeexecutor.state.portfolio import Portfolio
from tradeexecutor.state.position import TradingPosition
from tradeexecutor.state.state import State
from tradeexecutor.state.trade import (
    HYPERCORE_ACCOUNTING_RECONCILIATION_REQUIRED_KEY,
    HYPERCORE_DEPOSIT_CAPITAL_AT_RISK_KEY,
    TradeExecution,
    TradeType,
    TradeStatus,
    TradeFlag,
    has_unresolved_hypercore_accounting,
)

logger = logging.getLogger(__name__)


class RepairAborted(Exception):
    """User chose no"""


class HypercoreDuplicateCloseError(Exception):
    """A Hypercore duplicate group was not safe to close automatically."""


@dataclass(slots=True)
class RepairResult:
    """The report of the repair results.

    Note that repair might not have done anything - every list is empty.
    """

    #: How many frozen positions we encountered
    frozen_positions: list[TradingPosition]

    #: What positions we managed to unfreeze
    unfrozen_positions: list[TradingPosition]

    #: Individual trades that needed repair or were deliberately deferred for
    #: live reconciliation. Deferred HyperCore deposits must not be mistaken
    #: for completed accounting repairs.
    trades_needing_repair: list[TradeExecution]

    #: New trades we made to fix the accounting
    new_trades: list[TradeExecution]


@dataclass(slots=True)
class HypercoreDuplicateCloseCandidate:
    """One safe Hypercore duplicate-clone close candidate."""

    vault_address: str
    vault_name: str
    survivor_position: TradingPosition
    clone_position: TradingPosition
    close_reason: str


@dataclass(slots=True)
class HypercoreProfitabilityRepair:
    """One closed Hypercore position whose reporting data was repaired."""

    position_id: int
    symbol: str
    old_profitability: float
    new_profitability: float
    old_profit_usd: float
    new_profit_usd: float


def repair_hypercore_closed_position_profitability(
    state: State,
    position_ids: set[int] | None = None,
) -> list[HypercoreProfitabilityRepair]:
    """Repair derived profitability data for closed Hypercore vault positions.

    Historical Hypercore partial withdrawals could record the net USDC
    received as the decrease in vault quantity.  Gross vault units and net
    proceeds are different accounting dimensions, so replaying these quantities
    produces a corrupt internal share supply and profitability.

    Successful deposit and withdrawal cash flows remain intact in the affected
    state.  Repair the final closed-position reporting record from those cash
    flows without modifying trades, position quantities, cash, portfolio equity,
    or the original internal-share state.

    Internal-share fields are preserved for post-incident analysis.  They use a
    different accounting model and are not replaced with cash-flow return.

    :param state:
        State to modify in memory.

    :param position_ids:
        Optional explicit subset of closed position ids.

    :return:
        Changed positions with their old and repaired values.  Calling this
        function again on an already repaired state returns an empty list.
    """
    repairs: list[HypercoreProfitabilityRepair] = []
    closed_hypercore_ids = {
        position.position_id
        for position in state.portfolio.closed_positions.values()
        if position.pair.is_hyperliquid_vault()
    }
    if position_ids is not None:
        if unknown_ids := position_ids - closed_hypercore_ids:
            raise ValueError(f"Not closed Hypercore position ids: {sorted(unknown_ids)}")

    for position in state.portfolio.closed_positions.values():
        if position_ids is not None and position.position_id not in position_ids:
            continue
        if not position.pair.is_hyperliquid_vault():
            continue

        position_stats = state.stats.positions.get(position.position_id, [])
        if not position_stats:
            if position_ids is not None:
                raise ValueError(f"Position {position.position_id} has no position statistics")
            continue

        new_profit_usd = position.get_cash_flow_profit_usd()
        new_profitability = position.get_cash_flow_profit_percent()
        latest_stats = position_stats[-1]
        if latest_stats.calculated_at < position.closed_at:
            if position_ids is not None:
                raise ValueError(
                    f"Position {position.position_id} has no close-time position statistics"
                )
            continue
        old_profitability = latest_stats.profitability
        old_profit_usd = latest_stats.profit_usd

        if (
            abs(old_profitability - new_profitability) <= 1e-12
            and abs(old_profit_usd - new_profit_usd) <= 1e-9
        ):
            continue

        latest_stats.profitability = new_profitability
        latest_stats.profit_usd = new_profit_usd

        repairs.append(
            HypercoreProfitabilityRepair(
                position_id=position.position_id,
                symbol=position.pair.get_ticker(),
                old_profitability=old_profitability,
                new_profitability=new_profitability,
                old_profit_usd=old_profit_usd,
                new_profit_usd=new_profit_usd,
            )
        )

    return repairs


def _get_hypercore_vault_address(position: TradingPosition) -> str:
    """Get the canonical vault address for a Hypercore position."""

    return (position.pair.pool_address or position.pair.base.address).lower()


def _get_position_expected_usd_equity(position: TradingPosition) -> Decimal:
    """Get the expected USD equity using the position valuation semantics."""

    value = position.get_value(include_interest=False)
    return Decimal(str(value))


def _is_close_enough(left: Decimal, right: Decimal, tolerance: Decimal = Decimal("0.000001")) -> bool:
    """Check whether two Decimal values are close enough for duplicate repair."""

    return abs(left - right) <= tolerance


def _has_repaired_close_trade(position: TradingPosition) -> bool:
    """Check whether a position has a repaired closing trade in its history."""

    return any(
        trade.is_repaired() and trade.is_sell()
        for trade in position.trades.values()
    )


def _validate_hypercore_duplicate_clone_group(
    positions: list[TradingPosition],
) -> HypercoreDuplicateCloseCandidate:
    """Validate that a duplicate group is safe to close automatically."""

    if len(positions) != 2:
        raise HypercoreDuplicateCloseError(
            f"Expected exactly 2 duplicate positions, got {len(positions)}"
        )

    older_position, newer_position = sorted(positions, key=lambda p: p.position_id)

    base_reasons: list[str] = []
    for position in (older_position, newer_position):
        if position.is_frozen():
            base_reasons.append("group contains frozen positions")
        if position.has_planned_trades():
            base_reasons.append("group contains planned trades")
        if position.is_about_to_close():
            base_reasons.append("group contains positions about to close")
        if position.loan is not None:
            base_reasons.append("group contains loan-backed state")
        if position.is_loan_based():
            base_reasons.append("group contains loan-based positions")

    older_trade = older_position.get_first_trade()
    newer_trade = newer_position.get_first_trade()

    if older_position.pair.pool_address != newer_position.pair.pool_address:
        base_reasons.append("pool addresses differ")
    if older_position.pair.base != newer_position.pair.base:
        base_reasons.append("base assets differ")
    if older_position.pair.quote != newer_position.pair.quote:
        base_reasons.append("quote assets differ")
    if older_trade.reserve_currency != newer_trade.reserve_currency:
        base_reasons.append("reserve currencies differ")

    if older_position.get_quantity(planned=False) != newer_position.get_quantity(planned=False):
        base_reasons.append("current quantities differ")
    if older_position.get_quantity(planned=True) != newer_position.get_quantity(planned=True):
        base_reasons.append("planned quantities differ")
    if older_position.last_token_price != newer_position.last_token_price:
        base_reasons.append("last_token_price differs")
    if older_position.last_reserve_price != newer_position.last_reserve_price:
        base_reasons.append("last_reserve_price differs")
    if not _is_close_enough(
        _get_position_expected_usd_equity(older_position),
        _get_position_expected_usd_equity(newer_position),
    ):
        base_reasons.append("expected USD equity differs")

    if base_reasons:
        raise HypercoreDuplicateCloseError(
            f"Vault {_get_hypercore_vault_address(older_position)} "
            f"positions #{older_position.position_id} and #{newer_position.position_id} "
            f"are not safe to close automatically: {', '.join(dict.fromkeys(base_reasons))}"
        )

    older_has_repaired_close = _has_repaired_close_trade(older_position)
    newer_has_repaired_close = _has_repaired_close_trade(newer_position)

    # Case 1: a later phantom clone opened alongside the older canonical position.
    clone_reasons: list[str] = []
    if len(newer_position.trades) != 1:
        clone_reasons.append("clone candidate does not have exactly one trade")
    else:
        clone_trade = newer_position.get_first_trade()
        clone_flags = clone_trade.flags or set()
        if not clone_trade.is_success():
            clone_reasons.append("clone candidate opening trade is not successful")
        if clone_trade.is_sell():
            clone_reasons.append("clone candidate trade is a sell")
        if clone_trade.is_failed():
            clone_reasons.append("clone candidate trade is failed")
        if clone_trade.is_repair_trade() or clone_trade.trade_type == TradeType.repair:
            clone_reasons.append("clone candidate trade is a repair trade")
        if TradeFlag.ignore_open not in clone_flags:
            clone_reasons.append("clone candidate opening trade lacks ignore_open flag")

    if not newer_position.balance_updates:
        pass
    elif len(newer_position.balance_updates) == 1:
        update = next(iter(newer_position.balance_updates.values()))
        if getattr(update.cause, "value", update.cause) != "vault_flow":
            clone_reasons.append("clone candidate has non-vault-flow balance updates")
    else:
        clone_reasons.append("clone candidate has multiple balance updates")

    if not clone_reasons and not older_has_repaired_close and not newer_has_repaired_close:
        return HypercoreDuplicateCloseCandidate(
            vault_address=_get_hypercore_vault_address(older_position),
            vault_name=older_position.pair.get_vault_name() or older_position.pair.get_ticker(),
            survivor_position=older_position,
            clone_position=newer_position,
            close_reason="later phantom duplicate clone",
        )

    # Case 2: an older stale repaired-close position remained open and a newer reopen became the live position.
    reopen_reasons: list[str] = []
    if not older_has_repaired_close:
        reopen_reasons.append("older position does not contain a repaired close trade")
    if newer_has_repaired_close:
        reopen_reasons.append("newer position unexpectedly contains a repaired close trade")
    if len(newer_position.trades) != 1:
        reopen_reasons.append("newer survivor candidate does not have exactly one trade")
    else:
        reopen_trade = newer_position.get_first_trade()
        if not reopen_trade.is_success():
            reopen_reasons.append("newer survivor candidate opening trade is not successful")
        if reopen_trade.is_sell():
            reopen_reasons.append("newer survivor candidate trade is a sell")
        if reopen_trade.is_failed():
            reopen_reasons.append("newer survivor candidate trade is failed")
        if reopen_trade.is_repair_trade() or reopen_trade.trade_type == TradeType.repair:
            reopen_reasons.append("newer survivor candidate trade is a repair trade")

    if len(newer_position.balance_updates) != 1:
        reopen_reasons.append("newer survivor candidate does not have exactly one balance update")
    else:
        update = next(iter(newer_position.balance_updates.values()))
        if getattr(update.cause, "value", update.cause) != "vault_flow":
            reopen_reasons.append("newer survivor candidate balance update is not vault_flow")

    repaired_close_trade = next(
        (trade for trade in older_position.trades.values() if trade.is_repaired() and trade.is_sell()),
        None,
    )
    if repaired_close_trade is None:
        reopen_reasons.append("older position repaired close trade could not be located")
    else:
        if newer_trade.opened_at is not None and repaired_close_trade.executed_at is not None:
            if newer_trade.opened_at <= repaired_close_trade.executed_at:
                reopen_reasons.append("newer survivor candidate was not opened after the repaired close")

    if not reopen_reasons:
        return HypercoreDuplicateCloseCandidate(
            vault_address=_get_hypercore_vault_address(older_position),
            vault_name=older_position.pair.get_vault_name() or older_position.pair.get_ticker(),
            survivor_position=newer_position,
            clone_position=older_position,
            close_reason="stale repaired-close duplicate after later reopen",
        )

    reasons = clone_reasons or reopen_reasons
    raise HypercoreDuplicateCloseError(
        f"Vault {_get_hypercore_vault_address(older_position)} "
        f"positions #{older_position.position_id} and #{newer_position.position_id} "
        f"are not safe to close automatically: {', '.join(dict.fromkeys(reasons))}"
    )


def find_hypercore_duplicate_close_candidates(
    portfolio: Portfolio,
) -> tuple[list[HypercoreDuplicateCloseCandidate], list[str]]:
    """Find Hypercore duplicate groups that are safe to close as later clones."""

    positions_by_vault: dict[str, list[TradingPosition]] = {}
    for position in portfolio.get_open_and_frozen_positions():
        if not position.pair.is_hyperliquid_vault():
            continue
        positions_by_vault.setdefault(_get_hypercore_vault_address(position), []).append(position)

    candidates: list[HypercoreDuplicateCloseCandidate] = []
    rejected_groups: list[str] = []

    for positions in positions_by_vault.values():
        if len(positions) < 2:
            continue
        try:
            candidates.append(_validate_hypercore_duplicate_clone_group(positions))
        except HypercoreDuplicateCloseError as e:
            rejected_groups.append(str(e))

    return candidates, rejected_groups


def close_hypercore_duplicate_clone(
    portfolio: Portfolio,
    candidate: HypercoreDuplicateCloseCandidate,
    now: datetime.datetime | None = None,
) -> TradeExecution:
    """Close a later Hypercore duplicate clone with a flagged repair trade."""

    now = now or native_datetime_utc_now()
    survivor_position = candidate.survivor_position
    clone_position = candidate.clone_position
    opening_trade = clone_position.get_first_trade()
    note = (
        f"Closed as duplicate Hypercore clone of position #{survivor_position.position_id} "
        f"because {candidate.close_reason} ({now.isoformat()})"
    )

    position, counter_trade, created = portfolio.create_trade(
        strategy_cycle_at=opening_trade.strategy_cycle_at,
        pair=clone_position.pair,
        quantity=Decimal(0),
        assumed_price=opening_trade.planned_price,
        trade_type=TradeType.repair,
        reserve_currency=opening_trade.reserve_currency,
        planned_mid_price=opening_trade.planned_mid_price,
        price_structure=opening_trade.price_structure,
        reserve=None,
        reserve_currency_price=opening_trade.get_reserve_currency_exchange_rate(),
        position=clone_position,
    )
    counter_trade.started_at = now
    assert created is False
    assert position == clone_position

    counter_trade.flags = (counter_trade.flags or set()) | {
        TradeFlag.close,
        TradeFlag.hypercore_duplicate_close,
    }
    counter_trade.mark_success(
        now,
        opening_trade.planned_price,
        Decimal(0),
        Decimal(0),
        0,
        opening_trade.native_token_price,
        force=True,
    )
    assert counter_trade.is_success()

    counter_trade.repaired_trade_id = opening_trade.trade_id
    opening_trade.add_note(
        f"Closed duplicate Hypercore clone at {now.strftime('%Y-%m-%d %H:%M')}, by #{counter_trade.trade_id}"
    )
    counter_trade.add_note(note)
    clone_position.add_notes_message(note)
    survivor_position.add_notes_message(
        f"Kept surviving Hypercore position while closing duplicate clone position "
        f"#{clone_position.position_id} because {candidate.close_reason} ({now.isoformat()})"
    )
    clone_position.other_data["closed_duplicate_survivor_position_id"] = survivor_position.position_id
    clone_position.other_data["hypercore_duplicate_close_reason"] = candidate.close_reason
    # Repair tooling: the duplicate position is being removed on purpose.
    portfolio.close_position(clone_position, now, allow_value_destruction=True)
    logger.info(
        "Closed Hypercore duplicate clone position #%d with repair trade #%d and kept survivor #%d for vault %s at %s",
        clone_position.position_id,
        counter_trade.trade_id,
        survivor_position.position_id,
        candidate.vault_name,
        candidate.vault_address,
    )
    return counter_trade


def make_counter_trade(portfolio: Portfolio, p: TradingPosition, t: TradeExecution) -> TradeExecution:
    """Make a virtual trade that fixes the total balances of a position and unwinds the broken trade."""

    # Note: we do not negate the values of the original trade,
    # because get_quantity() and others will return 0 to repaired spot trades for now.
    # This behavior may change in the future for more complex trades.
    position, counter_trade, created = portfolio.create_trade(
        strategy_cycle_at=t.strategy_cycle_at,
        pair=t.pair,
        quantity=-t.planned_quantity,
        assumed_price=t.planned_price,
        trade_type=TradeType.repair,
        reserve_currency=t.reserve_currency,
        planned_mid_price=t.planned_mid_price,
        price_structure=t.price_structure,
        reserve=None,
        reserve_currency_price=t.get_reserve_currency_exchange_rate(),
        position=p,
    )
    counter_trade.started_at = native_datetime_utc_now()
    assert created is False
    assert position == p

    counter_trade.mark_success(
        native_datetime_utc_now(),
        t.planned_price,
        Decimal(0),
        Decimal(0),
        0,
        t.native_token_price,
        force=True,
    )
    assert counter_trade.is_success()
    assert counter_trade.get_value() == 0
    assert counter_trade.get_position_quantity() == 0
    assert counter_trade.trade_type == TradeType.repair
    return counter_trade


def repair_trade(portfolio: Portfolio, t: TradeExecution) -> TradeExecution:
    """Repair a trade.

    - Make a counter trade for bookkeeping

    - Set the original trade to repaired state (instead of failed state)
    """
    if t.is_exchange_account_transfer():
        raise RepairAborted(
            "External-account transfers require protocol-specific verification before accounting repair",
        )
    if has_unresolved_hypercore_accounting(t):
        raise RepairAborted(
            f"HyperCore trade #{t.trade_id} has capital at risk; reconcile its live custody before changing reserves",
        )
    if _is_unresolved_lighter_pool_buy(t):
        raise RepairAborted(
            f"Lighter pool buy #{t.trade_id} may have moved USDC out of the Safe; it cannot be returned to reserves without checking the Lighter account",
        )

    return _repair_trade_accounting(portfolio, t)


def repair_unmined_exchange_deposit(portfolio: Portfolio, t: TradeExecution, note: str) -> TradeExecution:
    """Repair an exchange-account deposit proven never to have left the Safe.

    :py:func:`repair_trade` refuses exchange-account transfers, because a failed or
    silent transaction does not prove where the funds are. The caller must hold
    that proof: see :py:func:`tradeexecutor.ethereum.lighter.transfer_verification.recover_unmined_lighter_deposits`.

    :param portfolio:
        Portfolio holding the trade.
    :param t:
        Broadcast deposit whose capital is still allocated to it.
    :param note:
        Evidence for the repair, saved on the trade.
    :return:
        The counter-trade.
    """
    assert t.is_external_account_transfer() and t.is_buy(), f"Not an exchange-account deposit: {t}"
    assert t.get_status() == TradeStatus.broadcasted, f"Expected a broadcast trade: {t}"
    counter_trade = _repair_trade_accounting(portfolio, t)
    t.add_note(note)
    return counter_trade


def preflight_rejected_hypercore_deposit_repair(
    state: State,
    trade: TradeExecution,
    *,
    consume_slot: bool,
) -> tuple[TradingPosition, datetime.datetime | None]:
    """Check that a deposit can be repaired before moving any return funds."""
    assert trade.is_buy() and trade.pair.is_hyperliquid_vault(), f"Not a HyperCore vault deposit: {trade}"
    assert trade.get_status() in (TradeStatus.success, TradeStatus.failed), f"Expected a booked or failed deposit: {trade}"
    # These deposits refunded or charged part of their reserve elsewhere, or
    # return capital to a bridge position, so crediting the planned reserve
    # would book the wrong amount.
    assert trade.bridge_currency_allocated is None, "bridge-funded deposit"
    assert "hypercore_capped_deposit_raw" not in trade.other_data, "capped deposit"
    assert not trade.other_data.get("hypercore_activation_cost_raw"), "deposit with activation cost"
    slot = state.pending_data_availability_slot if consume_slot else None
    if slot is not None and trade.opened_at == slot:
        unfinished = [
            t.trade_id for t in state.portfolio.get_all_trades()
            if t.opened_at == slot
            and t.get_status() not in (TradeStatus.success, TradeStatus.failed, TradeStatus.repaired, TradeStatus.expired)
        ]
        assert not unfinished, f"Run repair first: decision slot {slot} has unfinished trades {unfinished}"
    else:
        slot = None

    position = state.portfolio.get_position_by_id(trade.position_id)
    if position.is_frozen() and any(
        other is not trade
        and not other.is_success()
        and other.get_status() != TradeStatus.expired
        and (consume_slot or not _is_unfunded_planned_trade(other))
        for other in position.trades.values()
    ):
        raise RepairAborted("Reconcile other unfinished trades before unfreezing the rejected deposit position")
    return position, slot


def repair_rejected_hypercore_deposit(
    state: State,
    trade: TradeExecution,
    note: str,
    *,
    net_return: Decimal | None = None,
    consume_slot: bool = True,
) -> TradeExecution:
    """Reverse a HyperCore vault deposit that HyperCore rejected after its receipt.

    Hyper-AI trade #1931 was booked as an opening fill although its USDC
    remained in perp. Trade #1936 failed on a top-up and its position still
    owned shares from earlier buys. Both need the same accounting correction:
    give the rejected trade zero executed quantity and link it to a repair
    trade, preserving the position's earlier fills. The incident transactions
    and affected executor versions are in
    `PR #1740 <https://github.com/tradingstrategy-ai/trade-executor/pull/1740>`_.

    The caller establishes custody before calling this state-only helper.
    :py:meth:`tradeexecutor.ethereum.vault.hypercore_routing.HypercoreVaultRouting.recover_failed_trade`
    verifies the Safe receipt and passes the net reserve credit. This excludes
    bridge fees and USDC left in spot. In the legacy manual procedure the
    operator proves the rejection and perp balance, credits the planned reserve
    here, then sweeps and reconciles the Safe with ``correct-accounts``. See
    the strategies runbook ``docs/runbooks/hypercore-rejected-deposit-recovery.md``.

    Slot ownership depends on who completes recovery. After a halt the operator
    first resolves unsent siblings and consumes the slot here to prevent a
    replay. During live recovery the running cycle still owns those siblings
    and completes its slot after the batch.

    :param state:
        State holding the trade. Modified in place; the caller saves it.
    :param trade:
        Rejected deposit: a reserve-funded HyperCore vault buy, booked or failed.
    :param note:
        Evidence for the repair, saved on the trade, such as the HyperCore
        execution hash.
    :param net_return:
        Verified USDC received by the Safe, plus any planned rounding that
        never left it. The manual repair defaults to crediting planned reserve.
    :param consume_slot:
        Consume the slot during operator repair. Live recovery leaves the slot
        to the running decision cycle.
    :return:
        The counter-trade.
    :raise AssertionError:
        The trade is not a supported deposit, or a trade of its decision slot
        is still unfinished and ``repair`` must run first. State is unchanged.
    """
    position, slot = preflight_rejected_hypercore_deposit_repair(state, trade, consume_slot=consume_slot)
    if trade.other_data.get("hypercore_rejected_deposit_return") and net_return is None:
        raise RepairAborted("Verify the Safe return and supply its net reserve credit")
    if net_return is not None and not 0 < net_return <= trade.get_planned_reserve():
        raise ValueError("Verified reserve credit exceeds the rejected deposit allocation")

    # The framework records the opposing TradeExecution and adjusts reserves
    # together. A separate cash adjustment here would credit the return twice.
    portfolio = state.portfolio
    counter_trade = _repair_trade_accounting(portfolio, trade, reserve_credit=net_return)
    if net_return is not None:
        counter_trade.add_note(f"Credited {net_return} {trade.reserve_currency.token_symbol} back to reserves. {note}")
    trade.reserve_currency_allocated = Decimal(0)
    for key in (HYPERCORE_DEPOSIT_CAPITAL_AT_RISK_KEY, HYPERCORE_ACCOUNTING_RECONCILIATION_REQUIRED_KEY, "retain_reserve_allocation_on_failure"):
        trade.other_data.pop(key, None)
    trade.add_note(note)

    if position.position_id in portfolio.frozen_positions:
        # Preflight already ruled out active siblings for a stopped cycle.
        # Expired plans have never held funds in either recovery mode.
        unfreeze_position(portfolio, position, allow_unfunded_plans=True)
    if (
        position.position_id in portfolio.open_positions and position.get_quantity() == 0
        and (consume_slot or not any(_is_unfunded_planned_trade(t) for t in position.trades.values()))
    ):
        portfolio.close_position(position, native_datetime_utc_now())

    if slot is not None:
        state.last_cycle_at = slot
        state.pending_data_availability_slot = None
        state.cycle += 1
        trade.add_note(f"Partially executed HyperCore decision slot {slot} consumed; do not replay its other trades")
    return counter_trade


def _is_unresolved_lighter_pool_buy(trade: TradeExecution) -> bool:
    """May an unfinished Lighter pool buy have moved its USDC to Lighter?"""
    return (
        trade.pair.is_lighter_pool()
        and trade.is_buy()
        and trade.get_status() not in (TradeStatus.success, TradeStatus.repaired)
        # The signed deposit is saved with a pending trade before the marker is set.
        and (trade.get_status() == TradeStatus.vault_settlement_pending or bool(trade.other_data.get("retain_reserve_allocation_on_failure")))
    )


def repair_rejected_lighter_pool_mint(state: State, trade: TradeExecution, note: str) -> TradeExecution:
    """Undo a Lighter pool buy whose USDC reached Lighter but bought no shares.

    The USDC stays on Lighter, so nothing is credited to the reserves or to the
    bridge position that funded the buy: their capital left the Safe, and the
    caller counts it as idle collateral instead.

    The caller proves custody first, see
    :py:func:`tradeexecutor.ethereum.lighter.lighter_pool_routing.resolve_refused_lighter_pool_mint`.

    :param state:
        State holding the trade. Modified in place; the caller saves it.
    :param trade:
        Pool buy that is pending settlement, or failed with its funding retained.
    :param note:
        Evidence for the repair, saved on the trade.
    :return:
        The counter-trade.
    :raise RepairAborted:
        The position is frozen and another of its trades is unresolved.
    """
    assert trade.pair.is_lighter_pool() and trade.is_buy(), f"Not a Lighter pool buy: {trade}"
    assert trade.get_status() in (TradeStatus.vault_settlement_pending, TradeStatus.failed), f"Expected a pending or failed buy: {trade}"
    portfolio = state.portfolio
    position = portfolio.get_position_by_id(trade.position_id)
    if position.is_frozen() and any(
        other is not trade
        and not other.is_success()
        and other.get_status() != TradeStatus.expired
        and not _is_unfunded_planned_trade(other)
        for other in position.trades.values()
    ):
        raise RepairAborted("Reconcile other unfinished trades before unfreezing the refused pool buy's position")

    counter_trade = _repair_trade_accounting(portfolio, trade, reserve_credit=Decimal(0))
    if trade.bridge_currency_allocated is not None:
        trade.bridge_currency_allocated = Decimal(0)
    if trade.reserve_currency_allocated is not None:
        trade.reserve_currency_allocated = Decimal(0)
    trade.vault_settlement_pending_at = None
    trade.other_data.pop("retain_reserve_allocation_on_failure", None)
    trade.add_note(note)

    now = native_datetime_utc_now()
    if position.get_quantity() == 0:
        # A later buy of the same pool in this batch would otherwise execute
        # against the position closed below. The next cycle plans it again.
        for other in position.trades.values():
            if _is_unfunded_planned_trade(other):
                other.mark_expired(now)
    if position.position_id in portfolio.frozen_positions:
        unfreeze_position(portfolio, position, allow_unfunded_plans=True)
    if position.position_id in portfolio.open_positions and position.get_quantity() == 0:
        portfolio.close_position(position, now)
    return counter_trade


def _repair_trade_accounting(
    portfolio: Portfolio,
    t: TradeExecution,
    *,
    reserve_credit: Decimal | None = None,
) -> TradeExecution:
    """Make the counter-trade of a trade that moved nothing, and return its capital.

    :param portfolio:
        Portfolio holding the trade.
    :param t:
        Trade to repair.
    :return:
        The counter-trade.
    """
    p = portfolio.get_position_by_id(t.position_id)

    c = make_counter_trade(portfolio, p, t)
    now = native_datetime_utc_now()
    t.repaired_at = t.executed_at = native_datetime_utc_now()
    t.executed_quantity = 0
    t.executed_reserve = 0
    assert c.trade_id
    c.repaired_trade_id = t.trade_id
    t.add_note(f"Repaired at {now.strftime('%Y-%m-%d %H:%M')}, by #{c.trade_id}")
    c.add_note(f"Repairing trade #{c.repaired_trade_id}")
    assert t.get_status() == TradeStatus.repaired
    assert t.get_value() == 0
    assert t.get_position_quantity() == 0
    assert t.planned_quantity != 0

    # Unwind capital allocation
    if t.is_buy():
        if not t.is_credit_supply():
            # only need to adjust reserve for spot trades
            portfolio.adjust_reserves(
                t.reserve_currency,
                t.planned_reserve if reserve_credit is None else reserve_credit,
                f"Repairing position {p}",
            )
        t.planned_reserve = 0

    return c


def repair_tx_missing(portfolio: Portfolio, t: TradeExecution) -> TradeExecution:
    """Repair a trade which failed to generate new transactions..

    - Make a counter trade for bookkeeping

    - Set the original trade to repaired state (instead of planned state)
    """
    p = portfolio.get_position_by_id(t.position_id)

    c = make_counter_trade(portfolio, p, t)
    now = native_datetime_utc_now()
    t.repaired_at = t.executed_at = native_datetime_utc_now()
    t.executed_quantity = 0
    t.executed_reserve = 0
    assert c.trade_id
    c.repaired_trade_id = t.trade_id
    t.add_note(f"Repaired at {now.strftime('%Y-%m-%d %H:%M')}, by #{c.trade_id}")
    c.add_note(f"Repairing trade #{c.repaired_trade_id}")
    assert t.get_status() == TradeStatus.repaired
    assert t.get_value() == 0
    assert t.get_position_quantity() == 0
    assert t.planned_quantity != 0
    return c


def close_position_with_empty_trade(portfolio: Portfolio, p: TradingPosition) -> TradeExecution:
    """Make a trade that closes the position.

    - Closes an open position that has lost it tokens,
      in accounting correction

    - This trade has size of 0 and pricing data from the opening trade

    - :py:attr:`TradeExecution.repaired_trade_id` is set for this trade to be the opening trade

    - We assume closed positions must have at least 2 trades,
      so this function will generate the final trade and now
      the position has at least opening trade + this trade
      (TODO: This assumption should be changed)

    """

    assert p.pair.is_spot() or p.pair.is_credit_supply() or p.pair.is_vault() or p.pair.is_cctp_bridge(), f"Only spot / vault / credit / cctp_bridge position supported for now"

    # TODO: Cannot honour this in some cases?
    # assert len(p.trades) == 1, f"Can only fix one failed trade, got: {p}:\n{p.trades}"

    opening_trade = p.get_first_trade()

    assert opening_trade.is_success(), f"Cannot make a repairing trade, because opening trade {opening_trade} was not success"

    # We copy any price structure from opening trade, though it should be meaningfull
    position, counter_trade, created = portfolio.create_trade(
        strategy_cycle_at=opening_trade.strategy_cycle_at,
        pair=p.pair,
        quantity=Decimal(0),
        assumed_price=opening_trade.planned_price,
        trade_type=TradeType.repair,
        reserve_currency=opening_trade.reserve_currency,
        planned_mid_price=opening_trade.planned_mid_price,
        price_structure=opening_trade.price_structure,
        reserve=None,
        reserve_currency_price=opening_trade.get_reserve_currency_exchange_rate(),
        position=p,
    )
    counter_trade.started_at = native_datetime_utc_now()
    assert created is False
    assert position == p

    counter_trade.mark_success(
        native_datetime_utc_now(),
        opening_trade.planned_price,
        Decimal(0),
        Decimal(0),
        0,
        opening_trade.native_token_price,
        force=True,
    )
    assert counter_trade.is_success()
    assert counter_trade.get_value() == 0
    assert counter_trade.get_position_quantity() == 0
    assert counter_trade.trade_type == TradeType.repair

    c = counter_trade

    now = native_datetime_utc_now()

    assert c.trade_id
    c.repaired_trade_id = opening_trade.trade_id
    opening_trade.add_note(f"Repaired at {now.strftime('%Y-%m-%d %H:%M')}, by #{c.trade_id}")
    c.add_note(f"Repairing to close the position, full position size gone missing")

    # Repair tooling: the whole position size has gone missing onchain, and the repair
    # trade above books the loss.
    portfolio.close_position(position, native_datetime_utc_now(), allow_value_destruction=True)

    # The position is now cleared
    assert p.is_closed()
    assert not p.can_be_closed()
    assert p.position_id in portfolio.closed_positions

    return c


def close_hypercore_dust_positions(
    portfolio: Portfolio,
    now: datetime.datetime | None = None,
) -> list[TradeExecution]:
    """Close Hypercore vault dust positions with repair trades.

    Hypercore full withdrawals intentionally leave a small residual balance
    because the protocol rejects exact full redemptions when vault NAV drifts
    between quote and execution.  These dust leftovers should not stay open in
    the state because later cycles may try to trade around them as if they were
    still meaningful live positions.

    1. Scan open and frozen positions for Hypercore vault entries.
    2. Skip positions with no successful trade or any unfinished trade.
    3. Identify positions that are already within the close epsilon.
    4. Close each dust position locally with a zero-quantity repair trade.

    :return:
        Repair trades created for the auto-closed dust positions.
    """

    now = now or native_datetime_utc_now()
    created_trades: list[TradeExecution] = []

    positions = list(chain(
        portfolio.open_positions.values(),
        portfolio.frozen_positions.values(),
    ))

    for position in positions:
        if not position.pair.is_hyperliquid_vault():
            continue

        if not position.can_be_closed():
            continue

        # Hyper AI position #510 had only planned opening trade #1602 after a
        # previous sequential batch aborted. Its zero quantity was unfinished
        # state, not post-withdrawal dust, and repairing it caused the 2026-08-23
        # scheduler crash. Check this only after identifying a dust-sized
        # position so healthy positions with queued trades do not emit warnings.
        has_successful_trade = position.has_executed_trades()
        has_unfinished_trade = (
            position.has_planned_trades() or position.has_unexecuted_trades()
        )
        if not has_successful_trade or has_unfinished_trade:
            logger.warning(
                "Skipping Hypercore dust cleanup for unfinished position %s: "
                "successful trade=%s, unfinished trade=%s",
                position,
                has_successful_trade,
                has_unfinished_trade,
            )
            continue

        if position.is_frozen():
            del portfolio.frozen_positions[position.position_id]
            portfolio.open_positions[position.position_id] = position
            position.unfrozen_at = now

        residual_value = position.get_value(include_interest=False)
        position.other_data["hypercore_accepted_residual_writeoff_usd"] = str(
            residual_value
        )
        position.other_data["hypercore_accepted_residual_writeoff_at"] = now.isoformat()
        position.other_data["hypercore_accepted_residual_writeoff_reason"] = (
            "local_hypercore_dust_cleanup"
        )
        trade = close_position_with_empty_trade(portfolio, position)
        position.add_notes_message(
            "Auto-closed locally marked Hypercore dust position after the safety-margin "
            f"redemption left a {residual_value:.6f} USD residual "
            f"({now.isoformat()})"
        )
        logger.info(
            "Auto-closed Hypercore dust position %s with repair trade %s",
            position,
            trade,
        )
        created_trades.append(trade)

    return created_trades


def find_trades_to_be_repaired(state: State) -> list[TradeExecution]:
    trades_to_be_repaired = []
    # Closed trades do not need attention
    for p in chain(state.portfolio.open_positions.values(), state.portfolio.frozen_positions.values()):
        t: TradeExecution
        for t in p.trades.values():
            if t.is_repair_needed():
                logger.info("Found a trade needing repair: %s", t)
                if t.is_short():
                    logger.error("Failed short trade can't be repaired using this command yet")
                else:  
                    trades_to_be_repaired.append(t)

    return trades_to_be_repaired


def reconfirm_trade(reconfirming_needed_trades: list[TradeExecution]):

    raise NotImplementedError("Unfinished")

    for t in reconfirming_needed_trades:
        assert t.get_status() == TradeStatus.broadcasted

        receipt_data = wait_trades_to_complete(
            self.web3,
            [t],
            max_timeout=self.confirmation_timeout,
            confirmation_block_count=self.confirmation_block_count,
        )

        assert len(receipt_data) > 0, f"Got bad receipts: {receipt_data}"

        tx_data = {tx.tx_hash: (t, tx) for tx in t.blockchain_transactions}

        self.resolve_trades(
            datetime.datetime.now(),
            state,
            tx_data,
            receipt_data,
            stop_on_execution_failure=True)

        t.repaired_at = native_datetime_utc_now()
        t.add_note(f"Failed broadcast repaired at {t.repaired_at}")

        repaired.append(t)


def _is_unfunded_planned_trade(trade: TradeExecution) -> bool:
    """An untouched plan has neither allocated funds nor prepared transactions."""
    return (
        trade.get_status() == TradeStatus.planned
        and not trade.blockchain_transactions
        and not trade.reserve_currency_allocated
        and not trade.bridge_currency_allocated
    )


def unfreeze_position(
    portfolio: Portfolio,
    position: TradingPosition,
    *,
    allow_unfunded_plans: bool = False,
) -> bool:
    """Attempt to unfreeze positions.

    - All failed trades on a position must be cleared

    :return:
        if we managed to unfreeze the position
    """

    # Double check trade status look good and we have no longer failed trades
    trades = list(position.trades.values())
    assert all(
        t.is_success() or (allow_unfunded_plans and (t.get_status() == TradeStatus.expired or _is_unfunded_planned_trade(t)))
        for t in trades
    ), (
        f"Position has unsettled trades: {trades}"
    )
    assert all([not t.is_failed() for t in trades]), f"Some trades were still failed: {trades}"
    assert any([t.is_repaired() for t in trades])

    # Based on if the last failing trade was open or close,
    # the position should ended up in open or closed
    total_equity = position.get_quantity_old()
    if total_equity > 0 or (allow_unfunded_plans and any(_is_unfunded_planned_trade(t) for t in trades)):
        portfolio.open_positions[position.position_id] = position
    elif total_equity == 0:
        assert position.can_be_closed()
        portfolio.closed_positions[position.position_id] = position
        position.closed_at = native_datetime_utc_now()
    else:
        raise RuntimeError("Not gonna happen")

    position.unfrozen_at = native_datetime_utc_now()
    del portfolio.frozen_positions[position.position_id]

    if position.notes is None:
        position.notes = ""

    position.add_notes_message(f"Unfrozen at {native_datetime_utc_now()}")

    return True


def repair_trades(
        state: State,
        attempt_repair=True,
        interactive=True) -> RepairResult:
    """Repair trade.

    - Find frozen positions and trades in them

    - Mark trades invalidated

    - Make the necessary counter trades to fix the total balances

    - Does not actually broadcast any transactions - only fixes the internal accounting

    :param attempt_repair:
        If not set, only list broken trades and frozen positions.

        Do not attempt to repair them.

    :param interactive:
        Command line interactive user experience.

        Allows press `n` for abort.

    :raise RepairAborted:
        User chose no
    """

    logger.info("Repairing trades")

    frozen_positions = list(state.portfolio.frozen_positions.values())

    logger.info("Strategy has %d frozen positions", len(frozen_positions))

    trades_to_be_repaired = find_trades_to_be_repaired(state)

    logger.info("Found %d trades to be repaired", len(trades_to_be_repaired))

    if len(trades_to_be_repaired) == 0 or not attempt_repair:
        return RepairResult(
            frozen_positions,
            [],
            trades_to_be_repaired,
            [],
        )

    at_risk_hypercore_trades = [
        trade
        for trade in trades_to_be_repaired
        if has_unresolved_hypercore_accounting(trade)
    ]
    unresolved_pool_buys = [trade for trade in trades_to_be_repaired if _is_unresolved_lighter_pool_buy(trade)]
    protected_position_ids = {trade.position_id for trade in at_risk_hypercore_trades + unresolved_pool_buys}
    repairable_trades = [
        trade
        for trade in trades_to_be_repaired
        if trade.position_id not in protected_position_ids
    ]
    if at_risk_hypercore_trades:
        trade_ids = ", ".join(str(trade.trade_id) for trade in at_risk_hypercore_trades)
        # ``repair_trade()`` would otherwise make a counter trade and assume
        # the failed action moved no assets without querying HyperCore. Never
        # infer a location from a failed status or a successful EVM wrapper
        # receipt: trade #1486 proved that either can coexist with USDC in
        # HyperCore.
        #
        # Do not abort the entire repair command, however.  Production also had
        # an unrelated planned no-transaction trade which blocked
        # correct-accounts' coherence check.  Deferring the protected trade
        # lets repair clear that independent blocker, after which
        # correct-accounts --dry-run can safely inspect and plan the live
        # HyperCore recovery.  The affected position remains frozen below.
        logger.error(
            "Deferring state repair for HyperCore trade(s) %s: funds may be in "
            "the Safe, HyperCore escrow, spot, perp, or vault. Their positions remain frozen; "
            "run correct-accounts --dry-run and reconcile the live destination before "
            "changing their accounting.",
            trade_ids,
        )
    if unresolved_pool_buys:
        logger.error(
            "Deferring state repair for Lighter pool buy(s) %s: their USDC may have left the Safe. "
            "Their positions remain frozen until the Lighter account is reconciled.",
            [trade.trade_id for trade in unresolved_pool_buys],
        )
    if protected_position_ids and not repairable_trades:
        # Do not reach the unfreeze loop when every repair candidate is
        # protected. In interactive mode there is no safe mutation for the
        # operator to confirm, and silently unfreezing another position
        # would make ``repair`` stateful despite showing no prompt.
        return RepairResult(
            frozen_positions,
            [],
            trades_to_be_repaired,
            [],
        )

    if interactive:

        for t in repairable_trades:
            print("Needs repair:", t)

        if repairable_trades:
            confirmation = input("Attempt to repair [y/n]").lower()
            if confirmation != "y":
                raise RepairAborted()

    new_trades = []
    for t in repairable_trades:
        new_trades.append(repair_trade(state.portfolio, t))

    unfrozen_positions = []
    for p in frozen_positions:
        if p.position_id in protected_position_ids:
            logger.warning(
                "Leaving position %s frozen because its HyperCore trade or Lighter pool buy still needs live reconciliation",
                p,
            )
            continue
        if unfreeze_position(state.portfolio, p):
            unfrozen_positions.append(p)
            logger.info("Position unfrozen: %s", p)

    for t in new_trades:
        logger.info("Correction trade made: %s", t)

    return RepairResult(
        frozen_positions,
        unfrozen_positions,
        trades_to_be_repaired,
        new_trades,
    )


def repair_tx_not_generated(state: State, interactive=True):
    """Repair planned/started trades that did not generate transactions.

    - Reasons include

    - Currently only manually callable from console

    - Creates accounting counter-trades for planned/started trades with an
      empty transaction list

    - Ignores terminal trades such as expired triggers.  An expired trade is
      deliberately a planned trade without a transaction, so treating every
      empty transaction list as broken makes ``repair`` abort on valid history.
      This happened during the HyperAI #1486 recovery incident and prevented
      repair from clearing a different genuinely unexecuted trade.

    Example exception:

    .. code-block:: text

          File "/usr/src/trade-executor/tradeexecutor/ethereum/routing_model.py", line 395, in trade
            return self.make_direct_trade(
          File "/usr/src/trade-executor/tradeexecutor/ethereum/uniswap_v3/uniswap_v3_routing.py", line 257, in make_direct_trade
            return super().make_direct_trade(
          File "/usr/src/trade-executor/tradeexecutor/ethereum/routing_model.py", line 112, in make_direct_trade
            adjusted_reserve_amount = routing_state.adjust_spend(
          File "/usr/src/trade-executor/tradeexecutor/ethereum/routing_state.py", line 283, in adjust_spend
            raise OutOfBalance(
        tradeexecutor.ethereum.routing_state.OutOfBalance: Not enough tokens for <USDC at 0x2791bca1f2de4661ed88a30c99a7a9449aa84174> to perform the trade. Required: 3032399763, on-chain balance for 0x375A8Cd0A654E0eCa46F81c1E5eA5200CC6A737C is 87731979.

    :param interactive:
        Use console interactive prompts to ask the user to confirm the repair

    :return:
        Repair trades generated.

    :raise RepairAborted:
        Interactive operation was aborted by the user
    """

    tx_missing_trades = set()
    portfolio = state.portfolio

    for t in portfolio.get_all_trades():

        # Exchange-account transfers have dedicated receipt-only recovery.
        if t.is_exchange_account_transfer_pending():
            continue

        if t.repaired_trade_id:
            # This is an accounting repair for some other trade
            continue

        if t.get_status() == TradeStatus.repaired:
            # Already repaired
            continue

        if t.get_status() == TradeStatus.success:
            # Already repaired
            continue

        if has_unresolved_hypercore_accounting(t):
            logger.warning("Deferring no-transaction repair for at-risk HyperCore trade #%s", t.trade_id)
            continue

        if not t.blockchain_transactions and t.get_status() in (TradeStatus.planned, TradeStatus.started):
            tx_missing_trades.add(t)
        elif not t.blockchain_transactions:
            # ``expired`` is the important normal case: mark_expired() can
            # only be called for a planned trade, before it has any on-chain
            # work. Other non-repairable states are also left for their
            # dedicated recovery paths instead of making an unsafe counter
            # trade merely to satisfy this legacy command.
            logger.info(
                "Ignoring no-transaction trade %s with non-repairable status %s",
                t.trade_id,
                t.get_status().value,
            )

    if not tx_missing_trades:
        if interactive:
            print("No trades with missing blockchain transactions detected")
        return []

    if interactive:

        print("Trade missing TX report")
        print("-" * 80)

        print("Trade to repair:")
        for t in tx_missing_trades:
            print(t)

        confirm = input("Confirm repair with counter trades [y/n]? ")
        if confirm.lower() != "y":
            raise RepairAborted()
    else:
        print("Auto-approve is active, repairing trades")

    repair_trades_generated = [repair_tx_missing(portfolio, t) for t in tx_missing_trades]
    
    print("Counter-trades:")
    for t in repair_trades_generated:
        position = portfolio.get_position_by_id(t.position_id)
        print("Position ", position)
        print("Trade that was repaired ", portfolio.get_trade_by_id(t.repaired_trade_id))
        print("Repair trade ", t)
        print("-")

    if interactive:
        confirm = input("Looks fixed [y/n]? ")
        if confirm.lower() != "y":
            raise RepairAborted()

    return repair_trades_generated


def repair_zero_quantity(state: State, interactive: bool = True) -> list[TradeExecution]:
    """Close empty positions after their never-broadcast opening trades are repaired.

    A zero quantity is not evidence that a HyperCore deposit never moved cash:
    its capital can already be in perp even when the vault position is empty.

    :param state: Portfolio to inspect and modify.
    :param interactive: Ask for confirmation before closing eligible positions.
    :return: Synthetic closing trades for positions with successful openings.
    """
    zero_quantity_positions = [
        p for p in state.portfolio.get_open_positions()
        if p.get_quantity() == 0
        # Async vaults can have zero quantity until settlement completes.
        and not any(t.get_status() == TradeStatus.vault_settlement_pending for t in p.trades.values())
        and not any(
            has_unresolved_hypercore_accounting(t)
            or (t.blockchain_transactions and t.get_status() in (TradeStatus.started, TradeStatus.broadcasted))
            for t in p.trades.values()
        )
    ]
    if not zero_quantity_positions:
        print("No zero quantity positions found")
        return []

    print("Positions with zero quantity that need to be fixed")
    for p in zero_quantity_positions:
        print("   ", p)

    if interactive:
        confirm = input("Fix [y/n]? ")
        if confirm.lower() != "y":
            raise RepairAborted()

    portfolio = state.portfolio
    repair_trades_generated = []
    for p in zero_quantity_positions:
        if p.can_be_closed():
            if p.get_first_trade().is_success():
                t = close_position_with_empty_trade(portfolio, p)
                repair_trades_generated.append(t)
                logger.info("Position %s closed with a trade %s", p, t)
            elif any(t.get_status() == TradeStatus.repaired for t in p.trades.values()) and all(
                t.get_status() in (TradeStatus.repaired, TradeStatus.success, TradeStatus.expired)
                for t in p.trades.values()
            ):
                p.add_notes_message("Closed after repairing a never-broadcast opening trade")
                portfolio.close_position(p, native_datetime_utc_now())
                logger.info("Closed never-filled position %s without inventing a successful opening trade", p)

    return repair_trades_generated
