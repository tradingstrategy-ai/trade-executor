"""Cross-chain CCTP bridge trade injection planner.

Analyses alpha model rebalance trades and injects the necessary
CCTP bridge transfers to move capital between chains via the
primary chain hub.

Hub-and-spoke topology: all capital routes through the primary chain.

- Satellite sells produce excess capital that must be bridged back
  to the primary chain.
- Satellite buys require capital to be bridged out from the primary
  chain.

The planner computes *net* flows per satellite chain to avoid
unnecessary round-trips when sells and buys partially cancel out.
"""

import datetime
import logging
from dataclasses import dataclass, field
from collections import defaultdict
from decimal import Decimal

from eth_defi.hyperliquid.constants import HYPERCORE_BRIDGE_FEE_MARGIN

from tradeexecutor.state.identifier import (
    AssetIdentifier,
    TradingPairIdentifier,
    TradingPairKind,
)
from tradeexecutor.state.portfolio import NotEnoughMoney
from tradeexecutor.backtest.vault_fees import calculate_vault_fees, vault_exit_rate
from tradeexecutor.state.state import State
from tradeexecutor.state.trade import CCTP_BRIDGE_ORDER_BUMP, TradeExecution, TradeFlag, TradeType
from tradeexecutor.state.types import USDollarAmount
from tradeexecutor.strategy.dust import HYPERCORE_ACCEPTED_RESIDUAL_USD, get_dust_epsilon_for_pair, get_hypercore_full_close_remainder
from tradeexecutor.utils.accuracy import sum_decimal

logger = logging.getLogger(__name__)


@dataclass
class ChainLiquidity:
    """CCTP liquidity planning ledger for one satellite chain.

    All non-async satellite sells sort before CCTP bridge-backs (spot sells at
    -40M, bridge-backs at -30M), so every same-cycle sell proceed is available to
    bridge back. The ledger therefore tracks a single satellite-side available
    balance (idle bridge capital + same-cycle sells) rather than an early/late
    sell split. The classification loop enforces that invariant via
    ``_trade_releases_before_bridge_back``: a satellite sell that does not release
    cash before bridge-backs is skipped, not counted here.
    """

    net_flow: Decimal = Decimal(0)
    satellite_buys: Decimal = Decimal(0)
    satellite_sells_before_buy: Decimal = Decimal(0)
    available_bridge_capital: Decimal = Decimal(0)
    free_idle_bridge_capital: Decimal = Decimal(0)
    bridge_back_amount: Decimal = Decimal(0)

    #: Per-reason breakdown of ``bridge_back_amount``, keyed by planning reason
    #: (``net_sell`` / ``primary_shortfall`` / ``idle_sweep``). A single chain's
    #: bridge-back can combine several reasons; this records how much each
    #: contributed so the injected trade can expose it for diagnostics.
    bridge_back_reasons: dict[str, Decimal] = field(default_factory=dict)

    @property
    def available_before_buy(self) -> Decimal:
        """Satellite-side cash available this cycle: idle bridge capital plus all
        same-cycle satellite sells (which release before bridge-backs)."""
        return self.available_bridge_capital + self.satellite_sells_before_buy

    @property
    def satellite_bridge_shortfall(self) -> Decimal:
        """How much satellite buy demand still needs a bridge-out."""
        return max(self.satellite_buys - self.available_before_buy, Decimal(0))

    def prepare(self, available_bridge_capital: Decimal) -> None:
        """Initialise free bridge-back capital after reserving buy funding.

        Withhold only the capital still needed to fund same-cycle satellite buys;
        the rest is free to bridge back to the primary hub.
        """
        self.available_bridge_capital = available_bridge_capital
        self.free_idle_bridge_capital = max(
            self.available_before_buy - self.satellite_buys,
            Decimal(0),
        )

    def reserve_bridge_back(self, amount: Decimal, reason: str = "net_sell") -> None:
        """Reserve free idle satellite capital for a CCTP bridge-back.

        :param reason:
            Planning-reason bucket this reservation belongs to
            (``net_sell`` / ``primary_shortfall`` / ``idle_sweep``). Accumulated
            into :py:attr:`bridge_back_reasons` so the emitted bridge trade can
            expose a per-reason breakdown for diagnostics.
        """
        self.bridge_back_amount += amount
        self.free_idle_bridge_capital -= amount
        self.bridge_back_reasons[reason] = self.bridge_back_reasons.get(reason, Decimal(0)) + amount


def _bridge_pairs_by_destination(
    pairs: list[TradingPairIdentifier],
) -> dict[int, TradingPairIdentifier]:
    """Map destination chain id to its CCTP bridge pair."""
    return {
        pair.get_destination_chain_id(): pair
        for pair in pairs
        if pair.kind == TradingPairKind.cctp_bridge
    }


def _find_bridge_pair(
    pairs: list[TradingPairIdentifier],
    destination_chain_id: int,
) -> TradingPairIdentifier | None:
    """Find the CCTP bridge pair for a satellite destination chain."""
    return _bridge_pairs_by_destination(pairs).get(destination_chain_id)


def _available_bridge_capital(state: State, chain_id: int) -> Decimal:
    """Per-chain available bridge capital, clamped to be non-negative.

    This is the per-chain liquidity ledger the planner sizes both bridge
    directions against: the physical satellite-chain USDC minus capital already
    committed to unsettled (async) satellite deposits.

    ``bridge_capital_allocated`` can go negative by design — a profitable
    satellite round-trip returns more than was allocated — so the raw available
    figure can be negative; never treat that as spare cash.

    :return:
        ``max(available_bridge_capital, 0)`` for the chain's open bridge
        position, or zero when no bridge position is open.
    """
    bridge_position = state.portfolio.get_bridge_position_for_chain(chain_id)
    if bridge_position is None:
        return Decimal(0)
    return max(bridge_position.get_available_bridge_capital(), Decimal(0))


def _open_bridge_chain_ids(state: State) -> set[int]:
    """Which satellite chains currently have open CCTP bridge capital."""
    return {
        position.pair.get_destination_chain_id()
        for position in state.portfolio.open_positions.values()
        if position.pair.is_cctp_bridge()
    }


def _get_raw_unit(asset: AssetIdentifier) -> Decimal:
    """Smallest human-readable amount representable by a token raw unit."""
    return asset.convert_to_decimal(1)


def _floor_to_raw_units(amount: Decimal, asset: AssetIdentifier) -> Decimal:
    """Floor a positive token amount to raw-token precision."""
    assert amount >= 0
    return asset.convert_to_decimal(asset.convert_to_raw_amount(amount))


def _is_meaningful_bridge_amount(amount: Decimal, asset: AssetIdentifier) -> bool:
    """Is this amount large enough to become a CCTP trade.

    CCTP burns and mints ERC-20 raw units. Any human-unit fraction smaller than
    one raw unit would be truncated by the live routing path and is accounting
    dust, even when it is larger than Decimal calculation epsilon.
    """
    return amount >= _get_raw_unit(asset)


def _is_meaningful_bridge_trade_amount(amount: Decimal, bridge_pair: TradingPairIdentifier) -> bool:
    """Is this amount large enough to pass bridge trade creation."""
    return (
        _is_meaningful_bridge_amount(amount, bridge_pair.base)
        and abs(amount) > get_dust_epsilon_for_pair(bridge_pair)
    )


def _is_token_dust(amount: Decimal, asset: AssetIdentifier) -> bool:
    """Is this amount below one raw token unit."""
    return abs(amount) < _get_raw_unit(asset)


def _assert_bridge_pair_raw_units_match(bridge_pair: TradingPairIdentifier) -> None:
    """CCTP bridge pairs must use the same raw-unit precision on both sides."""
    assert bridge_pair.base.decimals == bridge_pair.quote.decimals, (
        f"CCTP bridge destination asset {bridge_pair.base} decimals "
        f"{bridge_pair.base.decimals} do not match source asset "
        f"{bridge_pair.quote} decimals {bridge_pair.quote.decimals}"
    )


def _trade_releases_before_bridge_back(trade: TradeExecution) -> bool:
    """Does this satellite sell release bridge capital before bridge-backs run.

    After the CCTP phase reorder every non-async satellite reduce sorts below
    ``-CCTP_BRIDGE_ORDER_BUMP`` (spot sells at -40M, vault withdrawals at -50M),
    so this holds for every genuine spot cross-chain sell. The classification loop
    uses it to skip (and warn about) sell shapes that do not release cash before
    bridge-backs (e.g. a short-position increase) rather than counting them.
    """
    return trade.get_execution_sort_position() < -CCTP_BRIDGE_ORDER_BUMP


def _is_async_vault_sell_waiting_for_settlement(state: State, trade: TradeExecution) -> bool:
    """Does this sell request produce reserve only after async vault settlement?"""
    if not trade.is_sell() or not trade.is_vault():
        return False
    if trade.other_data.get("vault_async_flow"):
        return True
    if trade.pair.has_delayed_vault_redemption():
        return True

    position = state.portfolio.get_position_by_id(trade.position_id)
    if position is not None and position.has_async_vault_flow():
        return True

    return False


def _estimate_hypercore_close_share(trade: TradeExecution, equity: Decimal) -> Decimal:
    """Estimate the fraction of a HyperCore full close that routing will withdraw.

    Mirrors the sizing in
    :py:class:`tradeexecutor.ethereum.vault.hypercore_routing.HypercoreVaultRouting`:
    the vault keeps a remainder, the spot account can keep the bridge fee
    margin, and a close limited by the vault's liquidity withdraws only its
    first stage in this cycle.

    :param trade: Planned full close.
    :param equity: Its marked value in USDC, before fees.
    :return: Fraction between zero and one.
    """
    max_redemption = Decimal(trade.other_data.get("hypercore_max_redemption_usd", equity))
    if min(equity, max_redemption) <= HYPERCORE_ACCEPTED_RESIDUAL_USD:
        # Routing expires such a close before sending anything, but keeps the trades it would fund
        return Decimal(0)
    withdrawn = equity - get_hypercore_full_close_remainder(equity)
    first_stage = trade.other_data.get("hypercore_first_stage_conservative_reserve_usd")
    if first_stage is not None:
        withdrawn = min(withdrawn, Decimal(first_stage))
    return max(withdrawn - HYPERCORE_BRIDGE_FEE_MARGIN, Decimal(0)) / equity


def reduce_bridge_back_to_settled_cash(trades: list[TradeExecution], index: int, available: Decimal) -> bool:
    """Reduce a planned bridge-back when a HyperCore sale paid less than forecast.

    The planner sizes a bridge-back from a forecast, before the sale that funds
    it has settled. Refusing it would stop the whole cycle for a small
    difference, while burning it in full is impossible. Cash that later
    purchases on the same chain need stays there. Hub purchases that needed the
    missing cash are still refused by their own funding check.

    A shortfall for the same-chain purchases is refused here. Skipping the
    bridge-back could archive an empty bridge position, and the purchase would
    then be charged to the hub's reserve although its own chain has no cash.

    Only a bridge-back that the planner injected, and that follows a HyperCore
    sale on the same chain in this batch, is reduced. For any other bridge-back a
    shortfall means that the ledger is wrong, so the caller must refuse it.

    :param trades: The batch in execution order. The bridge-back is changed in place.
    :param index: Position of the bridge-back in the batch.
    :param available: Free cash on its bridge position after the earlier trades.
    :return: False if nothing is left to bridge back, so the caller must skip this trade only.
    :raise NotEnoughMoney: If the later purchases on the same chain are not covered.
    """
    trade = trades[index]
    chain_id = trade.pair.get_destination_chain_id()
    follows_sale = any(t.pair.is_hyperliquid_vault() and t.is_sell() and t.pair.get_funding_chain_id() == chain_id for t in trades[:index])
    if not follows_sale or "cctp_planning_amounts" not in trade.other_data:
        return True
    needed_later = sum_decimal(
        t.planned_reserve for t in trades[index + 1:]
        if t.is_buy() and not t.pair.is_cctp_bridge() and t.pair.get_funding_chain_id() == chain_id
    )
    if _is_meaningful_bridge_amount(needed_later - available, trade.pair.base):
        raise NotEnoughMoney(f"Later purchases on chain {chain_id} need {needed_later}, available {available}")
    amount = _floor_to_raw_units(max(available - needed_later, Decimal(0)), trade.pair.base)
    if abs(trade.planned_quantity) <= amount:
        return True
    if not _is_meaningful_bridge_trade_amount(amount, trade.pair):
        return False
    logger.warning(
        "Reducing bridge-back #%d from chain %d: planned %s USDC, but only %s is free",
        trade.trade_id,
        chain_id,
        abs(trade.planned_quantity),
        amount,
    )
    trade.other_data["cctp_unreduced_quantity"] = str(trade.planned_quantity)
    trade.planned_quantity = -amount
    trade.planned_reserve = amount
    return True


def inject_cctp_bridge_trades(
    state: State,
    trades: list[TradeExecution],
    strategy_universe,
    primary_chain_id: int,
    ts: datetime.datetime,
    reserve_asset: AssetIdentifier,
    sweep_idle_bridge_capital: bool = True,
    bridge_sweep_min_usd: USDollarAmount = 1.0,
    forecast_hypercore_remainder: bool = False,
) -> list[TradeExecution]:
    """Inject CCTP bridge trades for cross-chain rebalancing.

    Analyses the trade list from the alpha model and injects bridge
    trades to move capital between satellite chains and the primary
    chain. Uses hub-and-spoke topology: all capital routes through
    the primary chain.

    For each satellite chain:

    - Net sell (more sells than buys): inject a bridge-back
      (satellite -> primary) for the excess capital.

    - Net buy (more buys than sells): inject a bridge-out
      (primary -> satellite) for the deficit, but only for the part not
      already covered by capital idle on the satellite chain (available
      bridge capital), and never more than the primary chain can fund.
      Raises :py:class:`tradeexecutor.state.portfolio.NotEnoughMoney` if a
      genuinely needed bridge-out cannot be funded from the primary reserve.

    - **Idle-capital sweep** (``sweep_idle_bridge_capital``, on by default):
      any free idle satellite capital left after the demand-driven planning
      above is bridged back to the primary hub, so settled satellite USDC does
      not sit idle earning nothing. The hub-side ``YieldManager`` then parks
      the recovered cash in the queue vault on a following cycle. Capital
      reserved for same-cycle satellite buys and capital committed to
      unsettled async satellite deposits is excluded from the sweep. See
      ``.claude/docs/phase-aware-alpha-model.md`` and issue #1562.

    The injected trades have correct sort positions (via
    ``get_execution_sort_position()``) so they execute in the right
    order: vault redeems -> spot sells -> bridge-backs -> bridge-outs ->
    buys -> vault deposits. Bridge-backs run after satellite sells (so they
    carry same-cycle sell proceeds to the hub) and bridge-outs run before
    buys (so satellite buys are funded).

    Each injected bridge trade records a per-reason amount breakdown in
    ``trade.other_data["cctp_planning_amounts"]`` (Decimal-as-string values,
    JSON-safe) — buckets ``net_sell`` / ``primary_shortfall`` / ``idle_sweep``
    for bridge-backs and ``bridge_out`` for bridge-outs — so diagnostics can
    distinguish demand-driven bridging from idle sweeps.

    **Live operational note:** each bridge trade halts the live execution batch
    when it goes ``cctp_in_transit`` and resolves via the restart/retry path —
    and the halt *expires the remaining planned trades in the batch* (buys,
    vault deposits), which retry on a later cycle. Enabling the sweep makes
    that path routine: with the default ``bridge_sweep_min_usd`` of 1.0, any
    live cycle where a satellite chain holds >= 1 USD idle triggers it. This is
    the existing contract for every live cross-chain strategy (demand-driven
    bridge trades halt the same way), but strategies whose vaults have short
    deposit windows should raise ``bridge_sweep_min_usd`` so a small sweep
    cannot expire a window-open deposit; operators who cannot tolerate the
    extra restarts disable the sweep entirely.

    :param state:
        Current portfolio state.

    :param trades:
        Trade list from alpha model (vault sells + buys only).

    :param strategy_universe:
        Trading universe with CCTP bridge pairs available.
        Must support ``iterate_pairs()`` returning
        :py:class:`TradingPairIdentifier` instances.

    :param primary_chain_id:
        Chain ID of the primary chain (hub for all bridges).

    :param ts:
        Strategy cycle timestamp for the injected trades.

    :param reserve_asset:
        The portfolio reserve currency asset (e.g. USDC on primary chain).

    :param sweep_idle_bridge_capital:
        When true (default), bridge any free idle satellite capital back to the
        primary hub after demand-driven bridge planning. Set false for
        strategies that deliberately keep satellite-chain cash.

    :param bridge_sweep_min_usd:
        Minimum idle amount worth an idle-sweep bridge trade; below this the
        cash is left on the satellite as a dust buffer. The per-pair dust
        epsilon and raw-unit floor still apply on top.

    :param forecast_hypercore_remainder:
        Subtract the equity that a live HyperCore full close leaves in the
        vault from its forecast payout, so that the bridge-back does not exceed
        what arrives. Backtests withdraw the full amount.

    :return:
        Augmented trade list with bridge trades injected.
        Lighter buys have their budgets rounded to token units and idle funding
        recorded on the trade. An idle-only buy also opens its bridge cash ledger.
        Native HyperCore exits use the existing ledger-derived fee estimate;
        execution still validates the confirmed source capital before spending.

    :raises NotEnoughMoney:
        Hub funding is insufficient, or a native satellite exit has a configured
        route but no open/closed bridge ledger. Legacy historical universes
        without a native route retain their assumed-primary convention.
    """

    # Pre-fetch bridge pairs from the universe so we only iterate once.
    bridge_pairs = _bridge_pairs_by_destination(list(strategy_universe.iterate_pairs()))
    for bridge_pair in bridge_pairs.values():
        _assert_bridge_pair_raw_units_match(bridge_pair)
    primary_bridge_asset = next(iter(bridge_pairs.values())).quote if bridge_pairs else reserve_asset

    # 1. Group trades by chain and compute net capital flow per satellite chain.
    #    Also track primary-chain reserve in/outflows so bridge-outs can be
    #    bounded by what the primary chain can actually fund.
    liquidity_by_chain: defaultdict[int, ChainLiquidity] = defaultdict(ChainLiquidity)
    primary_sells = Decimal(0)
    primary_buys = Decimal(0)

    # Native positions opened under the old instant-primary convention have no
    # satellite ledger. Refuse them before any trade/idle-funding mutations.
    for trade in trades:
        funding_chain = trade.pair.get_funding_chain_id()
        if (trade.pair.is_hyperliquid_vault() and trade.is_sell()
                and funding_chain != primary_chain_id and funding_chain in bridge_pairs):
            if (state.portfolio.get_bridge_position_for_chain(funding_chain) is None
                    and state.portfolio.get_closed_bridge_position_for_chain(funding_chain) is None):
                raise NotEnoughMoney(
                    f"Native satellite sell #{trade.trade_id} has no funding ledger on chain {funding_chain}; "
                    "reconcile legacy native funding before execution"
                )

    state.portfolio.plan_lighter_idle_funding(trades)
    for trade in trades:
        # A Lighter pool (dataset chain 9998) is funded from the Ethereum bridge.
        trade_chain_id = trade.pair.get_funding_chain_id()
        if trade.pair.is_hyperliquid_vault():
            if not bridge_pairs:
                # Preserve standalone Hyper AI and synthetic historical universes.
                continue
            if trade_chain_id != primary_chain_id and trade_chain_id not in bridge_pairs:
                logger.warning("Native trade #%d uses assumed primary funding: no HyperEVM CCTP route", trade.trade_id)
                continue
        value = trade.planned_reserve if trade.planned_reserve else Decimal(str(trade.get_planned_value()))
        value = abs(value)
        if trade.pair.is_hyperliquid_vault() and trade.is_sell():
            position = state.portfolio.get_position_by_id(trade.position_id)
            quantity = abs(trade.planned_quantity)
            gross_price = trade.planned_mid_price or trade.planned_price
            if forecast_hypercore_remainder and TradeFlag.close in trade.flags:
                withdrawn_share = _estimate_hypercore_close_share(trade, quantity * Decimal(str(gross_price)))
                quantity *= withdrawn_share
                value *= withdrawn_share
            if trade.pair.get_vault_metadata() is not None or trade.pair.other_data.get("vault_fee_internalised") is not None:
                fees = calculate_vault_fees(
                    position, ts, quantity,
                    gross_price, vault_exit_rate(trade.pair),
                )
                if fees:
                    value = Decimal(fees["net"])
            else:
                # Factory-created live pairs can carry only a performance rate.
                # That is insufficient for the historical ledger fee model.
                logger.warning("Native sell #%d has no fee-mode metadata; planning gross proceeds, subject to the settled-cash guard", trade.trade_id)
        if trade.pair.is_lighter_pool() and trade.is_buy():
            value -= Decimal(trade.other_data.get("lighter_idle_allocated", "0"))
            if value == 0 and trade_chain_id != primary_chain_id and state.portfolio.get_bridge_position_for_chain(trade_chain_id) is None:
                # An idle-only purchase needs no CCTP transfer, but its later
                # payout still belongs to the Ethereum satellite cash ledger.
                bridge_pair = bridge_pairs[trade_chain_id]
                state.portfolio.open_new_position(ts, bridge_pair, 1.0, reserve_asset, 1.0)
        async_vault_sell_waiting = _is_async_vault_sell_waiting_for_settlement(state, trade)

        if trade_chain_id == primary_chain_id:
            # Primary-chain sells free reserve (they execute before bridge-outs);
            # primary-chain buys consume it (they execute after bridge-outs).
            if trade.is_sell():
                if async_vault_sell_waiting:
                    logger.info(
                        "Ignoring primary-chain async vault sell #%d for same-cycle reserve planning",
                        trade.trade_id,
                    )
                    continue
                primary_sells += value
            else:
                primary_buys += value
            continue

        if trade.is_sell():
            if async_vault_sell_waiting:
                logger.info(
                    "Ignoring async vault sell #%d on chain %d for same-cycle CCTP liquidity planning",
                    trade.trade_id,
                    trade_chain_id,
                )
                continue
            # Sell frees up capital — positive flow means excess to bridge back.
            # The single-balance ledger assumes every counted satellite sell sorts
            # before CCTP bridge-backs (spot sells at -40M, vault withdrawals at
            # -50M), so its proceeds are available for same-cycle bridge-back
            # sizing. A sell shape that does NOT release cash before bridge-backs
            # (e.g. a short-position increase, which is is_sell() but frees no spot
            # USDC, or a zero-quantity repair sell) must not be counted as
            # bridge-back funding - counting it would over-size a bridge-back
            # against cash that is not there. Skip it and log loudly rather than
            # crashing the cycle; genuine spot cross-chain flows always release
            # before bridge-backs.
            if not _trade_releases_before_bridge_back(trade):
                logger.warning(
                    "Ignoring satellite sell #%d on chain %d for CCTP liquidity "
                    "planning: it sorts at %d, not before bridge-backs (< -%d), so "
                    "its proceeds are not available to fund same-cycle bridge-backs",
                    trade.trade_id,
                    trade_chain_id,
                    trade.get_execution_sort_position(),
                    CCTP_BRIDGE_ORDER_BUMP,
                )
                continue
            liquidity = liquidity_by_chain[trade_chain_id]
            liquidity.net_flow += value
            liquidity.satellite_sells_before_buy += value
        else:
            # Buy consumes capital — negative flow means deficit to bridge out
            liquidity = liquidity_by_chain[trade_chain_id]
            liquidity.net_flow -= value
            liquidity.satellite_buys += value

    bridge_trades: list[TradeExecution] = []

    # Satellite buys spend idle satellite bridge capital before they need a
    # bridge-out. Keep that already-spoken-for capital out of primary buy
    # funding, otherwise a primary-chain buy could steal the USDC that a
    # same-cycle satellite buy is about to allocate.
    for chain_id in _open_bridge_chain_ids(state):
        liquidity_by_chain[chain_id]
    for chain_id, liquidity in liquidity_by_chain.items():
        liquidity.prepare(_available_bridge_capital(state, chain_id))

    # 2. Bridge-backs first (net-sell satellites). These free capital back onto
    #    the primary chain and execute before bridge-outs, so their proceeds are
    #    available to fund same-cycle bridge-outs.
    total_bridge_back = Decimal(0)
    for chain_id in sorted(liquidity_by_chain):
        liquidity = liquidity_by_chain[chain_id]
        net_flow = liquidity.net_flow
        if net_flow <= 0:
            continue

        bridge_pair = bridge_pairs.get(chain_id)
        if bridge_pair is None:
            logger.warning(
                "No CCTP bridge pair found for destination chain %d, "
                "skipping bridge injection",
                chain_id,
            )
            continue

        # Never bridge back more than the per-chain free bridge capital:
        # bridging back the full net sell would move satellite USDC that an
        # in-flight deposit on the same chain still needs to settle, starving it
        # (OutOfSimulatedBalance at deposit settlement). Any excess net sell
        # stays on the satellite and bridges back once the deposits have settled.
        #
        # Satellite spot sells now sort before bridge-backs (-40M vs -30M), so
        # their proceeds are available to fund same-cycle bridge-backs; that is
        # already folded into free_idle_bridge_capital (idle + same-cycle sells,
        # minus same-cycle satellite buy needs).
        available = liquidity.free_idle_bridge_capital
        amount = _floor_to_raw_units(min(net_flow, available), bridge_pair.base)
        if not _is_meaningful_bridge_trade_amount(amount, bridge_pair):
            logger.info(
                "Skipping bridge-back for chain %d: net sell %s exceeds available bridge capital %s",
                chain_id,
                net_flow,
                available,
            )
            continue

        liquidity.reserve_bridge_back(amount, reason="net_sell")
        total_bridge_back += amount

    # Primary-chain buys and bridge-outs both need primary-chain USDC. If the
    # primary reserve is short, pull only the missing amount back from genuinely
    # idle satellite bridge capital. This prevents notebook failures where
    # deployable capital existed only as idle satellite USDC, but no satellite
    # net sell was present to trigger a bridge-back.
    try:
        current_primary_reserve = state.portfolio.get_reserve_position(reserve_asset).quantity
    except KeyError:
        current_primary_reserve = Decimal(0)

    total_satellite_bridge_shortfall = sum_decimal(
        liquidity.satellite_bridge_shortfall
        for liquidity in liquidity_by_chain.values()
    )
    primary_cash_needed = primary_buys + total_satellite_bridge_shortfall
    primary_shortfall = sum_decimal([
        primary_cash_needed,
        -current_primary_reserve,
        -primary_sells,
        -total_bridge_back,
    ])
    if _is_meaningful_bridge_amount(primary_shortfall, primary_bridge_asset):
        for chain_id in sorted(liquidity_by_chain):
            bridge_pair = bridge_pairs.get(chain_id)
            if bridge_pair is None:
                logger.warning(
                    "No CCTP bridge pair found for destination chain %d, "
                    "skipping primary-shortfall bridge-back",
                    chain_id,
                )
                continue
            if not _is_meaningful_bridge_trade_amount(primary_shortfall, bridge_pair):
                break
            liquidity = liquidity_by_chain[chain_id]
            available = liquidity.free_idle_bridge_capital
            amount = _floor_to_raw_units(min(primary_shortfall, available), bridge_pair.quote)
            if not _is_meaningful_bridge_trade_amount(amount, bridge_pair):
                continue
            liquidity.reserve_bridge_back(amount, reason="primary_shortfall")
            total_bridge_back += amount
            primary_shortfall -= amount
            logger.info(
                "Reserved bridge-back of %s from chain %d to fund primary-chain cash needs",
                amount,
                chain_id,
            )

    if _is_meaningful_bridge_amount(primary_shortfall, primary_bridge_asset):
        raise NotEnoughMoney(
            f"Cannot fund primary-chain cash needs: need {primary_cash_needed} "
            f"(primary buys {primary_buys} + satellite bridge shortfalls "
            f"{total_satellite_bridge_shortfall}), but only "
            f"{current_primary_reserve + primary_sells + total_bridge_back} primary "
            f"reserve is available after primary sells and idle satellite bridge-backs "
            f"(reserve {current_primary_reserve} + primary sells {primary_sells} + "
            f"bridge-backs {total_bridge_back})"
        )

    # 2b. Idle-capital sweep. Bridge genuinely idle satellite capital back to the
    #     primary hub so settled satellite USDC does not sit earning nothing
    #     (issue #1562). The reservation merges into the per-chain bridge-back
    #     created below, and the hub-side YieldManager parks the recovered cash
    #     in the queue vault on a following cycle.
    #
    #     The sweep only ever touches *physically settled* idle capital
    #     (_available_bridge_capital, which excludes capital committed to
    #     unsettled async deposits) — never same-cycle sell proceeds. Same-cycle
    #     sells are the demand-driven planner's domain: their proceeds land at the
    #     hub via the net-sell bridge-back above, and an async sell's proceeds do
    #     not even settle this cycle, so sweeping against them would over-size the
    #     bridge-back and starve it at execution. The sweepable amount is
    #     therefore the chain's settled idle capital minus what same-cycle
    #     satellite buys and the bridge-backs already reserved this cycle will
    #     draw from it, so the total capital leaving the chain can never exceed
    #     what is physically present and idle there. Any surplus that is
    #     conservatively skipped (because a same-cycle sync sell funded a
    #     bridge-back) is simply swept on a later quiet cycle.
    if sweep_idle_bridge_capital:
        min_sweep = Decimal(str(bridge_sweep_min_usd))
        for chain_id in sorted(liquidity_by_chain):
            liquidity = liquidity_by_chain[chain_id]
            bridge_pair = bridge_pairs.get(chain_id)
            if bridge_pair is None:
                logger.warning(
                    "No CCTP bridge pair found for destination chain %d, "
                    "skipping idle-capital sweep — idle capital on this chain "
                    "cannot be recovered",
                    chain_id,
                )
                continue
            # Physical settled idle capital we may sweep. Satellite buys and sells
            # only ever mutate ``bridge_capital_allocated`` — the position quantity
            # stays at the gross bridged amount — so ``available_bridge_capital``
            # (quantity − allocated) IS the physical satellite USDC right now.
            # This includes realised satellite profits (allocated gone negative);
            # do NOT clamp to ``get_quantity()``, which would strand those profits
            # unsweepable forever once the gross quantity is burned down to zero.
            # It excludes capital committed to unsettled async deposits
            # (allocated > 0) by the same arithmetic.
            physical_idle = _available_bridge_capital(state, chain_id)
            sweepable = min(
                physical_idle - liquidity.satellite_buys - liquidity.bridge_back_amount,
                liquidity.free_idle_bridge_capital,
            )
            amount = _floor_to_raw_units(max(sweepable, Decimal(0)), bridge_pair.base)
            if amount < min_sweep:
                # Below the configured dust buffer — deliberately left on the
                # satellite; end-of-run diagnostics record why.
                continue
            if not _is_meaningful_bridge_trade_amount(amount, bridge_pair):
                continue
            liquidity.reserve_bridge_back(amount, reason="idle_sweep")
            total_bridge_back += amount
            logger.info(
                "Reserved idle-capital sweep bridge-back of %s from chain %d",
                amount,
                chain_id,
            )

    for chain_id in sorted(liquidity_by_chain):
        liquidity = liquidity_by_chain[chain_id]
        amount = liquidity.bridge_back_amount
        bridge_pair = bridge_pairs.get(chain_id)
        if bridge_pair is None:
            logger.warning(
                "No CCTP bridge pair found for destination chain %d, "
                "skipping bridge injection",
                chain_id,
            )
            continue
        if not _is_meaningful_bridge_trade_amount(amount, bridge_pair):
            continue

        bridge_position = state.portfolio.get_bridge_position_for_chain(chain_id)
        available = liquidity.available_before_buy
        assert amount <= available, (
            f"CCTP bridge-back amount {amount} exceeds available bridge capital "
            f"{available} for chain {chain_id}"
        )
        closing = _is_token_dust(available - amount, bridge_pair.base)

        _, trade, _ = state.create_trade(
            strategy_cycle_at=ts,
            pair=bridge_pair,
            quantity=Decimal(str(-amount)),
            reserve=None,
            assumed_price=1.0,
            trade_type=TradeType.rebalance,
            reserve_currency=reserve_asset,
            reserve_currency_price=1.0,
            position=bridge_position,
            closing=closing,
        )
        trade.other_data["cctp_planning_amounts"] = {
            reason: str(reason_amount)
            for reason, reason_amount in liquidity.bridge_back_reasons.items()
        }

        logger.info(
            "Injected bridge-back sell of %s for chain %d (closing=%s)",
            amount,
            chain_id,
            closing,
        )
        bridge_trades.append(trade)

    # 3. Compute the primary-chain reserve available to fund bridge-outs.
    #    Bridge-outs execute after primary/satellite sells and bridge-backs but
    #    before primary-chain buys, so the spendable amount is the current
    #    reserve plus same-cycle inflows, minus the primary buys we must still
    #    leave cash for (otherwise we would just move the underflow onto them).
    #
    #    Caveat (backtest vs live): the ``+ total_bridge_back`` term assumes the
    #    bridge-back proceeds land on the primary chain THIS cycle. That holds in
    #    the backtest (``simulate_bridge`` settles synchronously and bridge-backs
    #    sort before bridge-outs), but in live CCTP a bridge-back goes
    #    ``cctp_in_transit`` and settles on a later cycle, so this is optimistic
    #    live — the early ``NotEnoughMoney`` guard below is then less effective,
    #    but execution still enforces funding (``move_capital_from_reserves...``
    #    raises ``NotEnoughMoney`` at ``start_execution``), so it is never unsafe.
    fundable_primary = sum_decimal([
        current_primary_reserve,
        primary_sells,
        total_bridge_back,
        -primary_buys,
    ])
    if fundable_primary < 0:
        fundable_primary = Decimal(0)

    # 4. Bridge-outs (net-buy satellites). Fund satellite buys from capital
    #    already idle on the satellite and same-cycle synchronous sells first,
    #    and only bridge out the remaining shortfall — never more than the
    #    primary chain can fund. Process chains in a deterministic order so
    #    that, under a primary-reserve shortage, it is reproducible which chain
    #    is reported as underfunded.
    for chain_id in sorted(liquidity_by_chain):
        liquidity = liquidity_by_chain[chain_id]
        net_flow = liquidity.net_flow
        if net_flow >= 0:
            continue

        bridge_pair = bridge_pairs.get(chain_id)
        if bridge_pair is None:
            logger.warning(
                "No CCTP bridge pair found for destination chain %d, "
                "skipping bridge injection",
                chain_id,
            )
            continue

        required = abs(net_flow)

        # Fund the satellite buys from capital already idle on the satellite
        # and synchronous same-chain sells first; only the remaining shortfall
        # needs bridging.
        satellite_side_funding = liquidity.available_before_buy

        shortfall = liquidity.satellite_bridge_shortfall
        if not _is_meaningful_bridge_trade_amount(shortfall, bridge_pair):
            # Capital already parked on the satellite covers the net buy; the
            # satellite buy allocates from the bridge position at execution.
            logger.info(
                "Skipping bridge-out for chain %d: satellite-side funding %s covers satellite buys %s",
                chain_id,
                satellite_side_funding,
                liquidity.satellite_buys,
            )
            continue

        if shortfall > fundable_primary:
            if _is_token_dust(shortfall - fundable_primary, bridge_pair.quote):
                shortfall = fundable_primary
            else:
                raise NotEnoughMoney(
                    f"Cannot fund CCTP bridge-out to chain {chain_id}: "
                    f"need {shortfall} (satellite buys {liquidity.satellite_buys} - "
                    f"satellite-side funding before buys {satellite_side_funding}; "
                    f"net buy {required}), but only {fundable_primary} primary "
                    f"reserve is available (current reserve {current_primary_reserve} + "
                    f"primary sells {primary_sells} + bridge-backs {total_bridge_back} "
                    f"- primary buys {primary_buys})"
                )

        if not _is_meaningful_bridge_trade_amount(shortfall, bridge_pair):
            continue

        amount = _floor_to_raw_units(shortfall, bridge_pair.quote)
        if not _is_meaningful_bridge_trade_amount(amount, bridge_pair):
            continue
        fundable_primary -= amount

        _, trade, _ = state.create_trade(
            strategy_cycle_at=ts,
            pair=bridge_pair,
            quantity=None,
            reserve=Decimal(str(amount)),
            assumed_price=1.0,
            trade_type=TradeType.rebalance,
            reserve_currency=reserve_asset,
            reserve_currency_price=1.0,
        )
        trade.other_data["cctp_planning_amounts"] = {"bridge_out": str(amount)}

        logger.info(
            "Injected bridge-out buy of %s for chain %d (satellite-side funding %s, satellite buys %s, net buy %s)",
            amount,
            chain_id,
            satellite_side_funding,
            liquidity.satellite_buys,
            required,
        )
        bridge_trades.append(trade)

    return trades + bridge_trades
