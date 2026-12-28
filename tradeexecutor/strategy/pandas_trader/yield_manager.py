"""Cash yield management."""
import datetime
import logging
from decimal import Decimal
from functools import cached_property
from typing import NamedTuple
from collections.abc import Callable

import dataclasses
from pprint import pformat

from dataclasses_json import dataclass_json

from eth_defi.compat import native_datetime_utc_now
from fontTools.misc.bezierTools import epsilon
from tabulate import tabulate

from tradeexecutor.state.generic_position import GenericPosition
from tradeexecutor.state.identifier import TradingPairIdentifier, TradingPairKind
from tradeexecutor.state.portfolio import Portfolio
from tradeexecutor.state.size_risk import SizeRisk, SizingType
from tradeexecutor.state.trade import TradeExecution
from tradeexecutor.state.types import USDollarAmount, Percent
from tradeexecutor.strategy.execution_context import ExecutionMode
from tradeexecutor.strategy.pandas_trader.position_manager import PositionManager
from tradeexecutor.strategy.tvl_size_risk import BaseTVLSizeRiskModel
from tradeexecutor.strategy.redemption import DepositCheckStage
from tradeexecutor.strategy.vault_closure import can_interact_with_vault
from eth_defi.compat import native_datetime_utc_now

logger = logging.getLogger(__name__)


@dataclass_json
@dataclasses.dataclass(slots=True, frozen=True)
class YieldWeightingRule:
    """Describe a rule how to optimise yield for spare cash."""

    #: Either Aave pool or a vault.
    #:
    pair: TradingPairIdentifier

    #: How much 0...1 of portfolio we can have in this option.
    #:
    #: Mostly used to mitigate techinical risk. Do not have too large
    #: positions in vaults that are still unproven.
    #:
    #: The weight is as the weight of the cash only, not as the weight of the portfolio total equity.
    #:
    max_concentration: Percent

    #: How much of the total TVL of this vault/reserve we can have in this position.
    #:
    #: E.g. 0.01 means we can only be 1% of the pool.
    #:
    #: If not given, unlimited and we can be the whole pool ourselves.
    #:
    max_pool_participation: Percent | None = None

    def __repr__(self):
        return f"{self.pair.base.token_symbol}: {self.max_concentration:,%}"


@dataclasses.dataclass(slots=True, frozen=True)
class YieldRuleset:
    """Define how the strategy can allocate idle cash for the yield management.

    - Risk management, etc.
    - Management of withdrawal delays

    Example:

    .. code-block:: python

        def create_yield_rules(
            parameters: StrategyParameters,
            strategy_universe: TradingStrategyUniverse,
        ) -> YieldRuleset:
            # Create yield rules for the strategy.

            aave_usdc = strategy_universe.get_credit_supply_pair()
            ipor_usdc = strategy_universe.get_pair_by_smart_contract(VAULTS[0][1])
            maxapy_usdc = strategy_universe.get_pair_by_smart_contract(VAULTS[1][1])

            # Check we have yield vault metadata loaded
            assert aave_usdc
            assert ipor_usdc
            assert maxapy_usdc

            return YieldRuleset(
                position_allocation=parameters.allocation,
                buffer_pct=parameters.directional_trade_yield_buffer_pct,
                cash_change_tolerance_usd=parameters.yield_flow_dust_threshold,
                weights=[
                    YieldWeightingRule(pair=maxapy_usdc, max_concentration=0.75),
                    YieldWeightingRule(pair=ipor_usdc, max_concentration=0.75),
                    YieldWeightingRule(pair=aave_usdc, max_concentration=1.0),
                ]
    """

    #: How much total equity is allowed to directional + yield position.
    position_allocation: Percent

    #: Buffer amount.
    #
    # Because we do not know the executed reserve quantity released in sell trades, due to slippage,
    # we need to have some safe margin because we might getting a bit less cash from sells
    # we expect.
    buffer_pct: Percent

    #: How much yield position allocation must change before we start to generate new trades.
    cash_change_tolerance_usd: USDollarAmount

    #: Max weights of each yield position
    weights: list[YieldWeightingRule]

    #: Apply strategy limits such as a TVL floor to parking purchases as well as
    #: directional buys. Refusal leaves cash liquid; sales remain available for funding.
    entry_eligibility: Callable[[TradingPairIdentifier], bool] | None = None

    def validate(self):
        """Check all looks good."""
        assert self.buffer_pct > 0
        assert self.cash_change_tolerance_usd > 0
        assert self.position_allocation > 0
        assert len(self.weights) >= 1
        for w in self.weights:
            assert w.pair
            assert w.max_concentration > 0

        last_weight = self.weights[-1]
        assert last_weight.max_concentration == 1, f"Last weight slot must get the remaining capital, got: {last_weight}"


@dataclasses.dataclass(slots=True, frozen=True)
class YieldDecisionInput:
    """Required inputs to decide yield management rebalances for a single strategy cycle"""

    #: Backtesting or live trading
    execution_mode: ExecutionMode

    #: Strategy cycle number
    cycle: int

    #: When we make the decision
    #:
    #: Must be filled for backtesting.
    timestamp: datetime.datetime | None

    #: Total equity of our portfolio
    total_equity: USDollarAmount

    #: How much USD worth of pending redemptions we have and we need to satisfy.
    #:
    #: The withdrawal queue read from the Lagoon vault.
    pending_redemptions: USDollarAmount

    #: Directional trades decided in this cycle
    directional_trades: list[TradeExecution]

    #: The size risk model we use to limit the participation in the pool size
    size_risk_model: BaseTVLSizeRiskModel | None = None


@dataclass_json
@dataclasses.dataclass(slots=True, frozen=True)
class YieldDecision:

    #: Applied rule we used
    rule: YieldWeightingRule

    #: What is the weight we set for this
    weight: Percent

    #: What is the weight in USD
    amount_usd: USDollarAmount

    #: How much we had in this position prior the calculation
    existing_amount_usd: USDollarAmount | None

    #: What is the current position id if we have one
    existing_position_id: int | None = None

    #: Pool participation size risk calculated
    size_risk: SizeRisk | None = None

    def __repr__(self):
        return f"<YieldDecision w:{self.weight:.2%}: amount:{self.existing_amount_usd if self.existing_amount_usd else 0:,.2f} -> {self.amount_usd:,.2f} USD, asked: {self.size_risk.asked_size if self.size_risk else 0:.2f}, accepted: {self.size_risk.accepted_size if self.size_risk else 0:.2f}>"

    @property
    def pair(self) -> TradingPairIdentifier:
        return self.rule.pair



@dataclasses.dataclass(slots=True, frozen=True)
class YieldResult:
    """Track outcome of yield management."""

    trade_cash_diff: USDollarAmount

    available_for_yield: USDollarAmount

    trades: list[TradeExecution]


class _YieldCashLike(NamedTuple):
    """Step 1 of the yield calculation: the cash-like value we currently hold.

    Split from the availability calculation (:py:class:`_YieldAvailability`) so the strict method can
    keep asserting ``all_cash_like > 0`` *before* the directional cash need is computed — preserving
    its original fail-fast and logging order — while both callers still share step 1's one definition.
    """

    #: Current yield-related positions keyed by pair, from :py:meth:`YieldManager.gather_current_yield_positions`.
    current_positions: dict

    #: USD value already deployed into yield-bearing (non-cash) positions.
    current_cash_yielding: USDollarAmount

    #: USD value held as plain cash reserve.
    current_cash_in_hand: USDollarAmount

    #: ``current_cash_yielding + current_cash_in_hand`` — all cash-like value on the book.
    all_cash_like: USDollarAmount


class _YieldAvailability(NamedTuple):
    """Steps 2-3 of the yield calculation: directional cash need and the leftover for yield.

    Extracted so the strict :py:meth:`YieldManager.calculate_yield_management` and its
    zero-release-safe wrapper :py:meth:`YieldManager.calculate_yield_management_safe` compute
    ``available_for_yield`` from a single source of truth and cannot drift apart. Pure numbers:
    the strict method keeps its own asserts and logging, so the safe wrapper's behaviour is
    unchanged by the extraction.
    """

    #: Net cash the directional trades consume (positive) or release (negative) this cycle.
    trade_cash_diff: USDollarAmount

    #: Reserve that must always stay in hand: ``total_equity * (1 - position_allocation)``.
    always_in_cash: USDollarAmount

    #: Cash left over for yield after covering directional trades, the reserve and pending redemptions.
    available_for_yield: USDollarAmount


class YieldManager:
    """Generate yield on cash.

    - Park cash to profitable positions outside direactional trading
    - Extract cash when needed

    Example:

    .. code-block:: python

        # Move cash in and out yield managed to cover spot positions
        if parameters.use_managed_yield:

            yield_manager = YieldManager(
                position_manager=position_manager,
                rules=create_yield_rules(parameters, strategy_universe),
            )

            yield_input = YieldDecisionInput(
                execution_mode=input.execution_context.mode,
                cycle=input.cycle,
                timestamp=timestamp,
                total_equity=state.portfolio.get_total_equity(),
                directional_trades=trades,
                size_risk_model=size_risk_model,
                pending_redemptions=position_manager.get_pending_redemptions(),
            )

            yield_result = yield_manager.calculate_yield_management(yield_input)
            trades += yield_result.trades

    """

    def __init__(
        self,
        position_manager: PositionManager,
        rules: YieldRuleset,
    ):
        """

        :param position_manager:
            PositionManager instance setup within decide_trades()

        """
        rules.validate()
        self.position_manager = position_manager
        self.rules = rules

    @property
    def portfolio(self) -> Portfolio:
        return self.position_manager.state.portfolio

    @cached_property
    def cash_pair(self) -> TradingPairIdentifier:
        reserve_position = self.portfolio.get_default_reserve_position()
        return reserve_position.get_cash_pair()

    def gather_current_yield_positions(self) -> dict[TradingPairIdentifier, GenericPosition | None]:
        """Get map of our non-directional positions.

        - Note that this is called in planning phase,
          so there may be pending positions

        :return:
            List of positions that are used to generate yield.
        """

        positions = {self.cash_pair: self.position_manager.state.portfolio.get_default_reserve_position()}
        for weight in self.rules.weights:
            position = self.position_manager.get_current_position_for_pair(weight.pair)
            positions[weight.pair] = position

        return positions

    def generate_rebalance_trades(
        self,
        cycle: int,
        timestamp: datetime.datetime,
        current_yield_positions: dict[TradingPairIdentifier, GenericPosition | None],
        desired_yield_positions: dict[TradingPairIdentifier, YieldDecision],
        dollar_epsilon=1.00,
    ) -> list[TradeExecution]:
        """Create trades to adjust yield positions.

        Vault increases require both strategy inclusion and deposit admission at
        this timestamp. Refusal leaves funds in reserve. Reductions remain
        available for excluded or deposit-closed holdings so parking policy
        cannot prevent the strategy from releasing its existing cash.

        :param cycle:
            Strategy cycle number for diagnostics

        :param timestamp:
            Naive UTC decision time for historical or live deposit-admission checks.

        :param current_yield_positions:
            Where is our cash currently held

        :param desired_yield_positions:
            Desired positions at the end of this cycle.
        """

        trades = []

        trade_output_table: list[dict] = []

        for pair, desired_result in desired_yield_positions.items():
            desired_amount = desired_result.amount_usd

            # Safety check that we do not have frozen positions for this yield pair
            frozen_position = self.portfolio.get_frozen_position(pair)
            assert frozen_position is None, f"Yield position frozen, aborting execution, as we cannot generate cash releasing trades: {frozen_position}, {pair}"

            # Avoid rounding/epsilon issues
            if abs(desired_amount) < dollar_epsilon:
                desired_amount = 0.0

            assert desired_amount >= 0, f"Desired amount for {pair} cannot be negative: {desired_amount}"

            existing_position = current_yield_positions.get(pair)
            if existing_position:
                existing_amount = existing_position.get_value()
                existing_id = existing_position.position_id
            else:
                existing_amount = 0
                existing_id = None

            dollar_delta = desired_amount - existing_amount
            if existing_position:
                quantity_delta = dollar_delta / existing_position.get_current_price()
                quantity_delta = Decimal(quantity_delta)
            else:
                quantity_delta = None

            # Check for almost zero (positive or negative)
            if quantity_delta is not None:
                if abs(quantity_delta) < dollar_epsilon:
                    quantity_delta = 0.0

            if quantity_delta is not None and quantity_delta < 0:
                # Double check for fumbled calculations and epsilon issues
                # so we do not reduce the position more than we have
                existing_quantity = existing_position.get_quantity()
                assert existing_quantity >= 0
                diff = existing_quantity + quantity_delta
                if existing_quantity > -quantity_delta:
                    logger.info("Applying epsilon fix, desired quantity %s, existing quantity %s, diff %s, epsilon %s", quantity_delta, existing_quantity, diff, epsilon)

            if abs(dollar_delta) > self.rules.cash_change_tolerance_usd:
                notes = f"Adjusting yield management position to: {desired_amount} USD, previously {existing_amount} USD"

                match pair.kind:
                    case TradingPairKind.cash:
                        raise AssertionError("Cash should not be in desired positions")
                    case TradingPairKind.vault:
                        # Deposit restrictions must not trap capital already held here.
                        if dollar_delta > 0 and (
                            pair.get_ignore_reason() is not None
                            or (self.rules.entry_eligibility is not None and not self.rules.entry_eligibility(pair))
                            or not can_interact_with_vault(
                                pair, timestamp=timestamp,
                                pricing_model=self.position_manager.pricing_model,
                                operation="deposit",
                            )
                        ):
                            logger.info("Skipping yield deposit into unavailable venue %s", pair)
                            continue
                        if dollar_delta > 0 and self.position_manager.uses_live_deposit_admission(pair):
                            # Yield trades are planned after AlphaModel's sized gate.
                            check = self.position_manager.check_vault_deposit(
                                pair, amount=Decimal(dollar_delta), stage=DepositCheckStage.buy_rebalance,
                            )
                            if not check.can_deposit or (
                                check.requires_deposit_limit and (check.max_deposit is None or dollar_delta > check.max_deposit)
                            ):
                                logger.info("Skipping yield deposit that exceeds current admission for %s", pair)
                                continue
                        trades += self.position_manager.adjust_position(
                            pair=pair,
                            dollar_delta=dollar_delta,
                            quantity_delta=quantity_delta,
                            notes=notes,
                            weight=desired_result.weight,
                            other_data={"yield_decision": desired_result},
                        )
                    case TradingPairKind.credit_supply:
                        # Aave positions are currently always fully closed and then reopenened due to internal limitaiton
                        if existing_position:
                            trades += self.position_manager.close_position(existing_position, notes=notes)

                        if desired_amount > 0:
                            trades += self.position_manager.open_credit_supply_position_for_reserves(
                                lending_reserve_identifier=pair,
                                amount=desired_amount,
                                notes=notes,
                            )
                    case _:
                        raise NotImplementedError(f"Unsupported yield manager trading pair: {pair}")
            else:
                logger.info(
                    "Yield position %s delta %s less than our minimum required change %s",
                    pair,
                    dollar_delta,
                    self.rules.cash_change_tolerance_usd,
                )

            trade_output_table.append({
                "pair": pair.base.token_symbol,
                "existing": existing_amount,
                "existing_pos": existing_id,
                "desired": desired_amount,
                "delta": dollar_delta,
                "qdelta": quantity_delta,
                "trades": "\n".join(str(t) for t in trades),
            })

        trade_output_table_msg = tabulate(
            trade_output_table,
            headers="keys",
            tablefmt="fancy_grid",
        )
        logger.info(
            "Generated yield rebalancing trades at cycle #%d %s:\n%s",
            cycle,
            timestamp,
            trade_output_table_msg,
        )

        return trades

    def calculate_yield_positions(
        self,
        execution_mode: ExecutionMode,
        timestamp: datetime.datetime,
        cycle: int,
        cash_available_for_yield: USDollarAmount,
        current_positions: dict[TradingPairIdentifier, GenericPosition | None],
        size_risk_model: BaseTVLSizeRiskModel | None = None,
        usd_assert_epsilon=0.01,
    ) -> dict[TradingPairIdentifier, YieldDecision]:
        """Calculate cash positions we are allowed to take.

        - Simple first in, first out, fill earier rules to their max weight
        """

        desired_yield_positions: dict[TradingPairIdentifier, YieldDecision] = {}

        left = cash_available_for_yield

        logger.info(
            "Rebalancing total %f USD to yield positions using %d weighting rules",
            left,
            len(self.rules.weights),
        )

        applied_pairs = set()

        for idx, rule in enumerate(self.rules.weights, start=1):

            size_risk = None

            assert left >= 0

            logger.info(
                "Rule #%d %s, distributing %s USD left",
                idx,
                rule,
                left,
            )

            if left == 0:
                logger.info(
                    "Rule #%d %s, nothing left to distribute, still generating rebalance targets for yield release/sell trades",
                    idx,
                    rule)

            assert rule.pair not in applied_pairs, f"Pair twice in yield rules: {rule.pair}"
            applied_pairs.add(rule.pair)

            if rule.max_concentration < 1:
                amount = cash_available_for_yield * rule.max_concentration

                if size_risk_model:
                    # Limit by pool participation
                    size_risk = size_risk_model.get_acceptable_size_for_position(
                        timestamp,
                        rule.pair,
                        asked_value=amount,
                        check_price=execution_mode.is_backtesting(),
                    )

                    # In backtesting,
                    # size risk can limit the position to zero if the
                    # pool is not yet available
                    amount = size_risk.accepted_size

                    logger.info(
                        "Size risk applied for %s, before %s, after %s",
                        rule.pair,
                        size_risk.asked_size,
                        size_risk.accepted_size,
                    )

                # Put the remaining cash on this position,
                # do not evaluate further positions
                if amount > left:
                    logger.info("Capping amount for %s, from %s to %s", rule.pair, amount, left)
                    amount = left
                else:
                    logger.info("Reducing amount for %s, from %s with %s", rule.pair, amount, left)

                left -= amount
            else:
                # Last position (Aave) gets what ever is left
                logger.info("Final yield waterfall position %s: %s", rule.pair, left)
                amount = left

                # Generate a size risk entry where there is no size risk at all
                # because we need to dump the remaining money on this position
                size_risk = SizeRisk(
                    timestamp=native_datetime_utc_now(),
                    pair=rule.pair,
                    sizing_type=SizingType.hold,
                    path=[rule.pair],
                    capped=False,
                    asked_size=amount,
                    accepted_size=amount,
                    tvl=999_999_999_999,
                )

            # We always generate a yield position
            # because the target position size might be zero
            # and we might want to go from existing position to sell to zero.
            weight = amount / cash_available_for_yield

            logger.info(
                "Rule: %s, left: %s, amount: %s, cash available for yield: %s, weight: %s",
                rule,
                left,
                amount,
                cash_available_for_yield,
                weight,
            )

            existing_position = current_positions.get(rule.pair)
            existing_usd = existing_position.get_value() if existing_position else None

            result = YieldDecision(
                rule=rule,
                weight=weight,
                amount_usd=amount,
                existing_amount_usd=existing_usd,
                existing_position_id=existing_position.position_id if existing_position else None,
                size_risk=size_risk,
            )
            desired_yield_positions[rule.pair] = result

        table = []
        for pair, result in desired_yield_positions.items():
            table.append({
                "Pair": pair.base.token_symbol,
                "Existing position": result.existing_position_id if result.existing_position_id else "-",
                "Existing amount USD": result.existing_amount_usd,
                "New amount USD": result.amount_usd,
                "Weight %": result.weight * 100,
                "Accepted size risk": result.size_risk.accepted_size if result.size_risk else "-",
                "Size risk TVL": result.size_risk.tvl if result.size_risk else "-",
            })

        table_msg = tabulate(
            table,
            headers="keys",
            tablefmt="rounded_outline",
            floatfmt=".2f",
        )

        logger.info(
            "Desired yield positions for cycle #%d, timestamp %s, cash available %s:\n%s",
            cycle,
            timestamp,
            cash_available_for_yield,
            table_msg,
        )

        total_distributed = sum(result.amount_usd for result in desired_yield_positions.values())
        assert total_distributed <= cash_available_for_yield + usd_assert_epsilon, f"Total distributed {total_distributed} exceed available cash {cash_available_for_yield} USD."
        return desired_yield_positions

    def _is_async_vault_sell(self, trade: TradeExecution) -> bool:
        """Does this sell only *request* a redemption whose proceeds settle on a later cycle?

        Delegates to :py:meth:`PositionManager.is_async_vault_sell_pair` — the single
        classification shared with ``AlphaModel._cap_buys_by_async_sell_proceeds`` — after a
        cheap non-vault guard (spot-token sells are always synchronous).
        """
        pair = trade.pair
        if not pair.is_vault():
            return False
        return self.position_manager.is_async_vault_sell_pair(pair)

    def calculate_cash_needed_to_cover_directional_trades(
        self,
        input: YieldDecisionInput,
        available_cash: USDollarAmount,
        already_deposited: USDollarAmount,
    ):
        """How much cash we need ton this cycle.

        - We have a strategy that uses Aave for USDC credit yield, or similar yield farming service
        - We need to know how much new cash we need to release

        .. note ::

            Only call this after you have set up all the other trades in this cycle.

        See also :py:meth:`manage_credit_flow`

        :return:
            Positive: This much of cash must be released from credit supplied.
            Negative: This much of cash be deposited to Aave at the end of the cycle.
        """

        trades = input.directional_trades
        buffer_pct = self.rules.buffer_pct
        allocation_pct = self.rules.position_allocation
        state = self.position_manager.state

        assert allocation_pct > 0.30, f"allocation_pct might not be correct: {allocation_pct}"

        cash_needed = 0.0
        cash_released = 0.0
        async_sell_excluded = 0.0

        for t in trades:
            assert t.is_spot(), f"Only spot trades supported in calculate_cash_needed(), got: {t}"

            if t.is_buy():
                cash_needed += float(t.planned_reserve)
            else:
                if self._is_async_vault_sell(t):
                    # An async (ERC-7540 / Ostium / settlement-delayed) vault sell only *requests*
                    # the redemption - the proceeds arrive cycles later and cannot cover this
                    # cycle's buys (mirrors AlphaModel._cap_buys_by_async_sell_proceeds). Counting
                    # them here under-releases the yield venue and the buys fail at execution with
                    # NotEnoughMoney. The settled proceeds land as reserve cash and a later cycle's
                    # yield calculation sweeps them.
                    async_sell_excluded += float(t.planned_reserve)
                    continue
                cash_released += float(t.planned_reserve) * (1 - buffer_pct)

        # Keep this amount always in cash.
        # For Lagoon this will enable instant small redemptions.
        nav = state.portfolio.get_net_asset_value()
        target_reserve = nav * (1 - allocation_pct)

        reserve_diff = target_reserve - available_cash
        trade_cash_diff = cash_needed - cash_released
        total_cash_needed = trade_cash_diff + reserve_diff
        flow = total_cash_needed

        # Construct a sophisticated log/error message
        msg = \
            "calculate_cash_needed(): trades: %d nav: %f flow: %f\n" \
            "total cash needed for buys and reserve: %f, cash consumed in trades: %f, cash released in trades: %f\n" \
            "async sell proceeds excluded (settle later, cannot cover this cycle): %f\n" \
            "trade cash diff: %f\n" \
            "deposited in Aave: %f\n" \
            "sell buffer pct: %f\n" \
            "target reserve: %f, cash reserves: %f, reserve diff: %f\n" \
            % (
                len(trades),
                nav,
                flow,
                total_cash_needed,
                cash_needed,
                cash_released,
                async_sell_excluded,
                trade_cash_diff,
                already_deposited,
                buffer_pct,
                target_reserve,
                available_cash,
                reserve_diff,
            )

        logger.info(msg)

        if flow > 0 and flow > already_deposited:
            # This may happen in some situation that we need all reserves we have (all in on volatile positions)
            # so we have no Aave credit left and eating into a reservs a bit.
            # Esp. because we have some margin how much cash we will release for sells.
            # Diagnostic only: this method returns the directional trade cash diff, not a
            # release flow, so there is nothing to clamp here (the release sizing happens in
            # calculate_yield_positions / generate_rebalance_trades).
            logger.info(f"Tries to release {flow} from yield management, but we have only {already_deposited}")

        return trade_cash_diff

    def _gather_yield_cash_like(self) -> _YieldCashLike:
        """Step 1 of the yield calculation: how much cash-like value we currently hold.

        Kept separate from :py:meth:`_calculate_available_for_yield` so the strict method can assert
        ``all_cash_like > 0`` before the directional cash need is computed (preserving its original
        fail-fast and logging order), while both callers still share step 1's single definition.
        """
        current_positions = self.gather_current_yield_positions()
        current_cash_yielding = 0.0
        current_cash_in_hand = 0.0
        for pair, position in current_positions.items():
            # `or 0.0` also coerces a None get_value() to zero, as the original expression did.
            value = (position and position.get_value()) or 0.0
            if pair.kind == TradingPairKind.cash:
                current_cash_in_hand += value
            else:
                current_cash_yielding += value
        return _YieldCashLike(
            current_positions=current_positions,
            current_cash_yielding=current_cash_yielding,
            current_cash_in_hand=current_cash_in_hand,
            all_cash_like=current_cash_yielding + current_cash_in_hand,
        )

    def _calculate_available_for_yield(self, input: YieldDecisionInput, cash_like: _YieldCashLike) -> _YieldAvailability:
        """Steps 2-3 of the yield calculation, shared by the strict method and its safe wrapper.

        Given the step-1 holdings (:py:meth:`_gather_yield_cash_like`), computes how much the
        directional trades consume or release this cycle and how much is left over for yield after the
        always-in-cash reserve and pending redemptions.

        Pure computation — no asserts and no logging — so :py:meth:`calculate_yield_management` and
        :py:meth:`calculate_yield_management_safe` derive ``available_for_yield`` identically and can
        never drift. Each caller adds its own asserts / logging / branch on the returned numbers.
        """
        # 2. Cash needed/released from directional trades.
        trade_cash_diff = self.calculate_cash_needed_to_cover_directional_trades(
            input,
            already_deposited=cash_like.current_cash_yielding,
            available_cash=cash_like.current_cash_in_hand,
        )

        # 3. How much cash we can allocate for yield.
        always_in_cash = input.total_equity * (1 - self.rules.position_allocation)
        available_for_yield = cash_like.all_cash_like - trade_cash_diff - always_in_cash - input.pending_redemptions

        return _YieldAvailability(
            trade_cash_diff=trade_cash_diff,
            always_in_cash=always_in_cash,
            available_for_yield=available_for_yield,
        )

    def calculate_yield_management(self, input: YieldDecisionInput) -> YieldResult:
        """Calculate trades for the yield management."""

        # 1. Cash-like holdings (shared with the safe wrapper via _gather_yield_cash_like).
        cash_like = self._gather_yield_cash_like()
        current_positions = cash_like.current_positions
        all_cash_like = cash_like.all_cash_like

        assert all_cash_like > 0, f"No cash-like instruments available for yield management:\n{pformat(current_positions)}"

        logger.info(
            "Current cash in hand: %f USD, cash yielding: %f USD, all cash like %f USD",
            cash_like.current_cash_in_hand,
            cash_like.current_cash_yielding,
            all_cash_like,
        )

        # 2-3. Directional cash need and the leftover available for yield (shared with the safe
        # wrapper via _calculate_available_for_yield so the two paths cannot drift).
        avail = self._calculate_available_for_yield(input, cash_like)
        trade_cash_diff = avail.trade_cash_diff
        available_for_yield = avail.available_for_yield

        logger.info(
            "Cash requirements calculated.\nNeeded to cover trades/released from trades: %f USD\nNeeded always cash in hand: %f USD\nLeft for yield: %f USD",
            trade_cash_diff,
            avail.always_in_cash,
            available_for_yield,
        )

        assert available_for_yield > 0, f"Yield positions cannot go negative - something wrong with our calcultions? Available for yield: {available_for_yield}"

        # 4. Calculate new yield positions
        desired_yield_positions = self.calculate_yield_positions(
            execution_mode=input.execution_mode,
            timestamp=input.timestamp,
            cycle=input.cycle,
            cash_available_for_yield=available_for_yield,
            size_risk_model=input.size_risk_model,
            current_positions=current_positions,
        )

        # 5. Calculate rebalance trades for yield positions
        trades = self.generate_rebalance_trades(
            input.cycle,
            input.timestamp,
            current_positions,
            desired_yield_positions,
        )

        yield_cash = sum(
            trade.get_planned_value() for trade in trades
        )
        logger.info(
            "Yield management generated %d trades, which will consume %f USD cash",
                    len(trades),
            yield_cash,
        )

        # Check we did not attempt to sell more we have
        for t in trades:
            if t.is_sell():
                state = self.position_manager.state
                position = state.portfolio.get_position_by_id(t.position_id)
                assert t.get_raw_planned_quantity() <= position.get_quantity(), f"Trade {t}, position {position} attempt to sell too much. We have {position.get_quantity()} but trade wants to sell {t.getplanned_quantity()}"

        if len(trades) != 0:
            assert yield_cash != 0, f"Yield management trades should have quantifiable value: {trades}"

        return YieldResult(
            trade_cash_diff=trade_cash_diff,
            available_for_yield=available_for_yield,
            trades=trades,
        )

    def calculate_yield_management_safe(
        self,
        input: YieldDecisionInput,
        dust_usd: USDollarAmount = 1.0,
    ) -> YieldResult:
        """Zero-release-safe wrapper around :py:meth:`calculate_yield_management`.

        :py:meth:`calculate_yield_management` asserts ``available_for_yield > 0`` and then divides by
        it, so a fully-deployed cycle — where the directional buys plus the ``always_in_cash`` reserve
        consume all cash-like value — trips the assert. That is an *expected* state for a phase-aware
        strategy whose deposit-on-open promotions can draw the whole queue venue, and with
        ``position_allocation == allocation_pct`` the boundary is reached whenever the book is fully
        invested.

        This wrapper reproduces the ``available_for_yield`` pre-check (mirroring steps 1-3 of
        :py:meth:`calculate_yield_management`) and, when it is at or below ``dust_usd``, takes the
        explicit release path instead of sweeping: it sets the desired venue balance to zero so any
        existing venue positions are sold to release their cash for the directional buys, and never
        divides by ``available_for_yield``. The strict assert on :py:meth:`calculate_yield_management`
        is left intact for every other caller.

        :param dust_usd:
            Sweep only when strictly more than this much idle cash is available for yield; at or below
            it, release instead. Keeps a tiny positive residual from generating a dust sweep.
        """
        # Steps 1-3 of calculate_yield_management: how much cash-like value we hold, how much the
        # directional trades consume, and how much is left over for yield after the reserve. Computed
        # by the shared helpers so this pre-check and the strict path stay identical (no drift). No
        # all_cash_like assert here: an empty book releases nothing rather than raising.
        cash_like = self._gather_yield_cash_like()
        current_positions = cash_like.current_positions
        avail = self._calculate_available_for_yield(input, cash_like)
        trade_cash_diff = avail.trade_cash_diff
        available_for_yield = avail.available_for_yield

        if available_for_yield > dust_usd:
            # Enough idle cash to sweep: defer to the strict path (keeps its assert as a safety net).
            return self.calculate_yield_management(input)

        # Zero / negative available_for_yield: nothing to sweep in. Release every venue position to
        # zero so its cash funds the directional (incl. promoted) buys, without dividing by
        # available_for_yield. On an early cycle with no venue positions this yields no trades.
        logger.info(
            "Yield available_for_yield %.2f USD <= dust %.2f USD: release path (desired venue = 0)",
            available_for_yield,
            dust_usd,
        )
        desired_yield_positions: dict[TradingPairIdentifier, YieldDecision] = {}
        for rule in self.rules.weights:
            existing_position = current_positions.get(rule.pair)
            desired_yield_positions[rule.pair] = YieldDecision(
                rule=rule,
                weight=0.0,
                amount_usd=0.0,
                existing_amount_usd=existing_position.get_value() if existing_position else None,
                existing_position_id=existing_position.position_id if existing_position else None,
                size_risk=None,
            )

        trades = self.generate_rebalance_trades(
            input.cycle,
            input.timestamp,
            current_positions,
            desired_yield_positions,
        )
        return YieldResult(
            trade_cash_diff=trade_cash_diff,
            available_for_yield=available_for_yield,
            trades=trades,
        )
