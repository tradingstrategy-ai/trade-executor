"""Alpha model and portfolio construction model related logic."""
import datetime
import enum
import heapq
import json
import logging
from collections import Counter
from dataclasses import dataclass, field, replace
from decimal import Decimal
from io import StringIO
from types import NoneType
from typing import Callable, Dict, Iterable, List, Literal, Optional

import numpy as np
import pandas as pd
from dataclasses_json import dataclass_json
from tradeexecutor.state.identifier import TradingPairIdentifier
from tradeexecutor.state.portfolio import Portfolio
from tradeexecutor.state.position import TradingPosition
from tradeexecutor.state.size_risk import SizeRisk
from tradeexecutor.state.trade import TradeExecution, TradeFlag, TradeType
from tradeexecutor.state.types import (LeverageMultiplier, PairInternalId,
                                       Percent, USDollarAmount)
from tradeexecutor.strategy.dust import (
    convert_usd_close_epsilon_to_quantity,
    get_close_epsilon_for_pair,
)
from tradeexecutor.strategy.execution_context import ExecutionContext
from tradeexecutor.strategy.no_trade_band import NoTradeBandPolicy
from tradeexecutor.strategy.pandas_trader.position_manager import \
    HypercorePositionReductionPlan, PositionManager
from tradeexecutor.strategy.recorder.recorder import DecisionRecorder
from tradeexecutor.strategy.vault_closure import can_interact_with_vault
from tradeexecutor.strategy.vault_gas import (
    VaultGasBudget,
    VaultGasQuoteSnapshot,
    estimate_protocol_median_gas_usd,
    estimate_vault_gas_usd,
)
from tradeexecutor.strategy.redemption import (
    DepositBlockReason,
    DepositCheckResult,
    DepositCheckStage,
    RedemptionCheckResult,
    RedemptionCheckStage,
    VaultClosureOutcome,
)
from tradeexecutor.strategy.size_risk_model import SizeRiskModel
from tradeexecutor.strategy.weighting import (Signal, check_normalised_weights,
                                              clip_to_normalised,
                                              normalise_weights,
                                              weight_by_1_slash_n)
from tradingstrategy.pair import PairMapEntryMissing, PairNotFoundError
from tradingstrategy.types import PrimaryKey

logger = logging.getLogger(__name__)


#: Use in-process running counter id to debug signal
_signal_id_counter = 0

def _get_next_id():
    global _signal_id_counter
    _signal_id_counter += 1
    return _signal_id_counter


def _get_pair_protocol(pair: "TradingPairIdentifier") -> str | None:
    """Resolve the protocol slug for a trading pair.

    - Vault pairs use ``pair.get_vault_protocol()``
    - Exchange account pairs use ``pair.get_exchange_account_protocol()``
    - Returns None for pairs without a named protocol
    """
    if pair.is_vault():
        return pair.get_vault_protocol()
    if pair.is_exchange_account():
        return pair.get_exchange_account_protocol()
    return None


class TradingPairSignalFlags(enum.Enum):
    """Diagnostics flags set on trading signal to understand better the decision making process."""

    #: This signal was capped by the lit liquidity pool risk.
    capped_by_pool_size = "capped_by_pool_size"

    #: This signal was capped by the concentration risk.
    capped_by_concentration = "capped_by_concentration"

    #: No trades were made because the maximum difference in old and new portfolio is not meaningful.
    #: Set on every signak.
    max_adjust_too_small = "max_adjust_too_small"

    #: This pair was not adjusted because the trade to rebalance would be too small dollar wise
    individual_trade_size_too_small = "individual_trade_size_too_small"

    #: This pair was not adjusted because the trade quantity would be below the pair dust threshold
    individual_trade_quantity_too_small = "individual_trade_quantity_too_small"

    #: Position was not opened/was closed because its weight % in the portfolio is too small
    close_position_weight_limit = "close_position_weight_limit"

    #: This signal's weight was reduced because its chain exceeded the per-chain allocation cap.
    capped_by_chain_allocation = "capped_by_chain_allocation"

    #: This signal's weight was reduced because its protocol exceeded the per-protocol allocation cap.
    #: Risk of having too much allocation into a single vault protocol.
    capped_by_protocol_allocation = "capped_by_protocol_allocation"

    #: This signal led to closing the position (signal went to zero)
    closed = "closed"

    #: This signal was carried forward because the current position cannot be redeemed now.
    cannot_redeem = "cannot_redeem"

    #: This signal was skipped because the venue currently does not accept deposits.
    cannot_deposit = "cannot_deposit"

    #: This signal was carried forward because the position has an async vault
    #: deposit/redeem request awaiting settlement (ERC-7540/Ostium two-stage flow).
    #: The position is untradeable until the request is claimed.
    settlement_pending = "settlement_pending"

    #: This buy was scaled down because the rebalance sells funding it are
    #: queued async vault redemptions whose cash arrives only after settlement.
    capped_by_pending_settlement_cash = "capped_by_pending_settlement_cash"

    #: This buy was scaled down because the cycle's synchronous sells that actually
    #: execute (some trims are dropped e.g. for being below the sell threshold)
    #: do not free enough cash to fund all buys at full size.
    #: Only set when the strategy opts in via ``cap_buys_to_sync_cash=True``.
    capped_by_sync_cash = "capped_by_sync_cash"

    #: This buy was deferred (not skipped) because its vault's deposit window is
    #: closed: the capital waits in the queue venue and a park event is logged,
    #: to be deposited once the window opens (PhaseAwareAlphaModel park step).
    parked_in_queue_vault = "parked_in_queue_vault"

    #: This buy re-emitted previously parked capital into a vault whose deposit
    #: window has now opened (PhaseAwareAlphaModel promote step).
    promoted_from_queue_vault = "promoted_from_queue_vault"

    #: A full-close intent executed despite falling below the normal sell
    #: softband. Its proceeds are not used to fund same-cycle buys.
    full_close_softband_bypassed = "full_close_softband_bypassed"

    #: The adjustment of an existing position was suppressed because it fell
    #: inside the strategy's no-trade band (:py:meth:`AlphaModel.apply_no_trade_band`).
    #: The target is kept; ``other_data["no_trade_band"]`` records the band.
    inside_no_trade_band = "inside_no_trade_band"

    #: The projected investor gas cost exceeded the strategy's budget.
    vault_gas_budget_exceeded = "vault_gas_budget_exceeded"


class SellExecutionClassification(enum.Enum):
    """Whether a sell executes and may fund same-cycle reserve spending."""

    skipped = "skipped"
    executes_and_funds = "executes_and_funds"
    executes_without_same_cycle_funding = "executes_without_same_cycle_funding"


@dataclass_json
@dataclass(slots=True)
class TradingPairSignal:
    """Present one asset in alpha model weighting.

    - The life cycle of the instance is one strategy cycle and it is part of
      :py:class:`AlphaModel`

    - Asset is represented as a trading pair, as that is how we internally present assets

    - We capture all the calculations and intermediate values for a single asset
      in one instance (row) per each trading strategy cycle, making
      investigations for alpha model strategies easy

    - Required variables (pair, signal) are =input from `decide_trades()` function in a strategy

    - Optional variables are calculated and filled in the various phases of alpha model processing,
      as the model moves from abstract weightings to actual trade execution and dollar amounts

    - When we need to close old positions, we automatically generate :py:attr:`old_weight`
      and negative :py:attr:`position_adjust` for them

    - Data here is serialisable for visualisation a a part of the strategy state visualisation
      and also for console logging diagnostics

    """

    #: For which pair is this alpha weight.
    #:
    #: Always the spot pair, the determines the asset price.
    #: For lending protocol leveraged trading this is the underlying trading pair.
    #:
    #: See also :py:attr`leveraged_pair`.
    #:
    pair: TradingPairIdentifier

    #: Raw signal.
    #:
    #: E.g. raw value of the momentum.
    #:
    #: Negative signal indicates short.
    #:
    #: Can be any number between ]-inf, inf[
    #:
    #: Set zero for pairs that are discarded, e.g. due to risk assessment.
    #:
    signal: Signal

    #: Running counter signal ids
    #:
    #: - Useful for internal debugging onyl
    #: - Signal ids are not stable - only for single process debugging
    #:
    signal_id: int = field(default_factory=_get_next_id)

    #: Stop loss for this position.
    #:
    #: Used for the risk management.
    #:
    #: 0.98 means 2% stop loss over mid price at open.
    #:
    #: Set to `None` to disable stop loss.
    stop_loss: Optional[Percent] = None

    #: Take profit for this position
    #:
    #: Used for the risk management.
    #:
    #: 1.02 means 2% take profit over mid price at open.
    #:
    #: Set to `None` to disable stop loss.
    take_profit: Optional[Percent] = None

    #: Trailing stop loss for this position
    #:
    #: See :py:attr:`tradeexecutor.state.position.TradingPosition.trailing_stop_loss_pct` for details.
    #:
    trailing_stop_loss: Optional[Percent] = None

    #: Raw portfolio weight
    #:
    #: Represents USD allocated to this position.
    #:
    #: Each raw signal is assigned to a weight based on some methodology,
    #: e.g. 1/N where the highest signal gets 50% of portfolio weight.
    #:
    #: Negative signals have positive weight.
    #:
    raw_weight: Percent = 0.0

    #: Weight 0...1 so that all portfolio weights sum to 1
    #:
    #: Represents USD allocated to this position.
    #:
    #: Negative signals have positive weight.
    #:
    normalised_weight: Percent = 0.0

    #: Old weight of this pair from the previous cycle.
    #:
    #: If this asset was part of the portfolio at previous :term:`strategy cycle`
    #: then this is the value of the previous cycle weight.
    #: The old weight is always normalised.
    #:
    #: This can be dynamically calculated from the :py:class:`tradeexecutor.state.portfolio.Portfolio` state.
    old_weight: Percent = 0.0

    #: Old US Dollar value of this value from the previous cycle.
    #:
    #: If this asset was part of the portfolio at previous :term:`strategy cycle`
    #: then this is the value of the previous cycle weight.
    #:
    old_value: USDollarAmount = 0.0

    #: Which trading pair this signal was using before.
    #:
    #: Allows us to switch between spot, leveraged long, leveraged short.
    #:
    old_pair: TradingPairIdentifier | None = None

    #: How many dollars we plan to invest on trading pair.
    #:
    #: Calculated by portfolio total investment equity * normalised weight * price.
    #:
    #: Initially set to None. Can be set either by :py:meth:`AlphaModel.normalise_weights`
    #: or `AlphaModel.calculate_target_positions` depending on the risk model configuration.
    #:
    position_target: USDollarAmount | None = None

    #: How much we are going to increase/decrease the position on this strategy cycle.
    #:
    #: Used when the position increases and we need to know how
    #: many dollars we need to spend to buy more.
    #:
    #: If this is a positive, then we need to make a buy trade for this amount to
    #: reach out target position for this cycle. If negative then we need
    #: to decrease our position.
    #:
    position_adjust_usd: USDollarAmount = 0.0

    #: How much we are going to increase/decrease the position on this strategy cycle.
    #:
    #: Used when the position decreases and we need to know
    #: how many units of asset we need to sell to get to the :py:attr:`position_target`.
    #:
    #: At the momeny always negative and available only when decreasing a position.
    #:
    #: Note that this value is not used when closing position (weight=0),
    #: due to rounding and epsilon errors.
    #:
    position_adjust_quantity: float = 0.0

    #: Trading position that is controlled by this signal.
    #:
    #: Query with :py:meth:`tradeexecutor.state.portfolio.Portfolio.get_position_by_id`
    #:
    #: After open, any position will live until it is fully closed.
    #: After that a new position will be opened.
    position_id: Optional[PrimaryKey] = None

    #: No rebalancing trades was executed for this position adjust.
    #:
    #: This is because the resulting trade is under the minimum trade threshold.
    position_adjust_ignored: bool = False

    #: What was the profit of the position of this signal.
    #:
    #: Record the historical profit as the part of the signal model.
    #: Makes building alpha model visualisation easier later,
    #: so that we can show the profitability of the position of the signal.
    #:
    #: Calculate the position profit before any trades were executed.
    profit_before_trades: USDollarAmount = 0

    #: What was the profit of the position of this signal.
    #:
    #: Record the historical profit as the part of the signal model.
    #: Makes building alpha model visualisation easier later,
    #: so that we can show the profitability of the position of the signal.
    #:
    #: Calculate the position profit before any trades were executed.
    profit_before_trades_pct: Percent = 0

    #: For leveraged and spot positions, the pair we use to construct the position.
    #:
    #: This is the leveraged pair derived from :py:attr:`pair`.
    #: Can be leveraged long, leveraged shor or directly the underlying
    #: spot pair.
    #:
    #: This information is not available until the trades have been calculated
    #: in :py:meth:`AlphaModel.generate_rebalance_trades_and_triggers`.
    #:
    #: For spot pairs, this is the pair itself.
    #:
    synthetic_pair: TradingPairIdentifier | None = None

    #: Keep the current marked position value pinned for this cycle.
    carry_forward_position: bool = False

    #: How much leverage we dare to take with this signal
    #:
    #: Unset for spot.
    #:
    leverage: LeverageMultiplier | None = None

    #: Information about the position size risk calculations.
    #:
    position_size_risk: SizeRisk | None = None

    #: Information about the rebalancing trade size risk calculations.
    #:
    trade_size_risk: SizeRisk | None = None

    #: Other data.
    #:
    #: Strategies can use this dict to store any custom
    #: attributes related to this signal.
    #:
    #: All data should be JSON serialisable.
    #:
    other_data: dict = field(default_factory=dict)

    #: Debug flags for this signal, see :py:fuc:`format_signals`
    flags: set[TradingPairSignalFlags] = field(default_factory=set)

    #: Structured redemption diagnostics collected for this cycle.
    redemption_check_results: list[RedemptionCheckResult] = field(default_factory=list)

    #: Structured deposit diagnostics collected for this cycle.
    deposit_check_results: list[DepositCheckResult] = field(default_factory=list)

    def __post_init__(self):
        assert isinstance(self.pair, TradingPairIdentifier)
        if type(self.signal) != float:
            # Convert from numpy.float64
            self.signal = float(self.signal)

        assert self.pair.is_spot() or self.pair.is_vault(), "Signals must be identified by their spot pairs"

        if self.leverage:
            assert type(self.leverage) == float
            assert self.leverage > 0

    def __repr__(self):
        return f"Signal #{self.signal_id} pair:{self.pair.get_ticker()} old weight:{self.old_weight:.4f} old value:{self.old_value:,} raw signal:{self.signal:.4f} normalised weight:{self.normalised_weight:.4f} new value:{self.position_target or 0:,} adjust:{self.position_adjust_usd:,}"

    def set_redemption_check_result(self, result: RedemptionCheckResult) -> None:
        """Store the latest redemption check result for a stage."""
        for idx, existing in enumerate(self.redemption_check_results):
            if existing.stage == result.stage:
                self.redemption_check_results[idx] = result
                return

        self.redemption_check_results.append(result)

    def set_deposit_check_result(self, result: DepositCheckResult) -> None:
        """Store the latest deposit check result for a stage."""
        for idx, existing in enumerate(self.deposit_check_results):
            if existing.stage == result.stage:
                self.deposit_check_results[idx] = result
                return

        self.deposit_check_results.append(result)

    def get_deposit_check_result(self, stage: DepositCheckStage) -> DepositCheckResult | None:
        """Read the latest saved deposit check for a decision stage.

        Cash sizing and trade generation must use the same HyperCore result;
        fetching again between those passes could exclude a buy from the
        budget but still emit it. Strategies also use this for recorder output.

        :param stage: Stage whose result was saved with :meth:`set_deposit_check_result`.
        :return: Saved check, or ``None`` if this stage has not run.
        """
        return next((result for result in self.deposit_check_results if result.stage == stage), None)

    def has_trades(self) -> bool:
        """Did/should this signal cause any trades to be executed.

        - We have trades if we need to rebalance (old weight != new weight)

        - Even if the weight does not change we might still rebalance because the prices change

        - Some adjustments might be too small and then we just ignore any trades
          and have :py:attr:position_adjust_ignored` flag set
        """
        return (self.normalised_weight or self.old_weight) and not self.position_adjust_ignored

    def is_short(self) -> bool:
        """Is the underlying trading activity for this signal to short the asset.

        See also py:attr:`leveraged_pair`.
        """

        assert self.synthetic_pair, "Trades have not been generated yet"

        if not self.synthetic_pair:
            return False

        return self.synthetic_pair.is_short()

    def is_spot(self) -> bool:
        """Is the underlying trading activity for this signal buy spot asset.

        See also py:attr:`is_short`.
        """

        assert self.synthetic_pair, "Trades have not been generated yet"
        return self.synthetic_pair.is_spot()

    def is_new(self) -> bool:
        """The asset did not have any trades (long/short) open on the previous cycle."""
        return self.old_weight == 0

    def is_closing(self) -> bool:
        return self.normalised_weight == 0

    def is_flipping(self) -> bool:
        """On this cycle, are we flipping between long and short.

        - Closing the position to zero does not count as flipping

        - If there was no signal on the previous signal,
          it's not flipping either

        :return:
            True if the pair is going to flip
        """
        if self.normalised_weight == 0:
            return False

        if self.old_pair is None:
            return False

        if self.signal < 0:
            return self.old_pair.is_long() or self.old_pair.is_spot()
        elif self.signal > 0:
            return self.old_pair.is_short()
        else:
            return False

    def get_flip_label(self) -> str:
        """Get flip label"""

        if self.old_pair is None:
            if self.signal > 0:
                return "none -> spot"
            elif self.signal < 0:
                return "none -> short"
            elif self.signal == 0:
                return "spot -> close"
            else:
                return "no flip"

        elif self.old_pair.is_spot() or self.old_pair.is_vault():
            if self.signal < 0:
                return "spot -> short"
            elif self.signal == 0:
                return "spot -> close"
            else:
                return "no flip"

        elif self.old_pair.is_short():
            if self.signal > 0:
                return "short -> spot"
            elif self.signal == 0:
                return "short -> close"
            else:
                return "no flip"

        else:
            raise AssertionError(f"Unsupported")

    def get_tvl(self) -> USDollarAmount:
        """What was TVL used for this signal.

        TVL data we use in calculations in :py:meth:`AlphaModel._normalise_weights_size_risk`.

        Expose for debugging
        """
        if self.position_size_risk:
            return self.position_size_risk.tvl or 0
        return 0


def uses_live_deposit_admission(position_manager: "PositionManager", pair: TradingPairIdentifier) -> bool:
    """Whether a pair's buys go through the position manager's live deposit check.

    Wraps :py:meth:`~tradeexecutor.strategy.pandas_trader.position_manager.PositionManager.uses_live_deposit_admission`
    for the alpha models. Test doubles that stand in for a position manager
    without that method keep the existing admission path.

    :param position_manager: Current decision context.
    :param pair: Pair whose buy is being checked.
    :return: Whether to call ``check_vault_deposit()`` for the pair.
    """
    # Known limitation: this wrapper exists only to tolerate test doubles; the
    # doubles could implement the method and the wrapper be removed.
    # To be tackled in the future if necessary.
    check = getattr(position_manager, "uses_live_deposit_admission", None)
    return check is not None and check(pair) is True


@dataclass_json
@dataclass(slots=True)
class AlphaModel:
    """Capture alpha model state for one strategy cycle.

    - A helper class for portfolio construction models and such

    - Converts portfolio weightings to rebalancing trades

    - Supports stop loss and passing through other trade execution parameters

    - Each :term:`strategy cycle` creates its own
      :py:class:`AlphaModel` instance in `decide_trades()` function of the strategy

    - Stores the intermediate results of the calculationsn between raw
      weights and the final investment amount

    - We are serializable as JSON, so we can pass the calculations
      as data around in :py:attr:`tradeexecutor.state.visualisation.Visualisation.calculations`
      and then later visualise alph model progress over time with other analytic
      diagrams

    """

    #: Timestamp of the strategy cycle for which this alpha model was calculated
    #:
    timestamp: Optional[datetime.datetime] = None

    #: Calculated signals for all trading pairs.
    #:
    #: Pair internal id -> trading signal data.
    #:
    #: For all trading pairs in the model.
    #:
    #: Set by :py:meth:`set_signal`
    #:
    raw_signals: Dict[PairInternalId, TradingPairSignal] = field(default_factory=dict)

    #: The chosen top signals.
    #:
    #: Pair internal id -> trading signal data.
    #:
    #: For signals chosen for the rebalance, e.g. top 5 long signals.
    #:
    #: Set by :py:meth:`select_top_signals`
    #:
    signals: Dict[PairInternalId, TradingPairSignal] = field(default_factory=dict)

    #: How much we can afford to invest on this cycle.
    #:
    #: See also :py:attr:`accepted_investable_equity`
    #:
    investable_equity: Optional[USDollarAmount] = None

    #: How much we can decide to invest, after calculating position size risk.
    #:
    #: Filled by :py:meth:`normalise_weights` and size risk model is used.
    #:
    #: See also :py:attr:`investable_equity`.
    #:
    #:
    accepted_investable_equity: Optional[USDollarAmount] = None

    #: How much money we left on a table because of the size risk on the positions
    #:
    #: Applies to lit pool size, not to concentration risk.
    #:
    size_risk_discarded_value: Optional[USDollarAmount] = None

    #: The largest position adjust in this cycle.
    #:
    #: What is the largest USD value any individual position would change in this cycle.
    #:
    #: Diagnostics output value.
    #:
    #: If this is below :py:attr:`position_adjust_threshold`, no any rebalance was made.
    #:
    max_position_adjust_usd: Optional[USDollarAmount] = None

    #: What as the position adjust threshold in this cycle.
    #:
    #: Diagnostics output value.
    #:
    #: If this is above :py:attr:`max_position_adjust_usd`, no any rebalance was made.
    position_adjust_threshold_usd: Optional[USDollarAmount] = None

    #: Determine the lower threshold for a position weight.
    #:
    #: Clean up "dust" by explicitly closing positions if they fall too small.
    #:
    #: If position weight is less than 0.5% always close it
    close_position_weight_epsilon: Percent = 0.005

    #: Allow set_signal() to override stop loss set for the position earlier
    #:
    override_stop_loss = False

    def __post_init__(self):
        if self.timestamp is not None:
            if isinstance(self.timestamp, pd.Timestamp):
                # need to make serializable
                self.timestamp = self.timestamp.to_pydatetime()
            assert isinstance(self.timestamp, datetime.datetime)

    def iterate_signals(self) -> Iterable[TradingPairSignal]:
        """Iterate over all recorded signals."""
        yield from self.signals.values()

    def get_signal_by_pair_id(self, pair_id: PairInternalId) -> Optional[TradingPairSignal]:
        """Get a trading pair signal instance for one pair.

        Use integer id lookup.
        """
        return self.signals.get(pair_id)

    def get_signal_by_pair(self, pair: TradingPairIdentifier) -> Optional[TradingPairSignal]:
        """Get a trading pair signal instance for one pair.

        Use verbose :py:class:`TradingPairIdentifier` lookup.
        """
        return self.get_signal_by_pair_id(pair.internal_id)

    def get_signals_sorted_by_weight(self, reverse=True) -> Iterable[TradingPairSignal]:
        """Get the signals sorted by the weight.

        Return the highest weight first.
        """
        return sorted(self.signals.values(), key=lambda s: s.raw_weight, reverse=reverse)

    def get_debug_print(self) -> str:
        """Present the alpha model in a format suitable for the console."""
        buf = StringIO()
        print(f"Alpha model for {self.timestamp}, for USD {self.investable_equity:,} equity", file=buf)
        for idx, signal in enumerate(self.get_signals_sorted_by_weight(), start=1):
            print(f"   Signal {signal}", file=buf)
        return buf.getvalue()

    def get_allocated_value(self) -> USDollarAmount:
        """How much we have money allocated on signals."""
        return sum(s.position_target for s in self.signals.values())

    def has_any_signal(self) -> bool:
        """For this cycle, should we try to do any trades.

        Any of the signals have non-zero value

        :return:
            True if alpha model should attempt to do some trades on this timestamp/cycle.

            Trades could be still cancelled (zeroed out) by a risk model.
        """
        return any(s for s in self.signals.values() if s.signal != 0)

    def get_signal_count(self) -> int:
        """How many signals we have generated in this cycle."""
        return len([s for s in self.signals.values() if s.signal != 0])

    def has_any_position(self) -> bool:
        """For this cycle, are we going to do any trades.

        Some signals have :py:attr:`TradingSignal.position_target` set after the risk adjustments.

        :return:
            True if alpha model should attempt to do some trades on this timestamp/cycle.

            Trades could be still cancelled (zeroed out) by a risk model.
        """
        return any(s for s in self.signals.values() if s.position_target != 0)

    def is_rebalance_triggered(self) -> bool:
        """Did the consistency of the portfolio change enough in this cycle to do a rebalance.

        - Individual trades might be still considered individually too small to perform
        """
        assert self.max_position_adjust_usd is not None, "Call generate_rebalance_trades_and_triggers() first"
        if self.max_position_adjust_usd == 0:
            # No volatile signals
            return False
        assert self.position_adjust_threshold_usd, "Call generate_rebalance_trades_and_triggers() first"
        return self.max_position_adjust_usd >= self.position_adjust_threshold_usd

    def set_signal(
            self,
            pair: TradingPairIdentifier,
            alpha: float | np.float32,
            stop_loss: Percent | NoneType = None,
            take_profit: Percent | NoneType = None,
            trailing_stop_loss: Percent | NoneType = None,
            leverage: LeverageMultiplier | NoneType = None,
            ):
        """Set trading pair alpha to a value.

        If called repeatatle for the same trading pair,
        remember the last value.

        :param pair:
            Trading pair.

            Always the underlying spot pair.

        :param alpha:
            How much alpha signal this trading pair carries.

            Set to zero to have the pair excluded out after a risk assessment

        :param stop_loss:
            Stop loss threshold for this pair.

            As the percentage of the position value.

            `0.98` means 2% stop loss.

        :param take_profit:
            Stop loss threshold for this pair.

            As the percentage of the position value.

            `1.02` means 2% take profit.

        :param trailing_stop_loss:
            Trailing stop loss threshold for this pair.

            As the percentage of the position value.

            `0.98` means 2% trailing stop loss.

        :param leverage:
            Position leverage.

            Must be set for short and leveraged long.

            If not set assume spot.
        """

        assert pair.is_spot() or pair.is_vault(), f"Signals are tracked by their spot pairs. got {pair}"

        # Don't let Numpy values beyond this point, as
        # they cause havoc in serialisation
        if isinstance(alpha, np.float32):
            alpha = float(alpha)

        ignore_reason = pair.get_ignore_reason()
        if ignore_reason is not None and alpha != 0:
            # Ignored pairs are retained in the universe for their data,
            # but must not enter new positions. Zeroing the signal here still
            # allows any existing position to be exited through the old weights.
            logger.info(
                "set_signal(): pair %s is ignored (%s), forcing signal %s to zero",
                pair.get_ticker(),
                ignore_reason,
                alpha,
            )
            alpha = 0

        if alpha < 0:
            assert leverage is not None, f"Leverage must be set for short, received signal {alpha} for pair {pair.get_human_description(describe_type=True)}"

        if alpha == 0:
            # Zero signal.
            # Delete the pair from the signal mappings so that the pair so that it does not get any further computations
            if pair.internal_id in self.raw_signals:
                del self.raw_signals[pair.internal_id]

        else:
            signal = TradingPairSignal(
                pair=pair,
                signal=alpha,
                stop_loss=stop_loss,
                take_profit=take_profit,
                trailing_stop_loss=trailing_stop_loss,
                leverage=leverage,
            )
            self.raw_signals[pair.internal_id] = signal

    def set_old_weight(
            self,
            pair: TradingPairIdentifier,
            old_weight: float,
            old_value: USDollarAmount,
            old_synthetic_pair: TradingPairIdentifier,
            ):
        """Set the weights for the8 current portfolio trading positions before rebalance.

        :param pair:
            The spot pair we are trading.
        """

        assert pair is not None
        assert pair.is_spot() or pair.is_vault(), f"Expected spot pair, got {pair}"

        if pair.internal_id in self.signals:
            self.signals[pair.internal_id].old_weight = old_weight
            self.signals[pair.internal_id].old_value = old_value
            self.signals[pair.internal_id].old_pair = old_synthetic_pair
        else:
            self.signals[pair.internal_id] = TradingPairSignal(
                pair=pair,
                signal=0,
                old_weight=old_weight,
                old_value=old_value,
                old_pair=old_synthetic_pair,
                position_target=0.0,
            )

    def select_top_signals(
        self,
        count: int,
        threshold=0.0,
    ):
        """Chooses top signals.

        Choose trading pairs to the next rebalance by their signal strength.

        Sets :py:attr:`signals` attribute of the model

        Example:

        .. code-block:: python

            alpha_model.select_top_signals(
                count=5,  # Pick top 5 trading pairs
                threshold=0.01,  # Need at least 1% signal certainty to be eligible
            )

        :param count:
            How many signals to pick.

        :param threshold:
            If the raw signal value is lower than this threshold then don't pick the signal.

            .. note ::

                It's better to filter signals in your `decide_trades()` functinos
                before calling this, as this allows you have to different
                thresholds for long and short signals.

            Inclusive.

            `0.01 = 1%` signal strenght.
        """
        carry_forward_signals = [s for s in self.raw_signals.values() if s.carry_forward_position]
        filtered_signals = [
            s
            for s in self.raw_signals.values()
            if abs(s.signal) >= threshold and not s.carry_forward_position
        ]
        top_signals = heapq.nlargest(count, filtered_signals, key=lambda s: s.signal)
        self.signals = {s.pair.internal_id: s for s in top_signals}
        for signal in carry_forward_signals:
            self.signals[signal.pair.internal_id] = signal

    def _get_allocatable_signals(self) -> list[TradingPairSignal]:
        """Signals that compete for currently deployable capital."""
        return [s for s in self.signals.values() if not s.carry_forward_position]

    def _should_carry_forward_position(self, position) -> bool:
        """Should a position be pinned by ``carry_forward_non_redeemable_positions()``."""
        return True

    def carry_forward_non_redeemable_positions(
        self,
        position_manager: PositionManager,
        *,
        pending_deposits_already_deducted: bool = False,
    ) -> USDollarAmount:
        """Pin current non-redeemable positions at their marked value for this cycle.

        Covers two kinds of untradeable positions:

        - Positions whose async vault deposit/redeem request is awaiting settlement
          (ERC-7540/Ostium two-stage flow). The pinned value includes capital
          committed to a pending deposit request, which is not yet visible in
          :py:meth:`TradingPosition.get_value` (the position has no shares until
          the claim).

        - Positions the pricing model reports as non-redeemable this cycle
          (e.g. Hyperliquid lock-ups).

        :param position_manager:
            Supplies the portfolio and the decision time.
        :param pending_deposits_already_deducted:
            Set when sizing fresh trades from
            :py:func:`tradeexecutor.exchange_account.allocation.calculate_portfolio_target_value`,
            which already excludes committed deposit cash. Pinned targets still
            include all committed cash. The amount returned for a pending
            deposit position counts only the shares already held.
        :return:
            Locked value in US dollars to subtract from the portfolio target
            before allocating fresh capital.
        """
        locked_position_value = 0.0

        for position in position_manager.get_current_portfolio().open_positions.values():
            if not self._should_carry_forward_position(position):
                continue

            # The settlement check must run before the redemption check:
            # the base pricing model always reports can_redeem=True, and live
            # redemption checks may do RPC we can skip for pinned positions.
            if position.has_pending_vault_settlement():
                if getattr(position_manager, "recorder", None) is not None:
                    position_manager.record_vault_redemption_check(
                        position,
                        caller="alpha_model",
                        stage=RedemptionCheckStage.carry_forward,
                        result=None,
                    )
                held_value = position.get_value()
                pinned_value = held_value + position.get_vault_settlement_pending_value()
                signal = self.raw_signals.get(position.pair.internal_id)
                if signal is None:
                    self.set_signal(position.pair, pinned_value)
                    # set_signal() drops zero-valued signals - in that case the
                    # rebalance trade generator still skips the position.
                    signal = self.raw_signals.get(position.pair.internal_id)
                else:
                    signal.signal = pinned_value

                if signal is not None:
                    signal.carry_forward_position = True
                    signal.position_target = pinned_value
                    self._mark_signal_settlement_pending(signal, position)

                locked_position_value += held_value if pending_deposits_already_deducted else pinned_value
                continue

            redemption_result = self._check_redemption_for_position(
                position_manager,
                position,
                stage=RedemptionCheckStage.carry_forward,
            )
            if redemption_result.can_redeem:
                continue

            current_value = position.get_value()
            signal = self.raw_signals.get(position.pair.internal_id)
            if signal is None:
                self.set_signal(position.pair, current_value)
                # set_signal() drops zero-valued signals - in that case the
                # rebalance trade generator still skips the position.
                signal = self.raw_signals.get(position.pair.internal_id)
            else:
                signal.signal = current_value

            if signal is not None:
                signal.carry_forward_position = True
                signal.position_target = current_value
                self._mark_signal_cannot_redeem(
                    signal,
                    redemption_result,
                    current_value=current_value,
                )
            locked_position_value += current_value

        return locked_position_value

    def _mark_signal_settlement_pending(
        self,
        signal: "TradingPairSignal",
        position: TradingPosition,
    ) -> None:
        """Attach in-flight vault settlement diagnostics to a signal.

        Sets direction-aware dollar amounts so the alpha model diagnostics
        table shows what capital is queued in each direction. Never writes
        zero-valued keys.
        """
        signal.flags.add(TradingPairSignalFlags.settlement_pending)

        pending_deposit_usd = position.get_vault_settlement_pending_value()
        if pending_deposit_usd > 0:
            signal.other_data["pending_deposit_usd"] = pending_deposit_usd

        pending_redemption_usd = sum(
            abs(float(t.planned_quantity)) * float(t.planned_price or 0)
            for t in position.trades.values()
            if t.is_vault_settlement_in_flight() and t.is_sell()
        )
        if pending_redemption_usd > 0:
            signal.other_data["pending_redemption_usd"] = pending_redemption_usd

        logger.info(
            "SETTLEMENT_PENDING pair_ticker=%s position_id=%s pending_deposit_usd=%s pending_redemption_usd=%s",
            signal.pair.get_ticker(),
            position.position_id,
            pending_deposit_usd,
            pending_redemption_usd,
        )

    def _available_same_cycle_cash(self, position_manager: PositionManager) -> USDollarAmount:
        """Cash available to fund this cycle's buys, before same-cycle sell proceeds.

        Extracted as an overridable hook (behaviour-preserving) so a subclass such
        as ``PhaseAwareAlphaModel`` can widen the budget to include instantly
        redeemable queue-venue balance without reimplementing
        :py:meth:`_cap_buys_by_async_sell_proceeds`.
        """
        return position_manager.get_current_cash()

    def _cap_buys_by_async_sell_proceeds(
        self,
        position_manager: PositionManager,
        same_cycle_cash_buffer_usd: USDollarAmount = 0.0,
    ) -> None:
        """Do not fund this cycle's buys with proceeds of queued vault redemptions.

        Rebalance buys are financed by the rebalance sells executing first in
        the same cycle. A sell on an async (ERC-7540 / Ostium) vault only
        *requests* the redemption - the cash arrives cycles later - so its
        proceeds cannot fund this cycle's buys. Scale all buy adjustments down
        proportionally so they fit in the cash actually available: current
        cash plus synchronous sell proceeds. The withheld capital is
        redeployed by a later rebalance once the redemption settles.

        :param same_cycle_cash_buffer_usd:
            Extra same-cycle cash headroom to withhold from the buy budget. The
            synchronous sell proceeds here are mark-to-market, but execution
            realises slightly less (fees, price impact, raw-unit rounding, and
            cross-chain CCTP bridge floors), so scaling buys to exactly
            ``cash + synchronous sells`` can leave a cross-chain plan a few
            dollars short. The buffer keeps buys below realisable cash. Only bites
            when async proceeds constrain the cycle (this method already returns
            early otherwise).
        """
        async_sell_usd = 0.0
        sync_sell_usd = 0.0
        buy_usd = 0.0
        for s in self.iterate_signals():
            if s.position_adjust_ignored:
                continue
            adjust = s.position_adjust_usd
            if adjust < 0:
                # Shared classification: feature flags catch real async vaults; the
                # position's own settlement history catches vaults simulated as async
                # via a backtest delay override with no async metadata.
                is_async = position_manager.is_async_vault_sell_pair(
                    s.pair,
                    position_pair=s.synthetic_pair or s.pair,
                )
                if is_async:
                    async_sell_usd += -adjust
                else:
                    sync_sell_usd += -adjust
            elif adjust > 0:
                buy_usd += adjust

        if buy_usd <= 0 or async_sell_usd <= 0:
            return

        cash = self._available_same_cycle_cash(position_manager)
        # Withhold a same-cycle cash buffer: sync_sell_usd is mark-to-market, but
        # execution realises slightly less, so scaling buys to exactly cash +
        # sync sells can leave a cross-chain plan a few dollars short.
        budget = max(cash + sync_sell_usd - same_cycle_cash_buffer_usd, 0.0)
        if buy_usd <= budget:
            return

        scale = budget / buy_usd
        logger.info(
            "Buys of %f USD exceed the %f USD settling this cycle (cash %f + synchronous sells %f); "
            "%f USD of queued redemptions pays out only after settlement - scaling buys by %f",
            buy_usd,
            budget,
            cash,
            sync_sell_usd,
            async_sell_usd,
            scale,
        )
        for s in self.iterate_signals():
            if s.position_adjust_ignored or s.position_adjust_usd <= 0:
                continue
            s.position_adjust_usd *= scale
            s.flags.add(TradingPairSignalFlags.capped_by_pending_settlement_cash)

    def _resolve_pending_settlement_position(
        self,
        signal: TradingPairSignal,
        position_manager: PositionManager,
        current_positions: dict,
    ) -> TradingPosition | None:
        """Resolve the position whose pending vault settlement would block this signal.

        Mirrors the resolution in :py:meth:`_generate_signal_rebalance_trades`:
        prefer the already-resolved current position, fall back to a
        ``pending=True`` lookup so positions whose opening settlement is still
        in flight are found too.
        """
        settlement_position = current_positions.get(signal.pair.internal_id)
        if settlement_position is None:
            settlement_position = position_manager.get_current_position_for_pair(
                signal.synthetic_pair or signal.pair,
                pending=True,
            )
        return settlement_position

    def _is_full_close_target(self, signal: TradingPairSignal) -> bool:
        """Whether the target weight calls for closing the full available position.

        Sizing and trade generation share this threshold so the amount checked
        against the redemption floor matches the quantity the close would use.
        """
        return signal.normalised_weight == 0 or signal.normalised_weight < self.close_position_weight_epsilon

    def _is_full_close_intent(self, signal: TradingPairSignal) -> bool:
        """Does this signal intend to close an existing position completely?

        A close target can be a small non-zero weight because the concrete trade
        generator already treats every target below
        ``close_position_weight_epsilon`` as a full close.
        """
        return (
            signal.position_adjust_usd < 0
            and (signal.old_value or 0) > 0
            and self._is_full_close_target(signal)
        )

    def _get_sell_quantity_dust_epsilon(
        self,
        signal: TradingPairSignal,
        current_position: TradingPosition | None = None,
    ) -> Decimal:
        """Get the sell dust threshold in the same units as signal quantity."""
        pair = signal.synthetic_pair or signal.pair
        epsilon = get_close_epsilon_for_pair(pair)
        if not pair.is_hyperliquid_vault():
            return epsilon

        price = None
        if current_position is not None:
            price = current_position.get_current_price()
        elif signal.position_adjust_quantity:
            price = abs(signal.position_adjust_usd / signal.position_adjust_quantity)

        return convert_usd_close_epsilon_to_quantity(epsilon, price)

    def _classify_sell_execution(
        self,
        signal: TradingPairSignal,
        position_manager: PositionManager,
        current_positions: dict,
        redemption_results: dict,
        frozen_pairs: set,
        individual_rebalance_min_threshold: USDollarAmount,
        sell_rebalance_min_threshold: USDollarAmount | None,
    ) -> SellExecutionClassification:
        """Classify a sell once for both generation and cash funding.

        Softband-bypassed full closes execute, but their marked value is not
        spendable funding for same-cycle buys because HyperCore deliberately
        retains withdrawal safety margin and live equity can move.
        """
        if signal.position_adjust_usd >= 0:
            return SellExecutionClassification.skipped

        if position_manager.is_problematic_pair(signal.pair):
            return SellExecutionClassification.skipped

        if signal.pair in frozen_pairs:
            return SellExecutionClassification.skipped

        softband_bypassed = False
        if individual_rebalance_min_threshold:
            threshold = sell_rebalance_min_threshold or individual_rebalance_min_threshold
            if abs(signal.position_adjust_usd) < threshold:
                if not self._is_full_close_intent(signal):
                    return SellExecutionClassification.skipped
                softband_bypassed = True

        current_position = current_positions.get(signal.pair.internal_id)
        if signal.leverage is None:
            trade_quantity = abs(Decimal(str(signal.position_adjust_quantity)))
            dust_epsilon = self._get_sell_quantity_dust_epsilon(
                signal,
                current_position,
            )
            if trade_quantity <= dust_epsilon:
                return SellExecutionClassification.skipped

        settlement_position = self._resolve_pending_settlement_position(
            signal,
            position_manager,
            current_positions,
        )
        if settlement_position is not None and settlement_position.has_pending_vault_settlement():
            return SellExecutionClassification.skipped

        if current_position is not None:
            redemption_result = redemption_results.get(signal.pair.internal_id)
            if redemption_result is None:
                redemption_result = self._check_redemption_for_position(
                    position_manager,
                    current_position,
                    stage=RedemptionCheckStage.sell_rebalance,
                )
                redemption_results[signal.pair.internal_id] = redemption_result
            if not redemption_result.can_redeem:
                return SellExecutionClassification.skipped

        if softband_bypassed:
            return SellExecutionClassification.executes_without_same_cycle_funding
        return SellExecutionClassification.executes_and_funds

    def _will_sell_execute(
        self,
        signal: TradingPairSignal,
        position_manager: PositionManager,
        current_positions: dict,
        redemption_results: dict,
        frozen_pairs: set,
        individual_rebalance_min_threshold: USDollarAmount,
        sell_rebalance_min_threshold: USDollarAmount | None,
    ) -> bool:
        """Return whether the shared read-only sell classification executes."""
        classification = self._classify_sell_execution(
            signal,
            position_manager,
            current_positions,
            redemption_results,
            frozen_pairs,
            individual_rebalance_min_threshold,
            sell_rebalance_min_threshold,
        )
        return classification is not SellExecutionClassification.skipped

    def _is_executable_cash_spending_buy(
        self,
        signal: TradingPairSignal,
        position_manager: PositionManager,
        current_positions: dict,
        frozen_pairs: set,
        individual_rebalance_min_threshold: USDollarAmount,
        *,
        cache_deposit_check: bool = False,
    ) -> bool:
        """Check whether a buy will spend reserve cash.

        The gas gate can save the deposit result when evaluating a missing
        observation. Cash sizing and trade generation then reuse that check.
        """
        if signal.position_adjust_usd <= 0:
            return False

        if signal.leverage is not None:
            return False

        if signal.is_flipping():
            return False

        pair = signal.synthetic_pair or signal.pair
        if not (pair.is_spot() or pair.is_vault()):
            return False

        if position_manager.is_problematic_pair(signal.pair):
            return False

        if signal.pair in frozen_pairs:
            return False

        # Same gate semantics as _should_skip_signal_rebalance: falsy threshold disables.
        if individual_rebalance_min_threshold and signal.position_adjust_usd < individual_rebalance_min_threshold:
            return False

        # The early HyperCore gate and trade generation share this observation.
        # A second API read here could exclude a still-planned buy from its budget.
        deposit_check = signal.get_deposit_check_result(DepositCheckStage.buy_rebalance)
        if deposit_check is None and cache_deposit_check:
            deposit_check = position_manager.pricing_model.check_deposit(
                self.timestamp, signal.pair, stage=DepositCheckStage.buy_rebalance,
            )
            signal.set_deposit_check_result(deposit_check)
        if deposit_check is not None:
            if not can_interact_with_vault(signal.pair, deposit_check=deposit_check):
                return False
        elif not can_interact_with_vault(signal.pair, timestamp=self.timestamp, pricing_model=position_manager.pricing_model):
            return False

        settlement_position = self._resolve_pending_settlement_position(signal, position_manager, current_positions)
        if settlement_position is not None and settlement_position.has_pending_vault_settlement():
            return False

        return True

    def _cap_buys_by_realisable_sync_cash(
        self,
        position_manager: PositionManager,
        current_positions: dict,
        redemption_results: dict,
        frozen_pairs: set,
        individual_rebalance_min_threshold: USDollarAmount,
        sell_rebalance_min_threshold: USDollarAmount | None,
        sync_cash_headroom_usd: USDollarAmount,
    ) -> None:
        """Scale buys to cash plus sells that execute and release cash this cycle.

        This optional guard is deliberately read-only for excluded signals. A
        softband-bypassed full close can execute, but its marked proceeds do not
        fund a buy until settlement confirms the returned USDC.
        """
        sync_sell_usd = 0.0
        executable_buys = []
        for s in self.iterate_signals():
            if s.position_adjust_ignored:
                continue
            adjust = s.position_adjust_usd
            if adjust < 0:
                # Only unleveraged spot/vault sells release reserve linearly;
                # leveraged trims settle through collateral, not the reserve.
                if s.leverage is not None:
                    continue
                pair = s.synthetic_pair or s.pair
                if not (pair.is_spot() or pair.is_vault()):
                    continue
                # Async redemptions only enter a queue; their cash arrives in a
                # later cycle and was already the async cap's concern. Check this
                # before _will_sell_execute so we do not run a redemption check
                # (a live RPC) on a sell we are about to exclude anyway.
                if position_manager.is_async_vault_sell_pair(s.pair, position_pair=pair):
                    continue
                classification = self._classify_sell_execution(
                    s,
                    position_manager,
                    current_positions,
                    redemption_results,
                    frozen_pairs,
                    individual_rebalance_min_threshold,
                    sell_rebalance_min_threshold,
                )
                if classification is not SellExecutionClassification.executes_and_funds:
                    continue
                sync_sell_usd += -adjust
            elif adjust > 0:
                if self._is_executable_cash_spending_buy(
                    s,
                    position_manager,
                    current_positions,
                    frozen_pairs,
                    individual_rebalance_min_threshold,
                ):
                    executable_buys.append(s)

        buy_usd = sum(s.position_adjust_usd for s in executable_buys)
        if buy_usd <= 0:
            return

        cash = self._available_same_cycle_cash(position_manager)
        budget = max(cash + sync_sell_usd - sync_cash_headroom_usd, 0.0)
        if buy_usd <= budget:
            return

        scale = budget / buy_usd
        logger.info(
            "Synchronous buys of %f USD exceed the %f USD realisable this cycle "
            "(cash %f + executing synchronous sells %f - headroom %f), scaling buys by %f",
            buy_usd,
            budget,
            cash,
            sync_sell_usd,
            sync_cash_headroom_usd,
            scale,
        )
        for s in executable_buys:
            s.position_adjust_usd *= scale
            s.flags.add(TradingPairSignalFlags.capped_by_sync_cash)

    def _check_redemption_for_position(
        self,
        position_manager: PositionManager,
        position: TradingPosition,
        *,
        stage: RedemptionCheckStage,
    ) -> RedemptionCheckResult:
        """Check withdrawal eligibility and record the result if enabled.

        :param position_manager:
            Supplies the existing pricing model and optional decision recorder.
        :param position:
            Holding whose withdrawal limit the alpha model needs.
        :param stage:
            Decision stage consuming the result.
        :return:
            The pricing model's original eligibility result and USD limits.
        """
        result = position_manager.pricing_model.check_redemption(
            self.timestamp,
            position.pair,
            stage=stage,
            position=position,
        )
        # Record allowed and partially capped results as well as refusals.
        # Repeated checks may differ before the model emits its final signal.
        if getattr(position_manager, "recorder", None) is not None:
            position_manager.record_vault_redemption_check(
                position, caller="alpha_model", stage=stage, result=result,
            )
        return result

    def _mark_signal_cannot_redeem(
        self,
        signal: TradingPairSignal,
        redemption_result: RedemptionCheckResult,
        *,
        current_value: USDollarAmount | None,
    ) -> None:
        """Attach diagnostics and emit one searchable blocked-redemption log line."""
        signal.flags.add(TradingPairSignalFlags.cannot_redeem)
        signal.set_redemption_check_result(redemption_result)
        if "missed_redemption_usd" not in signal.other_data:
            if signal.position_adjust_usd < 0:
                signal.other_data["missed_redemption_usd"] = abs(signal.position_adjust_usd)
            elif current_value is not None:
                signal.other_data["missed_redemption_usd"] = float(current_value)

        logger.info(
            "REDEMPTION_DIAGNOSTIC stage=%s pair_ticker=%s vault_address=%s safe_address=%s reason_code=%s current_value=%s position_recorded_lockup_expires_at=%s user_lockup_expires_at=%s max_withdrawable=%s max_redemption=%s message=%s",
            redemption_result.stage.value,
            redemption_result.pair_ticker,
            redemption_result.vault_address,
            redemption_result.safe_address,
            redemption_result.reason_code.value if redemption_result.reason_code else None,
            current_value,
            redemption_result.position_recorded_lockup_expires_at,
            redemption_result.user_lockup_expires_at,
            redemption_result.max_withdrawable,
            redemption_result.max_redemption,
            redemption_result.message,
        )

    def _normalise_weights_simple(
        self,
        max_weight=1.0,
        max_weight_function: Callable[["TradingPairSignal"], float] | None = None,
    ):
        """Normalises position weights between 0 and 1.

        - Simple approach, do not deal with the US dollar size/liquidity risk
        """
        raw_weights = {
            s.pair.internal_id: s.raw_weight
            for s in self._get_allocatable_signals()
        }
        if len(raw_weights) == 0:
            for s in self.signals.values():
                if s.carry_forward_position:
                    s.normalised_weight = 0.0
            return
        normalised = normalise_weights(raw_weights)
        for pair_id, normal_weight in normalised.items():
            s = self.signals[pair_id]
            effective_max = max_weight
            if max_weight_function is not None:
                per_pair = max_weight_function(s)
                if per_pair is not None:
                    effective_max = per_pair
            s.normalised_weight = min(normal_weight, effective_max)

    def _normalise_weights_size_risk(
        self,
        max_weight=1.0,
        investable_equity: USDollarAmount | None = None,
        size_risk_model: SizeRiskModel | None = None,
        max_weight_function: Callable[["TradingPairSignal"], float] | None = None,
    ):
        """Normalises position weights between 0 and 1.

        - Calculate dollar based position sizes and limit them by liquidity if needed
        """

        assert type(max_weight) == float, f"Got {type(max_weight)} instead of float"
        if investable_equity is not None:
            assert type(investable_equity) == float, f"Got {type(investable_equity)} instead of float"

        raw_weights = {
            s.pair.internal_id: s.raw_weight
            for s in self._get_allocatable_signals()
        }
        if len(raw_weights) == 0:
            self.investable_equity = investable_equity
            self.accepted_investable_equity = 0.0
            self.size_risk_discarded_value = 0.0
            for s in self.signals.values():
                if s.carry_forward_position:
                    s.normalised_weight = 0.0
            return

        # First calculate raw normals
        normalised = normalise_weights(raw_weights)

        # We want to iterate from the largest signal to smallest,
        # as we redistribute equity we cannot allocate in larger positions
        normalised = Counter(normalised)

        # For each signal, check if it exceeds
        # US dollar based size risk bsaed on the current market conditions
        total_accetable_investments = 0
        equity_left = investable_equity

        total_missed_investments = 0

        for pair_id, normal_weight in normalised.most_common():

            # NOTE: Here we might have a conflict between given normal weight
            # and size risk, because size risk may overallocate to a position
            # if all positions are size-risked down
            s = self.signals[pair_id]

            assert s.old_weight is not None, f"TradingSignal.old_weight is not available: {s} - remember to call AlphaModel.update_old_weights()"

            assert s.raw_weight >= 0, "_normalise_weights_size_risk(): short or leverage not implemented"

            try:
                effective_max = max_weight
                if max_weight_function is not None:
                    per_pair = max_weight_function(s)
                    if per_pair is not None:
                        effective_max = per_pair
                concentration_capped_normal_weight = min(normal_weight, effective_max)

                if concentration_capped_normal_weight != normal_weight:
                    s.flags.add(TradingPairSignalFlags.capped_by_concentration)

            except TypeError as e:
                raise TypeError(f"Cannot min({normal_weight}, {effective_max})") from e

            asked_position_size = concentration_capped_normal_weight * equity_left
            size_risk = size_risk_model.get_acceptable_size_for_position(
                self.timestamp,
                s.pair,
                asked_position_size
            )

            if size_risk.capped:
                s.flags.add(TradingPairSignalFlags.capped_by_pool_size)

            total_missed_investments += (size_risk.asked_size - size_risk.accepted_size)

            logger.info(
                "Position size risk, pair: %s, asked: %s, accepted: %s, diagnostics: %s",
                s.pair,
                size_risk.asked_size,
                size_risk.accepted_size,
                size_risk.diagnostics_data,
            )

            s.position_size_risk = size_risk
            s.position_target = size_risk.accepted_size
            total_accetable_investments += size_risk.accepted_size

            # Distribute the remaining equity to other positions
            # in the rebalance if we could not fully allocate this one
            equity_left += (size_risk.asked_size - size_risk.accepted_size)

        # Store our risk adjusted sizes
        self.investable_equity = investable_equity
        self.accepted_investable_equity = total_accetable_investments
        self.size_risk_discarded_value = total_missed_investments

        # Recalculate normals based on size-risk adjusted USD values
        clipped_weights = {}
        for pair_id, normal_weight in normalised.items():
            s = self.signals[pair_id]
            clipped_weights[pair_id] = s.position_target / total_accetable_investments

        # Make sure we sum to 1.0, not over,
        # due to floating point issues
        clipped_weights = clip_to_normalised(clipped_weights)

        # Put clipped weights into the model
        for pair_id, normal_weight in clipped_weights.items():
            s = self.signals[pair_id]
            s.normalised_weight = normal_weight

        # Any remaining signal is set to zero
        for s in self.signals.values():
            if s.position_target is None:
                s.position_target = 0.0

    def _normalise_weights_size_risk_positions(
        self,
        max_positions: int,
        max_weight=1.0,
        investable_equity: USDollarAmount | None = None,
        size_risk_model: SizeRiskModel | None = None,
        epsilon_usd=5.0,
        max_weight_function: Callable[["TradingPairSignal"], float] | None = None,
        priority_pair_ids: set[int] | None = None,
    ):
        """Normalises position weights between 0 and 1.

        - Calculate dollar based position sizes and limit them by liquidity if needed
        """

        assert type(max_weight) == float, f"Got {type(max_weight)} instead of float"
        if investable_equity is not None:
            assert type(investable_equity) == float, f"Got {type(investable_equity)} instead of float"

        raw_weights = {
            s.pair.internal_id: s.raw_weight
            for s in self._get_allocatable_signals()
        }
        if len(raw_weights) == 0:
            self.investable_equity = investable_equity
            self.accepted_investable_equity = 0.0
            self.size_risk_discarded_value = 0.0
            for s in self.signals.values():
                if s.carry_forward_position:
                    s.normalised_weight = 0.0
            return

        remaining_weights = raw_weights.copy()
        equity_left = investable_equity
        total_accetable_investments = 0
        total_missed_investments = 0
        positions_accepted = 0
        invested = 0
        included_pair_ids = set()

        # logging.getLogger().setLevel(logging.INFO)

        logger.info("Total %d positions to consider for size risk adjustment", len(remaining_weights))

        while equity_left - epsilon_usd > 0 and len(remaining_weights) > 0 and positions_accepted < max_positions:
            # First calculate raw normals
            normalised = normalise_weights(remaining_weights)

            # We want to iterate from the largest signal to smallest,
            # as we redistribute equity we cannot allocate in larger positions
            normalised = Counter(normalised)
            priority_remaining = {
                pair_id: weight for pair_id, weight in normalised.items()
                if priority_pair_ids and pair_id in priority_pair_ids
            }
            # For each signal, check if it exceeds
            # US dollar based size risk bsaed on the current market conditions
            s: TradingPairSignal
            pair_id, weight = Counter(priority_remaining).most_common()[0] if priority_remaining else normalised.most_common()[0]

            # NOTE: Here we might have a conflict between given normal weight
            # and size risk, because size risk may overallocate to a position
            # if all positions are size-risked down
            s = self.signals[pair_id]

            assert s.old_weight is not None, f"TradingSignal.old_weight is not available: {s} - remember to call AlphaModel.update_old_weights()"
            assert s.raw_weight >= 0, "_normalise_weights_size_risk(): short or leverage not implemented"

            # Fund the priority tier to its existing concentration/size caps
            # first. Once exhausted, the ordinary proportional allocator uses
            # the remaining budget and weights without changing its caps.
            asked_position_size = equity_left if priority_remaining else equity_left * weight
            effective_max = max_weight
            if max_weight_function is not None:
                per_pair = max_weight_function(s)
                if per_pair is not None:
                    effective_max = per_pair
            max_concentrion_capped_size = effective_max * investable_equity

            if asked_position_size > max_concentrion_capped_size:
                asked_position_size = max_concentrion_capped_size
                s.flags.add(TradingPairSignalFlags.capped_by_concentration)

            size_risk = size_risk_model.get_acceptable_size_for_position(
                self.timestamp,
                s.pair,
                asked_position_size
            )

            if size_risk.capped:
                s.flags.add(TradingPairSignalFlags.capped_by_pool_size)

            total_missed_investments += (size_risk.asked_size - size_risk.accepted_size)

            s.position_size_risk = size_risk
            s.position_target = size_risk.accepted_size
            total_accetable_investments += size_risk.accepted_size

            # Distribute the remaining equity to other positions
            # in the rebalance if we could not fully allocate this one
            equity_left -= size_risk.accepted_size
            del remaining_weights[pair_id]

            logger.info(
                "Position size risk, pair: %s, asked: %s, accepted: %s, diagnostics: %s, equity left: %f, invested: %f",
                s.pair.base.token_symbol,
                size_risk.asked_size,
                size_risk.accepted_size,
                size_risk.diagnostics_data,
                equity_left,
                total_accetable_investments
            )
            positions_accepted += 1
            included_pair_ids.add(pair_id)

        # Store our risk adjusted sizes
        self.investable_equity = investable_equity
        self.accepted_investable_equity = total_accetable_investments
        self.size_risk_discarded_value = total_missed_investments

        logger.info(
            "Positions accepted: %d out of %d requested, total accepted %f out of %f",
            positions_accepted,
            max_positions,
            self.accepted_investable_equity,
            self.investable_equity
        )

        # Recalculate normals based on size-risk adjusted USD values
        clipped_weights = {}
        for pair_id in included_pair_ids:
            s = self.signals[pair_id]
            clipped_weights[pair_id] = s.position_target / total_accetable_investments if total_accetable_investments else 0.0

        # Make sure we sum to 1.0, not over,
        # due to floating point issues
        clipped_weights = clip_to_normalised(clipped_weights) if total_accetable_investments else clipped_weights

        # Put clipped weights into the model
        for pair_id, normal_weight in clipped_weights.items():
            s = self.signals[pair_id]
            s.normalised_weight = normal_weight

        # Any remaining signal is set to zero
        for s in self.signals.values():
            if s.position_target is None:
                s.position_target = 0.0

    def _normalise_weights_waterfall(
        self,
        max_positions: int,
        max_weight=1.0,
        investable_equity: USDollarAmount | None = None,
        size_risk_model: SizeRiskModel | None = None,
        epsilon_usd=5.0,
        max_protocol_weight: float | None = None,
        max_weight_function: Callable[["TradingPairSignal"], float] | None = None,
    ):
        """Normalises position weights between 0 and 1.

        - Max allocate to the first entry, and keep going down until everything is allocated
        """

        assert type(max_weight) == float, f"Got {type(max_weight)} instead of float"
        if investable_equity is not None:
            assert type(investable_equity) == float, f"Got {type(investable_equity)} instead of float"

        raw_weights = {
            s.pair.internal_id: s.raw_weight
            for s in self._get_allocatable_signals()
        }
        if len(raw_weights) == 0:
            self.investable_equity = investable_equity
            self.accepted_investable_equity = 0.0
            self.size_risk_discarded_value = 0.0
            for s in self.signals.values():
                if s.carry_forward_position:
                    s.normalised_weight = 0.0
            return

        remaining_weights = Counter(raw_weights)
        equity_left = investable_equity
        total_accetable_investments = 0
        total_missed_investments = 0
        positions_accepted = 0
        invested = 0
        included_pair_ids = set()

        # Per-protocol allocation tracking
        if max_protocol_weight is not None:
            assert 0 < max_protocol_weight <= 1.0, f"max_protocol_weight must be in (0, 1], got {max_protocol_weight}"
            max_protocol_budget = max_protocol_weight * investable_equity
        else:
            max_protocol_budget = None
        protocol_allocated: dict[str, float] = {}

        # logging.getLogger().setLevel(logging.INFO)

        logger.info("Total %d positions to consider for size risk adjustment", len(remaining_weights))

        while equity_left - epsilon_usd > 0 and len(remaining_weights) > 0 and positions_accepted < max_positions:

            # For each signal, check if it exceeds
            # US dollar based size risk bsaed on the current market conditions
            s: TradingPairSignal
            pair_id, weight = remaining_weights.most_common()[0]

            # NOTE: Here we might have a conflict between given normal weight
            # and size risk, because size risk may overallocate to a position
            # if all positions are size-risked down
            s = self.signals[pair_id]

            assert s.old_weight is not None, f"TradingSignal.old_weight is not available: {s} - remember to call AlphaModel.update_old_weights()"
            assert s.raw_weight >= 0, "_normalise_weights_size_risk(): short or leverage not implemented"

            asked_position_size = equity_left
            effective_max = max_weight
            if max_weight_function is not None:
                per_pair = max_weight_function(s)
                if per_pair is not None:
                    effective_max = per_pair
            max_concentrion_capped_size = effective_max * investable_equity

            if asked_position_size > max_concentrion_capped_size:
                asked_position_size = max_concentrion_capped_size
                s.flags.add(TradingPairSignalFlags.capped_by_concentration)

            # Cap by protocol allocation - risk of having too much allocation into a single vault protocol
            if max_protocol_budget is not None:
                protocol = _get_pair_protocol(s.pair)
                if protocol is not None:
                    already_allocated = protocol_allocated.get(protocol, 0.0)
                    remaining_budget = max_protocol_budget - already_allocated

                    if remaining_budget <= epsilon_usd:
                        # Protocol budget exhausted — skip and redistribute to other protocols
                        logger.info(
                            "Skipping %s: protocol %s budget exhausted (allocated %.2f / %.2f)",
                            s.pair.base.token_symbol,
                            protocol,
                            already_allocated,
                            max_protocol_budget,
                        )
                        s.flags.add(TradingPairSignalFlags.capped_by_protocol_allocation)
                        del remaining_weights[pair_id]
                        continue

                    if asked_position_size > remaining_budget:
                        asked_position_size = remaining_budget
                        s.flags.add(TradingPairSignalFlags.capped_by_protocol_allocation)

            size_risk = size_risk_model.get_acceptable_size_for_position(
                self.timestamp,
                s.pair,
                asked_position_size
            )

            if size_risk.capped:
                s.flags.add(TradingPairSignalFlags.capped_by_pool_size)

            total_missed_investments += (size_risk.asked_size - size_risk.accepted_size)

            s.position_size_risk = size_risk
            s.position_target = size_risk.accepted_size
            total_accetable_investments += size_risk.accepted_size

            # Distribute the remaining equity to other positions
            # in the rebalance if we could not fully allocate this one
            equity_left -= size_risk.accepted_size
            del remaining_weights[pair_id]

            # Update protocol budget tracker
            if max_protocol_budget is not None:
                protocol = _get_pair_protocol(s.pair)
                if protocol is not None:
                    protocol_allocated[protocol] = protocol_allocated.get(protocol, 0.0) + size_risk.accepted_size

            logger.info(
                "Position size risk, pair: %s, asked: %s, accepted: %s, diagnostics: %s, equity left: %f, invested: %f",
                s.pair.base.token_symbol,
                size_risk.asked_size,
                size_risk.accepted_size,
                size_risk.diagnostics_data,
                equity_left,
                total_accetable_investments
            )
            positions_accepted += 1
            included_pair_ids.add(pair_id)

        # Store our risk adjusted sizes
        self.investable_equity = investable_equity
        self.accepted_investable_equity = total_accetable_investments
        self.size_risk_discarded_value = total_missed_investments

        logger.info(
            "Positions accepted: %d out of %d requested, total accepted %f out of %f", 
            positions_accepted, 
            max_positions,
            self.accepted_investable_equity,
            self.investable_equity
        )

        # Recalculate normals based on size-risk adjusted USD values
        clipped_weights = {}
        for pair_id in included_pair_ids:
            s = self.signals[pair_id]
            clipped_weights[pair_id] = s.position_target / total_accetable_investments

        # Make sure we sum to 1.0, not over,
        # due to floating point issues
        clipped_weights = clip_to_normalised(clipped_weights)

        # Put clipped weights into the model
        for pair_id, normal_weight in clipped_weights.items():
            s = self.signals[pair_id]
            s.normalised_weight = normal_weight

        # Any remaining signal is set to zero
        for s in self.signals.values():
            if s.position_target is None:
                s.position_target = 0.0                                

    def normalise_weights(
        self,
        max_weight=1.0,
        investable_equity: USDollarAmount | None = None,
        size_risk_model: SizeRiskModel | None = None,
        max_positions: int | None = None,
        waterfall=False,
        max_protocol_weight: float | None = None,
        max_weight_function: Callable[["TradingPairSignal"], float] | None = None,
        priority_pair_ids: set[int] | None = None,
    ):
        """Normalise weights to 0...1 scale.

        - Apply different risk-adjustments for the normalised positions sizes,
          if given

        - After normalising, we can allocate the positionts `normalised_weight * portfolio equity`.

        - See also :py:mod:`tradeexecutor.strategy.size_risk_model` to set per-pair
          specific US dollar nominated settings for a position size

        :param max_weight:
            Do not allow equity allocation to exceed this % for a single asset.

            Set to 1.0 to no portfolio concentrated risk considered.

            This may happen if you have a portfolio of max assets of 10,
            but due to market conditions there is signal only for 1-2 pairs.
            `max_weight` caps the asset allocation, preventing too concentrated
            positions.

            When ``max_weight_function`` is given, this value is used as a
            fallback only for signals where the function returns ``None``.

        :param size_risk_model:
            Limit position sizes by the current market conditions.

            E.g. Do not allow large positions that exceed available lit liquidity.

        :param investable_equity:
            Only needed if `size_risk_model` is given.

        :param max_protocol_weight:
            Maximum share of the portfolio that can be allocated to positions
            belonging to a single vault protocol (e.g. ``0.40`` means 40 %).

            Only used with ``waterfall=True``. Caps the risk of having too much
            allocation into a single vault protocol (e.g. Hyperliquid).

            Set to ``None`` to disable (default).

        :param max_weight_function:
            Optional callable that returns the per-pair maximum concentration
            weight.  Receives a :py:class:`TradingPairSignal` and should return
            a ``float`` in (0, 1].  When provided, the returned value overrides
            ``max_weight`` for that signal.  Return ``None`` to fall back to the
            global ``max_weight``.

            Example – cap gold-tier vaults at 33 %, others at 10 %::

                def my_max_weight(signal):
                    addr = signal.pair.pool_address.lower()
                    return tier_map.get(addr, 0.10)

                alpha_model.normalise_weights(
                    max_weight=0.10,
                    max_weight_function=my_max_weight,
                    ...
                )

        :param priority_pair_ids:
            Fund these selected, allocatable pairs first, descending by raw
            weight, up to the same concentration and size-risk caps. Ordinary
            pairs then share the remaining budget proportionally to their raw
            weights. Concentration caps remain relative to the original budget.
            Requires ``size_risk_model``, ``max_positions`` and
            ``waterfall=False``. Empty/absent priority preserves normal sizing;
            this does not select members or override admission/locked positions.
        """

        if priority_pair_ids and (size_risk_model is None or max_positions is None or waterfall):
            raise ValueError("Priority allocation requires a size risk model, max_positions and waterfall=False")

        if not size_risk_model:
            # Easy path
            self._normalise_weights_simple(max_weight, max_weight_function=max_weight_function)
        else:
            # Thinking harder

            if waterfall:
                self._normalise_weights_waterfall(
                    max_positions=max_positions,
                    max_weight=max_weight,
                    investable_equity=investable_equity,
                    size_risk_model=size_risk_model,
                    max_protocol_weight=max_protocol_weight,
                    max_weight_function=max_weight_function,
                )
            elif max_positions is not None:
                # Method 1: weights normalised after TVL-based adjustment
                self._normalise_weights_size_risk_positions(
                    max_positions=max_positions,
                    max_weight=max_weight,
                    investable_equity=investable_equity,
                    size_risk_model=size_risk_model,
                    max_weight_function=max_weight_function,
                    priority_pair_ids=priority_pair_ids,
                )
            else:
                # Method 2: weights normalised before TVL-based adjustment
                self._normalise_weights_size_risk(
                    max_weight=max_weight,
                    size_risk_model=size_risk_model,
                    investable_equity=investable_equity,
                    max_weight_function=max_weight_function,
                )

        # Risk model zeroed out everything so something is likely wrong
        if self.has_any_signal() and not self.has_any_position():
            logger.warning(
                "normalise_weights() at %s had signal, but refuses to have any position target, all positions zeroed out by risk model",
                self.timestamp,
            )
            for s in self.signals.values():
                logger.warning("Signal %s", s)

    def cap_chain_allocation(
        self,
        max_weight_per_chain: float,
    ) -> None:
        """Cap the total normalised weight allocated to any single blockchain.

        Call after :py:meth:`normalise_weights`. Positions on over-allocated
        chains are proportionally scaled down. Freed weight stays as cash
        (no redistribution to other chains).

        :param max_weight_per_chain:
            Maximum share of the portfolio that can be allocated to positions
            on a single chain. E.g. ``0.33`` means 33 %.
        """
        from collections import defaultdict

        if not self.signals:
            return

        assert 0 < max_weight_per_chain <= 1.0, f"max_weight_per_chain must be in (0, 1], got {max_weight_per_chain}"

        # Group signals by chain
        chain_signals: dict[int, list[TradingPairSignal]] = defaultdict(list)
        for s in self.signals.values():
            chain_signals[s.pair.chain_id].append(s)

        # Sum normalised weights per chain
        chain_weights: dict[int, float] = {}
        for chain_id, signals in chain_signals.items():
            chain_weights[chain_id] = sum(s.normalised_weight for s in signals)

        # Scale down over-allocated chains
        any_capped = False
        for chain_id, chain_weight in chain_weights.items():
            if chain_weight > max_weight_per_chain:
                scale = max_weight_per_chain / chain_weight
                for s in chain_signals[chain_id]:
                    s.normalised_weight *= scale
                    if s.position_target is not None:
                        s.position_target *= scale
                    s.flags.add(TradingPairSignalFlags.capped_by_chain_allocation)

                logger.info(
                    "Chain %s allocation capped: %.2f%% -> %.2f%%",
                    chain_id,
                    chain_weight * 100,
                    max_weight_per_chain * 100,
                )
                any_capped = True

        # Update aggregate bookkeeping
        if any_capped and self.accepted_investable_equity is not None:
            old_accepted = self.accepted_investable_equity
            new_accepted = sum(
                s.position_target for s in self.signals.values()
                if s.position_target is not None
            )
            self.accepted_investable_equity = new_accepted
            discarded = old_accepted - new_accepted
            if self.size_risk_discarded_value is not None:
                self.size_risk_discarded_value += discarded
            else:
                self.size_risk_discarded_value = discarded

    def assign_weights(self, method=weight_by_1_slash_n):
        """Convert raw signals to their portfolio weight counterparts.

        Update :py:attr:`TradingPairSignal.raw_weight` attribute
        to our target trading pairs.

        :param method:
            What method we use to convert a trading signal to a portfolio weights
        """
        raw_signals = {s.pair.internal_id: s.signal for s in self.signals.values()}
        weights = method(raw_signals)
        for pair_id, raw_weight in weights.items():
            self.signals[pair_id].raw_weight = raw_weight

    def _count_position_in_old_weights(
        self,
        position: TradingPosition,
        ignore_credit: bool,
        portfolio_pairs: list[TradingPairIdentifier] | None,
    ) -> bool:
        """Whether an open position counts toward the alpha model's old weights.

        Extracted as an overridable hook (behaviour-preserving) so a subclass such
        as ``PhaseAwareAlphaModel`` can additionally exclude queue-venue positions
        (managed by YieldManager) *before* :py:meth:`set_old_weight` runs — a
        credit-supply venue would otherwise assert there, a vault venue would be
        sold to zero.
        """
        if position.pair.is_cctp_bridge():
            return False

        if ignore_credit and (position.is_credit_supply() or position.is_vault()):
            return False

        if portfolio_pairs and position.pair not in portfolio_pairs:
            return False

        return True

    def update_old_weights(
        self,
        portfolio: Portfolio,
        portfolio_pairs: list[TradingPairIdentifier] | None=None,
        ignore_credit=True,
        *,
        recorder: DecisionRecorder | None = None,
    ):
        """Update the old weights of the last strategy cycle to the alpha model.

        - Update % of portfolio weight of an asset

        - Update USD portfolio value of an asset

        :param portfolio_pairs:
            Only consider these pairs part of portifolio trading.

            You can use this to exclude credit positions from the portfolio trading.

        :param ignore_credit:
            Automatically ignore credit/vault yield positions.
        :param recorder:
            Active decision recorder. Records the USD value of each position
            included in the old weights, with its valuation time and state
            reference. Backtests normally leave this unset.
        """        
        # open positions we consider part of the alpha model: 
        # - exclude non-vault positions
        # - include only portfolio_pairs if given
        alpha_model_positions = []
        for position in portfolio.open_positions.values():
            if not self._count_position_in_old_weights(position, ignore_credit, portfolio_pairs):
                continue

            alpha_model_positions.append(position)

        # Include capital committed to pending async vault deposit requests:
        # the position has no shares until the claim, so get_value() alone
        # would report 0 and the next cycle would allocate the same capital twice.
        position_values = [
            (position, position.get_value() + position.get_vault_settlement_pending_value())
            for position in alpha_model_positions
        ]
        total = sum(value for _, value in position_values)

        if alpha_model_positions and total == 0:
            logger.warning(
                "Alpha model old weights resolve to zero portfolio equity at %s, setting old weights to zero for %d positions: %s",
                self.timestamp,
                len(alpha_model_positions),
                portfolio.open_positions.values(),
            )

        for position, value in position_values:
            weight = value / total if total > 0 else 0
            self.set_old_weight(
                position.pair.get_pricing_pair(),
                weight,
                value,
                position.pair,
            )
            if recorder is not None:
                # Record the same value that reached set_old_weight, including
                # committed settlement capital and holdings being closed.
                recorder.record(
                    "input",
                    "sizing_position_equity",
                    {"equity_usd": value, "valuation_at": position.last_pricing_at},
                    pair_key=(position.pair.pool_address or position.pair.base.address).lower(),
                    state_refs=[{"position_id": position.position_id}],
                )

    def calculate_weight_diffs(self) -> Dict[PairInternalId, float]:
        """Calculate how much % asset weight has changed between strategy cycles.

        :return:
            Pair id, weight delta dict
        """

        new_weights = {s.pair.internal_id: s.normalised_weight for s in self.signals.values()}
        existing_weights = {s.pair.internal_id: s.old_weight for s in self.signals.values()}

        # Check that both inputs are sane
        check_normalised_weights(new_weights)
        check_normalised_weights(existing_weights)

        diffs = {}
        for id, new_weight in new_weights.items():
            diffs[id] = new_weight - existing_weights.get(id, 0)

        # Refill gaps of old assets that did not appear
        # in the new portfolio
        for id, old_weight in existing_weights.items():
            if id not in diffs:
                # Sell all
                diffs[id] = -old_weight

        return diffs

    def calculate_target_positions(
        self,
        position_manager: PositionManager,
        investable_equity: USDollarAmount | None = None,
    ):
        """Calculate individual dollar amount for each position based on its normalised weight.

        - Sets the dollar value of the position

        - Adjusts the existing dollar value of positions

        - Map the signal to a trading pair (spot, synthetic short pair, etc.)

        :parma position_manager:
            Used to genenerate TradeExecution instances

        :param investable_equity:
            How much cash we have if we convert the whole portfolio to cash.

            Only needed to give now if size risk model not used with :py:meth:`normalise_weights`.
        """
        # dollar_values = {pair_id: weight * investable_equity for pair_id, weight in diffs.items()}

        # This can be set by normalise_weights() if size risk model is sued
        if self.investable_equity is None:
            self.investable_equity = investable_equity

        for s in self.iterate_signals():
            if s.carry_forward_position:
                s.position_target = s.old_value
                s.synthetic_pair = self.map_pair_for_signal(position_manager, s)
                s.position_adjust_usd = 0.0
                s.position_adjust_quantity = 0.0
                continue

            # Might have been calculated earlier in normalise_weights() with size risk model
            if s.position_target is None:
                assert investable_equity is not None, \
                    f"signal.position_target not set in AlphaModel.normalised_weights(). You need to give AlphaModel.calculate_target_positions(investable_equity)\n" \
                    f"Signal {s} lacks position_target\n"
                s.position_target = s.normalised_weight * investable_equity

            s.synthetic_pair = self.map_pair_for_signal(position_manager, s)

            if s.is_flipping():
                # When we go between short/long/spot
                # we close the previous position and the
                # adjust the full size of the new position
                s.position_adjust_usd = s.position_target
            else:
                #
                s.position_adjust_usd = s.position_target - s.old_value

                if s.position_adjust_usd < 0:
                    if s.pair.is_hyperliquid_vault():
                        # Hypercore sell quantity is derived later from the fresh
                        # position valuation and live redeemable amount.
                        s.position_adjust_quantity = 0.0
                    else:
                        # Decreasing positions by selling the token
                        # A lot of options here how to go about this.
                        # We might get some minor position size skew here because fees not included
                        # for these transactions
                        s.position_adjust_quantity = position_manager.estimate_asset_quantity(s.pair, s.position_adjust_usd)
                        assert type(s.position_adjust_quantity) == float

    def apply_no_trade_band(
        self,
        policy: NoTradeBandPolicy,
        portfolio_equity: USDollarAmount | None = None,
    ) -> list[TradingPairSignal]:
        """Suppress rebalance adjustments that fall inside the no-trade band.

        A no-trade band stops a portfolio trading every cycle as weights drift:
        an adjustment to an existing position smaller than the band is skipped
        and the position keeps its current size. The band can be a share of each
        position's own target or of whole-portfolio equity, and can differ for
        the whole portfolio, a category of vaults and a single vault; see
        :py:mod:`tradeexecutor.strategy.no_trade_band`.

        Call after :py:meth:`calculate_target_positions` and before
        :py:meth:`generate_rebalance_trades_and_triggers`. A phase-aware model
        calls this before ``apply_phase_aware_intent()``.

        An adjustment is suppressed when all of these hold:

        - the signal is not carried forward;
        - it adjusts an existing position: ``old_value > 0`` and
          ``position_target > 0``, so new entries always pass;
        - its weight is not below ``close_position_weight_epsilon``: trade
          generation closes such a position whatever the sign of its
          adjustment, so closes always pass;
        - the adjustment is non-zero and not already ignored;
        - the resolved rule applies to the adjustment's direction;
        - ``abs(position_adjust_usd)`` is strictly below the band.

        Suppression zeroes ``position_adjust_usd`` and
        ``position_adjust_quantity`` and sets ``position_adjust_ignored``.
        ``position_target`` is kept, so diagnostics still show the gap. The
        band applies to the requested adjustment; later cash caps can still
        shrink a surviving buy below it.

        :param policy:
            Rules at portfolio, category and vault level, built by the strategy.

        :param portfolio_equity:
            Whole-portfolio equity in USD. Needed only by rules using the
            ``portfolio_equity`` basis.

        :return:
            The signals whose adjustment was suppressed by this call.
        """
        assert isinstance(policy, NoTradeBandPolicy), f"Expected NoTradeBandPolicy, got {policy!r}"
        if portfolio_equity is not None:
            assert np.isfinite(portfolio_equity) and portfolio_equity >= 0, f"Bad portfolio_equity {portfolio_equity}"

        suppressed = []
        for signal in self.iterate_signals():
            assert signal.synthetic_pair is not None, \
                f"Call calculate_target_positions() before apply_no_trade_band(); {signal} has no mapped pair"

            if signal.carry_forward_position:
                continue

            if signal.position_adjust_ignored or signal.position_adjust_usd == 0:
                continue

            if not ((signal.old_value or 0) > 0 and (signal.position_target or 0) > 0):
                continue

            if signal.normalised_weight == 0 or signal.normalised_weight < self.close_position_weight_epsilon:
                continue

            assert signal.leverage is None and not signal.is_flipping(), \
                f"apply_no_trade_band() supports only unleveraged, non-flipping signals: {signal}"

            rule, level = policy.resolve(signal.pair)
            if not rule.applies_to(signal.position_adjust_usd):
                continue

            # A disabled rule has a zero band, which nothing is strictly below.
            band_usd = rule.calculate_band_usd(signal.position_target, portfolio_equity)
            if abs(signal.position_adjust_usd) >= band_usd:
                continue

            signal.other_data["no_trade_band"] = {
                "band_usd": float(band_usd),
                "basis": rule.basis.value,
                "pct": float(rule.pct),
                "level": level.value,
                "suppressed_adjust_usd": float(signal.position_adjust_usd),
            }
            signal.flags.add(TradingPairSignalFlags.inside_no_trade_band)
            signal.position_adjust_usd = 0.0
            signal.position_adjust_quantity = 0.0
            signal.position_adjust_ignored = True
            suppressed.append(signal)

        logger.info("No-trade band suppressed %d adjustment(s)", len(suppressed))
        return suppressed

    def map_pair_for_signal(
        self,
        position_manager: PositionManager,
        signal: TradingPairSignal,
    ) -> TradingPairIdentifier:
        """Figure out if we are going to trade spot, leveraged long, leveraged short."""

        underlying = signal.pair

        strategy_universe = position_manager.strategy_universe
        # Spot
        if signal.signal > 0:
            return underlying
        elif signal.signal < 0:
            return strategy_universe.get_shorting_pair(underlying)
        else:
            return underlying

    def _get_current_position_for_signal(
        self,
        position_manager: PositionManager,
        signal: TradingPairSignal,
    ):
        """Resolve the current position and populate signal profit diagnostics."""
        current_position = None
        if signal.old_pair:
            current_position = position_manager.get_current_position_for_pair(signal.old_pair)
            if current_position:
                signal.profit_before_trades = current_position.get_total_profit_usd()
                signal.profit_before_trades_pct = current_position.get_total_profit_percent()
            else:
                signal.profit_before_trades = 0
        return current_position

    def _should_skip_signal_rebalance(
        self,
        signal: TradingPairSignal,
        position_manager: PositionManager,
        frozen_pairs: set,
        individual_rebalance_min_threshold: USDollarAmount,
        sell_rebalance_min_threshold: USDollarAmount | None,
        current_position: TradingPosition | None = None,
    ) -> bool:
        """Handle early skip conditions before any rebalance trades are built."""
        if position_manager.is_problematic_pair(signal.pair):
            logger.warning("Skipping blacklisted pair: %s", signal.pair)
            return True

        if signal.pair in frozen_pairs:
            logger.warning("Does not generate trades for a pair with frozen positions: %s", signal.pair)
            return True

        if signal.position_adjust_usd == 0:
            signal.position_adjust_ignored = True
            return True

        # Tradable HyperCore buys already passed the early gate. Rechecking
        # after cash sizing could change the budget assumptions for this batch.
        if signal.position_adjust_usd > 0 and not signal.pair.is_hyperliquid_vault():
            deposit_check = signal.get_deposit_check_result(DepositCheckStage.buy_rebalance)
            if deposit_check is None:
                deposit_check = position_manager.pricing_model.check_deposit(
                    self.timestamp,
                    signal.pair,
                    stage=DepositCheckStage.buy_rebalance,
                )
            if not can_interact_with_vault(signal.pair, deposit_check=deposit_check):
                return self._on_deposit_window_closed(signal, position_manager, deposit_check)

        softband_bypassed = False
        if individual_rebalance_min_threshold:
            trade_size = abs(signal.position_adjust_usd)
            if signal.position_adjust_usd < 0:
                threshold = sell_rebalance_min_threshold or individual_rebalance_min_threshold
            else:
                threshold = individual_rebalance_min_threshold

            if trade_size < threshold:
                if not self._is_full_close_intent(signal):
                    logger.info("Individual trade size too small, trade size is %s, our threshold %s", trade_size, individual_rebalance_min_threshold)
                    signal.flags.add(TradingPairSignalFlags.individual_trade_size_too_small)
                    return True
                softband_bypassed = True

        if signal.leverage is None and signal.position_adjust_usd < 0:
            trade_quantity = abs(Decimal(str(signal.position_adjust_quantity)))
            dust_epsilon = self._get_sell_quantity_dust_epsilon(
                signal,
                current_position,
            )
            if trade_quantity <= dust_epsilon:
                logger.info(
                    "Individual trade quantity too small, trade quantity is %s, dust epsilon is %s",
                    trade_quantity,
                    dust_epsilon,
                )
                signal.flags.add(TradingPairSignalFlags.individual_trade_quantity_too_small)
                return True

        if softband_bypassed:
            signal.flags.add(TradingPairSignalFlags.full_close_softband_bypassed)
            signal.other_data["full_close_softband_bypassed"] = True

        return False

    def _gate_vault_buys_before_cash_checks(
        self,
        position_manager: PositionManager,
        frozen_pairs: set[TradingPairIdentifier],
        individual_rebalance_min_threshold: USDollarAmount,
    ) -> None:
        """Size or exclude vault buys before rebalance and cash calculations.

        ``generate_rebalance_trades_and_triggers()`` calls this after preparing
        position adjustments. It checks buys large enough to trade, saves the
        result on the signal, and applies any required live sizing limit.
        A blocked or oversized top-up could otherwise trigger the portfolio
        threshold or reduce cash allocated to other buys. Cash sizing reuses
        this result. The per-signal pass checks the remaining vault protocols.

        HyperCore buys always use the pricing model's check. In live trading,
        when the position manager reads live admission, other vault buys use
        :py:meth:`~tradeexecutor.strategy.pandas_trader.position_manager.PositionManager.check_vault_deposit`
        with the requested amount, so a paused or closed vault, an allow-list
        that excludes the Safe, or a guard that never registered the vault is
        refused here rather than after funding. Lighter pools keep their
        existing later check.

        :param position_manager:
            Supplies the live or historical pricing model for the decision.
        :param frozen_pairs:
            Pairs excluded from trading, whose permission need not be fetched.
        :param individual_rebalance_min_threshold:
            Buys smaller than this cannot become trades and need no API read.
        """
        for signal in self.iterate_signals():
            if signal.position_adjust_usd <= 0:
                continue
            pair = signal.pair
            live_evm_vault = uses_live_deposit_admission(position_manager, pair)
            if not (pair.is_hyperliquid_vault() or live_evm_vault):
                continue
            if individual_rebalance_min_threshold and signal.position_adjust_usd < individual_rebalance_min_threshold:
                continue
            if signal.pair in frozen_pairs or position_manager.is_problematic_pair(signal.pair):
                continue
            if live_evm_vault:
                # Known limitation: this runs before the cash caps, which can
                # shrink the buy, so a capacity refusal can reject an amount that
                # would have fitted after capping. To be tackled in the future if necessary.
                deposit_check = position_manager.check_vault_deposit(
                    pair,
                    # adjust_position() puts Decimal(dollar_delta) in the trade.
                    amount=Decimal(signal.position_adjust_usd),
                    stage=DepositCheckStage.buy_rebalance,
                )
            else:
                deposit_check = position_manager.pricing_model.check_deposit(
                    self.timestamp,
                    signal.pair,
                    stage=DepositCheckStage.buy_rebalance,
                )
            if deposit_check.can_deposit and deposit_check.requires_deposit_limit and not deposit_check.max_deposit:
                unknown = deposit_check.max_deposit is None
                reason = DepositBlockReason.unknown if unknown else DepositBlockReason.vault_max_deposit_zero
                deposit_check = replace(
                    deposit_check,
                    can_deposit=False,
                    reason_code=reason,
                    message="Current vault deposit limit is unavailable" if unknown else "Vault deposit limit is zero",
                    evidence_status=VaultClosureOutcome.unknown if unknown else VaultClosureOutcome.policy_blocked,
                    evidence_source="live_adapter",
                    evidence_reason=reason.value,
                )
            signal.set_deposit_check_result(deposit_check)
            if not can_interact_with_vault(signal.pair, deposit_check=deposit_check):
                if self._on_deposit_window_closed(signal, position_manager, deposit_check):
                    signal.position_adjust_usd = 0.0
                    signal.position_adjust_quantity = 0.0
                continue
            if not deposit_check.requires_deposit_limit:
                continue
            if signal.position_adjust_usd > deposit_check.max_deposit:
                logger.info("Capping deposit into %s from %.6f to %.6f USD", pair, signal.position_adjust_usd, deposit_check.max_deposit)
                signal.position_adjust_usd = deposit_check.max_deposit
                if individual_rebalance_min_threshold and signal.position_adjust_usd < individual_rebalance_min_threshold:
                    signal.flags.add(TradingPairSignalFlags.individual_trade_size_too_small)
                    signal.position_adjust_ignored = True
                    signal.position_adjust_usd = 0.0
                    signal.position_adjust_quantity = 0.0
                    continue
            self._skip_vault_signal_below_minimum(
                signal, position_manager, Decimal(signal.position_adjust_usd), is_buy=True,
            )

    def _on_deposit_window_closed(
        self,
        signal: TradingPairSignal,
        position_manager: PositionManager,
        deposit_check: DepositCheckResult,
    ) -> bool:
        """Handle a buy blocked by deposit permission or amount policy.

        Called by the early HyperCore check and the per-signal deposit check.
        Save the requested amount and reason before the caller clears the
        adjustment, so diagnostics can still show the missed allocation.

        :class:`~tradeexecutor.strategy.phase_aware.PhaseAwareAlphaModel` parks
        eligible deposits earlier in ``apply_phase_aware_intent()``. Any buy
        that reaches this method follows the normal skip behaviour.

        :param signal:
            Buy signal whose requested amount is still in ``position_adjust_usd``.
        :param position_manager:
            Current decision context, available to subclass implementations.
        :param deposit_check:
            Failed check to save with the signal.

        :return:
            ``True`` to skip this signal's rebalance for the cycle.
        """
        logger.info(
            "Skipping buy-side rebalance for %s because deposits are unavailable: %s",
            signal.pair,
            deposit_check.message,
        )
        signal.position_adjust_ignored = True
        signal.flags.add(TradingPairSignalFlags.cannot_deposit)
        signal.other_data["missed_deposit_usd"] = signal.position_adjust_usd
        # ``to_dict()`` retains enum instances. Store JSON primitives in
        # ``other_data`` because it is persisted as part of the signal state.
        signal.other_data["deposit_check"] = json.loads(deposit_check.to_json())
        signal.set_deposit_check_result(deposit_check)
        return True

    def _skip_vault_signal_below_minimum(
        self,
        signal: TradingPairSignal,
        position_manager: PositionManager,
        amount: Decimal,
        *,
        is_buy: bool,
    ) -> bool:
        """Record the minimum check and clear the adjustment if it was refused.

        :py:meth:`generate_rebalance_trades_and_triggers` uses this to avoid
        funding trades with a refused sale or building an undersized deposit.
        :py:meth:`~tradeexecutor.strategy.phase_aware.PhaseAwareAlphaModel.apply_phase_aware_intent`
        also uses it before reserving cash for a closed-window deposit.

        :param signal: Adjustment to annotate or clear.
        :param position_manager: Provides the pricing route for the current decision.
        :param amount: Positive denomination-token amount for a buy or shares for a sell.
        :param is_buy: Whether the adjustment deposits into the vault.
        :return: Whether the adjustment was refused and cleared.
        """
        pair = signal.synthetic_pair or signal.pair
        if not pair.is_vault():
            return False

        check = position_manager.pricing_model.check_vault_trade_minimum(pair, amount, is_buy=is_buy)
        if check is None:
            return False

        signal.other_data["vault_trade_minimum_reason_code"] = check.reason_code.value
        signal.other_data["vault_trade_minimum_reason"] = check.message
        if not check.is_refusal:
            return False

        logger.info("Skipping vault rebalance for %s: %s", pair, check.message)
        signal.flags.add(TradingPairSignalFlags.cannot_deposit if is_buy else TradingPairSignalFlags.cannot_redeem)
        missed_key = "missed_deposit_usd" if is_buy else "missed_redemption_usd"
        signal.other_data[missed_key] = abs(signal.position_adjust_usd)
        signal.position_adjust_ignored = True
        signal.position_adjust_usd = 0.0
        signal.position_adjust_quantity = 0.0
        return True

    def _gate_vault_sells_before_cash_checks(
        self,
        position_manager: PositionManager,
        current_positions: dict[PairInternalId, TradingPosition],
        redemption_results: dict[PairInternalId, RedemptionCheckResult],
        frozen_pairs: set[TradingPairIdentifier],
        individual_rebalance_min_threshold: USDollarAmount,
        sell_rebalance_min_threshold: USDollarAmount | None,
    ) -> bool:
        """Remove vault exits that cannot realise their expected cash.

        The cash caps must see the refused exit as zero. For a full close,
        use the same available share quantity as the position manager.

        :param position_manager: Positions and pricing for the current decision.
        :param current_positions: Positions keyed by signal pair id.
        :param redemption_results: Availability observations shared with trade generation.
        :param frozen_pairs: Pairs excluded from trading.
        :param individual_rebalance_min_threshold: General per-order USD threshold.
        :param sell_rebalance_min_threshold: Optional sell-specific USD threshold.
        :return: Whether a sized check reduced proposed sell funding.
        """
        sale_funding_reduced = False
        for signal in self.iterate_signals():
            position = current_positions.get(signal.pair.internal_id)
            if (
                signal.position_adjust_usd >= 0
                or signal.position_adjust_ignored
                or position is None
                or not position.pair.is_vault()
                or not self._will_sell_execute(
                    signal,
                    position_manager,
                    current_positions,
                    redemption_results,
                    frozen_pairs,
                    individual_rebalance_min_threshold,
                    sell_rebalance_min_threshold,
                )
            ):
                continue

            shares = (
                position.get_available_trading_quantity()
                if self._is_full_close_target(signal)
                else -Decimal(signal.position_adjust_quantity)
            )
            if shares <= 0:
                continue
            if self._skip_vault_signal_below_minimum(signal, position_manager, shares, is_buy=False):
                sale_funding_reduced = True
                continue
            result = position_manager.pricing_model.check_vault_redemption_amount(self.timestamp, position.pair, shares)
            if result is None:
                continue
            position_manager.record_vault_redemption_check(
                position, caller="alpha_model_sized_exit", stage=result.stage, result=result,
            )
            if not result.can_redeem:
                redemption_results[signal.pair.internal_id] = result
                self._mark_signal_cannot_redeem(signal, result, current_value=position.get_value())
                signal.position_adjust_usd = 0.0
                signal.position_adjust_quantity = 0.0
                signal.position_adjust_ignored = True
                sale_funding_reduced = True
            elif result.max_redemption is not None and result.max_redemption < float(shares):
                signal.other_data["reconciled_redemption_shares"] = str(result.max_redemption)
                # The sized ERC-4626 check uses share units. Budget only the
                # reconciled proceeds even if routing must close the position.
                signal.position_adjust_usd *= result.max_redemption / float(shares)
                signal.position_adjust_quantity = -result.max_redemption
                sale_funding_reduced = True
        return sale_funding_reduced

    def _prepare_hypercore_sell_signals(
        self,
        position_manager: PositionManager,
    ) -> tuple[
        dict[int, TradingPosition | None],
        dict[int, RedemptionCheckResult],
        dict[int, HypercorePositionReductionPlan],
    ]:
        """Refresh Hypercore sell signals before thresholds and cash checks."""
        current_positions: dict[int, TradingPosition | None] = {}
        redemption_results: dict[int, RedemptionCheckResult] = {}
        reduction_plans: dict[int, HypercorePositionReductionPlan] = {}

        for signal in self.iterate_signals():
            current_positions[signal.pair.internal_id] = self._get_current_position_for_signal(
                position_manager,
                signal,
            )

        for signal in self.iterate_signals():
            if not signal.pair.is_hyperliquid_vault():
                continue

            if signal.position_adjust_usd >= 0:
                continue

            current_position = current_positions[signal.pair.internal_id]
            if current_position is None:
                continue

            redemption_result = self._check_redemption_for_position(
                position_manager,
                current_position,
                stage=RedemptionCheckStage.sell_rebalance,
            )
            redemption_results[signal.pair.internal_id] = redemption_result

            if not redemption_result.can_redeem:
                signal.other_data["missed_redemption_usd"] = abs(signal.position_adjust_usd)
                signal.position_adjust_usd = 0.0
                signal.position_adjust_quantity = 0.0
                signal.position_adjust_ignored = True
                self._mark_signal_cannot_redeem(
                    signal,
                    redemption_result,
                    current_value=current_position.get_value(),
                )
                continue

            reduction_plan = position_manager.prepare_hypercore_position_reduction(
                current_position,
                signal.position_adjust_usd,
                redemption_result.max_redemption,
            )
            reduction_plans[signal.pair.internal_id] = reduction_plan
            signal.position_adjust_usd = reduction_plan.effective_marked_value_delta
            signal.position_adjust_quantity = reduction_plan.effective_quantity_delta

        return current_positions, redemption_results, reduction_plans

    @staticmethod
    def _record_hypercore_redemption_limit(close_trade: TradeExecution, redemption_result: RedemptionCheckResult | None) -> None:
        """Tell the CCTP planner how much a HyperCore full close can withdraw now.

        Routing refuses a close whose limit is within the accepted residual, but
        keeps the trades it would fund, so the planner must forecast no payout.
        """
        if close_trade.pair.is_hyperliquid_vault() and redemption_result is not None and redemption_result.max_redemption is not None:
            close_trade.other_data["hypercore_max_redemption_usd"] = str(redemption_result.max_redemption)

    def _generate_signal_rebalance_trades(
        self,
        signal: TradingPairSignal,
        position_manager: PositionManager,
        current_position,
        execution_context: ExecutionContext | None,
        redemption_result: RedemptionCheckResult | None = None,
        hypercore_reduction_plan: HypercorePositionReductionPlan | None = None,
    ) -> list[TradeExecution]:
        """Generate the concrete rebalance trades for a single signal."""
        position_rebalance_trades = []
        dollar_diff = signal.position_adjust_usd
        quantity_diff = signal.position_adjust_quantity
        value = signal.position_target
        underlying = signal.pair
        synthetic = signal.synthetic_pair

        # Never trade a position with an async vault deposit/redeem awaiting
        # settlement: a pending deposit has committed capital but no shares,
        # a pending redeem has its shares escrowed by the vault. This is a
        # safety net for strategies that do not pin such positions via
        # carry_forward_non_redeemable_positions(). Resolve the position
        # directly from the portfolio because signal.old_pair (and thus
        # current_position) is only populated when the strategy calls
        # update_old_weights(ignore_credit=False).
        settlement_position = current_position
        if settlement_position is None:
            settlement_position = position_manager.get_current_position_for_pair(
                synthetic or underlying,
                pending=True,
            )
        if settlement_position is not None and settlement_position.has_pending_vault_settlement():
            logger.info(
                "Skipping rebalance for %s because a vault settlement is pending on position #%d",
                settlement_position.pair,
                settlement_position.position_id,
            )
            signal.position_adjust_ignored = True
            signal.position_adjust_usd = 0.0
            signal.position_adjust_quantity = 0.0
            self._mark_signal_settlement_pending(signal, settlement_position)
            return position_rebalance_trades

        if (
            dollar_diff > 0
            and not self._is_full_close_target(signal)
            and (execution_context is None or execution_context.mode.is_live_trading())
            # This is the final adjustment after cash caps. Use the same
            # denomination amount adjust_position() would put in the trade,
            # including for a top-up of an otherwise large existing position.
            and self._skip_vault_signal_below_minimum(
                signal, position_manager, Decimal(dollar_diff), is_buy=True,
            )
        ):
            return position_rebalance_trades

        if current_position and dollar_diff < 0 and redemption_result is None:
            redemption_result = self._check_redemption_for_position(
                position_manager,
                current_position,
                stage=RedemptionCheckStage.sell_rebalance,
            )

        if current_position and dollar_diff < 0 and redemption_result and not redemption_result.can_redeem:
            logger.info(
                "Skipping sell-side rebalance for %s because the position is not redeemable yet",
                current_position.pair,
            )
            signal.position_adjust_ignored = True
            signal.other_data["missed_redemption_usd"] = abs(dollar_diff)
            signal.position_adjust_usd = 0.0
            signal.position_adjust_quantity = 0.0
            self._mark_signal_cannot_redeem(
                signal,
                redemption_result,
                current_value=current_position.get_value(),
            )
            return position_rebalance_trades

        if self._is_full_close_target(signal):
            if current_position:
                use_partial_hypercore_close = (
                    current_position.pair.is_hyperliquid_vault()
                    and hypercore_reduction_plan is not None
                    and not hypercore_reduction_plan.treat_as_full_close
                )
                if use_partial_hypercore_close:
                    logger.info(
                        "Planning a full Hypercore close with conservative first-stage funding because live redemption limits are binding: %s",
                        current_position,
                    )
                    conservative_reserve = abs(Decimal(str(hypercore_reduction_plan.effective_marked_value_delta)))
                    position_rebalance_trades += position_manager.close_position(
                        current_position,
                        TradeType.rebalance,
                        notes=f"Closing position in up to two protected HyperCore withdrawal legs: {signal}",
                        flags={TradeFlag.reduce},
                    )
                    assert len(position_rebalance_trades) == 1
                    close_trade = position_rebalance_trades[0]
                    close_trade.other_data["hypercore_first_stage_conservative_reserve_usd"] = str(
                        conservative_reserve
                    )
                    self._record_hypercore_redemption_limit(close_trade, redemption_result)
                    assert close_trade.closing
                    assert TradeFlag.close in close_trade.flags
                    assert TradeFlag.reduce in close_trade.flags
                    signal.position_id = current_position.position_id
                    signal.flags.add(TradingPairSignalFlags.closed)
                    signal.flags.add(TradingPairSignalFlags.close_position_weight_limit)
                    return position_rebalance_trades
                else:
                    logger.info("Closing the position fully: %s", current_position)
                    position_rebalance_trades += position_manager.close_position(
                        current_position,
                        TradeType.rebalance,
                        notes=f"Closing position, because the signal weight is below close position weight threshold: {signal}"
                    )
                    for close_trade in position_rebalance_trades:
                        self._record_hypercore_redemption_limit(close_trade, redemption_result)
                    if (
                        position_rebalance_trades
                        and "reconciled_redemption_shares" in signal.other_data
                    ):
                        close_trade, = position_rebalance_trades
                        planned_shares = abs(close_trade.planned_quantity)
                        redeemable_shares = Decimal(signal.other_data["reconciled_redemption_shares"])
                        if 0 < redeemable_shares < planned_shares:
                            # Keep the ledger close quantity for reconciliation.
                            # Cash and bridge planners use the reduced reserve.
                            close_trade.planned_reserve *= redeemable_shares / planned_shares
                    signal.position_id = current_position.position_id
                    signal.flags.add(TradingPairSignalFlags.closed)
                    signal.flags.add(TradingPairSignalFlags.close_position_weight_limit)
                    return position_rebalance_trades
            else:
                logger.info("Zero signal, but no position to close")
                signal.position_adjust_ignored = True
                signal.flags.add(TradingPairSignalFlags.close_position_weight_limit)
                return position_rebalance_trades
            signal.flags.add(TradingPairSignalFlags.close_position_weight_limit)

        if signal.is_flipping():
            logger.info("Alpha model signal flipping for %s: %s, new strength %f", signal.pair.get_pricing_pair().base.token_symbol, signal.get_flip_label(), signal.signal)
            old_position = position_manager.get_current_position_for_pair(signal.old_pair)
            if old_position:
                position_rebalance_trades += position_manager.close_position(
                    old_position,
                    TradeType.rebalance,
                    notes=f"Closing because switching between long/short for {signal}"
                )

        if signal.signal < 0:
            leverage = signal.leverage
            assert type(leverage) == float, f"Signal is short, but does not have a leverage multiplier set {signal}"

            if signal.is_flipping() or signal.is_new():
                position_rebalance_trades += position_manager.open_short(
                    underlying,
                    value=value,
                    leverage=leverage,
                    take_profit_pct=signal.take_profit,
                    stop_loss_pct=signal.stop_loss,
                    trailing_stop_loss_pct=signal.trailing_stop_loss,
                    notes="Rebalance opening a new short for signal {signal}",
                )
            else:
                position_rebalance_trades += position_manager.adjust_short(
                    current_position,
                    new_value=value,
                    notes=f"Rebalance existing short for signal: {signal} value: {value}",
                )
        elif signal.leverage is None:
            logger.info("Adjusting spot position")
            notes = ""
            if execution_context and execution_context.mode.is_live_trading():
                notes = f"Resizing position, trade based on signal: {signal} as {self.timestamp}"

            position_rebalance_trades += position_manager.adjust_position(
                synthetic,
                dollar_diff,
                quantity_diff,
                signal.normalised_weight,
                stop_loss=signal.stop_loss,
                take_profit=signal.take_profit,
                trailing_stop_loss=signal.trailing_stop_loss,
                override_stop_loss=self.override_stop_loss,
                notes=notes,
            )
        else:
            raise NotImplementedError(f"Leveraged long missing w/leverage {signal.leverage}, {signal.get_flip_label()}: {signal}")

        assert len(position_rebalance_trades) >= 1, "Assuming always on trade for rebalance"
        last_trade = position_rebalance_trades[0]
        assert last_trade.position_id
        signal.position_id = last_trade.position_id
        return position_rebalance_trades

    def _apply_vault_gas_budget(
        self,
        position_manager: PositionManager,
        budget: VaultGasBudget,
        quotes: VaultGasQuoteSnapshot,
        current_positions: dict,
        frozen_pairs: set[TradingPairIdentifier],
        individual_rebalance_min_threshold: USDollarAmount,
        *,
        buys_only: bool = False,
    ) -> None:
        """Suppress discretionary signals before they can fund or emit trades.

        :py:meth:`generate_rebalance_trades_and_triggers` calls this again for
        buys after cash sizing, when the final position may be smaller.

        :param position_manager: Provides current vault metadata for deselected holdings.
        :param budget: The strategy's caps and measured routes for this cycle.
        :param quotes: Prices captured once for the current decision cycle.
        :param current_positions: Holdings available for pending settlement checks.
        :param frozen_pairs: Pairs excluded from trading this cycle.
        :param individual_rebalance_min_threshold: Minimum executable buy in USD.
        :param buys_only: Recheck purchases after funding has been determined.
        """
        def is_executable_buy(signal: TradingPairSignal) -> bool:
            return self._is_executable_cash_spending_buy(
                signal, position_manager, current_positions, frozen_pairs,
                individual_rebalance_min_threshold, cache_deposit_check=True,
            )

        stage = "after_cash_cap" if buys_only else "before_cash_cap"
        for signal in self.iterate_signals():
            adjust = signal.position_adjust_usd
            pair = signal.synthetic_pair or signal.pair
            if not adjust or signal.position_adjust_ignored or signal.carry_forward_position or not pair.is_vault():
                continue
            full_close = self._is_full_close_target(signal)
            current_position = current_positions.get(signal.pair.internal_id)
            if full_close and current_position is None:
                continue

            is_sell = full_close or adjust < 0
            if is_sell and (
                buys_only or budget.round_trip_buys_only or signal.pair.internal_id in budget.mandatory_sell_pair_ids
            ):
                continue

            trade_size = abs(adjust)
            if full_close:
                trade_size = float(current_position.get_available_trading_quantity()) * current_position.get_current_price()

            if is_sell:
                # Deselected holdings enter the model from State. Prefer the
                # current universe observation when the vault is still listed.
                universe = position_manager.strategy_universe
                if universe is not None:
                    try:
                        current_pair = universe.get_pair_by_id(pair.internal_id)
                    except (PairMapEntryMissing, PairNotFoundError):
                        current_pair = None
                    if (
                        current_pair
                        and current_pair.chain_id == pair.chain_id
                        and current_pair.pool_address.lower() == pair.pool_address.lower()
                    ):
                        pair = current_pair

            self._check_vault_gas_allowance(
                signal, pair, budget, quotes,
                trade_size=trade_size,
                is_sell=is_sell,
                stage=stage,
                is_executable_buy=is_executable_buy,
            )

    def _check_vault_gas_allowance(
        self,
        signal: TradingPairSignal,
        pair: TradingPairIdentifier,
        budget: VaultGasBudget,
        quotes: VaultGasQuoteSnapshot,
        *,
        trade_size: USDollarAmount,
        stage: Literal["parking", "before_cash_cap", "after_cash_cap"],
        is_sell: bool = False,
        is_executable_buy: Callable[[TradingPairSignal], bool] | None = None,
    ) -> None:
        """Price the selected adjustment and record or suppress it on the signal.

        :py:meth:`tradeexecutor.strategy.alpha_model.AlphaModel._apply_vault_gas_budget`
        supplies sized trades for the rebalance.
        :py:meth:`tradeexecutor.strategy.phase_aware.PhaseAwareAlphaModel.apply_phase_aware_intent`
        supplies deferred deposits so an uneconomic deposit cannot reserve cash.

        :param signal: Sized adjustment to annotate and zero if over budget.
        :param pair: Vault pair carrying the route observations.
        :param budget: Enabled cap and expected routes for this cycle.
        :param quotes: Shared market prices or historical costs for this cycle.
        :param trade_size: USD value of the immediate adjustment.
        :param stage: Decision stage stored with the result.
        :param is_sell: Price a redemption against the original holding value.
        :param is_executable_buy: Optional executability check
            before using fallbacks for a buy. Deferred deposits already pass
            their own eligibility and minimum checks.
        """
        old_value = signal.old_value or 0
        # Cash caps change the adjustment while preserving the original target.
        position_size = old_value if is_sell else old_value + trade_size
        directions = ("exit",) if is_sell else ("entry",)
        if not is_sell and (budget.round_trip_buys_only or not old_value):
            directions = ("entry", "exit")

        allowance = budget.get_allowance(position_size)
        assert allowance is not None, "A gas budget needs an enabled cap"
        routes = budget.routes.get(signal.pair.internal_id, {})
        costs: dict[str, float] = {}
        unknown = {}
        known_cost = Decimal(0)
        for direction in directions:
            # Catalogue estimates are fixed by route and direction.
            # Only a live route quoter uses the adjustment amount.
            route_size = position_size if direction == "exit" and not is_sell else trade_size
            cost, reason = estimate_vault_gas_usd(pair, routes.get(direction), direction, quotes, trade_size=route_size)
            if cost is None:
                unknown[direction] = reason
            else:
                costs[direction] = float(cost)
                known_cost += cost

        estimated_cost = known_cost
        fallback = {}
        if unknown:
            # A closed or otherwise ineligible buy must not produce a
            # missing-gas warning simply because its data is incomplete.
            if not is_sell and is_executable_buy and not is_executable_buy(signal):
                return
            for direction, reason in tuple(unknown.items()):
                median_cost = estimate_protocol_median_gas_usd(pair, direction, quotes, route=routes.get(direction))
                if median_cost is None:
                    costs[direction] = 0.0
                    continue
                costs[direction] = float(median_cost)
                estimated_cost += median_cost
                fallback[direction] = reason
                unknown.pop(direction)
            if "vault_gas_budget" not in signal.other_data:
                logger.warning(
                    "Vault %s (%s:%s, %s) has unknown gas costs. Median used for %s. Zero used for %s",
                    pair.get_vault_name(), pair.chain_id, pair.pool_address, pair.get_vault_protocol(),
                    fallback or "none", unknown or "none",
                )

        blocked = estimated_cost > allowance
        reason_code = TradingPairSignalFlags.vault_gas_budget_exceeded.value if blocked else None
        reason = None
        if blocked:
            action = "redemption" if is_sell else "deposit"
            reason = (
                f"Estimated {' + '.join(directions)} gas ${estimated_cost:.6g} exceeds "
                f"the ${allowance:.6g} {action} allowance"
            )
        signal.other_data["vault_gas_budget"] = {
            "position_size_usd": position_size,
            "trade_size_usd": trade_size,
            "stage": stage,
            "allowance_usd": float(allowance),
            "entry_usd": costs.get("entry"),
            "exit_usd": costs.get("exit"),
            "estimated_usd": float(estimated_cost),
            "known_cost_usd": float(known_cost),
            "unknown": unknown,
            "protocol_median": fallback,
            "outcome": "suppressed" if blocked else "allowed",
            "reason_code": reason_code,
            "reason": reason,
        }
        if blocked:
            logger.info(
                "Skipping vault adjustment for %s (%s:%s) at %s [%s, %s]: %s "
                "(adjustment $%.2f, position $%.2f, unknown=%s, protocol_median=%s)",
                pair.get_ticker(), pair.chain_id, pair.pool_address, self.timestamp, stage, reason_code,
                reason, trade_size, position_size, unknown, fallback,
            )
            signal.flags.add(TradingPairSignalFlags.vault_gas_budget_exceeded)
            signal.position_adjust_usd = 0.0
            signal.position_adjust_quantity = 0.0
            signal.position_adjust_ignored = True

    def generate_rebalance_trades_and_triggers(
        self,
        position_manager: PositionManager,
        min_trade_threshold: USDollarAmount = 10.0,
        individual_rebalance_min_threshold: USDollarAmount = 0.0,
        use_spot_for_long=True,
        invidiual_rebalance_min_threshold=None,
        sell_rebalance_min_threshold=None,
        execution_context: ExecutionContext = None,
        same_cycle_cash_buffer_usd: USDollarAmount = 0.0,
        cap_buys_to_sync_cash: bool = False,
        sync_cash_headroom_usd: USDollarAmount = 0.0,
        vault_gas_budget: VaultGasBudget | None = None,
        vault_gas_quotes: VaultGasQuoteSnapshot | None = None,
    ) -> list[TradeExecution]:
        """Generate the trades that will rebalance the portfolio.

        This will generate

        - Sells for the existing assets

        - Buys for new assets or assets where we want to increase our position

        - Set up take profit/stop loss triggers for positions

        Example:

        .. code-block:: python

            trades = alpha_model.generate_rebalance_trades_and_triggers(
                position_manager,
                min_trade_threshold=parameters.rebalance_threshold_usd,  # Don't bother with trades under XXXX USD
                invidiual_rebalance_min_threshold=parameters.individual_rebalance_min_threshold_usd,
                sell_rebalance_min_threshold=parameters.sell_rebalance_min_threshold_usd,
                execution_context=input.execution_context,
            )

        :param position_manager:
            Portfolio of our existing holdings

        :param min_trade_threshold:
            Threshold for too small trades.

            If the notional value of a rebalance trade is smaller than this
            USD amount don't make a trade, but keep whatever
            position we currently we have.

            This is to prevent doing too small trades due to fuzziness in the valuations
            and calculations.

        :param individual_rebalance_min_threshold:
            If an invividual trade value is smaller than this, skip it.

        :param sell_rebalance_min_threshold:
            If an invividual sell trade value is smaller than this, skip it.

            If not given use ``individual_rebalance_min_threshold``.

            Should be lower value, as we want to make sure we do not skip sells that are supposed to release cash for our buys.

        :param use_spot_for_long:
            If we go long a pair, use spot.

            If set False, use leveraged long.

        :param execution_context:
            Needed to tune down print/log/state file clutter when backtesting thousands of trades.

        :param same_cycle_cash_buffer_usd:
            Same-cycle cash headroom to withhold when async (ERC-7540 / Ostium)
            redemptions force this cycle's buys to be funded from current cash plus
            synchronous sell proceeds only.

            The synchronous sell proceeds are estimated mark-to-market, but
            execution realises slightly less (fees, price impact, raw-unit
            rounding, and cross-chain CCTP bridge floors). Withholding this buffer
            keeps buys below the realisable same-cycle cash so a cross-chain plan
            does not come up a few dollars short. It applies when async sells
            constrain buying or when a refused live redemption triggers the
            synchronous cash cap. For cross-chain strategies pass the strategy's
            ``cross_chain_cash_buffer_usd``.

        :param cap_buys_to_sync_cash:
            Opt in to the synchronous cash reconciliation
            (:py:meth:`_cap_buys_by_realisable_sync_cash`): scale this cycle's
            spot/vault buys down so they fit current cash plus the synchronous
            sell proceeds that will *actually* be realised — excluding sells the
            generation loop is going to drop (e.g. trims below
            ``sell_rebalance_min_threshold``, which are only flagged and would
            otherwise be counted as phantom funding, overspending the reserve).

            Only plain long-only spot/vault strategies are supported (asserted);
            leveraged and flip signals size from ``position_target`` and are not
            reserve-linear. If a live minimum check refuses a redemption, this
            reconciliation also runs for reserve-linear buys without opt-in.

        :param sync_cash_headroom_usd:
            Margin withheld from the synchronous buy budget when
            ``cap_buys_to_sync_cash`` is enabled, covering the gap between
            mark-to-market sell proceeds and what execution realises (fees, price
            impact, raw-unit rounding). Ignored when ``cap_buys_to_sync_cash``
            is ``False``. An exit refused by the live venue minimum activates
            the same cash cap for unleveraged, non-flipping spot/vault buys
            even if the caller did not opt in. That case uses
            ``same_cycle_cash_buffer_usd`` as its headroom.

        :param vault_gas_budget:
            Optional investor gas budget for vault rebalances. An enabled
            budget requires synchronous cash reconciliation before the
            final buy check. The buy-only policy first checks gas after
            the portfolio threshold so a rejected buy cannot cancel an
            otherwise eligible reduction. The legacy policy can suppress
            redemptions before the threshold and cash reconciliation.

        :param vault_gas_quotes:
            Reusable quote snapshot for this decision cycle.

        :return:
            List of trades we need to execute to reach the target portfolio.
            The sells are sorted always before buys.
        """

        assert use_spot_for_long, "Leveraged long unsupported for now"

        gas_budget_enabled = vault_gas_budget is not None and (
            vault_gas_budget.max_bps is not None or vault_gas_budget.max_usd is not None
        )
        if gas_budget_enabled and (not cap_buys_to_sync_cash or vault_gas_quotes is None):
            raise ValueError("A vault gas budget requires synchronous cash capping and a cycle quote snapshot")
        if gas_budget_enabled and vault_gas_quotes.timestamp != self.timestamp:
            raise ValueError("Vault gas quotes must belong to this decision cycle")

        if invidiual_rebalance_min_threshold is not None:
            # Legacy typo fix
            individual_rebalance_min_threshold = invidiual_rebalance_min_threshold

        if sell_rebalance_min_threshold is None:
            sell_rebalance_min_threshold = invidiual_rebalance_min_threshold

        # Generate trades
        trades: List[TradeExecution] = []

        logger.info(
            "Generating alpha model rebalances. Before rebalance we have %d positions open. We got %d signals.",
            len(position_manager.state.portfolio.open_positions),
            len(self.signals),
        )

        if execution_context is None or execution_context.mode.is_live_trading():
            for signal in self.iterate_signals():
                if signal.pair.is_vault() and signal.position_adjust_usd > 0 and self._is_full_close_target(signal):
                    # The target weight defines the executable intent. Send
                    # the full exit through sizing, cash and gas checks.
                    position = self._get_current_position_for_signal(position_manager, signal)
                    signal.position_adjust_usd = -float(position.get_value()) if position else 0.0
                    signal.position_adjust_quantity = -float(position.get_available_trading_quantity()) if position else 0.0
        current_positions, redemption_results, reduction_plans = self._prepare_hypercore_sell_signals(position_manager)
        frozen_pairs = {p.pair for p in position_manager.state.portfolio.frozen_positions.values()}
        self._gate_vault_buys_before_cash_checks(position_manager, frozen_pairs, individual_rebalance_min_threshold)
        vault_sale_funding_reduced = False
        if execution_context is None or execution_context.mode.is_live_trading():
            vault_sale_funding_reduced = self._gate_vault_sells_before_cash_checks(
                position_manager,
                current_positions,
                redemption_results,
                frozen_pairs,
                individual_rebalance_min_threshold,
                sell_rebalance_min_threshold,
            )
        if gas_budget_enabled and not vault_gas_budget.round_trip_buys_only:
            self._apply_vault_gas_budget(
                position_manager, vault_gas_budget, vault_gas_quotes, current_positions,
                frozen_pairs, individual_rebalance_min_threshold,
            )

        #
        # Would the portfolio value change enough to justify the rebalance.
        # We calculate this by taking the highest adjust,
        # then either ignore or pass all trades.
        # We cannot ignore individual trades below threshold value,
        # because otherwise buys will fail if their corresponding sells are not triggered.
        #
        #
        # Example scenario where we need to look rebalances as whole:
        #
        # Alpha model for 2020-02-05 00:00:00, for USD 15,171.51501572989 investments
        #    Signal #1 Signal #226 pair:ETH-USDT old weight:0.6115 old value:9,275.537458605508 raw signal:32.2197 normalised weight:0.6444 new value:9,776.423836112543 adjust:500.8863775070349
        #    Signal #2 Signal #225 pair:BTC-USDT old weight:0.3885 old value:5,893.356489256234 raw signal:17.7803 normalised weight:0.3556 new value:5,395.091179617347 adjust:-498.26530963888763

        max_diff = max((abs(s.position_adjust_usd) for s in self.iterate_signals()), default=0)
        self.max_position_adjust_usd = max_diff
        self.position_adjust_threshold_usd = min_trade_threshold
        full_close_only = False
        if max_diff < min_trade_threshold:
            full_close_signals = [
                s for s in self.iterate_signals()
                if self._is_full_close_intent(s)
            ]
            if full_close_signals:
                full_close_only = True
                logger.info(
                    "Portfolio rebalance is below %f USD, but generating %d full close intent(s)",
                    min_trade_threshold,
                    len(full_close_signals),
                )
            else:
                logger.info(
                    "Total adjust difference is %f USD, our threshold is %f USD, ignoring all the trades",
                    max_diff,
                    min_trade_threshold,
                )
                for s in self.iterate_signals():
                    s.position_adjust_ignored = True
                    if TradingPairSignalFlags.vault_gas_budget_exceeded not in s.flags:
                        s.flags.add(TradingPairSignalFlags.max_adjust_too_small)
                return []

        if full_close_only:
            for signal in self.iterate_signals():
                if self._is_full_close_intent(signal):
                    continue
                signal.position_adjust_ignored = True
                # The portfolio-wide threshold normally suppresses the entire
                # cycle. When preserving a full close as its sole exception,
                # clear every other adjustment: later cash-cap and
                # trade-generation passes iterate all signals.
                signal.position_adjust_usd = 0.0
                signal.position_adjust_quantity = 0.0
                signal.flags.add(TradingPairSignalFlags.max_adjust_too_small)

        if gas_budget_enabled and vault_gas_budget.round_trip_buys_only:
            # Once the portfolio qualifies, exclude expensive buys before they
            # can take a share of the cash available to the other purchases.
            self._apply_vault_gas_budget(
                position_manager, vault_gas_budget, vault_gas_quotes, current_positions,
                frozen_pairs, individual_rebalance_min_threshold,
            )

        # Buys are normally financed by this cycle's sells executing first;
        # async vault redemptions only enter the queue and pay out cycles later,
        # so buys must fit in the cash that actually arrives this cycle.
        self._cap_buys_by_async_sell_proceeds(position_manager, same_cycle_cash_buffer_usd)

        if cap_buys_to_sync_cash:
            # Opt-in synchronous cash reconciliation (see method docstring): the
            # loop below drops some sells after buy sizing already assumed their
            # proceeds — scale buys to the sells that actually execute. Supported
            # scope is plain long-only spot/vault strategies; leveraged and flip
            # signals size from position_target and are not reserve-linear.
            # Supported scope: every reserve-spending buy must be an unleveraged,
            # non-flipping spot/vault buy that the cap can actually cap. A buy that
            # spends reserve but is neither spot nor vault (e.g. a credit supply)
            # would be excluded by _is_executable_cash_spending_buy yet still drain
            # the reserve uncapped, re-introducing the overspend — reject it here.
            assert all(
                s.position_adjust_usd <= 0
                or (
                    s.leverage is None
                    and not s.is_flipping()
                    and ((s.synthetic_pair or s.pair).is_spot() or (s.synthetic_pair or s.pair).is_vault())
                )
                for s in self.iterate_signals()
            ), "cap_buys_to_sync_cash supports only unleveraged, non-flipping spot/vault buys"

        if cap_buys_to_sync_cash or vault_sale_funding_reduced:
            # Even in a cycle with only synchronous sells, a refused exit
            # cannot fund a purchase. Reuse the cash reconciliation on the
            # remaining reserve-linear buys instead of resizing per venue.
            self._cap_buys_by_realisable_sync_cash(
                position_manager,
                current_positions,
                redemption_results,
                frozen_pairs,
                individual_rebalance_min_threshold,
                sell_rebalance_min_threshold,
                sync_cash_headroom_usd if cap_buys_to_sync_cash else same_cycle_cash_buffer_usd,
            )

        if gas_budget_enabled:
            self._apply_vault_gas_budget(
                position_manager, vault_gas_budget, vault_gas_quotes, current_positions,
                frozen_pairs, individual_rebalance_min_threshold, buys_only=True,
            )

        for signal in self.iterate_signals():

            dollar_diff = signal.position_adjust_usd

            underlying = signal.pair
            synthetic = signal.synthetic_pair

            # Do backtesting record keeping, so that
            # it is later easier to display alpha model thinking
            current_position = current_positions.get(signal.pair.internal_id)

            logger.info("Rebalancing %s, trading as %s, signal #%d, old position %s, old weight: %f, new weight: %f, size diff: %f USD",
                        underlying.base.token_symbol,
                        synthetic.base.token_symbol,
                        signal.signal_id,
                        current_position and current_position.pair or "-",
                        signal.old_weight,
                        signal.normalised_weight,
                        dollar_diff)

            if TradingPairSignalFlags.cannot_redeem in signal.flags and signal.position_adjust_usd == 0:
                logger.info(
                    "Skipping sell-side rebalance for %s because the position is not redeemable yet",
                    signal.pair,
                )
                continue

            if self._should_skip_signal_rebalance(
                signal,
                position_manager,
                frozen_pairs,
                individual_rebalance_min_threshold,
                sell_rebalance_min_threshold,
                current_position=current_position,
            ):
                continue

            position_rebalance_trades = self._generate_signal_rebalance_trades(
                signal,
                position_manager,
                current_position,
                execution_context,
                redemption_result=redemption_results.get(signal.pair.internal_id),
                hypercore_reduction_plan=reduction_plans.get(signal.pair.internal_id),
            )

            if position_rebalance_trades:
                trade_str = ", ".join(t.get_short_label() for t in position_rebalance_trades)
                logger.info("Rebalance trades generated for signal #%d for %s: %s", signal.signal_id, underlying.get_ticker(), trade_str)
            else:
                logger.info("No trades generated for: %s", underlying.get_ticker())

            # Include size risk info for diagnostics
            for t in position_rebalance_trades:
                t.position_size_risk = signal.position_size_risk

            trades += position_rebalance_trades

        trades.sort(key=lambda t: t.get_execution_sort_position())

        # Return all rebalance trades
        return trades

    def get_vault_gas_diagnostics(self, budget: VaultGasBudget) -> list[dict]:
        """Return the assessed signals for the strategy's saved cycle record.

        Call after :py:meth:`generate_rebalance_trades_and_triggers` to
        save the final assessments in the strategy's cycle state.

        :param budget: Decision budget with the route per pair and direction.
        :return: JSON-safe rows with route names, USD amounts and skip reasons.
        """
        return [
            {
                "timestamp": self.timestamp.isoformat(),
                "chain": int(signal.pair.chain_id),
                "address": signal.pair.pool_address.lower(),
                "vault": signal.pair.get_vault_name(),
                "routes": {
                    direction: route.route
                    for direction, route in budget.routes.get(signal.pair.internal_id, {}).items()
                },
                **signal.other_data["vault_gas_budget"],
            }
            for signal in self.iterate_signals()
            if "vault_gas_budget" in signal.other_data
        ]

    def get_missed_vault_events(self) -> list[dict]:
        """Return compact missed vault deposit/redemption diagnostics for this cycle."""
        rows = []
        for signal in self.iterate_signals():
            if not signal.pair.kind.is_vault():
                continue

            base_row = {
                "vault_name": signal.pair.get_vault_name() or signal.pair.get_ticker(),
                "pair_ticker": signal.pair.get_ticker(),
                "vault_address": signal.pair.pool_address,
            }

            minimum_reason_code = signal.other_data.get("vault_trade_minimum_reason_code")
            minimum_reason = signal.other_data.get("vault_trade_minimum_reason")
            missed_deposit_usd = signal.other_data.get("missed_deposit_usd")
            if missed_deposit_usd:
                deposit_check = next(
                    (result for result in reversed(signal.deposit_check_results) if not result.can_deposit),
                    None,
                )
                rows.append({
                    **base_row,
                    "event_type": "deposit",
                    "missed_usd": float(missed_deposit_usd),
                    "reason_code": minimum_reason_code or (deposit_check.reason_code.value if deposit_check and deposit_check.reason_code else None),
                    "reason_message": minimum_reason or (deposit_check.message if deposit_check else None),
                    "max_deposit": deposit_check.max_deposit if deposit_check else None,
                })

            missed_redemption_usd = signal.other_data.get("missed_redemption_usd")
            if missed_redemption_usd:
                rows.append({
                    **base_row,
                    "event_type": "redemption",
                    "missed_usd": float(missed_redemption_usd),
                    **({"reason_code": minimum_reason_code, "reason_message": minimum_reason} if minimum_reason else {}),
                })

        return rows

    def get_unallocatable_signals(self) -> list[dict]:
        """Return positive rebalance targets blocked by venue availability.

        The unallocatable weight is the blocked positive adjustment as a share of
        this cycle's investable equity. It deliberately differs from the signal's
        full target weight: an existing 5 % position targeted at 12 % has only
        7 % of the portfolio unallocatable.
        """
        if not self.investable_equity:
            return []

        rows = []
        for signal in self.iterate_signals():
            if TradingPairSignalFlags.cannot_deposit not in signal.flags:
                continue

            # Blocked HyperCore buys have a zero adjustment by this point.
            # Use the saved request to show how much allocation was rejected.
            unallocatable_usd = float(signal.other_data.get("missed_deposit_usd") or signal.position_adjust_usd)
            if unallocatable_usd <= 0:
                continue

            rows.append({
                "asset_label": signal.pair.get_chart_label(),
                "pair_ticker": signal.pair.get_ticker(),
                "vault_name": signal.pair.get_vault_name(),
                "vault_address": signal.pair.pool_address,
                "target_weight": signal.normalised_weight,
                "target_usd": signal.position_target,
                "unallocatable_weight": unallocatable_usd / self.investable_equity,
                "unallocatable_usd": unallocatable_usd,
            })

        return rows

    def get_flag_diagnostics_data(self) -> dict:
        """Get statistics explanation to add to the report of alpha model thinking.

        - See what diagnostics flags :py:class:`TradingPairSignalFlags` we have set on our generated signals

        :return:
            Dict of [flag, count]
        """

        result = Counter()

        for flag in TradingPairSignalFlags:
            for signal in self.signals.values():
                if flag in signal.flags:
                    result[flag] += 1

        return result



def format_signals(
    alpha_model: AlphaModel,
    signal_type: Literal["chosen", "all"] = "chosen",
    column_mode: Literal["spot", "leveraged"] = "spot",
    sort_key="Signal",
) -> pd.DataFrame:
    """Debug helper used to develop the strategy.

    Print the signal state to the logging output.

    Example:

    .. code-block:: python

        from tradeexecutor.strategy.alpha_model import format_signals

        alpha_model = state.visualisation.discardable_data["alpha_model"]

        print("Chossen signals")
        df = format_signals(alpha_model)
        display(df)

        print("All signals")
        df = format_signals(alpha_model, signal_type="all")
        display(df)

    :param signal_type:
        Show raw signals or only signals that survived filtering.

    :param column_mode:
        What columns include in the resulting table

    :return:
        DataFrame containing a table for signals on this cycle
    """

    data = []

    match signal_type:
        case "chosen":
            signals = alpha_model.signals.values()
        case "all":
            signals = alpha_model.raw_signals.values()
        case _:
            raise NotImplementedError()

    sorted_signals = sorted([s   for s in signals], key=lambda s: s.pair.base.token_symbol)
    has_gas_diagnostics = any("vault_gas_budget" in signal.other_data for signal in sorted_signals)
    # print(f"{timestamp} cycle signals")
    for s in sorted_signals:
        pair = s.pair
        synthetic_pair = s.synthetic_pair.get_ticker() if s.synthetic_pair else "-"
        asked_size = s.position_size_risk.asked_size if s.position_size_risk else "-"
        flags = ", ".join(f.value for f in s.flags)
        old_pair = s.old_pair.get_ticker() if s.old_pair else "-"
        pending_deposit_usd = s.other_data.get("pending_deposit_usd", "-")
        pending_redemption_usd = s.other_data.get("pending_redemption_usd", "-")
        # Phase-aware queue-venue diagnostics: cash deferred into the venue for a closed-window
        # deposit, and window-gated deposits/redemptions that could not execute this cycle.
        parked_usd = s.other_data.get("parked_usd", "-")
        waiting_deposit_usd = s.other_data.get("missed_deposit_usd", "-")
        waiting_redemption_usd = s.other_data.get("missed_redemption_usd", "-")
        blocked_deposit_check = next(
            (result for result in reversed(s.deposit_check_results) if not result.can_deposit),
            None,
        )
        deposit_block_reason = blocked_deposit_check.reason_code.value if blocked_deposit_check and blocked_deposit_check.reason_code else "-"
        deposit_block_message = blocked_deposit_check.message if blocked_deposit_check else "-"
        max_deposit = blocked_deposit_check.max_deposit if blocked_deposit_check else "-"

        match column_mode:
            case "leveraged":
                # Debug data for Aave shorts
                data.append({
                    "Pair": pair.get_ticker(),
                    "Signal": s.signal,
                    "Asked size": asked_size,
                    "Accepted size": s.position_target,
                    "Value adjust USD": s.position_adjust_usd,
                    "Norm. weights": s.normalised_weight,
                    "Old weight": s.old_weight,
                    "Flipping": s.get_flip_label(),
                    "Trade as": synthetic_pair,
                    "Old pair": old_pair,
                    "Flags": flags
                })
            case "spot":
                # Normal spot market portfolio construction
                data.append({
                    "Pair": pair.get_ticker(),
                    "Signal": s.signal,
                    "Asked size": asked_size,
                    "Accepted size": s.position_target,
                    "Value adjust USD": s.position_adjust_usd,
                    "Weights (raw)": s.raw_weight,
                    "Weights (norm/cap)": s.normalised_weight,
                    "Old weight": s.old_weight,
                    "Flipping": s.get_flip_label(),
                    "TVL": f"{s.get_tvl():.0f}",
                    "Pending deposit USD": pending_deposit_usd,
                    "Pending redemption USD": pending_redemption_usd,
                    "Parked USD": parked_usd,
                    "Waiting deposit USD": waiting_deposit_usd,
                    "Deposit block reason": deposit_block_reason,
                    "Deposit block message": deposit_block_message,
                    "Max deposit": max_deposit,
                    "Waiting redemption USD": waiting_redemption_usd,
                    "Flags": flags
                })
            case _:
                raise NotImplementedError(f"Unknown column mode {column_mode}")

        if has_gas_diagnostics:
            gas = s.other_data.get("vault_gas_budget", {})
            data[-1].update({
                "Gas estimate USD": gas.get("estimated_usd"),
                "Gas allowance USD": gas.get("allowance_usd"),
                "Gas check stage": gas.get("stage"),
                "Gas skip reason": gas.get("reason"),
            })

        #print(f"Pair: {pair.get_ticker()}, signal: {s.signal}")

    df = pd.DataFrame(data)
    if len(df) > 0:
        df = df.sort_values(by=[sort_key])
        df = df.set_index("Pair")
    return df


def calculate_required_new_cash(trades: list[TradeExecution]) -> USDollarAmount:
    """How much cash we need to cover the positions to run the rebalance.

    - Calculate the cash needed to open the positions

    - The cash can come from cash in hand,
      credit supply

    - We ignore: The closing of previous positions,
      as these asset sales will release new cash

    :return:
        The amount of cash needed from cash reserves or credit supplies
        to run the rebalance
    """

    assert all([t.is_spot() for t in trades]), "Shorts not supported yet"
    diff = sum([t.get_value() for t in trades])
    return diff
