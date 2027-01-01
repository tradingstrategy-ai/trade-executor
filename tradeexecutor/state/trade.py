"""Trade execution state info."""

import datetime
import enum
import logging
import pprint
from dataclasses import asdict, dataclass, field
from decimal import Decimal
from types import NoneType
from typing import List, Optional, Set

from dataclasses_json import dataclass_json
from eth_defi.tx import AssetDelta

from tradeexecutor.ethereum.revert import clean_revert_reason_message
from tradeexecutor.state.blockhain_transaction import BlockchainTransaction
from tradeexecutor.state.identifier import (AssetIdentifier,
                                            TradingPairIdentifier)
from tradeexecutor.state.loan import Loan
from tradeexecutor.state.size_risk import SizeRisk
from tradeexecutor.state.trigger import Trigger, TriggerType
from tradeexecutor.state.types import (BPS, LeverageMultiplier, Percent,
                                       USDollarAmount, USDollarPrice)
from tradeexecutor.strategy.trade_pricing import TradePricing
from tradeexecutor.utils.accuracy import QUANTITY_EPSILON

logger = logging.getLogger()


#: Execution-order bump for CCTP bridge-back sells (satellite -> primary hub).
#: Bridge-backs run after spot sells (-40M) but before bridge-outs, so they can
#: carry same-cycle satellite sell proceeds to the hub.
CCTP_BRIDGE_ORDER_BUMP = 30_000_000

#: Execution-order bump for CCTP bridge-out buys (primary hub -> satellite).
#: Bridge-outs run after bridge-backs (-30M) but before any buy (~0), so the
#: bridged capital lands on the satellite before same-cycle satellite buys spend it.
CCTP_BRIDGE_OUT_ORDER_BUMP = 20_000_000

VAULT_SETTLEMENT_REQUEST_RESERVE_KEY = "vault_settlement_request_reserve"
VAULT_SETTLEMENT_REQUEST_QUANTITY_KEY = "vault_settlement_request_quantity"
HYPERCORE_DEPOSIT_CAPITAL_AT_RISK_KEY = "hypercore_deposit_capital_at_risk"
HYPERCORE_STRANDED_USDC_KEY = "hypercore_stranded_usdc"
HYPERCORE_ACCOUNTING_RECONCILIATION_REQUIRED_KEY = "hypercore_accounting_reconciliation_required"


def has_unresolved_hypercore_accounting(trade: "TradeExecution") -> bool:
    """Check whether a trade still needs live HyperCore custody reconciliation.

    Old repaired trades retain ``hypercore_stranded_usdc`` as historical audit
    metadata. That key alone must not block a future start-up; an explicit
    capital-at-risk or reconciliation-required marker remains blocking even on
    a terminal trade, so moving its position to closed cannot hide it.

    :param trade: Trade whose persisted HyperCore markers are inspected.
    :return: Whether live custody needs reconciliation before normal trading.
    """
    metadata = trade.other_data or {}
    # A crash can precede the final stranded-capital checkpoint. These saved
    # settlement phases already prove that external effects need reconciliation.
    if metadata.get("hypercore_second_stage_status") in {
        "broadcast_pending", "broadcast_ambiguous", "receipt_confirmed",
        "verification_ambiguous",
    }:
        return True
    if metadata.get(HYPERCORE_DEPOSIT_CAPITAL_AT_RISK_KEY) is not None:
        return True
    if metadata.get(HYPERCORE_ACCOUNTING_RECONCILIATION_REQUIRED_KEY) is not None:
        return True
    return metadata.get(HYPERCORE_STRANDED_USDC_KEY) is not None and trade.get_status() != TradeStatus.repaired


class TradeType(enum.Enum):
    """What kind of trade execution this was."""

    #: A normal trade with strategy decision
    #:
    #: Trigger trades are also rebalances.
    #:
    rebalance = "rebalance"

    #: The trade was made because stop loss trigger reached
    stop_loss = "stop_loss"

    #: The trade was made because take profit trigger reached
    take_profit = "take_profit"

    #: Market limit position opening
    market_limit = "market_limit"

    #: This is an accounting counter trade to cancel a broken trade.
    #:
    #: - The original trade is marked as repaied
    #:
    #: - This trade contains any reverse accounting variables needed to fix the position total
    repair = "repair"

    #: Internal state balances are updated to match on-chain balances
    accounting_correction = "accounting_correction"

    #: Partial take profit, etc.
    flexible_trigger = "flexible_trigger"


class TradeStatus(enum.Enum):

    #: Trade has been put to the planning pipeline.
    #: The trade instance has been created and stored in the state,
    #: but no internal accounting changes have been made.
    planned = "planned"

    #: Trade has txid allocated.
    #: Any capital have been debited from the reserved and credited on the trade.
    started = "started"

    #: Trade has been pushed to the network
    broadcasted = "broadcasted"

    #: Trade was executed ok
    #: Any capital on sell transaction have been credited back to the reserves.
    success = "success"

    #: Trade was reversed e.g. due to too much slippage.
    #: Trade can be retries.
    failed = "failed"

    #: This trade was originally failed, but later repaired.
    #:
    #: A counter entry was made in the position and this trade was marked as repaired.
    repaired = "repaired"

    #: A virtual trade to reverse any balances of a repaired trade.
    #:
    repair_entry = "repair_entry"

    #: Trade is bound to triggers (like partial take profit)
    #: but all trigger was expired
    #:
    expired = "expired"

    #: CCTP bridge burn confirmed on source chain, receive pending on destination chain.
    #:
    #: The trade has a dedicated retry path and is not considered "unfinished"
    #: in the generic sense.
    #:
    cctp_in_transit = "cctp_in_transit"

    #: ERC-4626 vault deposit/redeem request confirmed, awaiting settlement.
    #:
    #: The trade has a dedicated retry path (settlement retry module) and
    #: is not considered "unfinished" in the generic sense.
    #:
    #: Used for async vaults like Ostium V1.5 and ERC-7540 (Lagoon).
    #:
    vault_settlement_pending = "vault_settlement_pending"


class TradeFlag(enum.Enum):
    """Trade execution flags.

    Added on :py:attr:`TradeExecution.flags` to give the execution
    more context about this trade.

    A trade can have multiple flags. E.g. ``open`` and ``increase`` should be always
    set together.
    """

    #: This trade opens a position
    open = "open"

    #: This trade closes a position
    close = "close"

    #: Increase existing position exposure
    increase = "increase"

    #: Reduce existing position exposure
    reduce = "reduce"

    #: This trade closes a last position in the protocol.
    #:
    #: Used to release collateral interest from Aave.
    #:
    close_protocol_last = "close_protocol_last"

    #: This is a test trade made when testing out trade executor infrastructure.
    #:
    #: The trade was performed by `perform-test-trade` command line command,
    #: not a strategy itself.
    #:
    #: Test trades should not count towards strategy success metrics.
    #:
    #:
    test_trade = "test_trade"

    #: This trade was executed only on a fork for vault-test-trade diagnostics.
    #:
    #: The dedicated vault-test state closes it before persistence; its recorded
    #: fork transactions must never be rebroadcast against a live chain.
    simulated = "simulated"

    #: This trade is a trigger order.
    #:
    #: Set when :py:attr:`TradeExecution.triggers` is filled
    #:
    triggered = "triggered"

    #: The trade was made to associate unknown tokens to a position
    #:
    missing_position_repair = "missing_position_repair"

    #: This trade is a partial take profit
    #:
    partial_take_profit = "partial_take_profit"

    #: This repair trade closes a later phantom Hypercore duplicate clone.
    #:
    #: Used by the Hypercore duplicate repair CLI to distinguish a synthetic
    #: duplicate-clone close from dust closes and other repair flows.
    hypercore_duplicate_close = "hypercore_duplicate_close"

    #: Movement of capital between a reserve and an external account.
    #:
    #: The trade is either an operator diagnostic or an automatic custody
    #: movement routed by a protocol-specific execution model.
    external_account_transfer = "external_account_transfer"

    #: Movement of capital between two external exchange accounts of one owner.
    #:
    #: The trade is a buy on the destination account position, funded from
    #: the source account rather than from reserves. It executes off-chain,
    #: has no blockchain transaction, and books the source account decrease
    #: as a balance update when it settles. Used for Lighter master to
    #: sub-account funding.
    internal_account_transfer = "internal_account_transfer"

    #: If there is an existing open position, do not try to match the trade for an open position.
    #:
    #: We trade by pair. If in same cycle we close and open position for the same pair, the trade
    #: would count against the closed pair and not correctly accounted for.
    #:
    #: This is for the case that we recall all Aave credit at the start of the cycle,
    #: then put it back at the end of the cycle.
    #:
    ignore_open = "ignore_open"


@dataclass_json
@dataclass()
class TradeExecution:
    """Trade execution tracker. 
    
    - One TradeExecution instance can only represent one swap

    Each trade has a reserve currency that we use to trade the token (usually USDC).

    Each trade can be

    - Buy: swap quote token -> base token

    - Sell: swap base token -> quote token

    When doing a buy `planned_reserve` (fiat) is the input. This yields to `executed_quantity` of tokens
    that may be different from `planned_quantity`.

    When doing a sell `planned_quantity` (token) is the input. This yields to `executed_reserve`
    of fiat that might be different from `planned_reserve.

    Trade execution has four states

    - Planning: The execution object is prepared

    - Capital allocation and transaction creation: We move reserve from out portfolio to the trade in internal accounting

    - Transaction broadcast: trade cannot be cancelled in this point

    - Resolving the trade: We check the Ethereum transaction receipt to see how well we succeeded in the trade

    There trade state is resolved based on the market variables (usually timestamps).
    """

    #: Trade id is unique among all trades in the same portfolio
    trade_id: int

    #: Position id is unique among all trades in the same portfolio
    position_id: int

    #: Spot, margin, lending, etc.
    trade_type: TradeType

    #: Which trading pair this trade was for
    pair: TradingPairIdentifier

    #: What was the strategy cycle timestamp for it was created.
    #:
    #: Naive UTC timestamp.
    #:
    #: If the trade was executed by a take profit/stop loss trigger
    #: then this is the trigger timestamp (not wall clock time)
    #:
    #: For live trading with `StrategyCycleTrigger.since_last_cycle_end`, this
    #: is normally the anchored logical cycle timestamp derived from the
    #: previous successful cycle end, not the actual completion time of the
    #: previous cycle.
    #:
    #: There is one documented exception for manual immediate runs:
    #: `trade_immediately` / `--run-single-cycle` may create the first forced
    #: live cycle with the current wall clock timestamp instead of an anchored
    #: `last_end + cycle_duration` value. After that cycle completes, the
    #: persisted cycle end timestamp becomes the new anchor and subsequent live
    #: cycles return to the normal anchored behaviour.
    #:
    #: Not available if the trade was done outside the strategy execution (manual trades, accounting corrections).
    #:
    #: See also
    #:
    #: - :py:attr:`started_at`
    #:
    #: - :py:meth:`get_execution_lag`
    #:
    #: - :py:meth:`get_decision_lag`
    #:
    opened_at: datetime.datetime | None

    #: Positive for buy, negative for sell.
    #:
    #: - Always accurately known for sells.
    #:
    #: - This can be zero for leveraged trades if
    #:   the trade only adjusts the collateral.
    #:
    planned_quantity: Decimal

    #: How many reserve tokens (USD) we use in this trade
    #:
    #: **For spot market**
    #:
    #: - Always a position number (only the sign of :py:attr:`planned_quantity` changes between buy/sell)
    #:
    #: - For buys, Always known accurately for buys.
    #:
    #: - For sells, an estimation based on :py:attr:`planned_price`
    #:
    #: Expressed in :py:attr:`reserve_currency`.
    #:
    #: **For leverage**
    #:
    #: - Positive: we need to move our reserves to collateral to increase margin
    #:
    #: - Negative: position exposure is reduced, so we need less collateral and are getting collateral back
    #:
    planned_reserve: Decimal

    #: What we thought the execution price for this trade would have been
    #: at the moment of strategy decision.
    #:
    #: This price includes any fees we pay for LPs,
    #: and should become executed_price if the execution is perfect.
    #:
    #: For the market price see :py:attr:`planned_mid_price`.
    planned_price: USDollarPrice

    #: Which reserve currency we are going to take.
    #: Note that pair.quote might be different from reserve currency.
    #: This is because we can do three-way trades like BUSD -> BNB -> Cake
    #: when our routing model supports this.
    reserve_currency: AssetIdentifier

    #: Taken route.
    #:
    #: This is set by :py:class:`GenericRouting`
    #: and allows match to trades to their taken routes
    #: after the trades have been executed.
    #:
    #: This is e.g. used when analysing the execution success of trades.
    #:
    #: The value of the string is one of the route names in py:class:`GenericRouting`.
    #: For single executer configuration, this value is left ``None``.
    #:
    route: str | None = None

    #: Execution specific flags.
    #:
    #: See :py:class:`TradeFlag` for info.
    #: Not available on legacy data.
    #:
    flags: Set[TradeFlag] | None = None

    #: Trigger type
    #:
    #: - Simulate market limit orders
    #:
    #: - Stop loss/take profit have hardcoded triggers
    #:   as they were developed before trigger data structure
    #:
    #: See :py:class:`TradeFlag` for info.
    #: Not available on legacy data.
    #:
    triggers: List[Trigger] | None = field(default_factory=list)

    #: What was the trigger that activated this trade.
    #:
    #: Other triggers will be moved to the expires list.
    #:
    activated_trigger: Trigger | None = None

    #: Trigger that have been phased out for this trade.
    #:
    expired_triggers: List[Trigger] | None = field(default_factory=list)

    #: Planned amount of reserve currency that goes in or out to collateral.
    #:
    #: - Negative if collateral is released and added to the reserves
    #:
    #: - Positive if reserve currency is added as the collateral
    #:
    #: This is different from :py:attr:`planned_reserve`,
    #: as any collateral adjustment is done after the trade has been executed,
    #: where as :py:attr:`planned_reserve` needs to be deposited
    #: before the trade is executed.
    #:
    #: Must be `None` for spot positions.
    #:
    planned_collateral_allocation: Optional[Decimal] = None

    #: Executed amount of collateral we spend for the debt token buyback
    #:
    #: See :py:attr:`planned_collateral_allocation` for details.
    #:
    executed_collateral_allocation: Optional[Decimal] = None

    #: Planned amount of collateral that we use to pay back the debt
    #:
    #: - Negative if collateral is spend to pay back the debt
    #:
    #: - Positive if reserve currency is added as the collateral
    #:
    #: Must be `None` for spot positions.
    #:
    planned_collateral_consumption: Optional[Decimal] = None

    #: Planned amount of collateral that we use to pay back the debt
    #:
    #: #: :py:attr:`planned_collateral_consumption` for details.
    #:
    executed_collateral_consumption: Optional[Decimal] = None

    #: What is the reserve currency exchange rate used for this trade
    #:
    #: - Access using :py:attr:`get_reserve_currency_exchange_rate`.
    #:
    #: - USDC/USD exchange rate.
    #:
    #: - If not set (legacy) assume 1.0 reset assets / USD
    #:
    reserve_currency_exchange_rate: Optional[USDollarPrice] = None

    #: What we thought was the mid-price when we made the decision to tale this trade
    #:
    #: This is the market price of the asset at the time of the trade decision.
    planned_mid_price: Optional[USDollarPrice] = None

    #: How much slippage we could initially tolerate,
    #: 0.01 is 1% slippage.
    planned_max_slippage: Optional[BPS] = None

    #: When this trade was decided
    #:
    #: Wall clock time.
    #:
    #: For backtested trades, this is always set to
    #: opened_at.
    started_at: Optional[datetime.datetime] = None

    #: How much reserves was moved on this trade before execution
    reserve_currency_allocated: Optional[Decimal] = None

    #: How much was allocated from a CCTP bridge position for this trade.
    #:
    #: Used for satellite chain trades that spend from bridge positions
    #: instead of from the source chain reserve.
    bridge_currency_allocated: Decimal | None = None

    #: When this trade entered mempool
    broadcasted_at: Optional[datetime.datetime] = None

    #: Timestamp of the block where the txid was first mined.
    #:
    #: For failed trades, this is not set until repaired,
    #: but instead we set :py:attr:`failed_at`.
    executed_at: Optional[datetime.datetime] = None

    #: The trade did not go through.
    #: The timestamp when we figured this out.
    failed_at: Optional[datetime.datetime] = None

    #: What was the actual price we received
    #:
    #: This may be `None` for even if :py:attr:`closed_at` is set.
    #: This is because invalid trades (execution failed) may be marked
    #: close.
    #:
    #: Set in :py:meth:`tradeexecutor.state.State.mark_trade_success`.
    #:
    executed_price: Optional[USDollarPrice] = None

    #: How much underlying token we traded, the actual realised amount.
    #: Positive for buy, negative for sell.
    #:
    executed_quantity: Optional[Decimal] = None

    #: How much reserves we spend for this traded, the actual realised amount.
    #:
    #: Always positive.
    #:
    #: - In the case of spot buy, this is how much reserve currency
    #:   we spent to buy tokens
    #:
    #: - In the case of sell, this is how much reserve currency
    #:   we will receive after the sell is closed
    #:
    executed_reserve: Optional[Decimal] = None

    #: Slippage tolerance for this trade.
    #:
    #: Examples
    #:
    #: - `None` - not set, legacy
    #:
    #: - `0`: no slippage toleranc allowed at all, used for credit supply
    #:
    #: - `0.01`: 1% slippage tolerance
    #:
    #: - `1`: no slippage tolerance. MEV bots can steal all your money
    #:
    #: We estimate `executed_quantity = planned_quantity * slippage_tolerance`.
    #: If any trade outcome exceeds the slippage tolerance the trade fails.
    #:
    #: If you are usinga vault-based trading, slippage tolerance must be always set
    #: to calculate the asset delta.
    #:
    #: See also :py:meth:`calculate_asset_deltas` and :py:attr:`price_impact_tolerance`.
    #:
    slippage_tolerance: Optional[Percent] = None

    #: Price-impact tolerance check used for this trade.
    #:
    #: No need to manually fill - automatically filled from `Parameters.max_price_impact`.
    #:
    #: Filled in by `post_process_trade_decision()`.
    #:
    #: See also :py:attr:`slippage_tolerance`.
    #:
    price_impact_tolerance: Optional[Percent] = None

    #: LP fee % recorded before the execution starts.
    #:
    #: Recorded as multiplier
    #:
    #: Not available in the case this is ignored
    #: in backtesting or not supported by routers/trading pairs.
    #:
    #: Used to calculate :py:attr:`lp_fees_estimated`.
    #:
    #: Sourced from Uniswap v2 router or Uniswap v3 pool information.
    #:
    fee_tier: Optional[float] = None

    #: LP fees paid, in terms of the amount in token
    #:
    #: The value is read back from the realised trade.
    #: LP fee is usually % of the trade. For Uniswap style exchanges
    #: fees are always taken from `amount in` token
    #: and directly passed to the LPs as the part of the swap,
    #: these is no separate fee information.
    lp_fees_paid: Optional[USDollarAmount] = None

    #: LP fees estimated in the USD
    #:
    #: This is set before the execution and is mostly useful
    #: for backtesting.
    lp_fees_estimated: Optional[USDollarAmount] = None

    #: What is the conversation rate between quote token and US dollar used in LP fee conversion.
    #:
    #: We set this exchange rate before the trade is started.
    #: Both `lp_fees_estimated` and `lp_fees_paid` need to use the same exchange rate,
    #: even though it would not be timestamp accurte.
    lp_fee_exchange_rate: Optional[USDollarPrice] = None

    #: USD price per blockchain native currency unit, at the time of execution
    #:
    #: Used for converting tx fees and gas units to dollars
    native_token_price: Optional[USDollarPrice] = None

    # Trade retries
    retry_of: Optional[int] = None

    #: Associated blockchain transaction details.
    #: Each trade contains 1 ... n blockchain transactions.
    #: Typically this is approve() + swap() for Uniswap v2
    #: or just swap() if we have the prior approval and approve does not need to be
    #: done for the hot wallet anymore.
    blockchain_transactions: List[BlockchainTransaction] = field(default_factory=list)

    #: Human readable notes about this trade
    #:
    #: Used to mark test trades from command line.
    #: Special case; not worth to display unless the field is filled in.
    #:
    #: See :py:meth:`add_note`.
    #:
    notes: Optional[str] = None

    #: Trade was manually repaired
    #:
    #: E.g. failed broadcast issue was fixed.
    #: Marked when the repair command is called.
    repaired_at: Optional[datetime.datetime] = None

    #: Which is the trade that this trade is repairing.
    #:
    #: This trade makes a opposing trade to the trade referred here,
    #: making accounting match again and unfreezing the position.
    #:
    #: For the repair trade
    #:
    #: - Strategy cycle is set to the original broken trade
    #:
    #: - Trade at ``repaired_trade_id`` may or may not have ``repaired_at`` set
    #:
    #: - This is used to mark position closed in accounting correction,
    #:   although the trade itself does not carry any value
    #:
    #: - **Not** set by `open_missing_position()`, instead :py:attr:`flags` is used
    #:
    #: - See :py:meth:`is_repair_trade`
    #:
    repaired_trade_id: Optional[int] = None

    #: Related TradePricing instance
    #:
    #: TradePricing instance can refer to more than one swap
    price_structure: Optional[TradePricing] = None

    #: TradePricing after the trade was executed.
    #:
    #: Collected by :py:class:`StrategyRunner` after all trades have been executed.
    #:
    #: Mostly interesting on failed trades, so we can diagnose why they might have failed
    #: due to slippage tolerance.
    #:
    #: For backtesting, this data is filled in, but is not meaningful.
    #:
    post_execution_price_structure: Optional[TradePricing] = None

    #: Cost of gas in terms of native token
    #:
    #: E.g. on Ethereum, this is the amount of ETH spent on gas
    cost_of_gas: Optional[Decimal] = None

    #: Amount sent into a HyperCore/HyperEVM bridge leg.
    #:
    #: Stored in the bridge asset's human units.  ``None`` means that this
    #: trade did not use a bridge leg, or that the live execution did not
    #: observe the amount reliably.
    bridge_input_amount: Decimal | None = None

    #: Amount received from a HyperCore/HyperEVM bridge leg.
    #:
    #: Stored in the bridge asset's human units. Deposit output is best-effort
    #: telemetry because the escrow confirmation poll has a tolerance.
    bridge_output_amount: Decimal | None = None

    #: Observed bridge fee, in :py:attr:`bridge_fee_asset` units.
    bridge_fee_amount: Decimal | None = None

    #: Asset in which :py:attr:`bridge_fee_amount` was paid, such as
    #: ``"USDC"`` or ``"HYPE"``.
    bridge_fee_asset: str | None = None

    #: Observed bridge fee converted to USD at execution time.
    bridge_fee_usd: float | None = None

    #: Measured HyperCore account activation fee charged to this trade, in USD.
    #: ``None`` when the post-activation spot balance has not caught up.
    account_activation_fee_usd: float | None = None

    #: Economic value lost while fully closing a HyperCore vault position.
    #:
    #: This is the signed value ``equity before - equity after - USDC received
    #: on HyperEVM - USDC bridge headroom left in spot``. Bridge fees are
    #: measured separately from the HyperCore spot balance delta and are not
    #: included in this amount. It is recorded only for a full close.
    hypercore_close_value_loss_usd: float | None = None

    #: State-schema compatibility alias for ``hypercore_close_value_loss_usd``.
    #:
    #: The cost report adds this field and ``bridge_fee_usd`` exactly once.
    hypercore_close_other_loss_usd: float | None = None

    #: HyperCore vault equity left after a full close, in USD/USDC.
    hypercore_close_residual_value_usd: float | None = None

    #: ``True`` when the applicable HyperCore cost observations for this
    #: trade were captured during live settlement.  Historic trades keep the
    #: default ``False`` and reports treat their costs as lower bounds.
    hypercore_cost_data_complete: bool = False

    #: The total porfolio value when this position was opened
    #:
    #: Used for risk metrics and other statistics.
    portfolio_value_at_creation: Optional[USDollarAmount] = None

    #: Leverage factor used when opening a position
    #:
    leverage: Optional[LeverageMultiplier] = None

    #: New position loan parameters that will become effective if this trade executes
    #:
    #: If the trade execution fails then the loan parameters do not change
    #:
    planned_loan_update: Optional[Loan] = None

    #: New position loan parameters that become effective if this trade executes
    #:
    #: Because of slippage, etc. this can differ from :py:attr:`planned_loan_update`
    #:
    executed_loan_update: Optional[Loan] = None

    #: Closing flag set on leveraged positions.
    #:
    #: After this trade is executed, any position
    #: collateral should return to the cash reserves.
    #:
    #: TODO: Remove. Moved to :py:attr:`flags`.
    #:
    closing: Optional[bool] = None

    #: How much interest we have claimed from collateral for this position.
    #:
    #: - For interest bearing positions, how much of accrued interest was moved to reserves in this trade.
    #:
    #: - Concerns only collateral, not borrow
    #:
    #: - Borrow interest is closed in the final trade (trade size == position quantity
    #:   == principal + interest)
    #:
    #: This is the realised interest. Any accured interest
    #: must be realised by claiming it in some trade.
    #: Usually this is the trade that closes the position.
    #: See `mark_trade_success` for the logic.
    #:
    #: Expressed in reserve tokens.
    #:
    #: See also :py:attr:`paid_interest`
    #:
    #: TODO This must be converted to planned_paid_interest / executed_paid_interest,
    #: because the actual amount may change after execution.
    #:
    claimed_interest: Optional[Decimal] = None

    #: How much interest this trade paid back on the debt.
    #:
    #: Expressed in base token quantity.
    #:
    #: This is used to mark the token debt in the last trade
    #: that closes a leveraged position.
    #:
    #: See also :py:attr:`claimed_interest`
    #:
    #: TODO This must be converted to planned_paid_interest / executed_paid_interest
    #: because the actual amount may change after execution.
    #:
    paid_interest: Optional[Decimal] = None

    #: The DEX name where this trade was executed.
    #:
    #: A human-readable debugging hint.
    #: :py:attr:`pair` will contain the exchange address itself.
    #:
    #: Optional, to be more used in the future versions.
    #:
    exchange_name: Optional[str] = None

    #: Trade size risking info.
    #:
    #: Cap the individual trade size.
    #:
    #: Store the estimation and diagnostics information
    #: that went to size risking of this trade.
    #:
    trade_size_risk: Optional[SizeRisk] = None

    #: Position size risking info.
    #:
    #: Cap the position size at the time when this trade was made.
    #:
    #: Store the estimation and diagnostics information
    #: that went to size risking of this trade.
    #:
    position_size_risk: Optional[SizeRisk] = None

    #: Trade was expired since all triggers were expired
    #:
    expired_at: Optional[datetime.datetime] = None

    #: CCTP bridge burn confirmed on source chain, receive pending on destination chain.
    #:
    cctp_in_transit_at: datetime.datetime | None = None

    #: ERC-4626 vault deposit/redeem request confirmed, awaiting settlement.
    #:
    vault_settlement_pending_at: datetime.datetime | None = None

    #: After the trade has been assigned to the execution, track
    #: it's execution sort index here.
    #:
    #:
    sort_index: Optional[int] = None

    #: Any other data that we want to store with this trade.
    #:
    #: E.g. alpha model and yield model data used to make the trade decision.
    #:
    other_data: dict = field(default_factory=dict)

    def __repr__(self) -> str:
        """Python debug string representation.

        See also

        - :py:meth:`get_action_verb`

        - :py:meth:`get_short_label`
        """
        label = self.get_action_verb()
        if self.is_spot():
            if self.is_buy():
                return f"<{label} #{self.trade_id} {self.planned_quantity} {self.pair.base.token_symbol} at {self.planned_price}, {self.get_status().name} phase>"
            else:
                return f"<{label} #{self.trade_id} {abs(self.planned_quantity)} {self.pair.base.token_symbol} at {self.planned_price}, {self.get_status().name} phase>"
        elif self.is_short():

                pair = self.pair
                underlying = self.pair.get_pricing_pair()

                return f"<{label} #{self.trade_id} \n" \
                       f"   {self.planned_quantity} {underlying.base.token_symbol} at {self.planned_price} USD, {self.get_status().name} phase\n" \
                       f"   collateral consumption: {self.planned_collateral_consumption} {pair.quote.token_symbol}, collateral allocation: {self.planned_collateral_allocation} {pair.quote.token_symbol}\n" \
                       f"   reserve: {self.planned_reserve}\n" \
                       f"   >"
        else:
            if self.is_buy():
                return f"<{label} #{self.trade_id} \n" \
                       f"   {self.planned_quantity} {self.pair.base.token_symbol} at {self.planned_price}, {self.get_status().name} phase\n" \
                       f"   >"
            else:
                return f"<{label} #{self.trade_id} \n" \
                       f"   {self.planned_quantity} {self.pair.base.token_symbol} at {self.planned_price}, {self.get_status().name} phase\n" \
                       f"   >"

    def __hash__(self):
        # TODO: Hash better?
        return hash(self.trade_id)

    def __eq__(self, other):
        """Note that we do not support comparison across different portfolios ATM."""
        assert isinstance(other, TradeExecution)
        return self.trade_id == other.trade_id

    def __setattr__(self, key, value):
        # Validator hack to locate some var set bugs
        # TODO: Remove later
        if key == "planned_loan_update":
            assert isinstance(value, (Loan, NoneType))
        self.__dict__[key] = value

    def __post_init__(self):

        assert self.trade_id > 0

        if self.trade_type != TradeType.repair and not self.is_credit_based() and not self.pair.is_exchange_account() and not self.pair.is_vault():
            # Leveraged trade can have quantity in zero,
            # if they just adjust the collateral amount.
            # Exchange account / vault trades start with zero quantity — the real
            # value is synced later from the exchange API or valuation model.
            assert self.planned_quantity != 0

            # TODO: We have additional check in open_position()
            assert abs(self.planned_quantity) > QUANTITY_EPSILON, f"We got a planned quantity that does not look like a good number: {self.planned_quantity}, trade is: {self}"

        assert self.planned_price > 0

        if not self.is_credit_based():
            assert self.planned_reserve >= 0, "Spot market trades must have planned reserve position"

        assert type(self.planned_price) in {float, int}, f"Price was given as {self.planned_price.__class__}: {self.planned_price}"
        assert self.opened_at.tzinfo is None, f"We got a datetime {self.opened_at} with tzinfo {self.opened_at.tzinfo}"

        if self.slippage_tolerance:
            # Hardcoded sanity check
            assert self.slippage_tolerance < 0.33, f"Cannot set slippage tolerance more than 33%, got {self.slippage_tolerance} for {self.pair}, trade id {self.trade_id}"
        
    @property
    def strategy_cycle_at(self) -> datetime.datetime:
        """Alias for :py:attr:`opened_at`.

        - Get the timestamp of the strategy cycle this trade is related to

        - If this trade is outside the strategy cycle, then it is wall clock time
        """
        return self.opened_at

    def get_action_verb(self) -> str:
        """What is the action verb for this trade.

        Used to build human readable output.

        See also

        - :py:meth:`__repr__`

        - :py:meth:`get_short_label`
        """
        is_external_account_transfer = (
            self.pair.is_exchange_account()
            and self.is_external_account_transfer()
        )
        if is_external_account_transfer:
            if self.is_buy():
                return "Deposit to external account"
            return "Withdraw from external account"
        elif self.is_internal_account_transfer():
            return "Transfer between external accounts"
        elif self.pair.is_cctp_bridge():
            if self.is_buy():
                return "Bridge out"
            else:
                return "Bridge back"
        elif self.is_spot():
            if self.is_buy():
                return "Buy"
            else:
                return "Sell"
        elif self.is_short():
            if self.planned_quantity < 0:
                return "Increase short"
            else:
                if self.closing:
                    return "Close short"
                else:
                    return "Reduce short"
        elif self.is_credit_supply():
            if self.is_buy():
                return "Supply credit"
            else:
                return "Recall credit"
        elif self.is_repair_trade():
            # Bookkeeping counter-trade of an exchange-account transfer.
            return "Repair"
        else:
            raise AssertionError(f"Could not figure out action verb")

    def get_short_label(self) -> str:
        """Get action + token + trade id label.

        See also

        - :py:meth:`__repr__`

        - :py:meth:`get_action_verb`
        """
        if self.pair.is_exchange_account():
            return f"{self.get_action_verb()} #{self.trade_id}"
        pricing_pair = self.pair.get_pricing_pair()
        if pricing_pair:
            token = pricing_pair.base.token_symbol
        else:
            # Credit supply
            token = self.pair.base.token_symbol
        verb = self.get_action_verb()
        return f"{verb} {token} #{self.trade_id}"

    def pretty_print(self) -> str:
        """Get diagnostics output for the trade.

        Use Python `pprint` module.
        """
        d = asdict(self)
        return pprint.pformat(d)

    def get_debug_dump(self) -> str:
        """Return class contents for logging.

        :return:
            Indented JSON-like content
        """
        return pprint.pformat(asdict(self), width=160)

    def get_human_description(self) -> str:
        """User friendly description for this trade"""
        if self.is_buy():
            return f"Buy {self.planned_quantity} {self.pair.base.token_symbol} <id:{self.pair.base.internal_id}> at {self.planned_price}"
        else:
            return f"Sell {abs(self.planned_quantity)} {self.pair.base.token_symbol} <id:{self.pair.base.internal_id}> at {self.planned_price}"

    def get_reserve_currency_exchange_rate(self) -> USDollarPrice:
        """What was the reserve stablecoin exchange trade for this trade.

        :return:
            1.0 if not set
        """
        return self.reserve_currency_exchange_rate or 1.0

    def get_sign(self) -> int:
        """Return the sign of the trade.

        - ``1`` for buy

        - ``-1` for sell
        """
        sign = 1 if self.get_position_quantity() > 0 else -1
        return sign

    def is_sell(self) -> bool:
        """Trade is considered sell or short if planned quantity is set negative.

        For some of the repaired trades the quantity is set to zero,
        just to create accounting reference when correcting the total balances.
        These trades are considered sell trades.
        """
        return self.planned_quantity <= 0

    def is_buy(self) -> bool:
        """Trade is considered spot buy or long if the planned quantity is positive.

        :return:
            True also for credit supplies
        """
        return self.planned_quantity > 0

    def is_success(self) -> bool:
        """This trade is finished and needs no further execution.

        Also true for a repaired trade, which did not change the position and can
        have ``executed_price`` set to ``None``. See :py:meth:`is_repaired`.
        """
        return self.executed_at is not None

    def is_test(self) -> bool:
        """The trade was performed by perform-test-trade command.

        The trade and the position should not be counted in the statistics.
        """
        return TradeFlag.test_trade in self.flags

    def is_failed(self) -> bool:
        """This trade failed and has not been repaired.

        See also :py:meth:`is_missing_blockchain_transactions`.
        """
        return (self.failed_at is not None) and (self.repaired_at is None)

    def is_missing_blockchain_transactions(self) -> bool:
        """Trade failed to generate transactions.

        The system crashed between `decide_trades()` and before the execution model prepared blockchain transactions.
        This is different from the trade execution itself failed (transaction reverted).

        - Because out of balance pre-checks

        - Because of some crash reason

        - After the trade has been marked repaired, we return `False`.

        See also :py:meth:`is_failed`.
        """

        return not (self.is_failed() or self.is_repaired()) and len(self.blockchain_transactions) == 0

    def is_pending(self) -> bool:
        """This trade was succcessfully completed."""
        return self.get_status() in (TradeStatus.started, TradeStatus.broadcasted)

    def is_planned(self) -> bool:
        """This trade is still in planning, unallocated."""
        return self.get_status() in (TradeStatus.planned,)

    def is_started(self) -> bool:
        """This trade has a txid allocated."""
        return self.get_status() in (TradeStatus.started,)

    def is_rebalance(self) -> bool:
        """This trade is part of the normal strategy rebalance."""
        return self.trade_type == TradeType.rebalance

    def is_stop_loss(self) -> bool:
        """This trade is made to close stop loss on a position."""
        return self.trade_type == TradeType.stop_loss

    def is_take_profit(self) -> bool:
        """This trade is made to close take profit on a position."""
        return self.trade_type == TradeType.take_profit
    
    def is_partial_take_profit(self) -> bool:
        """This trade is made to partial take profit on a position."""
        return TradeFlag.partial_take_profit in self.flags

    def is_triggered(self) -> bool:
        """Was this trade based on a trigger signal."""
        return self.trade_type == TradeType.take_profit or self.trade_type == TradeType.stop_loss

    def is_accounted_for_equity(self) -> bool:
        """Does this trade contribute towards the trading position equity.

        Failed trades are reverted. Only their fees account.
        """
        return self.get_status() in (TradeStatus.started, TradeStatus.broadcasted, TradeStatus.success)

    def is_unfinished(self) -> bool:
        """We could not confirm this trade back from the blockchain after broadcasting."""
        return self.get_status() in (TradeStatus.broadcasted,)

    def is_external_account_transfer_pending(self) -> bool:
        """Return whether an external-account transfer is in flight.

        Unlike routed trades, an external-account withdrawal may wait for an
        off-chain protocol delay before the Safe receives its USDC. A failed
        transfer also stays blocked until an operator reconciles its external
        custody, unless the exchange definitively rejected the request before
        moving funds. Keep this predicate separate from
        :py:meth:`is_unfinished` so the legacy lifecycle semantics for all
        other trades remain unchanged.
        """
        if self.other_data.get("outcome") == "withdrawal_rejected":
            return False
        return (
            self.is_external_account_transfer()
            and self.get_status() in (
                TradeStatus.planned,
                TradeStatus.started,
                TradeStatus.broadcasted,
                TradeStatus.failed,
            )
        )

    def is_internal_account_transfer_pending(self) -> bool:
        """Return whether a transfer between exchange accounts is in flight.

        A timed-out transfer stays pending: a timeout does not prove that no
        funds moved. Only a definitive exchange rejection before funds moved,
        recorded as ``outcome == "transfer_rejected"``, releases it.
        """
        if self.other_data.get("outcome") == "transfer_rejected":
            return False
        return (
            self.is_internal_account_transfer()
            and self.get_status() in (
                TradeStatus.planned,
                TradeStatus.started,
                TradeStatus.broadcasted,
                TradeStatus.failed,
            )
        )

    def is_exchange_account_transfer_pending(self) -> bool:
        """Return whether any exchange-account custody movement is in flight.

        Covers both reserve to exchange-account transfers and transfers
        between exchange accounts. Use it for gating, such as a clean-state
        check before new trades; use the specific predicates where the
        verification differs.
        """
        return self.is_external_account_transfer_pending() or self.is_internal_account_transfer_pending()

    def is_paid_without_transaction(self) -> bool:
        """Has a third party already completed this transfer on-chain?

        Lighter's relayer can claim a withdrawal for the Safe, which leaves
        nothing to broadcast. The execution pipeline settles such a trade
        directly from the saved evidence.

        :return:
            ``True`` if the trade has no transaction of its own to send.
        """
        return bool(self.other_data.get("paid_without_transaction"))

    def is_external_account_transfer(self) -> bool:
        """Is this a transfer between the reserve and an exchange account."""
        return TradeFlag.external_account_transfer in (self.flags or set())

    def is_internal_account_transfer(self) -> bool:
        """Is this a transfer between two exchange accounts of one owner."""
        return TradeFlag.internal_account_transfer in (self.flags or set())

    def is_exchange_account_transfer(self) -> bool:
        """Is this a custody movement to, from or between exchange accounts."""
        return self.is_internal_account_transfer() or self.is_external_account_transfer()

    def is_repaired(self) -> bool:
        """The automatic execution failed and this was later repaired.

        A manual repair command was issued and it manaeged to correctly repair this trade
        and underlying transactions.

        See also :py:meth:`is_repair_trade`.
        """
        return self.repaired_at is not None

    def is_repair_trade(self) -> bool:
        """This trade repairs another trade in the same position.

        See also :py:meth:`is_repair_trade`.
        """
        return self.repaired_trade_id is not None or TradeFlag.missing_position_repair in self.flags

    def is_repair_needed(self) -> bool:
        """This trade needs repair, but is not repaired yet."""
        return self.is_failed() and not self.is_repaired()

    def is_executed(self) -> bool:
        """Did this trade ever execute."""
        return self.executed_at is not None

    def is_accounting_correction(self) -> bool:
        """This trade is an accounting correction.

        This is a virtual trade made to have the
        """
        self.balance_update_id is not None

    def is_leverage(self) -> bool:
        """This is margined trade."""
        return self.pair.kind.is_leverage()

    def is_credit_based(self) -> bool:
        """This trade uses loans"""
        return self.pair.kind.is_credit_based()

    def is_credit_supply(self) -> bool:
        """This is a credit supply trade."""
        return self.pair.kind.is_credit_supply()

    def is_spot(self) -> bool:
        """This is a spot market trade."""
        if self.pair.is_exchange_account():
            return False
        if self.pair.is_cctp_bridge():
            return False
        return not self.is_credit_based()

    def is_vault(self) -> bool:
        """This is vault deposit/redemption."""
        return self.pair.kind.is_vault()

    def is_vault_settlement_in_flight(self) -> bool:
        """Is this an async vault request that has not yet been settled or failed?

        Covers two lifecycle windows of the two-stage (ERC-7540 / Ostium)
        request/claim flow:

        - The request is confirmed and waiting in the vault's settlement queue
          (:py:attr:`TradeStatus.vault_settlement_pending`).

        - The live request transaction has been built or broadcast but its
          confirmation has not yet been parsed into the settlement ticket.
          ``vault_async_flow`` is stamped at transaction-build time while the
          pending status appears only after confirmation, and the request may
          already be live on-chain.

        While either window is open the committed capital (deposit) or escrowed
        shares (redeem) are out of our hands until the vault settles.
        """
        status = self.get_status()
        if status == TradeStatus.vault_settlement_pending:
            return True
        return (
            bool(self.other_data.get("vault_async_flow"))
            and status in (TradeStatus.started, TradeStatus.broadcasted)
        )

    def get_vault_settlement_request_reserve(self) -> Decimal:
        """Get the quote amount committed by an async vault deposit request."""
        value = self.other_data.get(VAULT_SETTLEMENT_REQUEST_RESERVE_KEY)
        if value is None:
            return self.planned_reserve
        return Decimal(str(value))

    def get_vault_settlement_request_quantity(self) -> Decimal:
        """Get the share quantity escrowed by an async vault redeem request."""
        value = self.other_data.get(VAULT_SETTLEMENT_REQUEST_QUANTITY_KEY)
        if value is None:
            return self.get_position_quantity()
        return Decimal(str(value))

    def get_vault_settlement_wallet_quantity(self) -> Decimal:
        """Quantity already absent from custody while an exit remains pending.

        Availability still reserves the full request through
        get_vault_settlement_request_quantity(). Public recovery can burn only
        fee shares initially, retaining the rest in the wallet for its finish.
        Old tickets have no retained amount and preserve ordinary escrow checks.

        :py:meth:`~tradeexecutor.state.position.TradingPosition.get_held_assets`
        applies this correction to custody checks without releasing reserved sales.

        :return: Non-positive decimal share adjustment to expected wallet holdings;
            paid recovery normally removes only the first penalty burn.
        """
        retained = int(self.other_data.get("vault_wallet_retained_raw_shares", 0))
        requested = self.get_vault_settlement_request_quantity()
        retained_quantity = self.pair.base.convert_to_decimal(retained)
        assert 0 <= retained_quantity <= -requested, "Retained wallet shares exceed the pending redemption"
        return requested + retained_quantity

    def is_short(self) -> bool:
        """This is margined short trade."""
        return self.pair.kind.is_shorting()

    def is_long(self) -> bool:
        """This is margined long trade."""
        return self.pair.kind.is_longing()

    def is_reduce(self) -> bool:
        """This trade decreases the exposure of existing position.

        After the trade is executed we have more cash in hand.
        """
        if self.is_short():
            return self.planned_quantity > 0
        elif self.is_long():
            return self.planned_quantity < 0
        elif self.is_spot() or self.is_vault():
            return self.planned_quantity < 0
        elif self.pair.is_cctp_bridge():
            # Bridge trades always spend reserves (bridge out)
            return False
        else:
            raise NotImplementedError(f"Not leveraged trade: {self}")

    def get_input_asset(self) -> AssetIdentifier:
        """How we fund this trade."""
        assert self.is_spot()
        if self.is_buy():
            return self.pair.quote
        else:
            return self.pair.base

    def get_output_asset(self) -> AssetIdentifier:
        """What asset we receive out from this trade"""
        assert self.is_spot()
        if self.is_buy():
            return self.pair.base
        else:
            return self.pair.quote

    def get_status(self) -> TradeStatus:
        """Resolve the trade status.

        Based on the different state variables set on this item,
        figure out what is the best status for this trade.
        """
        if self.repaired_trade_id:
            # Bookkeeping trades are only internal and thus always success
            return TradeStatus.success
        elif self.repaired_at:
            return TradeStatus.repaired
        elif self.failed_at:
            return TradeStatus.failed
        elif self.executed_at:
            return TradeStatus.success
        elif self.vault_settlement_pending_at:
            return TradeStatus.vault_settlement_pending
        elif self.cctp_in_transit_at:
            return TradeStatus.cctp_in_transit
        elif self.broadcasted_at:
            return TradeStatus.broadcasted
        elif self.started_at:
            return TradeStatus.started
        elif self.expired_at:
            return TradeStatus.expired 
        else:
            return TradeStatus.planned

    def get_executed_value(self) -> USDollarAmount:
        """Estimate the USD value of this trade.

        Based on the

        - Exact quantity and exact crypto price we got executed at

        - USD exchange rate known at the time of the execution

        :return:
            0.0 if the trade is not executed, or repaired without proper quantity

        """
        # self.executed_price can be zero for frozen positions,
        # but the position may still be closed (self.closed_at set)

        executed_quantity = self.executed_quantity or 0
        executed_price = self.executed_price or 0

        return abs(float(executed_quantity) * float(executed_price))

    def get_planned_value(self) -> USDollarAmount:
        """How much we plan to swap in this trade."""
        return abs(self.planned_price * float(abs(self.planned_quantity)))

    def get_planned_reserve(self) -> Decimal:
        return self.planned_reserve

    def get_raw_planned_reserve(self) -> int:
        """Return the amount of USD token for the buy as raw token units."""
        return self.reserve_currency.convert_to_raw_amount(self.planned_reserve)

    def get_planned_collateral_allocation(self) -> Decimal | None:
        return self.planned_collateral_allocation

    def get_raw_planned_collateral_allocation(self) -> int:
        """Return the amount of allocated collteraal for the buy as raw token units."""
        return self.reserve_currency.convert_to_raw_amount(self.planned_collateral_allocation)

    def get_raw_planned_quantity(self) -> int:
        """Return the amount of USD token for the buy as raw token units."""
        return self.pair.base.convert_to_raw_amount(self.planned_quantity)

    def get_allocated_value(self) -> USDollarAmount:
        return self.reserve_currency_allocated

    def get_position_quantity(self) -> Decimal:
        """Get the planned or executed quantity of the base token.

        - Positive for buy, negative for sell.

        - Zero for a repaired trade and for its counter-trade

        - Return executed quantity if the trade has been done

        - Otherwise return planned quantity
        """

        if self.repaired_trade_id or self.repaired_at:
            # Repaired trades are shortcuted to zero
            return Decimal(0)
        elif self.executed_quantity is not None:
            return self.executed_quantity
        else:
            return self.planned_quantity

    def get_reserve_quantity(self) -> Decimal:  
        """Get the planned or executed quantity of the quote token.

        Negative for buy, positive for sell.
        """
        if self.repaired_trade_id or self.repaired_at:
            # Repaired trades are shortctted to zero
            return Decimal(0)
        elif self.executed_reserve is not None:
            return self.executed_quantity
        else:
            return self.planned_reserve

    def get_equity_for_position(self) -> Decimal:
        """Get the planned or executed quantity of the base token.

        Positive for buy, negative for sell.
        """
        if self.executed_quantity is not None:
            return self.executed_quantity
        return Decimal(0)

    def get_equity_for_reserve(self) -> Decimal:
        """Get the planned or executed quantity of the quote token.

        Negative for buy, positive for sell.

        For bridge-funded trades, the reserve comes from the bridge position
        instead of from main reserves.
        """

        if self.is_buy():
            if self.get_status() in (TradeStatus.started, TradeStatus.broadcasted):
                if self.reserve_currency_allocated is not None:
                    return self.reserve_currency_allocated + Decimal(self.other_data.get("lighter_idle_allocated", "0"))
                if self.bridge_currency_allocated is not None:
                    return self.bridge_currency_allocated + Decimal(self.other_data.get("lighter_idle_allocated", "0"))

        return Decimal(0)

    def get_value(self) -> USDollarAmount:
        """Get estimated or realised value of this trade.

        Value is always a positive number.
        """

        if self.repaired_at:
            # Repaired trades have their value set to zero
            return 0.0
        elif self.executed_at:
            return self.get_executed_value()
        elif self.failed_at:
            return self.get_planned_value()
        elif self.started_at:
            # Trade is being planned, but capital has already moved
            # from the portfolio reservs to this trade object in internal accounting
            return self.get_planned_value()
        else:
            # Trade does not have value until capital is allocated to it
            return 0.0

    def get_claimed_interest(self) -> USDollarAmount:
        """How much US interest we have claimed in this trade.

        - Interest can be only claimed on collateral

        - Borrow interest is paid back in the final trade
        """
        if not self.claimed_interest:
            return 0.0
        return float(self.claimed_interest) * self.reserve_currency_exchange_rate

    def get_repaid_interest(self) -> USDollarAmount:
        """How much USD interest payments this trade made.

        - Interest can be only claimed on collateral

        - Borrow interest is paid back in the final trade
        """
        if not self.paid_interest:
            return 0.0

        assert self.executed_price, f"executed_price missing: {self}"

        return float(self.paid_interest) * self.executed_price

    def get_expected_borrow_quantity_change(self) -> Decimal:
        """How much this trade is impacting the borrowed quantity on a loan.

        :return:
            Planned value only
        """
        assert self.is_credit_based()
        return self.planned_quantity

    def get_expected_collateral_quantity_change(self) -> Decimal:
        """How much this trade is impacting the collateral quantity on a loan.

        :return:
            Planned value only
        """
        assert self.is_credit_based()
        return self.planned_reserve

    def get_fees_paid(self) -> USDollarAmount:
        """
        Get total swap fees paid for trade. Returns 0 instead of `None`
        
        :return: total amount of lp fees (swap fees) paid in US dollars
        """
        
        status = self.get_status()
        if status == TradeStatus.success:
            return self.lp_fees_paid or 0
        elif status == TradeStatus.failed:
            return 0
        else:
            raise AssertionError(f"Unsupported trade state to query fees: {self.get_status()}")

    def get_token_tax_paid(self) -> USDollarAmount:
        """Get the amount of token tax paid.

        TODO: Currently backtesting only.
        """

        if not self.is_spot():
            return 0

        return (self.price_structure and self.price_structure.token_tax) or 0

    def get_execution_sort_position(self) -> int:
        """When this trade should be executed.

        Order the trades to a physical execution order,
        so that we have always enough cash in hand, even though
        we mix buys and sells that may get capital from other trades
        on the cycle.

        - Aave credit withdraw first

        - Closing trades should go first

        - Vault withdrawals next (free up USDC from external vaults)

        - Selling trades (spot sells, reduces) next, releasing cash

        - CCTP bridge-backs (satellite -> primary hub), carrying sell proceeds

        - CCTP bridge-outs (primary hub -> satellite), funding satellite buys

        - Buy trades with all cash in hand

        - Vault deposits after buys (send USDC to external vaults)

        - Aave credit supply last, so we put any exceed cash to Aave

        :return:
            Sortable signed int.

            Smaller goes first.
        """

        credit_order_bump = 200_000_000
        close_order_bump = 100_000_000
        vault_order_bump = 50_000_000
        reduce_order_bump = 40_000_000
        exchange_withdrawal_order_bump = 60_000_000
        exchange_deposit_order_bump = 10_000_000
        exchange_internal_funding_order_bump = 20_000_000
        if self.is_internal_account_transfer():
            # Fund destination accounts after reserve deposits have reached
            # the source account in the same cycle.
            return self.trade_id + exchange_internal_funding_order_bump
        if self.is_external_account_transfer():
            if self.is_sell():
                return -self.trade_id - exchange_withdrawal_order_bump
            return self.trade_id + exchange_deposit_order_bump
        if self.pair.is_cctp_bridge():
            if self.is_sell():
                # Bridge-backs: after spot sells (-40M), before bridge-outs.
                # Carry same-cycle satellite sell proceeds + idle capital to the hub.
                return -self.trade_id - CCTP_BRIDGE_ORDER_BUMP
            else:
                # Bridge-outs: after bridge-backs (-30M), before buys (~0), so the
                # bridged capital funds same-cycle satellite buys.
                return -self.trade_id - CCTP_BRIDGE_OUT_ORDER_BUMP

        if self.is_credit_supply() and TradeFlag.close in self.flags:
            # Always withdraw credit to cash in hand first,
            # so we have cash to do the trades we want
            return -self.trade_id - credit_order_bump
        elif self.closing:
            # Close positions always first to release maximum cash
            return -self.trade_id - close_order_bump
        elif self.is_vault() and self.is_reduce():
            # Vault withdrawals free up USDC from external vaults.
            # Execute before regular spot sells but after position closes.
            return -self.trade_id - vault_order_bump
        elif (not self.is_credit_supply()) and self.is_reduce():
            # Reduces (spot sells, non-closing long reduces) release cash.
            # Execute before CCTP bridge-backs (-30M) so their proceeds can be
            # bridged to the primary hub the same cycle, and before buys that
            # spend reserves.
            return -self.trade_id - reduce_order_bump
        elif self.is_vault() and self.is_buy():
            # Vault deposits send USDC to external vaults.
            # Execute after regular buys but before credit supply.
            return self.trade_id + vault_order_bump
        elif self.is_credit_supply() and TradeFlag.open in self.flags:
            # As the last action, we supply exceed cash to Aave
            return self.trade_id + credit_order_bump
        else:
            # Other trades (buys) go by their running counter id
            return self.trade_id

    def get_decision_lag(self) -> datetime.timedelta:
        """How long it took between strategy decision cycle starting and the strategy to make a decision."""
        return self.started_at - self.opened_at

    def get_execution_lag(self) -> Optional[datetime.timedelta]:
        """How long it took between strategy decision cycle starting and the trade executed."""
        if self.started_at and self.opened_at:
            return self.started_at - self.opened_at
        return None

    def get_failed_transaction(self) -> Optional[BlockchainTransaction]:
        """Get the transaction that failed this trade.

        Extract the EVM revert reason from the underlying transactions.

        - Each trade can consist of multiple transactions

        - Iterate transactions from the last to first and return the first failure reason
        """
        for tx in reversed(self.blockchain_transactions):
            if tx.is_reverted():
                return tx

        return None

    def get_revert_reason(self) -> Optional[str]:
        """Get the transaction failure reason.

        Extract the EVM revert reason from the underlying transactions.
        Falls back to HyperCore logical failure diagnosis when all EVM
        transactions succeeded but HyperCore silently rejected an action.

        - Each trade can consist of multiple transactions

        - Iterate transactions from the last to first and return the first failure reason

        See also

        - :py:func:`tradeexecutor.ethereum.revert.clean_revert_reason_message`.

        :return:
            Cleaned revert reason message
        """
        tx = self.get_failed_transaction()
        if tx:
            return clean_revert_reason_message(tx.revert_reason)

        # HyperCore silent no-ops: all EVM txs have status=True but
        # HyperCore did not move funds.  The diagnostic is stored in
        # other_data by diagnose_hyperliquid_vault_redemption_failure().
        if self.other_data and self.other_data.get("hypercore_failure_diagnosis"):
            return self.other_data["hypercore_failure_diagnosis"]

        return None

    def get_volume(self) -> USDollarAmount:
        """Get the volume this trade generated.

        If the trade is not yet executed,
        or failed to execute, assume zero volume.
        """
        if self.is_success():
            return self.get_executed_value()
        return 0

    def mark_broadcasted(
            self,
            broadcasted_at: datetime.datetime,
            rebroadcast=False,
    ):
        """Mark this trade to enter a brodcast phase.

        - Move the trade to the broadcasting phase

        - Aftr this, the execution model will attempt to perform blockchain txs
          and read the results back

        :param broadcasted_at:
            Wall-clock time

        :param rebroadcast:
            Is this a second attempt to try to get the tx to the chain

        """
        if not rebroadcast:
            assert self.get_status() == TradeStatus.started, f"Trade in bad state: {self.get_status()}"
        self.broadcasted_at = broadcasted_at

    def mark_success(
        self,
        executed_at: datetime.datetime,
        executed_price: USDollarAmount,
        executed_quantity: Decimal,
        executed_reserve: Decimal,
        lp_fees: USDollarAmount,
        native_token_price: USDollarAmount | None,
        force=False,
        cost_of_gas: Decimal | float | None = None,
        executed_collateral_consumption: Decimal | None = None,
        executed_collateral_allocation: Decimal | None = None,
    ):
        """Mark trade success.

        - Called by execution engine when we get a confirmation from the blockchain our blockchain txs where good

        - Called by repair to force trades to good state

        :param force:
            Do not check if we are in the correct previous state (broadcasted).

            Used in the accounting corrections.

        :param cost_of_gas:
            How much we paid for gas for this trade in terms of native token e.g. Eth in Ethereum.
        """
        if not force:
            assert self.get_status() == TradeStatus.broadcasted, f"Cannot mark trade success if it is not broadcasted. Current status: {self.get_status()}"
        assert isinstance(executed_quantity, Decimal)
        assert type(executed_price) == float, f"Received executed price: {executed_price} {type(executed_price)}"
        assert executed_at.tzinfo is None
        self.executed_at = executed_at
        self.executed_quantity = executed_quantity
        self.executed_reserve = executed_reserve
        self.executed_price = executed_price
        self.lp_fees_paid = lp_fees
        self.native_token_price = native_token_price
        self.reserve_currency_allocated = Decimal(0)
        self.cost_of_gas = cost_of_gas
        self.executed_collateral_allocation = executed_collateral_allocation
        self.executed_collateral_consumption = executed_collateral_consumption

    def mark_failed(self, failed_at: datetime.datetime):
        assert self.get_status() in (TradeStatus.broadcasted, TradeStatus.started), f"Cannot mark trade failed if it is not broadcasted or started. Current status: {self.get_status()}"
        assert failed_at.tzinfo is None
        self.failed_at = failed_at

    def mark_expired(self, ts: datetime.datetime):
        """Mark this trade as expired.

        Only planned trades can be expired (e.g. all triggers have lapsed).
        """
        assert self.get_status() == TradeStatus.planned, f"Only planned trades can be expired. Current status: {self.get_status()}"
        self.expired_at = ts

    def set_blockchain_transactions(self, txs: List[BlockchainTransaction]):
        """Set the physical transactions needed to perform this trade."""
        assert not self.blockchain_transactions
        self.blockchain_transactions = txs

    def get_planned_max_gas_price(self) -> int:
        """Get the maximum gas fee set to all transactions in this trade."""
        return max([t.get_planned_gas_price() for t in self.blockchain_transactions])

    def calculate_asset_deltas(self) -> List[AssetDelta]:
        """Get the expected amount fo token balance change in a wallet for this trade.

        Needed for vault based trading to work, as they run
        slippage tolerance checks on expectd inputs and outputs.

        Each trade has minimum of two asset deltas

        - The token you spent to buu/sell (input)

        - The token you receive (output)

        The output will always have :py:attr:`slippage_tolerance` applied.
        Input is passed as is.

        :return:

            List of asset deltas [input, output]

        """

        # TODO: slippage tolerance currently ignores multihop trades
        if self.is_credit_supply():

            # Supply: input: USDC, output: aPolUSDC
            # Recall: input: USDC, output: aPolUSDC

            input_asset = self.reserve_currency
            input_amount = self.planned_reserve

            output_asset = self.pair.base
            output_amount = self.planned_quantity

            # If output amount is negative, we are recalling the credit
            assert input_amount > 0, "Credit supply: missing input amount"
            assert output_amount != 0, "Credit supply: missing output amount"

            assert abs(input_amount) == abs(output_amount), f"Credit supply mismatch: {input_amount} {input_asset}, {output_amount} {output_asset}"

            if output_amount < 0:
                # Use recall asset deltas
                input_asset, output_asset = output_asset, input_asset
                output_amount = abs(output_amount)

        elif self.is_buy():

            assert self.slippage_tolerance is not None, "Slippage tolerance must be set before we can calculate_asset_deltas()"
            assert 0 <= self.slippage_tolerance <= 1.0, f"Slippage tolerance must be 0...1, got {self.slippage_tolerance}"

            input_asset = self.reserve_currency
            input_amount = self.planned_reserve

            output_asset = self.pair.base
            output_amount = self.planned_quantity

            assert input_amount > 0, "Buy missing input amount"
            assert output_amount > 0, "Buy missing output amount"
        else:

            assert self.slippage_tolerance is not None, "Slippage tolerance must be set before we can calculate_asset_deltas()"
            assert 0 <= self.slippage_tolerance <= 1.0, f"Slippage tolerance must be 0...1, got {self.slippage_tolerance}"

            input_asset = self.pair.base
            input_amount = -self.planned_quantity

            output_asset = self.reserve_currency
            output_amount = self.planned_reserve

            assert input_amount > 0, "Sell missing input amount"
            assert output_amount > 0, "Sell missing output amount"

        assert input_amount > 0
        assert output_amount > 0

        return [
            AssetDelta(input_asset.address, -input_asset.convert_to_raw_amount(input_amount)),
            AssetDelta(output_asset.address, output_asset.convert_to_raw_amount(output_amount * Decimal(1 - self.slippage_tolerance))),
        ]
    
    def get_cost_of_gas_usd(self) -> float | None:
        """Get the recorded execution gas cost in USD, if it is known."""
        if self.cost_of_gas is None or self.native_token_price is None:
            return None

        native_token_price = Decimal(str(self.native_token_price))
        if native_token_price <= 0:
            return None

        return float(Decimal(str(self.cost_of_gas)) * native_token_price)

    def get_credit_supply_reserve_change(self) -> Decimal | None:
        """How many tokens this trade takes/adds to the reserves.

        - Positive for consuming reserves and moving them to
          lending pool

        - Negative for removing lending collateral and returning
          them to the reservers

        Only negative value warrants for action,
        because capital allocation for the credit supply
        is done when the transaction is prepared.

        :return:

            ``None`` if not a credit supply trade
        """

        if not self.pair.is_credit_supply():
            return None

        return self.executed_reserve

    def add_note(self, line: str):
        """Add a new-line separated note to the trade.

        Do not remove any old notes.
        """

        if not line:
            return

        if not self.notes:
            self.notes = ""

        self.notes += line + "\n"

    def get_slippage(self) -> Percent:
        """How much slippage this trade had.

        :return:
            Negative if we lost money in slippage, positive if we gained.
        """
        assert self.executed_price is not None, f"This trade is not executed yet: {self}"
        return (self.executed_price - self.planned_price) / (self.planned_price)

    def get_yield_decision(self) -> "tradeexecutor.strategy.pandas_trades.yield_manager.YieldDecision | None":
        """Get the yield decision for this trade.

        - Used to store diagnostics from yield manager
        - See :py:mod:`tradeexecutor.strategy.pandas_trades.yield_manager`

        :return:
            Yield decision object
        """
        return self.other_data.get("yield_decision", None)
