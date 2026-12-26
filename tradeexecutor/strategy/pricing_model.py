import abc
import datetime
import logging
from decimal import Decimal, ROUND_DOWN
from typing import TYPE_CHECKING, Callable, Literal, Optional, Protocol

from tradeexecutor.state.identifier import TradingPairIdentifier
from tradeexecutor.state.position import TradingPosition
from tradeexecutor.state.types import USDollarPrice, Percent, USDollarAmount, TokenAmount
from tradeexecutor.strategy.vault_protocol import settlement_expectation
from tradeexecutor.strategy.execution_model import ExecutionModel
from tradeexecutor.strategy.redemption import (
    DepositBlockReason,
    DepositCheckResult,
    DepositCheckStage,
    RedemptionCheckResult,
    RedemptionCheckStage,
    VaultTradeMinimumCheckResult,
)
from tradeexecutor.strategy.routing import RoutingModel
from tradeexecutor.strategy.universe_model import StrategyExecutionUniverse
from tradeexecutor.strategy.trade_pricing import TradePricing

if TYPE_CHECKING:
    from tradeexecutor.strategy.vault_closure import DepositAdmissionChecks


logger = logging.getLogger(__name__)


class PricingModel(abc.ABC):
    """Get a price for the asset.

    Needed for various aspects

    - Revaluate portfolio positiosn

    - Estimate buy/sell price for the live trading so we can calculate slippage

    - Get the historical price in backtesting

    Timestamp is passed to the pricing method. However we expect it only be honoured during
    the backtesting - live execution may always use the latest price.

    .. note ::

        For example, in futures markets there could be different fees
        on buy/sell transctions.

    """

    def get_vault_settlement_expectation(
        self,
        ts: datetime.datetime,
        pair: TradingPairIdentifier,
        *,
        operation: Literal["deposit", "redemption"] = "deposit",
    ) -> tuple[bool, datetime.datetime]:
        """Prevent strategy horizon checks from using different waits than execution.

        ``ts`` is the naive UTC request time. The returned flag identifies a
        queued operation; the timestamp is its minimum simulated due time.
        Use deposit timing for entry-horizon checks. Actual claims still require
        the protocol manager's eligibility checks.

        Backtest execution binds its overrides to this pricing object. Without
        that binding the shared protocol defaults apply; the result is a
        simulation estimate, not a live guarantee that funds can be claimed.
        """
        assert operation in ("deposit", "redemption")
        return settlement_expectation(
            pair, ts, is_buy=operation == "deposit",
            overrides=getattr(self, "vault_settlement_delay_overrides", None),
            default_delay=getattr(self, "vault_settlement_default_delay", datetime.timedelta(days=2)),
        )

    @abc.abstractmethod
    def get_sell_price(self,
                       ts: datetime.datetime,
                       pair: TradingPairIdentifier,
                       quantity: Optional[Decimal]) -> TradePricing:
        """Get the sell price for an asset.

        :param ts:
            When to get the price.
            Used in backtesting.
            Live models may ignore.

        :param pair:
            Trading pair we are intereted in

        :param quantity:
            If the sel quantity is known, get the price with price impact.

        :return:
            Price structure for the trade.
        """

    @abc.abstractmethod
    def get_buy_price(self,
                      ts: datetime.datetime,
                      pair: TradingPairIdentifier,
                      reserve: Optional[Decimal]
                      ) -> TradePricing:
        """Get the buy price for an asset.

        :param ts:
            When to get the price.
            Used in backtesting.
            Live models may ignore.

        :param pair:
            Trading pair we are intereted in

        :param reserve:
            If the buy token quantity is known,
            get the buy price with price impact.

        :return:
            Price structure for the trade.
        """

    @abc.abstractmethod
    def get_mid_price(self,
                      ts: datetime.datetime,
                      pair: TradingPairIdentifier) -> USDollarPrice:
        """Get the mid-price     for an asset.

        Mid price is an non-trddeable price between the best ask
        and the best pid.

        :param ts:
            Timestamp. Ignored for live pricing models.

        :param pair:
            Which trading pair price we query.

        :return:
            The mid price for the pair at a timestamp.
        """

    @abc.abstractmethod
    def get_pair_fee(
        self,
        ts: datetime.datetime,
        pair: TradingPairIdentifier,
    ) -> Optional[float]:
        """Estimate the trading/LP fees for a trading pair.

        This information can come either from the exchange itself (Uni v2 compatibles),
        or from the trading pair (Uni v3).

        The return value is used to fill the
        fee values for any newly opened trades.

        :param ts:
            Timestamp of the trade. Note that currently
            fees do not vary over time, but might
            do so in the future.

        :param pair:
            Trading pair for which we want to have the fee.

            Can be left empty if the underlying exchange is always
            offering the same fee.

        :return:
            The estimated trading fee, expressed as %.

            Returns None if the fee information is not available.
            This can be different from zero fees.
        """

    def get_usd_tvl(
        self,
        timestamp: datetime.datetime | None,
        pair: TradingPairIdentifier
    ) -> USDollarAmount:
        """Get the TVL of a trading pair.

        - Used by :py:class:`tradeexecutor.strategy.tvl_size_risk`.

        - Assumes to use already-USD converted values

        - Might be a misleading number for

        - See also :py:meth:`get_quote_token_tvl`

        - Optional: May not be available in all pricing model implementations

        :return:
            TVL in US dollar
        """

    def get_quote_token_tvl(
        self,
        timestamp: datetime.datetime | None,
        pair: TradingPairIdentifier
    ) -> TokenAmount:
        """Get the raw TVL of a trading pair.

        - Used by :py:class:`tradeexecutor.strategy.tvl_size_risk`.

        - Assumes to use raw data

        - Uses only half of the liquidity - namely locked quote token like USDC or WETH

        - This gives much more realistic estimation of a market depth than :py:meth:`get_usd_tvl`

        - Optional: May not be available in all pricing model implementations

        :return:
            Quote token locked in a pool
        """
        raise NotImplementedError()

    def get_max_deposit(
        self,
        ts: datetime.datetime | None,
        pair: TradingPairIdentifier,
    ) -> Decimal | None:
        """Get the current live deposit limit for a pair.

        - Mainly intended for vault-like products where the venue may
          temporarily disable or cap new capital inflows

        - Returns reserve / denomination-token units

        - ``None`` means the limit is unknown or not expressed as a hard number
        """
        return None

    def get_max_redemption(
        self,
        ts: datetime.datetime | None,
        pair: TradingPairIdentifier,
    ) -> Decimal | None:
        """Get the current live redemption limit for a pair.

        - Mainly intended for vault-like products where reductions or closes
          can be gated by lock-ups or venue liquidity

        - Returns base / position units

        - ``None`` means the limit is unknown or not expressed as a hard number
        """
        return None

    def can_deposit(
        self,
        ts: datetime.datetime | None,
        pair: TradingPairIdentifier,
    ) -> bool:
        """Check whether a new deposit or position increase is currently possible.

        The base implementation treats unknown venue-specific limits as allowed.
        Pricing models with live gating should override this method.

        For a lightweight static check based on data-pipeline metadata
        (no API call), see
        :py:meth:`~tradeexecutor.state.identifier.TradingPairIdentifier.can_deposit`.
        """
        return True

    def check_permissionless_deposit(self, ts: datetime.datetime | None, pair: TradingPairIdentifier, *, stage: DepositCheckStage = DepositCheckStage.unknown) -> DepositCheckResult:
        """Opt into complete-route permission policy; unsupported models stay unknown.

        :param ts: Decision timestamp.
        :param pair: Candidate vault.
        :param stage: Recorded decision stage.
        :return: Explicit unknown result unless a live adapter implements policy.
        """
        return DepositCheckResult(timestamp=ts, stage=stage, can_deposit=False,
                                  pair_ticker=pair.get_ticker(), vault_address=pair.pool_address,
                                  reason_code=DepositBlockReason.unknown,
                                  message="Complete-route permission inspection is unsupported")

    def check_deposit_admission(
        self,
        ts: datetime.datetime | None,
        pair: TradingPairIdentifier,
        *,
        amount: Decimal | None = None,
        stage: DepositCheckStage = DepositCheckStage.unknown,
    ) -> "DepositAdmissionChecks | None":
        """Return live venue and guard deposit verdicts, when this model can read them.

        Only live EVM vault pricing reads them. Backtest, HyperCore, Lighter
        and other models return ``None``, so
        :py:meth:`tradeexecutor.strategy.pandas_trader.position_manager.PositionManager.check_vault_deposit`
        keeps their existing :py:meth:`check_deposit` result.

        :return: ``None`` in this base implementation.
        """
        return None

    def check_deposit(
        self,
        ts: datetime.datetime | None,
        pair: TradingPairIdentifier,
        *,
        stage: DepositCheckStage = DepositCheckStage.unknown,
    ) -> DepositCheckResult:
        """Return a structured deposit-availability check result.

        Pricing models which can identify a more specific block reason should
        override this method. The default preserves the legacy boolean gate and
        records the maximum deposit and static metadata when available.
        """
        can_deposit = self.can_deposit(ts, pair)
        max_deposit = self.get_max_deposit(ts, pair)
        reason_code = None
        message = None
        if not can_deposit:
            if max_deposit is not None and max_deposit == 0:
                reason_code = DepositBlockReason.vault_max_deposit_zero
                message = "Vault max deposit is zero"
            else:
                reason_code = DepositBlockReason.unknown
                message = pair.other_data.get("deposit_closed_reason") or "Vault deposits are not available"

        return DepositCheckResult(
            timestamp=ts,
            stage=stage,
            can_deposit=can_deposit,
            reason_code=reason_code,
            message=message,
            pair_ticker=pair.get_ticker(),
            vault_address=pair.pool_address,
            max_deposit=float(max_deposit) if max_deposit is not None else None,
        )

    def can_redeem(
        self,
        ts: datetime.datetime | None,
        pair: TradingPairIdentifier | None,
    ) -> bool:
        """Check whether a redemption or position reduction is currently possible.

        The base implementation treats unknown venue-specific limits as allowed.
        Pricing models with live gating should override this method.
        """
        return self.check_redemption(ts, pair).can_redeem

    def check_vault_redemption_amount(
        self,
        ts: datetime.datetime | None,
        pair: TradingPairIdentifier,
        shares: Decimal,
    ) -> RedemptionCheckResult | None:
        """Check exact share proceeds before a live vault sale can fund buys.

        The base model has no extra check. Routes with an unadvertised maximum
        can ask their adapter whether this many shares can redeem synchronously.
        """
        return None

    def check_vault_trade_minimum(
        self,
        pair: TradingPairIdentifier,
        amount: Decimal,
        *,
        is_buy: bool,
    ) -> VaultTradeMinimumCheckResult | None:
        """Check the sized vault order against the venue's current minimum.

        :param pair: Vault whose adapter determines the minimum.
        :param amount: Positive denomination-token units for a deposit or shares for a redemption.
        :param is_buy: Whether the order is a deposit.
        :return: A refusal or an advisory for an unknown deposit minimum.
            ``None`` means the order can proceed without a diagnostic. The
            default preserves historical simulation without live reads.
        """
        return None

    def check_redemption(
        self,
        ts: datetime.datetime | None,
        pair: TradingPairIdentifier | None,
        *,
        stage: RedemptionCheckStage = RedemptionCheckStage.unknown,
        position: TradingPosition | None = None,
    ) -> RedemptionCheckResult:
        """Return a structured redemption check result.

        The base implementation preserves the old behaviour by deriving the
        boolean result from :py:meth:`get_max_redemption`.
        """
        del position

        max_redemption = self.get_max_redemption(ts, pair)
        can_redeem = True if max_redemption is None else max_redemption > 0

        return RedemptionCheckResult(
            timestamp=ts,
            stage=stage,
            can_redeem=can_redeem,
            pair_ticker=pair.get_ticker() if pair else None,
            vault_address=pair.pool_address if pair else None,
            max_redemption=float(max_redemption) if max_redemption is not None else None,
        )

    def is_tradeable(
        self,
        ts: datetime.datetime | None,
        pair: TradingPairIdentifier | None,
    ) -> bool:
        """Check whether both deposit and redemption are currently possible."""
        return self.can_deposit(ts, pair) and self.can_redeem(ts, pair)

    def quantize_base_quantity(self, pair: TradingPairIdentifier, quantity: Decimal, rounding=ROUND_DOWN) -> Decimal:
        """Convert any base token quantity to the native token units by its ERC-20 decimals."""
        assert isinstance(pair, TradingPairIdentifier)
        decimals = pair.base.decimals
        return Decimal(quantity).quantize((Decimal(10) ** Decimal(-decimals)), rounding=rounding)

    def set_trading_fee_override(
        self,
        trading_fee_override: Percent | None
    ):
        """Set the trading fee override.

        - Override the trading fee for all tradingpairs

        - Allows to simulate different price levels
          and price impacts, based on the historical data with a different fee tier

        - Only useful for backtesting - in the live execution you pay whatever fees you are given by the venue

        :param trading_fee_override:
            The new fee tier.

            Example: `0.0030` for 30 BPS.

            Set ``None`` to disable and use the trading fee from the source data.
        """
        raise NotImplementedError()

    def calculate_trade_adjusted_slippage_tolerance(
        self,
        pair: TradingPairIdentifier,
        direction: Literal['buy', 'sell'],
        default_slippage_tolerance: Percent,
    ) -> float | None:
        """Get slippage for a given trading pair, for a given trade.

        - Mainly a hook to deal with :term:`token tax` tokens on spot market

        - Make sure you have token tax data included with your `PandasPairUniverse`, see details in
          :py:mod:`tradingstrategy.utils.token_extra_data` - otherwise token tax data is not available

        - Override to add custom per-pair slippage handling

        :return:
            Use `default_slippage_tolerance` if the token does not need special slippage.
        """

        assert isinstance(pair, TradingPairIdentifier), f"Got {type(pair)} instead of TradingPairIdentifier"

        assert default_slippage_tolerance is not None, "default_slippage_tolerance must be set"

        if direction == "buy":
            special_tolerance = pair.base.get_buy_tax()
        elif direction == "sell":
            special_tolerance = pair.base.get_sell_tax()
        else:
            raise NotImplementedError(f"Does not know: {direction}")

        logger.info(
            "Adjusting slippage tolerance for %s, direction %s, default: %s, special %s",
            pair,
            direction,
            default_slippage_tolerance,
            special_tolerance,
        )

        return default_slippage_tolerance + (special_tolerance or 0)


class FixedPricing(PricingModel):
    """Dummy pricing model that will always return the same price.

    - Used in unit testing

    - Same price for all pairs
    """

    def __init__(self, price: USDollarPrice, lp_fee: Percent, tvl: USDollarAmount | None = None):
        self.price = price
        self.lp_fee = lp_fee
        self.tvl = tvl

    def get_sell_price(self,
                       ts: datetime.datetime,
                       pair: TradingPairIdentifier,
                       quantity: Optional[Decimal]) -> TradePricing:
        return TradePricing(
            price=self.price,
            mid_price=self.price,
            lp_fee=[self.lp_fee],
        )

    def get_buy_price(self,
                      ts: datetime.datetime,
                      pair: TradingPairIdentifier,
                      reserve: Optional[Decimal]
                      ) -> TradePricing:
        return TradePricing(
            price=self.price,
            mid_price=self.price,
            lp_fee=[self.lp_fee],
        )

    def get_mid_price(self,
                      ts: datetime.datetime,
                      pair: TradingPairIdentifier) -> USDollarPrice:
        return self.price

    def get_pair_fee(
        self,
        ts: datetime.datetime,
        pair: TradingPairIdentifier,
    ) -> Optional[float]:
        return self.lp_fee

    def get_usd_tvl(
        self,
        timestamp: datetime.datetime | None,
        pair: TradingPairIdentifier
    ) -> USDollarAmount:
        assert self.tvl
        return self.tvl




# PricingModelFactory = Callable[[ExecutionModel, StrategyExecutionUniverse, RoutingModel], PricingModel]


class PricingModelFactory(Protocol):
    """Factory for creating pricing models.

    - Factory gets called in the main loop after the trading universe is loaded

    - We cannot create pricing model at the start of the application, because we do not have the universe loaded

    This factory creates a new pricing model for each trade cycle.
    Pricing model depends on the trading universe that may change for each strategy tick,
    as new trading pairs appear.
    Thus, we need to reconstruct pricing model as the start of the each tick.
    """

    def __call__(
        self,
        execution_model: ExecutionModel,
        strategy_universe: StrategyExecutionUniverse,
        routing_model: RoutingModel,
    ):
        pass
