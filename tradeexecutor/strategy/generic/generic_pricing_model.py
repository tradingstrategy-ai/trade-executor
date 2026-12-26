"""Pricing model that multiplexes requests to different protocols."""

import logging
import datetime
from _decimal import Decimal
from typing import Optional

import pandas as pd

from tradeexecutor.ethereum.ethereum_protocol_adapters import EthereumPairConfigurator
from tradeexecutor.strategy.generic.pair_configurator import PairConfigurator

from tradeexecutor.state.identifier import TradingPairIdentifier, AssetIdentifier
from tradeexecutor.state.position import TradingPosition
from tradeexecutor.state.types import USDollarPrice, Percent, USDollarAmount, TokenAmount
from tradeexecutor.strategy.pricing_model import PricingModel, PricingModelFactory
from tradeexecutor.strategy.redemption import (
    DepositCheckResult,
    DepositCheckStage,
    RedemptionCheckResult,
    RedemptionCheckStage,
    VaultTradeMinimumCheckResult,
)
from tradeexecutor.strategy.vault_closure import DepositAdmissionChecks, get_vault_closure
from tradeexecutor.strategy.trade_pricing import TradePricing


logger = logging.getLogger(__name__)


class GenericPricing(PricingModel):
    """Get a price for the asset from multiple protocols.

    - Each protocol has its own pricing model instance,
      e.g. :py:class:`tradeexecutor.ethereum.uniswap_v3.uniswap_v3_live_pricing.UniswapV3LivePricing`

    - Map a trading pair to an underlying protocol

    - Ask the protocol-specific pricing model the trade price
    """


    def __init__(
        self,
        pair_configurator: PairConfigurator,
        data_delay_tolerance=pd.Timedelta("2d"),
        exchange_rate_pairs: dict[AssetIdentifier, TradingPairIdentifier] | None = None,
    ):
        self.pair_configurator = pair_configurator
        self.data_delay_tolerance = data_delay_tolerance
        self.exchange_rate_pairs = exchange_rate_pairs
        self.trading_fee_override = None
        logger.info("GenericPricing: pair_configurator: %s", self.pair_configurator)

    def get_exchange_rate(
        self,
        timestamp: datetime.datetime,
        quote_asset: AssetIdentifier
    ) -> USDollarPrice:
        """Get WETH exchange rate.

        - Always use a predefined pool

        :param quote_asset:
            Usually WETH

        :return:
            WETH price in dollars
        """

        if quote_asset.is_stablecoin():
            return 1.0
        assert self.exchange_rate_pairs is not None, "GenericPricing.exchange_rate_pairs not configured"

        routed_pair = self.exchange_rate_pairs.get(quote_asset)

        if not routed_pair:
            raise KeyError(f"No exchange rate route for {quote_asset}")

        try:
            return self.get_mid_price(timestamp, routed_pair)
        except Exception as e:
            raise RuntimeError(f"Could not get {quote_asset.token_symbol} exchange rate using routed pair {routed_pair}") from e

    def route(self, pair: TradingPairIdentifier) -> PricingModel:
        return self.pair_configurator.get_pricing(pair)

    def get_exchange_account_available_balance(
        self,
        pair: TradingPairIdentifier,
    ) -> Decimal:
        """Read collateral available for withdrawal from an exchange account.

        :param pair:
            Exchange-account pair whose protocol reader is selected.
        :return:
            Available collateral in the reserve currency.
        """
        route = self.route(pair)
        get_available_balance = getattr(route, "get_available_balance", None)
        if get_available_balance is None:
            raise RuntimeError(f"Pricing model has no available-balance reader for {pair}")
        return get_available_balance(pair)

    def get_sell_price(self,
                       ts: datetime.datetime,
                       pair: TradingPairIdentifier,
                       quantity: Optional[Decimal]) -> TradePricing:
        route = self.route(pair)
        return route.get_sell_price(ts, pair, quantity)

    def get_buy_price(
        self,
        ts: datetime.datetime,
        pair: TradingPairIdentifier,
        reserve: Optional[Decimal]
    ) -> TradePricing:
        route = self.route(pair)
        return route.get_buy_price(ts, pair, reserve)

    def get_mid_price(
        self,
        ts: datetime.datetime,
        pair: TradingPairIdentifier
    ) -> USDollarPrice:
        route = self.route(pair)
        mid_price = route.get_mid_price(ts, pair)
        return mid_price

    def get_pair_fee(self,
                     ts: datetime.datetime,
                     pair: TradingPairIdentifier,
                     ) -> Optional[float]:
        route = self.route(pair)
        return route.get_pair_fee(ts, pair)

    def set_trading_fee_override(
        self,
        trading_fee_override: Percent | None
    ):
        # TODO: Finish API description and such
        for config in self.pair_configurator.configs.values():
            config.pricing_model.set_trading_fee_override(trading_fee_override)
        self.trading_fee_override = trading_fee_override

    def get_usd_tvl(
        self,
        timestamp: datetime.datetime | None,
        pair: TradingPairIdentifier
    ) -> USDollarAmount:
        # TODO: Temporary debug
        route = self.route(pair)
        logger.info("get_usd_tvl(): routing %s to %s", pair, route)
        return route.get_usd_tvl(timestamp, pair)

    def get_quote_token_tvl(
        self,
        timestamp: datetime.datetime | None,
        pair: TradingPairIdentifier
    ) -> TokenAmount:
        route = self.route(pair)
        return route.get_quote_token_tvl(timestamp, pair)

    def get_max_deposit(
        self,
        ts: datetime.datetime | None,
        pair: TradingPairIdentifier,
    ) -> Decimal | None:
        route = self.route(pair)
        return route.get_max_deposit(ts, pair)

    def get_max_redemption(
        self,
        ts: datetime.datetime | None,
        pair: TradingPairIdentifier,
    ) -> Decimal | None:
        route = self.route(pair)
        return route.get_max_redemption(ts, pair)

    def get_vault_settlement_event_at(
        self,
        ts: datetime.datetime,
        pair: TradingPairIdentifier,
    ) -> datetime.datetime | None:
        """Route historical vault-settlement evidence to a backtest model."""
        route = self.route(pair)
        getter = getattr(route, "get_vault_settlement_event_at", None)
        return getter(ts, pair) if getter is not None else None

    def get_vault_closure(self, ts, pair, **kwargs):
        """Route the unified closure query without reinterpreting fields."""
        return get_vault_closure(pair, timestamp=ts, pricing_model=self.route(pair), **kwargs)

    def can_deposit(
        self,
        ts: datetime.datetime | None,
        pair: TradingPairIdentifier,
    ) -> bool:
        route = self.route(pair)
        return route.can_deposit(ts, pair)

    def check_permissionless_deposit(self, ts: datetime.datetime | None, pair: TradingPairIdentifier, *, stage: DepositCheckStage = DepositCheckStage.unknown) -> DepositCheckResult:
        """Dispatch the opt-in route policy check to the pricing model.

        :param ts: Decision timestamp.
        :param pair: Candidate vault.
        :param stage: Recorded decision stage.
        :return: Adapter policy result, or unknown for unsupported routes.
        """
        return self.route(pair).check_permissionless_deposit(ts, pair, stage=stage)

    def check_deposit_admission(
        self,
        ts: datetime.datetime | None,
        pair: TradingPairIdentifier,
        *,
        amount: Decimal | None = None,
        stage: DepositCheckStage = DepositCheckStage.unknown,
    ) -> DepositAdmissionChecks | None:
        """Route the live venue and guard deposit check to the pair's pricing model.

        :return: The route's result, or ``None`` when it has no live admission adapter.
        """
        route = self.route(pair)
        return route.check_deposit_admission(ts, pair, amount=amount, stage=stage)

    def check_deposit(
        self,
        ts: datetime.datetime | None,
        pair: TradingPairIdentifier,
        *,
        stage: DepositCheckStage = DepositCheckStage.unknown,
    ) -> DepositCheckResult:
        """Route structured deposit diagnostics to the protocol pricing model."""
        route = self.route(pair)
        return route.check_deposit(ts, pair, stage=stage)

    def check_vault_redemption_amount(
        self,
        ts: datetime.datetime | None,
        pair: TradingPairIdentifier,
        shares: Decimal,
    ) -> RedemptionCheckResult | None:
        """Check the sized redemption through the vault's pricing route."""
        return self.route(pair).check_vault_redemption_amount(ts, pair, shares)

    def check_vault_trade_minimum(
        self,
        pair: TradingPairIdentifier,
        amount: Decimal,
        *,
        is_buy: bool,
    ) -> VaultTradeMinimumCheckResult | None:
        """Check the sized order through the vault's pricing route.

        :param pair: Vault whose route owns the minimum check.
        :param amount: Positive denomination-token amount or shares.
        :param is_buy: Whether the order is a deposit.
        :return: The route's minimum check result, or ``None`` if there is no diagnostic.
        """
        return self.route(pair).check_vault_trade_minimum(pair, amount, is_buy=is_buy)

    def check_redemption(
        self,
        ts: datetime.datetime | None,
        pair: TradingPairIdentifier | None,
        *,
        stage: RedemptionCheckStage = RedemptionCheckStage.unknown,
        position: TradingPosition | None = None,
    ) -> RedemptionCheckResult:
        route = self.route(pair)
        return route.check_redemption(ts, pair, stage=stage, position=position)

    def can_redeem(
        self,
        ts: datetime.datetime | None,
        pair: TradingPairIdentifier,
    ) -> bool:
        route = self.route(pair)
        return route.can_redeem(ts, pair)

    def is_tradeable(
        self,
        ts: datetime.datetime | None,
        pair: TradingPairIdentifier,
    ) -> bool:
        route = self.route(pair)
        return route.is_tradeable(ts, pair)


class EthereumGenericPricingFactory(PricingModelFactory):
    """Create Ethereum pricing routing tables.

    - Support Uniswap v2 and v3 routing in a mixed environment
    """
    def __init__(self, web3):
        self.web3 = web3

    def __call__(
        self,
        execution_model,
        universe,
        routing_model,
    ):
        pair_configurator = EthereumPairConfigurator(
            self.web3,
            universe,
            execution_model=execution_model,
        )
        return GenericPricing(pair_configurator)
