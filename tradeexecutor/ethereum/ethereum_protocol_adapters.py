"""Default protocols support for EVM blockchains.

See :py:mod:`tradeexecutor.strategy.generic.pair_configurator`.
"""

import logging
import os
from typing import Callable, Set, TYPE_CHECKING

from web3 import Web3
from eth_defi.aave_v3.deployment import fetch_deployment as fetch_aave_deployment
from eth_defi.token import USDC_NATIVE_TOKEN
from eth_defi.uniswap_v3.constants import UNISWAP_V3_DEPLOYMENTS
from eth_defi.uniswap_v3.deployment import fetch_deployment as fetch_uniswap_v3_deployment
from eth_defi.one_delta.deployment import fetch_deployment as fetch_1delta_deployment
from eth_defi.aave_v3.constants import AAVE_V3_DEPLOYMENTS
from eth_defi.one_delta.constants import ONE_DELTA_DEPLOYMENTS
from eth_defi.lighter.constants import LIGHTER_ETHEREUM_DEPLOYMENT_CHAIN_ID, LIGHTER_USDC_ETHEREUM
from eth_defi.lighter.session import LighterSession
from tradeexecutor.ethereum.routing_data import base_uniswap_v3_address_map
from tradeexecutor.ethereum.lighter.lighter_routing import (
    LighterRouting,
    LighterKeyManagement,
)
from tradeexecutor.ethereum.vault.vault_routing import VaultRouting
from tradeexecutor.ethereum.lighter.lighter_pool_routing import LighterPoolRouting
from tradeexecutor.ethereum.lighter.lighter_pool_valuation import LighterPoolPricing, LighterPoolValuator
from tradeexecutor.exchange_account.lighter import (
    create_executor_lighter_session,
    create_lighter_account_value_func,
    create_lighter_available_balance_func,
    create_lighter_vault_valuation_func,
    validate_lighter_exchange_account_pairs,
)
from tradeexecutor.exchange_account.pricing import ExchangeAccountPricingModel
from tradeexecutor.exchange_account.valuation import ExchangeAccountValuator

from tradingstrategy.chain import ChainId
from tradingstrategy.exchange import ExchangeUniverse, ExchangeType

from tradeexecutor.state.identifier import TradingPairIdentifier
from tradeexecutor.strategy.default_routing_options import TradeRouting
from tradeexecutor.strategy.dex_data_translation import translate_token
from tradeexecutor.strategy.generic.pair_configurator import PairConfigurator, ProtocolRoutingId, ProtocolRoutingConfig
from tradeexecutor.strategy.generic.default_protocols import default_match_router, default_supported_routers
from tradeexecutor.strategy.reserve_currency import ReserveCurrency
from tradeexecutor.strategy.trading_strategy_universe import TradingStrategyUniverse
from tradingstrategy.pair import PandasPairUniverse

if TYPE_CHECKING:
    from tradingstrategy.candle import GroupedCandleUniverse
    from tradeexecutor.testing.hypercore_replay import HypercoreVaultMarketDataSource

from tradeexecutor.ethereum.lagoon.custody import LagoonGuardContext, resolve_lagoon_guard_context

logger = logging.getLogger(__name__)


def _make_cctp_custody_resolver(
    satellite_vaults: dict | None,
    primary_custody_address: str | None,
    fallback_address: str | None,
    primary_chain_id: int | None = None,
) -> Callable[[int], str] | None:
    """Build a chain_id -> custody address resolver for CCTP mint recipients.

    For Lagoon vaults, returns the per-chain Safe address.
    For hot wallet, returns the same address for all chains.

    :param satellite_vaults:
        Mapping of chain_id -> AutomatedSafe for satellite chains.

    :param primary_custody_address:
        The custody address on the primary chain (e.g. the Lagoon Safe).

    :param fallback_address:
        Address used when no satellite or primary match is found
        (e.g. the hot wallet address).

    :param primary_chain_id:
        Chain ID of the primary chain.  When set with satellite_vaults,
        the resolver raises for unknown non-primary destinations instead
        of silently falling back to the primary address.

    :return:
        A resolver callable, or ``None`` when no addresses are available.
    """
    if satellite_vaults is None and primary_custody_address is None:
        return None

    def resolver(chain_id: int) -> str:
        if satellite_vaults:
            satellite = satellite_vaults.get(chain_id)
            if satellite is not None:
                return satellite.safe_address
            # If we have satellites configured, only fall back to primary
            # for the primary chain itself.  An unknown satellite destination
            # means a misconfigured deployment — raise instead of silently
            # minting to the wrong Safe.
            if primary_chain_id is not None and chain_id != primary_chain_id:
                raise ValueError(
                    f"No satellite vault configured for chain {chain_id}. "
                    f"Primary chain is {primary_chain_id}, "
                    f"configured satellites: {list(satellite_vaults.keys())}"
                )
        if primary_custody_address is not None:
            return primary_custody_address
        if fallback_address is not None:
            return fallback_address
        raise ValueError(f"No custody address for chain {chain_id}")

    return resolver


def _make_token_delivery_address_resolver(
    execution_model,
    satellite_vaults: dict | None = None,
) -> Callable[[TradingPairIdentifier], str] | None:
    """Resolve the correct token delivery address for a pair.

    For multichain execution, satellite vaults can use chain-specific Safe
    addresses instead of the primary execution vault.

    :param execution_model:
        Live execution model, or ``None`` in tests and backtests.
    :param satellite_vaults:
        Effective chain id to satellite Safe mapping held by the pair
        configurator. :py:func:`create_vault_adapter` passes it so the owner
        matches the Safe the router signs through and the guard checked by
        :py:func:`_make_guard_resolver`. Falls back to the execution model's.
    :return:
        Resolver, or ``None`` without an execution model.
    """
    if execution_model is None:
        return None

    satellite_vaults = satellite_vaults or getattr(execution_model, "satellite_vaults", {}) or {}

    def resolver(pair: TradingPairIdentifier) -> str:
        satellite_vault = satellite_vaults.get(pair.chain_id)
        if satellite_vault is not None:
            return satellite_vault.safe_address
        return execution_model.tx_builder.get_token_delivery_address()

    return resolver


def _make_guard_resolver(execution_model, satellite_vaults: dict | None) -> Callable[[TradingPairIdentifier], LagoonGuardContext | None] | None:
    """Resolve the Lagoon guard module that validates a pair's deposit calls.

    Uses :py:func:`tradeexecutor.ethereum.lagoon.custody.resolve_lagoon_guard_context`,
    the same chain-to-Safe rule the generic router uses when it signs, so the
    decision-time check and execution ask the same module.

    :param execution_model:
        Live execution model, or ``None`` in tests and backtests.
    :param satellite_vaults:
        Effective satellite mapping, or ``None`` to use the execution model's.
    :return:
        Resolver, or ``None`` without an execution model.
    """
    if execution_model is None:
        return None
    tx_builder = getattr(execution_model, "tx_builder", None)
    mapping = satellite_vaults or getattr(execution_model, "satellite_vaults", None) or {}

    def resolver(pair: TradingPairIdentifier) -> LagoonGuardContext | None:
        return resolve_lagoon_guard_context(tx_builder, mapping, pair.chain_id)

    return resolver


def get_exchange_type(
    exchange_universe: ExchangeUniverse,
    pair: TradingPairIdentifier,
) -> ExchangeType:
    assert pair.exchange_address is not None, f"Pair missing exchange_address: {pair}"
    exchange = exchange_universe.get_by_chain_and_factory(ChainId(pair.chain_id), pair.exchange_address)
    assert exchange is not None, f"Exchange address {pair.exchange_address} for pair {pair}: data not loaded"
    return exchange.exchange_type


def create_uniswap_v2_adapter(
    web3: Web3,
    strategy_universe: TradingStrategyUniverse,
    routing_id: ProtocolRoutingId,
) -> ProtocolRoutingConfig:

    # TODO: Avoid circular imports for now
    from tradeexecutor.ethereum.uniswap_v2.uniswap_v2_live_pricing import UniswapV2LivePricing
    from tradeexecutor.ethereum.uniswap_v2.uniswap_v2_valuation import UniswapV2PoolRevaluator
    from tradeexecutor.ethereum.routing_data import create_uniswap_v2_compatible_routing

    logger.info("create_uniswap_v2_adapter(): %s", routing_id)

    assert routing_id.router_name == "uniswap-v2"
    assert len(strategy_universe.data_universe.chains) == 1
    assert len(strategy_universe.reserve_assets) == 1

    reserve = strategy_universe.get_reserve_asset()
    assert reserve.token_symbol in ("USDC", "USDT",)

    exchange_universe = strategy_universe.data_universe.exchange_universe
    chain_id = strategy_universe.get_single_chain()

    exchange = exchange_universe.get_by_chain_and_slug(chain_id, routing_id.exchange_slug)

    if exchange.exchange_slug == "quickswap":
        routing_model = create_uniswap_v2_compatible_routing(
            TradeRouting.quickswap_usdc,
            ReserveCurrency.usdc,
            chain_id,
        )
    elif exchange.exchange_slug == "sushi":
        routing_model = create_uniswap_v2_compatible_routing(
            TradeRouting.sushi_usdc,
            ReserveCurrency.usdc,
            chain_id,
        )
    elif exchange.exchange_slug == "pancakeswap-v2":
        routing_model = create_uniswap_v2_compatible_routing(
            TradeRouting.pancakeswap_usdt,
            ReserveCurrency.usdt,
            chain_id,
        )
    else:
        assert exchange.exchange_slug == "uniswap-v2", f"Expected uniswap-v2, got exchange slug {exchange.exchange_slug}"
        routing_model = create_uniswap_v2_compatible_routing(
            TradeRouting.uniswap_v2_usdc,
            ReserveCurrency.usdc,
            chain_id,
        )

    pricing_model = UniswapV2LivePricing(
        web3,
        strategy_universe.data_universe.pairs,
        routing_model,
    )

    valuation_model = UniswapV2PoolRevaluator(pricing_model)

    return ProtocolRoutingConfig(
        routing_id=routing_id,
        routing_model=routing_model,
        pricing_model=pricing_model,
        valuation_model=valuation_model,
    )


def create_uniswap_v3_adapter(
    web3: Web3,
    strategy_universe: TradingStrategyUniverse,
    routing_id: ProtocolRoutingId,
    chain_id_override: ChainId | None = None,
) -> ProtocolRoutingConfig:
    """Always the same."""

    # TODO: Avoid circular imports for now
    from tradeexecutor.ethereum.uniswap_v3.uniswap_v3_live_pricing import UniswapV3LivePricing
    from tradeexecutor.ethereum.uniswap_v3.uniswap_v3_routing import UniswapV3Routing
    from tradeexecutor.ethereum.uniswap_v3.uniswap_v3_valuation import UniswapV3PoolRevaluator
    from tradeexecutor.ethereum.routing_data import uniswap_v3_address_map

    assert routing_id.router_name == "uniswap-v3"
    assert len(strategy_universe.reserve_assets) == 1

    if chain_id_override is not None:
        chain_id = chain_id_override
        # For satellite chains, find the quote token used on that chain
        # (e.g. Base USDC for Uniswap v3 on Base).
        # Match pairs via exchange_id since exchange_slug may not be set on DEXPair.
        exchange_ids = set()
        for xc in strategy_universe.data_universe.exchange_universe.exchanges.values():
            if xc.exchange_slug == routing_id.exchange_slug:
                exchange_ids.add(xc.exchange_id)
        reserve_asset = None
        for dex_pair in strategy_universe.data_universe.pairs.iterate_pairs():
            if dex_pair.chain_id == chain_id and dex_pair.exchange_id in exchange_ids:
                reserve_asset = translate_token(dex_pair.get_quote_token(), require_decimals=False, type=None)
                break
        if reserve_asset is None:
            reserve_asset = strategy_universe.get_reserve_asset()
    else:
        chain_id = strategy_universe.get_single_chain()
        reserve_asset = strategy_universe.get_reserve_asset()

    allowed_intermediary_pairs = UNISWAP_V3_INTERMEDIATE.get(chain_id, {})

    if chain_id == ChainId.base:
        address_map = UNISWAP_V3_DEPLOYMENTS["base"]
    elif chain_id == ChainId.base_sepolia:
        address_map = UNISWAP_V3_DEPLOYMENTS["base_sepolia"]
    elif chain_id == ChainId.binance:
        address_map = UNISWAP_V3_DEPLOYMENTS["binance"]
    elif chain_id in (ChainId.ethereum, ChainId.polygon, ChainId.arbitrum):
        address_map = uniswap_v3_address_map
    else:
        raise NotImplementedError(f"Chain {chain_id} not supported for Uniswap v3 - check address maps")

    # TODO: Add intermediate tokens
    routing_model = UniswapV3Routing(
        address_map=address_map,
        chain_id=chain_id,
        reserve_token_address=reserve_asset.address,
        allowed_intermediary_pairs=allowed_intermediary_pairs,
    )

    pricing_model = UniswapV3LivePricing(
        web3,
        strategy_universe.data_universe.pairs,
        routing_model,
    )

    valuation_model = UniswapV3PoolRevaluator(pricing_model)

    return ProtocolRoutingConfig(
        routing_id=routing_id,
        routing_model=routing_model,
        pricing_model=pricing_model,
        valuation_model=valuation_model,
    )


def create_1delta_adapter(
    web3: Web3,
    strategy_universe: TradingStrategyUniverse,
    routing_id: ProtocolRoutingId,
) -> ProtocolRoutingConfig:

    # TODO: Avoid circular imports for now
    from tradeexecutor.ethereum.one_delta.one_delta_live_pricing import OneDeltaLivePricing
    from tradeexecutor.ethereum.one_delta.one_delta_routing import OneDeltaRouting
    from tradeexecutor.ethereum.one_delta.one_delta_valuation import OneDeltaPoolRevaluator


    assert routing_id.router_name == "1delta"
    assert routing_id.lending_protocol_slug == "aave"
    assert routing_id.exchange_slug == "uniswap-v3"

    assert len(strategy_universe.data_universe.chains) == 1
    assert len(strategy_universe.reserve_assets) == 1
    chain_id = strategy_universe.get_single_chain()
    chain_slug = chain_id.get_slug()
    reserve_asset = strategy_universe.get_reserve_asset()

    assert chain_slug in AAVE_V3_DEPLOYMENTS, f"Chain {chain_slug} not supported for Aave v3"
    assert chain_slug in ONE_DELTA_DEPLOYMENTS, f"Chain {chain_slug} not supported for 1delta"

    uniswap_v3_deployment = fetch_uniswap_v3_deployment(
        web3,
        "0x1F98431c8aD98523631AE4a59f267346ea31F984",
        "0xE592427A0AEce92De3Edee1F18E0157C05861564",
        "0xC36442b4a4522E871399CD717aBDD847Ab11FE88",
        "0xb27308f9F90D607463bb33eA1BeBb41C27CE5AB6",
    )

    aave_v3_deployment = fetch_aave_deployment(
        web3,
        pool_address=AAVE_V3_DEPLOYMENTS[chain_slug]["pool"],
        data_provider_address=AAVE_V3_DEPLOYMENTS[chain_slug]["data_provider"],
        oracle_address=AAVE_V3_DEPLOYMENTS[chain_slug]["oracle"],
    )

    one_delta_deployment = fetch_1delta_deployment(
        web3,
        flash_aggregator_address=ONE_DELTA_DEPLOYMENTS[chain_slug]["broker_proxy"],
        broker_proxy_address=ONE_DELTA_DEPLOYMENTS[chain_slug]["broker_proxy"],
        quoter_address=ONE_DELTA_DEPLOYMENTS[chain_slug]["quoter"],
    )

    address_map = {
        "one_delta_broker_proxy": one_delta_deployment.broker_proxy.address,
        "one_delta_quoter": one_delta_deployment.quoter.address,
        "aave_v3_pool": aave_v3_deployment.pool.address,
        "aave_v3_data_provider": aave_v3_deployment.data_provider.address,
        "aave_v3_oracle": aave_v3_deployment.oracle.address,
        "factory": uniswap_v3_deployment.factory.address,
        "router": uniswap_v3_deployment.swap_router.address,
        "position_manager": uniswap_v3_deployment.position_manager.address,
        "quoter": uniswap_v3_deployment.quoter.address
    }

    # TODO: Add intermediate tokens
    routing_model = OneDeltaRouting(
        address_map=address_map,
        chain_id=chain_id,
        reserve_token_address=reserve_asset.address,
        allowed_intermediary_pairs={},
    )

    pricing_model = OneDeltaLivePricing(
        web3,
        strategy_universe.data_universe.pairs,
        routing_model,
    )

    valuation_model = OneDeltaPoolRevaluator(pricing_model)

    return ProtocolRoutingConfig(
        routing_id=routing_id,
        routing_model=routing_model,
        pricing_model=pricing_model,
        valuation_model=valuation_model,
    )


def create_aave_v3_adapter(
    web3: Web3,
    strategy_universe: TradingStrategyUniverse,
    routing_id: ProtocolRoutingId,
) -> ProtocolRoutingConfig:

    # TODO: Avoid circular imports for now
    from tradeexecutor.ethereum.uniswap_v3.uniswap_v3_live_pricing import UniswapV3LivePricing
    from tradeexecutor.ethereum.eth_valuation import EthereumPoolRevaluator
    from tradeexecutor.ethereum.aave_v3.aave_v3_routing import AaveV3Routing

    assert routing_id.router_name == "aave-v3"
    assert routing_id.lending_protocol_slug == "aave_v3"

    assert len(strategy_universe.data_universe.chains) == 1
    assert len(strategy_universe.reserve_assets) == 1
    chain_id = strategy_universe.get_single_chain()
    chain_slug = chain_id.get_slug()
    reserve_asset = strategy_universe.get_reserve_asset()

    assert chain_slug in AAVE_V3_DEPLOYMENTS, f"Chain {chain_slug} not supported for Aave v3"

    aave_v3_deployment = fetch_aave_deployment(
        web3,
        pool_address=AAVE_V3_DEPLOYMENTS[chain_slug]["pool"],
        data_provider_address=AAVE_V3_DEPLOYMENTS[chain_slug]["data_provider"],
        oracle_address=AAVE_V3_DEPLOYMENTS[chain_slug]["oracle"],
        ausdc_address=AAVE_V3_DEPLOYMENTS[chain_slug].get("ausdc"),
    )

    address_map = {
        "aave_v3_pool": aave_v3_deployment.pool.address,
        "aave_v3_data_provider": aave_v3_deployment.data_provider.address,
        "aave_v3_oracle": aave_v3_deployment.oracle.address,
    }

    routing_model = AaveV3Routing(
        address_map=address_map,
        chain_id=chain_id,
        reserve_token_address=reserve_asset.address,
        allowed_intermediary_pairs={},
    )

    pricing_model = UniswapV3LivePricing(
        web3,
        strategy_universe.data_universe.pairs,
        routing_model,
    )

    valuation_model = EthereumPoolRevaluator(pricing_model)

    return ProtocolRoutingConfig(
        routing_id=routing_id,
        routing_model=routing_model,
        pricing_model=pricing_model,
        valuation_model=valuation_model,
    )



def create_vault_adapter(
    web3: Web3,
    strategy_universe: TradingStrategyUniverse,
    routing_id: ProtocolRoutingId,
    web3config=None,
    execution_model=None,
    simulate_redemption_with_liquidity: bool = False,
    satellite_vaults: dict | None = None,
) -> ProtocolRoutingConfig:
    """Create the ERC-4626 vault router, pricing and valuation for one routing id.

    :param satellite_vaults:
        Effective chain id to satellite Safe mapping held by the pair
        configurator. Used to give the pricing model the same guard module the
        router signs through; falls back to ``execution_model.satellite_vaults``.
    """

    # TODO: Avoid circular imports for now
    from tradeexecutor.ethereum.vault.vault_live_pricing import VaultPricing
    from tradeexecutor.ethereum.vault.vault_valuation import VaultValuator
    # from tradeexecutor.ethereum.vault.vault_routing import VaultRouting

    logger.info("create_vault_adapter(): %s", routing_id)

    assert routing_id.router_name == "vault"
    assert len(strategy_universe.reserve_assets) == 1

    reserve = strategy_universe.get_reserve_asset()
    assert reserve.token_symbol in ("USDC", "USDT",)

    owner_address_resolver = _make_token_delivery_address_resolver(execution_model, satellite_vaults)

    routing_model = VaultRouting(
        reserve.address,
        simulate_redemption_with_liquidity=simulate_redemption_with_liquidity,
    )
    pricing_model = VaultPricing(
        web3,
        web3config=web3config,
        owner_address_resolver=owner_address_resolver,
        guard_resolver=_make_guard_resolver(execution_model, satellite_vaults),
    )
    valuation_model = VaultValuator(pricing_model)

    return ProtocolRoutingConfig(
        routing_id=routing_id,
        routing_model=routing_model,
        pricing_model=pricing_model,
        valuation_model=valuation_model,
    )


def create_freqtrade_adapter(
    web3: Web3,
    strategy_universe: TradingStrategyUniverse,
    routing_id: ProtocolRoutingId,
) -> ProtocolRoutingConfig:
    """Create Freqtrade routing adapter.

    Builds FreqtradeConfig for each Freqtrade pair by combining pair.other_data
    with environment variables for sensitive credentials.

    Environment variable naming: FREQTRADE_{FREQTRADE_ID}_USERNAME and _PASSWORD
    """

    # TODO: Avoid circular imports for now
    from tradeexecutor.strategy.freqtrade.freqtrade_routing import FreqtradeRoutingModel
    from tradeexecutor.strategy.freqtrade.freqtrade_pricing import FreqtradePricingModel
    from tradeexecutor.strategy.freqtrade.freqtrade_valuation import FreqtradeValuator
    from tradeexecutor.strategy.freqtrade.config import (
        FreqtradeConfig,
        OnChainTransferExchangeConfig,
        AsterExchangeConfig,
        HyperliquidExchangeConfig,
        OrderlyExchangeConfig,
    )
    import os
    from decimal import Decimal

    logger.info("create_freqtrade_adapter(): %s", routing_id)

    assert routing_id.router_name == "freqtrade"
    assert len(strategy_universe.reserve_assets) == 1

    reserve = strategy_universe.get_reserve_asset()
    assert reserve.token_symbol in ("USDC", "USDT",)

    # Collect all Freqtrade pairs and build configs
    freqtrade_configs = {}

    if strategy_universe.data_universe.pairs:
        for pair in strategy_universe.data_universe.pairs.iterate_pairs():
            if not pair.is_freqtrade():
                continue

            freqtrade_id = pair.other_data.get("freqtrade_id")
            if not freqtrade_id:
                raise ValueError(f"Freqtrade pair {pair} missing freqtrade_id in other_data")

            # Skip if already configured (same bot used by multiple pairs)
            if freqtrade_id in freqtrade_configs:
                continue

            # Get credentials from environment variables
            username_key = f"FREQTRADE_{freqtrade_id.upper().replace('-', '_')}_USERNAME"
            password_key = f"FREQTRADE_{freqtrade_id.upper().replace('-', '_')}_PASSWORD"

            api_username = os.environ.get(username_key)
            api_password = os.environ.get(password_key)

            if not api_username or not api_password:
                raise ValueError(
                    f"Missing Freqtrade credentials for {freqtrade_id}. "
                    f"Set {username_key} and {password_key} environment variables"
                )

            # Build exchange config from other_data
            transfer_method = pair.other_data.get("freqtrade_transfer_method")
            exchange_config = None

            if transfer_method == "on_chain_transfer":
                recipient_address = pair.other_data.get("freqtrade_recipient_address")
                if not recipient_address:
                    raise ValueError(f"on_chain_transfer requires freqtrade_recipient_address for {freqtrade_id}")
                exchange_config = OnChainTransferExchangeConfig(
                    recipient_address=recipient_address,
                    fee_tolerance=Decimal(pair.other_data.get("freqtrade_fee_tolerance", "1.0")),
                    confirmation_timeout=pair.other_data.get("freqtrade_confirmation_timeout", 600),
                    poll_interval=pair.other_data.get("freqtrade_poll_interval", 10),
                )
            elif transfer_method == "aster":
                vault_address = pair.other_data.get("freqtrade_vault_address")
                if not vault_address:
                    raise ValueError(f"aster requires freqtrade_vault_address for {freqtrade_id}")
                exchange_config = AsterExchangeConfig(
                    vault_address=vault_address,
                    broker_id=pair.other_data.get("freqtrade_broker_id", 0),
                    fee_tolerance=Decimal(pair.other_data.get("freqtrade_fee_tolerance", "1.0")),
                    confirmation_timeout=pair.other_data.get("freqtrade_confirmation_timeout", 600),
                    poll_interval=pair.other_data.get("freqtrade_poll_interval", 10),
                )
            elif transfer_method == "hyperliquid":
                vault_address = pair.other_data.get("freqtrade_vault_address")
                if not vault_address:
                    raise ValueError(f"hyperliquid requires freqtrade_vault_address for {freqtrade_id}")
                exchange_config = HyperliquidExchangeConfig(
                    vault_address=vault_address,
                    is_mainnet=pair.other_data.get("freqtrade_is_mainnet", True),
                    fee_tolerance=Decimal(pair.other_data.get("freqtrade_fee_tolerance", "1.0")),
                    confirmation_timeout=pair.other_data.get("freqtrade_confirmation_timeout", 600),
                    poll_interval=pair.other_data.get("freqtrade_poll_interval", 10),
                )
            elif transfer_method == "orderly_vault":
                vault_address = pair.other_data.get("freqtrade_vault_address")
                orderly_account_id = pair.other_data.get("freqtrade_orderly_account_id")
                broker_id = pair.other_data.get("freqtrade_broker_id")
                if not vault_address or not orderly_account_id or not broker_id:
                    raise ValueError(
                        f"orderly_vault requires freqtrade_vault_address, "
                        f"freqtrade_orderly_account_id, and freqtrade_broker_id for {freqtrade_id}"
                    )
                exchange_config = OrderlyExchangeConfig(
                    vault_address=vault_address,
                    orderly_account_id=orderly_account_id,
                    broker_id=broker_id,
                    token_id=pair.other_data.get("freqtrade_token_id"),
                    fee_tolerance=Decimal(pair.other_data.get("freqtrade_fee_tolerance", "1.0")),
                    confirmation_timeout=pair.other_data.get("freqtrade_confirmation_timeout", 600),
                    poll_interval=pair.other_data.get("freqtrade_poll_interval", 10),
                )

            # Build FreqtradeConfig
            config = FreqtradeConfig(
                freqtrade_id=freqtrade_id,
                api_url=pair.other_data["freqtrade_api_url"],
                api_username=api_username,
                api_password=api_password,
                exchange_name=pair.other_data["freqtrade_exchange"],
                reserve_currency=reserve.address,
                exchange=exchange_config,
            )

            freqtrade_configs[freqtrade_id] = config

    if not freqtrade_configs:
        raise ValueError("No Freqtrade pairs found in universe")

    # Create routing, pricing, and valuation models
    routing_model = FreqtradeRoutingModel(freqtrade_configs)

    # Create FreqtradeClients for pricing model
    from tradeexecutor.strategy.freqtrade.freqtrade_client import FreqtradeClient
    freqtrade_clients = {}
    for freqtrade_id, config in freqtrade_configs.items():
        freqtrade_clients[freqtrade_id] = FreqtradeClient(
            config.api_url,
            config.api_username,
            config.api_password,
        )

    pricing_model = FreqtradePricingModel(freqtrade_clients)
    valuation_model = FreqtradeValuator(pricing_model)

    return ProtocolRoutingConfig(
        routing_id=routing_id,
        routing_model=routing_model,
        pricing_model=pricing_model,
        valuation_model=valuation_model,
    )


def create_hypercore_vault_adapter(
    routing_id: ProtocolRoutingId,
    hypercore_vault_value_func: Callable | None = None,
    web3: Web3 | None = None,
    execution_model=None,
    strategy_universe: "TradingStrategyUniverse | None" = None,
    simulate: bool = False,
    hypercore_market_data_source: "HypercoreVaultMarketDataSource | None" = None,
    candle_universe: "GroupedCandleUniverse | None" = None,
    lockup_func: Callable | None = None,
) -> ProtocolRoutingConfig:
    """Create adapter for Hypercore native vault positions.

    Hypercore vault positions are valued via the Hyperliquid info API,
    not through on-chain ERC-4626 share price queries.

    When ``execution_model`` is provided, a real
    :py:class:`~tradeexecutor.ethereum.vault.hypercore_routing.HypercoreVaultRouting`
    is created for on-chain deposit/withdrawal execution.

    :param routing_id:
        Protocol routing identifier for this adapter.

    :param hypercore_vault_value_func:
        Callable that takes a :py:class:`TradingPairIdentifier` and returns
        the vault equity as a :py:class:`~decimal.Decimal`.
        Created via :py:func:`~tradeexecutor.ethereum.vault.hypercore_vault.create_hypercore_vault_value_func`.

    :param web3:
        HyperEVM Web3 connection.

    :param execution_model:
        Execution model with ``tx_builder.vault`` (LagoonVault) and
        ``tx_builder.hot_wallet`` (deployer HotWallet).

    :param strategy_universe:
        Strategy universe for reserve asset lookup.

    :param simulate:
        If ``True``, use batched multicall (all steps in one tx) instead of
        two-phase deposit with escrow wait, and skip Hyperliquid API calls
        for pricing/valuation.  Used in Anvil fork testing where the
        Hyperliquid API has no data for the forked Safe.
    """
    from tradeexecutor.ethereum.vault.hypercore_valuation import (
        HypercoreVaultPricing,
        HypercoreVaultValuator,
    )
    from tradeexecutor.ethereum.vault.hypercore_routing import HypercoreVaultRouting

    if hypercore_vault_value_func is None and hypercore_market_data_source is None:
        logger.warning(
            "Hypercore vault routing without value_func or market_data_source — "
            "pricing will use candle data only (display mode). "
            "Trade execution requiring live prices will fail."
        )

    safe_address_resolver = _make_token_delivery_address_resolver(execution_model)

    pricing_model = HypercoreVaultPricing(
        hypercore_vault_value_func,
        safe_address_resolver=safe_address_resolver,
        simulate=simulate,
        market_data_source=hypercore_market_data_source,
        candle_universe=candle_universe,
    )
    valuation_model = HypercoreVaultValuator(
        hypercore_vault_value_func,
        simulate=simulate,
        market_data_source=hypercore_market_data_source,
        lockup_func=lockup_func,
    )

    routing_model = None
    if execution_model is not None and web3 is not None and strategy_universe is not None and hasattr(execution_model.tx_builder, 'vault'):
        # For multichain deployments, use satellite vault on HyperEVM
        # instead of the primary chain's LagoonVault
        lagoon_vault = execution_model.tx_builder.vault
        reserve_token_address = strategy_universe.get_reserve_asset().address
        satellite_vaults = getattr(execution_model, 'satellite_vaults', {})
        hypercore_chain_id = web3.eth.chain_id
        if hypercore_chain_id in satellite_vaults:
            lagoon_vault = satellite_vaults[hypercore_chain_id]
            # A satellite Safe holds HyperEVM's own USDC, not the master chain's reserve token:
            # approving or reading the master chain's address on HyperEVM hits a contract the guard never whitelisted.
            reserve_token_address = USDC_NATIVE_TOKEN[hypercore_chain_id].lower()
            logger.info(
                "Using satellite vault on chain %d for Hypercore routing: %s, USDC %s",
                hypercore_chain_id,
                lagoon_vault.safe_address,
                reserve_token_address,
            )

        deployer = execution_model.tx_builder.hot_wallet
        if hypercore_chain_id != execution_model.tx_builder.chain_id:
            # HyperEVM is a satellite chain here. The routing syncs its deployer
            # against HyperEVM and signs with it, which would corrupt the
            # primary chain's nonce counter.
            deployer = execution_model.web3config.get_hot_wallet(ChainId(hypercore_chain_id))
        routing_model = HypercoreVaultRouting(
            web3=web3,
            lagoon_vault=lagoon_vault,
            deployer=deployer,
            reserve_token_address=reserve_token_address,
            simulate=simulate,
        )
        logger.info(
            "Created HypercoreVaultRouting for vault %s (simulate=%s)",
            lagoon_vault.safe_address,
            simulate,
        )

    return ProtocolRoutingConfig(
        routing_id=routing_id,
        routing_model=routing_model,
        pricing_model=pricing_model,
        valuation_model=valuation_model,
    )


def create_exchange_account_adapter(
    routing_id: ProtocolRoutingId,
    account_value_func: Callable | None = None,
    web3=None,
) -> ProtocolRoutingConfig:
    """Create adapter for exchange account pairs (Derive, etc.).

    Exchange account positions are valued via an external API,
    not through on-chain routing.

    :param web3:
        Optional Web3 instance for block number tracking in valuations.
        When provided, the valuator captures the block once per call and
        persists it in ``ValuationUpdate`` and ``BalanceUpdate`` events.
    """
    from tradeexecutor.exchange_account.pricing import ExchangeAccountPricingModel
    from tradeexecutor.exchange_account.valuation import ExchangeAccountValuator

    assert account_value_func is not None, \
        "account_value_func is required for exchange account routing. " \
        "Set DERIVE_SESSION_PRIVATE_KEY or similar credentials."

    pricing_model = ExchangeAccountPricingModel(account_value_func)
    valuation_model = ExchangeAccountValuator(pricing_model, web3=web3)

    return ProtocolRoutingConfig(
        routing_id=routing_id,
        routing_model=None,
        pricing_model=pricing_model,
        valuation_model=valuation_model,
    )


def create_lighter_adapter(
    routing_id: ProtocolRoutingId,
    reserve_token_address: str,
    web3: Web3 | None = None,
    key_management: LighterKeyManagement | None = None,
    session: LighterSession | None = None,
    hypersync_api_key: str | None = None,
) -> ProtocolRoutingConfig:
    """Create the Lighter custody-transfer router and public valuator.

    :param routing_id:
        Generic-router identifier for the Lighter exchange account.
    :param reserve_token_address:
        USDC reserve token address shared by Safe and Lighter.
    :param web3:
        Optional chain reader used to anchor valuations to a block.
    :param key_management:
        Optional private withdrawal settings parsed at the CLI boundary.
    :param session:
        Reusable public Lighter session shared with account valuation.
    :param hypersync_api_key:
        Explicit HyperSync credential; disabled or absent credentials use RPC in executor callers.
    :return:
        Lighter routing, pricing, and valuation models.
    """
    assert routing_id.router_name == "lighter"
    session = session or create_executor_lighter_session()
    account_value_func = create_lighter_account_value_func(session)
    available_balance_func = create_lighter_available_balance_func(session)
    pricing_model = ExchangeAccountPricingModel(account_value_func, available_balance_func)
    valuation_model = ExchangeAccountValuator(pricing_model, web3=web3)
    routing_model = LighterRouting(
        reserve_token_address,
        key_management=key_management,
        session=session,
        hypersync_api_key=hypersync_api_key,
    )
    return ProtocolRoutingConfig(
        routing_id=routing_id,
        routing_model=routing_model,
        pricing_model=pricing_model,
        valuation_model=valuation_model,
    )


def create_lighter_pool_adapter(
    routing_id: ProtocolRoutingId,
    key_management: LighterKeyManagement | None = None,
    session: LighterSession | None = None,
    hypersync_api_key: str | None = None,
) -> ProtocolRoutingConfig:
    """Create the Lighter public-pool router, live pricing and valuation.

    Pools are executed through the Ethereum satellite Safe and the Lighter
    API; they never use the generic ERC-4626 adapter. See
    :py:mod:`tradeexecutor.ethereum.lighter.lighter_pool_routing`.

    :param routing_id:
        Generic-router identifier ``lighter_pool``.
    :param key_management:
        CLI-parsed Lighter API keys and wait settings. Required for
        execution; pricing and valuation work without it.
    :param session:
        Optional Lighter API session shared by pricing, valuation and routing.
    :param hypersync_api_key:
        Explicit HyperSync credential; disabled or absent credentials use RPC in executor callers.
    :return:
        Pool routing, pricing and valuation models.
    """
    assert routing_id.router_name == "lighter_pool"
    pricing_model = LighterPoolPricing(session)
    operator = key_management.operator_record if key_management is not None else None
    valuation_model = LighterPoolValuator(pricing_model, account_index=operator.account_index if operator else None)
    routing_model = LighterPoolRouting(
        LIGHTER_USDC_ETHEREUM,
        key_management=key_management,
        session=session,
        hypersync_api_key=hypersync_api_key,
    )
    return ProtocolRoutingConfig(
        routing_id=routing_id,
        routing_model=routing_model,
        pricing_model=pricing_model,
        valuation_model=valuation_model,
    )


def create_cctp_bridge_adapter(
    web3config: "Web3Config",
    routing_id: ProtocolRoutingId,
    custody_address_resolver: Callable[[int], str] | None = None,
    skip_attestation: bool = False,
) -> ProtocolRoutingConfig:
    """Create adapter for CCTP bridge pairs.

    CCTP bridge positions transfer USDC between chains via Circle's
    Cross-Chain Transfer Protocol. Price is always 1:1 with zero fees.

    :param web3config:
        Web3Config with connections to all chains involved in bridging.
    :param routing_id:
        The protocol routing identifier.
    :param custody_address_resolver:
        Optional callable mapping chain_id to the custody address on that
        chain.  Built by :py:func:`_make_cctp_custody_resolver`.
    """
    from tradeexecutor.ethereum.cctp.pricing import CctpBridgePricingModel
    from tradeexecutor.ethereum.cctp.routing import CctpBridgeRouting
    from tradeexecutor.ethereum.cctp.valuation import CctpBridgeValuationModel

    routing_model = CctpBridgeRouting(
        web3config,
        custody_address_resolver=custody_address_resolver,
        skip_attestation=skip_attestation,
    )
    pricing_model = CctpBridgePricingModel()
    valuation_model = CctpBridgeValuationModel()

    return ProtocolRoutingConfig(
        routing_id=routing_id,
        routing_model=routing_model,
        pricing_model=pricing_model,
        valuation_model=valuation_model,
    )


class EthereumPairConfigurator(PairConfigurator):
    """Set up routes for EVM trading pairs.

    Supported protocols

    - 1delta

    - Uniswap v2 likes

    - Uniswap v3 likes

    - Aave v3

    - ERC-4626 vaults

    - CCTP bridge (cross-chain USDC)
    """

    def __init__(
        self,
        web3: Web3,
        strategy_universe: TradingStrategyUniverse | None,
        account_value_func: Callable | None = None,
        hypercore_market_data_source: "HypercoreVaultMarketDataSource | None" = None,
        web3config: "Web3Config | None" = None,
        satellite_vaults: dict | None = None,
        execution_model=None,
        lighter_key_management: LighterKeyManagement | None = None,
    ):
        """Initialise pair configuration.

        :param web3:
            Web3 connection to the active blockchain (default chain).

        :param strategy_universe:
            The initial strategy universe.

            TODO: Currently only reserve currency, exchange and pair data is used.
            Candle data is discarded.

        :param account_value_func:
            Optional function to query exchange account values.
            Required when the universe contains exchange account pairs.
            Signature: (pair: TradingPairIdentifier) -> Decimal

        :param web3config:
            Optional Web3Config with connections to multiple chains.
            Required for CCTP bridge routing which needs access to both
            source and destination chain connections.

        :param satellite_vaults:
            Optional mapping of chain_id -> AutomatedSafe for satellite
            Lagoon vault deployments. Used by GenericRouting to create
            LagoonTransactionBuilder for satellite chain trades.

        :param execution_model:
            Optional execution model (e.g. ``LagoonExecution``).
            When provided, ``account_value_func``, ``web3config``, and
            ``satellite_vaults`` are extracted from it as fallbacks
            (explicit kwargs still take priority).
            Required when the universe contains GMX exchange account pairs.

        :param lighter_key_management:
            Optional private Lighter withdrawal settings parsed at the CLI boundary.
        """

        assert isinstance(web3, Web3)
        assert isinstance(strategy_universe, TradingStrategyUniverse)

        self.web3 = web3
        self.execution_model = execution_model

        # Explicit kwargs take priority; fall back to execution_model attributes
        self.web3config = web3config or getattr(execution_model, "web3config", None)
        self.account_value_func = account_value_func or getattr(execution_model, "account_value_func", None)
        self.satellite_vaults = satellite_vaults or getattr(execution_model, "satellite_vaults", None) or {}
        self.hypercore_market_data_source = hypercore_market_data_source or getattr(execution_model, "hypercore_market_data_source", None)
        self.lighter_key_management = lighter_key_management or getattr(execution_model, "lighter_key_management", None)
        self.hypersync_api_key = getattr(execution_model, "hypersync_api_key", None)
        self.lighter_session: LighterSession | None = None
        self.vault_valuation_func = None
        self.vault_simulate_redemption_with_liquidity = False

        # Validate external exchange-account topology before any protocol
        # auto-discovery can return early because an account value function was
        # supplied by the execution model.
        self._validate_external_account_protocols(strategy_universe)

        # Auto-discover GMX exchange account pairs in the universe
        # and wire up the GMX value func if not already provided
        self._auto_discover_gmx(strategy_universe)

        # Auto-discover Lighter account pairs from public universe metadata.
        self._auto_discover_lighter(strategy_universe)

        # Auto-discover Hypercore vault pairs and wire up value func
        self._auto_discover_hypercore_vault(strategy_universe)

        super().__init__(strategy_universe)

    @staticmethod
    def _validate_external_account_protocols(strategy_universe: TradingStrategyUniverse) -> None:
        """Reject unsupported mixtures of external exchange-account protocols."""
        validate_lighter_exchange_account_pairs(strategy_universe.iterate_pairs())

    def _auto_discover_gmx(self, strategy_universe: TradingStrategyUniverse):
        """Auto-discover GMX exchange account pairs and wire up the value func.

        Scans the strategy universe for GMX exchange account pairs.
        If found and no GMX-capable value func is already set, creates
        one using the execution model.

        This enables GMX support without requiring ``GMX_ENABLED=true``
        in the CLI — the universe itself drives discovery.
        """
        from tradeexecutor.exchange_account.gmx import create_gmx_account_value_func, create_gmx_vault_valuation_func, has_gmx_exchange_account_pairs

        if not has_gmx_exchange_account_pairs(strategy_universe):
            return

        # Check if existing func already handles GMX
        if self.account_value_func is not None:
            return

        assert self.execution_model is not None, \
            "GMX exchange account pairs found but no execution_model provided — " \
            "pass execution_model to EthereumPairConfigurator"

        # Auto-create GMX value func from the execution model
        gmx_func = create_gmx_account_value_func(self.execution_model)
        self.account_value_func = gmx_func

        # Create strategy-specific NAV calculation function for the Lagoon sync model.
        # This uses the on-chain Safe balance instead of stale portfolio reserves,
        # because FreqTrade moves USDC in/out of the Safe without the trade engine knowing.
        web3 = self.execution_model.web3
        safe_address = self.execution_model.tx_builder.get_token_delivery_address()
        reserve_asset = strategy_universe.get_reserve_asset()
        self.vault_valuation_func = create_gmx_vault_valuation_func(web3, safe_address, reserve_asset)

        logger.info("Auto-discovered GMX exchange account pairs — wired up GMX value func")

    def _auto_discover_lighter(self, strategy_universe: TradingStrategyUniverse) -> None:
        """Auto-discover the Lighter accounts and wire account/NAV readers.

        The universe holds one master account pair and any sub-account
        pairs. The Lagoon NAV includes every one of them.
        """
        pairs = validate_lighter_exchange_account_pairs(
            strategy_universe.iterate_pairs()
        )
        if not pairs:
            return

        if self.account_value_func is not None:
            raise ValueError(
                "Lighter exchange-account pairs require the built-in public "
                "Lighter account value function; remove the preconfigured account value function"
            )

        assert self.execution_model is not None, (
            "Lighter exchange account pairs found but no execution_model provided — "
            "pass execution_model to EthereumPairConfigurator"
        )
        if self.web3.eth.chain_id != LIGHTER_ETHEREUM_DEPLOYMENT_CHAIN_ID:
            raise ValueError(
                "Lighter exchange-account valuation requires the Ethereum deployment"
            )
        account_indices = [int(pair.get_exchange_account_id()) for pair in pairs]

        web3 = self.execution_model.web3
        safe_address = self.execution_model.tx_builder.get_token_delivery_address()
        reserve_asset = strategy_universe.get_reserve_asset()
        if reserve_asset.chain_id != LIGHTER_ETHEREUM_DEPLOYMENT_CHAIN_ID:
            raise ValueError(
                "Lighter exchange-account valuation requires an Ethereum reserve asset"
            )
        if reserve_asset.address.lower() != LIGHTER_USDC_ETHEREUM.lower():
            raise ValueError(
                "Lighter exchange-account valuation requires native Ethereum USDC"
            )

        # Keep one unauthenticated HTTP session for both account and NAV reads.
        self.lighter_session = create_executor_lighter_session()
        self.account_value_func = create_lighter_account_value_func(self.lighter_session)

        self.vault_valuation_func = create_lighter_vault_valuation_func(
            web3=web3,
            safe_address=safe_address,
            reserve_asset=reserve_asset,
            account_indices=account_indices,
            session=self.lighter_session,
        )
        logger.info(
            "Auto-discovered Lighter accounts %s — wired public account and vault valuation functions",
            account_indices,
        )

    def _auto_discover_hypercore_vault(self, strategy_universe: TradingStrategyUniverse):
        """Auto-discover Hypercore vault pairs and wire up the value func.

        Scans the strategy universe for vault pairs on the synthetic
        Hypercore chain (chain_id 9999) via ``is_hyperliquid_vault()``.
        If found, creates a value func using the execution model.
        """
        has_hypercore = False
        for pair in strategy_universe.iterate_pairs():
            if pair.is_hyperliquid_vault():
                has_hypercore = True
                break

        if not has_hypercore:
            return

        if hasattr(self, "hypercore_vault_value_func") and self.hypercore_vault_value_func is not None:
            return

        from tradeexecutor.ethereum.vault.hypercore_vault import create_hypercore_vault_value_func, create_hypercore_vault_lockup_func
        if not hasattr(self.execution_model, 'tx_builder') or not hasattr(self.execution_model.tx_builder, 'vault'):
            # Hot wallet mode doesn't have a vault object — value func
            # cannot be created. Pricing will fall back to candle data.
            logger.info("Hypercore vault value func not available (no vault in tx_builder, hot wallet mode?)")
            return
        self.hypercore_vault_value_func = create_hypercore_vault_value_func(
            self.execution_model,
            bypass_cache=True,
        )
        self.hypercore_vault_lockup_func = create_hypercore_vault_lockup_func(self.execution_model)
        logger.info("Auto-discovered Hypercore vault pairs — wired up Hypercore value func")

    def get_web3_for_chain(self, chain_id: int) -> Web3:
        """Get a Web3 connection for a specific chain.

        Falls back to self.web3 if no Web3Config is available.

        :param chain_id:
            The chain id to get a connection for.
        :return:
            Web3 connection for the specified chain.
        """
        if self.web3config is not None:
            connection = self.web3config.get_connection(ChainId(chain_id))
            if connection is not None:
                return connection
        return self.web3

    def get_supported_routers(self) -> Set[ProtocolRoutingId]:
        return default_supported_routers(self.strategy_universe)

    def create_config(self, routing_id: ProtocolRoutingId, three_leg_resolution=True, pairs: PandasPairUniverse=None) -> ProtocolRoutingConfig:
        if routing_id.router_name == "1delta":
            return create_1delta_adapter(self.web3, self.strategy_universe, routing_id)
        elif routing_id.router_name == "uniswap-v2":
            return create_uniswap_v2_adapter(self.web3, self.strategy_universe, routing_id)
        elif routing_id.router_name == "uniswap-v3":
            # For multichain universes, determine the chain from the exchange's pairs
            chain_id_override = None
            if len(self.strategy_universe.data_universe.chains) > 1 and routing_id.exchange_slug:
                for xc in self.strategy_universe.data_universe.exchange_universe.exchanges.values():
                    if xc.exchange_slug == routing_id.exchange_slug:
                        chain_id_override = xc.chain_id
                        break
            web3 = self.get_web3_for_chain(chain_id_override.value) if chain_id_override else self.web3
            return create_uniswap_v3_adapter(web3, self.strategy_universe, routing_id, chain_id_override=chain_id_override)
        elif routing_id.router_name == "aave-v3":
            return create_aave_v3_adapter(self.web3, self.strategy_universe, routing_id)
        elif routing_id.router_name == "hypercore_vault":
            # Resolve the correct web3 for the Hypercore vault chain
            hypercore_web3 = self.web3
            if self.web3config and len(self.strategy_universe.data_universe.chains) > 1:
                for pair in self.strategy_universe.iterate_pairs():
                    if pair.is_hyperliquid_vault():
                        vault_chain_id = pair.chain_id
                        hypercore_web3 = self.web3config.get_connection(ChainId(vault_chain_id))
                        break
            simulate = getattr(self.execution_model, 'mainnet_fork', False) if self.execution_model else False
            return create_hypercore_vault_adapter(
                routing_id,
                getattr(self, "hypercore_vault_value_func", None),
                web3=hypercore_web3,
                execution_model=self.execution_model,
                strategy_universe=self.strategy_universe,
                simulate=simulate,
                hypercore_market_data_source=self.hypercore_market_data_source,
                candle_universe=self.strategy_universe.data_universe.candles if self.strategy_universe else None,
                lockup_func=getattr(self, "hypercore_vault_lockup_func", None),
            )
        elif routing_id.router_name == "vault":
            return create_vault_adapter(
                self.web3,
                self.strategy_universe,
                routing_id,
                web3config=self.web3config,
                execution_model=self.execution_model,
                simulate_redemption_with_liquidity=self.vault_simulate_redemption_with_liquidity,
                satellite_vaults=self.satellite_vaults,
            )
        elif routing_id.router_name == "freqtrade":
            return create_freqtrade_adapter(self.web3, self.strategy_universe, routing_id)
        elif routing_id.router_name == "exchange_account":
            return create_exchange_account_adapter(routing_id, self.account_value_func, web3=self.web3)
        elif routing_id.router_name == "lighter":
            reserve = self.strategy_universe.get_reserve_asset()
            return create_lighter_adapter(
                routing_id,
                reserve.address,
                web3=self.web3,
                key_management=self.lighter_key_management,
                session=self.lighter_session,
                hypersync_api_key=self.hypersync_api_key,
            )
        elif routing_id.router_name == "lighter_pool":
            return create_lighter_pool_adapter(
                routing_id,
                key_management=self.lighter_key_management,
                hypersync_api_key=self.hypersync_api_key,
            )
        elif routing_id.router_name == "cctp-bridge":
            # Resolve primary custody address from the execution model's
            # vault (Lagoon Safe) or tx_builder (hot wallet).
            primary_custody_address = None
            fallback_address = None
            if self.execution_model is not None:
                tx_builder = getattr(self.execution_model, "tx_builder", None)
                if tx_builder is not None:
                    vault = getattr(tx_builder, "vault", None)
                    if vault is not None:
                        primary_custody_address = vault.safe_address
                    else:
                        fallback_address = tx_builder.get_erc_20_balance_address()

            # Determine primary chain ID for strict satellite validation
            primary_chain_id = None
            if hasattr(self, 'strategy_universe') and self.strategy_universe is not None:
                primary_chain = getattr(self.strategy_universe, 'primary_chain', None)
                if primary_chain is not None:
                    primary_chain_id = primary_chain.value

            custody_resolver = _make_cctp_custody_resolver(
                satellite_vaults=self.satellite_vaults or None,
                primary_custody_address=primary_custody_address,
                fallback_address=fallback_address,
                primary_chain_id=primary_chain_id,
            )
            # Skip attestation polling on Anvil forks where Circle's Iris API
            # is unavailable.  The test environment spoofs the receive manually.
            # Detection order: execution_model flag, web3config flag, Anvil
            # client version string, UNIT_TESTING env var.
            skip_attestation = False
            if self.execution_model is not None:
                skip_attestation = getattr(self.execution_model, 'mainnet_fork', False)
            if not skip_attestation and self.web3config is not None:
                skip_attestation = self.web3config.is_mainnet_fork()
            if not skip_attestation and self.web3 is not None:
                try:
                    skip_attestation = self.web3.client_version.startswith("anvil/")
                except Exception:
                    pass
            if not skip_attestation:
                import os
                skip_attestation = os.environ.get("UNIT_TESTING", "").lower() in ("true", "1", "yes")
            return create_cctp_bridge_adapter(
                self.web3config, routing_id,
                custody_address_resolver=custody_resolver,
                skip_attestation=skip_attestation,
            )
        else:
            raise NotImplementedError(f"Cannot route exchange {routing_id}")

    def match_router(self, pair: TradingPairIdentifier) -> ProtocolRoutingId:
        return default_match_router(self.strategy_universe, pair)


UNISWAP_V3_INTERMEDIATE = {
    ChainId.ethereum: {
        # Route WETH through WETH-USDC 5 BPS
        # https://tradingstrategy.ai/trading-view/ethereum/uniswap-v3/eth-usdc-fee-5
        "0xc02aaa39b223fe8d0a0e5c4f27ead9083c756cc2": "0x88e6a0c2ddd26feeb64f039a2c41296fcb3f5640",
    },

    ChainId.base: {
        # Route WETH through WETH-USDC 5 BPS
        # https://coinmarketcap.com/dexscan/base/0xd0b53d9277642d899df5c87a3966a349a798f224/
        "0x4200000000000000000000000000000000000006": "0xd0b53d9277642d899df5c87a3966a349a798f224",
    }
}
