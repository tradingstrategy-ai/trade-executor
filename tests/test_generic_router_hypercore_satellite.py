"""Test that GenericRouting maps synthetic Hypercore chain 9999 to HyperEVM 999.

Hypercore vault pairs use synthetic chain_id 9999, but satellite vaults
are keyed by the real HyperEVM chain_id 999. Without the mapping,
GenericRouting.setup_trades() crashes with:

    AssertionError: No satellite vault configured for chain 9999

1. Build a GenericRouting with satellite_vaults keyed by 999
2. Create a real GenericRoutingState with a HypercoreVaultRouting state entry
3. Use a real LagoonTransactionBuilder subclass for the isinstance check
4. Call setup_trades — verify it does NOT crash with the satellite lookup error
5. Check trades are signed for the HyperEVM Safe with one shared wallet
"""

from types import SimpleNamespace
from unittest.mock import MagicMock

from eth_defi.compat import native_datetime_utc_now
from eth_defi.hotwallet import HotWallet
from eth_account import Account
from tradingstrategy.chain import ChainId

from tradeexecutor.ethereum.lagoon.tx import LagoonTransactionBuilder
from tradeexecutor.ethereum.web3config import Web3Config
from tradeexecutor.ethereum.vault.hypercore_vault import create_hypercore_vault_pair
from tradeexecutor.state.identifier import AssetIdentifier
from tradeexecutor.state.state import State
from tradeexecutor.state.trade import TradeExecution, TradeType
from tradeexecutor.strategy.generic.generic_router import GenericRouting, GenericRoutingState
from tradeexecutor.strategy.generic.pair_configurator import ProtocolRoutingId, ProtocolRoutingConfig
from tradeexecutor.strategy.trading_strategy_universe import TradingStrategyUniverse


TEST_PRIVATE_KEY = "0xac0974bec39a17e36ba4a6b4d238ff944bacb478cbed5efcae784d7bf4f2ff80"
TEST_ACCOUNT = Account.from_key(TEST_PRIVATE_KEY)


class _TestLagoonTransactionBuilder(LagoonTransactionBuilder):
    """Subclass of LagoonTransactionBuilder that skips the real constructor.

    We need isinstance(tx_builder, LagoonTransactionBuilder) to return True
    at generic_router.py line 199, but we cannot construct a real
    LagoonTransactionBuilder without deployed contracts. This subclass
    sets the required attributes directly.
    """

    def __init__(self, chain_id: int, hot_wallet: HotWallet):
        # Skip super().__init__() — it needs vault.web3 from a real contract.
        # Set only the attributes that GenericRouting.setup_trades() reads.
        self.chain_id = chain_id
        self.hot_wallet = hot_wallet
        self.vault = SimpleNamespace(safe_address="0x4444444444444444444444444444444444444444")
        self.extra_gnosis_gas = 0
        self.web3 = SimpleNamespace(eth=SimpleNamespace(chain_id=chain_id))


def test_hypercore_satellite_vault_lookup_maps_chain_9999_to_999() -> None:
    """Verify GenericRouting maps synthetic chain 9999 to HyperEVM 999 for satellite lookup.

    1. Build the HyperCore pair and a GenericRouting with a HyperEVM satellite vault.
    2. Install a state-checkpoint callback and a child-router recorder.
    3. Build a real routing state with a Lagoon transaction builder.
    4. Create a trade for the synthetic HyperCore chain.
    5. Call setup_trades twice, as for two trades in one cycle.
    6. Verify callback propagation, the HyperEVM Safe, and one shared wallet.
    """
    # 1. Build the HyperCore pair and a GenericRouting with a HyperEVM satellite vault.
    usdc = AssetIdentifier(
        chain_id=ChainId.hyperliquid.value,
        address="0xb88339CB7199b77E23DB6E890353E22632Ba630f",
        token_symbol="USDC",
        decimals=6,
    )
    pair = create_hypercore_vault_pair(quote=usdc, vault_address="0x1111111111111111111111111111111111111111")
    assert pair.chain_id == ChainId.hypercore.value  # 9999

    # 2. Build pair_configurator with match_router/get_config and satellite_vaults
    satellite_vault = SimpleNamespace(
        safe_address="0x2222222222222222222222222222222222222222",
        trading_strategy_module_address="0x3333333333333333333333333333333333333333",
    )

    # A stub routing model recording the builder it is asked to sign with
    propagated_callbacks = []
    used_builders = []
    stub_routing_model = SimpleNamespace(
        set_pre_broadcast_state_sync_callback=propagated_callbacks.append,
        setup_trades=lambda routing_state, **kwargs: used_builders.append(routing_state.tx_builder),
    )

    hypercore_routing_id = ProtocolRoutingId(router_name="hypercore_vault", exchange_slug=None)
    hypercore_config = ProtocolRoutingConfig(
        routing_id=hypercore_routing_id,
        routing_model=stub_routing_model,
        pricing_model=None,
        valuation_model=None,
    )

    web3_999 = SimpleNamespace(
        eth=SimpleNamespace(
            chain_id=999,
            get_transaction_count=lambda addr, block="latest": 0,
        ),
        provider=SimpleNamespace(),
    )
    satellite_vault.web3 = web3_999
    hot_wallet = HotWallet(TEST_ACCOUNT)
    web3config = Web3Config(connections={ChainId.hyperliquid: web3_999})
    web3config.set_hot_wallet(ChainId.arbitrum, hot_wallet)

    pair_configurator = SimpleNamespace(
        satellite_vaults={ChainId.hyperliquid.value: satellite_vault},
        web3config=web3config,
        match_router=lambda p: hypercore_routing_id,
        get_config=lambda rid: hypercore_config,
    )

    routing = GenericRouting(pair_configurator)

    # 2. Install a state-checkpoint callback and a child-router recorder.
    checkpoint_callback = MagicMock()
    routing.set_pre_broadcast_state_sync_callback(checkpoint_callback)

    # 3. Build a real routing state with a Lagoon transaction builder.
    tx_builder = _TestLagoonTransactionBuilder(
        chain_id=ChainId.arbitrum.value,  # Primary chain (not HyperEVM)
        hot_wallet=hot_wallet,
    )

    # The router_state needs tx_builder for the satellite chain swap
    router_state = SimpleNamespace(tx_builder=tx_builder)

    # Use a minimal TradingStrategyUniverse — GenericRoutingState asserts on it
    from tradingstrategy.universe import Universe
    from tradingstrategy.exchange import ExchangeUniverse
    data_universe = Universe(
        time_bucket=None,
        chains={ChainId.hypercore},
        exchange_universe=ExchangeUniverse.from_collection([]),
    )
    strategy_universe = TradingStrategyUniverse(
        data_universe=data_universe,
        reserve_assets=[usdc],
    )

    routing_state = GenericRoutingState(
        strategy_universe=strategy_universe,
        state_map={"hypercore_vault": router_state},
    )

    # 4. Create a trade for the synthetic HyperCore chain.
    trade = TradeExecution(
        trade_id=1,
        position_id=1,
        trade_type=TradeType.rebalance,
        pair=pair,
        planned_quantity=5.0,
        planned_reserve=5.0,
        planned_price=1.0,
        reserve_currency=pair.quote,
        opened_at=native_datetime_utc_now(),
    )
    state = State()

    # 5. Call setup_trades twice, as for two trades in one cycle.
    for _ in range(2):
        routing.setup_trades(
            state=state,
            routing_state=routing_state,
            trades=[trade],
        )

    # 6. Verify callback propagation, the HyperEVM Safe, and one shared wallet.
    # satellite_vaults is keyed by 999, so a lookup by 9999 would have raised.
    assert propagated_callbacks == [checkpoint_callback] * 2
    assert [builder.vault for builder in used_builders] == [satellite_vault] * 2
    assert used_builders[0].hot_wallet is used_builders[1].hot_wallet
    assert used_builders[0].hot_wallet is not hot_wallet
    assert router_state.tx_builder is tx_builder
