"""Test the multichain Uniswap v3 adapter against pair dataset metadata."""

from types import SimpleNamespace
from unittest.mock import Mock

from tradingstrategy.chain import ChainId
from tradingstrategy.pair import DEXPair, PandasPairUniverse
from web3 import Web3

from tradeexecutor.ethereum.ethereum_protocol_adapters import create_uniswap_v3_adapter
from tradeexecutor.strategy.generic.pair_configurator import ProtocolRoutingId


def test_uniswap_v3_satellite_reserve_accepts_integral_float_decimals():
    """Build the Base adapter when the dataset represents USDC decimals as 6.0."""
    base_usdc = "0x833589fcd6edb6e08f4c7c32d4f71b54bda02913"
    pair = DEXPair(
        pair_id=1,
        chain_id=ChainId.base,
        exchange_id=1,
        address="0x0000000000000000000000000000000000000001",
        token0_address="0x4200000000000000000000000000000000000006",
        token0_symbol="WETH",
        token0_decimals=18,
        token1_address=base_usdc,
        token1_symbol="USDC",
        token1_decimals=6.0,
        base_token_symbol="WETH",
        quote_token_symbol="USDC",
    )
    pairs = Mock(spec=PandasPairUniverse)
    pairs.iterate_pairs.return_value = iter([pair])
    exchange = SimpleNamespace(exchange_id=1, exchange_slug="uniswap-v3")
    universe = SimpleNamespace(
        reserve_assets=[object()],
        data_universe=SimpleNamespace(pairs=pairs, exchange_universe=SimpleNamespace(exchanges={1: exchange})),
    )

    config = create_uniswap_v3_adapter(
        Web3(),
        universe,
        ProtocolRoutingId(router_name="uniswap-v3", exchange_slug="uniswap-v3"),
        chain_id_override=ChainId.base,
    )

    assert config.routing_model.chain_id == ChainId.base
    assert config.routing_model.reserve_token_address == base_usdc
