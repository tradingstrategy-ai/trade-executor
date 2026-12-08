"""Offline Trading Strategy dataset and market inputs for the vault gas example."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
from tradingstrategy.alternative_data.vault import load_multiple_vaults
from tradingstrategy.candle import GroupedCandleUniverse
from tradingstrategy.chain import ChainId
from tradingstrategy.exchange import ExchangeUniverse
from tradingstrategy.liquidity import GroupedLiquidityUniverse
from tradingstrategy.pair import PandasPairUniverse
from tradingstrategy.timebucket import TimeBucket
from tradingstrategy.universe import Universe
from tradingstrategy.vault_data_client import VaultDataClient, VaultDataset

from tradeexecutor.strategy.trading_strategy_universe import TradingStrategyUniverse


def _observation(direction: str, gas: int) -> dict:
    """Build publisher-shaped receipt evidence for one investor direction."""
    actions = [("approve", 50_000), ("deposit", gas - 50_000)] if direction == "entry" else [("redeem", gas)]
    # Keep the mock route near the sample budget at the fixed ETH price.
    reference_rate = 40_000_000
    steps = [
        dict(action=action, chain_id=1, fee_asset="ETH", gas_used=units,
             chargeable_gas=units, gas_limit=units + 10_000, gas_price_wei=str(reference_rate),
             gas_cost_raw=str(units * reference_rate), rollup_data_fee_raw=None)
        for action, units in actions
    ]
    return dict(
        direction=direction, route="direct_investor", status="success", fork_block=22_000_000,
        observed_at="2025-03-31T12:00:00Z", input_raw="200000000",
        steps=steps,
        totals=[dict(chain_id=1, fee_asset="ETH", gas_used=gas,
                     execution_cost_raw=str(gas * reference_rate), rollup_data_fee_raw=None,
                     total_cost_raw=str(gas * reference_rate))],
    )


def mock_ipor_vault_entry(*, entry_gas: int = 10_000_000, exit_gas: int = 1_000_000) -> dict:
    """Return an export-shaped Ethereum IPOR vault for offline gas decisions.

    :param entry_gas: Total gas units across the investor deposit calls.
    :param exit_gas: Gas units for the investor redemption call.
    :return: Catalogue row with a fixed reference gas rate for both directions.
    """
    entry = _observation("entry", entry_gas)
    exit_ = _observation("exit", exit_gas)
    address = "0x" + "1" * 40
    usdc = "0xa0b86991c6218b36c1d19d4a2e9eb0ce3606eb48"
    entry.update(input_asset=usdc, input_decimals=6)
    exit_.update(input_asset=address, input_decimals=18, input_raw="200000000000000000000")
    return dict(
        chain_id=1, address=address, name="Mock IPOR USDC", share_token="IPOR-USDC",
        share_token_address=address, share_token_decimals=18,
        protocol_slug="ipor-fusion", protocol="IPOR Fusion", features=["ipor_like"],
        denomination="USDC", normalised_denomination="USDC", denomination_token_address=usdc,
        denomination_decimals=6, deposit_fee=0, withdraw_fee=0, management_fee=0,
        performance_fee=0, fee_internalised=True, deposit_permission="permissionless", current_nav=1_000_000,
        transaction_costs={"default": {
            "entry": {"last_success": entry, "last_attempt": entry},
            "exit": {"last_success": exit_, "last_attempt": exit_},
        }},
    )


def create_mock_vault_gas_universe(entries: list[dict] | None = None) -> TradingStrategyUniverse:
    """Load fixture bytes through the real vault dataset client and pair converter.

    Seed the client's private, fresh download cache to exercise parsing without
    credentials or network calls. Constant USDC share prices isolate gas policy.
    """
    if entries is None:
        entries = [mock_ipor_vault_entry()]
    with TemporaryDirectory() as download_root:
        client = VaultDataClient(api_key="offline-fixture", download_root=Path(download_root))
        path = client.get_cached_path(VaultDataset.vault_metadata)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"vaults": entries}))
        vaults = client.fetch_vault_universe()

    exchanges, pairs = load_multiple_vaults(vaults)
    exchange_universe = ExchangeUniverse({e.exchange_id: e for e in exchanges})
    pair_universe = PandasPairUniverse(pairs, exchange_universe=exchange_universe)
    dates = pd.date_range("2025-03-31", "2025-04-04")
    candles = pd.DataFrame([
        dict(pair_id=pair.pair_id, timestamp=date, open=1., high=1., low=1., close=1., volume=0.)
        for pair in pair_universe.iterate_pairs()
        for date in dates
    ])
    tvl_by_pair = {row.pair_id: row.token_metadata.tvl for row in pairs.itertuples()}
    tvl = candles["pair_id"].map(tvl_by_pair)
    liquidity = GroupedLiquidityUniverse(candles.assign(open=tvl, high=tvl, low=tvl, close=tvl))
    universe = Universe(
        time_bucket=TimeBucket.d1,
        chains={ChainId(entry["chain_id"]) for entry in entries},
        exchanges=set(exchanges),
        pairs=pair_universe,
        candles=GroupedCandleUniverse(candles),
        liquidity=liquidity,
    )
    result = TradingStrategyUniverse(data_universe=universe, reserve_assets=[])
    result.reserve_assets = [next(result.iterate_pairs()).quote]
    return result


def mock_native_token_usd(chain_id: int) -> float:
    """USD per native token in the Ethereum example."""
    assert chain_id == ChainId.ethereum.value
    return 2_000.


def mock_gas_rate(chain_id: int) -> int:
    """Native raw units per gas in the Ethereum example."""
    assert chain_id == ChainId.ethereum.value
    return 40_000_000
