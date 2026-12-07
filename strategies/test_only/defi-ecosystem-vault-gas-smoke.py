"""Exercise the DeFi ecosystem vault's Ethereum candidate selection and gas budget.

This test-only copy uses the Ethereum source rules from strategy revision
``81b2abc62187b6258bdfdb5a53248c58bc106a6e`` in tradingstrategy-ai/strategies.
It runs a single equal-weight decision with an in-memory portfolio to isolate
the gas budget. Production ranking, cross-chain funding, managed yield and
phase-aware parking are outside this smoke test. The route measured here is
the direct investor route published by the catalogue.
"""

import math

import pandas as pd
from eth_defi.token import USDC_NATIVE_TOKEN
from tradingstrategy.alternative_data.vault import load_multiple_vaults, load_vault_database_with_metadata
from tradingstrategy.candle import GroupedCandleUniverse
from tradingstrategy.chain import ChainId
from tradingstrategy.exchange import ExchangeUniverse
from tradingstrategy.pair import PandasPairUniverse
from tradingstrategy.timebucket import TimeBucket
from tradingstrategy.universe import Universe

from tradeexecutor.analysis.vault import mark_whitelisted_vaults_ignored
from tradeexecutor.curator.vault_universe_creation import fetch_vaults, get_vault_display_flags, private_vault_exclusion_reasons
from tradeexecutor.state.trade import TradeExecution
from tradeexecutor.strategy.alpha_model import AlphaModel
from tradeexecutor.strategy.cycle import CycleDuration
from tradeexecutor.strategy.default_routing_options import TradeRouting
from tradeexecutor.strategy.execution_context import ExecutionContext
from tradeexecutor.strategy.fixed_size_risk import FixedSizeRiskModel
from tradeexecutor.strategy.pandas_trader.indicator import IndicatorSet
from tradeexecutor.strategy.pandas_trader.strategy_input import StrategyInput
from tradeexecutor.strategy.pandas_trader.trading_universe_input import CreateTradingUniverseInput
from tradeexecutor.strategy.parameters import StrategyParameters
from tradeexecutor.strategy.trading_strategy_universe import TradingStrategyUniverse, create_vault_data_client
from tradeexecutor.strategy.vault_closure import can_interact_with_vault
from tradeexecutor.strategy.vault_fee_data import mark_missing_fee_vaults_ignored
from tradeexecutor.strategy.vault_gas import VaultGasBudget, VaultGasRoute, warn_open_vaults_missing_entry_cost
from tradeexecutor.strategy.vault_protocol import classify_vault_fee_profile
from tradeexecutor.strategy.vault_risk import mark_blacklisted_vaults_ignored
from tradeexecutor.strategy.weighting import weight_equal


trading_strategy_engine_version = "0.5"

#: Ethereum candidate categories from the DeFi ecosystem strategy.
PROTOCOLS = {"lagoon-finance", "ipor-fusion", "ember", "gains-network", "fluid", "yearn", "plutus", "upshift", "auto-finance", "morpho"}
CURATORS = {"hyperithm", "sky", "sentora", "valos", "tauri", "kpk"}
EXPLICIT_ADDRESSES = {"0x05ed3da1deeaaa57c8e09986e95ac271572dcf89"}


class Parameters:
    """Keep the original Ethereum entry screens and size a small smoke position."""

    chain_id = ChainId.ethereum
    cycle_duration = CycleDuration.cycle_1d
    routing = TradeRouting.default
    initial_cash = 100_000
    backtest_start = None
    backtest_end = None
    min_tvl_usd = 10_000
    individual_rebalance_min_threshold_usd = 50.0
    max_position_usd = 200
    max_vault_rebalance_gas_bps = 30


def _is_ethereum_source(entry: dict) -> bool:
    """Apply the Ethereum part of ECO's source selection to the raw catalogue."""
    chain_id = ChainId.ethereum.value
    if int(entry["chain_id"]) != chain_id or entry.get("normalised_denomination") != "USDC":
        return False

    address = entry["address"].lower()
    protocol = (entry.get("protocol_slug") or "").casefold()
    curator = (entry.get("curator_slug") or "").casefold()
    if not (protocol in PROTOCOLS or curator in CURATORS or address in EXPLICIT_ADDRESSES):
        return False
    if (entry.get("denomination_token_address") or "").lower() != USDC_NATIVE_TOKEN[chain_id].lower():
        return False
    if private_vault_exclusion_reasons(entry, historical_native_permissions=True):
        return False
    if "subvault" in {str(flag).casefold() for flag in entry.get("flags") or []}:
        return False

    name = entry["name"].strip().casefold()
    if protocol == "yearn" and name.endswith("compounder"):
        return False
    if protocol in {"csigma", "csigma-finance", "yieldnest"}:
        return False
    if name.startswith("gucky") and name != "gucky_4coin_2dot5x":
        return False
    if protocol == "morpho" and any(
        str(flag.get("source", "")).casefold() == "morpho"
        and str(flag.get("severity", "")).casefold() in {"red", "yellow"}
        for flag in get_vault_display_flags(entry)
    ):
        return False

    return classify_vault_fee_profile(
        chain_id, address, entry.get("deposit_fee") or 0, entry.get("withdraw_fee") or 0,
    ) == "zero_entry_exit"


def create_trading_universe(input: CreateTradingUniverseInput) -> TradingStrategyUniverse:
    """Load real vault metadata through the same parser as the ECO strategy.

    Use a unit share-price candle for planning a dollar-sized deposit. The
    smoke test checks gas and trade intents independently of share-price history.
    """
    entries = fetch_vaults(create_vault_data_client(input.client))
    vaults = load_vault_database_with_metadata({"vaults": [entry for entry in entries if _is_ethereum_source(entry)]})
    if not vaults.get_vault_count():
        raise ValueError("The live catalogue contains no Ethereum ECO candidates after source screening")

    exchanges, pairs = load_multiple_vaults(vaults)
    exchange_universe = ExchangeUniverse({exchange.exchange_id: exchange for exchange in exchanges})
    pair_universe = PandasPairUniverse(pairs, exchange_universe=exchange_universe)
    candles = pd.DataFrame({
        "pair_id": pairs["pair_id"].astype(int),
        "timestamp": pd.Timestamp(input.timestamp).normalize(),
        "open": 1.0,
        "high": 1.0,
        "low": 1.0,
        "close": 1.0,
        "volume": 0.0,
    })
    universe = TradingStrategyUniverse(
        data_universe=Universe(
            time_bucket=TimeBucket.d1,
            chains={ChainId.ethereum},
            exchanges=set(exchanges),
            pairs=pair_universe,
            candles=GroupedCandleUniverse(candles),
            liquidity=None,
        ),
        reserve_assets=[],
    )
    universe.reserve_assets = [next(universe.iterate_pairs()).quote]
    mark_whitelisted_vaults_ignored(universe)
    mark_blacklisted_vaults_ignored(universe)
    mark_missing_fee_vaults_ignored(universe)
    warn_open_vaults_missing_entry_cost(universe.iterate_pairs())
    return universe


def create_indicators(
    parameters: StrategyParameters,
    indicators: IndicatorSet,
    strategy_universe: TradingStrategyUniverse,
    execution_context: ExecutionContext,
) -> None:
    """Leave the indicator set empty for this equal-weight decision.

    The engine requires these arguments to use the standard strategy callback.
    """


def decide_trades(input: StrategyInput) -> list[TradeExecution]:
    """Plan deposits with the smoke runner's single shared gas quote snapshot."""
    parameters = input.parameters
    position_manager = input.get_position_manager()
    alpha = AlphaModel(input.timestamp)
    for pair in input.strategy_universe.iterate_pairs():
        if pair.get_ignore_reason() is not None:
            continue
        tvl = pair.get_vault_metadata().tvl
        if tvl is None or not math.isfinite(tvl) or tvl < parameters.min_tvl_usd:
            continue
        if can_interact_with_vault(pair, timestamp=input.timestamp):
            alpha.set_signal(pair, 1.0)

    input.other_data["alpha_model"] = alpha
    if not alpha.raw_signals:
        return []

    route = VaultGasRoute("default", "direct_investor")
    budget = VaultGasBudget(
        max_bps=parameters.max_vault_rebalance_gas_bps,
        routes={pair_id: {"entry": route, "exit": route} for pair_id in alpha.raw_signals},
    )
    alpha.select_top_signals(len(alpha.raw_signals))
    alpha.assign_weights(weight_equal)
    alpha.normalise_weights(
        investable_equity=position_manager.get_current_cash(),
        size_risk_model=FixedSizeRiskModel(input.pricing_model, per_position_cap=parameters.max_position_usd),
        max_positions=len(alpha.signals),
    )
    alpha.update_old_weights(input.state.portfolio, ignore_credit=False)
    alpha.calculate_target_positions(position_manager)
    return alpha.generate_rebalance_trades_and_triggers(
        position_manager,
        individual_rebalance_min_threshold=parameters.individual_rebalance_min_threshold_usd,
        execution_context=input.execution_context,
        cap_buys_to_sync_cash=True,
        vault_gas_budget=budget,
        vault_gas_quotes=input.other_data["vault_gas_quotes"],
    )
