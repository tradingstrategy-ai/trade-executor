"""Check live vault gas data and the ECO budget without executing trades.

Run from the Trade Executor checkout:

    source .local-test.env
    poetry run python scripts/manual-defi-ecosystem-vault-gas.py

Supply API keys and the Ethereum RPC URL through the environment to keep
them out of shell history and the process list.

The catalogue and current Ethereum gas quotes are real. The two decision
cycles use the same quotes, synthetic unit share prices and separate in-memory
portfolios. The test stops unless at least one otherwise eligible Ethereum
deposit has positive entry and exit estimates and is skipped solely because
its round-trip gas exceeds the budget. The catalogue measures direct investor
gas. This script does not check the cost or admission of a production Safe.
"""

from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Annotated

import pandas as pd
import typer
from eth_defi.compat import native_datetime_utc_now
from eth_defi.provider.multi_provider import MultiProviderConfigurationError, create_multi_provider_web3
from requests.exceptions import RequestException
from tabulate import tabulate
from tradingstrategy.chain import ChainId
from tradingstrategy.client import Client
from web3.exceptions import Web3Exception

from tradeexecutor.backtest.backtest_pricing import BacktestPricing
from tradeexecutor.backtest.backtest_routing import BacktestRoutingModel
from tradeexecutor.ethereum.web3config import Web3Config
from tradeexecutor.state.state import State
from tradeexecutor.state.trade import TradeExecution
from tradeexecutor.strategy.alpha_model import AlphaModel, TradingPairSignalFlags
from tradeexecutor.strategy.execution_context import unit_test_execution_context
from tradeexecutor.strategy.pandas_trader.strategy_input import StrategyInput
from tradeexecutor.strategy.pandas_trader.trading_universe_input import CreateTradingUniverseInput
from tradeexecutor.strategy.parameters import StrategyParameters
from tradeexecutor.strategy.strategy_module import StrategyModuleInformation, read_strategy_module
from tradeexecutor.strategy.trading_strategy_universe import TradingStrategyUniverse
from tradeexecutor.strategy.universe_model import UniverseOptions
from tradeexecutor.strategy.vault_gas import (
    VaultGasQuoteSnapshot,
    VaultGasRoute,
    collect_live_vault_gas_quotes,
    estimate_vault_gas_usd,
)


app = typer.Typer(pretty_exceptions_enable=False, pretty_exceptions_show_locals=False)


def run_decision(
    strategy: StrategyModuleInformation,
    universe: TradingStrategyUniverse,
    quotes: VaultGasQuoteSnapshot,
    gas_budget_bps: float | None,
) -> tuple[dict[int, TradeExecution], AlphaModel]:
    """Plan a fresh cycle with fixed share prices and no connected execution model.

    :param gas_budget_bps: Round-trip limit in basis points. None runs the control.
    :return: Planned deposits by pair and the model's diagnostics.
    """
    state = State()
    reserve = universe.get_reserve_asset()
    state.portfolio.initialise_reserves(reserve, 1.0).quantity = Decimal(str(strategy.parameters.initial_cash))
    routing = BacktestRoutingModel({}, {}, reserve.address, three_legged_resolution=False)
    pricing = BacktestPricing(
        universe.data_universe.candles,
        routing,
        fixed_prices={pair: 1.0 for pair in universe.iterate_pairs()},
        pairs=universe.data_universe.pairs,
        portfolio=state.portfolio,
        three_leg_resolution=False,
    )
    parameters = StrategyParameters(dict(strategy.parameters))
    parameters["max_vault_rebalance_gas_bps"] = gas_budget_bps
    decision = StrategyInput(
        cycle=1,
        timestamp=pd.Timestamp(quotes.timestamp),
        strategy_universe=universe,
        state=state,
        pricing_model=pricing,
        other_data={"vault_gas_quotes": quotes},
        indicators=None,
        parameters=parameters,
        execution_context=unit_test_execution_context,
    )
    trades = strategy.decide_trades(decision)
    return {trade.pair.internal_id: trade for trade in trades if trade.is_buy()}, decision.other_data["alpha_model"]


@app.command()
def main(
    vault_pro_api_key: Annotated[str, typer.Option(envvar="VAULT_PRO_API_KEY")],
    trading_strategy_api_key: Annotated[str, typer.Option(envvar="TRADING_STRATEGY_API_KEY")],
    ethereum_rpc: Annotated[str, typer.Option(envvar="JSON_RPC_ETHEREUM")],
    gas_budget_bps: Annotated[float | None, typer.Option(min=0, help="Override the strategy's 30 bps budget.")] = None,
) -> None:
    """Compare live gas estimates with actual AlphaModel decisions."""
    strategy_file = Path(__file__).resolve().parents[1] / "strategies/test_only/defi-ecosystem-vault-gas-smoke.py"
    strategy = read_strategy_module(strategy_file)
    strategy.validate()
    if gas_budget_bps is None:
        gas_budget_bps = strategy.parameters.max_vault_rebalance_gas_bps

    # A private empty cache forces a fresh catalogue download on every run.
    with TemporaryDirectory() as cache:
        client = Client.create_live_client(
            api_key=trading_strategy_api_key,
            vault_pro_api_key=vault_pro_api_key,
            cache_path=Path(cache),
            settings_path=None,
        )
        try:
            universe = strategy.create_trading_universe(CreateTradingUniverseInput(
                client=client,
                timestamp=native_datetime_utc_now(),
                parameters=strategy.parameters,
                execution_context=unit_test_execution_context,
                execution_model=None,
                universe_options=UniverseOptions(),
            ))
        except RequestException as exc:
            # Provider errors can contain the licence key in the request URL.
            raise RuntimeError(f"Vault catalogue request failed ({type(exc).__name__})") from None

    ethereum = ChainId.ethereum
    try:
        web3 = create_multi_provider_web3(ethereum_rpc)
        rpc_chain_id = web3.eth.chain_id
    except (MultiProviderConfigurationError, RequestException, Web3Exception) as exc:
        raise RuntimeError(f"Could not connect to Ethereum RPC ({type(exc).__name__})") from None
    if rpc_chain_id != ethereum.value:
        raise ValueError("JSON_RPC_ETHEREUM must point to Ethereum mainnet")
    config = Web3Config(connections={ethereum: web3})
    quotes = collect_live_vault_gas_quotes(native_datetime_utc_now(), {ethereum.value}, config)
    quote = quotes.by_chain[ethereum.value]
    if quote.token_usd is None or quote.raw_per_gas is None:
        raise ValueError("Could not obtain the current ETH/USD price and Ethereum gas rate")

    baseline, _ = run_decision(strategy, universe, quotes, gas_budget_bps=None)
    budgeted, alpha = run_decision(strategy, universe, quotes, gas_budget_bps)
    direct = VaultGasRoute("default", "direct_investor")

    priced = []
    skipped_count = 0
    for pair_id, trade in baseline.items():
        pair = trade.pair
        entry, _ = estimate_vault_gas_usd(pair, direct, "entry", quotes)
        exit_cost, _ = estimate_vault_gas_usd(pair, direct, "exit", quotes)
        if entry is None or exit_cost is None or entry <= 0 or exit_cost <= 0:
            continue

        position_size = Decimal(str(trade.get_planned_value()))
        allowance = position_size * Decimal(str(gas_budget_bps)) / 10_000
        above_budget = entry + exit_cost > allowance
        skipped = pair_id not in budgeted
        signal = alpha.signals[pair_id]
        gas_flag = TradingPairSignalFlags.vault_gas_budget_exceeded in signal.flags
        if skipped != above_budget or gas_flag != above_budget:
            raise AssertionError(
                f"{pair.get_vault_name()} ({pair.pool_address}) expected gas skip={above_budget}, "
                f"got skip={skipped} and gas flag={gas_flag}"
            )
        skipped_count += skipped
        priced.append((pair, position_size, entry, exit_cost, allowance, skipped))

    if not priced:
        raise ValueError(
            f"No planned Ethereum ECO deposits had positive measured entry and exit costs "
            f"({len(baseline)} baseline deposits)"
        )
    if skipped_count == 0:
        raise ValueError(
            f"All {len(priced)} priced Ethereum ECO deposits fit the {gas_budget_bps:g} bps budget. "
            "Use --gas-budget-bps to exercise a lower limit."
        )

    print(f"ETH/USD: ${quote.token_usd:,.2f}. Ethereum gas: {Decimal(quote.raw_per_gas).scaleb(-9):.4f} gwei.")
    print(tabulate(
        [
            [pair.get_vault_name(), pair.pool_address, size, entry, exit_cost, entry + exit_cost, allowance, "Skipped" if skipped else "Allowed"]
            for pair, size, entry, exit_cost, allowance, skipped in sorted(priced, key=lambda row: row[2] + row[3], reverse=True)[:10]
        ],
        headers=("Vault", "Ethereum address", "Target $", "Entry $", "Exit $", "Total $", "Budget $", "Decision"),
        floatfmt=".4f",
    ))
    diagnostics = [signal.other_data.get("vault_gas_budget", {}) for signal in alpha.iterate_signals()]
    median_count = sum(bool(gas.get("protocol_median")) for gas in diagnostics)
    zero_count = sum(bool(gas.get("unknown")) for gas in diagnostics)
    print(f"PASS. {len(priced)} of {len(baseline)} baseline deposits had both measured costs. "
          f"{skipped_count} exceeded the gas budget and were skipped. "
          f"{median_count} signals used protocol medians. {zero_count} used zero for an unknown direction.")


if __name__ == "__main__":
    app()
