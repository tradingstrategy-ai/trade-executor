"""Demonstrate the vault gas budget using an offline IPOR market fixture."""

import datetime

from tradingstrategy.liquidity import LiquidityDataUnavailable

from tradeexecutor.backtest.vault_gas import collect_backtest_vault_gas_quotes
from tradeexecutor.state.trade import TradeExecution
from tradeexecutor.strategy.alpha_model import AlphaModel
from tradeexecutor.strategy.cycle import CycleDuration
from tradeexecutor.strategy.execution_context import ExecutionContext
from tradeexecutor.strategy.fixed_size_risk import FixedSizeRiskModel
from tradeexecutor.strategy.pandas_trader.indicator import IndicatorSet
from tradeexecutor.strategy.pandas_trader.strategy_input import StrategyInput
from tradeexecutor.strategy.strategy_module import StrategyParameters
from tradeexecutor.strategy.pandas_trader.trading_universe_input import CreateTradingUniverseInput
from tradeexecutor.strategy.trading_strategy_universe import TradingStrategyUniverse
from tradeexecutor.strategy.default_routing_options import TradeRouting
from tradeexecutor.strategy.vault_gas import VaultGasBudget, VaultGasRoute
from tradeexecutor.testing.vault_gas import create_mock_vault_gas_universe


trading_strategy_engine_version = "0.5"


class Parameters:
    """Size the position independently of its gas allowance."""

    cycle_duration = CycleDuration.cycle_1d
    routing = TradeRouting.default
    initial_cash = 1_000
    backtest_start = datetime.datetime(2025, 4, 1)
    backtest_end = datetime.datetime(2025, 4, 4)
    max_position_usd = 200
    max_vault_rebalance_gas_bps = 30
    max_vault_rebalance_gas_usd = None


def create_trading_universe(input: CreateTradingUniverseInput) -> TradingStrategyUniverse:
    """Load the mocked Trading Strategy vault dataset and offline candles.

    :param input: Engine callback context. The fixture supplies the entire universe.
    """
    return create_mock_vault_gas_universe()


def create_indicators(
    parameters: StrategyParameters,
    indicators: IndicatorSet,
    strategy_universe: TradingStrategyUniverse,
    execution_context: ExecutionContext,
) -> None:
    """Leave the indicator set empty because the example uses a fixed signal.

    The engine requires the callback arguments for all strategies. The example
    uses a fixed signal and reads vault TVL directly from its pricing model.
    """


def decide_trades(input: StrategyInput) -> list[TradeExecution]:
    """Build the cycle quote snapshot and apply the configured gas budget."""
    pm = input.get_position_manager()
    portfolio = input.state.portfolio
    pair = next(input.strategy_universe.iterate_pairs())
    fee_chains = {pair.chain_id}
    fee_chains.update(p.pair.chain_id for p in portfolio.open_positions.values() if p.pair.is_vault())
    quotes = collect_backtest_vault_gas_quotes(input.timestamp, fee_chains)
    route = VaultGasRoute("default", "direct_investor")
    budget = VaultGasBudget(
        max_bps=input.parameters.max_vault_rebalance_gas_bps,
        max_usd=input.parameters.max_vault_rebalance_gas_usd,
        routes={pair.internal_id: {"entry": route, "exit": route}},
    )

    alpha = AlphaModel(input.timestamp)
    alpha.set_signal(pair, 1.0)
    locked_value = alpha.carry_forward_non_redeemable_positions(pm)
    alpha.select_top_signals(1)
    alpha.assign_weights()
    alpha.normalise_weights(
        investable_equity=max(0., portfolio.get_total_equity() - locked_value),
        size_risk_model=FixedSizeRiskModel(input.pricing_model, per_position_cap=input.parameters.max_position_usd),
        max_positions=1,
    )
    alpha.update_old_weights(portfolio, ignore_credit=False)
    alpha.calculate_target_positions(pm)
    signal = alpha.signals[pair.internal_id]
    if signal.position_adjust_usd > 0:
        try:
            tvl = input.pricing_model.get_usd_tvl(input.timestamp, pair)
        except LiquidityDataUnavailable:
            tvl = None
        # Missing or low TVL blocks increases while the same pair remains
        # available for valuation, reductions and settlement.
        if tvl is None or not tvl >= 5_000:
            signal.position_adjust_usd = 0.0
            signal.position_adjust_quantity = 0.0
            signal.position_adjust_ignored = True
    input.other_data["alpha_model"] = alpha
    return alpha.generate_rebalance_trades_and_triggers(
        pm,
        execution_context=input.execution_context,
        cap_buys_to_sync_cash=True,
        vault_gas_budget=budget,
        vault_gas_quotes=quotes,
    )
