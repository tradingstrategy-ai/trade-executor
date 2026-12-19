"""Verify the single-cycle replay through the normal backtest runner."""

import datetime
from decimal import Decimal
from pathlib import Path

import pytest

from tradeexecutor.backtest.backtest_runner import setup_backtest_for_universe
from tradeexecutor.backtest.reconciliation import replay_cycle
from tradeexecutor.backtest.backtest_sync import BacktestSyncModel
from tradeexecutor.cli.log import setup_custom_log_levels
from tradeexecutor.cli.loop import ExecutionTestHook
from tradeexecutor.state.state import State
from tradeexecutor.state.trade import TradeExecution, TradeType
from tradeexecutor.strategy.pandas_trader.indicator import MemoryIndicatorStorage
from tradeexecutor.strategy.pandas_trader.strategy_input import StrategyInput
from tradeexecutor.strategy.strategy_module import read_strategy_module
from tradeexecutor.testing.synthetic_exchange_data import generate_simple_routing_model
from tradeexecutor.testing.vault_fee_sample import load_fee_sample


@pytest.mark.parametrize("opening_cash", [10_000, 9_999])
def test_replay_cycle_verifies_opening_and_captures_orders(opening_cash: int) -> None:
    """Keep proposals separate from fills and refuse an unverified opening.

    1. Prepare one historical decision with a known reserve and holding.
    2. Verify the opening balance and holding before the callback trades.
    3. Check that a mismatch leaves the inherited trade alone. On success
       the next trade ID is allocated and the proposal stays detached.
    """
    # 1. Prepare one historical decision with a known reserve and holding.
    setup_custom_log_levels()
    fixtures = Path(__file__).parent / "fixtures/vault_externalised_fees"
    universe = load_fee_sample(fixtures, "hyperliquid")
    module = read_strategy_module(Path("strategies/test_only/vault_externalised_fees.py"))
    candles = universe.data_universe.candles.df
    start = candles.timestamp.min().to_pydatetime()
    setup = setup_backtest_for_universe(
        module, start, start + datetime.timedelta(days=2), module.parameters.cycle_duration,
        10_000, universe, routing_model=generate_simple_routing_model(universe),
        create_indicators=module.create_indicators, parameters=module.parameters,
        indicator_storage=MemoryIndicatorStorage(universe.get_cache_key()),
    )
    calls = []
    pair = next(universe.iterate_pairs())
    inherited_quantity = Decimal("100")

    class SeedOpeningHolding(ExecutionTestHook):
        """Insert a settled position after the runner checks for empty history."""

        def on_before_cycle(
            self, cycle: int, cycle_st: datetime.datetime, state: State, sync_model: BacktestSyncModel,
        ) -> None:
            """Load both sides of the simulated opening holding."""
            held_since = cycle_st - datetime.timedelta(days=1)
            _, inherited, _ = state.create_trade(
                strategy_cycle_at=held_since, pair=pair, quantity=inherited_quantity,
                reserve=None, assumed_price=1.0, trade_type=TradeType.rebalance,
                reserve_currency=pair.quote, reserve_currency_price=1.0,
            )
            inherited.mark_success(
                executed_at=held_since, executed_price=1.0, executed_quantity=inherited_quantity,
                executed_reserve=inherited_quantity, lp_fees=0, native_token_price=0, force=True,
            )
            sync_model.wallet.set_balance(pair.base, inherited_quantity)

    def decide_trades(strategy_input: StrategyInput) -> list[TradeExecution]:
        """Close the inherited holding so the test can compare order and fill."""
        calls.append(strategy_input.cycle)
        holding, = strategy_input.state.portfolio.open_positions.values()
        return strategy_input.get_position_manager().close_position(holding)

    def verify_opening(strategy_input: StrategyInput) -> None:
        """Check inherited shares before rejecting a cash mismatch."""
        holding, = strategy_input.state.portfolio.open_positions.values()
        assert holding.get_quantity() == inherited_quantity
        if strategy_input.state.portfolio.get_cash() != opening_cash:
            raise ValueError("Opening cash mismatch")

    # 2. Verify the opening balance and holding before the callback trades.
    setup.decide_trades = decide_trades
    opening_hook = SeedOpeningHolding()
    # 3. A mismatch leaves the inherited trade alone. On success the next
    # trade ID is allocated and the proposal stays detached.
    if opening_cash == 9_999:
        with pytest.raises(ValueError, match="Opening cash mismatch"):
            replay_cycle(setup, 160, verify_opening=verify_opening, opening_hook=opening_hook)
        assert calls == []
        inherited, = setup.state.portfolio.get_all_trades()
        assert inherited.trade_id == 1
    else:
        result, proposals = replay_cycle(setup, 160, verify_opening=verify_opening, opening_hook=opening_hook)
        assert calls == [160]
        inherited, executed = result.state.portfolio.get_all_trades()
        proposed, = proposals
        assert proposed.trade_id == executed.trade_id == inherited.trade_id + 1
        assert proposed.executed_at is None
        assert executed.is_success()
    assert setup.decide_trades is decide_trades
