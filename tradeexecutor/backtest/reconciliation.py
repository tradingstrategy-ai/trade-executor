"""Replay a single live decision using a prepared backtest and opening ledger."""

import datetime
from collections.abc import Callable
from copy import deepcopy

from tradeexecutor.backtest.backtest_runner import BacktestResult, BacktestSetup, run_backtest
from tradeexecutor.cli.loop import ExecutionTestHook
from tradeexecutor.state.trade import TradeExecution
from tradeexecutor.strategy.execution_context import ExecutionMode
from tradeexecutor.strategy.pandas_trader.strategy_input import StrategyInput


def replay_cycle(
    setup: BacktestSetup,
    cycle_id: int,
    *,
    verify_opening: Callable[[StrategyInput], None],
    opening_hook: ExecutionTestHook | None = None,
) -> tuple[BacktestResult, list[TradeExecution]]:
    """Run one backtest tick and capture proposed trades before execution.

    :param setup:
        Fresh, single-use setup built from a local historical universe.
        Set `start_at` to the live decision slot in naive UTC.
    :param cycle_id:
        Live cycle number to pass to the callback.
    :param verify_opening:
        Check the opening ledger after backtest synchronisation. Raise if
        setup changed the expected cash, holdings or pending claims.
    :param opening_hook:
        Optional hook to seed both inherited holdings and simulated wallet
        balances after the runner's empty-history check.
    :return:
        Normal backtest result and a detached copy of the proposed trades.
    """
    slot = setup.start_at
    if not isinstance(slot, datetime.datetime) or slot.tzinfo is not None:
        raise ValueError("Replay requires a decision slot in naive UTC")
    if setup.mode != ExecutionMode.backtesting or setup.universe is None:
        raise ValueError("Replay requires backtesting mode and a prepared universe")
    if cycle_id < 1:
        raise ValueError("Live cycle ID must be positive")

    decide_trades = setup.decide_trades
    proposals = None

    def capture_decision(strategy_input: StrategyInput) -> list[TradeExecution]:
        """Verify the opening before detaching proposals from simulated fills."""
        nonlocal proposals
        if proposals is not None:
            raise RuntimeError("Replay called the strategy twice")
        if strategy_input.timestamp != slot or strategy_input.cycle != cycle_id:
            raise ValueError(f"Replay did not reach cycle {cycle_id} at {slot}")
        verify_opening(strategy_input)
        trades = decide_trades(strategy_input)
        # Execution updates the same trade objects returned by the callback.
        proposals = deepcopy(trades)
        return trades

    setup.state.cycle = cycle_id
    setup.decide_trades = capture_decision
    try:
        result = run_backtest(setup, execution_test_hook=opening_hook, max_cycles=1)
    finally:
        setup.decide_trades = decide_trades

    if proposals is None:
        raise RuntimeError(f"No strategy callback for cycle {cycle_id} at {slot}")
    return result, proposals
