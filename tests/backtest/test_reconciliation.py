"""Verify the single-cycle replay through the normal backtest runner."""

import datetime
from pathlib import Path

import pytest

from tradeexecutor.backtest.backtest_runner import setup_backtest_for_universe
from tradeexecutor.backtest.reconciliation import replay_cycle
from tradeexecutor.cli.log import setup_custom_log_levels
from tradeexecutor.strategy.pandas_trader.indicator import MemoryIndicatorStorage
from tradeexecutor.strategy.strategy_module import read_strategy_module
from tradeexecutor.testing.synthetic_exchange_data import generate_simple_routing_model
from tradeexecutor.testing.vault_fee_sample import load_fee_sample


@pytest.mark.parametrize("opening_cash", [10_000, 9_999])
def test_replay_cycle_verifies_opening_and_captures_orders(opening_cash):
    """Check one historical cycle and reject a different opening cash balance."""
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

    def decide_trades(strategy_input):
        calls.append(strategy_input.cycle)
        pair = next(strategy_input.strategy_universe.iterate_pairs())
        return strategy_input.get_position_manager().open_spot(pair, value=1_000)

    def verify_opening(strategy_input):
        if strategy_input.state.portfolio.get_cash() != opening_cash:
            raise ValueError("Opening cash mismatch")

    setup.decide_trades = decide_trades
    if opening_cash == 9_999:
        with pytest.raises(ValueError, match="Opening cash mismatch"):
            replay_cycle(setup, 160, verify_opening=verify_opening)
        assert calls == []
        assert list(setup.state.portfolio.get_all_trades()) == []
    else:
        result, proposals = replay_cycle(setup, 160, verify_opening=verify_opening)
        assert calls == [160]
        executed, = result.state.portfolio.get_all_trades()
        proposed, = proposals
        assert proposed.trade_id == executed.trade_id
        assert proposed.executed_at is None
        assert executed.is_success()
    assert setup.decide_trades is decide_trades
