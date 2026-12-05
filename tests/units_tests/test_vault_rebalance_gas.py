"""Exercise the vault gas budget through real metadata, pricing and AlphaModel."""

import datetime
from collections import Counter
from decimal import Decimal
from pathlib import Path
from unittest.mock import Mock

import pandas as pd
import pytest
from eth_defi.gas import GasPriceMethod, GasPriceSuggestion
from tradingstrategy.chain import ChainId

from tradeexecutor.backtest.backtest_pricing import BacktestPricing
from tradeexecutor.ethereum.web3config import Web3Config
from tradeexecutor.state.state import State
from tradeexecutor.strategy import vault_gas
from tradeexecutor.strategy.alpha_model import AlphaModel, TradingPairSignalFlags
from tradeexecutor.strategy.execution_context import unit_test_execution_context
from tradeexecutor.strategy.fixed_size_risk import FixedSizeRiskModel
from tradeexecutor.strategy.pandas_trader.strategy_input import StrategyInput
from tradeexecutor.strategy.strategy_module import read_strategy_module
from tradeexecutor.strategy.trading_strategy_universe import TradingStrategyUniverse
from tradeexecutor.strategy.vault_gas import (
    VAULT_GAS_SNAPSHOT_KEY,
    VaultGasBudget,
    VaultGasRoute,
    collect_live_vault_gas_quotes,
    collect_vault_gas_quotes,
    estimate_vault_gas_usd,
)
from tradeexecutor.testing.synthetic_exchange_data import generate_simple_routing_model
from tradeexecutor.testing.unit_test_trader import UnitTestTrader
from tradeexecutor.testing.vault_gas import (
    create_mock_vault_gas_universe,
    mock_gas_rate,
    mock_ipor_vault_entry,
    mock_native_token_usd,
)


TIMESTAMP = pd.Timestamp("2025-04-01")
DIRECT = VaultGasRoute("default", "direct_investor")
SAMPLE = Path(__file__).resolve().parents[2] / "strategies/test_only/vault_rebalance_gas_example.py"


def _make_input(universe: TradingStrategyUniverse, cash: int) -> StrategyInput:
    state = State()
    reserve = state.portfolio.initialise_reserves(universe.get_reserve_asset(), 1.)
    reserve.quantity = Decimal(cash)
    routing = generate_simple_routing_model(universe)
    pricing = BacktestPricing(
        universe.data_universe.candles,
        routing,
        pairs=universe.data_universe.pairs,
        portfolio=state.portfolio,
        fixed_prices={pair: 1. for pair in universe.iterate_pairs()},
    )
    return StrategyInput(
        cycle=1,
        timestamp=TIMESTAMP,
        strategy_universe=universe,
        state=state,
        pricing_model=pricing,
        other_data={},
        indicators=None,
        parameters=read_strategy_module(SAMPLE).parameters,
        execution_context=unit_test_execution_context,
    )


@pytest.mark.parametrize(
    ("bps", "usd", "allowance", "expected"),
    [(30, None, .60, "suppressed"), (None, 1, 1., "allowed")],
)
def test_ipor_gas_budget(bps: int | None, usd: float | None, allowance: float, expected: str):
    """Distinguish two budgets through the actual sample strategy.

    Checking the directional costs catches missing gas legs even when the
    resulting trade happens to agree with the limit.

    1. Load export-shaped metadata and set the strategy's gas allowance.
    2. Run the normal decision and verify both directional costs and the trade.
    3. Preserve the observation when a planned position goes through State JSON.
    """
    # 1. Load export-shaped metadata and set the strategy's gas allowance.
    strategy = read_strategy_module(SAMPLE)
    strategy.validate_backtest()
    universe = strategy.create_trading_universe(None)
    input = _make_input(universe, cash=strategy.parameters.initial_cash)
    input.parameters.max_vault_rebalance_gas_bps = bps
    input.parameters.max_vault_rebalance_gas_usd = usd

    # 2. Run the normal decision and verify both directional costs and the trade.
    trades = strategy.decide_trades(input)
    signal, = input.other_data["alpha_model"].iterate_signals()
    assert signal.position_target == pytest.approx(200)
    diagnostics = signal.other_data["vault_gas_budget"]
    assert diagnostics["entry_usd"] == pytest.approx(.80)
    assert diagnostics["exit_usd"] == pytest.approx(.08)
    assert diagnostics["estimated_usd"] == pytest.approx(.88)
    assert diagnostics["allowance_usd"] == pytest.approx(allowance)
    assert diagnostics["outcome"] == expected
    if expected == "suppressed":
        assert trades == []
        assert input.state.portfolio.get_cash() == pytest.approx(1_000)
        assert not input.state.portfolio.open_positions
        assert TradingPairSignalFlags.vault_gas_budget_exceeded in signal.flags
        assert TradingPairSignalFlags.max_adjust_too_small not in signal.flags
        return

    # 3. Preserve the observation when a planned position goes through State JSON.
    trade, = trades
    assert trade.is_buy()
    assert trade.get_planned_value() == pytest.approx(200)
    restored = State.from_json(input.state.to_json())
    position, = restored.portfolio.open_positions.values()
    assert position.pair.other_data[VAULT_GAS_SNAPSHOT_KEY] == signal.pair.other_data[VAULT_GAS_SNAPSHOT_KEY]


@pytest.mark.parametrize("mandatory", [False, True])
def test_gas_budget_discretionary_full_close(mandatory: bool):
    """Ensure a costly full redemption cannot fund a buy unless it is required.

    1. Settle a holding with costly redemption gas and limited liquid cash.
    2. Replace it with a new signal that only fits at its original target.
    3. Verify both the held and mandatory full-exit decisions.
    """
    # 1. Settle a holding with costly redemption gas and limited liquid cash.
    held = mock_ipor_vault_entry()
    held["transaction_costs"]["default"]["exit"]["last_success"]["steps"][0]["chargeable_gas"] = 20_000_000
    candidate = mock_ipor_vault_entry()
    candidate.update(address="0x" + "2" * 40, share_token_address="0x" + "2" * 40, name="New IPOR", share_token="NEW")
    input = _make_input(create_mock_vault_gas_universe([held, candidate]), cash=300)
    pairs = {pair.pool_address: pair for pair in input.strategy_universe.iterate_pairs()}
    held_pair, new_pair = pairs[held["address"]], pairs[candidate["address"]]
    trader = UnitTestTrader(input.state, price_impact=1., lp_fees=0.)
    trader.time_travel(TIMESTAMP.to_pydatetime() - datetime.timedelta(hours=1))
    position, _ = trader.buy(held_pair, Decimal(200), 1.)
    assert input.state.portfolio.get_cash() == pytest.approx(100)

    # 2. Replace it with a new signal that only fits at its original target.
    alpha = AlphaModel(TIMESTAMP)
    pm = input.get_position_manager()
    alpha.set_signal(new_pair, 1.)
    alpha.select_top_signals(1)
    alpha.assign_weights()
    alpha.normalise_weights(
        investable_equity=300.,
        size_risk_model=FixedSizeRiskModel(input.pricing_model, per_position_cap=200.),
        max_positions=1,
    )
    alpha.update_old_weights(input.state.portfolio, ignore_credit=False)
    alpha.calculate_target_positions(pm)
    budget = VaultGasBudget(
        max_bps=50,
        routes={
            held_pair.internal_id: {"exit": DIRECT},
            new_pair.internal_id: {"entry": DIRECT, "exit": DIRECT},
        },
        mandatory_sell_pair_ids=frozenset({held_pair.internal_id} if mandatory else ()),
    )
    # Count the offline price provider to catch lookups during either sizing pass.
    token_price = Mock(wraps=mock_native_token_usd)
    quotes = collect_vault_gas_quotes(TIMESTAMP, {1}, token_price, mock_gas_rate)
    trades = alpha.generate_rebalance_trades_and_triggers(
        pm, cap_buys_to_sync_cash=True, vault_gas_budget=budget, vault_gas_quotes=quotes,
    )

    # 3. Verify both the held and mandatory full-exit decisions.
    token_price.assert_called_once_with(1)
    if mandatory:
        close, buy = trades
        assert close.closing and close.is_sell()
        assert buy.is_buy() and buy.get_planned_value() == pytest.approx(200)
    else:
        assert trades == []
        assert input.state.portfolio.open_positions[position.position_id] is position
        held_signal = alpha.signals[held_pair.internal_id]
        assert held_signal.position_target == 0
        assert held_signal.other_data["vault_gas_budget"]["exit_usd"] == pytest.approx(1.60)
        assert held_signal.other_data["vault_gas_budget"]["outcome"] == "suppressed"
        diagnostics = alpha.signals[new_pair.internal_id].other_data["vault_gas_budget"]
        assert diagnostics["position_size_usd"] == pytest.approx(100)
        assert diagnostics["outcome"] == "suppressed"


def test_vault_gas_quote_reuse_and_incomplete_observations(monkeypatch: pytest.MonkeyPatch):
    """Avoid duplicate quotes and refuse to price incomplete producer evidence.

    1. Load retained success, legacy metadata and incomplete fee observations.
    2. Simulate fee providers for two ETH-paying chains and one failed quote.
    3. Verify estimates and unknown outcomes while counting calls across cycles.
    """
    # 1. Load retained success, legacy metadata and incomplete fee observations.
    entry = mock_ipor_vault_entry()
    entry["transaction_costs"]["default"]["entry"]["last_attempt"] = {
        "status": "failed", "steps": [{"chargeable_gas": 10}],
    }
    legacy = mock_ipor_vault_entry()
    legacy.update(address="0x" + "3" * 40, share_token_address="0x" + "3" * 40, name="Legacy", share_token="OLD")
    legacy.pop("transaction_costs")
    incomplete = mock_ipor_vault_entry()
    incomplete.update(address="0x" + "4" * 40, share_token_address="0x" + "4" * 40, name="Incomplete", share_token="PART")
    incomplete["transaction_costs"]["default"]["entry"]["last_success"]["steps"][0]["chargeable_gas"] = None
    base = mock_ipor_vault_entry()
    base.update(chain_id=8453, address="0x" + "5" * 40, share_token_address="0x" + "5" * 40, name="Base vault")
    for direction in ("entry", "exit"):
        observation = base["transaction_costs"]["default"][direction]["last_success"]
        for step in observation["steps"]:
            step.update(chain_id=8453)
    universe = create_mock_vault_gas_universe([entry, legacy, incomplete, base])
    by_name = {pair.get_vault_name(): pair for pair in universe.iterate_pairs()}

    # 2. Simulate fee providers for two ETH-paying chains and one failed quote.
    # Patch only the external calls so the live adapter still resolves chains and rates.
    usd_calls = Counter()
    rate_calls = Counter()

    def token_price(chain_id: int) -> float:
        usd_calls[chain_id] += 1
        if chain_id == 8453 and usd_calls[chain_id] == 1:
            raise ValueError("provider quote unavailable")
        return 2_000.

    def gas_price(web3, *, chain_id: int, block_type):
        rate_calls[chain_id] += 1
        assert web3 is connections[ChainId(chain_id)]
        return GasPriceSuggestion(method=GasPriceMethod.london, base_fee=39_000_000, max_priority_fee_per_gas=1_000_000)

    connections = {ChainId.ethereum: Mock(), ChainId.base: Mock()}
    monkeypatch.setattr(vault_gas, "get_current_gas_token_price", token_price)
    monkeypatch.setattr(vault_gas, "estimate_gas_price", gas_price)
    web3config = Web3Config(connections=connections)

    # 3. Verify estimates and unknown outcomes while counting calls across cycles.
    for cycle in (1, 2):
        timestamp = TIMESTAMP + datetime.timedelta(days=cycle - 1)
        quotes = collect_live_vault_gas_quotes(timestamp, {pair.chain_id for pair in by_name.values()}, web3config)
        ipor = by_name["Mock IPOR USDC"]
        for _ in range(2):
            assert estimate_vault_gas_usd(ipor, DIRECT, "entry", quotes) == (Decimal(".80"), None)
            assert estimate_vault_gas_usd(ipor, DIRECT, "exit", quotes) == (Decimal(".08"), None)
        assert estimate_vault_gas_usd(ipor, VaultGasRoute("default", "safe"), "entry", quotes) == (None, "execution_route_mismatch")
        assert estimate_vault_gas_usd(by_name["Legacy"], DIRECT, "entry", quotes) == (None, "observation_missing")
        assert estimate_vault_gas_usd(by_name["Incomplete"], DIRECT, "entry", quotes) == (None, "chargeable_gas_unknown")
        assert estimate_vault_gas_usd(by_name["Base vault"], DIRECT, "entry", quotes) == (None, "rollup_data_fee_unknown")
        assert quotes.by_chain[8453].token_usd == (None if cycle == 1 else Decimal(2_000))
        assert usd_calls == rate_calls == {1: cycle, 8453: cycle}
