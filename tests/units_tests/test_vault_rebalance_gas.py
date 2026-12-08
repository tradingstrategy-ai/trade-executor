"""Exercise the vault gas budget through real metadata, pricing and AlphaModel."""

import datetime
import logging
from collections import Counter
from dataclasses import replace
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pandas as pd
import pytest
from eth_defi.gas import GasPriceMethod, GasPriceSuggestion
from tradingstrategy.chain import ChainId

from tradeexecutor.backtest.backtest_pricing import BacktestPricing
from tradeexecutor.backtest.backtest_routing import BacktestRoutingModel
from tradeexecutor.backtest.vault_gas import collect_backtest_vault_gas_quotes
from tradeexecutor.ethereum.web3config import Web3Config
from tradeexecutor.state.identifier import TradingPairIdentifier
from tradeexecutor.state.state import State
from tradeexecutor.state.trade import TradeExecution
from tradeexecutor.strategy import phase_aware, vault_gas
from tradeexecutor.strategy.alpha_model import AlphaModel, TradingPairSignal, TradingPairSignalFlags, format_signals
from tradeexecutor.strategy.execution_context import unit_test_execution_context, unit_test_trading_execution_context
from tradeexecutor.strategy.fixed_size_risk import FixedSizeRiskModel
from tradeexecutor.strategy.pandas_trader.position_manager import PositionManager
from tradeexecutor.strategy.pandas_trader.strategy_input import StrategyInput
from tradeexecutor.strategy.phase_aware import PhaseAwareAlphaModel, read_open_park_events
from tradeexecutor.strategy.redemption import DepositCheckResult, DepositCheckStage
from tradeexecutor.strategy.strategy_module import read_strategy_module
from tradeexecutor.strategy.trading_strategy_universe import TradingStrategyUniverse
from tradeexecutor.strategy.vault_gas import (
    VaultGasBudget,
    VaultGasNativeFee,
    VaultGasRoute,
    build_round_trip_vault_gas_budget,
    collect_live_vault_gas_quotes,
    collect_vault_gas_quotes,
    estimate_live_evm_vault_step,
    estimate_vault_gas_usd,
    warn_open_vaults_missing_entry_cost,
)
from tradeexecutor.strategy.weighting import weight_passthrouh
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
    """Provide real pricing and portfolio state for an offline decision."""
    state = State()
    reserve = state.portfolio.initialise_reserves(universe.get_reserve_asset(), 1.)
    reserve.quantity = Decimal(cash)
    # Fixed vault prices let different protocols use the same test cycle
    # without setting up a swap market.
    routing = BacktestRoutingModel({}, {}, reserve.asset.address, three_legged_resolution=False)
    pricing = BacktestPricing(
        universe.data_universe.candles,
        routing,
        pairs=universe.data_universe.pairs,
        portfolio=state.portfolio,
        liquidity_universe=universe.data_universe.liquidity,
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
def test_ipor_gas_budget(bps: int | None, usd: float | None, allowance: float, expected: str) -> None:
    """Distinguish two budgets through the actual sample strategy.

    Checking the directional costs catches missing gas legs even when the
    resulting trade happens to agree with the limit.

    1. Load a catalogue measured after the replay and set the strategy's gas allowance.
    2. Run the normal decision and verify both directional costs and the trade.
    3. Preserve the observation when a planned position goes through State JSON.
    """
    # 1. Load a catalogue measured after the replay and set the strategy's gas allowance.
    strategy = read_strategy_module(SAMPLE)
    strategy.validate_backtest()
    entry = mock_ipor_vault_entry()
    for outcome in entry["transaction_costs"]["default"].values():
        outcome["last_success"]["observed_at"] = "2026-12-01T12:00:00Z"
    exit_observation = entry["transaction_costs"]["default"]["exit"]["last_success"]
    exit_observation["fee_estimate"] = {
        "basis": "source_estimate",
        "block": exit_observation["fork_block"],
        "totals": [
            {"chain_id": 42161, "fee_asset": "ETH", "fee_decimals": 18, "total_cost_raw": "20000000000000"},
            {"chain_id": 9998, "fee_asset": "USDC", "fee_decimals": 6, "total_cost_raw": "40000"},
        ],
    }
    # At the fixed prices, 20 trillion wei of ETH and 40,000 raw USDC
    # units with six decimals each cost USD 0.04.
    exit_observation["totals"][0]["total_cost_raw"] = None
    universe = create_mock_vault_gas_universe([entry])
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
    quotes = collect_backtest_vault_gas_quotes(TIMESTAMP, {1})
    cost, reason = estimate_vault_gas_usd(position.pair, DIRECT, "exit", quotes)
    assert reason is None
    assert cost == pytest.approx(Decimal(".08"))


@pytest.mark.parametrize("exit_policy", ["budgeted", "mandatory", "unknown_route", "buy_only"])
def test_gas_budget_discretionary_full_close(exit_policy: str) -> None:
    """Ensure a costly full redemption cannot fund a buy unless it is required.

    1. Settle a holding with costly redemption gas and limited liquid cash.
    2. Replace it with a new signal that only fits at its original target.
    3. Verify the budgeted exit, mandatory exit and missing-route fallback.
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
    # Count the offline price provider to catch lookups during either sizing pass.
    token_price = Mock(wraps=mock_native_token_usd)
    quotes = collect_vault_gas_quotes(TIMESTAMP, {1}, token_price, mock_gas_rate)
    # 3. Verify the budgeted exit, mandatory exit and missing-route fallback.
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
    routes = {new_pair.internal_id: {"entry": DIRECT, "exit": DIRECT}}
    if exit_policy != "unknown_route":
        routes[held_pair.internal_id] = {"exit": DIRECT}
    budget = VaultGasBudget(
        max_bps=50,
        routes=routes,
        mandatory_sell_pair_ids=frozenset({held_pair.internal_id} if exit_policy == "mandatory" else ()),
        round_trip_buys_only=exit_policy == "buy_only",
    )
    trades = alpha.generate_rebalance_trades_and_triggers(
        pm, cap_buys_to_sync_cash=True, vault_gas_budget=budget, vault_gas_quotes=quotes,
    )

    if exit_policy != "budgeted":
        close, buy = trades
        assert close.closing and close.is_sell()
        assert buy.is_buy() and buy.get_planned_value() == pytest.approx(200)
        if exit_policy == "buy_only":
            assert "vault_gas_budget" not in alpha.signals[held_pair.internal_id].other_data
        if exit_policy == "unknown_route":
            missing = alpha.signals[held_pair.internal_id].other_data["vault_gas_budget"]
            assert missing["exit_usd"] == pytest.approx(0)
            assert missing["unknown"] == {"exit": "execution_route_unknown"}
    else:
        assert trades == []
        assert input.state.portfolio.open_positions[position.position_id] is position
        held_signal = alpha.signals[held_pair.internal_id]
        assert held_signal.position_target == pytest.approx(0)
        assert held_signal.other_data["vault_gas_budget"]["exit_usd"] == pytest.approx(1.60)
        assert held_signal.other_data["vault_gas_budget"]["outcome"] == "suppressed"
        diagnostics = alpha.signals[new_pair.internal_id].other_data["vault_gas_budget"]
        assert diagnostics["position_size_usd"] == pytest.approx(100)
        assert diagnostics["outcome"] == "suppressed"
    token_price.assert_called_once_with(1)


def _size_vault_signals(
    alpha: AlphaModel,
    pm: PositionManager,
    targets: dict[TradingPairIdentifier, float],
) -> None:
    """Translate USD targets into signals for the normal AlphaModel sizing pipeline."""
    equity = sum(targets.values())
    for pair, target in targets.items():
        alpha.set_signal(pair, target / equity)
    alpha.select_top_signals(len(targets))
    alpha.assign_weights(weight_passthrouh)
    alpha.normalise_weights(investable_equity=equity)
    alpha.update_old_weights(pm.state.portfolio, ignore_credit=False)
    alpha.calculate_target_positions(pm, investable_equity=equity)


@pytest.fixture
def mixed_rebalance_universe() -> TradingStrategyUniverse:
    """Create distinct synchronous holdings and buys with deterministic route fees."""
    entries = []
    for digit, name in (("3", "Held vault"), ("4", "Expensive buy"), ("5", "Affordable buy")):
        entry = mock_ipor_vault_entry()
        address = "0x" + digit * 40
        entry.update(address=address, share_token_address=address, name=name, share_token=name)
        entry["transaction_costs"]["default"]["exit"]["last_success"]["input_asset"] = address
        if name == "Affordable buy":
            # Use a lower recorded reference rate with the same route and gas units.
            for outcome in entry["transaction_costs"]["default"].values():
                observation = outcome["last_success"]
                total, = observation["totals"]
                for field in ("execution_cost_raw", "total_cost_raw"):
                    total[field] = str(int(total[field]) // 10)
                for step in observation["steps"]:
                    for field in ("gas_price_wei", "gas_cost_raw"):
                        step[field] = str(int(step[field]) // 10)
        entries.append(entry)
    return create_mock_vault_gas_universe(entries)


@pytest.mark.parametrize(("policy", "include_affordable_buy", "expected_orders"), [
    pytest.param("disabled", False, {"Held vault": -25., "Expensive buy": 100.}, id="control"),
    pytest.param("legacy", False, {}, id="legacy-order"),
    pytest.param("buy_only", False, {"Held vault": -25.}, id="keeps-trim"),
    pytest.param("buy_only", True, {"Held vault": -25., "Affordable buy": 100.}, id="funds-affordable-buy"),
])
def test_buy_only_gas_budget_preserves_trim_and_buy_funding(
    mixed_rebalance_universe: TradingStrategyUniverse,
    policy: str,
    include_affordable_buy: bool,
    expected_orders: dict[str, float],
) -> None:
    """Reject an expensive buy without cancelling a trim or starving a cheaper buy.

    1. Size a $25 trim and a $100 buy, with an optional second buy.
    2. Run the normal rebalance with distinct portfolio and sell minimums.
    3. Check the planned trades and which gate suppressed the adjustment.
    """
    # 1. Fund the two-buy case with $76 of cash plus the $25 trim.
    input = _make_input(mixed_rebalance_universe, cash=276 if include_affordable_buy else 500)
    pairs = {pair.get_vault_name(): pair for pair in mixed_rebalance_universe.iterate_pairs()}
    held, expensive, affordable = (pairs[name] for name in ("Held vault", "Expensive buy", "Affordable buy"))
    trader = UnitTestTrader(input.state, price_impact=1., lp_fees=0.)
    trader.time_travel(TIMESTAMP.to_pydatetime() - datetime.timedelta(hours=1))
    trader.buy(held, Decimal(200), 1.)
    targets = {held: 175., expensive: 100.}
    if include_affordable_buy:
        targets[affordable] = 100.
    pm = input.get_position_manager()
    alpha = PhaseAwareAlphaModel(TIMESTAMP, cycle=input.cycle)
    _size_vault_signals(alpha, pm, targets)
    trim = alpha.signals[held.internal_id]
    buy = alpha.signals[expensive.internal_id]
    assert trim.position_adjust_usd == pytest.approx(-25)
    assert buy.position_adjust_usd == pytest.approx(100)

    # 2. Apply the strategy's portfolio and order minimums to the sized signals.
    budget = None
    quotes = None
    if policy != "disabled":
        budget = VaultGasBudget(
            max_bps=30,
            routes={pair.internal_id: {"entry": DIRECT, "exit": DIRECT} for pair in targets},
            round_trip_buys_only=policy == "buy_only",
        )
        quotes = collect_backtest_vault_gas_quotes(TIMESTAMP, {1})
    trades = alpha.generate_rebalance_trades_and_triggers(
        pm, min_trade_threshold=50., individual_rebalance_min_threshold=50.,
        sell_rebalance_min_threshold=10., cap_buys_to_sync_cash=True,
        vault_gas_budget=budget, vault_gas_quotes=quotes,
    )

    # 3. The portfolio threshold and trade funding react differently to a buy refusal.
    assert alpha.max_position_adjust_usd == pytest.approx(25 if policy == "legacy" else 100)
    assert [trade.pair.get_vault_name() for trade in trades] == list(expected_orders)
    signed_values = [trade.get_planned_value() * (1 if trade.is_buy() else -1) for trade in trades]
    assert signed_values == pytest.approx(list(expected_orders.values()))
    assert not any(trade.closing for trade in trades)
    if policy != "disabled":
        diagnostics = buy.other_data["vault_gas_budget"]
        assert diagnostics["reason_code"] == "vault_gas_budget_exceeded"
        assert diagnostics["stage"] == "before_cash_cap"
        assert diagnostics["estimated_usd"] == pytest.approx(.88)
        assert diagnostics["allowance_usd"] == pytest.approx(.30)
    if policy == "legacy":
        assert TradingPairSignalFlags.max_adjust_too_small in trim.flags
    if include_affordable_buy:
        affordable_gas = alpha.signals[affordable.internal_id].other_data["vault_gas_budget"]
        assert affordable_gas["estimated_usd"] == pytest.approx(.088)
        assert affordable_gas["outcome"] == "allowed"


@pytest.mark.parametrize("full_close", [False, True])
def test_portfolio_gate_takes_precedence_over_buy_only_gas_budget(
    mixed_rebalance_universe: TradingStrategyUniverse, full_close: bool,
) -> None:
    """Preserve the portfolio threshold and its exception for a full close.

    1. Size a $40 buy and a $25 reduction, both below the portfolio threshold.
    2. Run a buy-only budget whose gas cost would reject the buy.
    3. Verify that only a full close survives and the buy keeps the portfolio reason.
    """
    # 1. Generate a $25 trim or a $25 close alongside the same $40 buy.
    input = _make_input(mixed_rebalance_universe, cash=500)
    pairs = {pair.get_vault_name(): pair for pair in mixed_rebalance_universe.iterate_pairs()}
    held, buy = pairs["Held vault"], pairs["Expensive buy"]
    trader = UnitTestTrader(input.state, price_impact=1., lp_fees=0.)
    trader.time_travel(TIMESTAMP.to_pydatetime() - datetime.timedelta(hours=1))
    trader.buy(held, Decimal(25 if full_close else 200), 1.)
    pm = input.get_position_manager()
    alpha = PhaseAwareAlphaModel(TIMESTAMP, cycle=input.cycle)
    targets = {buy: 40.} if full_close else {held: 175., buy: 40.}
    _size_vault_signals(alpha, pm, targets)
    assert alpha.signals[held.internal_id].position_adjust_usd == pytest.approx(-25)

    # 2. At 30 basis points the $0.88 round trip would exceed $0.12.
    budget = VaultGasBudget(
        max_bps=30, routes={buy.internal_id: {"entry": DIRECT, "exit": DIRECT}}, round_trip_buys_only=True,
    )
    quotes = collect_backtest_vault_gas_quotes(TIMESTAMP, {1})
    trades = alpha.generate_rebalance_trades_and_triggers(
        pm, min_trade_threshold=50., individual_rebalance_min_threshold=50.,
        sell_rebalance_min_threshold=10., cap_buys_to_sync_cash=True,
        vault_gas_budget=budget, vault_gas_quotes=quotes,
    )

    # 3. The portfolio threshold decides the buy before its costs are checked.
    buy_signal = alpha.signals[buy.internal_id]
    assert TradingPairSignalFlags.max_adjust_too_small in buy_signal.flags
    assert "vault_gas_budget" not in buy_signal.other_data
    if full_close:
        close, = trades
        assert close.pair == held and close.is_sell() and close.closing
        assert close.get_planned_value() == pytest.approx(25)
    else:
        assert trades == []
        assert TradingPairSignalFlags.max_adjust_too_small in alpha.signals[held.internal_id].flags


def test_buy_only_gas_budget_rechecks_funded_size() -> None:
    """Apply the gas allowance to the funded buy as well as the original size.

    1. Size a $400 buy with only $200 of synchronous buying power.
    2. Run a 30 basis point buy-only budget for a $0.88 round trip.
    3. Check that the smaller funded amount fails the second gas pass.
    """
    # 1. Size a buy whose $1.20 planned allowance exceeds its gas cost.
    input = _make_input(create_mock_vault_gas_universe(), cash=200)
    pair, = input.strategy_universe.iterate_pairs()
    pm = input.get_position_manager()
    alpha = AlphaModel(TIMESTAMP)
    _size_vault_signals(alpha, pm, {pair: 400.})

    # 2. Cash sizing halves the buy and its allowance.
    budget = VaultGasBudget(
        max_bps=30, routes={pair.internal_id: {"entry": DIRECT, "exit": DIRECT}}, round_trip_buys_only=True,
    )
    quotes = collect_backtest_vault_gas_quotes(TIMESTAMP, {1})
    trades = alpha.generate_rebalance_trades_and_triggers(
        pm, min_trade_threshold=50., individual_rebalance_min_threshold=50.,
        cap_buys_to_sync_cash=True, vault_gas_budget=budget, vault_gas_quotes=quotes,
    )

    # 3. The $200 buy clears the order minimum but its $0.60 gas allowance fails.
    assert trades == []
    signal = alpha.signals[pair.internal_id]
    assert signal.position_target == pytest.approx(400)
    assert TradingPairSignalFlags.capped_by_sync_cash in signal.flags
    diagnostics = signal.other_data["vault_gas_budget"]
    assert diagnostics["reason_code"] == "vault_gas_budget_exceeded"
    assert diagnostics["stage"] == "after_cash_cap"
    assert diagnostics["trade_size_usd"] == pytest.approx(200)
    assert diagnostics["estimated_usd"] == pytest.approx(.88)
    assert diagnostics["allowance_usd"] == pytest.approx(.60)


@pytest.mark.parametrize(
    ("park_cap", "cash", "should_promote"),
    [(30, 200, False), (50, 100, False), (50, 200, True)],
)
def test_phase_aware_gas_budget(
    monkeypatch: pytest.MonkeyPatch, park_cap: int, cash: int, should_promote: bool,
) -> None:
    """Exercise the gas gate over a funding window so an expensive deposit cannot reserve cash.

    1. Size a deposit for a temporarily closed vault.
    2. Compare the gas cost with the allowance before parking.
    3. Reopen the window and check promotion at the funded size.
    """
    # 1. Size a deposit for a temporarily closed vault.
    entry = mock_ipor_vault_entry()
    input = _make_input(create_mock_vault_gas_universe([entry]), cash=cash)
    pm = input.get_position_manager()
    pair, = input.strategy_universe.iterate_pairs()
    routes = {pair.internal_id: {"entry": DIRECT, "exit": DIRECT}}
    quotes = collect_backtest_vault_gas_quotes(TIMESTAMP, {1})

    def sized_alpha(cycle: int) -> PhaseAwareAlphaModel:
        alpha = PhaseAwareAlphaModel(TIMESTAMP, cycle=cycle, window_gated_pair_ids={pair.internal_id})
        _size_vault_signals(alpha, pm, {pair: 200.})
        return alpha

    # 2. Compare the gas cost before parking. Control the window locally so the
    # test can open it in the next cycle without protocol schedule fixtures.
    monkeypatch.setattr(phase_aware, "can_interact_with_vault", lambda *args, **kwargs: False)
    monkeypatch.setattr(phase_aware, "get_vault_closure", lambda *args, **kwargs: Mock(reason="window_closed"))
    waiting = sized_alpha(1)
    budget = VaultGasBudget(max_bps=park_cap, routes=routes)
    waiting.apply_phase_aware_intent(pm, vault_gas_budget=budget, vault_gas_quotes=quotes)
    waiting_signal = waiting.signals[pair.internal_id]
    assert waiting_signal.other_data["vault_gas_budget"]["stage"] == "parking"
    assert waiting_signal.other_data["vault_gas_budget"]["estimated_usd"] == pytest.approx(.88)
    if park_cap == 30:
        assert not read_open_park_events(input.state.other_data)
        assert waiting_signal.other_data["vault_gas_budget"]["outcome"] == "suppressed"
        return

    # 3. Reopen the window and check promotion at the funded size.
    assert read_open_park_events(input.state.other_data)[pair.internal_id].usd == pytest.approx(200)
    monkeypatch.setattr(phase_aware, "can_interact_with_vault", lambda *args, **kwargs: True)
    reopened = sized_alpha(2)
    reopened.apply_phase_aware_intent(pm, vault_gas_budget=budget, vault_gas_quotes=quotes)
    trades = reopened.generate_rebalance_trades_and_triggers(
        pm, cap_buys_to_sync_cash=True, vault_gas_budget=budget, vault_gas_quotes=quotes,
    )
    reopened.reconcile_phase_aware_events(pm, trades)
    signal = reopened.signals[pair.internal_id]
    assert not read_open_park_events(input.state.other_data)
    diagnostics = signal.other_data["vault_gas_budget"]
    assert diagnostics["stage"] == "after_cash_cap"
    assert diagnostics["allowance_usd"] == pytest.approx(cash * .005)
    if should_promote:
        trade, = trades
        assert trade.is_buy()
        assert TradingPairSignalFlags.promoted_from_queue_vault in signal.flags
    else:
        assert trades == []
        assert diagnostics["outcome"] == "suppressed"


def test_vault_gas_budget_quotes_sub_epsilon_close_as_full_exit() -> None:
    """Quote a full redemption when a tiny target weight calls for a close.

    1. Open a holding and create a positive adjustment with a close target.
    2. Quote the executable direction and size through an offline provider.
    3. Verify that the gas check prices the full redemption and skips it.
    """
    # 1. Create a positive adjustment with a close target.
    entry = mock_ipor_vault_entry()
    input = _make_input(create_mock_vault_gas_universe([entry]), cash=300)
    pair, = input.strategy_universe.iterate_pairs()
    trader = UnitTestTrader(input.state, price_impact=1., lp_fees=0.)
    trader.time_travel(TIMESTAMP.to_pydatetime() - datetime.timedelta(hours=1))
    trader.buy(pair, Decimal(200), 1.)
    alpha = AlphaModel(TIMESTAMP)
    pm = input.get_position_manager()
    _size_vault_signals(alpha, pm, {pair: 210.})
    signal = alpha.signals[pair.internal_id]
    signal.normalised_weight = .004
    assert signal.position_adjust_usd == pytest.approx(10)

    # 2. Use a fixed fee so the mock can verify the exact quote direction and size.
    quotes = collect_vault_gas_quotes(TIMESTAMP, {1}, mock_native_token_usd, mock_gas_rate)
    quote_route = Mock(return_value=(VaultGasNativeFee(1, "ETH", 18, 10**15),))
    quotes = replace(quotes, quote_route=quote_route)
    budget = VaultGasBudget(max_usd=1, routes={pair.internal_id: {"entry": DIRECT, "exit": DIRECT}})
    trades = alpha.generate_rebalance_trades_and_triggers(
        pm, cap_buys_to_sync_cash=True, vault_gas_budget=budget, vault_gas_quotes=quotes,
    )
    # 3. The executable redemption breaches the allowance.
    assert trades == []
    quote_route.assert_called_once_with(pair, DIRECT, "exit", 200.)
    assert signal.other_data["vault_gas_budget"]["outcome"] == "suppressed"


def test_round_trip_buy_policy_checks_top_up_and_skips_trim() -> None:
    """Include the full unwind in a top-up quote and keep reductions available.

    1. Open a holding with a deterministic route fee.
    2. Verify that the combined deposit and future exit cost blocks a top-up.
    3. Trim the holding and verify that the quoter is unused.
    """
    # 1. Use a fixed native fee to exercise the exact quoted amounts without RPC.
    entry = mock_ipor_vault_entry()
    input = _make_input(create_mock_vault_gas_universe([entry]), cash=300)
    pair, = input.strategy_universe.iterate_pairs()
    trader = UnitTestTrader(input.state, price_impact=1., lp_fees=0.)
    trader.time_travel(TIMESTAMP.to_pydatetime() - datetime.timedelta(hours=1))
    trader.buy(pair, Decimal(200), 1.)
    pm = input.get_position_manager()
    quote_route = Mock(return_value=(VaultGasNativeFee(1, "ETH", 18, 220_000_000_000_000),))
    quotes = replace(collect_vault_gas_quotes(TIMESTAMP, {1}, mock_native_token_usd, mock_gas_rate), quote_route=quote_route)
    budget = VaultGasBudget(
        max_usd=.85, routes={pair.internal_id: {"entry": DIRECT, "exit": DIRECT}}, round_trip_buys_only=True,
    )

    def generate_trades(target_usd: float) -> tuple[list[TradeExecution], TradingPairSignal]:
        alpha = AlphaModel(TIMESTAMP)
        _size_vault_signals(alpha, pm, {pair: target_usd})
        trades = alpha.generate_rebalance_trades_and_triggers(
            pm, cap_buys_to_sync_cash=True, vault_gas_budget=budget, vault_gas_quotes=quotes,
        )
        return trades, alpha.signals[pair.internal_id]

    # 2. The deposit and full future exit together exceed the top-up allowance.
    trades, signal = generate_trades(300.)
    assert trades == []
    diagnostics = signal.other_data["vault_gas_budget"]
    assert diagnostics["estimated_usd"] == pytest.approx(.88)
    assert diagnostics["outcome"] == "suppressed"
    assert quote_route.call_count == 2
    quote_route.assert_any_call(pair, DIRECT, "entry", 100.)
    quote_route.assert_any_call(pair, DIRECT, "exit", 300.)

    # 3. The ordinary trim still executes without a quote.
    quote_route.reset_mock()
    trades, signal = generate_trades(150.)
    trade, = trades
    assert trade.is_sell() and not trade.closing
    assert "vault_gas_budget" not in signal.other_data
    quote_route.assert_not_called()


@pytest.mark.parametrize("live", [False, True])
def test_cycle_gas_budget_reports_skip_in_both_modes(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, live: bool,
) -> None:
    """Keep the saved and logged skip reason consistent across quote modes.

    1. Prepare recorded costs and deterministic market quotes.
    2. Size a buy and run the decision with the correct quote mode.
    3. Compare the saved reason, signal table and log.
    """
    # 1. Supply market prices locally so the live collector needs no network.
    entry = mock_ipor_vault_entry()
    if live:
        for observation in entry["transaction_costs"]["default"].values():
            observation["last_success"].update(route="safe", observed_at="2025-03-31T12:00:00Z")

    input = _make_input(create_mock_vault_gas_universe([entry]), cash=1_000)
    if live:
        input.execution_context = unit_test_trading_execution_context
        web3config = Mock(spec=Web3Config)
        input.routing_model = SimpleNamespace(pair_configurator=SimpleNamespace(web3config=web3config))
        monkeypatch.setattr(vault_gas, "get_current_gas_token_price", mock_native_token_usd)
        monkeypatch.setattr(vault_gas, "estimate_gas_price", lambda *args, **kwargs: GasPriceSuggestion(
            method=GasPriceMethod.legacy, legacy_gas_price=mock_gas_rate(1),
        ))

    # 2. Size the buy and use the correct quote mode.
    pair, = input.strategy_universe.iterate_pairs()
    pm = input.get_position_manager()
    alpha = AlphaModel(TIMESTAMP)
    _size_vault_signals(alpha, pm, {pair: 200.})

    budget = build_round_trip_vault_gas_budget([pair], 30, safe_wrapped=live)
    quotes = input.get_vault_gas_quotes({1})
    assert quotes.use_reference_costs is not live
    if live:
        web3config.get_connection.assert_called_once_with(ChainId.ethereum)
    with caplog.at_level(logging.INFO):
        trades = alpha.generate_rebalance_trades_and_triggers(
            pm, execution_context=input.execution_context, cap_buys_to_sync_cash=True,
            vault_gas_budget=budget, vault_gas_quotes=quotes,
        )
    # 3. Check that the reason reaches every diagnostic surface.
    assert trades == []
    diagnostics, = alpha.get_vault_gas_diagnostics(budget)
    assert diagnostics["reason_code"] == "vault_gas_budget_exceeded"
    assert diagnostics["estimated_usd"] == pytest.approx(.88)
    assert diagnostics["allowance_usd"] == pytest.approx(.60)
    assert diagnostics["stage"] == "before_cash_cap"
    assert diagnostics["reason"] in caplog.text
    assert diagnostics["reason_code"] in caplog.text
    assert format_signals(alpha)["Gas skip reason"].iloc[0] == diagnostics["reason"]


def test_vault_gas_quote_reuse_and_incomplete_observations(monkeypatch: pytest.MonkeyPatch) -> None:
    """Avoid duplicate quotes and refuse to price incomplete producer evidence.

    1. Load retained success, legacy metadata and incomplete fee observations.
    2. Simulate fee providers for two ETH-paying chains and one failed quote.
    3. Verify estimates and unknown outcomes while counting calls across cycles.
    """
    # 1. Load retained success, legacy metadata and incomplete fee observations.
    entry = mock_ipor_vault_entry()
    # The live path must reprice chargeable gas instead of using this total.
    entry["transaction_costs"]["default"]["entry"]["last_success"]["totals"][0]["total_cost_raw"] = "10000000000000000"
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
        observation["totals"][0]["chain_id"] = 8453
    base["transaction_costs"]["default"]["entry"]["last_success"]["totals"][0].update(
        execution_cost_raw="400000000000000",
        rollup_data_fee_raw="100000000000000",
        total_cost_raw="500000000000000",
    )
    base_exit = base["transaction_costs"]["default"]["exit"]["last_success"]
    # An early additive export left its legacy total intact when a separate
    # operator fee could not be priced. Its per-step reason must take precedence.
    base_exit["steps"][0]["reference_fee"] = {"total_raw": None, "reason": "op_stack_fee_Web3RPCError"}
    base_exit["totals"][0]["total_cost_raw"] = "500000000000000"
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

    connections = {ChainId.ethereum: Mock(), ChainId.base: Mock(), ChainId.arbitrum: Mock()}
    monkeypatch.setattr(vault_gas, "get_current_gas_token_price", token_price)
    monkeypatch.setattr(vault_gas, "estimate_gas_price", gas_price)
    web3config = Web3Config(connections=connections)

    # 3. Verify estimates and unknown outcomes while counting calls across cycles.
    chain_ids = {pair.chain_id for pair in by_name.values()}
    quotes = collect_live_vault_gas_quotes(TIMESTAMP, chain_ids, web3config)
    ipor = by_name["Mock IPOR USDC"]
    entry_cost, entry_error = estimate_vault_gas_usd(ipor, DIRECT, "entry", quotes)
    exit_cost, exit_error = estimate_vault_gas_usd(ipor, DIRECT, "exit", quotes)
    assert entry_error is None and exit_error is None
    assert entry_cost == pytest.approx(Decimal(".80"))
    assert exit_cost == pytest.approx(Decimal(".08"))
    assert estimate_vault_gas_usd(ipor, VaultGasRoute("default", "safe"), "entry", quotes) == (None, "execution_route_mismatch")
    assert estimate_vault_gas_usd(by_name["Legacy"], DIRECT, "entry", quotes) == (None, "observation_missing")
    assert estimate_vault_gas_usd(by_name["Incomplete"], DIRECT, "entry", quotes) == (None, "chargeable_gas_unknown")
    assert estimate_vault_gas_usd(by_name["Base vault"], DIRECT, "entry", quotes) == (None, "rollup_data_fee_unknown")
    assert quotes.by_chain[8453].token_usd is None
    assert usd_calls == rate_calls == {1: 1, 8453: 1}

    recovered = collect_live_vault_gas_quotes(TIMESTAMP + datetime.timedelta(days=1), chain_ids, web3config)
    assert recovered.by_chain[8453].token_usd == pytest.approx(Decimal(2_000))
    assert usd_calls == rate_calls == {1: 2, 8453: 2}

    # The exact calldata is supplied by the routing layer. Simulate its native
    # quote while the real collector still resolves a USD value once per chain.
    quote_route = Mock(side_effect=lambda pair, route, direction, size: (
        (VaultGasNativeFee(8453, "ETH", 18, 200_000_000_000_000),) if direction == "entry" else None
    ))
    quotes = collect_live_vault_gas_quotes(TIMESTAMP, {8453}, web3config, quote_route=quote_route)
    base_pair = by_name["Base vault"]
    for _ in range(2):
        price, reason = estimate_vault_gas_usd(base_pair, DIRECT, "entry", quotes, trade_size=200)
        assert price == pytest.approx(Decimal("0.40"))
        assert reason is None
        assert estimate_vault_gas_usd(base_pair, DIRECT, "exit", quotes, trade_size=200) == (None, "rollup_data_fee_unknown")
    assert quote_route.call_count == 2
    estimate_vault_gas_usd(base_pair, DIRECT, "entry", quotes, trade_size=150)
    assert quote_route.call_count == 3

    # The same receipts use their reference totals in a replay, including the
    # rollup data fee. An execution-only total does not count as a full exit.
    earlier_cycle = TIMESTAMP - datetime.timedelta(days=2)
    replay = collect_backtest_vault_gas_quotes(earlier_cycle, {1, 8453})
    cost, reason = estimate_vault_gas_usd(by_name["Mock IPOR USDC"], DIRECT, "entry", replay)
    assert reason is None
    assert cost == pytest.approx(Decimal("20"))
    cost, reason = estimate_vault_gas_usd(by_name["Base vault"], DIRECT, "entry", replay)
    assert reason is None
    assert cost == pytest.approx(Decimal("1"))
    assert estimate_vault_gas_usd(by_name["Base vault"], DIRECT, "exit", replay) == (None, "reference_cost_unknown")
    current_quotes = collect_vault_gas_quotes(earlier_cycle, {1}, mock_native_token_usd, mock_gas_rate)
    assert estimate_vault_gas_usd(by_name["Mock IPOR USDC"], DIRECT, "entry", current_quotes) == (None, "observation_after_cycle")
    # Arbitrum's current source result already contains data posting gas.
    transaction = {"from": "0x" + "1" * 40, "to": "0x" + "2" * 40, "data": b"\x01", "value": 0}
    rpc = connections[ChainId.arbitrum].eth
    rpc.estimate_gas.return_value = 120_000
    current_rollup = collect_live_vault_gas_quotes(TIMESTAMP, {42161}, web3config)
    assert estimate_live_evm_vault_step(web3config, current_rollup, 42161, transaction) == VaultGasNativeFee(
        42161, "ETH", 18, 4_800_000_000_000,
    )
    rpc.estimate_gas.assert_called_once_with(transaction)
    assert usd_calls == rate_calls == {1: 2, 8453: 3, 42161: 1}


def test_sample_applies_tvl_floor_to_top_ups_only() -> None:
    """Keep the TVL floor from blocking reductions in a shrinking vault.

    1. Load a vault below the documented TVL floor.
    2. Verify a position below target cannot increase.
    3. Verify a position above target can still reduce.
    """
    # 1. Load a vault below the documented TVL floor.
    entry = mock_ipor_vault_entry()
    entry["current_nav"] = 4_999
    universe = create_mock_vault_gas_universe([entry])
    pair = universe.get_single_pair()
    strategy = read_strategy_module(SAMPLE)

    # 2. Verify a position below target cannot increase.
    input = _make_input(universe, cash=1_000)
    trader = UnitTestTrader(input.state, price_impact=1., lp_fees=0.)
    trader.time_travel(TIMESTAMP.to_pydatetime() - datetime.timedelta(hours=1))
    trader.buy(pair, Decimal(100), 1.)
    assert strategy.decide_trades(input) == []

    # 3. Verify a position above target can still reduce.
    trader.buy(pair, Decimal(200), 1.)
    reduction, = strategy.decide_trades(input)
    assert reduction.is_sell()
    assert reduction.get_planned_value() == pytest.approx(100)


@pytest.mark.parametrize("fallback", ["live_median", "reference_median", "safe"])
def test_unmeasured_entry_uses_median_then_zero(
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
    fallback: str,
) -> None:
    """Budget missing entry fees while warning only for eligible vaults.

    1. Load open and closed vaults without measured entry fees.
    2. Verify a single universe warning includes only the open vaults.
    3. Verify the fee, decision and signal warning for each eligible vault.
    """
    # 1. Load open and closed vaults without measured entry fees.
    open_entry = mock_ipor_vault_entry()
    open_entry["transaction_costs"]["default"].pop("entry")
    if fallback == "reference_median":
        open_entry["protocol_slug"] = "<protocol-not-yet-identified>"
    closed_entry = mock_ipor_vault_entry()
    closed_entry["transaction_costs"]["default"].pop("entry")
    closed_entry.update(
        address="0x" + "6" * 40,
        share_token_address="0x" + "6" * 40,
        name="Closed IPOR",
        protocol_slug=open_entry["protocol_slug"],
        deposit_status="closed",
        deposit_closed_reason="Vault closed for deposits",
    )
    entries = [open_entry, closed_entry]
    if fallback == "live_median":
        # Price one eligible vault from its median and let a second vault
        # without a median exercise the zero fallback in the same decision.
        zero_entry = mock_ipor_vault_entry()
        zero_entry["transaction_costs"]["default"].pop("entry")
        zero_entry.update(
            address="0x" + "7" * 40,
            share_token_address="0x" + "7" * 40,
            name="Open vault without a median",
            protocol_slug="protocol-not-yet-identified",
        )
        entries.append(zero_entry)
    input = _make_input(create_mock_vault_gas_universe(entries), cash=1_000)
    pairs = {pair.pool_address: pair for pair in input.strategy_universe.iterate_pairs()}
    closed_pair = pairs[closed_entry["address"]]
    open_pairs = {pair for pair in pairs.values() if pair != closed_pair}

    # 2. Verify a single universe warning includes only the open vaults.
    warn_open_vaults_missing_entry_cost(pairs.values())
    universe_warning, = [record.getMessage() for record in caplog.records if record.name == vault_gas.__name__]
    assert all(pair.pool_address in universe_warning for pair in open_pairs)
    assert closed_pair.pool_address not in universe_warning
    caplog.clear()

    # 3. Verify the fee, decision and signal warning for each eligible vault.
    if fallback == "reference_median":
        quotes = collect_backtest_vault_gas_quotes(TIMESTAMP, {1})
        entry_wei, _ = vault_gas.PROTOCOL_MEDIAN_REFERENCE_COST_WEI[1]["protocol-not-yet-identified"]
        primary_entry_fee = float(Decimal(entry_wei).scaleb(-18) * 2_000)
    else:
        quotes = collect_vault_gas_quotes(TIMESTAMP, {1}, mock_native_token_usd, mock_gas_rate)
        monkeypatch.setitem(vault_gas.PROTOCOL_MEDIAN_GAS_UNITS, "ipor-fusion", (500_000, 900_000))
        monkeypatch.delitem(vault_gas.PROTOCOL_MEDIAN_GAS_UNITS, "protocol-not-yet-identified", raising=False)
        primary_entry_fee = .04 if fallback == "live_median" else 0.

    expected_entry_fees = {pair: 0. for pair in open_pairs}
    expected_entry_fees[pairs[open_entry["address"]]] = primary_entry_fee

    # Return custody admission evidence without a live account or RPC.
    admission_checks = Counter()

    def check_deposit(timestamp: datetime.datetime, pair: TradingPairIdentifier, *, stage: DepositCheckStage) -> DepositCheckResult:
        admission_checks[pair.internal_id] += 1
        return DepositCheckResult(timestamp=timestamp, stage=stage, can_deposit=pair in open_pairs)

    monkeypatch.setattr(input.pricing_model, "check_deposit", check_deposit)
    alpha = AlphaModel(TIMESTAMP)
    for pair in pairs.values():
        alpha.set_signal(pair, 1.0)
    alpha.select_top_signals(len(pairs))
    alpha.assign_weights()
    alpha.normalise_weights(
        investable_equity=1_000.,
        size_risk_model=FixedSizeRiskModel(input.pricing_model, per_position_cap=200.),
        max_positions=len(pairs),
    )
    alpha.calculate_target_positions(input.get_position_manager())
    entry_route = VaultGasRoute("default", "safe") if fallback == "safe" else DIRECT
    budget = VaultGasBudget(
        max_usd=.08 + (primary_entry_fee / 2 if primary_entry_fee else .02),
        routes={pair.internal_id: {"entry": entry_route, "exit": DIRECT} for pair in pairs.values()},
    )
    trades = alpha.generate_rebalance_trades_and_triggers(
        input.get_position_manager(), cap_buys_to_sync_cash=True, vault_gas_budget=budget, vault_gas_quotes=quotes,
    )
    assert all(trade.is_buy() for trade in trades)
    assert [trade.pair for trade in trades] == [pair for pair, fee in expected_entry_fees.items() if not fee]
    warnings = [record.getMessage() for record in caplog.records if "has unknown gas costs" in record.getMessage()]
    assert len(warnings) == len(open_pairs)
    for pair, expected_fee in expected_entry_fees.items():
        diagnostics = alpha.signals[pair.internal_id].other_data["vault_gas_budget"]
        assert diagnostics["exit_usd"] == pytest.approx(.08)
        assert diagnostics["known_cost_usd"] == pytest.approx(.08)
        assert diagnostics["entry_usd"] == pytest.approx(expected_fee)
        assert diagnostics["estimated_usd"] == pytest.approx(.08 + expected_fee)
        warning, = [message for message in warnings if pair.pool_address in message]
        if expected_fee:
            assert diagnostics["protocol_median"] == {"entry": "observation_missing"}
            assert diagnostics["outcome"] == "suppressed"
        else:
            assert diagnostics["unknown"] == {"entry": "observation_missing"}
            assert diagnostics["outcome"] == "allowed"
            assert "Zero used for {'entry': 'observation_missing'}" in warning
    assert admission_checks == {pair.internal_id: 1 for pair in pairs.values()}
