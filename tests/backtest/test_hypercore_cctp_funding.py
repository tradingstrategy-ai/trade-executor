"""Offline integration of native exits, cash parking and CCTP funding."""
import datetime
from dataclasses import replace
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import MagicMock

from tradeexecutor.state.state import State
from tradeexecutor.state.lighter import LighterIdleCollateral
from tradeexecutor.state.repair import repair_tx_missing
from tradeexecutor.state.portfolio import NotEnoughMoney
from tradeexecutor.state.trade import TradeType, TradeStatus, TradeExecution
from tradeexecutor.ethereum.cctp.planner import _estimate_hypercore_close_share, inject_cctp_bridge_trades, reduce_bridge_back_to_settled_cash
from tradeexecutor.ethereum.execution import EthereumExecution
from tradeexecutor.ethereum.vault.hypercore_vault import create_hypercore_vault_pair
from tradeexecutor.ethereum.lighter.lighter_pool import create_lighter_pool_pair
from tradeexecutor.exchange_account.lighter import create_lighter_exchange_account_pairs
from tradeexecutor.exchange_account.state import open_exchange_account_position, create_exchange_account_funding, complete_exchange_account_funding
from tradeexecutor.strategy.execution_model import ExecutionHaltableIssue
from tradeexecutor.backtest.backtest_execution import BacktestExecution
from tradeexecutor.backtest.simulated_wallet import SimulatedWallet
from tradeexecutor.backtest.backtest_routing import BacktestRoutingState

import pytest
from eth_defi.erc_4626.core import ERC4626Feature
from tradingstrategy.candle import GroupedCandleUniverse
from tradingstrategy.chain import ChainId
from tradingstrategy.timebucket import TimeBucket
from tradingstrategy.universe import Universe

from tradeexecutor.backtest.backtest_runner import run_backtest_inline
from tradeexecutor.backtest.backtest_routing import BacktestRoutingIgnoredModel
from tradeexecutor.state.identifier import AssetIdentifier, TradingPairIdentifier, TradingPairKind
from tradeexecutor.strategy.alpha_model import AlphaModel
from tradeexecutor.strategy.parameters import StrategyParameters
from tradeexecutor.strategy.cycle import CycleDuration
from tradeexecutor.strategy.default_routing_options import TradeRouting
from tradeexecutor.strategy.execution_context import ExecutionContext, ExecutionMode
from tradeexecutor.strategy.pandas_trader.indicator import IndicatorSet
from tradeexecutor.strategy.pandas_trader.position_manager import PositionManager
from tradeexecutor.strategy.pandas_trader.strategy_input import StrategyInput
from tradeexecutor.strategy.pandas_trader.yield_manager import YieldManager, YieldRuleset, YieldWeightingRule, YieldDecisionInput
from tradeexecutor.strategy.reserve_currency import ReserveCurrency
from tradeexecutor.strategy.trade_pricing import TradePricing
from tradeexecutor.strategy.trading_strategy_universe import TradingStrategyUniverse, create_pair_universe_from_code
from tradeexecutor.strategy.weighting import weight_passthrouh
from tradeexecutor.testing.synthetic_exchange_data import generate_exchange
from tradeexecutor.testing.synthetic_price_data import generate_fixed_price_candles


START = datetime.datetime(2025, 5, 2)
END = datetime.datetime(2025, 5, 7)


def _universe() -> TradingStrategyUniverse:
    """Create five fixed-price vaults and two physical bridge routes without external data."""
    arb = AssetIdentifier(42161, '0xaf88d065e77c8cc2239327c5edb3a432268e5831', 'USDC', 6)
    hyper = AssetIdentifier(999, '0xb88339cb7199b77e23db6e890353e22632ba630f', 'USDC', 6)
    base = AssetIdentifier(8453, '0x833589fcd6edb6e08f4c7c32d4f71b54bda02913', 'USDC', 6)
    synthetic = AssetIdentifier(9999, '0x0000000000000000000000000000000000000999', 'USDC', 6)
    exchange = generate_exchange(1, ChainId.arbitrum, address='0x0000000000000000000000000000000000000001')
    pairs = []
    for i, (symbol, quote) in enumerate([('native', synthetic), ('cash', arb), ('hub', arb), ('satellite', base), ('physical', hyper)], 10):
        address = f'0x{i:040x}'
        pair = TradingPairIdentifier(
            AssetIdentifier(quote.chain_id, address, symbol, 18), quote, address, exchange.address,
            internal_id=i, internal_exchange_id=1, fee=0, kind=TradingPairKind.vault,
            other_data={'vault_protocol': 'hypercore' if i == 10 else 'erc_4626',
                        'vault_features': {ERC4626Feature.hypercore_native} if i == 10 else {ERC4626Feature.morpho_like}},
        )
        pairs.append(pair)
    for i, asset in enumerate([hyper, base], 20):
        pairs.append(TradingPairIdentifier(asset, arb, f'0x{i:040x}', exchange.address,
                     internal_id=i, internal_exchange_id=1, fee=0, kind=TradingPairKind.cctp_bridge, other_data={'bridge_protocol': 'cctp'}))
    pu = create_pair_universe_from_code(ChainId.arbitrum, pairs)
    candles = generate_fixed_price_candles(TimeBucket.d1, START, END, {p: 1.0 for p in pairs})
    data = Universe(time_bucket=TimeBucket.d1, chains={ChainId.arbitrum, ChainId.hypercore, ChainId.hyperliquid, ChainId.base},
                    exchanges={exchange}, pairs=pu, candles=GroupedCandleUniverse(candles), liquidity=None)
    result = TradingStrategyUniverse(data_universe=data, reserve_assets=[arb], primary_chain=ChainId.arbitrum)
    result.data_universe.pairs.exchange_universe = data.exchange_universe
    return result


def _open_account(universe: TradingStrategyUniverse, cash: Decimal = Decimal(1000)) -> tuple[State, BacktestExecution, BacktestRoutingIgnoredModel, BacktestRoutingState]:
    """Create a state and simulated wallet that hold the same reserve cash."""
    reserve = universe.get_reserve_asset()
    state = State()
    state.portfolio.initialise_reserves(reserve, reserve_token_price=1.0)
    state.portfolio.get_default_reserve_position().quantity = cash
    wallet = SimulatedWallet()
    wallet.set_balance(reserve, cash)
    return state, BacktestExecution(wallet), BacktestRoutingIgnoredModel(reserve.address), BacktestRoutingState(universe.data_universe.pairs, wallet)


def _decide(input: StrategyInput) -> list[TradeExecution]:
    """Open native holdings, then rotate through normal allocation and yield release.

    :param input:
        Engine-provided universe, portfolio and decision timestamp.
    :return:
        Scheduled directional and cash-venue trades, or no work between decisions.
    """
    pairs = {p.base.token_symbol: p for p in input.strategy_universe.iterate_pairs() if p.is_vault()}
    pm = input.get_position_manager()
    if input.timestamp == START:
        return pm.open_spot(pairs['native'], 600) + pm.open_spot(pairs['cash'], 300)
    if input.timestamp != datetime.datetime(2025, 5, 5):
        return []
    alpha = AlphaModel(input.timestamp)
    alpha.set_signal(pairs['hub'], 4)
    alpha.set_signal(pairs['satellite'], 5)
    alpha.select_top_signals(2)
    alpha.assign_weights(method=weight_passthrouh)
    alpha.normalise_weights(max_weight=1.0)
    alpha.update_old_weights(input.state.portfolio, portfolio_pairs=[pairs[k] for k in ('native', 'hub', 'satellite')], ignore_credit=False)
    alpha.calculate_target_positions(pm, investable_equity=900)
    trades = alpha.generate_rebalance_trades_and_triggers(pm, min_trade_threshold=0.01,
        individual_rebalance_min_threshold=0.01, sell_rebalance_min_threshold=0.01,
        execution_context=input.execution_context)
    # YieldRuleset requires a positive buffer; a negligible value isolates cash topology.
    manager = YieldManager(pm, YieldRuleset(position_allocation=0.90, buffer_pct=1e-12,
        cash_change_tolerance_usd=0.01, weights=[YieldWeightingRule(pairs['cash'], 1.0)]))
    released = manager.calculate_yield_management_safe(YieldDecisionInput(
        execution_mode=input.execution_context.mode, cycle=input.cycle, timestamp=input.timestamp,
        total_equity=input.state.portfolio.get_net_asset_value(), pending_redemptions=0, directional_trades=trades))
    assert sum(float(t.planned_reserve) for t in released.trades) == pytest.approx(300)
    return trades + released.trades


def _indicators(
    parameters: StrategyParameters,
    indicators: IndicatorSet,
    strategy_universe: TradingStrategyUniverse,
    execution_context: ExecutionContext,
) -> None:
    """Provide the required callback; the fixed schedule does not use its inputs."""


def test_native_exit_funds_hub_and_satellite(monkeypatch: pytest.MonkeyPatch) -> None:
    """Reproduce the omitted native sale through the real runner and reconcile the wallet.

    1. Build an entirely local universe and execute the initial native allocation.
    2. Run the mixed native exit, cash release and destination purchases.
    3. Verify bridge ordering, target holdings and whole-wallet equity.
    """
    # 1. Build an entirely local universe and execute the initial native allocation.
    universe = _universe()
    routing = BacktestRoutingIgnoredModel(universe.get_reserve_asset().address)
    observed = []
    original = BacktestExecution.simulate_spot

    def observe(execution: BacktestExecution, state: State, trade: TradeExecution) -> tuple[Decimal, Decimal, bool]:
        """Observe real wallet movements while delegating all simulation logic."""
        # Observe real simulation; do not replace any funding or settlement logic.
        hub_before = execution.wallet.get_balance(universe.get_reserve_asset().address)
        hyper_address = '0xb88339cb7199b77e23db6e890353e22632ba630f'
        hyper_before = execution.wallet.get_balance(hyper_address)
        result = original(execution, state, trade)
        if trade.pair.is_hyperliquid_vault():
            observed.append((float(execution.wallet.get_balance(hyper_address) - hyper_before),
                             float(execution.wallet.get_balance(universe.get_reserve_asset().address) - hub_before)))
            assert execution.wallet.get_balance(trade.pair.quote.address) == 0
        return result

    monkeypatch.setattr(BacktestExecution, 'simulate_spot', observe)
    # 2. Run the mixed native exit, cash release and destination purchases.
    result = run_backtest_inline(start_at=START, end_at=END, client=None, decide_trades=_decide, create_indicators=_indicators,
        universe=universe, cycle_duration=CycleDuration.cycle_1d, initial_deposit=1000,
        reserve_currency=ReserveCurrency.usdc, trade_routing=TradeRouting.user_supplied_routing_model,
        routing_model=routing, three_leg_resolution=False, allow_missing_fees=True, engine_version='0.5', mode=ExecutionMode.unit_testing, parameters=StrategyParameters({'cycle_duration': CycleDuration.cycle_1d, 'initial_cash': 1000}))
    # 3. Verify bridge ordering, target holdings and whole-wallet equity.
    state = result.state
    assert len(observed) == 2
    assert observed[0] == pytest.approx((-600, 0))
    assert observed[1] == pytest.approx((600, 0))
    assert state.portfolio.get_cash() == pytest.approx(100)
    assert state.portfolio.get_net_asset_value() == pytest.approx(1000)
    holdings = {p.pair.base.token_symbol: p.get_value() for p in state.portfolio.open_positions.values() if p.pair.is_vault()}
    assert holdings == pytest.approx({'hub': 400, 'satellite': 500})
    trades = list(state.portfolio.get_all_trades())
    assert all(t.is_success() for t in trades)
    rebalance = sorted([t for t in trades if t.opened_at == datetime.datetime(2025, 5, 5)], key=lambda t: t.get_execution_sort_position())
    bridges = [t for t in rebalance if t.pair.is_cctp_bridge()]
    assert [(t.pair.get_destination_chain_id(), t.is_sell()) for t in bridges] == [(999, True), (8453, False)]
    assert [abs(float(t.planned_quantity)) for t in bridges] == pytest.approx([600, 500])


@pytest.mark.parametrize('primary', [999, 9999])
def test_native_primary_keeps_existing_planner_behaviour(primary: int) -> None:
    """Preserve Hyper AI and the synthetic historical convention.

    1. Build native partial-sale and buy requests with an empty primary reserve.
    2. Verify the bridge planner leaves standalone native funding to its existing checks.
    """
    # 1. Build native partial-sale and buy requests with an empty primary reserve.
    universe = _universe()
    native = next(p for p in universe.iterate_pairs() if p.is_hyperliquid_vault())
    reserve = AssetIdentifier(primary, native.quote.address, 'USDC', 6)
    state = State()
    state.portfolio.initialise_reserves(reserve, reserve_token_price=1.0)
    _, sell, _ = state.create_trade(START, native, Decimal(-100), None, 1.0, TradeType.rebalance, reserve, 1.0)
    _, buy, _ = state.create_trade(START, native, None, Decimal(100), 1.0, TradeType.rebalance, reserve, 1.0)
    # 2. Verify the bridge planner leaves standalone native funding to its existing checks.
    assert inject_cctp_bridge_trades(state, [sell, buy], SimpleNamespace(iterate_pairs=lambda: [native]),
                                    primary, START, reserve) == [sell, buy]


@pytest.mark.parametrize('exit_price,performance,net', [(0.8, 0.0, 480), (1.2, 0.1, 708)])
def test_reduced_native_payout_refuses_bridge_burn(exit_price: float, performance: float, net: int) -> None:
    """Never burn planned proceeds that the native withdrawal did not actually return.

    1. Execute funding and a native exit reduced by a price loss or performance fee.
    2. Request the original bridge-back and dependent Base transfer through live execution.
    3. Verify refusal before signing/broadcast and durable expired-trade state.
    """
    # 1. Execute funding and a native exit reduced by a price loss or performance fee.
    universe = _universe()
    pairs = list(universe.iterate_pairs())
    reserve = universe.get_reserve_asset()
    native = next(p for p in pairs if p.is_hyperliquid_vault())
    native.other_data.update(vault_fee_internalised=False, vault_management_fee=0.0, vault_performance_fee=performance)
    physical = next(p for p in pairs if p.base.token_symbol == 'physical')
    bridge = next(p for p in pairs if p.is_cctp_bridge() and p.get_destination_chain_id() == 999)
    base_bridge = next(p for p in pairs if p.is_cctp_bridge() and p.get_destination_chain_id() == 8453)
    state, execution, routing, routing_state = _open_account(universe)
    for pair, quantity, amount, price in [(bridge, None, Decimal(800), 1.0),
                                        (physical, None, Decimal(200), 1.0),
                                        (native, None, Decimal(600), 1.0),
                                        (native, Decimal(-600), None, exit_price)]:
        _, trade, _ = state.create_trade(START, pair, quantity, amount, price, TradeType.rebalance, reserve, 1.0)
        if pair.is_hyperliquid_vault() and trade.is_sell():
            forecast_state = State.read_json_blob(state.to_json())
            forecast = inject_cctp_bridge_trades(forecast_state, [trade], universe, 42161, START, reserve)
            back_forecast = next(t for t in forecast if t.pair.is_cctp_bridge() and t.is_sell())
            assert abs(float(back_forecast.planned_quantity)) == pytest.approx(net)
        execution.execute_trades(START, state, [trade], routing, routing_state)
    assert state.portfolio.get_bridge_position_for_chain(999).get_available_bridge_capital() == pytest.approx(net)
    assert state.portfolio.get_cash() == pytest.approx(200)
    # 2. Request the original bridge-back and dependent Base transfer through live execution.
    _, back, _ = state.create_trade(START, bridge, -Decimal(str(max(600, 600 * exit_price))), None, 1.0, TradeType.rebalance, reserve, 1.0)
    _, out, _ = state.create_trade(START, base_bridge, None, Decimal(500), 1.0, TradeType.rebalance, reserve, 1.0)
    # Mock transport and executor wiring: real State must refuse before signing or RPCs.
    executor = MagicMock(spec=EthereumExecution)
    routing_live = MagicMock()
    routing_live.check_trade_before_execution.return_value = None
    routing_live.prepare_trade_before_execution.return_value = None
    with pytest.raises(ExecutionHaltableIssue, match='insufficient source cash'):
        EthereumExecution._execute_trades_sequentially(executor, START, state, [back, out],
            routing_live, MagicMock(), check_balances=False, rebroadcast=False, triggered=False)
    # 3. Verify refusal before signing/broadcast and durable expired-trade state.
    routing_live.setup_trades.assert_not_called()
    executor._execute_trade_batch.assert_not_called()
    executor.sync_state_before_broadcast.assert_called_once()
    assert back.get_status() == out.get_status() == TradeStatus.expired
    restored = State.read_json_blob(state.to_json())
    restored.perform_integrity_check()
    assert restored.portfolio.get_net_asset_value() == pytest.approx(400 + net)


def test_repaired_purchase_does_not_stop_native_exit() -> None:
    """Plan a HyperCore exit from a position that holds a repaired purchase.

    ``repair`` marks a cancelled purchase as executed but saves no price, because
    nothing was bought. The fee estimate read that price and stopped the DeFi
    Ecosystem executor on 1 January 2027.

    1. Fund HyperEVM and buy a vault that charges a performance fee.
    2. Cancel a planned top-up with the repair used in the incident, and reload the state.
    3. Plan a partial exit and check the bridge-back against a hand-calculated net payout.
    """
    # 1. Fund HyperEVM and buy a vault that charges a performance fee.
    universe = _universe()
    pairs = list(universe.iterate_pairs())
    reserve = universe.get_reserve_asset()
    native = next(p for p in pairs if p.is_hyperliquid_vault())
    native.other_data.update(vault_fee_internalised=False, vault_management_fee=0.0, vault_performance_fee=0.1)
    bridge = next(p for p in pairs if p.is_cctp_bridge() and p.get_destination_chain_id() == 999)
    state, execution, routing, routing_state = _open_account(universe)
    for pair, amount in [(bridge, Decimal(800)), (native, Decimal(600))]:
        _, trade, _ = state.create_trade(START, pair, None, amount, 1.0, TradeType.rebalance, reserve, 1.0)
        execution.execute_trades(START, state, [trade], routing, routing_state)
    # 2. Cancel a planned top-up with the repair used in the incident, and reload the state.
    position, top_up, _ = state.create_trade(START, native, None, Decimal(100), 1.0, TradeType.rebalance, reserve, 1.0)
    repair_tx_missing(state.portfolio, top_up)
    state = State.read_json_blob(state.to_json())
    position = state.portfolio.get_position_by_id(position.position_id)
    top_up = position.trades[top_up.trade_id]
    assert top_up.get_status() == TradeStatus.repaired
    assert top_up.is_success()
    assert top_up.executed_price is None
    assert position.get_quantity() == pytest.approx(Decimal(600))
    # 3. Plan a partial exit and check the bridge-back against a hand-calculated net payout.
    # Repair uses the real clock, so the exit must follow it and not the 2025 fixture dates.
    exit_at = top_up.executed_at + datetime.timedelta(days=1)
    _, sell, _ = state.create_trade(exit_at, native, Decimal(-300), None, 1.2, TradeType.rebalance, reserve, 1.0)
    planned = inject_cctp_bridge_trades(state, [sell], universe, 42161, exit_at, reserve)
    back = next(t for t in planned if t.pair.is_cctp_bridge() and t.is_sell())
    # 300 shares * 1.20 = 360 gross, less 10% of the 60 profit over the 300 principal.
    assert float(back.planned_quantity) == pytest.approx(-354)


def test_native_legacy_ledger_diagnosis_is_atomic() -> None:
    """Reject old native holdings before constructing a fictitious satellite bridge-back.

    1. Create the old-style planned native sell without a HyperEVM accounting ledger.
    2. Verify an explicit refusal leaves all existing state untouched.
    """
    # 1. Create the old-style planned native sell without a HyperEVM accounting ledger.
    universe = _universe()
    native = next(p for p in universe.iterate_pairs() if p.is_hyperliquid_vault())
    reserve = universe.get_reserve_asset()
    state = State()
    state.portfolio.initialise_reserves(reserve, reserve_token_price=1.0)
    _, trade, _ = state.create_trade(START, native, Decimal(-600), None, 1.0, TradeType.rebalance, reserve, 1.0)
    before = state.to_json()
    # 2. Verify an explicit refusal leaves all existing state untouched.
    with pytest.raises(NotEnoughMoney, match='no funding ledger'):
        inject_cctp_bridge_trades(state, [trade], universe, 42161, START, reserve)
    assert state.to_json() == before


@pytest.mark.parametrize('idle', [0, 40])
def test_lighter_synthetic_quote_uses_ethereum_cash(idle: int) -> None:
    """Keep Lighter's dataset quote out of the physical simulated wallet.

    1. Build a synthetic Lighter pool with Ethereum funding and optional idle collateral.
    2. Execute its funding, purchase and exit using real state and simulation.
    3. Verify Ethereum cash is debited/credited while synthetic cash stays zero.
    """
    # 1. Build a synthetic Lighter pool with Ethereum funding and optional idle collateral.
    universe = _universe()
    native = next(p for p in universe.iterate_pairs() if p.is_hyperliquid_vault())
    reserve = universe.get_reserve_asset()
    ethereum = AssetIdentifier(1, '0xa0b86991c6218b36c1d19d4a2e9eb0ce3606eb48', 'USDC', 6)
    pool = replace(native,
        base=AssetIdentifier(9998, 'lighter-pool-123', 'Lighter', 18),
        quote=AssetIdentifier(9998, '0x0000000000000000000000000000000000000998', 'USDC', 6),
        pool_address='lighter-pool-123')
    bridge = replace(next(p for p in universe.iterate_pairs() if p.is_cctp_bridge()), base=ethereum)
    state, execution, routing, routing_state = _open_account(universe, Decimal(1000 - idle))
    wallet = execution.wallet
    observation = LighterIdleCollateral(1, '0x' + '22' * 20, 123, Decimal(idle), START)
    state.portfolio.lighter_idle_collateral[observation.get_identifier()] = observation
    # 2. Execute its funding, purchase and exit using real state and simulation.
    for pair, quantity, amount in [(bridge, None, Decimal(600)), (pool, None, Decimal(100)), (pool, Decimal(-100), None)]:
        _, trade, _ = state.create_trade(START, pair, quantity, amount, 1.0, TradeType.rebalance, reserve, 1.0)
        execution.execute_trades(START, state, [trade], routing, routing_state)
        if pair is pool and trade.is_buy():
            assert wallet.get_balance(ethereum.address) == pytest.approx(500 + idle)
    # 3. Verify Ethereum cash is debited/credited while synthetic cash stays zero.
    assert wallet.get_balance(pool.quote.address) == 0
    assert wallet.get_balance(ethereum.address) == pytest.approx(600 + idle)
    assert state.portfolio.get_net_asset_value() == pytest.approx(1000)


@pytest.mark.parametrize('satellite', [False, True])
def test_sequential_buy_snaps_dust_before_refusing_unfunded_buy(satellite: bool) -> None:
    """Reuse State's dust tolerance while refusing a genuinely unfunded next trade.

    1. Hold $200 on the hub and plan $100 of HyperEVM funding.
    2. Bridge first, buy on either chain with dust, then attempt an unfunded buy.
    3. Verify the buy settles at $100 and only the unfunded work expires.
    """
    # 1. Hold $200 on the hub and plan $100 of HyperEVM funding.
    universe = _universe()
    reserve = universe.get_reserve_asset()
    bridge = next(p for p in universe.iterate_pairs() if p.is_cctp_bridge() and p.get_destination_chain_id() == 999)
    pair = next(p for p in universe.iterate_pairs() if p.base.token_symbol == ('physical' if satellite else 'hub'))
    unfunded_pair = next(p for p in universe.iterate_pairs() if p.base.token_symbol == ('native' if satellite else 'cash'))
    state = State()
    state.portfolio.initialise_reserves(reserve, reserve_token_price=1.0)
    state.portfolio.get_default_reserve_position().quantity = Decimal(200)
    _, funding, _ = state.create_trade(START, bridge, None, Decimal(100), 1.0, TradeType.rebalance, reserve, 1.0)
    # 2. Bridge first, buy on either chain with dust, then attempt an unfunded buy.
    _, buy, _ = state.create_trade(START, pair, None, Decimal('100.0000001234'), 1.0, TradeType.rebalance, reserve, 1.0)
    _, unfunded, _ = state.create_trade(START, unfunded_pair, None, Decimal(1), 1.0, TradeType.rebalance, reserve, 1.0)
    batch = [funding, buy, unfunded]
    assert batch == sorted(batch, key=lambda trade: trade.get_execution_sort_position())
    # Mock transport and executor wiring to exercise real State allocation without RPCs.
    routing = MagicMock()
    routing.check_trade_before_execution.return_value = None
    routing.prepare_trade_before_execution.return_value = None
    routing.setup_trades.side_effect = lambda **kwargs: state.mark_broadcasted(START, kwargs['trades'][0])
    executor = MagicMock(spec=EthereumExecution)
    executor.max_slippage = None

    def settle(routing_model: object, settled_state: State, trades: list[TradeExecution], rebroadcast: bool) -> None:
        """Record the mocked receipt; routing_model and rebroadcast are unused wiring."""
        trade = trades[0]
        settled_state.mark_trade_success(START, trade, executed_price=1.0, executed_amount=trade.planned_quantity,
            executed_reserve=trade.planned_reserve, lp_fees=0.0, native_token_price=1.0)

    executor._execute_trade_batch.side_effect = settle
    with pytest.raises(ExecutionHaltableIssue, match='insufficient source cash'):
        EthereumExecution._execute_trades_sequentially(executor, START, state, batch,
            routing, MagicMock(), check_balances=False, rebroadcast=False, triggered=False)

    # 3. Verify the buy settles at $100 and only the unfunded work expires.
    assert funding.is_success() and buy.is_success()
    assert buy.executed_reserve == pytest.approx(100)
    assert unfunded.get_status() == TradeStatus.expired
    assert unfunded.started_at is None
    assert [call.kwargs['trades'][0].trade_id for call in routing.setup_trades.call_args_list] == [funding.trade_id, buy.trade_id]
    assert executor._execute_trade_batch.call_count == 2
    executor.sync_state_before_broadcast.assert_called()
    assert state.portfolio.get_net_asset_value() == pytest.approx(200)
    state.perform_integrity_check()


def test_manual_lighter_buy_reserves_idle_before_cash_check() -> None:
    """A manual pool buy includes idle collateral before checking satellite cash.

    1. Fund an Ethereum satellite with $4 and record $1 idle in Lighter.
    2. Execute a $5 manual buy without calling the CCTP planner first.
    3. Verify the real State consumes $1 idle and $4 Safe cash exactly once.
    """
    # 1. Fund an Ethereum satellite with $4 and record $1 idle in Lighter.
    universe = _universe()
    reserve = universe.get_reserve_asset()
    ethereum = AssetIdentifier(1, '0xa0b86991c6218b36c1d19d4a2e9eb0ce3606eb48', 'USDC', 6)
    pool = create_lighter_pool_pair(123, internal_id=10, internal_exchange_id=1, name='Lighter')
    bridge = replace(next(p for p in universe.iterate_pairs() if p.is_cctp_bridge()), base=ethereum)
    state = State()
    state.portfolio.initialise_reserves(reserve, reserve_token_price=1.0)
    state.portfolio.get_default_reserve_position().quantity = Decimal(4)
    _, funding, _ = state.create_trade(START, bridge, None, Decimal(4), 1.0, TradeType.rebalance, reserve, 1.0)
    state.start_execution(START, funding)
    state.mark_broadcasted(START, funding)
    state.mark_trade_success(START, funding, executed_price=1.0, executed_amount=Decimal(4),
        executed_reserve=Decimal(4), lp_fees=0.0, native_token_price=1.0)
    observation = LighterIdleCollateral(1, '0x' + '22' * 20, 123, Decimal(1), START)
    state.portfolio.lighter_idle_collateral[observation.get_identifier()] = observation
    _, buy, _ = state.create_trade(START, pool, None, Decimal(5), 1.0, TradeType.rebalance, reserve, 1.0)
    assert 'lighter_idle_allocated' not in buy.other_data

    # 2. Execute a $5 manual buy without calling the CCTP planner first.
    # Mock transport and executor wiring while real State consumes both funding sources.
    routing = MagicMock()
    routing.check_trade_before_execution.return_value = None
    routing.prepare_trade_before_execution.return_value = None
    routing.setup_trades.side_effect = lambda **kwargs: state.mark_broadcasted(START, buy)

    def settle(web3: object, settled_state: State, trade: TradeExecution, receipts: dict) -> None:
        """Record the mocked payout with real accounting; web3/receipts are unused."""
        settled_state.mark_trade_success(START, trade, executed_price=1.0, executed_amount=Decimal(5),
            executed_reserve=Decimal(5), lp_fees=0.0, native_token_price=1.0)

    routing.settle_trade.side_effect = settle
    executor = MagicMock(spec=EthereumExecution)
    executor.max_slippage = None
    EthereumExecution._execute_trades_sequentially(executor, START, state, [buy],
        routing, MagicMock(), check_balances=False, rebroadcast=False, triggered=False)

    # 3. Verify the real State consumes $1 idle and $4 Safe cash exactly once.
    assert buy.is_success()
    assert Decimal(buy.other_data['lighter_idle_allocated']) == 1
    assert buy.bridge_currency_allocated == 4
    assert observation.amount == 0
    assert state.portfolio.get_bridge_position_for_chain(1).get_available_bridge_capital() == 0
    assert state.portfolio.get_net_asset_value() == pytest.approx(5)
    routing.setup_trades.assert_called_once()
    state.perform_integrity_check()


def test_internal_transfer_in_bridge_batch_uses_account_cash() -> None:
    """An exchange-account transfer must not borrow or require the hub's Safe cash.

    1. Allocate all capital to an exchange master account and plan an internal transfer.
    2. Execute it ahead of an underfunded bridge through the real sequential executor.
    3. Verify the internal transfer succeeds and only the bridge is refused.
    """
    # 1. Allocate all capital to an exchange master account and plan an internal transfer.
    universe = _universe()
    reserve = universe.get_reserve_asset()
    state = State()
    state.portfolio.initialise_reserves(reserve, reserve_token_price=1.0)
    state.portfolio.get_default_reserve_position().quantity = Decimal(200)
    master_pair, sub_pair = create_lighter_exchange_account_pairs(reserve, 700, {123: 'sub'})
    for pair, amount in [(master_pair, Decimal(200)), (sub_pair, Decimal(0))]:
        open_exchange_account_position(state, START, pair, reserve, amount)
    master, sub = state.portfolio.open_positions.values()
    transfer = create_exchange_account_funding(state=state, source_position=master,
        destination_position=sub, strategy_cycle_at=START, reserve_currency=reserve,
        amount=Decimal(100), notes='Test account-funded transfer')
    bridge = next(p for p in universe.iterate_pairs() if p.is_cctp_bridge())
    _, out, _ = state.create_trade(START, bridge, None, Decimal(1), 1.0, TradeType.rebalance, reserve, 1.0)
    # 2. Execute it ahead of an underfunded bridge through the real sequential executor.
    # Mock protocol transport; real account completion and State keep custody accounting.
    routing = MagicMock()
    routing.check_trade_before_execution.return_value = None
    routing.prepare_trade_before_execution.return_value = None
    routing.setup_trades.side_effect = lambda **kwargs: state.mark_broadcasted(START, transfer)

    def settle(web3: object, settled_state: State, trade: TradeExecution, receipts: dict) -> None:
        """Complete the mocked receipt through real accounting; web3/receipts are unused."""
        complete_exchange_account_funding(state=settled_state, trade=trade,
            executed_amount=Decimal(100), fee=Decimal(0), executed_at=START)

    routing.settle_trade.side_effect = settle
    executor = MagicMock(spec=EthereumExecution)
    executor.max_slippage = None
    with pytest.raises(ExecutionHaltableIssue, match='insufficient source cash'):
        EthereumExecution._execute_trades_sequentially(executor, START, state, [transfer, out],
            routing, MagicMock(), check_balances=False, rebroadcast=False, triggered=False)
    # 3. Verify the internal transfer succeeds and only the bridge is refused.
    assert transfer.is_success()
    assert out.get_status() == TradeStatus.expired
    assert state.portfolio.get_cash() == 0
    assert (master.get_quantity(), sub.get_quantity()) == pytest.approx((Decimal(100), Decimal(100)))
    routing.setup_trades.assert_called_once()
    state.perform_integrity_check()


@pytest.mark.parametrize('payout', ['118.021296', '110', '20'])
def test_live_full_close_bridges_back_what_arrived(payout: str) -> None:
    """Forecast a live HyperCore full close after its remainder and fee, then bridge what arrived.

    On 1 January 2027 trade #145 of the DeFi Ecosystem vault sold 97.648980
    shares marked at 127.338589 USDC. 118.021296 USDC arrived, but the close
    was forecast at a share price of 1.00, so 20.372316 USDC stayed on HyperEVM.

    1. Hold the same shares and mark, and close them with the live 1.00 quote.
    2. Plan the bridge-back with a later 20 USDC purchase on HyperEVM, and check the forecast against the payout that arrived.
    3. Settle the sale at the real payout, or at a lower one, and execute the rest.
    4. Check that the purchase was funded and the rest, if any, was bridged back.
    5. Check that an uncovered HyperEVM purchase is refused, so that it cannot fall back to the Arbitrum reserve.

    The router is mocked because settlement needs HyperCore; it only reports the payout.
    """
    # 1. Hold the same shares and mark, and close them with the live 1.00 quote.
    universe = _universe()
    reserve = universe.get_reserve_asset()
    pairs = list(universe.iterate_pairs())
    bridge = next(p for p in pairs if p.is_cctp_bridge() and p.get_destination_chain_id() == 999)
    native = next(p for p in pairs if p.is_hyperliquid_vault())
    native.other_data.update(vault_fee_internalised=False, vault_management_fee=0.0, vault_performance_fee=0.1)
    shares, mark = Decimal('97.648980'), 127.338589
    state, execution, routing, routing_state = _open_account(universe)
    for pair in (bridge, native):
        _, trade, _ = state.create_trade(START, pair, None, shares, 1.0, TradeType.rebalance, reserve, 1.0)
        execution.execute_trades(START, state, [trade], routing, routing_state)
    position = state.portfolio.get_position_by_trading_pair(native)
    position.last_token_price = mark / float(shares)
    pricing = MagicMock()
    pricing.get_sell_price.return_value = TradePricing(1.0, 1.0, [0.0], [0.0], side=False)
    pricing.calculate_trade_adjusted_slippage_tolerance.return_value = 0.01
    sell, = PositionManager(START, universe, state, pricing).close_position(position)
    # 2. Plan the bridge-back with a later 20 USDC purchase on HyperEVM, and check the forecast against the payout that arrived.
    physical = next(p for p in pairs if p.base.token_symbol == 'physical')
    _, buy, _ = state.create_trade(START, physical, None, Decimal(20), 1.0, TradeType.rebalance, reserve, 1.0)
    trades = inject_cctp_bridge_trades(state, [sell, buy], universe, 42161, START, reserve, forecast_hypercore_remainder=True)
    trades.sort(key=lambda t: t.get_execution_sort_position())
    back = trades[1]
    assert trades == [sell, back, buy]
    forecast = abs(float(back.planned_quantity)) + 20
    assert forecast == pytest.approx(118.021296, abs=0.01)
    assert forecast < 118.021296
    # 3. Settle the sale at the real payout, or at a lower one, and execute the rest.
    live_routing = MagicMock()
    live_routing.check_trade_before_execution.return_value = None
    live_routing.prepare_trade_before_execution.return_value = None
    executor = MagicMock(spec=EthereumExecution, max_slippage=None)

    def settle(routing_model: MagicMock, state: State, batch: list[TradeExecution], rebroadcast: bool) -> None:
        """Mark a trade successful with the cash that it really moved."""
        trade, = batch
        received = Decimal(payout) if trade is sell else trade.planned_reserve
        state.mark_broadcasted(START, trade)
        state.mark_trade_success(START, trade, executed_price=float(received / abs(trade.planned_quantity)),
            executed_amount=trade.planned_quantity, executed_reserve=received, lp_fees=0.0, native_token_price=1.0)

    executor._execute_trade_batch.side_effect = settle
    EthereumExecution._execute_trades_sequentially(executor, START, state, trades,
        live_routing, MagicMock(), check_balances=False, rebroadcast=False, triggered=False)
    # 4. Check that the purchase was funded and the rest, if any, was bridged back.
    bridged = min(forecast, float(payout)) - 20
    assert sell.is_success() and buy.is_success()
    assert back.get_status() == (TradeStatus.success if bridged else TradeStatus.expired)
    assert float(back.executed_reserve or 0) == pytest.approx(bridged, abs=0.0001)
    assert state.portfolio.get_cash() == pytest.approx(1000 - float(shares) + bridged, abs=0.0001)
    restored = State.read_json_blob(state.to_json())
    restored.perform_integrity_check()
    assert restored.portfolio.get_position_by_trading_pair(physical).get_quantity() == pytest.approx(Decimal(20))
    # 5. Check that an uncovered HyperEVM purchase is refused, so that it cannot fall back to the Arbitrum reserve.
    # A close that routing will refuse for lack of vault liquidity is forecast to pay nothing.
    sell.other_data["hypercore_first_stage_conservative_reserve_usd"] = "6.5"
    assert _estimate_hypercore_close_share(sell, Decimal(100)) == pytest.approx(Decimal("0.0649"))
    sell.other_data["hypercore_max_redemption_usd"] = "8.0"
    assert _estimate_hypercore_close_share(sell, Decimal(100)) == 0
    with pytest.raises(NotEnoughMoney, match='Later purchases on chain 999'):
        reduce_bridge_back_to_settled_cash(trades, 1, Decimal(0))


def test_factory_native_fee_metadata_keeps_gross_forecast() -> None:
    """Live factory pairs with only a fee rate must not enter the historical fee model.

    1. Fund and buy a real factory-created native pair with partial fee metadata.
    2. Plan a native exit through a declared HyperEVM route.
    3. Verify a gross forecast and unchanged settled cash, without a fee-mode assertion.
    """
    # 1. Fund and buy a real factory-created native pair with partial fee metadata.
    universe = _universe()
    reserve = universe.get_reserve_asset()
    bridge = next(p for p in universe.iterate_pairs() if p.is_cctp_bridge() and p.get_destination_chain_id() == 999)
    native = create_hypercore_vault_pair(quote=bridge.base, vault_address='0x' + '11' * 20,
        internal_id=10, performance_fee=0.1)
    state = State()
    state.portfolio.initialise_reserves(reserve, reserve_token_price=1.0)
    state.portfolio.get_default_reserve_position().quantity = Decimal(1000)
    # Establish confirmed live-style ledger entries through State lifecycle calls.
    # This live factory descriptor intentionally lacks historical backtest fee metadata.
    for pair in (bridge, native):
        _, trade, _ = state.create_trade(START, pair, None, Decimal(600), 1.0, TradeType.rebalance, reserve, 1.0)
        state.start_execution(START, trade)
        state.mark_broadcasted(START, trade)
        state.mark_trade_success(START, trade, executed_price=1.0, executed_amount=Decimal(600),
            executed_reserve=Decimal(600), lp_fees=0.0, native_token_price=1.0)
    # 2. Plan a native exit through a declared HyperEVM route.
    _, sell, _ = state.create_trade(START, native, Decimal(-100), None, 1.0, TradeType.rebalance, reserve, 1.0)
    planned = inject_cctp_bridge_trades(state, [sell], SimpleNamespace(iterate_pairs=lambda: [native, bridge]),
        42161, START, reserve)
    # 3. Verify a gross forecast and unchanged settled cash, without a fee-mode assertion.
    back = next(t for t in planned if t.pair.is_cctp_bridge())
    assert back.planned_quantity == pytest.approx(Decimal(-100))
    assert state.portfolio.get_cash() == pytest.approx(400)
    assert state.portfolio.get_bridge_position_for_chain(999).get_available_bridge_capital() == 0
