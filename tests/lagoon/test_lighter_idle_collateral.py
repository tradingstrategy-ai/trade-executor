"""Idle Lighter USDC belongs to investor NAV before a pool position exists."""

import datetime
import json
import logging
from collections.abc import Callable
from contextlib import ExitStack
from decimal import Decimal
from pathlib import Path
from unittest import mock
from types import SimpleNamespace

import pytest
from click.testing import Result
from eth_defi.lighter.execution import LighterOperationStage, prepare_pool_deposit, fetch_execution_account
from eth_defi.token import USDC_NATIVE_TOKEN
from eth_defi.vault.deposit_redeem import VaultRequestInvariantViolation
from typer.testing import CliRunner

import tradeexecutor.cli.commands.correct_accounts as correct_accounts_module
import tradeexecutor.ethereum.vault.settlement_retry as settlement_retry_module
from tradeexecutor.cli.account_check import check_pool_accounts
from tradeexecutor.cli.main import app
from tradeexecutor.ethereum.lighter.idle_collateral import refresh_lighter_idle_collateral
from tradeexecutor.ethereum.execution import EthereumExecution
from tradeexecutor.ethereum.lighter.lighter_pool import create_lighter_pool_pair
from tradeexecutor.ethereum.lighter.lighter_pool_routing import (
    LighterPoolContext,
    LighterPoolPhase,
    LighterPoolRouting,
    recover_refused_lighter_pool_mints,
    resolve_refused_lighter_pool_mint,
)
from tradeexecutor.ethereum.lagoon.vault import LagoonVaultSyncModel
from tradeexecutor.ethereum.vault.settlement_retry import check_and_resolve_vault_settlements
from tradeexecutor.exchange_account.lighter_operator import LighterOperatorRecord
from tradeexecutor.state.identifier import AssetIdentifier, TradingPairIdentifier, TradingPairKind
from tradeexecutor.state.lighter import LighterIdleCollateral
from tradeexecutor.state.repair import RepairAborted, repair_trade, repair_trades
from tradeexecutor.state.state import State, UncleanState
from tradeexecutor.state.trade import TradeExecution, TradeStatus, TradeType
from tradeexecutor.statistics.core import calculate_statistics
from tradeexecutor.strategy.execution_context import ExecutionMode
from tradeexecutor.strategy.runner import StrategyRunner
from tradeexecutor.testing.lighter_core import FakeLighterAccount, FakeLighterCore, FakeLighterHolding, FakeLighterPool


def test_pending_lighter_batch_expires_unfunded_pool_buys() -> None:
    """A delayed mint must not crash or fund later pool orders on the same account.

    1. Plan three buys against the dedicated account, including a fresh pool.
    2. Delay the first buy and run the normal sequential execution loop.
    3. Verify later orders expire without allocation and trigger checks defer.

    Routing is replaced at the submission boundary to leave a real pending
    trade without EVM or sequencer traffic; allocation and batching stay real.
    """
    # 1. Plan three buys against the dedicated account, including a fresh pool.
    safe = "0x" + "22" * 20
    ts = datetime.datetime(2026, 11, 4)
    state = State()
    reserve = AssetIdentifier(1, USDC_NATIVE_TOKEN[1], "USDC", 6)
    state.portfolio.initialise_reserves(reserve, reserve_token_price=1.0)
    state.portfolio.adjust_reserves(reserve, Decimal(10), "Safe funding")
    observation = LighterIdleCollateral(1, safe, 127, Decimal(1), ts)
    state.portfolio.lighter_idle_collateral[observation.get_identifier()] = observation
    pair = create_lighter_pool_pair(99, internal_id=1, internal_exchange_id=1)
    other_pair = create_lighter_pool_pair(100, internal_id=2, internal_exchange_id=1)
    trades = [state.create_trade(ts, target, Decimal(1), None, 1.0, TradeType.rebalance, reserve, 1.0)[1] for target in (pair, pair, other_pair)]
    state.portfolio.plan_lighter_idle_funding(trades)

    # 2. Delay the first buy and run the normal sequential execution loop.
    executor = mock.MagicMock(spec=EthereumExecution)
    executor.max_slippage = None
    routing = mock.Mock()
    routing.check_trade_before_execution.return_value = None
    routing.prepare_trade_before_execution.return_value = None

    def submit_pending(**kwargs) -> None:
        trade = kwargs["trades"][0]
        state.mark_broadcasted(ts, trade)
        state.mark_vault_settlement_pending(ts, trade, {})
        observation.valid = False

    routing.setup_trades.side_effect = submit_pending
    EthereumExecution._execute_trades_sequentially(executor, ts, state, trades, routing, mock.Mock(), False, False, False)

    # 3. Verify later orders expire without allocation and trigger checks defer.
    assert trades[0].is_vault_settlement_in_flight()
    assert all(t.get_status() == TradeStatus.expired for t in trades[1:])
    assert all(t.reserve_currency_allocated is None for t in trades[1:])
    assert trades[2].position_id in state.portfolio.expired_positions
    assert state.portfolio.get_cash() == pytest.approx(10)
    routing.setup_trades.assert_called_once()
    assert StrategyRunner.check_position_triggers(SimpleNamespace(), ts, state, None, None, None) == []


@pytest.mark.parametrize("budget", [Decimal(5.1234567), Decimal("5.1234567")])
def test_lighter_fractional_budget_and_sell_batch(budget: Decimal) -> None:
    """Fractional budgets must fit USDC units and never double-allocate swept idle cash.

    1. Round a strategy budget and allocate its idle and Safe contributions.
    2. Check a sell/buy batch does not promise idle cash that the sell sweeps.
    3. Credit the raw deposit and mint within the available account balance.

    Only the sequencer is simulated; the deposit is credited directly so this
    unit regression isolates token rounding from the guarded fork coverage.
    """
    # 1. Round a strategy budget and allocate its idle and Safe contributions.
    safe = "0x" + "22" * 20
    ts = datetime.datetime(2026, 11, 4)
    state = State()
    reserve = AssetIdentifier(1, USDC_NATIVE_TOKEN[1], "USDC", 6)
    state.portfolio.initialise_reserves(reserve, reserve_token_price=1.0)
    state.portfolio.adjust_reserves(reserve, Decimal(10), "Safe funding")
    observation = LighterIdleCollateral(1, safe, 127, Decimal(1), ts)
    state.portfolio.lighter_idle_collateral[observation.get_identifier()] = observation
    pair = create_lighter_pool_pair(99, internal_id=1, internal_exchange_id=1)
    position, trade, _ = state.create_trade(ts, pair, None, budget, 1.0, TradeType.rebalance, reserve, 1.0)
    state.portfolio.plan_lighter_idle_funding([trade])
    assert trade.planned_reserve == Decimal("5.123456")
    assert state.portfolio.get_lighter_buy_funding(trade) == Decimal("4.123456")

    # 2. Check a sell/buy batch does not promise idle cash that the sell sweeps.
    batch = State.from_json(state.to_json())
    batch_buy = batch.portfolio.get_trade_by_id(trade.trade_id)
    _, sell, _ = batch.create_trade(ts, pair, -Decimal(1), None, 1.0, TradeType.rebalance, reserve, 1.0)
    batch.portfolio.plan_lighter_idle_funding([sell, batch_buy])
    assert batch_buy.other_data["lighter_idle_allocated"] == "0"
    assert batch.portfolio.get_lighter_buy_funding(batch_buy) == Decimal("5.123456")

    # 3. Credit the raw deposit and mint within the available account balance.
    state.start_execution(ts, trade)
    state.mark_broadcasted(ts, trade)
    state.mark_vault_settlement_pending(ts, trade, {})
    core = FakeLighterCore(None, master_index=127)
    core.owner = safe
    core.accounts[127] = FakeLighterAccount(index=127, role="master", collateral=Decimal("5.123456"))
    core.add_pool(FakeLighterPool(index=99, equity=Decimal(100), total_shares=100, operator_shares=90))
    session = core.create_api_session()
    operator = LighterOperatorRecord(vault_address=safe, safe_address=safe, module_address=safe, account_index=127, api_key_index=4, api_private_key="0x00")
    router = LighterPoolRouting(session=session, poll_interval=0.0)
    ctx = LighterPoolContext(None, None, safe, None, None, session, operator)
    data = {"phase": LighterPoolPhase.collateral_credited.value, "pool_index": 99, "account_index": 127, "safe_address": safe, "shares_before": "0", "collateral_before": "1", "deposit_usdc": "4.123456", "operations": {}}
    trade.other_data["lighter_pool"] = data
    with ExitStack() as patches:
        for target, replacement in core.get_pool_patches():
            patches.enter_context(mock.patch(target, new=replacement))
        router._advance_buy(state, trade, ctx, data, core.create_pool_signer(operator))
        router.finalise_trade(state, trade)
    assert trade.is_success()
    assert trade.executed_reserve <= trade.planned_reserve
    assert position.get_unrealised_profit_usd() == pytest.approx(0)
    assert state.portfolio.get_net_asset_value() == pytest.approx(11)


def test_lighter_idle_only_buy_does_not_sign_safe_transactions(monkeypatch: pytest.MonkeyPatch) -> None:
    """An idle-funded buy must not consume Safe nonces for discarded transactions.

    1. Allocate an investment entirely from saved Lighter collateral.
    2. Complete the pool purchase through the fake sequencer without EVM calls.
    3. Check acquisition cost, NAV and the untouched transaction builder.

    The fake supplies the sequencer; a mocked token conversion avoids an RPC
    lookup for a zero deposit. The transaction builder must remain unused.
    """
    # 1. Allocate an investment entirely from saved Lighter collateral.
    safe = "0x" + "22" * 20
    ts = datetime.datetime(2026, 11, 4)
    state = State()
    reserve = AssetIdentifier(1, USDC_NATIVE_TOKEN[1], "USDC", 6)
    state.portfolio.initialise_reserves(reserve, reserve_token_price=1.0)
    observation = LighterIdleCollateral(1, safe, 127, Decimal(1), ts)
    state.portfolio.lighter_idle_collateral[observation.get_identifier()] = observation
    pair = create_lighter_pool_pair(99, internal_id=1, internal_exchange_id=1)
    position, trade, _ = state.create_trade(ts, pair, Decimal(1), None, 1.0, TradeType.rebalance, reserve, 1.0)
    state.start_execution(ts, trade)

    # 2. Complete the pool purchase through the fake sequencer without EVM calls.
    core = FakeLighterCore(None, master_index=127)
    core.owner = safe
    core.accounts[127] = FakeLighterAccount(index=127, role="master", collateral=Decimal(1))
    # Small shares, so that the budget still buys some after the deposit tolerance.
    core.add_pool(FakeLighterPool(index=99, equity=Decimal(100), total_shares=100_000, operator_shares=90_000))
    session = core.create_api_session()
    operator = LighterOperatorRecord(vault_address=safe, safe_address=safe, module_address=safe, account_index=127, api_key_index=4, api_private_key="0x00")
    builder = mock.Mock()
    usdc = SimpleNamespace(convert_to_raw=mock.Mock(return_value=0), convert_to_decimals=reserve.convert_to_decimal)
    router = LighterPoolRouting(session=session, poll_interval=0.0)
    monkeypatch.setattr(router, "create_context", lambda tx_builder: LighterPoolContext(None, builder, safe, usdc, None, session, operator))
    with ExitStack() as patches:
        for target, replacement in core.get_pool_patches():
            patches.enter_context(mock.patch(target, new=replacement))
        assert router.advance_trade(state, trade, builder)
        router.finalise_trade(state, trade)

    # 3. Check acquisition cost, NAV and the untouched transaction builder.
    usdc.convert_to_raw.assert_called_once_with(Decimal(0))
    assert builder.mock_calls == []
    assert not trade.blockchain_transactions
    assert trade.executed_reserve == Decimal("0.995")
    assert state.portfolio.get_lighter_idle_collateral_value() == pytest.approx(0.005)
    assert position.get_unrealised_profit_usd() == pytest.approx(0)
    assert state.portfolio.get_net_asset_value() == pytest.approx(1)


@pytest.mark.parametrize("refresh_error", [TimeoutError, VaultRequestInvariantViolation])
def test_lighter_bootstrap_nav_and_pool_cost(monkeypatch: pytest.MonkeyPatch, refresh_error: type[Exception]) -> None:
    """Import idle cash once and include it in acquisition cost without spending it twice.

    1. Observe one activation USDC alongside the remaining bootstrap Safe cash.
    2. Round-trip state and reserve a five-USDC buy funded partly by idle cash.
    3. Submit a mint with the fake venue, then resume an unbooked submission.
    4. Recover a failed post-completion read from its durable successful trade.
    5. Recover an exit which swept idle cash without booking it as pool profit.

    The fake replaces only the sequencer. This unit test credits the deposit
    directly; guarded EVM deposits are exercised by the dual-fork tests.
    """
    # 1. Observe one activation USDC alongside the remaining bootstrap Safe cash.
    safe = "0x" + "22" * 20
    core = FakeLighterCore(None, master_index=127)
    core.owner = safe
    core.accounts[127] = FakeLighterAccount(index=127, role="master", collateral=Decimal(1))
    core.add_pool(FakeLighterPool(index=99, equity=Decimal(100), total_shares=100, operator_shares=90))
    session = core.create_api_session()
    state = State()
    reserve = AssetIdentifier(1, USDC_NATIVE_TOKEN[1], "USDC", 6)
    state.portfolio.initialise_reserves(reserve, reserve_token_price=1.0)
    state.portfolio.adjust_reserves(reserve, Decimal("18.99"), "Bootstrap net of bridge fee")
    refresh_lighter_idle_collateral(state, session, 127, safe)
    refresh_lighter_idle_collateral(state, session, 127, safe)
    assert state.portfolio.get_net_asset_value() == pytest.approx(19.99)
    assert state.portfolio.get_cash() == pytest.approx(18.99)
    assert state.portfolio.calculate_total_equity_chain()[1] == pytest.approx(19.99)

    # 2. Round-trip state and reserve a five-USDC buy funded partly by idle cash.
    state = State.from_json(state.to_json())
    observation = next(iter(state.portfolio.lighter_idle_collateral.values()))
    assert observation.amount == Decimal(1) and observation.observed_at.tzinfo is None
    legacy = json.loads(state.to_json())
    legacy["portfolio"].pop("lighter_idle_collateral")
    assert State.from_json(json.dumps(legacy)).portfolio.lighter_idle_collateral == {}
    pair = create_lighter_pool_pair(99, internal_id=1, internal_exchange_id=1)
    ts = datetime.datetime(2026, 11, 4)
    position, trade, _ = state.create_trade(ts, pair, Decimal(5), None, 1.0, TradeType.rebalance, reserve, 1.0)
    state.start_execution(ts, trade)
    assert trade.reserve_currency_allocated == Decimal(4)
    assert observation.amount == 0
    state.mark_broadcasted(ts, trade)
    state.mark_vault_settlement_pending(ts, trade, {})
    assert state.portfolio.get_net_asset_value() == pytest.approx(19.99)

    # 3. Submit a mint with the fake venue, then resume an unbooked submission.
    operator = LighterOperatorRecord(vault_address=safe, safe_address=safe, module_address=safe, account_index=127, api_key_index=4, api_private_key="0x00")
    router = LighterPoolRouting(session=session, poll_interval=0.0)
    ctx = LighterPoolContext(None, None, safe, None, None, session, operator)
    signer = core.create_pool_signer(operator)
    core.accounts[127].collateral += Decimal(4)
    data = {"operations": {}}
    with ExitStack() as patches:
        for target, replacement in core.get_pool_patches():
            patches.enter_context(mock.patch(target, new=replacement))
        operation = router._run_operation(ctx, data, "mint", signer, lambda executor: prepare_pool_deposit(executor, 99, Decimal(5)))
        saved = json.loads(data["operations"]["mint"])
        saved["stage"] = LighterOperationStage.unknown.value
        data["operations"]["mint"] = json.dumps(saved)
        resumed = router._run_operation(ctx, data, "mint", signer, lambda executor: pytest.fail("Must reconcile the submitted identity"))
    assert resumed.tx_hash == operation.tx_hash and len(core.api_transactions) == 1

    # 4. Recover a failed post-completion read from its durable successful trade.
    trade.other_data["lighter_pool"] = {"phase": "complete", "account_index": 127, "safe_address": safe, "executed_shares": str(operation.amount), "invested_usdc": "5"}
    saved: list[str] = []
    execution = SimpleNamespace(sync_state_before_broadcast=lambda: saved.append(state.to_json()))
    # Replace only chain-dependent dispatch. Actual pool finalisation books
    # success before the injected public transport outage, just as a mined
    # claim can complete before its post-completion valuation fails.
    with monkeypatch.context() as patch:
        patch.setattr("tradeexecutor.ethereum.vault.settlement_retry._resolve_lighter_pool_trade", lambda state, trade, *args: router.finalise_trade(state, trade))
        patch.setattr("tradeexecutor.ethereum.vault.settlement_retry.create_executor_lighter_session", lambda: session)
        patch.setattr("tradeexecutor.ethereum.lighter.idle_collateral.fetch_execution_account", mock.Mock(side_effect=refresh_error("Post-completion read unavailable")))
        with pytest.raises(refresh_error):
            check_and_resolve_vault_settlements(state, execution_model=execution)
    assert len(saved) == 1
    state = State.from_json(saved[0])
    trade = state.portfolio.get_trade_by_id(trade.trade_id)
    position = state.portfolio.get_position_by_id(trade.position_id)
    assert trade.is_success()
    with monkeypatch.context() as patch:
        patch.setattr("tradeexecutor.ethereum.vault.settlement_retry.create_executor_lighter_session", lambda: session)
        assert check_and_resolve_vault_settlements(state, execution_model=execution) == []
    assert trade.executed_reserve == Decimal(5)
    assert position.get_unrealised_profit_usd() == pytest.approx(0)
    assert state.portfolio.get_net_asset_value() == pytest.approx(19.99)
    assert state.portfolio.get_cash() == pytest.approx(14.99)
    assert state.portfolio.get_lighter_idle_collateral_value() == 0

    # An expired top-up never moved capital and must not block future NAV.
    _, expired, _ = state.create_trade(ts, pair, Decimal(1), None, 1.0, TradeType.rebalance, reserve, 1.0)
    expired.mark_expired(ts)
    refresh_lighter_idle_collateral(state, session, 127, safe)
    assert state.portfolio.get_net_asset_value() == pytest.approx(19.99)

    # 5. Recover a terminal withdrawal which swept idle cash as well as pool
    # proceeds. The saved terminal evidence stands in for an already-mined
    # claim; real guarded claims are exercised by the fork scenario.
    core.accounts[127].collateral = Decimal("0.25")
    refresh_lighter_idle_collateral(state, session, 127, safe)
    _, sell, _ = state.create_trade(ts, pair, -position.get_quantity(), None, 1.0, TradeType.rebalance, reserve, 1.0)
    state.start_execution(ts, sell)
    state.mark_broadcasted(ts, sell)
    state.mark_vault_settlement_pending(ts, sell, {})
    core.accounts[127].pool_shares.clear()
    core.accounts[127].collateral = Decimal(0)
    sell.other_data["lighter_pool"] = {"phase": "complete", "account_index": 127, "safe_address": safe, "burned_shares": "5", "claimed_usdc": "5.25", "idle_swept": "0.25"}
    router.finalise_trade(state, sell)
    assert sell.executed_reserve == Decimal(5)
    assert position.get_realised_profit_usd() == pytest.approx(0)
    assert state.portfolio.get_cash() == pytest.approx(20.24)


def test_lighter_snapshot_refuses_unverified_value(monkeypatch: pytest.MonkeyPatch) -> None:
    """Unverified ownership, provider failures and torn observations cannot publish NAV.

    1. Save a valid observation of the dedicated Safe's activation cash.
    2. Reject another owner and mark the existing valuation incomplete.
    3. Reject an account change between reads, then recover on a stable retry.
    4. Recover a persisted invalid observation through an empty settlement sweep.
    5. Refuse unsupported custom NAV callbacks before invoking them.
    6. Refuse pool routing without public account metadata, even in legacy state.

    Only the public API transport is replaced to expose a changing snapshot.
    """
    # 1. Save a valid observation of the dedicated Safe's activation cash.
    safe = "0x" + "22" * 20
    core = FakeLighterCore(None, master_index=127)
    core.owner = safe
    core.accounts[127] = FakeLighterAccount(index=127, role="master", collateral=Decimal(1))
    session = core.create_api_session()
    state = State()
    refresh_lighter_idle_collateral(state, session, 127, safe)

    # 2. Reject another owner and mark the existing valuation incomplete.
    core.owner = "0x" + "33" * 20
    with pytest.raises(VaultRequestInvariantViolation, match="does not belong"):
        refresh_lighter_idle_collateral(state, session, 127, safe)
    with pytest.raises(RuntimeError, match="incomplete"):
        state.portfolio.get_net_asset_value()
    core.owner = safe

    # 3. Reject an account change between reads, then recover on a stable retry.
    with monkeypatch.context() as patch:
        patch.setattr("tradeexecutor.ethereum.lighter.idle_collateral.fetch_lighter_account_by_index", lambda *args: {})
        with pytest.raises(VaultRequestInvariantViolation, match="changed during"):
            refresh_lighter_idle_collateral(state, session, 127, safe)
    refresh_lighter_idle_collateral(state, session, 127, safe)
    assert state.portfolio.get_net_asset_value() == 1

    with monkeypatch.context() as patch:
        patch.setattr("tradeexecutor.ethereum.lighter.idle_collateral.fetch_execution_account", mock.Mock(side_effect=TimeoutError("Unavailable public API")))
        with pytest.raises(TimeoutError):
            refresh_lighter_idle_collateral(state, session, 127, safe)
    with pytest.raises(RuntimeError, match="incomplete"):
        state.portfolio.get_net_asset_value()

    # 4. Recover a persisted invalid observation through an empty settlement sweep.
    state = State.from_json(state.to_json())
    with monkeypatch.context() as patch:
        patch.setattr("tradeexecutor.ethereum.vault.settlement_retry.create_executor_lighter_session", lambda: session)
        assert check_and_resolve_vault_settlements(state, execution_model=None) == []
    assert state.portfolio.get_net_asset_value() == 1
    account, _ = fetch_execution_account(session, 127)
    account["total_asset_value"] = "12345"  # Aggregate equity is not a collateral input.
    with monkeypatch.context() as patch:
        patch.setattr("tradeexecutor.ethereum.lighter.idle_collateral.fetch_lighter_account_by_index", lambda *args: account)
        refresh_lighter_idle_collateral(state, session, 127, safe)
    assert state.portfolio.get_net_asset_value() == 1

    # 5. Custom callbacks have an explicit refusal before either callback or
    # account transport can produce an incomplete combined valuation.
    sync = object.__new__(LagoonVaultSyncModel)
    sync.lighter_pool_account = (127, safe)
    sync.calculate_valuation_func = lambda *args, **kwargs: pytest.fail("Unsupported callback must not run")
    with pytest.raises(RuntimeError, match="Custom NAV"):
        sync.calculate_valuation(state)

    # 6. Refuse pool routing without public account metadata, even in legacy state.
    sync.lighter_pool_account = None
    runner = SimpleNamespace(routing_model=None, sync_model=sync)
    pair = create_lighter_pool_pair(99, internal_id=1, internal_exchange_id=1)
    universe = SimpleNamespace(iterate_pairs=lambda: iter([pair]))
    with pytest.raises(RuntimeError, match="public account metadata"):
        StrategyRunner.setup_routing(runner, universe)


SAFE = "0x" + "22" * 20
ACCOUNT = 127


def create_bridge_funded_pool_run(monkeypatch: pytest.MonkeyPatch, **router_options) -> SimpleNamespace:
    """Create an Arbitrum hub portfolio investing in Lighter pools over a bridge position.

    Pool 99 has 1,000,000 shares worth 0.001 USDC. The portfolio holds 200 USDC
    on the hub, 90 USDC of free bridge capital, 10,000 shares of pool 99 bought
    for 10 USDC, and 1 USDC of idle Lighter collateral: 301 USDC in total.

    The sequencer is simulated. So are the Safe deposit phases, because the
    mocked context has no ZkLighter contract: the fake account is credited once
    instead. Sizing, signing order, rejection, custody checks and accounting
    are the production code.
    """
    ts = datetime.datetime(2026, 12, 29)
    state = State()
    hub_usdc = AssetIdentifier(42161, USDC_NATIVE_TOKEN[42161], "USDC", 6)
    ethereum_usdc = AssetIdentifier(1, USDC_NATIVE_TOKEN[1], "USDC", 6)
    state.portfolio.initialise_reserves(hub_usdc, reserve_token_price=1.0)
    state.portfolio.adjust_reserves(hub_usdc, Decimal(300), "Hub funding")
    observation = LighterIdleCollateral(1, SAFE, ACCOUNT, Decimal(1), ts)
    state.portfolio.lighter_idle_collateral[observation.get_identifier()] = observation

    def buy(pair: TradingPairIdentifier, reserve: Decimal, price: float) -> TradeExecution:
        return state.create_trade(ts, pair, None, reserve, price, TradeType.rebalance, hub_usdc, 1.0)[1]

    bridge_pair = TradingPairIdentifier(ethereum_usdc, hub_usdc, "0x" + "33" * 20, "0x" + "44" * 20, internal_id=3, internal_exchange_id=2, fee=0.0, kind=TradingPairKind.cctp_bridge)
    pair = create_lighter_pool_pair(99, internal_id=1, internal_exchange_id=1)
    for asset, amount, price in ((bridge_pair, Decimal(100), 1.0), (pair, Decimal(10), 0.001)):
        trade = buy(asset, amount, price)
        if asset is pair:
            trade.other_data["lighter_idle_allocated"] = "0"
        state.start_execution(ts, trade)
        state.mark_broadcasted(ts, trade)
        state.mark_trade_success(ts, trade, price, amount / Decimal(str(price)), amount, 0, 0)

    core = FakeLighterCore(None, master_index=ACCOUNT)
    core.owner = SAFE
    core.accounts[ACCOUNT] = FakeLighterAccount(index=ACCOUNT, role="master", collateral=Decimal(1))
    core.accounts[ACCOUNT].pool_shares[99] = FakeLighterHolding(shares=10_000, principal=Decimal(10), entry_timestamp=1_700_000_000_000)
    for index in (99, 100):
        core.add_pool(FakeLighterPool(index=index, equity=Decimal(1000), total_shares=1_000_000, operator_shares=900_000))
    operator = LighterOperatorRecord(vault_address=SAFE, safe_address=SAFE, module_address=SAFE, account_index=ACCOUNT, api_key_index=4, api_private_key="0x00")
    context = LighterPoolContext(None, None, SAFE, None, None, core.create_api_session(), operator)
    monkeypatch.setattr(LighterPoolRouting, "create_context", lambda self, tx_builder: context)
    for target, replacement in core.get_pool_patches():
        monkeypatch.setattr(target, replacement)

    # The pool gains 0.3% after its mint is signed and before it executes.
    execute = core.handle_send_tx

    def raise_share_value_and_execute(tx_type: int, tx_info: str) -> dict:
        if json.loads(tx_info).get("PublicPoolIndex") == 99:
            core.pools[99].equity *= Decimal("1.003")
        return execute(tx_type, tx_info)

    monkeypatch.setattr(core, "handle_send_tx", raise_share_value_and_execute)

    advance_buy = LighterPoolRouting._advance_buy

    def advance_with_simulated_deposit(self, state: State, trade: TradeExecution, ctx: LighterPoolContext, data: dict, signer) -> None:
        if data["phase"] == LighterPoolPhase.started:
            account = core.accounts[ACCOUNT]
            deposit = state.portfolio.get_lighter_buy_funding(trade)
            held = account.pool_shares.get(data["pool_index"])
            data |= {"collateral_before": str(account.collateral), "shares_before": str(held.shares if held else 0), "deposit_usdc": str(deposit)}
            account.collateral += deposit
            data |= {"collateral_credited": str(account.collateral), "phase": LighterPoolPhase.collateral_credited.value}
            trade.other_data["retain_reserve_allocation_on_failure"] = True
            self._mark_pending(state, trade, data)
        advance_buy(self, state, trade, ctx, data, signer)

    monkeypatch.setattr(LighterPoolRouting, "_advance_buy", advance_with_simulated_deposit)

    router = LighterPoolRouting(session=context.session, poll_interval=0.0, **router_options)
    saves: list[str] = []
    router.set_pre_broadcast_state_sync_callback(lambda: saves.append(state.to_json()))

    def execute_trades(trades: list[TradeExecution]) -> None:
        state.portfolio.plan_lighter_idle_funding(trades)
        execution = mock.MagicMock(spec=EthereumExecution)
        execution.max_slippage = None
        execution.sync_state_before_broadcast.side_effect = lambda: saves.append(state.to_json())
        EthereumExecution._execute_trades_sequentially(execution, ts, state, trades, router, SimpleNamespace(tx_builder=None), False, False, False)

    return SimpleNamespace(ts=ts, state=state, core=core, router=router, saves=saves, buy=buy, execute=execute_trades, pair=pair, other_pair=create_lighter_pool_pair(100, internal_id=2, internal_exchange_id=1))


def create_interrupted_refusal(monkeypatch: pytest.MonkeyPatch) -> tuple[SimpleNamespace, str, int]:
    """Return a run, its JSON state and the trade id of a mint refused by the previous release.

    The state is the one saved when Lighter refused the mint, which is where
    trade #119 of the DeFi Ecosystem vault stopped: pending, in phase
    ``collateral_credited``, with three planned trades after it.
    """
    run = create_bridge_funded_pool_run(monkeypatch, deposit_tolerance=Decimal(0))
    trades = [run.buy(run.pair, Decimal(5), 0.001)] + [run.buy(run.other_pair, Decimal(3), 0.001) for _ in range(3)]
    run.execute(trades)
    trade_id = trades[0].trade_id
    for saved in run.saves:
        state = State.from_json(saved)
        data = state.portfolio.get_trade_by_id(trade_id).other_data.get("lighter_pool", {})
        if "mint" in data.get("operations", {}) and json.loads(data["operations"]["mint"])["stage"] == LighterOperationStage.rejected.value:
            break
    # The previous release saved neither record.
    del data["mint_sizing"]
    assert "mint_rejection" not in data and data["phase"] == LighterPoolPhase.collateral_credited
    # The other pool's buys executed after that point: undo them on the venue.
    run.core.accounts[ACCOUNT].collateral = Decimal(5)
    run.core.accounts[ACCOUNT].pool_shares.pop(100)
    return run, state.to_json(), trade_id


def test_lighter_mint_absorbs_share_value_rise(monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    """The default tolerance pays for a small price rise, and records how large it was.

    Without the tolerance, a rise of a few thousandths of a percent makes
    Lighter refuse the purchase.

    1. Buy for 5 USDC while the pool gains 0.3% before the mint executes.
    2. Check the cost, the leftover collateral and the sizing records.
    3. Resume a confirmed mint saved by a release without those records.
    4. Refuse purchases the pool cannot fill before any money moves.

    See create_bridge_funded_pool_run() for what is simulated.
    """
    # 1. Buy for 5 USDC while the pool gains 0.3% before the mint executes.
    run = create_bridge_funded_pool_run(monkeypatch)
    trade = run.buy(run.pair, Decimal(5), 0.001)
    with caplog.at_level(logging.INFO):
        run.execute([trade])

    # 2. Check the cost, the leftover collateral and the sizing records.
    assert trade.get_status() == TradeStatus.success
    assert trade.executed_quantity == 4975
    assert trade.executed_reserve == Decimal("4.989925")
    assert run.state.portfolio.get_lighter_idle_collateral_value() == pytest.approx(0.010075)
    data = trade.other_data["lighter_pool"]
    sizing, result = data["mint_sizing"], data["mint_result"]
    assert (sizing["tolerance"], Decimal(sizing["budget_usdc"]), Decimal(sizing["sized_usdc"]), sizing["shares"]) == ("0.005", 5, Decimal("4.975"), "4975")
    assert Decimal(sizing["sizing_share_value"]) == Decimal("0.001")
    assert Decimal(result["share_value_drift"]) == Decimal("0.003")
    assert Decimal(result["budget_unspent_usdc"]) == Decimal("0.010075")
    assert "mint sizing" in caplog.text and "share_value_drift" in caplog.text

    # 3. Resume a confirmed mint saved by a release without those records.
    confirmed = next(s for s in run.saves if "mint_result" in s and State.from_json(s).portfolio.get_trade_by_id(trade.trade_id).is_vault_settlement_in_flight())
    state = State.from_json(confirmed)
    resumed = state.portfolio.get_trade_by_id(trade.trade_id)
    data = resumed.other_data["lighter_pool"]
    del data["mint_sizing"], data["mint_result"]
    data["phase"] = LighterPoolPhase.collateral_credited.value
    transactions = len(run.core.api_transactions)
    assert run.router.resume_pending_trade(state, resumed, None)
    assert resumed.is_success() and len(run.core.api_transactions) == transactions
    assert "share_value_drift" not in data["mint_result"]

    # 4. Refuse purchases the pool cannot fill before any money moves.
    # Unrounded, this budget is above one share after the tolerance.
    run.core.pools[100].equity = Decimal("999.5")
    assert "no whole share" in run.router.check_trade_before_execution(run.buy(run.other_pair, Decimal("0.001005"), 0.0009995))
    run.core.pools[100].min_operator_share_rate = Decimal("89.99")
    assert "capacity" in run.router.check_trade_before_execution(run.buy(run.other_pair, Decimal(5), 0.0009995))


def test_lighter_refused_mint_is_skipped(monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    """A mint Lighter refuses skips the position and the batch continues, without losing value.

    A refusal used to stop the executor. Crediting the USDC back to the
    reserves would overstate the net asset value, because it is on Lighter.

    1. Refuse a top-up for lack of collateral, followed by a buy of another pool.
    2. Check that the top-up is repaired and the other buy executed.
    3. Check that the USDC moved to idle collateral and nothing was credited twice.
    4. Check the saved evidence, and that the exit lockup ignores the skipped buy.
    5. Accept only a sensible tolerance.

    See create_bridge_funded_pool_run() for what is simulated.
    """
    # 1. Refuse a top-up for lack of collateral, followed by a buy of another pool.
    run = create_bridge_funded_pool_run(monkeypatch, deposit_tolerance=Decimal(0))
    portfolio = run.state.portfolio
    assert portfolio.get_net_asset_value() == pytest.approx(301)
    refused, other = run.buy(run.pair, Decimal(5), 0.001), run.buy(run.other_pair, Decimal(3), 0.001)
    with caplog.at_level(logging.WARNING):
        run.execute([refused, other])

    # 2. Check that the top-up is repaired and the other buy executed.
    assert refused.get_status() == TradeStatus.repaired
    assert other.get_status() == TradeStatus.success
    position = portfolio.get_position_by_id(refused.position_id)
    assert position.position_id in portfolio.open_positions and not position.is_frozen()
    assert position.get_quantity() == 10_000

    # 3. Check that the USDC moved to idle collateral and nothing was credited twice.
    # 1 USDC of the refused buy was idle before and 4 USDC came over the bridge.
    assert portfolio.get_lighter_idle_collateral_value() == pytest.approx(5)
    assert portfolio.get_cash() == pytest.approx(200)
    assert portfolio.get_bridge_position_for_chain(1).get_available_bridge_capital() == Decimal(90 - 4 - 3)
    # The earlier shares gained 0.03 USDC, less the operator's 20% fee.
    assert portfolio.get_net_asset_value() == pytest.approx(301.024)
    statistics = calculate_statistics(run.ts, portfolio, ExecutionMode.real_trading)
    assert statistics.portfolio.total_equity == pytest.approx(statistics.portfolio.net_asset_value)

    # 4. Check the saved evidence, and that the exit lockup ignores the skipped buy.
    saved = State.from_json(run.saves[-1]).portfolio.get_trade_by_id(refused.trade_id)
    rejection = saved.other_data["lighter_pool"]["mint_rejection"]
    assert saved.is_repaired() and rejection["code"] == 21301
    assert Decimal(rejection["required_usdc"]) == Decimal("5.015")
    assert Decimal(rejection["planned_reserve"]) == 5
    assert "skipped" in caplog.text and "affordable_share_value" in caplog.text
    first_buy = next(iter(position.trades.values()))
    first_buy.executed_at = datetime.datetime(2026, 1, 1)
    monkeypatch.setattr("tradeexecutor.ethereum.lighter.lighter_pool_routing.time.sleep", lambda _: pytest.fail("Waited for the lockup of a skipped buy"))
    run.router._wait_for_pool_lockup(run.state, refused)

    # 5. Accept only a sensible tolerance.
    LighterPoolRouting(deposit_tolerance=Decimal("0.05"))
    for invalid in ("-0.001", "0.5", "NaN"):
        with pytest.raises(AssertionError, match="tolerance"):
            LighterPoolRouting(deposit_tolerance=Decimal(invalid))


def test_lighter_saved_refusal_is_recovered(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Restart, repair and correct-accounts all resolve a refusal that stopped an older release.

    Otherwise an executor stopped by a refusal could not be started again.

    1. Resolve it in the settlement sweep of a restarting executor.
    2. Keep it pending while the account cannot be read.
    3. Resolve it with the function behind the repair command, and check the account.
    4. Preview it with correct-accounts, which then stops at the planned trades.
    5. Save it with correct-accounts, which stops at the same trades.

    See create_bridge_funded_pool_run() for what is simulated. The command
    runs in process with chain connections mocked: it stops before using them.
    """
    run, saved, trade_id = create_interrupted_refusal(monkeypatch)
    monkeypatch.setattr(settlement_retry_module, "_get_chain_aware_tx_builder", mock.Mock())
    monkeypatch.setattr(settlement_retry_module, "_get_wallet_registry", mock.Mock())
    monkeypatch.setattr(settlement_retry_module, "_reserve_saved_settlement_nonces", mock.Mock())

    def sweep(state: State) -> list[str]:
        saves = []
        execution = SimpleNamespace(web3=None, sync_state_before_broadcast=lambda: saves.append(state.to_json()))
        resolved = check_and_resolve_vault_settlements(state, execution)
        assert [t.trade_id for t in resolved] == [trade_id]
        return saves

    # 1. Resolve it in the settlement sweep of a restarting executor.
    state = State.from_json(saved)
    restarted = State.from_json(sweep(state)[-1])
    assert restarted.portfolio.get_trade_by_id(trade_id).is_repaired()
    assert restarted.portfolio.get_lighter_idle_collateral_value() == pytest.approx(5)
    # Includes the gain of the earlier shares, without waiting for another refresh.
    assert restarted.portfolio.get_net_asset_value() == pytest.approx(301.024)

    # 2. Keep it pending while the account cannot be read.
    # An executor that never observed the account must not lose the USDC either.
    state = State.from_json(saved)
    state.portfolio.lighter_idle_collateral.clear()
    with monkeypatch.context() as patch:
        patch.setattr("tradeexecutor.ethereum.lighter.idle_collateral.fetch_execution_account", mock.Mock(side_effect=TimeoutError))
        assert check_and_resolve_vault_settlements(state, SimpleNamespace(web3=None)) == []
    pending = state.portfolio.get_trade_by_id(trade_id)
    assert pending.is_vault_settlement_in_flight() and pending.bridge_currency_allocated == 4
    recovered = State.from_json(sweep(State.from_json(state.to_json()))[-1])
    assert recovered.portfolio.get_lighter_idle_collateral_value() == pytest.approx(5)

    # 3. Resolve it with the function behind the repair command, and check the account.
    state = State.from_json(saved)
    sync_model = SimpleNamespace(lighter_pool_account=(ACCOUNT, SAFE), lighter_pool_session=None)
    universe = SimpleNamespace(iterate_pairs=lambda: iter([]))
    clean, report = check_pool_accounts(state, sync_model, universe)
    assert not clean and f"[{trade_id}]" in report["Status"][0]
    assert [t.trade_id for t in recover_refused_lighter_pool_mints(state, (ACCOUNT, SAFE), interactive=False, save=lambda: None)] == [trade_id]
    assert state.portfolio.get_trade_by_id(trade_id).other_data["lighter_pool"]["mint_rejection"]["code"] == 21301
    assert check_pool_accounts(state, sync_model, universe)[0]

    # 4. Preview it with correct-accounts, which then stops at the planned trades.
    state_file = tmp_path / "state.json"
    state_file.write_text(saved)
    for name in ("setup_logging", "read_strategy_module", "configure_default_chain"):
        monkeypatch.setattr(correct_accounts_module, name, mock.Mock())
    monkeypatch.setattr(correct_accounts_module, "create_web3_config", mock.Mock(return_value=mock.Mock(connections={})))
    monkeypatch.setattr(correct_accounts_module, "create_sync_model", mock.Mock(return_value=mock.Mock(lighter_pool_account=(ACCOUNT, SAFE), get_key_address=lambda: None)))
    monkeypatch.setattr(correct_accounts_module, "configure_account_check", mock.Mock(return_value=True))

    def correct_accounts(*options: str) -> Result:
        return CliRunner().invoke(app, ["correct-accounts", "--id", "refused-mint", "--strategy-file", str(tmp_path / "strategy.py"), "--state-file", str(state_file), *options], env={"PRIVATE_KEY": None, "UNIT_TESTING": "true"})

    result = correct_accounts("--skip-save", "true")
    assert isinstance(result.exception, UncleanState), result.output
    assert state_file.read_text() == saved

    result = correct_accounts("--dry-run")
    assert isinstance(result.exception, UncleanState) and "repair" in str(result.exception), result.output
    assert f"({trade_id}," not in str(result.exception) and "planned" in str(result.exception)
    assert f"#{trade_id}" in result.output and "21301" in result.output
    assert state_file.read_text() == saved

    # 5. Save it with correct-accounts, which stops at the same trades.
    result = correct_accounts()
    assert isinstance(result.exception, UncleanState), result.output
    assert State.read_json_file(state_file).portfolio.get_trade_by_id(trade_id).is_repaired()


def test_lighter_unproven_refusal_halts(monkeypatch: pytest.MonkeyPatch) -> None:
    """Only a refusal the account confirms is repaired; a full pool after funding is skipped too.

    1. Refuse to repair when the saved evidence or the live account disagrees.
    2. Keep a failed pool buy out of the generic repair, which would refund it.
    3. Skip a first buy when the pool fills up after funding, and its follow-up buy.
    4. Resolve that refusal after a restart from its first checkpoint.

    See create_bridge_funded_pool_run() for what is simulated.
    """
    run, saved, trade_id = create_interrupted_refusal(monkeypatch)
    account = run.core.accounts[ACCOUNT]

    def change_mint(data: dict, **changes) -> None:
        data["operations"]["mint"] = json.dumps(json.loads(data["operations"]["mint"]) | changes)

    # 1. Refuse to repair when the saved evidence or the live account disagrees.
    cases: list[tuple[str, Callable[[dict], None], Decimal]] = [
        ("does not show a refused mint", lambda data: change_mint(data, receipt={"code": 21104, "message": "invalid nonce"}), Decimal(5)),
        ("does not show a refused mint", lambda data: change_mint(data, stage=LighterOperationStage.unknown.value), Decimal(5)),
        ("shares", lambda data: data.update(shares_before="9999"), Decimal(5)),
        ("was credited", lambda data: data.update(collateral_credited="6"), Decimal(6)),
        ("collateral is", lambda data: None, Decimal(6)),
        ("collateral is", lambda data: None, Decimal(4)),
    ]
    for message, change, collateral in cases:
        state = State.from_json(saved)
        trade = state.portfolio.get_trade_by_id(trade_id)
        change(trade.other_data["lighter_pool"])
        account.collateral = collateral
        before = state.to_json()
        with pytest.raises(VaultRequestInvariantViolation, match=message):
            resolve_refused_lighter_pool_mint(state, trade, run.router.get_session(), ACCOUNT, SAFE, lambda: pytest.fail("Must not save"))
        assert state.to_json() == before

    # The account changes between the custody check and the balance that is booked.
    state = State.from_json(saved)
    account.collateral = Decimal(6)
    with monkeypatch.context() as patch:
        patch.setattr("tradeexecutor.ethereum.lighter.lighter_pool_routing._verify_refused_mint_custody", lambda *args: None)
        with pytest.raises(VaultRequestInvariantViolation, match="collateral changed"):
            resolve_refused_lighter_pool_mint(state, state.portfolio.get_trade_by_id(trade_id), run.router.get_session(), ACCOUNT, SAFE, lambda: pytest.fail("Must not save"))
    unresolved = state.portfolio.get_trade_by_id(trade_id)
    assert unresolved.is_vault_settlement_in_flight() and unresolved.bridge_currency_allocated == 4
    assert state.portfolio.has_incomplete_lighter_valuation()
    account.collateral = Decimal(5)

    # 2. Keep a failed pool buy out of the generic repair, which would refund it.
    state = State.from_json(saved)
    trade = state.portfolio.get_trade_by_id(trade_id)
    marker = trade.other_data.pop("retain_reserve_allocation_on_failure")
    with pytest.raises(RepairAborted):
        repair_trade(state.portfolio, trade)
    trade.other_data["retain_reserve_allocation_on_failure"] = marker
    trade.vault_settlement_pending_at = None
    state.mark_trade_failed(run.ts, trade)
    position = state.portfolio.open_positions.pop(trade.position_id)
    position.frozen_at = run.ts
    state.portfolio.frozen_positions[position.position_id] = position
    assert repair_trades(state, interactive=False).new_trades == []
    assert trade.is_failed() and state.portfolio.get_cash() == pytest.approx(200)
    recover_refused_lighter_pool_mints(state, (ACCOUNT, SAFE), interactive=False, save=lambda: None)
    assert trade.is_repaired() and position.position_id in state.portfolio.open_positions
    assert state.portfolio.get_cash() == pytest.approx(200)

    # 3. Skip a first buy when the pool fills up after funding, and its follow-up buy.
    with monkeypatch.context() as patch:
        run = create_bridge_funded_pool_run(patch, deposit_tolerance=Decimal(0))
        first, follow_up, other = run.buy(run.other_pair, Decimal(5), 0.001), run.buy(run.other_pair, Decimal(2), 0.001), run.buy(run.pair, Decimal(3), 0.001)
        run.core.pools[99].equity /= Decimal("1.003")
        mark_pending = LighterPoolRouting._mark_pending

        def fill_pool_when_funded(self, state: State, trade: TradeExecution, data: dict) -> None:
            mark_pending(self, state, trade, data)
            run.core.pools[100].min_operator_share_rate = Decimal(90)

        patch.setattr(LighterPoolRouting, "_mark_pending", fill_pool_when_funded)
        run.execute([first, follow_up, other])
        assert (first.get_status(), follow_up.get_status(), other.get_status()) == (TradeStatus.repaired, TradeStatus.expired, TradeStatus.success)
        # The refusal expired the follow-up buy, not its own check of the full pool.
        assert "execution_preflight_reason" not in follow_up.other_data
        assert first.position_id in run.state.portfolio.closed_positions
        assert "full" in first.other_data["lighter_pool"]["mint_rejection"]["message"]

        # 4. Resolve that refusal after a restart from its first checkpoint.
        checkpoint = next(s for s in run.saves if "mint_rejection" in s)
        state = State.from_json(checkpoint)
        trade = state.portfolio.get_trade_by_id(first.trade_id)
        assert trade.get_status() == TradeStatus.vault_settlement_pending
        run.core.accounts[ACCOUNT].collateral = Decimal(5)
        run.core.accounts[ACCOUNT].pool_shares[99].shares = 10_000
        assert run.router.resume_pending_trade(state, trade, None)
        assert trade.is_repaired() and state.portfolio.get_lighter_idle_collateral_value() == pytest.approx(5)
