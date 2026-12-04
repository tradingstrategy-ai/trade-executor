"""Reconcile the source reserve and CCTP destination cash through the CLI.

Arbitrum and Base each have an Anvil instance and a USDC contract. The
destination wallet can be funded or empty. Only a funded destination should
produce a bridge trade, even when both cases have a route in the universe.
"""

import datetime
import json
import os
import secrets
import tempfile
from decimal import Decimal
from pathlib import Path
from unittest.mock import patch, MagicMock

import pytest
from eth_account import Account
from eth_typing import HexAddress
from web3 import Web3
from web3.contract import Contract

from eth_defi.erc_4626.vault_protocol.lagoon.vault import LagoonVault
from eth_defi.hotwallet import HotWallet
from eth_defi.provider.anvil import AnvilLaunch, launch_anvil
from eth_defi.token import DEFAULT_TOKEN_CACHE, TokenDetails, create_token
from eth_defi.trace import assert_transaction_success_with_explanation
from eth_defi.provider.multi_provider import create_multi_provider_web3
from tradingstrategy.chain import ChainId
from typer.main import get_command

from tradeexecutor.cli.commands import correct_accounts as correction_command
from tradeexecutor.cli.log import setup_custom_log_levels
from tradeexecutor.cli.main import app
from tradeexecutor.ethereum.cctp.valuation import CctpBridgeValuationModel
from tradeexecutor.ethereum.lagoon.vault import LagoonVaultSyncModel
from tradeexecutor.ethereum.web3config import Web3Config
from tradeexecutor.state.balance_update import BalanceUpdate, BalanceUpdateCause, BalanceUpdatePositionType
from tradeexecutor.state.identifier import AssetIdentifier, TradingPairIdentifier, TradingPairKind
from tradeexecutor.state.state import State
from tradeexecutor.state.store import JSONFileStore
from tradeexecutor.state.trade import TradeType
from tradeexecutor.statistics.statistics_table import StatisticsTable
from tradeexecutor.strategy.cycle import CycleDuration
from tradeexecutor.strategy.dummy import DummyExecutionModel
from tradeexecutor.strategy.execution_context import ExecutionContext, ExecutionMode
from tradeexecutor.strategy.pandas_trader.runner import PandasTraderRunner
from tradeexecutor.strategy.runner import RoutingSetup
from tradeexecutor.strategy.universe_model import StrategyExecutionUniverse
from tradeexecutor.strategy.valuation import InvalidValuationOutput
from tradeexecutor.utils.hex import hexbytes_to_hex_str
from tradeexecutor.utils.timer import timed_task


# --- Fixtures ---


def _poison_default_token_cache(web3: Web3, token_address: str) -> str:
    """Insert wrong 18-decimal metadata for a token into the process-global cache."""
    cache_key = TokenDetails.generate_cache_key(web3.eth.chain_id, token_address)
    DEFAULT_TOKEN_CACHE[cache_key] = {
        "name": "Wrong cached token",
        "symbol": "WRONG",
        "supply": 1,
        "decimals": 18,
    }
    return cache_key


@pytest.fixture()
def anvil_source() -> AnvilLaunch:
    """Source chain (Arbitrum-like) Anvil node."""
    anvil = launch_anvil()
    try:
        yield anvil
    finally:
        anvil.close()


@pytest.fixture()
def anvil_dest() -> AnvilLaunch:
    """Destination chain (Base-like) Anvil node."""
    anvil = launch_anvil()
    try:
        yield anvil
    finally:
        anvil.close()


@pytest.fixture()
def web3_source(anvil_source: AnvilLaunch) -> Web3:
    """Web3 connection to the source chain."""
    web3 = create_multi_provider_web3(anvil_source.json_rpc_url)
    return web3


@pytest.fixture()
def web3_dest(anvil_dest: AnvilLaunch) -> Web3:
    """Web3 connection to the destination chain."""
    web3 = create_multi_provider_web3(anvil_dest.json_rpc_url)
    return web3


@pytest.fixture()
def deployer_source(web3_source) -> HexAddress:
    """Deployer account on source chain."""
    return web3_source.eth.accounts[0]


@pytest.fixture()
def deployer_dest(web3_dest) -> HexAddress:
    """Deployer account on destination chain."""
    return web3_dest.eth.accounts[0]


@pytest.fixture()
def usdc_source(web3_source, deployer_source) -> Contract:
    """USDC token on source chain (reserve currency)."""
    token = create_token(web3_source, deployer_source, "USD Coin", "USDC", 100_000_000 * 10**6, decimals=6)
    return token


@pytest.fixture()
def usdc_dest(web3_dest, deployer_dest) -> Contract:
    """USDC token on destination chain (bridged currency).

    Burn a nonce first so the token deploys at a different address than
    ``usdc_source``.  Both Anvil chains share the same default deployer
    account and start at the same nonce, so without this the two tokens
    would land at the same address — making multichain routing tests
    pass even when all queries go to the wrong chain.
    """
    web3_dest.eth.send_transaction({"from": deployer_dest, "to": deployer_dest, "value": 0})
    token = create_token(web3_dest, deployer_dest, "USD Coin Bridged", "USDC-BRIDGED", 100_000_000 * 10**6, decimals=6)
    return token


@pytest.fixture()
def hot_wallet(
    request: pytest.FixtureRequest,
    web3_source,
    web3_dest,
    deployer_source,
    deployer_dest,
    usdc_source: Contract,
    usdc_dest: Contract,
) -> HotWallet:
    """Create hot wallet funded on both chains.

    Simulates a wallet that started with 10,000 source USDC
    and bridged 5,000 to the destination chain:

    - Source chain: 15 ETH for gas, 5,000 USDC (remaining after bridge)
    - Dest chain: 15 ETH for gas, 5,000 USDC (bridged)
    - Total portfolio: 10,000 USDC
    """
    private_key = hexbytes_to_hex_str(secrets.token_bytes(32))
    account = Account.from_key(private_key)
    wallet = HotWallet(account)
    wallet.sync_nonce(web3_source)

    # --- Fund on source chain ---
    user_1_source = web3_source.eth.accounts[1]
    tx_hash = web3_source.eth.send_transaction({"to": wallet.address, "from": user_1_source, "value": 15 * 10**18})
    assert_transaction_success_with_explanation(web3_source, tx_hash)

    tx_hash = usdc_source.functions.transfer(wallet.address, 5_000 * 10**6).transact({"from": deployer_source})
    assert_transaction_success_with_explanation(web3_source, tx_hash)

    # --- Fund on destination chain ---
    user_1_dest = web3_dest.eth.accounts[1]
    tx_hash = web3_dest.eth.send_transaction({"to": wallet.address, "from": user_1_dest, "value": 15 * 10**18})
    assert_transaction_success_with_explanation(web3_dest, tx_hash)

    if getattr(request, "param", True):
        tx_hash = usdc_dest.functions.transfer(wallet.address, 5_000 * 10**6).transact({"from": deployer_dest})
        assert_transaction_success_with_explanation(web3_dest, tx_hash)

    return wallet


@pytest.fixture()
def strategy_file() -> Path:
    """Path to the CCTP bridge strategy module."""
    return Path(os.path.dirname(__file__)) / "../../strategies/test_only/cctp_bridge_strategy.py"


@pytest.fixture()
def state_file() -> Path:
    """Create a temporary state file path."""
    return Path(tempfile.mkdtemp()) / "test-correct-accounts-cctp-bridge.json"


@pytest.fixture()
def environment(
    anvil_source: AnvilLaunch,
    anvil_dest: AnvilLaunch,
    hot_wallet: HotWallet,
    state_file: Path,
    strategy_file: Path,
    usdc_source: Contract,
    usdc_dest: Contract,
) -> dict:
    """Set up environment vars for correct-accounts CLI command.

    Provides two JSON-RPC endpoints: one for each chain.
    """
    environment = {
        "EXECUTOR_ID": "test_correct_accounts_cctp_bridge",
        "STRATEGY_FILE": strategy_file.as_posix(),
        "PRIVATE_KEY": hexbytes_to_hex_str(hot_wallet.account.key),
        # Source chain (mapped as Arbitrum in Web3Config)
        "JSON_RPC_ARBITRUM": anvil_source.json_rpc_url,
        # Destination chain (mapped as Base in Web3Config)
        "JSON_RPC_BASE": anvil_dest.json_rpc_url,
        "STATE_FILE": state_file.as_posix(),
        "ASSET_MANAGEMENT_MODE": "hot_wallet",
        "UNIT_TESTING": "true",
        "TRADING_STRATEGY_API_KEY": os.environ.get("TRADING_STRATEGY_API_KEY", ""),
        # Token addresses for the strategy to discover
        "TEST_USDC_SOURCE_ADDRESS": usdc_source.address,
        "TEST_USDC_DEST_ADDRESS": usdc_dest.address,
        # PATH needed for subprocess
        "PATH": os.environ.get("PATH", ""),
        "LOG_LEVEL": "disabled",
    }
    return environment


# --- Tests ---


@pytest.mark.parametrize("source_already_booked", [False, True], ids=["unbooked-reserve", "matching-reserve"])
def test_correct_accounts_cctp_bridge(
    environment: dict,
    state_file: Path,
    web3_dest: Web3,
    usdc_source: Contract,
    usdc_dest: Contract,
    source_already_booked: bool,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Reconstruct funded CCTP custody exactly once with plain correct-accounts.

    ECO's v1488 reconciliation seeded each missing route with a fictitious
    1 USDC trade. A later balance adjustment could restore the correct NAV
    while leaving that trade behind. A funded route needs a single trade for
    the observed amount, and a retry must preserve that accounting history.

    Uses two separate Anvil instances as source and destination chains.

    Simulates a wallet that started with 10,000 source USDC and bridged
    5,000 to destination. On-chain state:
    - Source chain: 5,000 USDC
    - Destination chain: 5,000 USDC

    Flow:
    1. Initialise state with either an unbooked or already matching reserve.
    2. Poison the global token metadata cache with wrong destination token decimals.
    3. Check that the preview preserves saved state, then book the destination and reconcile the source.
    4. Read back the corrected state.
    5. Verify reserve = 5,000 (source USDC remaining after bridge)
    6. Verify bridge position = 5,000 (destination USDC)
    7. Verify total portfolio, trade counts and balance updates
    8. Repeat the command with unchanged custody and verify the same ledger.
    """
    cli = get_command(app)

    # Step 1: Initialise state with either an unbooked or already matching reserve.
    with patch.dict(os.environ, environment, clear=True):
        cli.main(args=["init"], standalone_mode=False)

    # Verify state exists but has no positions
    initial_state = State.read_json_file(state_file)
    assert len(initial_state.portfolio.open_positions) == 0, \
        "State should have no positions after init"
    if source_already_booked:
        source_asset = AssetIdentifier(ChainId.arbitrum.value, usdc_source.address, "USDC", 6)
        reserve = initial_state.portfolio.initialise_reserves(source_asset, reserve_token_price=1.0)
        reserve.quantity = Decimal("5000")
        initial_state.write_json_file(state_file)

    # Step 2: Poison the global token metadata cache with wrong destination token decimals.
    cache_key = _poison_default_token_cache(web3_dest, usdc_dest.address)
    try:
        # Step 3: Preview the destination booking, then apply the correction.
        with patch.dict(os.environ, environment, clear=True):
            saved = state_file.read_bytes()
            cli.main(args=["correct-accounts", "--dry-run"], standalone_mode=False)
            assert state_file.read_bytes() == saved
            assert "Would book 5000 USDC in missing CCTP position" in capsys.readouterr().out
            with pytest.raises(SystemExit) as e:
                cli.main(args=["correct-accounts"])
            assert e.value.code == 0, f"CLI command failed with exit code {e.value.code}"
    finally:
        DEFAULT_TOKEN_CACHE.pop(cache_key, None)

    # Step 4: Read back corrected state
    final_state = State.read_json_file(state_file)

    # Step 5: Verify reserve was initialised and corrected to on-chain source balance
    # (5000 remaining after bridging 5000 from original 10000)
    final_reserve = final_state.portfolio.get_default_reserve_position()
    assert final_reserve is not None, "Reserve should exist after correct-accounts"
    assert float(final_reserve.quantity) == pytest.approx(5_000, rel=0.02), \
        f"Reserve expected ~5000, got {final_reserve.quantity}"

    # Step 6: Verify the reconstructed position holds the destination balance.
    assert len(final_state.portfolio.open_positions) == 1, \
        f"Expected 1 open position, got {len(final_state.portfolio.open_positions)}"
    bridge_position = list(final_state.portfolio.open_positions.values())[0]
    assert bridge_position.pair.kind == TradingPairKind.cctp_bridge, \
        f"Expected cctp_bridge position, got {bridge_position.pair.kind}"

    final_bridge_qty = bridge_position.get_quantity()
    assert float(final_bridge_qty) == pytest.approx(5_000, rel=0.02), \
        f"Bridge position expected ~5000, got {final_bridge_qty}"

    # Step 7: Verify total portfolio, trade counts and balance updates.
    total_portfolio = float(final_reserve.quantity) + float(final_bridge_qty)
    assert total_portfolio == pytest.approx(10_000, rel=0.02), \
        f"Total portfolio expected ~10000, got {total_portfolio}"

    trades = list(bridge_position.trades.values())
    assert len(trades) == 1, \
        f"Expected exactly 1 trade on bridge position, got {len(trades)}"
    assert "Auto-created by correct-accounts for CCTP bridge" in (trades[0].notes or ""), \
        f"Expected auto-creation notes, got: {trades[0].notes}"

    # Reconstruction books the observed amount directly, so the bridge
    # position needs no secondary balance adjustment.
    assert trades[0].executed_quantity == Decimal("5000")
    assert not bridge_position.balance_updates
    expected_reserve_adjustments = [] if source_already_booked else [Decimal("5000")]
    assert [event.quantity for event in final_reserve.balance_updates.values()] == expected_reserve_adjustments
    assert len(final_state.sync.accounting.balance_update_refs) == len(expected_reserve_adjustments)

    # Step 8: Repeat the command with unchanged custody and verify the same ledger.
    with patch.dict(os.environ, environment, clear=True):
        with pytest.raises(SystemExit) as result:
            cli.main(args=["correct-accounts"])
    assert result.value.code == 0
    retried = State.read_json_file(state_file)
    assert list(retried.portfolio.open_positions) == [bridge_position.position_id]
    assert not retried.portfolio.closed_positions
    assert not retried.portfolio.frozen_positions
    retried_bridge = retried.portfolio.open_positions[bridge_position.position_id]
    assert list(retried_bridge.trades) == [trades[0].trade_id]
    assert retried_bridge.get_quantity() == Decimal("5000")
    assert not retried_bridge.balance_updates
    assert retried.portfolio.get_default_reserve_position().quantity == final_reserve.quantity
    assert retried.sync.accounting.balance_update_refs == final_state.sync.accounting.balance_update_refs


@pytest.mark.parametrize("hot_wallet", [False], indirect=True, ids=["empty-destination"])
def test_correct_accounts_does_not_create_empty_cctp_bridge(
    environment: dict,
    state_file: Path,
    hot_wallet: HotWallet,
    usdc_dest: Contract,
) -> None:
    """Keep unused CCTP routes out of the strategy ledger during reconciliation.

    ECO's correct-accounts preview created a 1 USDC bridge position per
    empty route and then proposed writing that synthetic balance off. The
    write-off restores NAV but leaves a fictitious closed position and trade.

    1. Initialise state with a configured route to an empty destination.
    2. Run correct-accounts to reconcile the funded source wallet.
    3. Check that the empty route leaves no position or trade behind.
    """
    # 1. Initialise state with a configured route to an empty destination.
    assert usdc_dest.functions.balanceOf(hot_wallet.address).call() == 0
    cli = get_command(app)
    with patch.dict(os.environ, environment, clear=True):
        cli.main(args=["init"], standalone_mode=False)

    # 2. Run correct-accounts to reconcile the funded source wallet.
    with patch.dict(os.environ, environment, clear=True):
        with pytest.raises(SystemExit) as result:
            cli.main(args=["correct-accounts"])
    assert result.value.code == 0

    # 3. Check that the empty route leaves no position or trade behind.
    state = State.read_json_file(state_file)
    reserve = state.portfolio.get_default_reserve_position()
    assert reserve.quantity == Decimal("5000")
    assert not list(state.portfolio.get_all_positions(pending=True))
    assert state.portfolio.next_position_id == 1
    assert state.portfolio.next_trade_id == 1
    assert [event.balance_update_id for event in reserve.balance_updates.values()] == [
        ref.balance_event_id for ref in state.sync.accounting.balance_update_refs
    ]


@pytest.fixture()
def lagoon_sync_model(web3_source: Web3, hot_wallet: HotWallet) -> LagoonVaultSyncModel:
    """Use real token custody with a local stand-in for the Lagoon Safe."""
    vault = MagicMock(spec=LagoonVault)
    vault.web3 = web3_source
    vault.safe_address = hot_wallet.address
    vault.vault_address = hot_wallet.address
    vault.trading_strategy_module = "fake_module"
    vault.name = "TestVault"
    return LagoonVaultSyncModel(vault=vault, hot_wallet=hot_wallet, unit_testing=True)


def test_lagoon_fetch_onchain_balances_multichain_routing(
    web3_source: Web3,
    web3_dest: Web3,
    usdc_source: Contract,
    usdc_dest: Contract,
    lagoon_sync_model: LagoonVaultSyncModel,
):
    """Verify LagoonVaultSyncModel routes balance queries to the correct chain.

    Regression test: LagoonVaultSyncModel.fetch_onchain_balances previously
    overrode the parent's multichain routing and queried all assets on the
    home chain. CCTP bridge assets (e.g. Base USDC) don't exist on the home
    chain (Arbitrum), causing TokenDetailError.

    1. Create a mock LagoonVaultSyncModel with web3_source as home chain.
    2. Set web3config with connections for source (Arbitrum) and dest (Base).
    3. Create assets: source-chain USDC and dest-chain USDC.
    4. Poison the global token metadata cache with wrong destination token decimals.
    5. Call fetch_onchain_balances with both assets.
    6. Verify both balances are correctly detected on their respective chains.
    """
    # 1-2. Connect the local Lagoon Safe fixture to both Anvil chains.
    sync_model = lagoon_sync_model
    web3config = Web3Config()
    web3config.unit_testing = True
    web3config.connections = {
        ChainId.arbitrum: web3_source,
        ChainId.base: web3_dest,
    }
    sync_model.web3config = web3config

    # 3. Create assets from both chains
    source_usdc = AssetIdentifier(
        chain_id=ChainId.arbitrum.value,
        address=usdc_source.address,
        token_symbol="USDC",
        decimals=6,
    )
    dest_usdc = AssetIdentifier(
        chain_id=ChainId.base.value,
        address=usdc_dest.address,
        token_symbol="USDC",
        decimals=6,
    )

    # 4. Poison the global token metadata cache with wrong destination token decimals.
    cache_key = _poison_default_token_cache(web3_dest, usdc_dest.address)
    try:
        # 5. Call fetch_onchain_balances with assets from both chains.
        #    Before the routing fix, this crashed with TokenDetailError because
        #    dest_usdc was queried on the source chain where it doesn't exist.
        #    Before the raw-balance fix, this returned 5e-09 when an earlier test
        #    polluted Anvil's shared token metadata cache with 18 decimals.
        balances = list(sync_model.fetch_onchain_balances(
            [source_usdc, dest_usdc],
            filter_zero=False,
        ))
    finally:
        DEFAULT_TOKEN_CACHE.pop(cache_key, None)

    # 6. Verify both balances detected correctly (5000 each from hot_wallet fixture)
    balance_map = {b.asset.chain_id: float(b.amount) for b in balances}
    assert ChainId.arbitrum.value in balance_map, "Source chain balance not found"
    assert ChainId.base.value in balance_map, "Dest chain balance not found"
    assert balance_map[ChainId.arbitrum.value] == pytest.approx(5_000, rel=0.02)
    assert balance_map[ChainId.base.value] == pytest.approx(5_000, rel=0.02)


@pytest.mark.parametrize("mode", [ExecutionMode.real_trading, ExecutionMode.backtesting])
def test_lagoon_runner_uses_live_valuation_clock(
    mode: ExecutionMode,
    state_file: Path,
    lagoon_sync_model: LagoonVaultSyncModel,
    usdc_source: Contract,
    usdc_dest: Contract,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep live treasury marks current through the daily strategy tick.

    ECO's forced cycle stamped a fresh CCTP mark with the midnight decision
    slot. The Lagoon share-price guard then read it as over four hours old.

    1. Seed a CCTP position with a fresh startup mark.
    2. Run an off-boundary tick and return a deposit event from treasury.
    3. Check decision and treasury use the daily slot and reload the saved mark.
    """
    # 1. Seed a CCTP position with a fresh startup mark.
    setup_custom_log_levels()
    slot = datetime.datetime(2026, 12, 4)
    wall_clock = slot + datetime.timedelta(hours=17, minutes=47)
    settlement_clock = wall_clock + datetime.timedelta(seconds=30)
    now = wall_clock
    live = mode.is_live_trading()
    source = AssetIdentifier(ChainId.arbitrum.value, usdc_source.address, "USDC", 6)
    destination = AssetIdentifier(ChainId.base.value, usdc_dest.address, "USDC", 6)
    pair = TradingPairIdentifier(destination, source, usdc_dest.address, None, kind=TradingPairKind.cctp_bridge)
    state = State()
    reserve = state.portfolio.initialise_reserves(source, reserve_token_price=1.0)
    reserve.quantity = Decimal(5000)
    position, trade, _ = state.create_trade(slot, pair, None, Decimal(5000), 1.0, TradeType.rebalance, source, 1.0)
    trade.mark_success(slot, 1.0, Decimal(5000), Decimal(5000), 0.0, 0.0, force=True)
    model = CctpBridgeValuationModel()
    model(wall_clock, position)
    monkeypatch.setattr("tradeexecutor.strategy.runner.native_datetime_utc_now", lambda: now)
    monkeypatch.setattr("tradeexecutor.ethereum.lagoon.vault.native_datetime_utc_now", lambda: now)
    assert lagoon_sync_model.calculate_valuation(state) == pytest.approx(10_000)

    # 2. Run an off-boundary tick and return a deposit event from treasury.
    # Replace chain settlement with a deposit event after running the real
    # freshness guard, and replace the strategy callback with a slot recorder.
    def settle(timestamp: datetime.datetime, state: State, **kwargs) -> list[BalanceUpdate]:
        nonlocal now
        if live:
            assert lagoon_sync_model.calculate_valuation(state) == pytest.approx(10_000)
        now = settlement_clock
        state.sync.treasury.last_cycle_at = timestamp
        old_balance = reserve.quantity
        reserve.quantity += Decimal(10)
        return [
            BalanceUpdate(
                balance_update_id=1,
                cause=BalanceUpdateCause.deposit,
                position_type=BalanceUpdatePositionType.reserve,
                asset=source,
                block_mined_at=settlement_clock,
                strategy_cycle_included_at=timestamp,
                chain_id=source.chain_id,
                quantity=Decimal(10),
                old_balance=old_balance,
                usd_value=10.0,
            ),
        ]

    monkeypatch.setattr(lagoon_sync_model, "sync_treasury", settle)
    runner = PandasTraderRunner(
        timed_task_context_manager=timed_task,
        execution_model=DummyExecutionModel(lagoon_sync_model.web3),
        approval_model=None,
        valuation_model_factory=None,
        pricing_model_factory=None,
        sync_model=lagoon_sync_model,
        execution_context=ExecutionContext(mode, engine_version="0.5"),
        decide_trades=lambda _: [],
    )
    # Bypass market routing, ledger verification and reporting so the test
    # isolates the runner's clocks. The CCTP valuation and Lagoon guard stay real.
    monkeypatch.setattr(runner, "setup_routing_context", lambda universe: RoutingSetup(None, object(), model))
    monkeypatch.setattr(runner, "check_accounts", lambda *args: None)
    monkeypatch.setattr(runner, "is_progress_report_needed", lambda: False)
    decide = MagicMock(return_value=[])
    monkeypatch.setattr(runner, "on_clock", decide)
    universe = StrategyExecutionUniverse(reserve_assets=[source])
    store = JSONFileStore(state_file)
    debug_details = runner.tick(
        slot,
        universe,
        state,
        {},
        CycleDuration.cycle_1d,
        cycle=2,
        store=store,
        long_short_metrics_latest=StatisticsTable(columns=[], rows={}, created_at=wall_clock),
    )
    assert debug_details["reserve_update_events"][0].strategy_cycle_included_at == slot

    # 3. Check decision and treasury use the daily slot and reload the saved mark.
    assert decide.call_args.args[0] == slot
    store.sync(state)
    restored = store.load()
    assert restored.sync.treasury.last_cycle_at == slot
    expected_mark = settlement_clock if live else slot
    assert restored.portfolio.get_position_by_id(position.position_id).get_last_valued_at() == expected_mark
    assert restored.portfolio.get_cash() == pytest.approx(5_010)


def test_correct_accounts_refreshes_stale_lagoon_marks(
    environment: dict,
    state_file: Path,
    lagoon_sync_model: LagoonVaultSyncModel,
    web3_dest: Web3,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Refresh saved Lagoon marks automatically even when balances match.

    ECO's off-slot tick made the CCTP timestamp look too old for Lagoon's
    share-price guard. After downtime, the saved mark can genuinely age out
    while the recorded and on-chain quantities still match.

    1. Book settled custody and save a stale CCTP mark.
    2. Preview the refresh and prove a failed valuation saves no corrections.
    3. Run plain correct-accounts and verify a fresh mark and unchanged history.
    """
    # 1. Book settled custody and save a stale CCTP mark.
    cli = get_command(app)
    with patch.dict(os.environ, environment, clear=True):
        cli.main(args=["init"], standalone_mode=False)
        with pytest.raises(SystemExit) as result:
            cli.main(args=["correct-accounts"])
    assert result.value.code == 0
    state = State.read_json_file(state_file)
    position = next(iter(state.portfolio.open_positions.values()))
    wall_clock = datetime.datetime(2026, 12, 4, 17, 47)
    position.last_pricing_at = wall_clock - datetime.timedelta(hours=5)
    position.last_token_price = 0.99
    state.write_json_file(state_file)
    stale_state = state_file.read_bytes()
    monkeypatch.setattr(correction_command, "native_datetime_utc_now", lambda: wall_clock)
    monkeypatch.setattr("tradeexecutor.ethereum.lagoon.vault.native_datetime_utc_now", lambda: wall_clock)

    # A local test wallet holds the tokens on both Anvil chains. Stub only
    # contract deployment and investor queue reads; balance accounting and the
    # Lagoon freshness rule still use the real models.
    monkeypatch.setattr(correction_command, "create_sync_model", lambda *args, **kwargs: lagoon_sync_model)
    monkeypatch.setattr(
        correction_command,
        "create_execution_and_sync_model",
        lambda **kwargs: (DummyExecutionModel(lagoon_sync_model.web3), lagoon_sync_model, None, None),
    )
    monkeypatch.setattr(lagoon_sync_model, "_discover_lagoon_settlements", lambda **kwargs: [])
    monkeypatch.setattr(lagoon_sync_model, "_fetch_lagoon_queue_amounts", lambda block: (Decimal(0), Decimal(0)))
    safe = lagoon_sync_model.get_token_storage_address()
    environment["ASSET_MANAGEMENT_MODE"] = "lagoon"
    config = state_file.with_name(f"{environment['EXECUTOR_ID']}.deployment.json")
    config.write_text(json.dumps({
        "multichain": True,
        "deployments": {"arbitrum": {"safe_address": safe}, "base": {"safe_address": safe}},
    }))
    with pytest.raises(AssertionError, match="last valuation of this position is too old"):
        lagoon_sync_model.calculate_valuation(state)

    # 2. Preview the refresh and prove a failed valuation saves no corrections.
    failing_quote = MagicMock(side_effect=TimeoutError("valuation quote unavailable"))
    setup_routing = MagicMock(return_value=(None, object(), failing_quote))
    monkeypatch.setattr(PandasTraderRunner, "setup_routing", setup_routing)
    blocks = (lagoon_sync_model.web3.eth.block_number, web3_dest.eth.block_number)
    with patch.dict(os.environ, environment, clear=True):
        cli.main(args=["correct-accounts", "--dry-run"], standalone_mode=False)
    assert f"Would refresh stale Lagoon valuations for positions [{position.position_id}]" in capsys.readouterr().out
    assert state_file.read_bytes() == stale_state
    setup_routing.assert_not_called()
    # A priced refresh happens after ordinary corrections are calculated.
    # Give the failed run a genuine reserve discrepancy to keep out of the save.
    state.portfolio.get_default_reserve_position().quantity += Decimal(1000)
    state.write_json_file(state_file)
    uncorrected_state = state_file.read_bytes()
    with patch.dict(os.environ, environment, clear=True), pytest.raises(InvalidValuationOutput, match="valuation quote unavailable"):
        cli.main(args=["correct-accounts"], standalone_mode=False)
    assert state_file.read_bytes() == uncorrected_state

    # 3. Run plain correct-accounts and verify a fresh mark and unchanged history.
    state_file.write_bytes(stale_state)
    setup_routing.return_value = (None, object(), CctpBridgeValuationModel())
    with patch.dict(os.environ, environment, clear=True), pytest.raises(SystemExit) as result:
        cli.main(args=["correct-accounts"])
    assert result.value.code == 0
    refreshed = State.read_json_file(state_file)
    refreshed_position = refreshed.portfolio.get_position_by_id(position.position_id)
    assert refreshed_position.get_last_valued_at() == wall_clock
    assert refreshed_position.trades == position.trades
    assert refreshed_position.get_quantity() == position.get_quantity()
    assert refreshed.sync.accounting.balance_update_refs == state.sync.accounting.balance_update_refs
    assert lagoon_sync_model.calculate_valuation(refreshed) == pytest.approx(10_000)
    assert (lagoon_sync_model.web3.eth.block_number, web3_dest.eth.block_number) == blocks

    setup_routing.reset_mock()
    with patch.dict(os.environ, environment, clear=True), pytest.raises(SystemExit) as result:
        cli.main(args=["correct-accounts"])
    assert result.value.code == 0
    setup_routing.assert_not_called()
