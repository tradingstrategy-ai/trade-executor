"""Upshift through public CLI commands, real Lagoon custody and persisted state."""

import datetime
import json
import os
from collections.abc import Iterator
from decimal import Decimal
from functools import partial
from pathlib import Path

import pytest
from eth_account import Account
from eth_typing import HexAddress
from eth_defi.erc_4626.classification import create_vault_instance_autodetect
from eth_defi.erc_4626.vault_protocol.lagoon.vault import LagoonVault
from eth_defi.erc_4626.vault_protocol.upshift.deposit_redeem import UpshiftMultiAssetDepositManager
from eth_defi.hotwallet import HotWallet
from eth_defi.provider.anvil import fund_erc20_on_anvil, make_anvil_custom_rpc_request, mine, set_balance
from eth_defi.provider.receipt import wait_for_transaction_receipt_robust
from eth_defi.testing.anvil_fork_pool import AnvilForkPool
from eth_defi.testing.evm_snapshot_fixture import evm_snapshot_revert
from eth_defi.testing.fork_blocks import ETHEREUM_MIDNIGHT_BLOCK
from eth_defi.token import USDC_NATIVE_TOKEN, fetch_erc20_details
from eth_defi.vault.base import VaultSpec
from pytest import MonkeyPatch, TempPathFactory
from typer.main import get_command
from web3 import Web3

from tradeexecutor.cli.main import app
from tradeexecutor.cli.bootstrap import resolve_deployment_file
from tradeexecutor.cli.commands import perform_test_trade as perform_test_trade_command
from tradeexecutor.cli.testtrade import make_test_trade
from tradeexecutor.ethereum.execution import EthereumExecution
from tradeexecutor.ethereum.lagoon.tx import LagoonTransactionBuilder
from tradeexecutor.ethereum.vault.gas_preflight import get_fee_cap, simulate_ordered_calls
from tradeexecutor.ethereum.vault.vault_routing import VaultRouting
from tradeexecutor.state.state import State, UncleanState
from tradeexecutor.state.trade import TradeExecution, TradeStatus, TradeType
from tradeexecutor.strategy.execution_context import unit_test_execution_context
from tradeexecutor.strategy.execution_model import ExecutionModel
from tradeexecutor.strategy.pandas_trader.trading_universe_input import CreateTradingUniverseInput
from tradeexecutor.strategy.pricing_model import PricingModel
from tradeexecutor.strategy.strategy_module import read_strategy_module
from tradeexecutor.strategy.universe_model import UniverseOptions

JSON_RPC_ETHEREUM = os.environ.get("JSON_RPC_ETHEREUM")
DATA_KEYS = {name: os.environ.get(name) for name in ("TRADING_STRATEGY_API_KEY", "VAULT_PRO_API_KEY")}
STRATEGY_FILE = Path(__file__).resolve().parents[2] / "strategies/test_only/upshift.py"
SENTORA = "0x74aD2F789Ed583DBd141bbdafC673fE1F033718b"
NEMO = "0x955256B31097dDf47a9E47A95aDfDFB4460D8522"
CORE = "0xE9B725010A9E419412ed67d0fA5f3A5f40159D32"
#: Ethereum base fee in wei at the 5 December 2026 nUSDC redemption attempt, issue #1749.
INCIDENT_BASE_FEE = 17_960_000_000
#: Hot wallet balance in wei at the same attempt.
INCIDENT_SIGNER_BALANCE = 177_085_000_000_000_000
#: Lagoon module and Safe allowance ECO added to every wrapped call.
INCIDENT_EXTRA_GNOSIS_GAS = 500_000
pytestmark = [pytest.mark.skipif(not JSON_RPC_ETHEREUM, reason="JSON_RPC_ETHEREUM required"), pytest.mark.xdist_group("fork:ethereum:midnight")]


@pytest.fixture(scope="module")
def runtime(anvil_fork_pool: AnvilForkPool, tmp_path_factory: TempPathFactory) -> tuple[dict[str, str], Web3]:
    """Deploy and subscribe to Lagoon once using the normal public commands."""
    launch = anvil_fork_pool.get_launch(JSON_RPC_ETHEREUM, ETHEREUM_MIDNIGHT_BLOCK)
    web3 = anvil_fork_pool.get_web3(JSON_RPC_ETHEREUM, ETHEREUM_MIDNIGHT_BLOCK)
    root = tmp_path_factory.mktemp("upshift-cli")
    wallet = HotWallet.create_for_testing(web3, test_account_n=8, eth_amount=10)
    governance = HotWallet.create_for_testing(web3, test_account_n=7, eth_amount=1)
    token = fetch_erc20_details(web3, USDC_NATIVE_TOKEN[1])
    fund_erc20_on_anvil(web3, token.address, wallet.address, token.convert_to_raw(Decimal(500)))
    environment = {
        "PATH": os.environ["PATH"], "EXECUTOR_ID": "upshift-cli", "NAME": "Upshift CLI",
        "STRATEGY_FILE": str(STRATEGY_FILE), "STATE_FILE": str(root / "state.json"),
        "VAULT_RECORD_FILE": str(root / "record.txt"), "PRIVATE_KEY": Web3.to_hex(wallet.private_key),
        "JSON_RPC_ETHEREUM": launch.json_rpc_url, "ASSET_MANAGEMENT_MODE": "lagoon",
        "UNIT_TESTING": "true", "SIMULATE": "false", "LOG_LEVEL": "disabled",
        "CONFIRMATION_BLOCK_COUNT": "1", "MIN_GAS_BALANCE": "0.001", "GAS_BALANCE_WARNING_LEVEL": "0",
        "TRADING_STRATEGY_API_KEY": "secret-token:unused-static-universe", "CACHE_PATH": str(root / "cache"),
        "MAX_CYCLES": "1", "TRADE_IMMEDIATELY": "true", "POSITION_TRIGGER_CHECK_MINUTES": "0",
        "STATS_REFRESH_MINUTES": "0", "VISUALISATION": "false", "CHECK_ACCOUNTS": "true",
        "LAGOON_MAX_SETTLEMENT_AMOUNT": "5000",
    }
    cli = get_command(app)
    with MonkeyPatch.context() as patch:
        patch.setattr(os, "environ", environment.copy())
        cli.main(args=["lagoon-deploy-vault", "--fund-name", "Upshift CLI", "--fund-symbol", "UCLI", "--multisig-owners", governance.address, "--performance-fee", "0", "--management-fee", "0"], standalone_mode=False)
        deployment = json.loads((root / "upshift-cli.deployment.json").read_text())["deployments"]["ethereum"]
        environment.update(VAULT_ADDRESS=deployment["vault_address"], VAULT_ADAPTER_ADDRESS=deployment["module_address"])
        patch.setattr(os, "environ", environment.copy())
        cli.main(args=["init"], standalone_mode=False)
        cli.main(args=["lagoon-first-deposit", "--deposit-amount", "400"], standalone_mode=False)
        cli.main(args=["lagoon-settle"], standalone_mode=False)
    return environment, web3


@pytest.fixture()
def environment(runtime: tuple[dict[str, str], Web3], anvil_fork_pool: AnvilForkPool, monkeypatch: MonkeyPatch) -> Iterator[dict[str, str]]:
    """Restore the fork and the authoritative executor state after each case."""
    env, web3 = runtime
    state_path = Path(env["STATE_FILE"])
    saved = state_path.read_bytes()
    monkeypatch.setattr(os, "environ", env.copy())
    with_snapshot = evm_snapshot_revert(anvil_fork_pool.get_launch(JSON_RPC_ETHEREUM, ETHEREUM_MIDNIGHT_BLOCK))
    next(with_snapshot)
    try:
        yield env
    finally:
        state_path.write_bytes(saved)
        next(with_snapshot, None)


@pytest.mark.parametrize("address", [SENTORA, CORE])
def test_upshift_perform_test_trade(environment: dict[str, str], runtime: tuple[dict[str, str], Web3], address: HexAddress) -> None:
    """Exercise both contract families through the guarded public command.

    1. Invoke perform-test-trade against a real deployed Lagoon Safe.
    2. Reload state and verify exact request/payout accounting and no escrow.
    """
    # 1. Invoke perform-test-trade against a real deployed Lagoon Safe.
    cli = get_command(app)
    cli.main(args=["perform-test-trade", "--pair", f"(ethereum, {address})", "--amount", "10", "--no-test-short"], standalone_mode=False)
    # 2. Reload state and verify exact request/payout accounting and no escrow.
    state = State.read_json_file(Path(environment["STATE_FILE"]))
    assert not state.portfolio.open_positions and not state.portfolio.frozen_positions
    trades = list(state.portfolio.get_all_trades())
    assert len(trades) == 2 and all(trade.is_success() for trade in trades)
    assert state.portfolio.get_cash() == pytest.approx(399.999999, rel=0, abs=0.0000001)
    web3 = runtime[1]
    external = create_vault_instance_autodetect(web3, address)
    lagoon = LagoonVault(web3, VaultSpec(1, environment["VAULT_ADDRESS"]))
    assert external.share_token.fetch_raw_balance_of(lagoon.safe_address) == 0
    assert external.denomination_token.fetch_balance_of(lagoon.safe_address) == Decimal("399.999999")


def test_upshift_pending_resume(environment: dict[str, str], runtime: tuple[dict[str, str], Web3], monkeypatch: MonkeyPatch) -> None:
    """Resume one saved queue request without submitting a duplicate withdrawal.

    1. Deposit and request through the public CLI with time advancement disabled.
    2. Refuse account correction with a queued or unparsed request, then repeat close-only with the same identity.
    3. Recover through start with one saved-state sweep per phase, then repeat safely.
    """
    # 1. Deposit and request through the public CLI with time advancement disabled.
    cli = get_command(app)
    args = ["perform-test-trade", "--pair", f"(ethereum, {SENTORA})", "--no-test-short"]
    cli.main(args=args + ["--amount", "10", "--buy-only"], standalone_mode=False)
    # The older single-chain writer omits Safe metadata. Both public account
    # commands must still resolve custody from the actual Lagoon contract.
    artefact = resolve_deployment_file(environment["EXECUTOR_ID"], environment["STATE_FILE"])
    original_artefact = artefact.read_bytes()
    deployed = json.loads(original_artefact)["deployments"]["ethereum"]
    artefact.write_text(json.dumps({"multichain": False, "deployments": {"ethereum": {key: deployed[key] for key in ("vault_address", "module_address", "is_satellite")}}}))
    for command in ("check-accounts", "correct-accounts"):
        try:
            cli.main(args=[command], standalone_mode=False)
        except SystemExit as completed:
            assert completed.code == 0
    artefact.write_bytes(original_artefact)
    # Disable fork time advancement to exercise persisted pending-state resume.
    monkeypatch.setattr(perform_test_trade_command, "make_test_trade", partial(make_test_trade, force_async_settlement_on_anvil=False))
    cli.main(args=args + ["--close-only"], standalone_mode=False)
    path = Path(environment["STATE_FILE"])
    pending = State.read_json_file(path)
    sell = next(t for t in pending.portfolio.get_all_trades() if t.is_sell())
    assert sell.get_status() is TradeStatus.vault_settlement_pending
    request = sell.other_data["vault_request_tx_hash"]
    # 2. Refuse account correction with a queued or unparsed request, then repeat close-only with the same identity.
    saved = path.read_bytes()
    for parsed in (True, False):
        if not parsed:
            # The actual request is already mined. Reproduce a crash before
            # its ticket was parsed, retaining the original signed request.
            # Generic correction must refuse both sides of this crash window.
            sell.vault_settlement_pending_at = None
            sell.other_data = {}
            path.write_text(pending.to_json_safe())
        unchecked = path.read_bytes()
        for command in ("check-accounts", "correct-accounts"):
            with pytest.raises((UncleanState, SystemExit)) as error:
                cli.main(args=[command], standalone_mode=False)
            if isinstance(error.value, SystemExit):
                assert error.value.code == 1
            assert path.read_bytes() == unchecked
        path.write_bytes(saved)
    pending = State.read_json_file(path)
    sell = pending.portfolio.get_trade_by_id(sell.trade_id)
    # A changed live queue setting cannot invalidate the saved request.
    with monkeypatch.context() as changed_queue:
        changed_queue.setattr(UpshiftMultiAssetDepositManager, "has_synchronous_redemption", lambda self: True)
        cli.main(args=args + ["--close-only"], standalone_mode=False)
    assert len(list(State.read_json_file(path).portfolio.get_all_trades())) == 2
    # 3. Recover through start with one saved-state sweep per phase, then repeat safely.
    manager = create_vault_instance_autodetect(runtime[1], SENTORA).get_deposit_manager()
    ticket = manager.reconstruct_redemption_ticket(sell.other_data)
    manager.force_settle(ticket)
    batch = manager.vault.upshift_contract.functions.processAllClaimsByDate(ticket.year, ticket.month, ticket.day, 1).transact({"from": runtime[1].eth.accounts[0]})
    assert wait_for_transaction_receipt_robust(runtime[1], batch)["status"] == 1
    # Remote Hypersync cannot index new fork transactions. Substitute only its
    # lookup result; real batch execution and native receipt validation remain.
    monkeypatch.setattr(type(manager), "fetch_completed_redemption_tx_hash", lambda self, queued: batch)
    sweeps: list[str] = []
    original_resolver = ExecutionModel.resolve_pending_vault_settlements

    def observe_sweep(model: ExecutionModel, state: State, ts: datetime.datetime, pricing_model: PricingModel | None = None) -> list[TradeExecution]:
        """Observe startup/tick ordering while preserving real claim execution."""
        assert callable(model._pre_broadcast_state_sync_callback)
        sweeps.append("startup" if pricing_model is None else "tick")
        return original_resolver(model, state=state, ts=ts, pricing_model=pricing_model)

    with monkeypatch.context() as startup_patch:
        startup_patch.setattr(ExecutionModel, "resolve_pending_vault_settlements", observe_sweep)
        cli.main(args=["start"], standalone_mode=False)
    assert sweeps == ["startup", "tick"]
    cli.main(args=args + ["--close-only"], standalone_mode=False)
    state = State.read_json_file(path)
    trades = list(state.portfolio.get_all_trades())
    assert len(trades) == 2 and all(t.is_success() for t in trades)
    assert trades[-1].other_data["vault_request_tx_hash"] == request
    assert state.portfolio.get_cash() == pytest.approx(399.999999, rel=0, abs=0.0000001)


def test_upshift_redemption_gas_is_sized_by_ordered_simulation(environment: dict[str, str], runtime: tuple[dict[str, str], Web3]) -> None:
    """Reproduce issue #1749: a fixed gas limit blocked an affordable Safe redemption.

    ECO's Ethereum nUSDC exit signed the Safe's share approval and the dependent
    ``requestRedeem`` with 15,500,000 gas each. At an 18 gwei base fee the node
    refused the approval, because 0.177 ETH could not cover that limit times the
    fee cap, although both calls used about 375,000 gas. Sentora is an Upshift
    multi-asset vault with the same approval and request calls. A regression
    would again strand a signed, unbroadcastable approval in trade state.

    1. Deposit into Sentora through the public command, so the real Safe holds shares.
    2. Raise the base fee to the incident level and build the executor with the vault router.
    3. Check the request reverts alone but succeeds when simulated after the approval.
    4. With a balance below the verified budget, execute the redemption and a buy it funds,
       and verify both expire with nothing reserved, signed or sent.
    5. With the incident balance, show the old fixed limit is rejected by the node.
    6. Execute the redemption again and verify it is sent with the verified limits and fee caps.
    """
    # 1. Deposit into Sentora through the public command, so the real Safe holds shares.
    cli = get_command(app)
    cli.main(args=["perform-test-trade", "--pair", f"(ethereum, {SENTORA})", "--amount", "10", "--no-test-short", "--buy-only"], standalone_mode=False)
    web3 = runtime[1]
    state = State.read_json_file(Path(environment["STATE_FILE"]))
    position = next(iter(state.portfolio.open_positions.values()))
    reserve_position = state.portfolio.get_default_reserve_position()
    reserve = reserve_position.asset

    # 2. Raise the base fee to the incident level and build the executor with the vault router.
    make_anvil_custom_rpc_request(web3, "anvil_setNextBlockBaseFeePerGas", [hex(INCIDENT_BASE_FEE)])
    mine(web3)
    hot_wallet = HotWallet(Account.from_key(environment["PRIVATE_KEY"]))
    hot_wallet.sync_nonce(web3)
    lagoon = LagoonVault(web3, VaultSpec(1, environment["VAULT_ADDRESS"]), trading_strategy_module_address=environment["VAULT_ADAPTER_ADDRESS"])
    tx_builder = LagoonTransactionBuilder(lagoon, hot_wallet, extra_gnosis_gas=INCIDENT_EXTRA_GNOSIS_GAS)
    universe = read_strategy_module(STRATEGY_FILE).create_trading_universe(CreateTradingUniverseInput(
        client=None, timestamp=None, parameters=None, execution_context=unit_test_execution_context,
        execution_model=None, universe_options=UniverseOptions(),
    ))
    core_pair = next(pair for pair in universe.iterate_pairs() if pair.pool_address.lower() == CORE.lower())
    execution = EthereumExecution(tx_builder, mainnet_fork=True, confirmation_block_count=0)
    routing = VaultRouting(reserve.address)
    routing_state = routing.create_routing_state(universe, execution.get_routing_state_details())
    ts = datetime.datetime(2026, 12, 5)

    # 3. Check the request reverts alone but succeeds when simulated after the approval.
    sentora = create_vault_instance_autodetect(web3, SENTORA)
    request = sentora.get_deposit_manager().create_redemption_request(owner=lagoon.safe_address, shares=position.get_quantity())
    approval, redeem = request.funcs
    assert approval.fn_name == "approve" and redeem.fn_name == "requestRedeem"
    suggestion = tx_builder.fetch_gas_price_suggestion()
    unlimited = {hot_wallet.address: 10**30}
    alone = simulate_ordered_calls(web3, [tx_builder.get_simulation_call(redeem)], [15_500_000], suggestion, unlimited)
    ordered = simulate_ordered_calls(web3, [tx_builder.get_simulation_call(f) for f in (approval, redeem)], [15_500_000] * 2, suggestion, unlimited)
    assert not alone[0].success
    assert all(result.success for result in ordered)

    # 4. With a balance below the verified budget, execute the redemption and a buy it funds,
    #    and verify both expire with nothing reserved, signed or sent.
    low_balance = Web3.to_wei("0.001", "ether")
    set_balance(web3, hot_wallet.address, low_balance)
    nonce = web3.eth.get_transaction_count(hot_wallet.address)
    cash = reserve_position.quantity
    _, refused_sell, _ = state.create_trade(ts, position.pair, -position.get_quantity(), None, 1.0, TradeType.rebalance, reserve, 1.0, slippage_tolerance=0.01)
    _, funded_buy, _ = state.create_trade(ts, core_pair, None, Decimal(5), 1.0, TradeType.rebalance, reserve, 1.0, slippage_tolerance=0.01)
    execution.execute_trades(ts, state, [refused_sell, funded_buy], routing, routing_state)
    assert refused_sell.get_status() == funded_buy.get_status() == TradeStatus.expired
    assert refused_sell.blockchain_transactions == funded_buy.blockchain_transactions == []
    assert "Nothing was signed" in refused_sell.other_data["execution_preflight_reason"]
    assert "refused vault redemption" in funded_buy.other_data["execution_preflight_reason"]
    refused_plan = refused_sell.other_data["vault_gas_preflight"]
    assert not refused_plan["verified"] and refused_plan["simulated_gas_used"]
    assert int(refused_plan["required_wei"]) > low_balance
    assert reserve_position.quantity == cash
    assert web3.eth.get_transaction_count(hot_wallet.address) == nonce == hot_wallet.current_nonce

    # 5. With the incident balance, show the old fixed limit is rejected by the node.
    set_balance(web3, hot_wallet.address, INCIDENT_SIGNER_BALANCE)
    old_limit = routing.vault_interaction_gas_limit + INCIDENT_EXTRA_GNOSIS_GAS
    assert old_limit * get_fee_cap(suggestion) > INCIDENT_SIGNER_BALANCE
    old_approval = tx_builder.sign_transaction(sentora.share_token.contract, approval, gas_limit=routing.vault_interaction_gas_limit, gas_price_suggestion=suggestion, asset_deltas=[])
    with pytest.raises(Exception, match="(?i)insufficient funds"):
        web3.eth.send_raw_transaction(old_approval.signed_bytes)
    # The rejected transaction never used its nonce.
    hot_wallet.current_nonce = nonce

    # 6. Execute the redemption again and verify it is sent with the verified limits and fee caps.
    _, sell, _ = state.create_trade(ts, position.pair, -position.get_quantity(), None, 1.0, TradeType.rebalance, reserve, 1.0, slippage_tolerance=0.01)
    execution.execute_trades(ts, state, [sell], routing, routing_state)
    plan = sell.other_data["vault_gas_preflight"]
    assert plan["verified"] and int(plan["required_wei"]) <= INCIDENT_SIGNER_BALANCE
    assert all(limit < 1_000_000 for limit in plan["gas_limits"])
    assert [tx.details["gas"] for tx in sell.blockchain_transactions] == plan["gas_limits"]
    assert all(tx.details["maxFeePerGas"] == int(plan["fee_cap_wei"]) for tx in sell.blockchain_transactions)
    assert all(tx.is_success() for tx in sell.blockchain_transactions)
    assert sell.get_status() in (TradeStatus.vault_settlement_pending, TradeStatus.success)
    assert sentora.share_token.fetch_raw_balance_of(lagoon.safe_address) == 0


@pytest.mark.skipif(not all(DATA_KEYS.values()), reason="Vault metadata API credentials required")
@pytest.mark.parametrize("vault_address", [SENTORA, NEMO])
def test_upshift_vault_test_trade(environment: dict[str, str], tmp_path: Path, monkeypatch: MonkeyPatch, vault_address: HexAddress) -> None:
    """Run the standalone command with real metadata and guarded fork execution.

    1. Load the actual licensed vault catalogue and select Sentora or NEMO.
    2. Execute the public simulation command with real contract settlement.
    3. Check the machine-readable report proves a completed round trip.
    """
    # 1. Load the actual licensed vault catalogue and select Sentora or NEMO.
    for name, value in DATA_KEYS.items():
        monkeypatch.setenv(name, value)
    report = tmp_path / "report.json"
    # 2. Execute the public simulation command with real contract settlement.
    get_command(app).main(args=["vault-test-trade", "--state-file", str(tmp_path / "standalone-state.json"), "--auto-simulated", "--settle-async-on-anvil", "--vault-id", f"1-{vault_address}", "--amount", "10", "--simulation-fork-block", f"1:{ETHEREUM_MIDNIGHT_BLOCK}", "--simulation-fork-block-reference", "deps/web3-ethereum-defi/eth_defi/testing/fork_blocks.py", "--report-json", str(report)], standalone_mode=False)
    # 3. Check the machine-readable report proves a completed round trip.
    result = json.loads(report.read_text())
    rows = result["results"] if isinstance(result, dict) else result
    assert len(rows) == 1
    assert rows[0]["result"] == "success_simulated"
