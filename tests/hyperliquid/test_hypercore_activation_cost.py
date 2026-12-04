"""Test P8: Activation cost single-deduction behaviour.

Verifies that:
1. Activation cost is only deducted from the first buy trade in a cycle.
2. Activation cost is stored per-trade in trade.other_data.
3. Settlement reads the per-trade value, not a stale instance variable.
"""

import datetime
import logging
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from eth_abi import encode
from eth_account import Account
from eth_defi.abi import get_deployed_contract
from eth_defi.compat import native_datetime_utc_now
from eth_defi.erc_4626.vault_protocol.lagoon.vault import LagoonSatelliteVault
from eth_defi.hotwallet import HotWallet
from eth_defi.hyperliquid import evm_escrow
from eth_defi.hyperliquid.api import UserVaultEquity
from eth_defi.hyperliquid.core_writer import CORE_DEPOSIT_WALLET, SPOT_DEX, get_core_deposit_wallet_contract
from eth_defi.token import USDC_NATIVE_TOKEN
from hexbytes import HexBytes
from web3 import Web3
from web3.providers import BaseProvider

from tradeexecutor.ethereum.vault.hypercore_routing import (
    HypercoreVaultRouting,
    HypercoreWithdrawalPreflightError,
    calculate_hypercore_bridge_fee,
    compute_spot_to_evm_withdrawal_amount,
    HYPERCORE_FULL_CLOSE_MIN_REMAINDER_RAW,
    usdc_to_raw,
)
from tradeexecutor.state.trade import TradeFlag
from tradeexecutor.strategy.dust import get_hypercore_withdrawal_safety_margin


def _make_routing(simulate=True):
    """Create a HypercoreVaultRouting with mocked dependencies."""
    routing = object.__new__(HypercoreVaultRouting)
    routing.web3 = MagicMock()
    routing.lagoon_vault = MagicMock()
    routing.lagoon_vault.safe_address = "0xSAFE"
    routing.deployer = MagicMock()
    routing.chain_id = 999
    routing.is_testnet = False
    routing.simulate = simulate
    routing.reserve_token_address = "0xusdc"
    routing._session = MagicMock()
    routing.allowed_intermediary_pairs = {}
    return routing


def _make_trade(planned_reserve=Decimal("100.0"), is_buy=True):
    trade = MagicMock()
    trade.is_buy.return_value = is_buy
    trade.is_vault.return_value = True
    trade.get_planned_reserve.return_value = planned_reserve
    trade.trade_id = 1
    trade.planned_price = 1
    trade.planned_quantity = planned_reserve if is_buy else -planned_reserve
    trade.closing = False
    trade.flags = set()
    trade.blockchain_transactions = []
    trade.other_data = {}
    trade.bridge_fee_asset = None
    trade.bridge_fee_amount = None
    trade.bridge_fee_usd = None
    trade.account_activation_fee_usd = None
    trade.hypercore_cost_data_complete = False
    trade.slippage_tolerance = None
    trade.pair = MagicMock()
    trade.pair.pool_address = "0xVAULT"
    trade.pair.other_data = {"vault_protocol": "hypercore"}
    return trade


def _make_routing_state():
    rs = MagicMock()
    # Ensure routing doesn't try to replace deployer/vault from routing_state
    del rs.tx_builder
    return rs


@pytest.mark.parametrize("activation_times_out", [False, True], ids=["activated", "timeout"])
def test_first_hypercore_buy_from_satellite(monkeypatch: pytest.MonkeyPatch, activation_times_out: bool) -> None:
    """Run the live activation branch on a satellite Safe with no Lagoon vault contract.

    The missing contract stopped the first buy after cash reached the satellite.

    1. Supply the HyperEVM Safe and signer through the routing state's transaction builder.
    2. Run the first buy with the real activation helper and offline RPC responses.
    3. Check activation precedes deposit signing, or that a timeout prevents it.
    4. Prepare a subsequent buy for the already active Safe without another activation.
    """
    # 1. Supply the HyperEVM Safe and signer through the routing state's transaction builder.
    # ECO's first Bunny buy used this Safe-only custody type. A mocked vault
    # could conceal the missing vault_contract attribute that stopped v1487.
    web3 = Web3(BaseProvider())  # Use an offline provider for local ABI encoding.
    monkeypatch.setattr(type(web3.eth), "chain_id", 999)
    safe = Web3.to_checksum_address("0x" + "11" * 20)
    module = Web3.to_checksum_address("0x" + "22" * 20)
    vault = LagoonSatelliteVault(web3, safe, module)
    monkeypatch.setattr(LagoonSatelliteVault, "trading_strategy_module_version", "v0.6")
    satellite_wallet = HotWallet(Account.create())
    broadcast = MagicMock(side_effect=[HexBytes("0x01"), HexBytes("0x02")])
    monkeypatch.setattr(satellite_wallet, "transact_and_broadcast_with_contract", broadcast)
    routing_state = SimpleNamespace(tx_builder=SimpleNamespace(vault=vault, hot_wallet=satellite_wallet))
    routing = _make_routing(simulate=False)
    routing.web3 = web3
    routing.reserve_token_address = USDC_NATIVE_TOKEN[999]
    deposit_wallet = get_core_deposit_wallet_contract(web3, CORE_DEPOSIT_WALLET[999])
    sent_deposit_transactions = 0
    starting_balance = Decimal("100")
    trade = _make_trade(planned_reserve=starting_balance)

    def read_contract(tx: dict, *_args, **_kwargs) -> bytes:
        """Return approval permissions and activation state without a network."""
        if tx["to"] == evm_escrow.CORE_USER_EXISTS_ADDRESS:
            assert HexBytes(tx["data"]) == encode(["address"], [safe])
            return encode(["bool"], [broadcast.call_count == 2 and not activation_times_out])
        assert tx["to"] == module
        fn, args = vault.trading_strategy_module.decode_function_input(tx["data"])
        expected_guard_args = {
            "isAllowedApprovalDestination": [deposit_wallet.address],
            "isAllowedReceiver": [safe],
        }
        assert list(args.values()) == expected_guard_args[fn.fn_name]
        return encode(["bool"], [True])

    def get_pending_nonce(address: str, block: str) -> int:
        """Return the number of activation and deposit transactions sent."""
        assert address == satellite_wallet.address
        assert block == "pending"
        return broadcast.call_count + sent_deposit_transactions

    # 2. Run the first buy with the real activation helper and offline RPC responses.
    # Keep activate_account real. The simulated round trip skips activation,
    # and the activation-cost unit tests mock the helper that failed here.
    monkeypatch.setattr(web3.eth, "call", read_contract)
    monkeypatch.setattr(web3.eth, "get_transaction_count", get_pending_nonce)
    monkeypatch.setattr(type(web3.eth), "gas_price", 100_000_000)
    monkeypatch.setattr(type(web3.eth), "max_priority_fee", 10_000_000)
    monkeypatch.setattr(web3.eth, "get_block", lambda _: {"baseFeePerGas": 100_000_000})
    monkeypatch.setattr(evm_escrow, "fetch_spot_clearinghouse_state", lambda *a, **kw: SimpleNamespace(evm_escrows=[]))
    # Model successful EVM receipts in both cases. Drive the timeout without
    # waiting for wall-clock time, and skip the unrelated account-mode lookup.
    monkeypatch.setattr(evm_escrow, "assert_transaction_success_with_explanation", MagicMock())
    sleep = MagicMock()
    monkeypatch.setattr(evm_escrow, "time", SimpleNamespace(time=lambda: 61 if sleep.called else 0, sleep=sleep))
    monkeypatch.setattr(routing, "_log_account_mode", MagicMock())
    monkeypatch.setattr(routing, "_fetch_safe_spot_free_usdc_balance", lambda: Decimal("1") if broadcast.call_count == 2 else Decimal("0"))
    monkeypatch.setattr(routing, "_fetch_safe_evm_usdc_balance", lambda: usdc_to_raw(starting_balance) - 2_000_000)

    # 3. Check activation precedes deposit signing, or that a timeout prevents it.
    state = MagicMock()
    if activation_times_out:
        # Two successful EVM receipts alone cannot establish HyperCore activation.
        # No vault deposit may be signed until the precompile confirms it.
        with pytest.raises(TimeoutError, match="was not activated"):
            routing.setup_trades(state, routing_state, [trade])
        assert broadcast.call_count == 2
        assert trade.blockchain_transactions == []
        return

    routing.setup_trades(state, routing_state, [trade])
    assert broadcast.call_count == 2
    # Inspect the real helper's guarded calls before checking the signed deposit.
    activation_approval, activation_deposit = [call.args[0] for call in broadcast.call_args_list]
    assert activation_approval.address == activation_deposit.address == module
    usdc = get_deployed_contract(web3, "centre/ERC20.json", USDC_NATIVE_TOKEN[999])
    assert activation_approval.args[0] == usdc.address
    fn, args = usdc.decode_function_input(activation_approval.args[1])
    assert fn.fn_name == "approve"
    assert list(args.values()) == [deposit_wallet.address, 2_000_000]
    assert activation_deposit.args[0] == deposit_wallet.address
    fn, args = deposit_wallet.decode_function_input(activation_deposit.args[1])
    assert fn.fn_name == "depositFor"
    assert list(args.values()) == [safe, 2_000_000, SPOT_DEX]
    assert trade.other_data["hypercore_activation_cost_raw"] == 2_000_000
    assert "hypercore_capped_deposit_raw" not in trade.other_data
    assert trade.account_activation_fee_usd == pytest.approx(1)
    approval, deposit = trade.blockchain_transactions
    # Activation consumed the first two nonces on the satellite signer.
    assert [approval.nonce, deposit.nonce] == [2, 3]
    assert approval.from_address == deposit.from_address == satellite_wallet.address
    assert approval.contract_address == deposit.contract_address == module
    module_contract = vault.trading_strategy_module
    _, approval_args = module_contract.decode_function_input(approval.details["data"])
    _, deposit_args = module_contract.decode_function_input(deposit.details["data"])
    approval_target, _, _ = approval_args.values()
    deposit_target, deposit_data, _ = deposit_args.values()
    assert approval_target == USDC_NATIVE_TOKEN[999]
    assert deposit_target == deposit_wallet.address
    fn, args = deposit_wallet.decode_function_input(deposit_data)
    assert fn.fn_name == "deposit"
    # The first deposit fits the funded balance after the Safe spends 2 USDC
    # on activation, even though only 1 USDC is recorded as the net fee.
    assert list(args.values()) == [98_000_000, SPOT_DEX]
    assert list(args.values())[0] + trade.other_data["hypercore_activation_cost_raw"] == usdc_to_raw(starting_balance)

    # 4. Prepare a subsequent buy for the already active Safe without another activation.
    sent_deposit_transactions = len(trade.blockchain_transactions)
    subsequent = _make_trade(planned_reserve=Decimal("10"))
    routing.setup_trades(state, routing_state, [subsequent])
    assert broadcast.call_count == 2
    assert "hypercore_activation_cost_raw" not in subsequent.other_data
    assert [tx.nonce for tx in subsequent.blockchain_transactions] == [4, 5]


def test_calculate_hypercore_bridge_fee() -> None:
    """Identify protocol-sized HYPE and gas-priced USDC fees without attributing unrelated movement.

    1. Measure a small HYPE balance decrease as the bridge fee.
    2. Fall back to the USDC debit beyond principal when HYPE is unchanged.
    3. Accept HYPE bridge fees up to the 0.05 HYPE ceiling and reject larger movements.
    4. Record the high-base-fee debit from live trade #1598 only with price telemetry.
    5. Reject a larger unrelated USDC debit.
    """
    hype_usd_price = 72.3535

    # 1. Measure a small HYPE balance decrease as the bridge fee.
    assert calculate_hypercore_bridge_fee(
        {"HYPE": Decimal("1"), "USDC": Decimal("10.01")},
        {"HYPE": Decimal("0.9999"), "USDC": Decimal("0.01")},
        Decimal("10"),
        hype_usd_price,
    ) == (Decimal("0.0001"), "HYPE")

    # 2. Fall back to the USDC debit beyond principal when HYPE is unchanged.
    assert calculate_hypercore_bridge_fee(
        {"HYPE": Decimal("0"), "USDC": Decimal("10.01")},
        {"HYPE": Decimal("0"), "USDC": Decimal("0.009")},
        Decimal("10"),
        None,
    ) == (Decimal("0.001"), "USDC")

    # 3. Accept HYPE bridge fees up to the 0.05 HYPE ceiling and reject larger movements.
    assert calculate_hypercore_bridge_fee(
        {"HYPE": Decimal("1"), "USDC": Decimal("10.01")},
        {"HYPE": Decimal("0.95"), "USDC": Decimal("0.01")},
        Decimal("10"),
        hype_usd_price,
    ) == (Decimal("0.05"), "HYPE")
    assert calculate_hypercore_bridge_fee(
        {"HYPE": Decimal("1"), "USDC": Decimal("10.01")},
        {"HYPE": Decimal("0.9499"), "USDC": Decimal("0.01")},
        Decimal("10"),
        hype_usd_price,
    ) is None

    # 4. Record the high-base-fee debit from live trade #1598 only with price telemetry.
    assert calculate_hypercore_bridge_fee(
        {"USDC": Decimal("4452.945985")},
        {"USDC": Decimal("0.1552")},
        Decimal("4452.773475"),
        hype_usd_price,
    ) == (Decimal("0.017310"), "USDC")
    assert calculate_hypercore_bridge_fee(
        {"USDC": Decimal("4452.945985")},
        {"USDC": Decimal("0.1552")},
        Decimal("4452.773475"),
        None,
    ) is None

    # 5. Reject a larger unrelated USDC debit.
    assert calculate_hypercore_bridge_fee(
        {"USDC": Decimal("4456.945985")},
        {"USDC": Decimal("0.1552")},
        Decimal("4452.773475"),
        hype_usd_price,
    ) is None


def test_activation_cost_only_deducted_from_first_buy():
    """Two buy trades in the same cycle: only the first bears activation cost.

    1. Create two buy trades in the same cycle.
    2. Mock activation, its spot-balance fee measurement, and transaction creation.
    3. Verify only the first trade bears the measured fee while both trades persist a spot baseline.
    """
    routing = _make_routing(simulate=False)
    state = MagicMock()
    trade1 = _make_trade(planned_reserve=Decimal("100.0"))
    trade2 = _make_trade(planned_reserve=Decimal("50.0"))

    costs_seen = []

    def capture_cost(trade, activation_cost_raw=0):
        costs_seen.append(activation_cost_raw)
        return [MagicMock()]

    # 1. Create two buy trades in the same cycle.
    # 2. Mock activation, its spot-balance fee measurement, and transaction creation.
    # 3. Verify only the first trade carries the measured fee while both trades persist a spot baseline.
    with patch.object(routing, "_create_deposit_or_withdraw_txs", side_effect=capture_cost):
        with patch.object(
            routing,
            "_fetch_safe_spot_free_usdc_balance",
            side_effect=[Decimal("0"), Decimal("1"), Decimal("1"), Decimal("1")],
        ):
            with patch("tradeexecutor.ethereum.vault.hypercore_routing.is_account_activated", return_value=False):
                with patch("tradeexecutor.ethereum.vault.hypercore_routing.activate_account"):
                    with patch("tradeexecutor.ethereum.vault.hypercore_routing.fetch_user_abstraction_mode", return_value="standard"):
                        routing.setup_trades(state, _make_routing_state(), [trade1, trade2])

    # First buy gets the activation cost, second does not
    assert costs_seen[0] == 2_000_000
    assert costs_seen[1] == 0

    # Only the first trade has activation cost persisted
    assert trade1.other_data.get("hypercore_activation_cost_raw") == 2_000_000
    assert "hypercore_activation_cost_raw" not in trade2.other_data
    assert trade1.account_activation_fee_usd == pytest.approx(1)
    assert trade2.account_activation_fee_usd is None
    assert trade1.other_data.get("hypercore_phase1_spot_baseline_usdc") == "1"
    assert trade2.other_data.get("hypercore_phase1_spot_baseline_usdc") == "1"


def test_activation_cost_not_applied_to_sell():
    """Withdrawal trades never get activation cost deducted."""
    routing = _make_routing(simulate=False)
    state = MagicMock()
    sell_trade = _make_trade(planned_reserve=Decimal("50.0"), is_buy=False)

    costs_seen = []

    def capture_cost(trade, activation_cost_raw=0):
        costs_seen.append(activation_cost_raw)
        return [MagicMock()]

    # 1. Build one sell trade.
    # 2. Simulate an already activated Safe in standard mode.
    # 3. Verify no activation cost is applied.
    with patch.object(routing, "_create_deposit_or_withdraw_txs", side_effect=capture_cost):
        with patch.object(routing, "_fetch_safe_perp_withdrawable_balance", return_value=Decimal("12.345678")):
            with patch("tradeexecutor.ethereum.vault.hypercore_routing.is_account_activated", return_value=True):
                with patch("tradeexecutor.ethereum.vault.hypercore_routing.fetch_user_abstraction_mode", return_value="standard"):
                    routing.setup_trades(state, _make_routing_state(), [sell_trade])

    assert costs_seen[0] == 0
    assert sell_trade.other_data["hypercore_phase1_perp_baseline_usdc"] == "12.345678"


def test_setup_trades_logs_account_mode_without_blocking(caplog):
    """Log Hyperliquid account mode for diagnostics without blocking routing.

    1. Create one buy trade for a live Hypercore routing instance.
    2. Simulate an already activated Safe whose Hyperliquid API mode is unified.
    3. Verify setup still builds the trade and logs the observed mode.
    """
    routing = _make_routing(simulate=False)
    state = MagicMock()
    trade = _make_trade(planned_reserve=Decimal("25.0"))

    # 1. Create one buy trade for a live Hypercore routing instance.
    # 2. Simulate an activated Safe whose Hyperliquid API mode is unified.
    # 3. Verify transaction creation still proceeds and the mode is logged.
    with caplog.at_level(logging.INFO):
        with patch.object(routing, "_create_deposit_or_withdraw_txs", return_value=[MagicMock()]) as create_txs:
            with patch.object(routing, "_fetch_safe_spot_free_usdc_balance", return_value=Decimal("0")):
                with patch("tradeexecutor.ethereum.vault.hypercore_routing.is_account_activated", return_value=True):
                    with patch("tradeexecutor.ethereum.vault.hypercore_routing.fetch_user_abstraction_mode", return_value="unifiedAccount"):
                        routing.setup_trades(state, _make_routing_state(), [trade])

    create_txs.assert_called_once()
    assert any("unifiedAccount" in r.message for r in caplog.records)


def test_setup_trades_tolerates_account_mode_lookup_failure():
    """Treat account mode lookup as diagnostics-only.

    1. Create one buy trade for an already activated Safe.
    2. Simulate the Hyperliquid account-mode API call failing.
    3. Verify setup still builds the trade instead of aborting.
    """
    routing = _make_routing(simulate=False)
    state = MagicMock()
    trade = _make_trade(planned_reserve=Decimal("25.0"))

    # 1. Create one buy trade for an already activated Safe.
    # 2. Simulate an account-mode lookup failure.
    # 3. Verify transaction creation still proceeds.
    with patch.object(routing, "_create_deposit_or_withdraw_txs", return_value=[MagicMock()]) as create_txs:
        with patch.object(routing, "_fetch_safe_spot_free_usdc_balance", return_value=Decimal("0")):
            with patch("tradeexecutor.ethereum.vault.hypercore_routing.is_account_activated", return_value=True):
                with patch("tradeexecutor.ethereum.vault.hypercore_routing.fetch_user_abstraction_mode", side_effect=RuntimeError("boom")):
                    routing.setup_trades(state, _make_routing_state(), [trade])

    create_txs.assert_called_once()


def test_setup_trades_checks_mode_after_activation():
    """Check account mode after activation before building Hypercore trades.

    1. Create one buy trade for an unactivated Safe.
    2. Simulate successful activation and a unified Hyperliquid mode read.
    3. Verify activation runs first and transaction building proceeds afterwards.
    """
    routing = _make_routing(simulate=False)
    state = MagicMock()
    trade = _make_trade(planned_reserve=Decimal("25.0"))

    # 1. Create one buy trade for an unactivated Safe.
    # 2. Simulate successful activation and a unified mode read.
    # 3. Verify the trade is built only after activation completes.
    with patch.object(routing, "_create_deposit_or_withdraw_txs", return_value=[MagicMock()]) as create_txs:
        with patch.object(routing, "_fetch_safe_spot_free_usdc_balance", return_value=Decimal("0")):
            with patch("tradeexecutor.ethereum.vault.hypercore_routing.is_account_activated", return_value=False):
                with patch("tradeexecutor.ethereum.vault.hypercore_routing.activate_account") as activate:
                    with patch("tradeexecutor.ethereum.vault.hypercore_routing.fetch_user_abstraction_mode", return_value="unifiedAccount") as fetch_mode:
                        routing.setup_trades(state, _make_routing_state(), [trade])

    activate.assert_called_once()
    fetch_mode.assert_called_once()
    create_txs.assert_called_once()


def test_setup_trades_stores_pre_phase1_spot_baseline_for_buy():
    """Persist the pre-phase-1 HyperCore spot baseline for later settlement checks.

    1. Create one live buy trade for an already activated Safe.
    2. Mock the pre-phase-1 HyperCore spot read before transaction creation.
    3. Verify setup stores the captured spot baseline in ``trade.other_data``.
    """
    routing = _make_routing(simulate=False)
    state = MagicMock()
    trade = _make_trade(planned_reserve=Decimal("25.0"))

    # 1. Create one live buy trade for an already activated Safe.
    # 2. Mock the pre-phase-1 HyperCore spot read before transaction creation.
    # 3. Verify setup stores the captured spot baseline in trade.other_data.
    with patch.object(routing, "_create_deposit_or_withdraw_txs", return_value=[MagicMock()]):
        with patch.object(routing, "_fetch_safe_spot_free_usdc_balance", return_value=Decimal("12.345678")):
            with patch("tradeexecutor.ethereum.vault.hypercore_routing.is_account_activated", return_value=True):
                with patch("tradeexecutor.ethereum.vault.hypercore_routing.fetch_user_abstraction_mode", return_value="standard"):
                    routing.setup_trades(state, _make_routing_state(), [trade])

    assert trade.other_data["hypercore_phase1_spot_baseline_usdc"] == "12.345678"


def test_create_buy_transactions_split_approve_and_deposit():
    """Build live deposit phase 1 as separate approve and deposit calls.

    1. Create one buy trade for live Hypercore routing.
    2. Mock the new ``eth_defi`` approve and deposit builders plus transaction signing.
    3. Verify routing returns two transactions in the expected order.
    """
    routing = _make_routing(simulate=False)
    trade = _make_trade(planned_reserve=Decimal("25.0"))
    approve_fn = MagicMock()
    deposit_fn = MagicMock()
    approve_tx = MagicMock()
    deposit_tx = MagicMock()

    # 1. Create one buy trade for live Hypercore routing.
    # 2. Mock the Safe EVM USDC balance, approve and deposit builders, and signing.
    # 3. Verify routing returns the two phase-1 transactions in order.
    with patch.object(routing, "_fetch_safe_evm_usdc_balance", return_value=200_000_000):
        with patch("tradeexecutor.ethereum.vault.hypercore_routing.build_hypercore_approve_deposit_wallet_call", return_value=approve_fn) as build_approve:
            with patch("tradeexecutor.ethereum.vault.hypercore_routing.build_hypercore_deposit_to_spot_call", return_value=deposit_fn) as build_deposit:
                with patch.object(routing, "_sign_module_call", side_effect=[approve_tx, deposit_tx]) as sign_call:
                    txs = routing._create_deposit_or_withdraw_txs(trade)

    assert txs == [approve_tx, deposit_tx]
    build_approve.assert_called_once()
    build_deposit.assert_called_once()
    assert sign_call.call_count == 2


def test_create_sell_transactions_build_vault_withdraw_phase1_only():
    """Build live withdrawal phase 1 as a standalone vault-withdraw call.

    This tests a partial sell (no TradeFlag.close), so the planned_reserve
    is used as-is without querying live vault equity.

    1. Create one sell trade for live Hypercore routing with no close flag.
    2. Mock the reusable ``eth_defi`` vault-withdraw builder plus transaction signing.
    3. Verify routing returns one phase-1 transaction for vault -> perp.
    """
    routing = _make_routing(simulate=False)
    trade = _make_trade(planned_reserve=Decimal("25.0"), is_buy=False)
    trade.pair.pool_address = "0x1111111111111111111111111111111111111111"
    # No TradeFlag.close — this is a partial reduction, not a full close.
    trade.flags = set()
    withdraw_fn = MagicMock()
    signed_tx = MagicMock()

    # 1. Create one sell trade for live Hypercore routing with no close flag.
    # 2. Mock the reusable vault-withdraw builder and signing.
    # 3. Verify routing returns exactly one phase-1 withdrawal transaction.
    with patch.object(routing, "_check_live_withdrawal_preconditions") as preflight_check:
        preflight_check.return_value = 25_000_000
        with patch("tradeexecutor.ethereum.vault.hypercore_routing.build_hypercore_withdraw_from_vault_call", return_value=withdraw_fn) as build_withdraw:
            with patch.object(routing, "_sign_module_call", return_value=signed_tx) as sign_call:
                txs = routing._create_deposit_or_withdraw_txs(trade)

    assert txs == [signed_tx]
    preflight_check.assert_called_once_with(
        trade=trade,
        requested_raw=25_000_000,
        vault_address="0x1111111111111111111111111111111111111111",
    )
    build_withdraw.assert_called_once_with(
        routing.lagoon_vault,
        vault_address="0x1111111111111111111111111111111111111111",
        hypercore_usdc_amount=25_000_000,
    )
    sign_call.assert_called_once()


def test_withdrawal_uses_live_equity_on_close():
    """Full close withdrawal uses live vault equity minus safety margin.

    HyperCore's vaultTransfer silently rejects withdrawals exceeding actual
    equity.  When TradeFlag.close is set, the routing queries live equity via
    ``userVaultEquities``, subtracts max(0.5% of live equity, 1.50 USDC)
    to avoid NAV drift rejections, and uses that as the withdrawal amount.

    1. Create a sell trade with TradeFlag.close and planned_reserve slightly
       above actual vault equity (reproducing the production failure).
    2. Mock ``fetch_user_vault_equity`` to return the lower live equity.
    3. Verify the withdrawal tx is built with live equity minus safety margin.
    4. Verify the safe amount is stored in ``trade.other_data`` for settlement.
    """
    routing = _make_routing(simulate=False)
    trade = _make_trade(planned_reserve=Decimal("7.129505"), is_buy=False)
    trade.pair.pool_address = "0x4dec0a851849056e259128464ef28ce78afa27f6"
    trade.flags = {TradeFlag.close}
    withdraw_fn = MagicMock()
    signed_tx = MagicMock()

    # 1. Live equity is slightly below planned_reserve (production scenario).
    live_equity = UserVaultEquity(
        vault_address="0x4dec0a851849056e259128464ef28ce78afa27f6",
        equity=Decimal("7.128756"),
        locked_until=datetime.datetime(2020, 1, 1),
    )
    live_raw = 7_128_756
    expected_withdrawal_raw = live_raw - max(usdc_to_raw(get_hypercore_withdrawal_safety_margin(live_equity.equity)), HYPERCORE_FULL_CLOSE_MIN_REMAINDER_RAW)

    # 2. Mock the equity fetch and tx building.
    with patch("tradeexecutor.ethereum.vault.hypercore_routing.fetch_user_vault_equity", return_value=live_equity):
        with patch.object(routing, "_check_live_withdrawal_preconditions") as preflight_check:
            preflight_check.return_value = expected_withdrawal_raw
            with patch("tradeexecutor.ethereum.vault.hypercore_routing.build_hypercore_withdraw_from_vault_call", return_value=withdraw_fn) as build_withdraw:
                with patch.object(routing, "_sign_module_call", return_value=signed_tx):
                    txs = routing._create_deposit_or_withdraw_txs(trade)

    assert txs == [signed_tx]
    preflight_check.assert_called_once_with(
        trade=trade,
        requested_raw=expected_withdrawal_raw,
        vault_address="0x4dec0a851849056e259128464ef28ce78afa27f6",
    )

    # 3. Verify the withdrawal uses live equity minus safety margin.
    build_withdraw.assert_called_once_with(
        routing.lagoon_vault,
        vault_address="0x4dec0a851849056e259128464ef28ce78afa27f6",
        hypercore_usdc_amount=expected_withdrawal_raw,
    )

    # 4. Verify the safe amount is stored for settlement to read back.
    assert trade.other_data["hypercore_capped_withdrawal_raw"] == expected_withdrawal_raw


def test_full_close_first_stage_keeps_conservative_cash_cap() -> None:
    """Keep the alpha model's cash cap while planning a full accounting close.

    1. Create a flagged full close whose accounting value is 50 USDC but conservative first stage is 8.50 USDC.
    2. Give routing 20 USDC of live equity, which would otherwise permit an 18.50 USDC first withdrawal.
    3. Verify phase 1 requests only 8.50 USDC and persists both conservative and actual amounts.

    Live equity, call building, and signing are mocked to isolate withdrawal amount selection.
    """
    routing = _make_routing(simulate=False)
    trade = _make_trade(planned_reserve=Decimal("50"), is_buy=False)
    trade.flags = {TradeFlag.close, TradeFlag.reduce}
    trade.other_data = {
        "hypercore_first_stage_conservative_reserve_usd": "8.5",
    }
    withdraw_fn = MagicMock()
    signed_tx = MagicMock()
    live_equity = UserVaultEquity(
        vault_address=trade.pair.pool_address,
        equity=Decimal("20"),
        locked_until=datetime.datetime(2020, 1, 1),
    )

    # 1. Create a flagged full close whose accounting value is 50 USDC but conservative first stage is 8.50 USDC.
    with (
        patch(
            "tradeexecutor.ethereum.vault.hypercore_routing.fetch_user_vault_equity",
            return_value=live_equity,
        ),
        patch.object(
            routing,
            "_check_live_withdrawal_preconditions",
            return_value=8_500_000,
        ),
        patch(
            "tradeexecutor.ethereum.vault.hypercore_routing.build_hypercore_withdraw_from_vault_call",
            return_value=withdraw_fn,
        ) as build_withdraw,
        patch.object(routing, "_sign_module_call", return_value=signed_tx),
    ):
        # 2. Give routing 20 USDC of live equity, which would otherwise permit an 18.50 USDC first withdrawal.
        txs = routing._create_deposit_or_withdraw_txs(trade)

    # 3. Verify phase 1 requests only 8.50 USDC and persists both conservative and actual amounts.
    assert txs == [signed_tx]
    build_withdraw.assert_called_once_with(
        routing.lagoon_vault,
        vault_address=trade.pair.pool_address,
        hypercore_usdc_amount=8_500_000,
    )
    assert trade.other_data["hypercore_first_stage_conservative_raw"] == 8_500_000
    assert trade.other_data["hypercore_first_stage_requested_raw"] == 8_500_000


def test_withdrawal_logs_large_equity_mismatch_but_uses_live_amount(caplog):
    """Large planned/live drift should warn loudly but still use live equity.

    1. Create a sell trade with planned_reserve=100 USDC.
    2. Mock live equity at 90 USDC so the planned/live drift breaches the warning threshold.
    3. Verify the withdrawal still uses live equity minus safety margin.
    4. Verify the warning is logged so the operator can inspect the drift.
    """
    routing = _make_routing(simulate=False)
    trade = _make_trade(planned_reserve=Decimal("100.0"), is_buy=False)
    trade.pair.pool_address = "0x1111111111111111111111111111111111111111"
    trade.flags = {TradeFlag.close}
    withdraw_fn = MagicMock()
    signed_tx = MagicMock()

    # 1. Live equity is only 90% of planned — below the 97.5% tolerance.
    live_equity = UserVaultEquity(
        vault_address="0x1111111111111111111111111111111111111111",
        equity=Decimal("90.0"),
        locked_until=datetime.datetime(2020, 1, 1),
    )
    expected_withdrawal_raw = 90_000_000 - max(usdc_to_raw(get_hypercore_withdrawal_safety_margin(live_equity.equity)), HYPERCORE_FULL_CLOSE_MIN_REMAINDER_RAW)

    # Step 2: Mock the live equity so the drift warning path is exercised.
    with caplog.at_level("WARNING"):
        with patch("tradeexecutor.ethereum.vault.hypercore_routing.fetch_user_vault_equity", return_value=live_equity):
            with patch.object(routing, "_check_live_withdrawal_preconditions") as preflight_check:
                preflight_check.return_value = expected_withdrawal_raw
                with patch("tradeexecutor.ethereum.vault.hypercore_routing.build_hypercore_withdraw_from_vault_call", return_value=withdraw_fn) as build_withdraw:
                    with patch.object(routing, "_sign_module_call", return_value=signed_tx):
                        txs = routing._create_deposit_or_withdraw_txs(trade)

    # Step 3: Verify the withdrawal still uses live equity minus safety margin.
    assert txs == [signed_tx]
    preflight_check.assert_called_once_with(
        trade=trade,
        requested_raw=expected_withdrawal_raw,
        vault_address="0x1111111111111111111111111111111111111111",
    )
    build_withdraw.assert_called_once_with(
        routing.lagoon_vault,
        vault_address="0x1111111111111111111111111111111111111111",
        hypercore_usdc_amount=expected_withdrawal_raw,
    )
    assert trade.other_data["hypercore_capped_withdrawal_raw"] == expected_withdrawal_raw

    # Step 4: Verify the warning is logged so the operator can inspect the drift.
    assert any("planned/live drift is large" in record.message for record in caplog.records)


def test_live_withdrawal_preflight_blocks_active_lockup():
    """Live withdrawal preflight must block users still inside lock-up.

    1. Create one live Hypercore sell trade and keep the requested withdrawal below the vault liquidity cap.
    2. Mock Hyperliquid to report an active user lock-up for the Safe.
    3. Verify the preflight raises before any withdrawal can be broadcast.
    """
    routing = _make_routing(simulate=False)
    trade = _make_trade(planned_reserve=Decimal("25.0"), is_buy=False)

    locked_equity = UserVaultEquity(
        vault_address="0xVAULT",
        equity=Decimal("50.0"),
        locked_until=native_datetime_utc_now() + datetime.timedelta(hours=6),
    )

    # 1. Create one live Hypercore sell trade and keep the request below the liquidity cap.
    # 2. Mock Hyperliquid to report an active user lock-up.
    # 3. Verify the preflight raises before broadcast.
    with patch("tradeexecutor.ethereum.vault.hypercore_routing.HyperliquidVault.fetch_info", return_value=SimpleNamespace(max_withdrawable=Decimal("100.0"))):
        with patch("tradeexecutor.ethereum.vault.hypercore_routing.fetch_user_vault_equity", return_value=locked_equity):
            with patch.object(routing, "_get_session", return_value=routing._session):
                with pytest.raises(HypercoreWithdrawalPreflightError) as exc_info:
                    routing._check_live_withdrawal_preconditions(
                        trade=trade,
                        requested_raw=25_000_000,
                        vault_address="0xVAULT",
                    )

    assert "lock-up remains active" in str(exc_info.value)


def test_live_withdrawal_preflight_blocks_requests_above_max_withdrawable():
    """Live withdrawal preflight must block requests above current withdrawable liquidity.

    1. Create one live Hypercore sell trade whose requested amount exceeds the vault liquidity cap.
    2. Mock Hyperliquid to report an expired lock-up and a smaller ``max_withdrawable``.
    3. Verify the preflight raises before any withdrawal can be broadcast.
    """
    routing = _make_routing(simulate=False)
    trade = _make_trade(planned_reserve=Decimal("25.0"), is_buy=False)

    unlocked_equity = UserVaultEquity(
        vault_address="0xVAULT",
        equity=Decimal("50.0"),
        locked_until=native_datetime_utc_now() - datetime.timedelta(days=1),
    )

    # 1. Create one live Hypercore sell trade whose request exceeds max_withdrawable.
    # 2. Mock Hyperliquid to report unlocked equity but insufficient vault liquidity.
    # 3. Verify the preflight raises before broadcast.
    with patch("tradeexecutor.ethereum.vault.hypercore_routing.HyperliquidVault.fetch_info", return_value=SimpleNamespace(max_withdrawable=Decimal("20.0"))):
        with patch("tradeexecutor.ethereum.vault.hypercore_routing.fetch_user_vault_equity", return_value=unlocked_equity):
            with patch.object(routing, "_get_session", return_value=routing._session):
                with pytest.raises(HypercoreWithdrawalPreflightError) as exc_info:
                    routing._check_live_withdrawal_preconditions(
                        trade=trade,
                        requested_raw=25_000_000,
                        vault_address="0xVAULT",
                    )

    assert "exceeds current max_withdrawable" in str(exc_info.value)


def test_live_withdrawal_preflight_caps_normal_max_withdrawable_drift_with_safety_margin():
    """Live withdrawal preflight caps normal NAV drift below the fresh live limit.

    1. Create the 2026-07-28 HyperAI sell whose planning snapshot was 0.642134 USDC above the execution-time cap.
    2. Mock Hyperliquid to report an expired lock-up and the lower fresh max_withdrawable.
    3. Verify preflight leaves the full-close safety margin and stores that exact amount for settlement.
    """
    routing = _make_routing(simulate=False)
    trade = _make_trade(planned_reserve=Decimal("3473.748012"), is_buy=False)

    unlocked_equity = UserVaultEquity(
        vault_address="0xVAULT",
        equity=Decimal("3475.062534"),
        locked_until=native_datetime_utc_now() - datetime.timedelta(days=1),
    )

    # 1. Create the 2026-07-28 HyperAI sell whose planning snapshot was 0.642134 USDC above the execution-time cap.
    # 2. Mock Hyperliquid to report an expired lock-up and the lower fresh max_withdrawable.
    # 3. Verify preflight leaves the full-close safety margin and stores that exact amount for settlement.
    with patch("tradeexecutor.ethereum.vault.hypercore_routing.HyperliquidVault.fetch_info", return_value=SimpleNamespace(max_withdrawable=Decimal("3473.105878"))):
        with patch("tradeexecutor.ethereum.vault.hypercore_routing.fetch_user_vault_equity", return_value=unlocked_equity):
            with patch.object(routing, "_get_session", return_value=routing._session):
                effective_raw = routing._check_live_withdrawal_preconditions(
                    trade=trade,
                    requested_raw=3_473_748_012,
                    vault_address="0xVAULT",
                )

    assert effective_raw == 3_455_740_348
    assert trade.other_data["hypercore_capped_withdrawal_raw"] == 3_455_740_348


def test_live_withdrawal_preflight_caps_hyper_ai_relative_drift_incident():
    """The Hyper AI pmalt drift is accepted by relative headroom and capped safely.

    HyperCore native vault state is unavailable to EVM integration fixtures,
    so only its equity and vault-info API responses are mocked; the real
    routing preflight and margin calculation are exercised.

    1. Recreate trade #1605 whose requested redemption exceeded the fresh cap by 2.494979 USDC.
    2. Mock the unlocked HyperCore equity and execution-time max-withdrawable response.
    3. Verify the 0.5% margin accepts the drift and caps below the fresh amount.
    """
    routing = _make_routing(simulate=False)
    trade = _make_trade(planned_reserve=Decimal("6389.537474"), is_buy=False)
    unlocked_equity = UserVaultEquity(
        vault_address="0xVAULT",
        equity=Decimal("6398.397264"),
        locked_until=native_datetime_utc_now() - datetime.timedelta(days=1),
    )

    # 1. Recreate trade #1605 whose request exceeded the fresh cap by 2.494979 USDC.
    requested_raw = 6_389_537_474

    # 2. Mock the unlocked HyperCore equity and execution-time max-withdrawable response.
    with (
        patch(
            "tradeexecutor.ethereum.vault.hypercore_routing.HyperliquidVault.fetch_info",
            return_value=SimpleNamespace(max_withdrawable=Decimal("6387.042495")),
        ),
        patch(
            "tradeexecutor.ethereum.vault.hypercore_routing.fetch_user_vault_equity",
            return_value=unlocked_equity,
        ),
        patch.object(routing, "_get_session", return_value=routing._session),
    ):
        effective_raw = routing._check_live_withdrawal_preconditions(
            trade=trade,
            requested_raw=requested_raw,
            vault_address="0xVAULT",
        )

    # 3. Verify the 0.5% margin accepts the drift and caps below the fresh amount.
    assert effective_raw == 6_355_107_282
    assert trade.other_data["hypercore_capped_withdrawal_raw"] == 6_355_107_282


def test_live_withdrawal_preflight_blocks_cap_below_safety_margin():
    """Live withdrawal preflight must not persist a zero or negative safe cap.

    1. Create a sell that is within the normal live-drift tolerance above a small live cap.
    2. Mock Hyperliquid to report an expired lock-up and a cap below the withdrawal safety margin.
    3. Verify preflight aborts instead of building an invalid zero or negative withdrawal.
    """
    routing = _make_routing(simulate=False)
    trade = _make_trade(planned_reserve=Decimal("1.6"), is_buy=False)
    unlocked_equity = UserVaultEquity(
        vault_address="0xVAULT",
        equity=Decimal("1.0"),
        locked_until=native_datetime_utc_now() - datetime.timedelta(days=1),
    )

    # 1. Create a sell that is within the normal live-drift tolerance above a small live cap.
    # 2. Mock Hyperliquid to report an expired lock-up and a cap below the withdrawal safety margin.
    # 3. Verify preflight aborts instead of building an invalid zero or negative withdrawal.
    with patch("tradeexecutor.ethereum.vault.hypercore_routing.HyperliquidVault.fetch_info", return_value=SimpleNamespace(max_withdrawable=Decimal("1.0"))):
        with patch("tradeexecutor.ethereum.vault.hypercore_routing.fetch_user_vault_equity", return_value=unlocked_equity):
            with patch.object(routing, "_get_session", return_value=routing._session):
                with pytest.raises(HypercoreWithdrawalPreflightError) as exc_info:
                    routing._check_live_withdrawal_preconditions(
                        trade=trade,
                        requested_raw=1_600_000,
                        vault_address="0xVAULT",
                    )

    assert "too small after" in str(exc_info.value)


@patch("tradeexecutor.ethereum.vault.hypercore_routing.report_failure")
@patch("tradeexecutor.ethereum.vault.hypercore_routing.get_block_timestamp")
@patch("tradeexecutor.ethereum.vault.hypercore_routing.wait_for_evm_escrow_clear")
@patch("tradeexecutor.ethereum.vault.hypercore_routing.wait_for_vault_deposit_confirmation")
@patch("tradeexecutor.ethereum.vault.hypercore_routing.fetch_user_vault_equity")
def test_settlement_second_buy_no_activation_cost(
    mock_fetch_equity, mock_wait_confirm, mock_escrow, mock_block_ts,
    mock_report_failure,
):
    """_settle_deposit for a second buy must NOT deduct activation cost.

    Regression: a second buy in the same cycle has no
    "hypercore_activation_cost_raw" in other_data.  Settlement must
    treat activation_cost as 0 and deposit the full planned amount.
    """
    routing = _make_routing(simulate=False)

    # Second buy: no activation cost in other_data
    trade = _make_trade(planned_reserve=Decimal("50.0"))
    trade.blockchain_transactions = [MagicMock(tx_hash="0xaa")]
    trade.other_data = {"hypercore_phase1_spot_baseline_usdc": "12.34"}
    # Crucially, NO "hypercore_activation_cost_raw" key

    state = MagicMock()
    mock_block_ts.return_value = datetime.datetime(2025, 1, 1)
    mock_escrow.return_value = None

    receipts = {HexBytes("0xaa"): {"status": 1, "blockNumber": 100}}

    # Equity snapshot before phase 2
    mock_fetch_equity.return_value = UserVaultEquity(
        vault_address="0xVAULT",
        equity=Decimal("200.0"),
        locked_until=datetime.datetime(2030, 1, 1),
    )

    # Deposit settlement broadcasts and verifies each HyperCore leg separately.
    phase2_tx = MagicMock(tx_hash="0xbb")
    phase2_receipt = {"status": 1, "blockNumber": 101}
    phase3_tx = MagicMock(tx_hash="0xcc")
    phase3_receipt = {"status": 1, "blockNumber": 102}

    # Deposit confirmation
    confirmed_eq = UserVaultEquity(
        vault_address="0xVAULT",
        equity=Decimal("250.0"),
        locked_until=datetime.datetime(2030, 1, 1),
    )
    mock_wait_confirm.return_value = confirmed_eq

    mock_spot_to_perp = MagicMock(return_value=(phase2_tx, phase2_receipt))
    mock_perp_to_vault = MagicMock(return_value=(phase3_tx, phase3_receipt))
    with (
        patch.object(routing, "_broadcast_deposit_spot_to_perp", mock_spot_to_perp),
        patch.object(routing, "_broadcast_deposit_perp_to_vault", mock_perp_to_vault),
        patch.object(routing, "_fetch_safe_perp_withdrawable_balance", return_value=Decimal("0")),
        patch.object(routing, "_wait_for_deposit_spot_to_perp_transfer", return_value=(Decimal("0"), Decimal("50"))),
    ):
        routing._settle_deposit(
            routing.web3, state, trade, receipts,
            stop_on_execution_failure=False,
        )

    # Trade succeeded
    state.mark_trade_success.assert_called_once()
    mock_report_failure.assert_not_called()

    # The executed_amount should be 50 USDC (full amount), NOT 48 USDC
    call_kwargs = state.mark_trade_success.call_args
    executed_amount = call_kwargs[1].get("executed_amount") or call_kwargs[0][2]
    assert executed_amount == Decimal("50.0"), (
        f"Second buy settled as {executed_amount} instead of 50.0 — "
        f"activation cost was incorrectly deducted"
    )

    # Verify spot-to-perp received the full 50 USDC raw (not 48)
    deposit_raw_passed = mock_spot_to_perp.call_args[0][1]
    assert deposit_raw_passed == 50_000_000

    mock_escrow.assert_called_once_with(
        routing._get_session(),
        user=routing.safe_address,
        timeout=60.0,
        poll_interval=2.0,
        expected_usdc=Decimal("50.0"),
        baseline_usdc=Decimal("12.34"),
    )


@patch("tradeexecutor.ethereum.vault.hypercore_routing.report_failure")
@patch("tradeexecutor.ethereum.vault.hypercore_routing.get_block_timestamp")
@patch("tradeexecutor.ethereum.vault.hypercore_routing.fetch_user_vault_equity")
def test_settlement_uses_capped_withdrawal_amount(
    mock_fetch_equity: MagicMock,
    mock_block_ts: MagicMock,
    mock_report_failure: MagicMock,
) -> None:
    """Withdrawal settlement uses the capped live-equity amount from phase 1.

    When phase 1 stored a ``hypercore_capped_withdrawal_raw`` in
    ``trade.other_data``, settlement must use that amount (not
    ``planned_reserve``) for phases 2-3 and balance polling.  The
    "Withdrawal partial" warning must NOT fire when the executed amount
    matches the capped target.

    1. Create a sell trade with planned_reserve > capped amount (simulating
       a full close where live equity was slightly below planned).
    2. Set ``hypercore_capped_withdrawal_raw`` in ``trade.other_data``.
    3. Mock all settlement phases to succeed with the capped amount.
    4. Verify phases 2-3 receive the capped raw amount.
    5. Verify the observed USDC bridge fee remains separate from full-close loss.
    6. Verify no ``report_failure`` call (trade succeeds).
    """
    # 1. Create a closing sell whose planned reserve exceeds live equity.
    routing = _make_routing(simulate=False)
    capped_raw = 7_128_756  # Live equity at phase 1 build time

    trade = _make_trade(planned_reserve=Decimal("7.129505"), is_buy=False)
    trade.closing = True
    trade.pair.pool_address = "0x4dec0a851849056e259128464ef28ce78afa27f6"

    # 2. Store the amount capped by phase 1.
    trade.other_data = {"hypercore_capped_withdrawal_raw": capped_raw}
    trade.blockchain_transactions = [MagicMock(tx_hash="0xaa")]

    state = MagicMock()
    mock_block_ts.return_value = datetime.datetime(2025, 1, 1)

    # 3. Mock each settlement phase and balance observation. The spot snapshots
    # model the reserved 0.01 USDC being consumed entirely as the bridge fee.
    receipts = {HexBytes("0xaa"): {"status": 1, "blockNumber": 100}}

    # Equity snapshots (before / after withdrawal)
    mock_fetch_equity.side_effect = [
        UserVaultEquity(
            vault_address="0x4dec0a851849056e259128464ef28ce78afa27f6",
            equity=Decimal("7.128756"),
            locked_until=datetime.datetime(2030, 1, 1),
        ),
        UserVaultEquity(
            vault_address="0x4dec0a851849056e259128464ef28ce78afa27f6",
            equity=Decimal("0.0"),
            locked_until=datetime.datetime(2030, 1, 1),
        ),
    ]

    # Phase 2 and 3 broadcast mocks
    phase2_tx = MagicMock(tx_hash="0xbb")
    phase2_receipt = {"status": 1, "blockNumber": 101}
    phase3_tx = MagicMock(tx_hash="0xcc")
    phase3_receipt = {"status": 1, "blockNumber": 102}

    captured_phase2_raw: list[int] = []
    captured_phase3_raw: list[int] = []

    def mock_phase2(raw: int) -> tuple[MagicMock, dict[str, int]]:
        captured_phase2_raw.append(raw)
        return (phase2_tx, phase2_receipt)

    def mock_phase3(raw: int) -> tuple[MagicMock, dict[str, int]]:
        captured_phase3_raw.append(raw)
        return (phase3_tx, phase3_receipt)

    # HyperCore polling returns the capped amount; EVM receives the
    # headroom-adjusted bridge principal.
    perp_balance = Decimal("7.128756")
    spot_balance = Decimal("7.128756")
    phase3_expected_raw = usdc_to_raw(
        compute_spot_to_evm_withdrawal_amount(
            spot_balance=spot_balance,
            desired_amount=Decimal("7.128756"),
        )
    )

    with (
        patch.object(routing, "_fetch_safe_evm_usdc_balance", return_value=19_000_000),
        patch.object(routing, "_fetch_safe_perp_withdrawable_balance", return_value=Decimal("0")),
        patch.object(routing, "_fetch_safe_spot_free_usdc_balance", return_value=Decimal("0")),
        patch.object(routing, "_wait_for_perp_withdrawable_balance", return_value=perp_balance),
        patch.object(routing, "_wait_for_spot_free_usdc_balance", return_value=spot_balance),
        patch.object(routing, "_wait_for_usdc_arrival", return_value=phase3_expected_raw),
        patch.object(routing, "_broadcast_withdrawal_phase2", side_effect=mock_phase2),
        patch.object(routing, "_broadcast_withdrawal_phase3", side_effect=mock_phase3),
        patch.object(
            routing,
            "_fetch_safe_spot_free_balances",
            side_effect=[
                {"USDC": spot_balance},
                {"USDC": Decimal(0)},
            ],
        ),
        # Fix the conversion rate so the observed USDC debit is classified
        # against the deterministic 0.05 HYPE economic ceiling.
        patch.object(routing, "_fetch_hype_usd_price", return_value=72.3535),
    ):
        routing._settle_withdrawal(
            routing.web3, state, trade, receipts,
            stop_on_execution_failure=False,
        )

    # 4. Verify phase 2 used the capped amount and phase 3 reserved bridge-fee headroom.
    assert captured_phase2_raw == [capped_raw], (
        f"Phase 2 should use capped amount {capped_raw}, got {captured_phase2_raw}"
    )
    assert captured_phase3_raw == [phase3_expected_raw], (
        f"Phase 3 should use headroom-adjusted amount {phase3_expected_raw}, got {captured_phase3_raw}"
    )

    # 5. Persist the USDC debit beyond principal as a fee separate from close loss.
    assert trade.bridge_input_amount == Decimal("7.118756")
    assert trade.bridge_output_amount == Decimal("7.118756")
    assert trade.bridge_fee_amount == Decimal("0.01")
    assert trade.bridge_fee_asset == "USDC"
    assert trade.bridge_fee_usd == pytest.approx(0.01)
    assert trade.hypercore_close_value_loss_usd == pytest.approx(0)
    assert trade.hypercore_close_other_loss_usd == pytest.approx(0)

    # 6. Trade succeeded — no failure reported.
    state.mark_trade_success.assert_called_once()
    mock_report_failure.assert_not_called()


# ---------------------------------------------------------------------------
# Deposit balance preflight cap tests
# ---------------------------------------------------------------------------


def test_deposit_capped_when_safe_has_insufficient_usdc():
    """Cap deposit amount when Safe EVM USDC balance is below planned deposit.

    1. Create a live buy trade for 100 USDC.
    2. Mock Safe EVM USDC balance to 80 USDC (80_000_000 raw).
    3. Verify the deposit transactions are built with 80_000_000 raw.
    4. Verify trade.other_data stores the capped amount.
    """
    routing = _make_routing(simulate=False)
    trade = _make_trade(planned_reserve=Decimal("100.0"))

    approve_fn = MagicMock()
    deposit_fn = MagicMock()
    approve_tx = MagicMock()
    deposit_tx = MagicMock()

    # 1. Create a live buy trade for 100 USDC.
    # 2. Mock Safe EVM USDC balance to 80 USDC.
    # 3. Verify deposit built with capped amount.
    # 4. Verify capped amount stored in trade.other_data.
    with patch.object(routing, "_fetch_safe_evm_usdc_balance", return_value=80_000_000):
        with patch(
            "tradeexecutor.ethereum.vault.hypercore_routing.build_hypercore_approve_deposit_wallet_call",
            return_value=approve_fn,
        ) as build_approve:
            with patch(
                "tradeexecutor.ethereum.vault.hypercore_routing.build_hypercore_deposit_to_spot_call",
                return_value=deposit_fn,
            ) as build_deposit:
                with patch.object(routing, "_sign_module_call", side_effect=[approve_tx, deposit_tx]):
                    txs = routing._create_deposit_or_withdraw_txs(trade)

    assert txs == [approve_tx, deposit_tx]
    build_approve.assert_called_once_with(routing.lagoon_vault, evm_usdc_amount=80_000_000)
    build_deposit.assert_called_once_with(routing.lagoon_vault, evm_usdc_amount=80_000_000)
    assert trade.other_data["hypercore_capped_deposit_raw"] == 80_000_000


def test_deposit_not_capped_when_safe_has_sufficient_usdc():
    """Full deposit amount used when Safe has enough USDC.

    1. Create a live buy trade for 100 USDC.
    2. Mock Safe EVM USDC balance to 200 USDC.
    3. Verify deposit built with the full planned amount.
    4. Verify no capped amount stored in trade.other_data.
    """
    routing = _make_routing(simulate=False)
    trade = _make_trade(planned_reserve=Decimal("100.0"))

    approve_fn = MagicMock()
    deposit_fn = MagicMock()
    approve_tx = MagicMock()
    deposit_tx = MagicMock()

    # 1. Create a live buy trade for 100 USDC.
    # 2. Mock Safe EVM USDC balance to 200 USDC.
    # 3. Verify deposit uses the full 100 USDC.
    # 4. Verify no capping key in trade.other_data.
    with patch.object(routing, "_fetch_safe_evm_usdc_balance", return_value=200_000_000):
        with patch(
            "tradeexecutor.ethereum.vault.hypercore_routing.build_hypercore_approve_deposit_wallet_call",
            return_value=approve_fn,
        ) as build_approve:
            with patch(
                "tradeexecutor.ethereum.vault.hypercore_routing.build_hypercore_deposit_to_spot_call",
                return_value=deposit_fn,
            ) as build_deposit:
                with patch.object(routing, "_sign_module_call", side_effect=[approve_tx, deposit_tx]):
                    txs = routing._create_deposit_or_withdraw_txs(trade)

    build_approve.assert_called_once_with(routing.lagoon_vault, evm_usdc_amount=100_000_000)
    build_deposit.assert_called_once_with(routing.lagoon_vault, evm_usdc_amount=100_000_000)
    assert "hypercore_capped_deposit_raw" not in trade.other_data


def test_deposit_balance_check_skipped_in_simulate_mode():
    """Simulate mode skips the live EVM USDC balance check.

    1. Create a simulate-mode buy trade for 100 USDC.
    2. Do NOT mock _fetch_safe_evm_usdc_balance (it should not be called).
    3. Verify deposit uses the full planned amount without checking balance.
    """
    routing = _make_routing(simulate=True)
    trade = _make_trade(planned_reserve=Decimal("100.0"))

    multicall_fn = MagicMock()
    multicall_tx = MagicMock()

    # 1. Create a simulate-mode buy trade for 100 USDC.
    # 2. Verify _fetch_safe_evm_usdc_balance is never called.
    # 3. Verify deposit uses the full planned amount.
    with patch(
        "tradeexecutor.ethereum.vault.hypercore_routing.build_hypercore_deposit_multicall",
        return_value=multicall_fn,
    ):
        with patch.object(routing, "_sign_module_call", return_value=multicall_tx):
            with patch.object(routing, "_fetch_safe_evm_usdc_balance") as mock_balance:
                txs = routing._create_deposit_or_withdraw_txs(trade)

    mock_balance.assert_not_called()
    assert "hypercore_capped_deposit_raw" not in trade.other_data


def test_deposit_capped_for_large_shortfall():
    """Large shortfall still caps instead of raising an error.

    1. Create a live buy trade for 500 USDC.
    2. Mock Safe EVM USDC balance to 100 USDC (shortfall 400 USDC).
    3. Verify deposit built with 100_000_000 raw and capping key stored.
    """
    routing = _make_routing(simulate=False)
    trade = _make_trade(planned_reserve=Decimal("500.0"))

    approve_fn = MagicMock()
    deposit_fn = MagicMock()
    approve_tx = MagicMock()
    deposit_tx = MagicMock()

    # 1. Create a live buy trade for 500 USDC.
    # 2. Mock Safe EVM USDC balance to 100 USDC.
    # 3. Verify deposit capped to 100 USDC.
    with patch.object(routing, "_fetch_safe_evm_usdc_balance", return_value=100_000_000):
        with patch(
            "tradeexecutor.ethereum.vault.hypercore_routing.build_hypercore_approve_deposit_wallet_call",
            return_value=approve_fn,
        ) as build_approve:
            with patch(
                "tradeexecutor.ethereum.vault.hypercore_routing.build_hypercore_deposit_to_spot_call",
                return_value=deposit_fn,
            ) as build_deposit:
                with patch.object(routing, "_sign_module_call", side_effect=[approve_tx, deposit_tx]):
                    txs = routing._create_deposit_or_withdraw_txs(trade)

    build_approve.assert_called_once_with(routing.lagoon_vault, evm_usdc_amount=100_000_000)
    build_deposit.assert_called_once_with(routing.lagoon_vault, evm_usdc_amount=100_000_000)
    assert trade.other_data["hypercore_capped_deposit_raw"] == 100_000_000


def test_deposit_capped_with_activation_cost():
    """Deposit capping after activation cost deduction uses post-activation balance.

    Planned 100 USDC, activation cost 2 USDC, Safe has 95 USDC after
    activation. The deposit amount (after activation deduction) is 98 USDC,
    which exceeds the 95 USDC available. Phase 1 should use 95 USDC.

    1. Create a live buy trade for 100 USDC with activation cost.
    2. Mock Safe EVM USDC balance to 95 USDC (post-activation).
    3. Verify approve+deposit use 95_000_000 raw.
    4. Verify capped amount stored in trade.other_data.
    """
    routing = _make_routing(simulate=False)
    trade = _make_trade(planned_reserve=Decimal("100.0"))

    approve_fn = MagicMock()
    deposit_fn = MagicMock()
    approve_tx = MagicMock()
    deposit_tx = MagicMock()

    # 1. Create a live buy trade for 100 USDC with 2 USDC activation cost.
    # 2. Mock Safe EVM USDC balance to 95 USDC.
    # 3. Verify approve+deposit use 95_000_000 raw.
    # 4. Verify capped amount stored.
    with patch.object(routing, "_fetch_safe_evm_usdc_balance", return_value=95_000_000):
        with patch(
            "tradeexecutor.ethereum.vault.hypercore_routing.build_hypercore_approve_deposit_wallet_call",
            return_value=approve_fn,
        ) as build_approve:
            with patch(
                "tradeexecutor.ethereum.vault.hypercore_routing.build_hypercore_deposit_to_spot_call",
                return_value=deposit_fn,
            ) as build_deposit:
                with patch.object(routing, "_sign_module_call", side_effect=[approve_tx, deposit_tx]):
                    txs = routing._create_deposit_or_withdraw_txs(
                        trade, activation_cost_raw=2_000_000,
                    )

    # After activation deduction: 100M - 2M = 98M raw, then capped to 95M
    build_approve.assert_called_once_with(routing.lagoon_vault, evm_usdc_amount=95_000_000)
    build_deposit.assert_called_once_with(routing.lagoon_vault, evm_usdc_amount=95_000_000)
    assert trade.other_data["hypercore_capped_deposit_raw"] == 95_000_000


@pytest.mark.parametrize("confirmation_succeeds", [True, False])
@patch("tradeexecutor.ethereum.vault.hypercore_routing.report_failure")
@patch("tradeexecutor.ethereum.vault.hypercore_routing.get_block_timestamp")
@patch("tradeexecutor.ethereum.vault.hypercore_routing.wait_for_evm_escrow_clear")
@patch("tradeexecutor.ethereum.vault.hypercore_routing.wait_for_vault_deposit_confirmation")
@patch("tradeexecutor.ethereum.vault.hypercore_routing.fetch_user_vault_equity")
def test_settlement_uses_capped_deposit_and_refunds_reserve(
    mock_fetch_equity, mock_wait_confirm, mock_escrow, mock_block_ts,
    mock_report_failure, confirmation_succeeds: bool,
):
    """Settlement uses the capped deposit amount and refunds unused reserve.

    Planned 100 USDC, no activation, capped deposit 80 USDC. Settlement must:
    - Pass 80_000_000 to phase 2
    - Mark success with executed_amount=80, executed_reserve=80
    - Refund 20 USDC back to reserves

    1. Create a buy trade with capped deposit in other_data.
    2. Mock all settlement phases to succeed.
    3. Verify phase 2 uses capped amount, mark_trade_success uses correct values.
    4. Verify reserve refund of 20 USDC.
    """
    routing = _make_routing(simulate=False)

    trade = _make_trade(planned_reserve=Decimal("100.0"))
    trade.blockchain_transactions = [MagicMock(tx_hash="0xaa")]
    trade.other_data = {
        "hypercore_phase1_spot_baseline_usdc": "0",
        "hypercore_capped_deposit_raw": 80_000_000,
    }
    trade.reserve_currency = MagicMock()

    state = MagicMock()
    # No bridge position → refund goes to reserves
    state.portfolio.get_bridge_position_for_chain.return_value = None
    mock_block_ts.return_value = datetime.datetime(2025, 1, 1)
    mock_escrow.return_value = None

    receipts = {HexBytes("0xaa"): {"status": 1, "blockNumber": 100}}

    # 1. Equity snapshot before phase 2.
    mock_fetch_equity.return_value = UserVaultEquity(
        vault_address="0xVAULT",
        equity=Decimal("200.0"),
        locked_until=datetime.datetime(2030, 1, 1),
    )

    # 2. Deposit settlement broadcasts and verifies each HyperCore leg separately.
    phase2_tx = MagicMock(tx_hash="0xbb")
    phase2_receipt = {"status": 1, "blockNumber": 101}
    phase3_tx = MagicMock(tx_hash="0xcc")
    phase3_receipt = {"status": 1, "blockNumber": 102}

    # 3. Deposit confirmation.
    confirmed_eq = UserVaultEquity(
        vault_address="0xVAULT",
        equity=Decimal("280.0"),
        locked_until=datetime.datetime(2030, 1, 1),
    )
    mock_wait_confirm.return_value = confirmed_eq
    # The same capped principal and refund must survive advisory failure.
    mock_wait_confirm.side_effect = None if confirmation_succeeds else TimeoutError("equity confirmation deadline reached")

    mock_spot_to_perp = MagicMock(return_value=(phase2_tx, phase2_receipt))
    mock_perp_to_vault = MagicMock(return_value=(phase3_tx, phase3_receipt))
    with (
        patch.object(routing, "_broadcast_deposit_spot_to_perp", mock_spot_to_perp),
        patch.object(routing, "_broadcast_deposit_perp_to_vault", mock_perp_to_vault),
        patch.object(routing, "_fetch_safe_perp_withdrawable_balance", return_value=Decimal("0")),
        patch.object(routing, "_wait_for_deposit_spot_to_perp_transfer", return_value=(Decimal("0"), Decimal("80"))),
    ):
        routing._settle_deposit(
            routing.web3, state, trade, receipts,
            stop_on_execution_failure=False,
        )

    # 3. Verify phase 2 received capped amount.
    deposit_raw_passed = mock_spot_to_perp.call_args[0][1]
    assert deposit_raw_passed == 80_000_000

    # 4. Verify mark_trade_success with correct values.
    state.mark_trade_success.assert_called_once()
    call_kwargs = state.mark_trade_success.call_args
    executed_amount = call_kwargs[1].get("executed_amount") or call_kwargs[0][2]
    executed_reserve = call_kwargs[1].get("executed_reserve") or call_kwargs[0][3]
    assert executed_amount == Decimal("80")
    assert executed_reserve == Decimal("80")

    # 5. Verify reserve refund of 20 USDC.
    state.portfolio.adjust_reserves.assert_called_once_with(
        trade.reserve_currency,
        Decimal("20"),
        "Vault partial deposit refund: trade #1",
    )
    mock_report_failure.assert_not_called()


@pytest.mark.parametrize("confirmation_succeeds", [True, False])
@patch("tradeexecutor.ethereum.vault.hypercore_routing.report_failure")
@patch("tradeexecutor.ethereum.vault.hypercore_routing.get_block_timestamp")
@patch("tradeexecutor.ethereum.vault.hypercore_routing.wait_for_evm_escrow_clear")
@patch("tradeexecutor.ethereum.vault.hypercore_routing.wait_for_vault_deposit_confirmation")
@patch("tradeexecutor.ethereum.vault.hypercore_routing.fetch_user_vault_equity")
def test_settlement_capped_deposit_with_activation_cost(
    mock_fetch_equity, mock_wait_confirm, mock_escrow, mock_block_ts,
    mock_report_failure, confirmation_succeeds: bool,
):
    """Capped deposit with activation: executed_reserve includes activation cost.

    Planned 100 USDC, activation 2 USDC, capped deposit 95 USDC. Settlement must:
    - Pass 95_000_000 to phase 2
    - Mark success with executed_amount=95, executed_reserve=97 (deposit+activation)
    - Refund 3 USDC (not 5) back to reserves

    1. Create a buy trade with capped deposit and activation cost in other_data.
    2. Mock all settlement phases to succeed.
    3. Verify phase 2 uses capped amount, executed_reserve includes activation.
    4. Verify reserve refund of 3 USDC.
    """
    routing = _make_routing(simulate=False)

    trade = _make_trade(planned_reserve=Decimal("100.0"))
    trade.blockchain_transactions = [MagicMock(tx_hash="0xaa")]
    trade.other_data = {
        "hypercore_phase1_spot_baseline_usdc": "0",
        "hypercore_capped_deposit_raw": 95_000_000,
        "hypercore_activation_cost_raw": 2_000_000,
    }
    trade.reserve_currency = MagicMock()

    state = MagicMock()
    # No bridge position → refund goes to reserves
    state.portfolio.get_bridge_position_for_chain.return_value = None
    mock_block_ts.return_value = datetime.datetime(2025, 1, 1)
    mock_escrow.return_value = None

    receipts = {HexBytes("0xaa"): {"status": 1, "blockNumber": 100}}

    # 1. Equity snapshot before phase 2.
    mock_fetch_equity.return_value = UserVaultEquity(
        vault_address="0xVAULT",
        equity=Decimal("200.0"),
        locked_until=datetime.datetime(2030, 1, 1),
    )

    # 2. Deposit settlement broadcasts and verifies each HyperCore leg separately.
    phase2_tx = MagicMock(tx_hash="0xbb")
    phase2_receipt = {"status": 1, "blockNumber": 101}
    phase3_tx = MagicMock(tx_hash="0xcc")
    phase3_receipt = {"status": 1, "blockNumber": 102}

    # 3. Deposit confirmation.
    confirmed_eq = UserVaultEquity(
        vault_address="0xVAULT",
        equity=Decimal("295.0"),
        locked_until=datetime.datetime(2030, 1, 1),
    )
    mock_wait_confirm.return_value = confirmed_eq
    # The same capped principal and refund must survive advisory failure.
    mock_wait_confirm.side_effect = None if confirmation_succeeds else TimeoutError("equity confirmation deadline reached")

    mock_spot_to_perp = MagicMock(return_value=(phase2_tx, phase2_receipt))
    mock_perp_to_vault = MagicMock(return_value=(phase3_tx, phase3_receipt))
    with (
        patch.object(routing, "_broadcast_deposit_spot_to_perp", mock_spot_to_perp),
        patch.object(routing, "_broadcast_deposit_perp_to_vault", mock_perp_to_vault),
        patch.object(routing, "_fetch_safe_perp_withdrawable_balance", return_value=Decimal("0")),
        patch.object(routing, "_wait_for_deposit_spot_to_perp_transfer", return_value=(Decimal("0"), Decimal("95"))),
    ):
        routing._settle_deposit(
            routing.web3, state, trade, receipts,
            stop_on_execution_failure=False,
        )

    # 3. Verify phase 2 received capped deposit amount (not including activation).
    deposit_raw_passed = mock_spot_to_perp.call_args[0][1]
    assert deposit_raw_passed == 95_000_000

    # 4. Verify mark_trade_success with correct values.
    state.mark_trade_success.assert_called_once()
    call_kwargs = state.mark_trade_success.call_args
    executed_amount = call_kwargs[1].get("executed_amount") or call_kwargs[0][2]
    executed_reserve = call_kwargs[1].get("executed_reserve") or call_kwargs[0][3]
    # executed_amount = just the deposit (95), not including activation
    assert executed_amount == Decimal("95")
    # executed_reserve = deposit + activation (95 + 2 = 97)
    assert executed_reserve == Decimal("97")

    # 5. Verify reserve refund of 3 USDC (100 planned - 97 executed, NOT 5).
    state.portfolio.adjust_reserves.assert_called_once_with(
        trade.reserve_currency,
        Decimal("3"),
        "Vault partial deposit refund: trade #1",
    )
    mock_report_failure.assert_not_called()


@pytest.mark.parametrize("confirmation_succeeds", [True, False])
@patch("tradeexecutor.ethereum.vault.hypercore_routing.report_failure")
@patch("tradeexecutor.ethereum.vault.hypercore_routing.get_block_timestamp")
@patch("tradeexecutor.ethereum.vault.hypercore_routing.wait_for_evm_escrow_clear")
@patch("tradeexecutor.ethereum.vault.hypercore_routing.wait_for_vault_deposit_confirmation")
@patch("tradeexecutor.ethereum.vault.hypercore_routing.fetch_user_vault_equity")
def test_settlement_capped_deposit_refunds_bridge_not_reserves(
    mock_fetch_equity, mock_wait_confirm, mock_escrow, mock_block_ts,
    mock_report_failure, confirmation_succeeds: bool,
):
    """Bridge-funded capped deposit refunds the bridge position, not reserves.

    Vault buys can be funded via a CCTP bridge position instead of home
    reserves.  When the deposit is capped, the unused portion must be
    returned to the bridge position's allocated capital, not to reserves.

    1. Create a capped buy trade (planned 100, capped 80) with a bridge position.
    2. Mock all settlement phases to succeed.
    3. Verify refund goes to bridge_position.adjust_bridge_capital_allocated,
       NOT to state.portfolio.adjust_reserves.
    """
    routing = _make_routing(simulate=False)

    trade = _make_trade(planned_reserve=Decimal("100.0"))
    trade.blockchain_transactions = [MagicMock(tx_hash="0xaa")]
    trade.other_data = {
        "hypercore_phase1_spot_baseline_usdc": "0",
        "hypercore_capped_deposit_raw": 80_000_000,
    }
    trade.reserve_currency = MagicMock()

    # 1. Set up state with a bridge position for this chain.
    state = MagicMock()
    mock_bridge_position = MagicMock()
    state.portfolio.get_bridge_position_for_chain.return_value = mock_bridge_position
    mock_block_ts.return_value = datetime.datetime(2025, 1, 1)
    mock_escrow.return_value = None

    receipts = {HexBytes("0xaa"): {"status": 1, "blockNumber": 100}}

    mock_fetch_equity.return_value = UserVaultEquity(
        vault_address="0xVAULT",
        equity=Decimal("200.0"),
        locked_until=datetime.datetime(2030, 1, 1),
    )

    phase2_tx = MagicMock(tx_hash="0xbb")
    phase2_receipt = {"status": 1, "blockNumber": 101}
    phase3_tx = MagicMock(tx_hash="0xcc")
    phase3_receipt = {"status": 1, "blockNumber": 102}

    confirmed_eq = UserVaultEquity(
        vault_address="0xVAULT",
        equity=Decimal("280.0"),
        locked_until=datetime.datetime(2030, 1, 1),
    )
    mock_wait_confirm.return_value = confirmed_eq
    # The same capped principal and refund must survive advisory failure.
    mock_wait_confirm.side_effect = None if confirmation_succeeds else TimeoutError("equity confirmation deadline reached")

    # 2. Run settlement.
    mock_spot_to_perp = MagicMock(return_value=(phase2_tx, phase2_receipt))
    mock_perp_to_vault = MagicMock(return_value=(phase3_tx, phase3_receipt))
    with (
        patch.object(routing, "_broadcast_deposit_spot_to_perp", mock_spot_to_perp),
        patch.object(routing, "_broadcast_deposit_perp_to_vault", mock_perp_to_vault),
        patch.object(routing, "_fetch_safe_perp_withdrawable_balance", return_value=Decimal("0")),
        patch.object(routing, "_wait_for_deposit_spot_to_perp_transfer", return_value=(Decimal("0"), Decimal("80"))),
    ):
        routing._settle_deposit(
            routing.web3, state, trade, receipts,
            stop_on_execution_failure=False,
        )

    # 3. Verify refund goes to bridge position, NOT reserves.
    mock_bridge_position.adjust_bridge_capital_allocated.assert_called_once_with(
        -Decimal("20"),
    )
    state.portfolio.adjust_reserves.assert_not_called()
    mock_report_failure.assert_not_called()


def test_deposit_cap_skipped_when_balance_below_minimum():
    """Skip capping when the Safe balance is below MINIMUM_VAULT_DEPOSIT.

    If capping would drop the deposit below 5 USDC, the cap is skipped and
    the original planned amount is used.  The on-chain deposit will revert,
    triggering the normal report_failure / mark_trade_failed path which
    correctly unrolls allocated capital.

    1. Create a live buy trade for 100 USDC.
    2. Mock Safe EVM USDC balance to 3 USDC (below the 5 USDC minimum).
    3. Verify deposit is built with the original 100 USDC (no capping).
    4. Verify no capping key is stored in trade.other_data.
    """
    routing = _make_routing(simulate=False)
    trade = _make_trade(planned_reserve=Decimal("100.0"))

    approve_fn = MagicMock()
    deposit_fn = MagicMock()
    approve_tx = MagicMock()
    deposit_tx = MagicMock()

    # 1. Create a live buy trade for 100 USDC.
    # 2. Mock Safe balance to 3 USDC, below the 5 USDC minimum.
    # 3. Verify original amount is used (cap skipped).
    # 4. Verify no capping key stored.
    with patch.object(routing, "_fetch_safe_evm_usdc_balance", return_value=3_000_000):
        with patch(
            "tradeexecutor.ethereum.vault.hypercore_routing.build_hypercore_approve_deposit_wallet_call",
            return_value=approve_fn,
        ) as build_approve:
            with patch(
                "tradeexecutor.ethereum.vault.hypercore_routing.build_hypercore_deposit_to_spot_call",
                return_value=deposit_fn,
            ) as build_deposit:
                with patch.object(routing, "_sign_module_call", side_effect=[approve_tx, deposit_tx]):
                    txs = routing._create_deposit_or_withdraw_txs(trade)

    assert txs == [approve_tx, deposit_tx]
    # Original 100 USDC used, not capped to 3
    build_approve.assert_called_once_with(routing.lagoon_vault, evm_usdc_amount=100_000_000)
    build_deposit.assert_called_once_with(routing.lagoon_vault, evm_usdc_amount=100_000_000)
    assert "hypercore_capped_deposit_raw" not in trade.other_data


def test_stranded_hypercore_usdc_retains_reserve_allocation():
    """A partial HyperCore deposit must not be restored to Safe reserve accounting.

    1. Create a live HyperCore buy trade.
    2. Record USDC stranded after a successful bridge leg.
    3. Verify the failed-trade accounting marker and recovery location are persisted.
    """
    # 1. Create a live HyperCore buy trade.
    routing = _make_routing(simulate=False)
    trade = _make_trade(planned_reserve=Decimal("48.884068"))

    # 2. Record USDC stranded after a successful bridge leg.
    routing._mark_stranded_usdc(trade, 48_884_068, "hypercore_perp")

    # 3. Verify the failed-trade accounting marker and recovery location are persisted.
    assert trade.other_data["retain_reserve_allocation_on_failure"] is True
    assert trade.other_data["hypercore_stranded_usdc"]["location"] == "hypercore_perp"
