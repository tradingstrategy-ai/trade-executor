"""Recovery-safe HyperCore vault deposit settlement tests.

These are mocked because CoreWriter receipts and HyperCore Info API state live
on different protocol layers and cannot be reproduced on a normal EVM testnet.
"""

import datetime
from decimal import Decimal
from unittest.mock import MagicMock, patch

from eth_defi.hyperliquid.api import HypercoreDepositVerificationError, UserVaultEquity
from hexbytes import HexBytes
import pytest

from tradeexecutor.ethereum.vault.hypercore_routing import (
    HypercoreVaultRouting,
    HypercoreWithdrawalVerificationError,
)
from tradeexecutor.ethereum.execution import EthereumExecution
from tradeexecutor.ethereum.vault.hypercore_vault import HLP_VAULT_ADDRESS, create_hypercore_vault_pair
from tradeexecutor.state.identifier import AssetIdentifier
from tradeexecutor.state.state import State, TradeType
from tradeexecutor.state.trade import TradeStatus
from tradeexecutor.strategy.generic.generic_router import GenericRouting


def _make_routing() -> HypercoreVaultRouting:
    """Create an isolated routing instance because live HyperCore is not deterministic."""
    routing = object.__new__(HypercoreVaultRouting)
    routing.web3 = MagicMock()
    routing.lagoon_vault = MagicMock()
    routing.lagoon_vault.safe_address = "0xSAFE"
    routing.deployer = MagicMock()
    routing.chain_id = 999
    routing.is_testnet = False
    routing.simulate = False
    routing.reserve_token_address = "0xusdc"
    routing._session = MagicMock()
    routing.allowed_intermediary_pairs = {}
    # Unconfirmed deposits read the public ledger and explorer. Fail those
    # reads so tests stay offline and keep the advisory booking they assert.
    routing._post_hyperliquid_json = MagicMock(side_effect=ConnectionError("Hyperliquid reads are offline in tests"))
    return routing


def _make_trade() -> MagicMock:
    """Create the minimal live buy trade required by deposit settlement."""
    trade = MagicMock()
    trade.is_buy.return_value = True
    trade.is_vault.return_value = True
    # An on-chain vault deposit, not an off-chain transfer between exchange accounts.
    trade.is_internal_account_transfer.return_value = False
    trade.get_planned_reserve.return_value = Decimal("48.884068")
    trade.trade_id = 1486
    trade.planned_quantity = Decimal("48.884068")
    trade.flags = set()
    trade.other_data = {
        "hypercore_phase1_spot_baseline_usdc": "0.217882",
        "hypercore_deposit_capital_at_risk": {
            "amount_raw": 48_884_068,
            "phase": "phase1_broadcast_pending",
        },
    }
    trade.blockchain_transactions = [MagicMock(tx_hash="0xaaa")]
    trade.pair = MagicMock()
    trade.pair.pool_address = "0xVAULT"
    return trade


def _make_equity(value: Decimal) -> UserVaultEquity:
    """Create an Info API-like vault equity response."""
    return UserVaultEquity(
        vault_address="0xVAULT",
        equity=value,
        locked_until=datetime.datetime(2030, 1, 1),
    )


@patch("tradeexecutor.ethereum.vault.hypercore_routing.report_failure")
@patch("tradeexecutor.ethereum.vault.hypercore_routing.get_block_timestamp")
@patch("tradeexecutor.ethereum.vault.hypercore_routing.wait_for_evm_escrow_clear")
@patch("tradeexecutor.ethereum.vault.hypercore_routing.wait_for_vault_deposit_confirmation")
@patch("tradeexecutor.ethereum.vault.hypercore_routing.fetch_user_vault_equity")
def test_deposit_confirmation_timeout_accepts_submitted_amount_with_warning(
    mock_fetch_equity: MagicMock,
    mock_wait_confirmation: MagicMock,
    mock_wait_escrow: MagicMock,
    mock_block_timestamp: MagicMock,
    mock_report_failure: MagicMock,
) -> None:
    """A final no-op is deliberately accepted under the advisory-read policy.

    1. Simulate the real spot→perp movement from trade #1486 using stateful Info API balances.
    2. Return an EVM-success receipt for perp→vault while deliberately leaving vault equity unchanged.
    3. Verify submitted-amount accounting continues with a persistent warning.

    The mocks represent the two independent protocol layers that no testnet can
    reproduce: a CoreWriter receipt can be successful while the subsequent
    HyperCore vault action silently does nothing.  Unlike a shallow call-order
    mock, phase 2 uses the real dual-balance verifier against changing balances.
    """
    # 1. Reproduce #1486's 0.5 USDC perp float, 0.217882 USDC spot baseline,
    # and 48.884068 USDC phase-1 arrival. The mutable balances make the real
    # phase-2 poll prove the transfer before the final leg is allowed.
    routing = _make_routing()
    trade = _make_trade()
    state = MagicMock()
    phase2_tx = MagicMock(tx_hash="0xbbb")
    phase3_tx = MagicMock(tx_hash="0xccc")
    receipts = {HexBytes("0xaaa"): {"status": 1, "blockNumber": 100}}
    spot_usdc = Decimal("49.101950")
    perp_usdc = Decimal("0.5")
    vault_equity = Decimal("9326.891623")
    requested_usdc = Decimal("48.884068")
    action_order: list[str] = []

    def broadcast_spot_to_perp(mock_trade: MagicMock, raw_amount: int) -> tuple[MagicMock, dict]:
        """Model the first CoreWriter action applying fully on HyperCore."""
        nonlocal spot_usdc, perp_usdc
        assert mock_trade is trade
        assert raw_amount == 48_884_068
        spot_usdc -= requested_usdc
        perp_usdc += requested_usdc
        action_order.append("spot_to_perp")
        return phase2_tx, {"status": 1, "blockNumber": 101}

    def confirm_phase1_spot_arrival(
        session: MagicMock,
        user: str,
        timeout: float,
        poll_interval: float,
        expected_usdc: Decimal,
        baseline_usdc: Decimal,
    ) -> None:
        """Model the phase-1 escrow proof before internal settlement begins."""
        assert session is routing._session
        assert user == "0xSAFE"
        assert timeout == 60.0
        assert poll_interval == 2.0
        assert expected_usdc == requested_usdc
        assert baseline_usdc == Decimal("0.217882")
        action_order.append("phase1_spot_arrival")

    def broadcast_perp_to_vault(mock_trade: MagicMock, vault_address: str, raw_amount: int) -> tuple[MagicMock, dict]:
        """Model #1486: EVM accepts phase 3 but HyperCore silently no-ops it."""
        assert mock_trade is trade
        assert vault_address == "0xVAULT"
        assert raw_amount == 48_884_068
        assert spot_usdc == Decimal("0.217882")
        assert perp_usdc == Decimal("49.384068")
        action_order.append("perp_to_vault")
        # Crucially do not debit perp or increase vault_equity. This is the
        # asynchronous HyperCore no-op the old bundled transaction concealed.
        return phase3_tx, {"status": 1, "blockNumber": 102}

    def confirm_unchanged_vault(session: MagicMock, **kwargs) -> UserVaultEquity:
        """Reject the successful EVM receipt because vault equity did not move."""
        assert session is routing._session
        action_order.append("vault_confirmation")
        assert kwargs["existing_equity"] == vault_equity
        assert kwargs["expected_deposit"] == requested_usdc
        raise HypercoreDepositVerificationError("vault equity unchanged after successful EVM receipt")

    mock_block_timestamp.return_value = datetime.datetime(2026, 7, 30)
    mock_fetch_equity.return_value = _make_equity(vault_equity)
    mock_wait_escrow.side_effect = confirm_phase1_spot_arrival
    mock_wait_confirmation.side_effect = confirm_unchanged_vault

    # 2. CoreWriter phase 2 changes both real mock balances, phase 3 returns
    # receipt status 1 but preserves them and vault equity exactly as #1486 did.
    with (
        patch.object(routing, "_fetch_safe_spot_free_usdc_balance", side_effect=lambda: spot_usdc),
        patch.object(routing, "_fetch_safe_perp_withdrawable_balance", side_effect=lambda: perp_usdc),
        patch.object(routing, "_broadcast_deposit_spot_to_perp", side_effect=broadcast_spot_to_perp),
        patch.object(routing, "_broadcast_deposit_perp_to_vault", side_effect=broadcast_perp_to_vault),
    ):
        routing._settle_deposit(routing.web3, state, trade, receipts, stop_on_execution_failure=False)

    # 3. Unlike earlier bridge failures, missing final equity confirmation is
    # an explicitly accepted accounting assumption. Preserve this former
    # fail-closed regression to document the risk of that policy change.
    assert action_order == ["phase1_spot_arrival", "spot_to_perp", "perp_to_vault", "vault_confirmation"]
    assert spot_usdc == Decimal("0.217882")
    assert perp_usdc == Decimal("49.384068")
    assert vault_equity == Decimal("9326.891623")
    assert "retain_reserve_allocation_on_failure" not in trade.other_data
    assert "hypercore_deposit_capital_at_risk" not in trade.other_data
    assert "hypercore_stranded_usdc" not in trade.other_data
    assert len(trade.blockchain_transactions) == 3
    state.mark_trade_success.assert_called_once()
    assert state.mark_trade_success.call_args.kwargs["executed_amount"] == requested_usdc
    trade.add_note.assert_called_once()
    assert "UNVERIFIED HyperCore deposit" in trade.add_note.call_args.args[0]
    mock_report_failure.assert_not_called()


@patch("tradeexecutor.ethereum.vault.hypercore_routing.report_failure")
@patch("tradeexecutor.ethereum.vault.hypercore_routing.get_block_timestamp")
@patch("tradeexecutor.ethereum.vault.hypercore_routing.wait_for_evm_escrow_clear")
@patch("tradeexecutor.ethereum.vault.hypercore_routing.fetch_user_vault_equity")
def test_deposit_does_not_send_vault_leg_without_spot_to_perp_proof(
    mock_fetch_equity: MagicMock,
    mock_wait_escrow: MagicMock,
    mock_block_timestamp: MagicMock,
    mock_report_failure: MagicMock,
) -> None:
    """A missing spot-to-perp balance movement must stop before vault transfer.

    1. Settle phase 1 and return a successful spot-to-perp EVM receipt.
    2. Make the dual-balance proof time out.
    3. Verify the vault leg is never broadcast and recovery remains ambiguous.
    """
    # 1. Set up the confirmed phase-1 and phase-2 receipt.
    routing = _make_routing()
    trade = _make_trade()
    state = MagicMock()
    phase2_tx = MagicMock(tx_hash="0xbbb")
    receipts = {HexBytes("0xaaa"): {"status": 1, "blockNumber": 100}}
    mock_block_timestamp.return_value = datetime.datetime(2026, 7, 30)
    mock_fetch_equity.return_value = _make_equity(Decimal("9326.891623"))

    # 2. Simulate the protocol no-op through the mocked balance verifier.
    with (
        patch.object(routing, "_fetch_safe_spot_free_usdc_balance", return_value=Decimal("49.101950")),
        patch.object(routing, "_fetch_safe_perp_withdrawable_balance", return_value=Decimal("0.5")),
        patch.object(
            routing,
            "_wait_for_deposit_spot_to_perp_transfer",
            side_effect=HypercoreWithdrawalVerificationError("perp unchanged"),
        ),
        patch.object(routing, "_broadcast_deposit_spot_to_perp", return_value=(phase2_tx, {"status": 1, "blockNumber": 101})),
        patch.object(routing, "_broadcast_deposit_perp_to_vault") as mock_perp_to_vault,
    ):
        routing._settle_deposit(routing.web3, state, trade, receipts, stop_on_execution_failure=False)

    # 3. Do not create a second, potentially duplicate, vault action.
    mock_perp_to_vault.assert_not_called()
    assert trade.other_data["hypercore_stranded_usdc"]["location"] == "hypercore_spot_or_perp"
    mock_report_failure.assert_called_once()


def test_spot_to_perp_verifier_requires_both_balance_movements() -> None:
    """The deposit verifier requires coherent spot and perp changes.

    1. Create a mocked routing instance with post-transfer spot and perp balances.
    2. Run the dual-balance verifier for a 48.884068 USDC transfer.
    3. Verify it accepts only after both expected movements are visible.
    """
    # 1. The mocks model the Info API after a confirmed internal transfer.
    routing = _make_routing()

    # 2. Run the verifier against the exact production transfer amount.
    with (
        patch.object(routing, "_fetch_safe_spot_free_usdc_balance", return_value=Decimal("0.217882")),
        patch.object(routing, "_fetch_safe_perp_withdrawable_balance", return_value=Decimal("49.384068")),
    ):
        spot, perp = routing._wait_for_deposit_spot_to_perp_transfer(
            spot_baseline=Decimal("49.101950"),
            perp_baseline=Decimal("0.5"),
            expected_increase_raw=48_884_068,
        )

    # 3. Both balances prove the same transfer rather than receipt status alone.
    assert spot == pytest.approx(Decimal("0.217882"))
    assert perp == pytest.approx(Decimal("49.384068"))


def test_spot_to_perp_verifier_rejects_partial_movement() -> None:
    """A partial transfer cannot authorise the full vault transfer.

    1. Model a 5 USDC deposit whose balances moved by only 4.90 USDC.
    2. Run the exact dual-balance verifier with no time left to poll.
    3. Verify it rejects the partial transfer before phase 3 can be created.
    """
    # 1. Use the minimum supported deposit to make the formerly permitted
    # 0.10 USDC shortfall materially visible.
    routing = _make_routing()

    # 2. A receipt alone must not make this incomplete move eligible for phase 3.
    with (
        patch.object(routing, "_fetch_safe_spot_free_usdc_balance", return_value=Decimal("0.10")),
        patch.object(routing, "_fetch_safe_perp_withdrawable_balance", return_value=Decimal("4.90")),
        pytest.raises(HypercoreWithdrawalVerificationError, match="Expected 5"),
    ):
        routing._wait_for_deposit_spot_to_perp_transfer(
            spot_baseline=Decimal("5.00"),
            perp_baseline=Decimal("0"),
            expected_increase_raw=5_000_000,
            timeout=0,
        )

    # 3. The raised error is the stop condition; phase 3 was never available.


@patch("tradeexecutor.ethereum.vault.hypercore_routing.get_block_timestamp")
@patch("tradeexecutor.ethereum.vault.hypercore_routing.wait_for_evm_escrow_clear")
@patch("tradeexecutor.ethereum.vault.hypercore_routing.wait_for_vault_deposit_confirmation")
@patch("tradeexecutor.ethereum.vault.hypercore_routing.fetch_user_vault_equity")
def test_successful_deposit_clears_at_risk_marker(
    mock_fetch_equity: MagicMock,
    mock_wait_confirmation: MagicMock,
    mock_wait_escrow: MagicMock,
    mock_block_timestamp: MagicMock,
) -> None:
    """A confirmed vault deposit must stop looking like stranded transit capital.

    1. Settle all three deposit phases with mocked protocol evidence.
    2. Confirm the expected vault-equity increase.
    3. Verify success clears both conservative failure-accounting markers.
    """
    # 1. Mock each external protocol layer because their receipt and Info API
    # states cannot be made deterministic on a normal EVM testnet.
    routing = _make_routing()
    trade = _make_trade()
    state = MagicMock()
    phase2_tx = MagicMock(tx_hash="0xbbb")
    phase3_tx = MagicMock(tx_hash="0xccc")
    receipts = {HexBytes("0xaaa"): {"status": 1, "blockNumber": 100}}
    mock_block_timestamp.return_value = datetime.datetime(2026, 7, 30)
    mock_fetch_equity.return_value = _make_equity(Decimal("9326.891623"))
    mock_wait_confirmation.return_value = _make_equity(Decimal("9375.775691"))

    # 2. Provide exact phase-2 proof and final vault confirmation.
    with (
        patch.object(routing, "_fetch_safe_spot_free_usdc_balance", return_value=Decimal("49.101950")),
        patch.object(routing, "_fetch_safe_perp_withdrawable_balance", return_value=Decimal("0.5")),
        patch.object(
            routing,
            "_wait_for_deposit_spot_to_perp_transfer",
            return_value=(Decimal("0.217882"), Decimal("49.384068")),
        ),
        patch.object(routing, "_broadcast_deposit_spot_to_perp", return_value=(phase2_tx, {"status": 1, "blockNumber": 101})),
        patch.object(routing, "_broadcast_deposit_perp_to_vault", return_value=(phase3_tx, {"status": 1, "blockNumber": 102})),
    ):
        routing._settle_deposit(routing.web3, state, trade, receipts, stop_on_execution_failure=False)

    # 3. Future account checks must see an ordinary successful position.
    assert "hypercore_deposit_capital_at_risk" not in trade.other_data
    assert "retain_reserve_allocation_on_failure" not in trade.other_data
    state.mark_trade_success.assert_called_once()


def test_execution_persists_at_risk_marker_before_broadcast() -> None:
    """The prepared at-risk marker is checkpointed before a node sees the transaction.

    1. Make routing setup create the phase-1 marker for a sequential trade.
    2. Capture the pre-broadcast state checkpoint and then enter broadcast.
    3. Verify the checkpoint already contains the marker, modelling crash restart.
    """
    # 1. Use mocks because this is the execution-order contract between the
    # generic executor and HyperCore routing, not a chain integration test.
    execution = object.__new__(EthereumExecution)
    execution.max_slippage = None
    execution._pre_broadcast_state_sync_callback = None
    trade = MagicMock()
    trade.trade_id = 1486
    trade.get_planned_value.return_value = 48.884068
    # An on-chain vault deposit, not an off-chain transfer between exchange accounts.
    trade.is_internal_account_transfer.return_value = False
    trade.is_paid_without_transaction.return_value = False
    trade.pair.is_lighter_pool.return_value = False
    trade.pair.is_cctp_bridge.return_value = False
    trade.pair.get_ticker.return_value = "Citadel-USDC"
    trade.is_failed.return_value = False
    trade.other_data = {}
    state = MagicMock()
    state.portfolio.get_bridge_position_for_chain.return_value = None
    routing = MagicMock()
    routing.check_trade_before_execution.return_value = None
    checkpointed_markers: list[dict] = []

    def create_marker(*args, **kwargs) -> None:
        trade.other_data["hypercore_deposit_capital_at_risk"] = {"phase": "phase1_broadcast_pending"}

    def checkpoint() -> None:
        checkpointed_markers.append(dict(trade.other_data))

    def broadcast(*args, **kwargs) -> None:
        assert checkpointed_markers == [{"hypercore_deposit_capital_at_risk": {"phase": "phase1_broadcast_pending"}}]

    routing.setup_trades.side_effect = create_marker
    execution.set_pre_broadcast_state_sync_callback(checkpoint)
    execution._execute_trade_batch = broadcast

    # 2. Execute the sequential preparation-to-broadcast path.
    execution._execute_trades_sequentially(
        datetime.datetime(2026, 7, 30),
        state,
        [trade],
        routing,
        MagicMock(),
        check_balances=False,
        rebroadcast=False,
        triggered=False,
    )

    # 3. Both the pre-broadcast and outcome checkpoints retain the restart marker.
    assert checkpointed_markers == [
        {"hypercore_deposit_capital_at_risk": {"phase": "phase1_broadcast_pending"}},
        {"hypercore_deposit_capital_at_risk": {"phase": "phase1_broadcast_pending"}},
    ]


@pytest.mark.parametrize("already_held", [False, True])
def test_sequential_preflight_expires_buy_without_moving_funds(already_held: bool) -> None:
    """An execution-time deposit block must not allocate or bridge USDC.

    1. Prepare a real opening buy or top-up and a router that rejects preflight.
    2. Run the sequential executor and inspect the saved expiry reason.
    3. Verify cash is unchanged, no broadcast occurs and the reason survives serialisation.
    """
    # 1. Use the real composite router to check forwarding. Mock the protocol
    # result and transaction methods so a regression cannot broadcast funds.
    execution = MagicMock(spec=EthereumExecution)
    execution.max_slippage = None
    execution._execute_trades_sequentially = EthereumExecution._execute_trades_sequentially.__get__(execution)
    timestamp = datetime.datetime(2026, 9, 24)
    usdc = AssetIdentifier(999, "0x0000000000000000000000000000000000000002", "USDC", 6)
    pair = create_hypercore_vault_pair(quote=usdc, vault_address=HLP_VAULT_ADDRESS["mainnet"], internal_id=1)
    state = State()
    reserve = state.portfolio.initialise_reserves(usdc, reserve_token_price=1.0)
    reserve.quantity = Decimal(500)
    if already_held:
        position, opening, _ = state.create_trade(
            strategy_cycle_at=timestamp,
            pair=pair,
            quantity=None,
            reserve=Decimal(10),
            assumed_price=1.0,
            trade_type=TradeType.rebalance,
            reserve_currency=usdc,
            reserve_currency_price=1.0,
        )
        opening.mark_success(timestamp, 1.0, Decimal(10), Decimal(10), 0, 0, force=True)
    position, trade, _ = state.create_trade(
        strategy_cycle_at=timestamp,
        pair=pair,
        quantity=None,
        reserve=Decimal(100),
        assumed_price=1.0,
        trade_type=TradeType.rebalance,
        reserve_currency=usdc,
        reserve_currency_price=1.0,
    )
    protocol_router = MagicMock()
    protocol_router.check_trade_before_execution.return_value = "Leader share: capacity unverified"
    pair_configurator = MagicMock()
    pair_configurator.get_config.return_value.routing_model = protocol_router
    routing = GenericRouting(pair_configurator)

    # 2. Expiry is checkpointed before any transaction can be prepared.
    execution._execute_trades_sequentially(
        timestamp,
        state,
        [trade],
        routing,
        MagicMock(),
        check_balances=False,
        rebroadcast=False,
        triggered=False,
    )
    assert trade.get_status() == TradeStatus.expired
    assert trade.other_data["execution_preflight_reason"] == "Leader share: capacity unverified"
    execution.sync_state_before_broadcast.assert_called_once()
    if already_held:
        assert state.portfolio.open_positions[trade.position_id] is position
        assert not state.portfolio.expired_positions
    else:
        assert not state.portfolio.open_positions
        assert state.portfolio.expired_positions[trade.position_id] is position

    # 3. No reserve allocation, Safe activation or broadcast occurred. The
    # rejection remains inspectable after saving and loading the state file.
    assert reserve.quantity == Decimal(500)
    assert trade.started_at is None
    protocol_router.check_trade_before_execution.assert_called_once_with(trade)
    protocol_router.setup_trades.assert_not_called()
    execution._execute_trade_batch.assert_not_called()
    restored = State.from_json(state.to_json())
    positions = restored.portfolio.open_positions if already_held else restored.portfolio.expired_positions
    saved_trade = positions[position.position_id].trades[trade.trade_id]
    assert saved_trade.get_status() == TradeStatus.expired
    assert saved_trade.other_data["execution_preflight_reason"] == "Leader share: capacity unverified"


@patch("tradeexecutor.ethereum.vault.hypercore_routing.report_failure")
@patch("tradeexecutor.ethereum.vault.hypercore_routing.get_block_timestamp")
def test_phase1_revert_clears_at_risk_marker_for_normal_refund(
    mock_block_timestamp: MagicMock,
    mock_report_failure: MagicMock,
) -> None:
    """A definite phase-1 revert must restore ordinary failed-buy accounting.

    1. Create a deposit carrying the pre-broadcast at-risk marker.
    2. Return a reverted phase-1 receipt.
    3. Verify the marker is cleared before failed-trade processing.
    """
    # 1. The marker exists before the phase-1 receipt is known.
    routing = _make_routing()
    trade = _make_trade()
    state = MagicMock()
    mock_block_timestamp.return_value = datetime.datetime(2026, 7, 30)
    receipts = {HexBytes("0xaaa"): {"status": 0, "blockNumber": 100}}

    # 2. A reverted deposit transaction cannot have removed USDC from the Safe.
    routing._settle_deposit(routing.web3, state, trade, receipts, stop_on_execution_failure=False)

    # 3. The generic failed-buy path may now refund normally.
    assert "hypercore_deposit_capital_at_risk" not in trade.other_data
    assert "retain_reserve_allocation_on_failure" not in trade.other_data
    mock_report_failure.assert_called_once()
