"""Account for submitted deposits without waiting for market equity to recover.

The protocol boundaries are mocked because these tests must never transfer
funds. Accounting, sequential execution, freezing and JSON persistence remain
real so a warning cannot conceal a reserve refund or stop the next trade.
"""

import datetime
from dataclasses import dataclass
from decimal import Decimal
from unittest.mock import MagicMock, patch

import pytest
import requests
from eth_defi.hyperliquid.api import HypercoreDepositVerificationError, UserVaultEquity
from hexbytes import HexBytes

from tradeexecutor.ethereum.execution import EthereumExecution
from tradeexecutor.ethereum.vault.hypercore_routing import HypercoreVaultRouting
from tradeexecutor.ethereum.vault.hypercore_vault import HLP_VAULT_ADDRESS, create_hypercore_vault_pair
from tradeexecutor.state.blockhain_transaction import BlockchainTransaction
from tradeexecutor.state.identifier import AssetIdentifier
from tradeexecutor.state.position import TradingPosition
from tradeexecutor.state.repair import repair_rejected_hypercore_deposit, repair_tx_not_generated
from tradeexecutor.state.reserve import ReservePosition
from tradeexecutor.state.state import State, TradeType
from tradeexecutor.state.trade import TradeExecution, TradeStatus, has_unresolved_hypercore_accounting
from tradeexecutor.strategy.cycle import CycleDuration
from tradeexecutor.strategy.execution_model import ExecutionHaltableIssue
from tradeexecutor.strategy.hypercore_data_availability import calculate_hypercore_slot_schedule


#: Phase-3 receipt time in every scenario; HyperCore executes a few seconds later.
RECEIPT_AT = datetime.datetime(2026, 10, 8)
RECEIPT_MS = int((RECEIPT_AT - datetime.datetime(1970, 1, 1)).total_seconds() * 1000)

#: The 28.175784 USDC top-up's ``vaultTransfer`` as the Hyperliquid explorer lists it.
DEPOSIT_ACTION = {"type": "vaultTransfer", "vaultAddress": HLP_VAULT_ADDRESS["mainnet"], "isDeposit": True, "usd": 28175784}

#: Another vault, for a sibling trade of the same decision cycle.
SIBLING_VAULT = "0x73f6553d3a6b570ab37957b32a75c7fc0ebff6e9"


@dataclass
class TopUpRun:
    """Two top-ups executed sequentially through the production settlement path."""

    state: State
    reserve: ReservePosition
    position: TradingPosition
    trades: list[TradeExecution]
    execution: MagicMock
    price_read: MagicMock
    verification: MagicMock
    halt: ExecutionHaltableIssue | None


def _execute_two_top_ups(
    first_observation: object,
    explorer_txs: list[dict] | None = None,
    sibling_vault: str | None = None,
) -> TopUpRun:
    """Settle top-ups, by default 28.175784 and 10 USDC, of an existing 11,144.875437 USDC holding.

    Signing, broadcasting and HyperCore reads are replaced by fixtures because
    the tests must never move funds. The Hyperliquid session is a mock, so the
    failure diagnosis runs offline. Reserve allocation, freezing, settlement
    accounting and the sequential halt are the real implementation.

    :param first_observation:
        Result or exception of the first trade's equity observation. The
        second trade's observation always confirms.
    :param explorer_txs:
        The Safe's actions returned by the explorer's ``userDetails``;
        none by default, so no rejection is found.
    :param sibling_vault:
        Buy the second, 10 USDC trade in this vault instead of topping up
        the same one, as a basket does.
    :return:
        The executed state, the mocks the tests inspect and the sequential
        halt, if a trade failed.
    """
    usdc = AssetIdentifier(999, "0x0000000000000000000000000000000000000002", "USDC", 6)
    pair = create_hypercore_vault_pair(quote=usdc, vault_address=HLP_VAULT_ADDRESS["mainnet"], internal_id=1)
    state = State()
    reserve = state.portfolio.initialise_reserves(usdc, reserve_token_price=1.0)
    reserve.quantity = Decimal(500)
    position, opening, _ = state.create_trade(RECEIPT_AT, pair, quantity=None, reserve=Decimal("11144.875437"), assumed_price=1.0, trade_type=TradeType.rebalance, reserve_currency=usdc, reserve_currency_price=1.0)
    opening.mark_success(RECEIPT_AT, 1.0, Decimal("11144.875437"), Decimal("11144.875437"), 0, 0, force=True)
    second_pair = create_hypercore_vault_pair(quote=usdc, vault_address=sibling_vault, internal_id=2) if sibling_vault else pair
    trades: list[TradeExecution] = []
    for trade_pair, amount in ((pair, Decimal("28.175784")), (second_pair, Decimal("10"))):
        _, trade, _ = state.create_trade(RECEIPT_AT, trade_pair, quantity=None, reserve=amount, assumed_price=1.0, trade_type=TradeType.rebalance, reserve_currency=usdc, reserve_currency_price=1.0)
        trades.append(trade)

    routing = object.__new__(HypercoreVaultRouting)
    routing.web3 = MagicMock()
    routing.deployer = MagicMock()
    routing.lagoon_vault = MagicMock()
    routing.lagoon_vault.safe_address = "0xSAFE"
    routing.chain_id = 999
    routing.simulate = False
    routing.is_testnet = False
    routing._session = MagicMock()
    routing._session.post.return_value.json.return_value = {"txs": explorer_txs or []}
    phase2 = BlockchainTransaction(tx_hash="0xbbb", status=True)
    phase3 = BlockchainTransaction(tx_hash="0xccc", status=True)
    baseline = UserVaultEquity(pair.pool_address, Decimal("11144.875437"), datetime.datetime(2030, 1, 1))
    confirmed = UserVaultEquity(pair.pool_address, Decimal("11173.051221"), datetime.datetime(2030, 1, 1))
    verification = MagicMock(side_effect=[first_observation, confirmed])

    execution = MagicMock(spec=EthereumExecution)
    execution.max_slippage = None
    router = MagicMock()
    router.check_trade_before_execution.return_value = None

    def prepare(**kwargs: object) -> None:
        """Model the existing durable bridge marker before any broadcast."""
        trade = kwargs["trades"][0]
        trade.blockchain_transactions = [BlockchainTransaction(tx_hash="0xaaa", status=True)]
        trade.other_data = {
            "hypercore_phase1_spot_baseline_usdc": "0.008129",
            "hypercore_deposit_capital_at_risk": {"phase": "phase1_broadcast_pending"},
            "retain_reserve_allocation_on_failure": True,
        }

    def settle(router: MagicMock, state: State, batch: list[TradeExecution], **kwargs: object) -> None:
        """Replace the chain broadcast while retaining production accounting."""
        trade = batch[0]
        state.mark_broadcasted(RECEIPT_AT, trade)
        routing._settle_deposit(routing.web3, state, trade, {HexBytes("0xaaa"): {"status": 1, "blockNumber": 100}}, True)

    router.setup_trades.side_effect = prepare
    execution._execute_trade_batch.side_effect = settle
    with (
        patch("tradeexecutor.ethereum.vault.hypercore_routing.get_block_timestamp", return_value=RECEIPT_AT),
        patch("tradeexecutor.ethereum.vault.hypercore_routing.wait_for_evm_escrow_clear"),
        patch("tradeexecutor.ethereum.vault.hypercore_routing.fetch_user_vault_equity", return_value=baseline),
        patch("tradeexecutor.ethereum.vault.hypercore_routing.wait_for_vault_deposit_confirmation", verification),
        patch.object(routing, "_fetch_safe_spot_free_usdc_balance", return_value=Decimal("28.183913")),
        patch.object(routing, "_fetch_safe_perp_withdrawable_balance", return_value=Decimal("3.498677")),
        patch.object(routing, "_wait_for_deposit_spot_to_perp_transfer"),
        patch.object(routing, "_broadcast_deposit_spot_to_perp", return_value=(phase2, {"status": 1, "blockNumber": 101})),
        patch.object(routing, "_broadcast_deposit_perp_to_vault", return_value=(phase3, {"status": 1, "blockNumber": 102})),
        patch.object(routing, "_fetch_hype_usd_price", return_value=30.0) as price_read,
    ):
        try:
            EthereumExecution._execute_trades_sequentially(execution, RECEIPT_AT, state, trades, router, MagicMock(), False, False, False)
            halt = None
        except ExecutionHaltableIssue as e:
            halt = e
    return TopUpRun(state, reserve, position, trades, execution, price_read, verification, halt)


@pytest.mark.parametrize("observation", ["falling_equity", "missing", "request_error", "malformed", "confirmed", "settlement_error"])
def test_advisory_deposit_preserves_accounting_and_sequential_progress(observation: str, caplog: pytest.LogCaptureFixture) -> None:
    """Continue the basket with the submitted fill and a durable warning.

    The explorer shows no rejected action, so the #1765 advisory behaviour
    must be exactly as before the rejection check.

    1. Execute an existing holding's two top-ups with final observation failures or normal confirmation.
    2. Check fills, cash, capital cleanup, warning persistence and settlement error propagation.
    """
    # 1. Reproduce #1765's market movement independently of the newly
    # submitted capital.
    confirmed = UserVaultEquity(HLP_VAULT_ADDRESS["mainnet"], Decimal("11173.051221"), datetime.datetime(2030, 1, 1))
    outcome = {
        "falling_equity": HypercoreDepositVerificationError("could not be verified within 60.0s; existing equity: 11144.875437; last queried equity: 11146.946569"),
        "missing": None,
        "request_error": requests.Timeout("response exceeded the settlement deadline"),
        "malformed": ValueError("invalid equity response"),
        "confirmed": confirmed,
        "settlement_error": requests.Timeout("response exceeded the settlement deadline"),
    }[observation]
    if observation == "settlement_error":
        # A read-only failure may be accepted; an accounting failure may
        # not. This guard prevents a later refactor widening the catch.
        with patch.object(State, "mark_trade_success", side_effect=RuntimeError("accounting error")), pytest.raises(RuntimeError, match="accounting error"):
            _execute_two_top_ups(outcome)
        return
    run = _execute_two_top_ups(outcome)
    trades = run.trades
    assert run.halt is None

    # 2. The unverified top-up is spent once, never refunded as failed-buy
    # cash. Its warning and exact principal survive the authoritative JSON.
    assert all(trade.get_status() == TradeStatus.success for trade in trades)
    assert run.execution._execute_trade_batch.call_count == 2
    assert not run.state.portfolio.frozen_positions
    assert run.reserve.quantity == Decimal("461.824216")
    assert trades[0].executed_quantity == Decimal("28.175784")
    assert trades[0].executed_reserve == Decimal("28.175784")
    assert trades[0].executed_price == 1.0
    assert run.verification.call_args_list[0].kwargs["timeout"] == 60.0
    for trade in trades:
        assert trade.reserve_currency_allocated == 0
        assert "hypercore_deposit_capital_at_risk" not in trade.other_data
        assert "retain_reserve_allocation_on_failure" not in trade.other_data
        assert "hypercore_stranded_usdc" not in trade.other_data
    restored = State.from_json(run.state.to_json())
    saved = restored.portfolio.open_positions[run.position.position_id].trades[trades[0].trade_id]
    assert saved.get_status() == TradeStatus.success
    assert saved.executed_quantity == Decimal("28.175784")
    warnings = [record.message for record in caplog.records if record.message.startswith("UNVERIFIED HyperCore deposit")]
    if observation == "confirmed":
        assert not warnings
        assert "UNVERIFIED" not in (saved.notes or "")
        assert run.price_read.call_count == 2
    else:
        assert len(warnings) == 1
        assert "28.175784" in warnings[0]
        assert "0xSAFE" in warnings[0] and "0xccc" in warnings[0]
        assert warnings[0] in saved.notes
        assert run.price_read.call_count == 1


def test_rejected_vault_deposit_fails_and_is_repaired(caplog: pytest.LogCaptureFixture) -> None:
    """Fail a deposit HyperCore rejected, then repair it so the executor can restart.

    Trade #1931 (2026-11-29) was rejected by HyperCore after a successful
    receipt and booked as a fill, which showed a false -99% position. A
    rejected deposit must book no fill, keep its allocation as stranded perp
    USDC, halt the basket and explain why. The operator's repair must return
    the allocation once, unfreeze the position and release the halted
    decision slot, which otherwise blocks a restart because its opening trade
    executed.

    1. Execute a basket whose first top-up HyperCore rejects; a buy in another vault follows it.
    2. Check no fill, the retained allocation, the halt, the failure reason and the blocked restart.
    3. Repair the unsent sibling as ``repair`` does, then repair the rejected deposit.
    4. Check the reserve, the position and that the executor restarts at the next slot.
    """
    # 1. The explorer lists the queued action without an error and its
    # execution with one, as it did for trade #1931.
    falling = HypercoreDepositVerificationError("could not be verified within 60.0s")
    run = _execute_two_top_ups(falling, [
        {"time": RECEIPT_MS, "user": "0xsafe", "hash": "0xqueued", "error": None, "action": DEPOSIT_ACTION},
        {"time": RECEIPT_MS + 4000, "user": "0xsafe", "hash": "0xexecution", "error": "Unexpected action error", "action": DEPOSIT_ACTION},
    ], sibling_vault=SIBLING_VAULT)

    # 2. Nothing reached the vault: no fill, the executor halts before the
    # sibling, and the reloaded state is what the operator repairs.
    assert "Sequential trade execution stopped" in str(run.halt)
    assert run.execution._execute_trade_batch.call_count == 1
    state = State.from_json(run.state.to_json())
    state.pending_data_availability_slot = RECEIPT_AT
    trade = state.portfolio.get_trade_by_id(run.trades[0].trade_id)
    assert trade.get_status() == TradeStatus.failed
    assert run.position.position_id in state.portfolio.frozen_positions
    assert trade.reserve_currency_allocated == pytest.approx(Decimal("28.175784"))
    assert state.portfolio.get_default_reserve_position().quantity == pytest.approx(Decimal("471.824216"))
    assert trade.other_data["hypercore_stranded_usdc"]["location"] == "hypercore_perp"
    assert has_unresolved_hypercore_accounting(trade)
    reason = trade.get_revert_reason()
    for expected in ("deposit_perp_to_vault_rejected", "0xexecution", "Unexpected action error", "0xccc", "docs/runbooks/hypercore-rejected-deposit-recovery.md"):
        assert expected in reason
    assert not [record for record in caplog.records if record.message.startswith("UNVERIFIED")]
    with pytest.raises(RuntimeError, match="already created trades"):
        calculate_hypercore_slot_schedule(RECEIPT_AT + datetime.timedelta(days=1), CycleDuration.cycle_2d, state)

    # 3. ``repair`` clears the never-sent sibling and leaves the at-risk
    # deposit to the dedicated helper.
    repair_tx_not_generated(state, interactive=False)
    repair_rejected_hypercore_deposit(state, trade, "HyperCore execution 0xexecution rejected the vault transfer")

    # 4. The allocation is back once, the earlier holding is open again and
    # the halted slot is consumed, so the sibling is not replayed.
    position = state.portfolio.open_positions[run.position.position_id]
    assert state.portfolio.get_default_reserve_position().quantity == pytest.approx(Decimal(500))
    assert trade.get_status() == TradeStatus.repaired
    assert position.get_quantity() == pytest.approx(Decimal("11144.875437"))
    assert not state.portfolio.frozen_positions
    assert not has_unresolved_hypercore_accounting(trade)
    assert state.pending_data_availability_slot is None
    assert state.last_cycle_at == RECEIPT_AT
    assert calculate_hypercore_slot_schedule(RECEIPT_AT + datetime.timedelta(days=1), CycleDuration.cycle_2d, state) > RECEIPT_AT


def test_repair_rejected_deposit_reverses_booked_fill() -> None:
    """Reverse trade #1931's fill, booked before rejections were detected.

    The operator runs this on production state, so a wrong reversal would
    corrupt live accounting. It must credit the reserve with the deposit
    exactly once and close the empty position. It must refuse a capped
    deposit, whose reserve was partly refunded, without touching state.

    1. Build #1931's booked opening, and a capped copy of it.
    2. Check the capped deposit is refused without a change.
    3. Repair #1931 and check the reserve, trade and position after a save.
    """
    # 1. Trade #1931's figures: 725.106528 USDC booked reserve after spending
    # 591.379335 USDC on a deposit HyperCore rejected.
    def booked_opening(capped: bool) -> tuple[State, TradeExecution]:
        """Book a rejected opening deposit the way the advisory path did."""
        usdc = AssetIdentifier(999, "0x0000000000000000000000000000000000000002", "USDC", 6)
        pair = create_hypercore_vault_pair(quote=usdc, vault_address=HLP_VAULT_ADDRESS["mainnet"], internal_id=1)
        state = State()
        state.portfolio.initialise_reserves(usdc, reserve_token_price=1.0)
        state.portfolio.get_default_reserve_position().quantity = Decimal("725.106528")
        _, trade, _ = state.create_trade(RECEIPT_AT, pair, quantity=None, reserve=Decimal("591.379335"), assumed_price=1.0, trade_type=TradeType.rebalance, reserve_currency=usdc, reserve_currency_price=1.0)
        trade.mark_success(RECEIPT_AT, 1.0, Decimal("591.379335"), Decimal("591.379335"), 0, 0, force=True)
        if capped:
            trade.other_data["hypercore_capped_deposit_raw"] = 591379335
        return state, trade

    # 2. A capped deposit needs its own plan; the helper stops before any change.
    state, trade = booked_opening(capped=True)
    before = state.to_json()
    with pytest.raises(AssertionError, match="capped deposit"):
        repair_rejected_hypercore_deposit(state, trade, "HyperCore execution 0xexecution rejected the vault transfer")
    assert state.to_json() == before

    # 3. The fill is gone and the deposit is back in the reserve once.
    state, trade = booked_opening(capped=False)
    repair_rejected_hypercore_deposit(state, trade, "HyperCore execution 0xexecution rejected the vault transfer")
    restored = State.from_json(state.to_json())
    saved = restored.portfolio.get_trade_by_id(trade.trade_id)
    position = restored.portfolio.get_position_by_id(trade.position_id)
    assert restored.portfolio.get_default_reserve_position().quantity == pytest.approx(Decimal("1316.485863"))
    assert saved.get_status() == TradeStatus.repaired
    assert saved.executed_quantity == 0
    assert "0xexecution" in saved.notes
    assert position.is_closed()
    assert position.get_realised_profit_usd() == pytest.approx(0)
