"""Account for submitted deposits without waiting for market equity to recover.

The protocol boundaries are mocked because these tests must never transfer
funds. Accounting, sequential execution, freezing and JSON persistence remain
real so a warning cannot conceal a reserve refund or stop the next trade.
"""

import datetime
import time
from dataclasses import dataclass, replace
from decimal import Decimal
from unittest.mock import MagicMock, patch

import pytest
import requests
from eth_defi.hyperliquid.api import HypercoreDepositVerificationError, UserVaultEquity
from eth_defi.hyperliquid.core_writer import CORE_WRITER_ADDRESS, USDC_SYSTEM_ADDRESS, encode_vault_deposit
from hexbytes import HexBytes
from web3 import HTTPProvider

from tradeexecutor.ethereum.execution import EthereumExecution
from tradeexecutor.ethereum.vault import hypercore_transit_recovery as transit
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
SAFE_ADDRESS = "0x1111111111111111111111111111111111111111"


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
    *,
    retry_outcomes: list[str | None] | None = None,
    opening_deposit: bool = False,
    return_failure: str | None = None,
    vault_equities: list[int] | None = None,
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
    :param vault_equities:
        Replay total vault equity in USDC at each preflight, including retries.
    :return:
        The executed state, the mocks the tests inspect and the sequential
        halt, if a trade failed.
    """
    usdc = AssetIdentifier(999, "0x0000000000000000000000000000000000000002", "USDC", 6)
    pair = create_hypercore_vault_pair(quote=usdc, vault_address=HLP_VAULT_ADDRESS["mainnet"], internal_id=1)
    state = State()
    if retry_outcomes:
        state.pending_data_availability_slot = RECEIPT_AT
    reserve = state.portfolio.initialise_reserves(usdc, reserve_token_price=1.0)
    reserve.quantity = Decimal(500)
    if not opening_deposit:
        _, opening, _ = state.create_trade(RECEIPT_AT, pair, quantity=None, reserve=Decimal("11144.875437"), assumed_price=1.0, trade_type=TradeType.rebalance, reserve_currency=usdc, reserve_currency_price=1.0)
        opening.mark_success(RECEIPT_AT, 1.0, Decimal("11144.875437"), Decimal("11144.875437"), 0, 0, force=True)
    second_pair = create_hypercore_vault_pair(quote=usdc, vault_address=sibling_vault, internal_id=2) if sibling_vault else pair
    if sibling_vault is not None:
        # Use a distinct synthetic token for the sibling, as in a live universe.
        second_pair = replace(second_pair, base=replace(second_pair.base, address=sibling_vault))
    trades: list[TradeExecution] = []
    for trade_pair, amount in ((pair, Decimal("28.175784")), (second_pair, Decimal("10"))):
        _, trade, _ = state.create_trade(RECEIPT_AT, trade_pair, quantity=None, reserve=amount, assumed_price=1.0, trade_type=TradeType.rebalance, reserve_currency=usdc, reserve_currency_price=1.0)
        trades.append(trade)
    position = state.portfolio.get_position_by_id(trades[0].position_id)

    routing = object.__new__(HypercoreVaultRouting)
    routing.web3 = MagicMock()
    routing.web3.provider = HTTPProvider("https://evm.example/private-rpc-key")
    routing.deployer = MagicMock()
    routing.lagoon_vault = MagicMock()
    routing.lagoon_vault.safe_address = SAFE_ADDRESS
    safe_address = routing.lagoon_vault.safe_address
    reserve_token = routing.lagoon_vault.underlying_token
    reserve_token.convert_to_raw.side_effect = lambda amount: int(amount * 1_000_000)
    reserve_token.contract.events.Transfer.return_value.get_logs.return_value = [] if return_failure == "missing_safe_credit" else [{
        "transactionHash": HexBytes("0xe0"), "args": {"value": 28_165_784},
    }]
    routing.chain_id = 999
    routing.simulate = False
    routing.is_testnet = False
    routing._session = MagicMock()
    routing._session.post.return_value.json.return_value = {"txs": explorer_txs or []}
    phase2 = BlockchainTransaction(tx_hash="0xbbb", status=True)
    baseline = UserVaultEquity(pair.pool_address, Decimal("11144.875437"), datetime.datetime(2030, 1, 1))
    confirmed = UserVaultEquity(pair.pool_address, Decimal("11173.051221"), datetime.datetime(2030, 1, 1))
    verification = MagicMock(side_effect=(
        [first_observation] * len(retry_outcomes) + [confirmed] if retry_outcomes else [first_observation, confirmed]
    ))
    phase3_attempts = []
    funded = Decimal("28.175784")
    fee = Decimal("0.001")
    pending_return = {}

    def sign(fn, *, notes, logical_function_name=None):
        tx = BlockchainTransaction(tx_hash=f"0xccc{len(phase3_attempts) + 1}", status=True, notes=notes)
        if notes.startswith("Return"):
            tx.tx_hash = "0xddd1" if notes.endswith("perp_to_spot") else "0xddd2"
        else:
            phase3_attempts.append(tx)
        return tx

    def receipt_for(tx):
        return {"status": 1, "blockNumber": 101 + len(phase3_attempts)}

    def block_timestamp(web3, block):
        return RECEIPT_AT + datetime.timedelta(seconds=(block - 102) * 10 if retry_outcomes and block > 102 else 0)

    def explorer_response(url, **kwargs):
        response = MagicMock()
        if not retry_outcomes or kwargs["json"].get("type") != "userDetails":
            response.json.return_value = {"txs": explorer_txs or []}
            return response

        rows = []
        for index, error in enumerate(retry_outcomes[:len(phase3_attempts)]):
            enqueue_time = RECEIPT_MS + max(0, index) * 10_000
            rows.extend([
                {"time": enqueue_time, "block": 200 + index * 10, "user": safe_address.lower(),
                 "hash": f"0xqueue{index}", "error": None, "action": DEPOSIT_ACTION},
                {"time": enqueue_time + 4000, "block": 201 + index * 10, "user": safe_address.lower(),
                 "hash": f"0xexecution{index}", "error": error, "action": DEPOSIT_ACTION},
            ])
        response.json.return_value = {"txs": list(reversed(rows))}
        return response

    def read_ledger(safe_address, since):
        if pending_return:
            if return_failure == "missing_spot_proof":
                return []
            rows = [{
                "time": RECEIPT_MS + 41_000,
                "delta": {"type": "accountClassTransfer", "toPerp": False, "usdc": str(funded)},
            }]
            if "evm" in pending_return:
                rows.append({"delta": {
                    "type": "send", "destination": USDC_SYSTEM_ADDRESS, "token": "USDC",
                    "feeToken": "USDC", "amount": str(funded - Decimal("0.01")), "fee": str(fee),
                }})
            return rows
        if since > RECEIPT_AT and retry_outcomes and retry_outcomes[len(phase3_attempts) - 1] is None:
            return [{"hash": f"0xexecution{len(phase3_attempts) - 1}",
                     "delta": {"type": "vaultDeposit", "vault": pair.pool_address, "usdc": str(funded)}}]
        return [{"delta": {"type": "accountClassTransfer", "toPerp": True, "usdc": str(funded)}}]

    def transit_snapshot(**kwargs):
        if "evm" in pending_return:
            return transit.HypercoreTransitBalanceSnapshot(
                SAFE_ADDRESS, Decimal("100") + funded - Decimal("0.01"), Decimal("1.009"),
                Decimal("1.009"), Decimal("1"), Decimal("1"), 0,
            )
        return transit.HypercoreTransitBalanceSnapshot(
            SAFE_ADDRESS, Decimal("100"), Decimal(1), Decimal(1), funded + Decimal(1), funded + Decimal(1), 0,
        )

    def return_spot(**kwargs):
        tx_hash = kwargs["broadcast"]("perp_to_spot", None)
        pending_return["spot"] = tx_hash
        return tx_hash

    def return_evm(**kwargs):
        tx_hash = kwargs["broadcast"]("spot_to_evm", None)
        if return_failure == "bridge":
            raise TimeoutError("Safe receipt timed out")
        pending_return["evm"] = tx_hash
        return tx_hash

    routing._session.post.side_effect = explorer_response
    if vault_equities is None:
        routing.check_trade_before_execution = MagicMock(return_value=None)
    else:
        # Exercise the adapter and router offline with a fresh vaultDetails
        # response each time the executor is about to move funds.
        routing._session.post_info.return_value.json.side_effect = [
            {
                "name": "Test vault", "vaultAddress": pair.pool_address, "leader": SIBLING_VAULT,
                "isClosed": False, "allowDeposits": True, "leaderFraction": 0.055,
                "portfolio": [["day", {"accountValueHistory": [[int(time.time() * 1000), str(equity)]]}]],
            }
            for equity in vault_equities
        ]
    writer = MagicMock()
    writer.events.RawAction.return_value.process_receipt.return_value = [{
        "address": CORE_WRITER_ADDRESS,
        "args": {"sender": safe_address, "data": encode_vault_deposit(pair.pool_address, DEPOSIT_ACTION["usd"])},
    }]

    execution = MagicMock(spec=EthereumExecution)
    execution.max_slippage = None
    router = MagicMock()
    router.check_trade_before_execution.side_effect = routing.check_trade_before_execution
    router.prepare_trade_before_execution.return_value = None
    router.recover_failed_trade.side_effect = routing.recover_failed_trade

    def prepare(**kwargs: object) -> None:
        """Model the existing durable bridge marker before any broadcast."""
        trade = kwargs["trades"][0]
        trade.blockchain_transactions = [BlockchainTransaction(tx_hash="0xaaa", status=True)]
        trade.other_data = {
            "hypercore_phase1_spot_baseline_usdc": "0.008129",
            "hypercore_deposit_capital_at_risk": {"phase": "phase1_broadcast_pending"},
            "retain_reserve_allocation_on_failure": True,
        }
        if return_failure == "capped":
            trade.other_data["hypercore_capped_deposit_raw"] = DEPOSIT_ACTION["usd"]

    def settle(router: MagicMock, state: State, batch: list[TradeExecution], **kwargs: object) -> None:
        """Replace the chain broadcast while retaining production accounting."""
        trade = batch[0]
        state.mark_broadcasted(RECEIPT_AT, trade)
        routing._settle_deposit(routing.web3, state, trade, {HexBytes("0xaaa"): {"status": 1, "blockNumber": 100}}, True)

    router.setup_trades.side_effect = prepare
    execution._execute_trade_batch.side_effect = settle
    with (
        patch("tradeexecutor.ethereum.vault.hypercore_routing.get_block_timestamp", side_effect=block_timestamp),
        patch("tradeexecutor.ethereum.vault.hypercore_routing.get_core_writer_contract", return_value=writer),
        patch.object(transit, "fetch_hypercore_ledger_since", side_effect=read_ledger),
        patch.object(transit, "fetch_hypercore_transit_balances", side_effect=transit_snapshot),
        patch.object(transit, "execute_perp_to_spot", side_effect=return_spot),
        patch.object(transit, "execute_spot_to_evm", side_effect=return_evm),
        patch("tradeexecutor.ethereum.vault.hypercore_routing.wait_for_evm_escrow_clear"),
        patch("tradeexecutor.ethereum.vault.hypercore_routing.fetch_user_vault_equity", return_value=baseline),
        patch("tradeexecutor.ethereum.vault.hypercore_routing.wait_for_vault_deposit_confirmation", verification),
        patch.object(routing, "_fetch_safe_spot_free_usdc_balance", return_value=Decimal("28.183913")),
        patch.object(routing, "_fetch_safe_perp_withdrawable_balance",
                     side_effect=([Decimal(1)] + [funded + Decimal(1)] * 5 + [Decimal(1)]) if retry_outcomes else None,
                     return_value=Decimal("3.498677")),
        patch.object(routing, "_wait_for_deposit_spot_to_perp_transfer"),
        patch.object(routing, "_broadcast_deposit_spot_to_perp", return_value=(phase2, {"status": 1, "blockNumber": 101})),
        patch.object(routing, "_sign_module_call", side_effect=sign),
        patch.object(routing, "_broadcast_and_confirm_settlement_tx", side_effect=receipt_for),
        patch("tradeexecutor.ethereum.vault.hypercore_routing.build_hypercore_deposit_to_vault_call"),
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
    # A queued first action alone carries no rejection, even when equity is unavailable.
    queued = {"time": RECEIPT_MS, "block": 200, "user": SAFE_ADDRESS, "hash": "0xqueued", "error": None, "action": DEPOSIT_ACTION}
    run = _execute_two_top_ups(outcome, explorer_txs=[queued] if observation == "missing" else None)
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
        assert SAFE_ADDRESS in warnings[0] and "0xccc" in warnings[0]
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
        {"time": RECEIPT_MS, "block": 200, "user": SAFE_ADDRESS, "hash": "0xqueued", "error": None, "action": DEPOSIT_ACTION},
        {"time": RECEIPT_MS + 4000, "block": 201, "user": SAFE_ADDRESS, "hash": "0xexecution", "error": "Unexpected action error", "action": DEPOSIT_ACTION},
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
    for expected in ("deposit_perp_to_vault_rejected", "0xexecution", "Unexpected action error", "0xccc1", "docs/runbooks/hypercore-rejected-deposit-recovery.md"):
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



@pytest.mark.parametrize("rejections", [1, 2, 3])
def test_retried_deposit_uses_one_allocation_and_one_fill(rejections: int, caplog: pytest.LogCaptureFixture) -> None:
    """A successful retry must book the original deposit exactly once.

    1. Reject the final action until the chosen retry succeeds.
    2. Check the allocation, fill and per-attempt diagnostics.
    """
    # 1. Reject the final action until the chosen retry succeeds.
    caplog.set_level("INFO", logger="tradeexecutor.ethereum.vault.hypercore_routing")
    run = _execute_two_top_ups(
        HypercoreDepositVerificationError("price observation timed out"),
        sibling_vault=SIBLING_VAULT,
        retry_outcomes=["Unexpected action error"] * rejections + [None],
    )
    # 2. Check the allocation, fill and per-attempt diagnostics.
    first, sibling = run.trades
    assert run.halt is None
    assert first.is_success() and sibling.is_success()
    assert len(first.blockchain_transactions) == 3 + rejections
    assert len(first.other_data["hypercore_deposit_rejections"]) == rejections
    assert run.reserve.quantity == Decimal("461.824216")
    assert first.executed_quantity == Decimal("28.175784")
    assert any(
        f"attempt {rejections + 1}/4" in record.message
        and "evm_block" in record.message and "core_block" in record.message and "evm_rpc evm.example" in record.message
        for record in caplog.records
    )
    assert "private-rpc-key" not in caplog.text


@pytest.mark.parametrize("refuse_first", [False, True])
def test_deposit_capacity_is_checked_for_each_top_up(refuse_first: bool) -> None:
    """A change in capacity expires only the oversized top-up before funding.

    1. Submit two buys to the same vault with capacity for just one of them.
    2. Verify only the admitted buy was funded and settled.
    """
    # 1. At a 5.5% leader share, the buffered limits are 95 and 7.60 USDC.
    run = _execute_two_top_ups(
        UserVaultEquity(HLP_VAULT_ADDRESS["mainnet"], Decimal("11173.051221"), datetime.datetime(2030, 1, 1)),
        vault_equities=[80, 1000] if refuse_first else [1000, 80],
    )

    # 2. Refusal leaves the reserve untouched for the next order.
    refused, filled = run.trades if refuse_first else reversed(run.trades)
    assert run.halt is None
    assert run.execution._execute_trade_batch.call_count == 1
    assert refused.get_status() == TradeStatus.expired
    assert "exceeds" in refused.other_data["execution_preflight_reason"]
    assert refused.started_at is None and not refused.blockchain_transactions
    assert filled.get_status() == TradeStatus.success
    assert run.reserve.quantity == Decimal(500) - filled.get_planned_reserve()


def test_funded_retry_refusal_keeps_principal_allocated() -> None:
    """Keep funded USDC allocated so a refused retry cannot make it spendable twice.

    1. Reject a funded deposit and refuse its retry at the new limit.
    2. Verify that there was one submission and the principal remains allocated.
    """
    # 1. Model a rejection followed by an execution-time capacity refusal.
    run = _execute_two_top_ups(
        HypercoreDepositVerificationError("price observation timed out"),
        retry_outcomes=["Unexpected action error", None],
        vault_equities=[1000, 80],
    )

    # 2. Keep the failed trade recoverable in the persisted accounting state.
    assert run.halt is not None
    assert run.execution._execute_trade_batch.call_count == 1
    trade = State.from_json(run.state.to_json()).portfolio.get_trade_by_id(run.trades[0].trade_id)
    assert len(trade.blockchain_transactions) == 3
    assert trade.reserve_currency_allocated == pytest.approx(Decimal("28.175784"))
    assert trade.other_data["hypercore_stranded_usdc"]["location"] == "hypercore_perp"
    assert "hypercore_rejected_deposit_exhausted" not in trade.other_data


@pytest.mark.parametrize(
    ("opening_deposit", "same_position", "failure"),
    [(False, False, None), (True, False, None), (True, True, None),
     (False, False, "bridge"), (False, False, "missing_safe_credit"), (False, False, "missing_spot_proof"),
     (False, False, "capped")],
)
def test_exhausted_deposit_returns_only_its_cash(
    opening_deposit: bool,
    same_position: bool,
    failure: str | None,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """After four rejections, the next trade can run only once cash is accounted for.

    1. Exhaust the retries and exercise the indicated return outcome.
    2. Reload the state and check the original trade, its sibling and reserves.
    """
    # 1. Exhaust the retries and exercise the indicated return outcome.
    run = _execute_two_top_ups(
        HypercoreDepositVerificationError("price observation timed out"),
        sibling_vault=None if same_position else SIBLING_VAULT,
        retry_outcomes=["Unexpected action error"] * 4,
        opening_deposit=opening_deposit,
        return_failure=failure,
    )
    # 2. Reload the state and check the original trade, its sibling and reserves.
    state = State.from_json(run.state.to_json())
    trade = state.portfolio.get_trade_by_id(run.trades[0].trade_id)
    sibling = state.portfolio.get_trade_by_id(run.trades[1].trade_id)
    assert len(trade.other_data["hypercore_deposit_rejections"]) == 4
    assert any(record.levelname == "ERROR" and "Unexpected action error" in record.message for record in caplog.records)
    audit = trade.other_data.get("hypercore_rejected_deposit_return")
    assert state.pending_data_availability_slot == RECEIPT_AT
    assert state.last_cycle_at is None
    assert state.cycle == 1
    if failure:
        reason = {
            "missing_spot_proof": "Cannot identify the rejected deposit's perp-to-spot transfer",
            "missing_safe_credit": "lacks a unique HyperEVM system credit",
            "bridge": "TimeoutError",
            "capped": "capped deposit",
        }[failure]
        assert reason in str(run.halt) and reason in caplog.text
        assert "Safe receipt timed out" not in str(run.halt) + caplog.text
        assert sibling.get_status() == TradeStatus.planned
        assert trade.get_status() == TradeStatus.failed
        assert has_unresolved_hypercore_accounting(trade)
        if failure == "capped":
            assert audit is None
        elif failure == "missing_spot_proof":
            assert set(audit["submitted"]) == {"perp_to_spot"}
            assert not audit["completed"]
        else:
            assert set(audit["submitted"]) == {"perp_to_spot", "spot_to_evm"}
            assert set(audit["completed"]) == ({"perp_to_spot"} if failure == "bridge" else {"perp_to_spot", "spot_to_evm"})
        assert state.portfolio.get_default_reserve_position().quantity == Decimal("471.824216")
    else:
        assert run.halt is None
        assert sibling.get_status() == TradeStatus.success
        assert set(audit["submitted"]) == {"perp_to_spot", "spot_to_evm"}
        assert trade.get_status() == TradeStatus.repaired
        assert trade.failed_at is not None
        assert trade.executed_quantity == 0
        assert not has_unresolved_hypercore_accounting(trade)
        assert audit["safe_credit_tx"] == "0xe0"
        assert state.portfolio.get_default_reserve_position().quantity == Decimal("489.99")
        position = state.portfolio.get_position_by_id(trade.position_id)
        if same_position:
            assert position.is_open() and position.get_quantity() == 10
        elif opening_deposit:
            assert position.is_closed() and position.get_quantity() == 0
        else:
            assert position.get_quantity() == Decimal("11144.875437")
        correction, = (t for t in state.portfolio.get_all_trades() if t.repaired_trade_id == trade.trade_id)
        assert "Credited 28.165784 USDC back to reserves" in correction.notes
        assert "0xe0" in correction.notes


@pytest.mark.parametrize("missing_queue", [False, True])
def test_unattributed_rejection_cannot_authorise_another_retry(missing_queue: bool) -> None:
    """A missing queue or a stale execution cannot prove another rejection.

    1. Return a lone rejection or an execution from the previous attempt.
    2. Check the executor keeps the allocation and stops before the sibling.
    """
    # 1. Return a lone rejection or an execution from the previous attempt.
    run = _execute_two_top_ups(
        HypercoreDepositVerificationError("price observation timed out"),
        sibling_vault=SIBLING_VAULT,
        explorer_txs=[{
            "time": RECEIPT_MS + 4000, "block": 201, "user": SAFE_ADDRESS,
            "hash": "0xexecution", "error": "Unexpected action error", "action": DEPOSIT_ACTION,
        }] if missing_queue else None,
        retry_outcomes=None if missing_queue else ["Unexpected action error"],
    )
    # 2. Check the executor keeps the allocation and stops before the sibling.
    first, sibling = run.trades
    assert run.halt is not None and first.is_failed()
    assert len(first.blockchain_transactions) == (3 if missing_queue else 4)
    assert len(first.other_data.get("hypercore_deposit_rejections", [])) == (0 if missing_queue else 1)
    assert first.other_data["hypercore_stranded_usdc"]["location"] == "hypercore_perp_or_vault"
    assert sibling.get_status() == TradeStatus.planned
    assert run.reserve.quantity == Decimal("471.824216")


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
