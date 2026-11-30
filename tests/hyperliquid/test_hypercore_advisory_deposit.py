"""Account for submitted deposits without waiting for market equity to recover.

The protocol boundaries are mocked because these tests must never transfer
funds. Accounting, sequential execution, freezing and JSON persistence remain
real so a warning cannot conceal a reserve refund or stop the next trade.
"""

import datetime
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from decimal import Decimal
from unittest.mock import MagicMock, patch

import pytest
import requests
from eth_defi.hyperliquid.api import HypercoreDepositVerificationError, UserVaultEquity
from hexbytes import HexBytes

from tradeexecutor.ethereum.execution import EthereumExecution
from tradeexecutor.ethereum.vault.hypercore_routing import HYPERLIQUID_EXPLORER_URL, HypercoreVaultRouting
from tradeexecutor.ethereum.vault.hypercore_vault import HLP_VAULT_ADDRESS, create_hypercore_vault_pair
from tradeexecutor.state.blockhain_transaction import BlockchainTransaction
from tradeexecutor.state.identifier import AssetIdentifier
from tradeexecutor.state.position import TradingPosition
from tradeexecutor.state.reserve import ReservePosition
from tradeexecutor.state.state import State, TradeType
from tradeexecutor.state.trade import TradeExecution, TradeStatus, has_unresolved_hypercore_accounting
from tradeexecutor.strategy.execution_model import ExecutionHaltableIssue


#: Phase-3 receipt time in every scenario; HyperCore executes a few seconds later.
RECEIPT_AT = datetime.datetime(2026, 10, 8)
RECEIPT_MS = int((RECEIPT_AT - datetime.datetime(1970, 1, 1)).total_seconds() * 1000)

#: Operator runbook whose console step the recovery test executes verbatim.
RUNBOOK = Path(__file__).parents[2] / "docs" / "hypercore-rejected-deposit-recovery.md"


@dataclass
class TopUpRun:
    """Two top-ups executed sequentially through the production settlement path."""

    state: State
    reserve: ReservePosition
    position: TradingPosition
    trades: list[TradeExecution]
    execution: MagicMock
    price_read: MagicMock
    diagnosis: MagicMock
    verification: MagicMock
    halt: ExecutionHaltableIssue | None


def _execute_two_top_ups(
    first_observation: object,
    evidence: object,
    amounts: tuple[Decimal, ...] = (Decimal("28.175784"), Decimal("10")),
) -> TopUpRun:
    """Settle top-ups, by default 28.175784 and 10 USDC, of an existing 11,144.875437 USDC holding.

    Signing, broadcasting and HyperCore reads are replaced by fixtures because
    the tests must never move funds. Reserve allocation, freezing, settlement
    accounting and the sequential halt are the real implementation.

    :param first_observation:
        Result or exception of the first trade's equity observation. The
        second trade's observation always confirms.
    :param evidence:
        Side effect for the ledger and explorer reads: an exception, or a
        callable taking ``(url, payload)``.
    :param amounts:
        Top-up sizes in USDC, settled in order.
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
    trades: list[TradeExecution] = []
    for amount in amounts:
        _, trade, _ = state.create_trade(RECEIPT_AT, pair, quantity=None, reserve=amount, assumed_price=1.0, trade_type=TradeType.rebalance, reserve_currency=usdc, reserve_currency_price=1.0)
        trades.append(trade)

    routing = object.__new__(HypercoreVaultRouting)
    routing.web3 = MagicMock()
    routing.deployer = MagicMock()
    routing.lagoon_vault = MagicMock()
    routing.lagoon_vault.safe_address = "0xSAFE"
    routing.chain_id = 999
    routing.simulate = False
    routing._session = MagicMock()
    phase2 = BlockchainTransaction(tx_hash="0xbbb", status=True)
    phase3 = BlockchainTransaction(tx_hash="0xccc", status=True)
    baseline = UserVaultEquity(pair.pool_address, Decimal("11144.875437"), datetime.datetime(2030, 1, 1))
    confirmed = UserVaultEquity(pair.pool_address, Decimal("11173.051221"), datetime.datetime(2030, 1, 1))
    verification = MagicMock(side_effect=[first_observation] + [confirmed] * (len(amounts) - 1))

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
        patch.object(routing, "_post_hyperliquid_json", side_effect=evidence),
        # The diagnosis reads every HyperCore endpoint and is unchanged here;
        # only the phase label it receives is under test.
        patch.object(routing, "diagnose_hyperliquid_vault_redemption_failure", return_value="diagnosis") as diagnosis,
    ):
        try:
            EthereumExecution._execute_trades_sequentially(execution, RECEIPT_AT, state, trades, router, MagicMock(), False, False, False)
            halt = None
        except ExecutionHaltableIssue as e:
            halt = e
    return TopUpRun(state, reserve, position, trades, execution, price_read, diagnosis, verification, halt)


@pytest.mark.parametrize("observation", ["falling_equity", "missing", "request_error", "malformed", "confirmed", "settlement_error"])
def test_advisory_deposit_preserves_accounting_and_sequential_progress(observation: str, caplog: pytest.LogCaptureFixture) -> None:
    """Continue the basket with the submitted fill and a durable warning.

    The ledger and explorer are unavailable here, so the evidence check cannot
    decide and the #1765 advisory behaviour must be exactly as before.

    1. Execute an existing holding's two top-ups with final observation failures or normal confirmation.
    2. Check fills, cash, capital cleanup, warning persistence and settlement error propagation.
    """
    # 1. Reproduce #1765's market movement independently of the newly
    # submitted capital, with every HyperCore evidence read failing.
    confirmed = UserVaultEquity(HLP_VAULT_ADDRESS["mainnet"], Decimal("11173.051221"), datetime.datetime(2030, 1, 1))
    outcome = {
        "falling_equity": HypercoreDepositVerificationError("could not be verified within 60.0s; existing equity: 11144.875437; last queried equity: 11146.946569"),
        "missing": None,
        "request_error": requests.Timeout("response exceeded the settlement deadline"),
        "malformed": ValueError("invalid equity response"),
        "confirmed": confirmed,
        "settlement_error": requests.Timeout("response exceeded the settlement deadline"),
    }[observation]
    unavailable = requests.ConnectionError("Hyperliquid unavailable")
    if observation == "settlement_error":
        # A read-only failure may be accepted; an accounting failure may
        # not. This guard prevents a later refactor widening the catch.
        with patch.object(State, "mark_trade_success", side_effect=RuntimeError("accounting error")), pytest.raises(RuntimeError, match="accounting error"):
            _execute_two_top_ups(outcome, unavailable)
        return
    run = _execute_two_top_ups(outcome, unavailable)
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
        assert "HyperCore ledger could not be read" in warnings[0]
        assert warnings[0] in saved.notes
        assert run.price_read.call_count == 1


@pytest.mark.parametrize("scenario", ["ledger_confirmed", "rejected", "missing_row_without_explorer_error"])
def test_unconfirmed_deposit_is_classified_from_hypercore_evidence(scenario: str, caplog: pytest.LogCaptureFixture) -> None:
    """Book or fail an unconfirmed deposit from HyperCore's own record of it.

    Trade #1931 (2026-11-29) was rejected by HyperCore after a successful
    receipt and booked as a fill, which showed a false -99% position. A
    ledger row must book the fill without a warning, an explorer execution
    error must fail it without a fill, and anything less must keep the
    advisory booking so an API outage cannot halt the basket.

    1. Execute two top-ups whose first equity observation fails, with scripted ledger and explorer responses.
    2. Check the credited case books both fills without a warning.
    3. Check the rejected case books no fill, retains the allocation, alerts, halts the basket and survives a save.
    4. Check that a missing ledger row without an explorer error keeps the advisory booking.
    """
    # 1. The explorer lists the enqueued action without an error and its
    # execution with one, as it did for trade #1931.
    pool = HLP_VAULT_ADDRESS["mainnet"]
    ledger_rows = {
        "ledger_confirmed": [{"time": RECEIPT_MS + 4000, "hash": "0xledger", "delta": {"type": "vaultDeposit", "vault": pool, "usdc": "28.175784"}}],
        "rejected": [{"time": RECEIPT_MS - 2000, "hash": "0xother", "delta": {"type": "accountClassTransfer", "usdc": "28.175784", "toPerp": True}}],
        "missing_row_without_explorer_error": [],
    }[scenario]
    deposit_action = {"type": "vaultTransfer", "vaultAddress": pool, "isDeposit": True, "usd": 28175784}
    explorer_txs = [{"time": RECEIPT_MS, "hash": "0xenqueue", "error": None, "action": deposit_action}]
    if scenario == "rejected":
        explorer_txs.append({"time": RECEIPT_MS + 4000, "hash": "0xexecution", "error": "Unexpected action error", "action": deposit_action})

    def hyperliquid(url: str, payload: dict) -> object:
        """Answer the two public reads the classifier makes."""
        if url == HYPERLIQUID_EXPLORER_URL:
            assert payload == {"type": "userDetails", "user": "0xSAFE"}
            return {"txs": explorer_txs}
        assert payload["type"] == "userNonFundingLedgerUpdates"
        assert payload["startTime"] == RECEIPT_MS - 10_000
        return ledger_rows

    falling = HypercoreDepositVerificationError("could not be verified within 60.0s; existing equity: 11144.875437; last queried equity: 11144.875437")
    with caplog.at_level(logging.WARNING):
        run = _execute_two_top_ups(falling, hyperliquid)
    warnings = [record.message for record in caplog.records if record.message.startswith("UNVERIFIED HyperCore deposit")]

    if scenario == "ledger_confirmed":
        # 2. The ledger row is the receipt that equity could not provide.
        assert run.halt is None
        assert all(trade.get_status() == TradeStatus.success for trade in run.trades)
        assert run.reserve.quantity == Decimal("461.824216")
        assert run.trades[0].other_data["hypercore_reconciled_deposit_hash"] == "0xledger"
        assert not warnings
        assert "UNVERIFIED" not in (run.trades[0].notes or "")
    elif scenario == "rejected":
        # 3. Nothing reached the vault: no fill, the allocation stays retained
        # as stranded perp USDC, the next trade is not sent, the alert carries
        # what the runbook needs, and the reloaded state is what repair and
        # correct-accounts will see.
        assert "Sequential trade execution stopped" in str(run.halt)
        assert run.execution._execute_trade_batch.call_count == 1
        assert run.diagnosis.call_args.args[2] == "deposit_perp_to_vault_rejected"
        errors = [record.message for record in caplog.records if record.message.startswith("REJECTED HyperCore vault deposit")]
        assert len(errors) == 1
        for expected in ("0xSAFE", "28.175784 USDC (raw 28175784)", "0xaaa", "0xccc", "0xexecution", "Unexpected action error", "hypercore-rejected-deposit-recovery.md"):
            assert expected in errors[0]
        assert not warnings
        restored = State.from_json(run.state.to_json())
        position = restored.portfolio.frozen_positions[run.position.position_id]
        rejected = position.trades[run.trades[0].trade_id]
        assert rejected.get_status() == TradeStatus.failed
        assert position.get_quantity() == Decimal("11144.875437")
        assert rejected.reserve_currency_allocated == Decimal("28.175784")
        assert restored.portfolio.get_default_reserve_position().quantity == Decimal("471.824216")
        assert rejected.other_data["hypercore_stranded_usdc"]["location"] == "hypercore_perp"
        assert rejected.other_data["hypercore_deposit_rejection"]["execution_hash"] == "0xexecution"
        assert has_unresolved_hypercore_accounting(rejected)
        assert errors[0] in rejected.notes
    else:
        # 4. A missing row alone may be an incomplete read, so the
        # advisory booking and its warning stay as before.
        assert run.halt is None
        assert all(trade.get_status() == TradeStatus.success for trade in run.trades)
        assert len(warnings) == 1
        assert "no failed vaultTransfer in the explorer" in warnings[0]



@pytest.mark.parametrize("shape", ["booked_opening", "marked_top_up", "capped_refused"])
def test_runbook_console_step_reverses_rejected_deposit(shape: str) -> None:
    """Run the runbook's console step on both shapes of rejected deposit.

    The operator pastes this block into production state, so a broken block
    would corrupt live accounting. It must zero the fill, credit the reserve
    with the deposit exactly once, leave no unresolved HyperCore marker and
    close or unfreeze the position, for a fill booked before detection
    existed (trade #1931) and for a trade the detection failed. It must refuse
    a deposit whose reserve was partly refunded, without touching state.

    1. Build the shape: #1931's booked opening, a detected rejection of a top-up, or a capped booked opening.
    2. Execute the console block from docs/hypercore-rejected-deposit-recovery.md with the console's bindings.
    3. Check reserve, trade, position and markers, then that the result survives a save.
    """
    # 1. Trade #1931's figures: 725.106528 USDC booked reserve after spending
    # 591.379335 USDC on a deposit HyperCore rejected.
    usdc = AssetIdentifier(999, "0x0000000000000000000000000000000000000002", "USDC", 6)
    pair = create_hypercore_vault_pair(quote=usdc, vault_address=HLP_VAULT_ADDRESS["mainnet"], internal_id=1)
    if shape == "marked_top_up":
        pool = HLP_VAULT_ADDRESS["mainnet"]
        deposit_action = {"type": "vaultTransfer", "vaultAddress": pool, "isDeposit": True, "usd": 28175784}

        def hyperliquid(url: str, payload: dict) -> object:
            """Return an empty ledger and an explorer execution error."""
            if url == HYPERLIQUID_EXPLORER_URL:
                return {"txs": [{"time": RECEIPT_MS + 4000, "hash": "0xexecution", "error": "Unexpected action error", "action": deposit_action}]}
            return []

        run = _execute_two_top_ups(HypercoreDepositVerificationError("could not be verified within 60.0s"), hyperliquid, amounts=(Decimal("28.175784"),))
        assert run.halt is not None
        state, trade, expected_reserve = run.state, run.trades[0], Decimal(500)
    else:
        state = State()
        state.portfolio.initialise_reserves(usdc, reserve_token_price=1.0)
        state.portfolio.get_default_reserve_position().quantity = Decimal("725.106528")
        _, trade, _ = state.create_trade(RECEIPT_AT, pair, quantity=None, reserve=Decimal("591.379335"), assumed_price=1.0, trade_type=TradeType.rebalance, reserve_currency=usdc, reserve_currency_price=1.0)
        trade.mark_success(RECEIPT_AT, 1.0, Decimal("591.379335"), Decimal("591.379335"), 0, 0, force=True)
        trade.add_note("UNVERIFIED HyperCore deposit: trade #1931")
        if shape == "capped_refused":
            trade.other_data["hypercore_capped_deposit_raw"] = 591379335
        expected_reserve = Decimal("1316.485863")
    position = state.portfolio.get_position_by_id(trade.position_id)
    before = state.to_json()

    # 2. The console binds ``state`` and ``store``; the operator sets the
    # trade ID and the verified execution hash. The store is a mock because
    # saving is the console's concern, not the block's.
    block = re.search(r"<!-- console-step -->\n```python\n(.*?)```", RUNBOOK.read_text(), re.DOTALL).group(1)
    store = MagicMock()
    bindings = {"state": state, "store": store, "TRADE_ID": trade.trade_id, "EXECUTION_HASH": "0xexecution"}
    if shape == "capped_refused":
        with pytest.raises(AssertionError, match="capped deposit"):
            exec(block, bindings)
        assert state.to_json() == before
        store.sync.assert_not_called()
        return
    exec(block, bindings)

    # 3. The fill is gone, the deposit is back in the reserve once, and the
    # executor's restart guards no longer see unresolved HyperCore capital.
    store.sync.assert_called_once_with(state)
    restored = State.from_json(state.to_json())
    saved = restored.portfolio.get_trade_by_id(trade.trade_id)
    saved_position = restored.portfolio.get_position_by_id(position.position_id)
    assert restored.portfolio.get_default_reserve_position().quantity == expected_reserve
    assert saved.get_status() == TradeStatus.repaired
    assert saved.executed_quantity == 0
    assert saved.reserve_currency_allocated == 0
    assert not has_unresolved_hypercore_accounting(saved)
    assert "0xexecution" in saved.notes
    assert not restored.portfolio.frozen_positions
    if shape == "booked_opening":
        assert saved_position.is_closed()
        assert saved_position.get_quantity() == 0
        assert saved_position.get_realised_profit_usd() == pytest.approx(0)
    else:
        assert position.position_id in restored.portfolio.open_positions
        assert saved_position.get_quantity() == Decimal("11144.875437")
