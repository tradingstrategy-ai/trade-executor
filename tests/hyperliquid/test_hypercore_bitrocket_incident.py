"""Replay the remaining buy batch from the 21 December 2026 Hyper-AI incident."""

import datetime
import time
from dataclasses import replace
from decimal import Decimal
from unittest.mock import MagicMock

import pytest
from tradingstrategy.chain import ChainId
from tradingstrategy.exchange import ExchangeUniverse
from tradingstrategy.timebucket import TimeBucket
from tradingstrategy.universe import Universe

from tradeexecutor.ethereum.execution import EthereumExecution
from tradeexecutor.ethereum.vault.hypercore_routing import HypercoreVaultRouting, raw_to_usdc, usdc_to_raw
from tradeexecutor.ethereum.vault.hypercore_valuation import HypercoreVaultPricing
from tradeexecutor.ethereum.vault.hypercore_vault import create_hypercore_vault_pair
from tradeexecutor.state.blockhain_transaction import BlockchainTransaction
from tradeexecutor.state.identifier import AssetIdentifier, TradingPairIdentifier
from tradeexecutor.state.state import State
from tradeexecutor.state.trade import TradeExecution, TradeStatus
from tradeexecutor.strategy.alpha_model import AlphaModel
from tradeexecutor.strategy.execution_model import ExecutionHaltableIssue
from tradeexecutor.strategy.generic.generic_router import GenericRouting
from tradeexecutor.strategy.pandas_trader.position_manager import PositionManager
from tradeexecutor.strategy.redemption import DepositCheckResult, DepositCheckStage


BITROCKET = "0xa415c4ded17cac76a1d81a54d9f4aeb48ffd4dd0"
LEADER_FRACTION = Decimal("0.05548569402288007")
BITROCKET_EQUITY = Decimal("36576.250537")
LEADER_SHARE_REJECTION = "Deposit causes leader share to drop below 5%."


@pytest.mark.parametrize("scenario", ["original", "stable_capacity", "falling_capacity"])
def test_bitrocket_leader_dilution_incident(scenario: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Replay the BitRocket order and verify whether the remaining buys can run.

    Production log at https://hyper-ai.tradingstrategy.ai/logs recorded the
    amounts for trades #1992–#1995 and the leader fraction during diagnosis.
    HyperCore rejected #1992 even though its EVM transaction succeeded.
    https://app.hyperliquid.xyz/explorer/tx/0x76fd4c47500f002d7877044b6b18f8000038642ceb021eff1ac5f79a0f02da18

    BitRocket's 00:11:41 UTC equity sample from vaultDetails approximates its
    equity around the 01:27:30 UTC rejection. The replay starts after the
    two preceding sells, with their proceeds already in cash. The remaining
    vaults have simulated capacity and fills.

    1. Replay the incident's four buy amounts through live pricing and sizing.
    2. Execute against a simulated HyperCore venue with the 5% leader floor.
    3. Check that the original order freezes the position and halts the batch,
       while the fix either fills a smaller order or expires it before funding.
    """
    # 1. Seed the remaining batch and supply vaultDetails without network calls.
    timestamp = datetime.datetime(2026, 12, 21, 1, 27, 30)
    state = State()
    state.portfolio.next_trade_id = 1992
    state.portfolio.next_position_id = 583
    usdc = AssetIdentifier(999, "0x0000000000000000000000000000000000000002", "USDC", 6)
    reserve = state.portfolio.initialise_reserves(usdc, reserve_token_price=1.0)
    # The diagnostic's post-failure Safe balance plus the stranded principal.
    initial_cash = Decimal("7573.039067") + Decimal("7315.799596")
    reserve.quantity = initial_cash
    requested = (7315.799596000001, 874.2975587939935, 1136.3915885520066, 4829.344112232828)
    model = AlphaModel(timestamp=timestamp)
    for pair_id, name in enumerate(("BitRocket", "Gucky_4coi", "Hindenburg", "Citadel"), start=1):
        address = BITROCKET if pair_id == 1 else f"0x{100 + pair_id:040x}"
        pair = create_hypercore_vault_pair(quote=usdc, vault_address=address, internal_id=pair_id)
        pair.base = replace(pair.base, address=address, token_symbol=name)
        model.set_signal(pair, 1.0)
    model.select_top_signals(count=4)
    for pair_id, amount in enumerate(requested, start=1):
        signal = model.get_signal_by_pair_id(pair_id)
        signal.position_target = amount
        signal.normalised_weight = amount / sum(requested)

    session = MagicMock()
    bitrocket_equity = BITROCKET_EQUITY

    def vault_details(payload: dict, **kwargs: object) -> MagicMock:
        """Present the fixture equity as freshly observed at each replay step."""
        address = payload["vaultAddress"]
        is_bitrocket = address == BITROCKET
        response = MagicMock()
        response.json.return_value = {
            "name": "BitRocket" if is_bitrocket else "Sibling vault",
            "vaultAddress": address,
            "leader": "0x" + "1" * 40,
            "relationship": {"type": "normal"},
            "isClosed": False,
            "allowDeposits": True,
            "leaderFraction": float(LEADER_FRACTION) if is_bitrocket else 0.1,
            "portfolio": [["day", {"accountValueHistory": [
                [int(time.time() * 1000), str(bitrocket_equity if is_bitrocket else 100_000)],
            ]}]],
        }
        return response

    session.post_info.side_effect = vault_details
    pricing = HypercoreVaultPricing(value_func=None, session_factory=lambda pair: session)
    routing = object.__new__(HypercoreVaultRouting)
    routing._session = session
    routing.simulate = False
    if scenario == "original":
        # Reproduce the old policy for these open vaults. Permission passed
        # the 5.5% entry check and did not impose a positive amount limit.
        check_deposit = pricing.check_deposit

        def permission_only(
            ts: datetime.datetime | None,
            pair: TradingPairIdentifier,
            *,
            stage: DepositCheckStage = DepositCheckStage.unknown,
        ) -> DepositCheckResult:
            return replace(check_deposit(ts, pair, stage=stage), requires_deposit_limit=False, max_deposit=None)

        monkeypatch.setattr(pricing, "check_deposit", permission_only)
        monkeypatch.setattr(routing, "check_trade_before_execution", lambda trade: None)

    universe = Universe(TimeBucket.h1, {ChainId.hypercore}, exchange_universe=ExchangeUniverse({}))
    manager = PositionManager(timestamp, universe, state, pricing)
    model.update_old_weights(state.portfolio, ignore_credit=False)
    model.calculate_target_positions(manager, investable_equity=float(initial_cash))
    trades = model.generate_rebalance_trades_and_triggers(manager, min_trade_threshold=5.0, cap_buys_to_sync_cash=True)
    assert [trade.trade_id for trade in trades] == [1992, 1993, 1994, 1995]
    bitrocket, *siblings = trades
    assert [usdc_to_raw(trade.get_planned_reserve()) for trade in siblings] == [874_297_558, 1_136_391_588, 4_829_344_112]

    # 2. Use real routing preflight and sequential accounting. Simulate
    # settlement and signing locally so the replay never sends a transaction.
    pair_configurator = MagicMock()
    pair_configurator.get_config.return_value.routing_model = routing
    pair_configurator.get_config.return_value.pricing_model = pricing
    dispatcher = GenericRouting(pair_configurator)
    monkeypatch.setattr(dispatcher, "prepare_trade_before_execution", MagicMock(return_value=None))
    monkeypatch.setattr(dispatcher, "setup_trades", MagicMock())
    monkeypatch.setattr(dispatcher, "recover_failed_trade", MagicMock())
    execution = MagicMock(spec=EthereumExecution)
    execution.max_slippage = None

    def settle_buy(router: GenericRouting, state: State, batch: list[TradeExecution], **kwargs: object) -> None:
        """Simulate venue acceptance by projecting the leader's share after the transfer."""
        trade, = batch
        amount = raw_to_usdc(usdc_to_raw(trade.get_planned_reserve()))
        trade.blockchain_transactions = [BlockchainTransaction(tx_hash=f"0x{trade.trade_id:064x}", status=True)]
        state.mark_broadcasted(timestamp, trade)
        if trade is bitrocket and LEADER_FRACTION * bitrocket_equity / (bitrocket_equity + amount) < Decimal("0.05"):
            trade.other_data["hypercore_failure_diagnosis"] = LEADER_SHARE_REJECTION
            trade.other_data["hypercore_stranded_usdc"] = {"location": "hypercore_perp"}
            trade.other_data["retain_reserve_allocation_on_failure"] = True
            state.mark_trade_failed(timestamp, trade)
            return
        state.mark_trade_success(timestamp, trade, 1.0, amount, amount, 0.0, 0.0)

    execution._execute_trade_batch.side_effect = settle_buy
    if scenario == "falling_capacity":
        bitrocket_equity -= Decimal(500)

    # 3. The old order stops the basket. Both guarded outcomes let all three
    # later orders settle and leave no funded cash stranded on HyperCore.
    args = (execution, timestamp, state, trades, dispatcher, MagicMock(), True, False, False)
    if scenario == "original":
        assert usdc_to_raw(bitrocket.get_planned_reserve()) == 7_315_799_596
        with pytest.raises(ExecutionHaltableIssue, match=r"remaining_trade_ids=\[1993, 1994, 1995\]") as failure:
            EthereumExecution._execute_trades_sequentially(*args)
        assert LEADER_SHARE_REJECTION in str(failure.value)
        assert bitrocket.get_status() == TradeStatus.failed
        assert bitrocket.reserve_currency_allocated == pytest.approx(Decimal("7315.799596"))
        assert 583 in state.portfolio.frozen_positions
        assert all(trade.get_status() == TradeStatus.planned for trade in siblings)
        return

    assert usdc_to_raw(bitrocket.get_planned_reserve()) == 3_812_276_260
    EthereumExecution._execute_trades_sequentially(*args)
    assert not state.portfolio.frozen_positions
    assert all(trade.is_success() for trade in siblings)
    assert all(not trade.reserve_currency_allocated for trade in trades)
    assert reserve.quantity == pytest.approx(initial_cash - sum(trade.get_planned_reserve() for trade in trades if trade.is_success()))
    if scenario == "stable_capacity":
        assert bitrocket.is_success()
        assert bitrocket.executed_reserve == Decimal("3812.276260")
    else:
        assert bitrocket.get_status() == TradeStatus.expired
        assert "exceeds" in bitrocket.other_data["execution_preflight_reason"]
        assert bitrocket.started_at is None
        assert not bitrocket.blockchain_transactions
