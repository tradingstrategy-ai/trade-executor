"""Sized live vault orders use the venue's current denomination or share floor."""

import datetime
from copy import deepcopy
from dataclasses import replace
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from eth_defi.erc_4626.vault_protocol.morpho.vault_v2 import MorphoV2Vault
from eth_defi.token import TokenDetails
from eth_defi.vault.deposit_redeem import VaultFlowUnavailable
from requests.exceptions import ConnectionError

from tradeexecutor.backtest.backtest_pricing import BacktestPricing
from tradeexecutor.ethereum.vault.vault_live_pricing import VaultPricing
from tradeexecutor.state.state import State
from tradeexecutor.strategy.alpha_model import AlphaModel, TradingPairSignal
from tradeexecutor.strategy.execution_context import ExecutionContext, ExecutionMode
from tradeexecutor.strategy.generic.generic_pricing_model import GenericPricing
from tradeexecutor.strategy.pandas_trader.position_manager import PositionManager
from tradeexecutor.strategy.redemption import RedemptionBlockReason, RedemptionCheckResult, VaultTradeMinimumReason
from tradeexecutor.testing.unit_test_trader import UnitTestTrader
from tradeexecutor.testing.vault_protocol_universe import create_vault_protocol_universe


def test_live_vault_trade_minimums_recheck_exact_amounts(monkeypatch: pytest.MonkeyPatch) -> None:
    """ECO tried to deposit 235.608859 USDC into aHYPERLOOP with a 1,000 USDC floor.

    1. Route the deposit through generic and live vault pricing. Check the
       actual refused amount, one raw unit under the floor, and equality.
    2. Run redemption against a distinct share-token floor with 18 decimals.
       A USDC-unit or notional-value comparison would get this wrong.
       Reconcile a planned equality that is one raw share short in custody.
    3. Refuse a redemption when the minimum read errors. Allow a deposit
       with an unknown floor and verify the separate enum and message.
    """
    # 1. Use live pricing and raw token conversions. Replace only the
    # adapter and provider reads so the test controls the floor and can
    # distinguish a one-unit shortfall from equality without a fork.
    pair = next(create_vault_protocol_universe().iterate_pairs())
    vault = SimpleNamespace(
        denomination_token=TokenDetails(contract=None, symbol=pair.quote.token_symbol, decimals=pair.quote.decimals),
        share_token=TokenDetails(contract=None, symbol=pair.base.token_symbol, decimals=pair.base.decimals),
        fetch_minimum_deposit=Mock(return_value=Decimal(1000)),
        fetch_minimum_redemption=Mock(return_value=Decimal("0.000000000000010001")),
    )
    live_pricing = VaultPricing(None)
    monkeypatch.setattr(live_pricing, "get_vault", lambda pair: vault)
    pricing = GenericPricing(SimpleNamespace(get_pricing=lambda pair: live_pricing))
    check = pricing.check_vault_trade_minimum(pair, Decimal("235.608859"), is_buy=True)
    assert check.is_refusal
    assert check.reason_code is VaultTradeMinimumReason.below_minimum
    assert "235608859 below minimum 1000000000" in check.message
    check = pricing.check_vault_trade_minimum(pair, Decimal("999.999999999"), is_buy=True)
    assert "999999999 below minimum 1000000000" in check.message
    assert pricing.check_vault_trade_minimum(pair, Decimal(1000), is_buy=True) is None

    # 2. An executable redemption must reach the share floor in raw units.
    check = pricing.check_vault_trade_minimum(pair, Decimal("0.00000000000001"), is_buy=False)
    assert check.is_refusal
    assert check.reason_code is VaultTradeMinimumReason.below_minimum
    assert "10000 below minimum 10001" in check.message
    exact_minimum = vault.fetch_minimum_redemption.return_value
    assert pricing.check_vault_trade_minimum(pair, exact_minimum, is_buy=False) is None
    owner = "0x" + "9" * 40
    live_pricing.owner_address_resolver = Mock(return_value=owner)
    vault.share_token.fetch_raw_balance_of = Mock(return_value=10001)
    assert pricing.check_vault_trade_minimum(pair, exact_minimum, is_buy=False) is None
    vault.share_token.fetch_raw_balance_of.assert_called_once_with(owner)
    vault.share_token.fetch_raw_balance_of.return_value = 10000
    check = pricing.check_vault_trade_minimum(pair, exact_minimum, is_buy=False)
    assert "10000 below minimum 10001" in check.message
    vault.share_token.fetch_raw_balance_of.reset_mock()
    live_pricing.owner_address_resolver.reset_mock()
    assert pricing.check_vault_trade_minimum(pair, Decimal("0.00000000000001"), is_buy=False) is not None
    vault.share_token.fetch_raw_balance_of.assert_not_called()
    live_pricing.owner_address_resolver.assert_not_called()
    live_pricing.owner_address_resolver = None

    # 3. Retry after a provider failure and keep credentials out of diagnostics.
    vault.fetch_minimum_redemption.side_effect = ConnectionError("provider URL with credentials")
    check = pricing.check_vault_trade_minimum(pair, Decimal(1), is_buy=False)
    assert check.is_refusal
    assert check.reason_code is VaultTradeMinimumReason.minimum_unavailable
    assert "minimum unavailable (ConnectionError)" in check.message
    assert "credentials" not in check.message
    vault.fetch_minimum_redemption.side_effect = None
    assert pricing.check_vault_trade_minimum(pair, Decimal(1), is_buy=False) is None
    vault.fetch_minimum_deposit.return_value = None
    check = pricing.check_vault_trade_minimum(pair, Decimal(1), is_buy=True)
    assert check.reason_code is VaultTradeMinimumReason.minimum_deposit_unknown
    assert not check.is_refusal
    assert check.message == "Deposit minimum unknown. Using a zero minimum."
    vault.fetch_minimum_deposit.side_effect = ConnectionError("provider URL with credentials")
    check = pricing.check_vault_trade_minimum(pair, Decimal(1), is_buy=True)
    assert check.reason_code is VaultTradeMinimumReason.minimum_deposit_unknown
    assert not check.is_refusal
    assert "ConnectionError" in check.message and "credentials" not in check.message
    vault.fetch_minimum_deposit.side_effect = None
    vault.fetch_minimum_deposit.return_value = Decimal(0)
    assert pricing.check_vault_trade_minimum(pair, Decimal(1), is_buy=True) is None

    # A verified floor remains binding when token units cannot be validated.
    vault.fetch_minimum_deposit.return_value = Decimal(1000)
    vault.denomination_token.convert_to_raw = Mock(side_effect=ConnectionError("token read timed out"))
    check = pricing.check_vault_trade_minimum(pair, Decimal(1), is_buy=True)
    assert check.reason_code is VaultTradeMinimumReason.minimum_unavailable
    assert check.is_refusal


def test_vault_rebalance_floors_use_cash_capped_adjustments(monkeypatch: pytest.MonkeyPatch) -> None:
    """Prevent ECO's aHYPERLOOP under-minimum order before trading or bridge planning.

    1. Size a full vault close and a top-up against cash plus the expected
       sale proceeds, as ECO does with synchronous proceeds.
    2. Refuse the close because its shares are below the redemption floor.
       The supported cash cap must remove the false proceeds even without
       opt-in. The resulting top-up is below the deposit floor and must also
       be refused although the existing position is large enough.
    3. Let the capped top-up through if its deposit minimum is unknown.
    4. Verify historical mode performs no live minimum read.
    5. End at equality and verify each planned amount reaches its own floor.
    6. Refuse an exact redemption and exclude its sale proceeds.
    7. Cap buys and emitted sale proceeds after custody reconciliation.
    8. Keep a positive live vault adjustment from bypassing the sell gate.
    """
    # 1. Two existing positions and $700 cash. The intended $1,000 top-up
    # depends on a $400 sale. Use local prices and mock the adapter reads
    # so the ordinary sizing path can exercise changes in both minima.
    universe = create_vault_protocol_universe()
    sell_pair, buy_pair = [
        next(pair for pair in universe.iterate_pairs() if pair.get_vault_name() == name)
        for name in ("Generic", "Gains")
    ]
    state = State()
    state.portfolio.initialise_reserves(sell_pair.quote, reserve_token_price=1.0)
    state.portfolio.get_default_reserve_position().quantity = Decimal(2300)
    ts = datetime.datetime(2025, 4, 9)
    trader = UnitTestTrader(state, price_impact=1.0)
    trader.time_travel(ts - datetime.timedelta(days=1))
    held_position, _ = trader.buy(sell_pair, Decimal(200), 2.0)
    buy_position, _ = trader.buy(buy_pair, Decimal(1200), 1.0)
    held_position.last_token_price = 2.0
    historical_prices = BacktestPricing(universe, None, three_leg_resolution=False)
    manager = PositionManager(ts, universe, state, historical_prices)
    live = ExecutionContext(ExecutionMode.real_trading)
    sell_minimum = Mock(return_value=Decimal(201))
    buy_minimum = Mock(return_value=Decimal(1000))
    adapters = {
        sell_pair.internal_id: SimpleNamespace(
            share_token=TokenDetails(contract=None, symbol=sell_pair.base.token_symbol, decimals=sell_pair.base.decimals),
            fetch_minimum_redemption=sell_minimum,
        ),
        buy_pair.internal_id: SimpleNamespace(
            denomination_token=TokenDetails(contract=None, symbol=buy_pair.quote.token_symbol, decimals=buy_pair.quote.decimals),
            fetch_minimum_deposit=buy_minimum,
        ),
    }
    live_pricing = VaultPricing(None)
    monkeypatch.setattr(live_pricing, "get_vault", lambda pair: adapters[pair.internal_id])
    monkeypatch.setattr(historical_prices, "check_vault_trade_minimum", live_pricing.check_vault_trade_minimum)

    def make_alpha() -> AlphaModel:
        alpha = AlphaModel(ts)
        alpha.signals = {
            sell_pair.internal_id: TradingPairSignal(
                sell_pair, 0.0, old_pair=sell_pair, synthetic_pair=sell_pair,
                normalised_weight=0.0, old_value=400.0,
                position_adjust_usd=-400.0, position_adjust_quantity=-200.0,
            ),
            buy_pair.internal_id: TradingPairSignal(
                buy_pair, 1.0, old_pair=buy_pair, synthetic_pair=buy_pair,
                normalised_weight=1.0, old_value=1200.0,
                position_adjust_usd=1000.0, position_adjust_quantity=1000.0,
            ),
        }
        return alpha

    # 2. Neither a sale of the 200 shares nor the cash-capped $700 top-up
    # can execute. No accounting or pending trades are created.
    alpha = make_alpha()
    assert not alpha.generate_rebalance_trades_and_triggers(manager, execution_context=live)
    assert held_position.get_quantity() == Decimal(200)
    assert buy_position.get_quantity() == Decimal(1200)
    assert manager.get_current_cash() == pytest.approx(700)
    assert len(held_position.trades) == len(buy_position.trades) == 1
    missed = {row["event_type"]: row for row in alpha.get_missed_vault_events()}
    assert missed["redemption"]["missed_usd"] == pytest.approx(400)
    assert missed["redemption"]["reason_code"] == VaultTradeMinimumReason.below_minimum.value
    assert "below minimum" in missed["redemption"]["reason_message"]
    assert missed["deposit"]["missed_usd"] == pytest.approx(700)
    assert missed["deposit"]["reason_code"] == VaultTradeMinimumReason.below_minimum.value
    assert "700000000 below minimum 1000000000" in missed["deposit"]["reason_message"]

    # 3. The same funded top-up can proceed when the minimum read fails.
    unknown_manager = PositionManager(ts, universe, deepcopy(state), historical_prices)
    buy_minimum.side_effect = ConnectionError("read timed out")
    alpha = make_alpha()
    top_up, = alpha.generate_rebalance_trades_and_triggers(unknown_manager, execution_context=live)
    assert top_up.is_buy()
    assert top_up.get_planned_reserve() == Decimal(700)
    signal_data = alpha.signals[buy_pair.internal_id].other_data
    assert signal_data["vault_trade_minimum_reason_code"] == VaultTradeMinimumReason.minimum_deposit_unknown.value
    assert signal_data["vault_trade_minimum_reason"].endswith("Using a zero minimum.")
    assert "missed_deposit_usd" not in signal_data
    buy_minimum.side_effect = None

    # 4. Keep the historical simulation independent of the failing live floor.
    historical = ExecutionContext(ExecutionMode.backtesting)
    for reader in (sell_minimum, buy_minimum):
        reader.reset_mock()
    historical_manager = PositionManager(ts, universe, deepcopy(state), historical_prices)
    historical_orders = make_alpha().generate_rebalance_trades_and_triggers(
        historical_manager, execution_context=historical,
    )
    assert len(historical_orders) == 2
    sell_minimum.assert_not_called()
    buy_minimum.assert_not_called()

    # 5. Start a new decision against the same executed portfolio. At equality
    # both the complete exit and the $1,000 top-up can be planned.
    sell_minimum.return_value = Decimal(200)
    equality_manager = PositionManager(ts, universe, deepcopy(state), historical_prices)
    sell, buy = make_alpha().generate_rebalance_trades_and_triggers(equality_manager, execution_context=live)
    assert sell.closing
    assert sell.planned_quantity == Decimal(-200)
    assert buy.position_id == buy_position.position_id
    assert buy.get_planned_reserve() == Decimal(1000)

    # 6. A refused exact redemption also removes its proceeds before buy sizing.
    refused = RedemptionCheckResult(can_redeem=False, reason_code=RedemptionBlockReason.redemption_preflight_refused)
    exact_check = Mock(return_value=refused)
    monkeypatch.setattr(historical_prices, "check_vault_redemption_amount", exact_check)
    manager = PositionManager(ts, universe, deepcopy(state), historical_prices)
    buy_minimum.return_value = Decimal(0)
    top_up, = make_alpha().generate_rebalance_trades_and_triggers(manager, execution_context=live)
    assert top_up.is_buy() and top_up.get_planned_reserve() == Decimal(700)
    exact_check.assert_called_once_with(ts, sell_pair, Decimal(200))

    # 7. An executable floor can still leave the sized preflight to clip shares.
    sell_minimum.return_value = Decimal(197)
    original_sell_quote = historical_prices.get_sell_price

    def aligned_sell_quote(ts, pair, quantity):
        quote = original_sell_quote(ts, pair, quantity)
        return replace(quote, price=2.0, mid_price=2.0) if pair == sell_pair else quote

    monkeypatch.setattr(historical_prices, "get_sell_price", aligned_sell_quote)
    exact_check.return_value = RedemptionCheckResult(max_redemption=197)
    alpha = make_alpha()
    alpha.signals[buy_pair.internal_id].position_adjust_usd = 1100.0
    alpha.signals[buy_pair.internal_id].position_adjust_quantity = 1100.0
    manager = PositionManager(ts, universe, deepcopy(state), historical_prices)
    sell, top_up = alpha.generate_rebalance_trades_and_triggers(manager, execution_context=live)
    assert sell.closing and sell.planned_quantity == Decimal(-200)
    assert sell.planned_reserve == Decimal(394)
    assert alpha.signals[sell_pair.internal_id].position_adjust_usd == pytest.approx(-394)
    assert float(top_up.get_planned_reserve()) == pytest.approx(1094)

    # 8. A positive adjustment with a close target still checks the full exit.
    exact_check.reset_mock()
    exact_check.return_value = refused
    alpha = make_alpha()
    alpha.signals[sell_pair.internal_id].position_adjust_usd = 100.0
    alpha.signals[sell_pair.internal_id].position_adjust_quantity = 50.0
    manager = PositionManager(ts, universe, deepcopy(state), historical_prices)
    trades = alpha.generate_rebalance_trades_and_triggers(manager, execution_context=live)
    assert all(t.pair != sell_pair for t in trades)
    exact_check.assert_called_once_with(ts, sell_pair, Decimal(200))


def test_advisory_zero_uses_exact_redemption(monkeypatch: pytest.MonkeyPatch) -> None:
    """Let an advisory zero reach the sized preflight and preserve real limits.

    A false refusal pins the holding before execution. Use mocks to control
    onchain balances and adapter responses without moving any assets.

    1. Check the same zero with Morpho V2, ordinary and queued adapters.
    2. Simulate an allowed partial amount, a blocked larger amount and an unavailable read.
    """
    # 1. Check the same zero with Morpho V2, ordinary and queued adapters.
    pair = next(create_vault_protocol_universe().iterate_pairs())
    owner = "0x" + "9" * 40
    web3 = SimpleNamespace(eth=SimpleNamespace(block_number=123))
    pricing = VaultPricing(web3, owner_address_resolver=lambda pair: owner)
    manager = Mock()
    manager.has_synchronous_redemption.return_value = True
    manager.can_create_redemption_request.return_value = True
    morpho = Mock(spec=MorphoV2Vault)
    morpho.get_deposit_manager.return_value = manager
    morpho.share_token.fetch_balance_of.return_value = Decimal(20)
    ordinary = Mock()
    ordinary.get_deposit_manager.return_value = manager
    ordinary.vault_contract.functions.maxRedeem.return_value.call.return_value = 0
    ordinary.share_token.convert_to_decimals.return_value = Decimal(0)
    monkeypatch.setattr(pricing, "get_vault", lambda pair: ordinary)
    assert not pricing.check_redemption(None, pair).can_redeem
    assert pricing.check_vault_redemption_amount(None, pair, Decimal(1)) is None
    manager.has_synchronous_redemption.return_value = False
    assert pricing.get_max_redemption(None, pair) is None
    manager.has_synchronous_redemption.return_value = True
    monkeypatch.setattr(pricing, "get_vault", lambda pair: morpho)
    availability = pricing.check_redemption(None, pair)
    assert availability.can_redeem and availability.max_redemption is None

    # 2. Simulate an allowed partial amount, a blocked larger amount and an unavailable read.
    manager.create_redemption_request.return_value = SimpleNamespace(requires_settlement=False)
    assert pricing.check_vault_redemption_amount(None, pair, Decimal("1.25")).can_redeem
    manager.create_redemption_request.assert_called_once_with(owner=owner, shares=Decimal("1.25"))
    # Routing clips a small share-balance shortfall before making the request.
    morpho.share_token.fetch_balance_of.return_value = Decimal("19.75")
    clipped = pricing.check_vault_redemption_amount(None, pair, Decimal(20))
    assert clipped.can_redeem and clipped.max_redemption == 19.75
    manager.create_redemption_request.assert_called_with(owner=owner, shares=Decimal("19.75"))
    manager.create_redemption_request.return_value.requires_settlement = True
    staged = pricing.check_vault_redemption_amount(None, pair, Decimal(20))
    assert not staged.can_redeem and staged.reason_code is RedemptionBlockReason.redemption_requires_settlement
    manager.create_redemption_request.side_effect = VaultFlowUnavailable("Insufficient route liquidity")
    blocked = pricing.check_vault_redemption_amount(None, pair, Decimal(20))
    assert not blocked.can_redeem and blocked.reason_code is RedemptionBlockReason.redemption_preflight_refused
    manager.create_redemption_request.side_effect = ConnectionError("provider URL with credentials")
    unknown = pricing.check_vault_redemption_amount(None, pair, Decimal(20))
    assert not unknown.can_redeem and unknown.reason_code is RedemptionBlockReason.redemption_preflight_unavailable
    assert "credentials" not in unknown.message
