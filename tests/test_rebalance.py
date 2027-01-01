"""Test portfolio rebalancing.

- Tests low level functions

- Tests rebalancing trades using synthetic fixed price trading universe of
  WETH/USD and AAVE/USD

"""
import datetime
import random
from decimal import Decimal
from unittest.mock import MagicMock

import pandas as pd
import pytest
from hexbytes import HexBytes

from tradeexecutor.backtest.backtest_execution import BacktestExecution
from tradeexecutor.backtest.backtest_pricing import BacktestPricing
from tradeexecutor.backtest.backtest_routing import BacktestRoutingModel, BacktestRoutingState
from tradeexecutor.backtest.simulated_wallet import SimulatedWallet
from tradeexecutor.ethereum.vault.hypercore_vault import (
    HLP_VAULT_ADDRESS,
    create_hypercore_vault_pair,
)
from tradeexecutor.state.size_risk import SizeRisk
from tradeexecutor.state.state import State, TradeType
from tradeexecutor.state.portfolio import Portfolio
from tradeexecutor.state.position import TradingPosition
from tradeexecutor.state.trade import TradeExecution, TradeFlag
from tradeexecutor.state.blockhain_transaction import BlockchainTransaction
from tradeexecutor.state.reserve import ReservePosition
from tradeexecutor.state.identifier import AssetIdentifier, TradingPairIdentifier, TradingPairKind
from tradeexecutor.state.types import USDollarPrice, USDollarAmount
from tradeexecutor.analysis.vault_missed_events import (
    analyse_missed_vault_deposit_redemption_event_timeline,
    analyse_missed_vault_deposit_redemption_events,
    format_missed_vault_deposit_redemption_events,
)
from tradeexecutor.analysis.unallocatable_signals import calculate_unallocatable_signal_weights
from tradeexecutor.strategy import size_risk_model
from tradeexecutor.strategy.alpha_model import AlphaModel, TradingPairSignalFlags
from tradeexecutor.strategy.fixed_size_risk import FixedSizeRiskModel
from tradeexecutor.strategy.no_trade_band import NoTradeBandPolicy, NoTradeBandRule
from tradeexecutor.strategy.pandas_trader.position_manager import NotEnoughCasForBuys, PositionManager
from tradeexecutor.strategy.pandas_trader.rebalance import get_existing_portfolio_weights, rebalance_portfolio_old, \
    get_weight_diffs
from tradeexecutor.strategy.redemption import (
    DepositBlockReason,
    DepositCheckResult,
    DepositCheckStage,
    RedemptionBlockReason,
    RedemptionCheckResult,
    RedemptionCheckStage,
    VaultTradeMinimumCheckResult,
    VaultTradeMinimumReason,
)
from tradeexecutor.strategy.trade_pricing import TradePricing
from tradeexecutor.strategy.weighting import BadWeightsException, clip_to_normalised, weight_passthrouh
from tradeexecutor.strategy.trading_strategy_universe import TradingStrategyUniverse, create_pair_universe_from_code
from tradeexecutor.testing.synthetic_ethereum_data import generate_random_ethereum_address
from tradeexecutor.testing.synthetic_exchange_data import generate_exchange, generate_simple_routing_model
from tradeexecutor.testing.synthetic_lending_data import generate_lending_reserve, generate_lending_universe
from tradeexecutor.testing.synthetic_price_data import generate_fixed_price_candles
from tradingstrategy.candle import GroupedCandleUniverse
from tradingstrategy.chain import ChainId
from tradingstrategy.exchange import Exchange
from tradingstrategy.timebucket import TimeBucket
from tradingstrategy.universe import Universe


@pytest.fixture
def mock_exchange() -> Exchange:
    """Mock some assets"""
    mock_exchange = generate_exchange(
        exchange_id=random.randint(1, 1000),
        chain_id=ChainId.ethereum,
        address=generate_random_ethereum_address())
    return mock_exchange


@pytest.fixture
def usdc() -> AssetIdentifier:
    """Mock some assets"""
    return AssetIdentifier(ChainId.ethereum.value, "0x0", "USDC", 6)


@pytest.fixture
def weth() -> AssetIdentifier:
    """Mock some assets"""
    return AssetIdentifier(ChainId.ethereum.value, "0x1", "WETH", 18)


@pytest.fixture
def aave() -> AssetIdentifier:
    """Mock some assets"""
    return AssetIdentifier(ChainId.ethereum.value, "0x3", "AAVE", 18)


@pytest.fixture
def weth_usdc(mock_exchange, usdc, weth) -> TradingPairIdentifier:
    """Mock some assets"""
    return TradingPairIdentifier(
        weth,
        usdc,
        "0x4",
        mock_exchange.address,
        internal_id=1,
        internal_exchange_id=mock_exchange.exchange_id,
        fee=0.0030,
    )


@pytest.fixture
def aave_usdc(mock_exchange, usdc, aave) -> TradingPairIdentifier:
    """Mock some assets"""
    return TradingPairIdentifier(
        aave,
        usdc,
        "0x5",
        mock_exchange.address,
        internal_id=2,
        internal_exchange_id=mock_exchange.exchange_id,
        fee=0.0030,
    )


@pytest.fixture
def start_ts(usdc, weth) -> datetime.datetime:
    """Timestamp of action started"""
    return datetime.datetime(2022, 1, 1, tzinfo=None)


@pytest.fixture()
def universe(
        mock_exchange,
        usdc,
        weth,
        weth_usdc,
        aave_usdc,
        start_ts) -> TradingStrategyUniverse:
    """Create a trading universe for tests.

    - WETH/USD and AAVE/USD pairs with fixed prices

    - Over several months
    """

    start_at = start_ts
    end_at = start_at + datetime.timedelta(days=365)

    # Set up fake assets
    mock_chain_id = ChainId.ethereum

    time_bucket = TimeBucket.d1

    pair_universe = create_pair_universe_from_code(mock_chain_id, [weth_usdc, aave_usdc])

    # Use these prices for the assets
    # throughout the tests
    price_map = {
        weth_usdc: 1670.0,
        aave_usdc: 100.0,
    }

    candles = generate_fixed_price_candles(
        time_bucket,
        start_at,
        end_at,
        price_map)

    candle_universe = GroupedCandleUniverse(
        candles,
        time_bucket
    )

    assert len(candle_universe.get_samples_by_pair(1)) > 0
    assert len(candle_universe.get_samples_by_pair(2)) > 0

    # Generate lending data for shorting
    #
    # We can only short WETH, not AAVE
    #
    usdc_reserve = generate_lending_reserve(usdc, mock_chain_id, 1)
    weth_reserve = generate_lending_reserve(weth, mock_chain_id, 2)

    _, lending_candle_universe = generate_lending_universe(
        time_bucket,
        start_at,
        end_at,
        reserves=[usdc_reserve, weth_reserve],
        aprs={
            "supply": 2,
            "variable": 5,
        }
    )

    universe = Universe(
        time_bucket=time_bucket,
        chains={mock_chain_id},
        exchanges={mock_exchange},
        pairs=pair_universe,
        candles=candle_universe,
        liquidity=None,
        lending_candles=lending_candle_universe,
    )

    return TradingStrategyUniverse(
        data_universe=universe,
        reserve_assets=[usdc]
    )


@pytest.fixture()
def strategy_universe(universe):
    """Legacy alias. Use strategy_universe."""
    return universe


@pytest.fixture()
def routing_model(universe) -> BacktestRoutingModel:
    return generate_simple_routing_model(universe)


@pytest.fixture()
def pricing_model(routing_model, universe) -> BacktestPricing:
    return BacktestPricing(universe.data_universe.candles, routing_model)


@pytest.fixture
def single_asset_portfolio(start_ts, weth_usdc, weth, usdc) -> Portfolio:
    """Creates a mock portfolio that holds some reserve currency and WETH/USD pair."""
    p = Portfolio()

    reserve = ReservePosition(usdc, Decimal(500), start_ts, 1.0, start_ts)
    p.reserves[reserve.get_identifier()] = reserve

    trade = TradeExecution(
        trade_id = 1,
        position_id =1,
        trade_type = TradeType.rebalance,
        pair=weth_usdc,
        opened_at = start_ts,
        planned_quantity = Decimal(0.1),
        planned_price = 1670.0,
        planned_reserve=Decimal(167),
        reserve_currency = usdc,
        started_at = start_ts,
        reserve_currency_allocated = 167,
        broadcasted_at =start_ts,
        executed_at = start_ts,
        executed_price=1660,
        executed_quantity=Decimal(0.095),
        lp_fees_paid =2.5,
        native_token_price=1.9,
        planned_mid_price=None,
    )

    tx = BlockchainTransaction(
        tx_hash=HexBytes("0x01"),
        nonce=1,
        realised_gas_units_consumed=150_000,
        realised_gas_price=15,
    )
    trade.blockchain_transactions = [tx]

    assert trade.is_buy()
    assert trade.is_success()

    position = TradingPosition(
        position_id=1,
        pair=weth_usdc,
        opened_at=start_ts,
        last_token_price=1660,
        last_reserve_price=1,
        last_pricing_at=start_ts,
        reserve_currency=usdc,
        trades={1: trade},
    )

    p.open_positions = {1: position}
    p.next_trade_id = 2
    p.next_position_id = 2
    return p


@pytest.fixture()
def wallet(usdc, weth) -> SimulatedWallet:
    """Dummy blockchain accounting to see we do not try to use tokens we do not have."""
    wallet = SimulatedWallet()
    wallet.set_balance(usdc.address, Decimal(10_000))
    wallet.set_balance(weth.address, Decimal(10))
    return wallet


@pytest.fixture()
def execution_model(wallet) -> BacktestExecution:
    """Simulate trades using backtest execution model."""
    execution_model = BacktestExecution(wallet)
    return execution_model


def test_get_portfolio_weights(
    single_asset_portfolio: Portfolio,
    weth_usdc: TradingPairIdentifier,
):
    """"Get weights of exising portfolio."""

    portfolio = single_asset_portfolio

    weights = get_existing_portfolio_weights(portfolio)
    assert weights == {
        weth_usdc.internal_id: 1.0
    }


def test_weight_diffs(
    single_asset_portfolio: Portfolio,
    weth_usdc: TradingPairIdentifier,
    aave_usdc: TradingPairIdentifier,
):
    """"Create weight diffs between exising and new portfolio."""

    portfolio = single_asset_portfolio

    new_weights = {
        aave_usdc.internal_id: 1
    }

    existing = get_existing_portfolio_weights(portfolio)
    diffs = get_weight_diffs(existing, new_weights)

    assert diffs == {
        aave_usdc.internal_id: 1,
        weth_usdc.internal_id: -1
    }


def test_weight_diffs_partial(
    single_asset_portfolio: Portfolio,
    weth_usdc: TradingPairIdentifier,
    aave_usdc: TradingPairIdentifier,
):
    """"Create 50%/50% portfolio."""

    portfolio = single_asset_portfolio

    new_weights = {
        aave_usdc.internal_id: 0.5,
        weth_usdc.internal_id: 0.5,
    }

    existing = get_existing_portfolio_weights(portfolio)
    diffs = get_weight_diffs(existing, new_weights)

    assert diffs == {
        aave_usdc.internal_id: 0.5,
        weth_usdc.internal_id: -0.5
    }


def test_clip():
    """"Make sure normalised weights are summed precise 1."""

    weights = {
        0: 0.8,
        1: 0.21,
    }

    clipped = clip_to_normalised(weights)

    assert clipped == {
        0: 0.79,
        1: 0.21,
    }


def test_rebalance_trades_flip_position(
    single_asset_portfolio: Portfolio,
        strategy_universe,
    pricing_model,
    weth_usdc: TradingPairIdentifier,
    aave_usdc: TradingPairIdentifier,
    start_ts,
):
    """"Create trades for a portfolio to go from 100% ETH to 100% AAVE."""

    portfolio = single_asset_portfolio

    state = State(portfolio=portfolio)

    # Check we have WETH-USDC open
    position = state.portfolio.get_position_by_trading_pair(weth_usdc)
    assert position.get_quantity() > 0
    weth_quantity = position.get_quantity()

    # Create the PositionManager that
    # will create buy/sell trades based on our
    # trading universe and mock price feeds
    position_manager = PositionManager(
        start_ts + datetime.timedelta(days=1),  # Trade on t plus 1 day
        strategy_universe.data_universe,
        state,
        pricing_model,
    )

    # Go all in to AAVE
    new_weights = {
        aave_usdc.internal_id: 1,
    }

    trades = rebalance_portfolio_old(
        position_manager,
        new_weights,
        portfolio.get_position_equity_and_loan_nav(),
    )

    assert len(trades) == 2, f"Got trades: {trades}"

    # Sells go first,
    # with 167 worth of sales
    t = trades[0]
    assert t.is_sell()
    assert t.is_planned()
    assert t.pair == weth_usdc
    assert t.planned_price == 1664.99
    assert t.planned_quantity == Decimal('-0.0944311377245508898337078562690294347703456878662109375')
    assert t.get_planned_value() == pytest.approx(157.2269) # 157.7

    # Buy comes next,
    # with approx the same value
    t = trades[1]
    assert t.is_buy()
    assert t.is_planned()
    assert t.planned_price == pytest.approx(100.29999999999998)
    assert t.get_planned_value() ==  157.7


def test_rebalance_trades_flip_position_partial(
    single_asset_portfolio: Portfolio,
        strategy_universe,
    pricing_model,
    weth_usdc: TradingPairIdentifier,
    aave_usdc: TradingPairIdentifier,
    start_ts,
):
    """"Create trades for a portfolio to go to 70% ETH to 30% AAVE."""

    portfolio = single_asset_portfolio

    state = State(portfolio=portfolio)

    # Check we have WETH-USDC open
    position = state.portfolio.get_position_by_trading_pair(weth_usdc)
    assert position.get_quantity() > 0
    weth_quantity = position.get_quantity()

    # Create the PositionManager that
    # will create buy/sell trades based on our
    # trading universe and mock price feeds
    position_manager = PositionManager(
        start_ts + datetime.timedelta(days=1),  # Trade on t plus 1 day
        strategy_universe.data_universe,
        state,
        pricing_model,
    )

    # Go all in to AAVE
    new_weights = {
        aave_usdc.internal_id: 0.3,
        weth_usdc.internal_id: 0.7,
    }

    trades = rebalance_portfolio_old(
        position_manager,
        new_weights,
        portfolio.get_position_equity_and_loan_nav(),
    )

    assert len(trades) == 2, f"Got trades: {trades}"

    # Sells go first,
    # with 167 worth of sales
    t = trades[0]
    assert t.is_sell()
    assert t.is_planned()
    assert t.pair == weth_usdc
    assert t.planned_price == pytest.approx(1664.99)
    # Sell 30%
    #assert t.planned_quantity == pytest.approx(-(weth_quantity * Decimal(0.3)))
    assert t.planned_quantity == pytest.approx(Decimal("-0.0283293413173652704195593088343230192549526691436767578125"))
    assert t.get_planned_value() == pytest.approx(47.16807)

    # Buy comes next,
    # with approx the same value
    t = trades[1]
    assert t.is_buy()
    assert t.is_planned()
    assert t.planned_price == pytest.approx(100.29999999999998)
    assert t.get_planned_value() == pytest.approx(47.31)


def test_rebalance_bad_weights(
    single_asset_portfolio: Portfolio,
        strategy_universe,
    pricing_model,
    weth_usdc: TradingPairIdentifier,
    aave_usdc: TradingPairIdentifier,
    start_ts,
):
    """"Rebalance cannot be done if the sum of weights is not 1."""

    portfolio = single_asset_portfolio

    state = State(portfolio=portfolio)

    # Create the PositionManager that
    # will create buy/sell trades based on our
    # trading universe and mock price feeds
    position_manager = PositionManager(
        start_ts + datetime.timedelta(days=1),  # Trade on t plus 1 day
        strategy_universe.data_universe,
        state,
        pricing_model,
    )

    # Go all in to AAVE
    new_weights = {
        aave_usdc.internal_id: 1.5,
        weth_usdc.internal_id: 1.5,
    }

    with pytest.raises(BadWeightsException):
        rebalance_portfolio_old(
            position_manager,
            new_weights,
            portfolio.get_position_equity_and_loan_nav(),
        )


def test_alpha_model_trades_flip_position(
    single_asset_portfolio: Portfolio,
        strategy_universe,
    pricing_model,
    weth_usdc: TradingPairIdentifier,
    aave_usdc: TradingPairIdentifier,
    start_ts,
):
    """"Create trades for a portfolio to go from 100% ETH to 100% AAVE.

    Uses AlphaModel based approach
    """

    portfolio = single_asset_portfolio

    state = State(portfolio=portfolio)

    # Check we have WETH-USDC open
    position = state.portfolio.get_position_by_trading_pair(weth_usdc)
    assert position.get_quantity() > 0
    weth_quantity = position.get_quantity()

    # Create the PositionManager that
    # will create buy/sell trades based on our
    # trading universe and mock price feeds
    position_manager = PositionManager(
        start_ts + datetime.timedelta(days=1),  # Trade on t plus 1 day
        strategy_universe.data_universe,
        state,
        pricing_model,
    )

    # Go all in to AAVE
    alpha_model = AlphaModel()
    alpha_model.set_signal(aave_usdc, 1.0)
    alpha_model.select_top_signals(9999)
    alpha_model.assign_weights()
    alpha_model.normalise_weights()

    # Load in old weight for each trading pair signal,
    # so we can calculate the adjustment trade size
    alpha_model.update_old_weights(state.portfolio)

    # Calculate how much dollar value we want each individual position to be on this strategy cycle,
    # based on our total available equity
    portfolio = position_manager.get_current_portfolio()
    portfolio_target_value = portfolio.get_position_equity_and_loan_nav()
    alpha_model.calculate_target_positions(position_manager, portfolio_target_value)

    # Shift portfolio from current positions to target positions
    # determined by the alpha signals (momentum)
    trades = alpha_model.generate_rebalance_trades_and_triggers(position_manager)

    assert len(trades) == 2, f"Got trades: {trades}"

    # Sells go first,
    # with 167 worth of sales
    t = trades[0]
    assert t.is_sell()
    assert t.is_planned()
    assert t.pair == weth_usdc
    assert t.planned_price == pytest.approx(1664.99)
    # assert t.planned_quantity == -weth_quantity
    # assert t.get_planned_value() == 157.7
    assert t.planned_quantity == pytest.approx(Decimal('-0.0950000000000000011102230246'))
    assert t.get_planned_value() == pytest.approx(158.17405)

    # Buy comes next,
    # with approx the same value
    t = trades[1]
    assert t.is_buy()
    assert t.is_planned()
    assert t.planned_price == pytest.approx(100.29999999999998)
    assert t.get_planned_value() == 157.7


def test_alpha_model_flip_position_partially(
    single_asset_portfolio: Portfolio,
        strategy_universe,
    pricing_model,
    weth_usdc: TradingPairIdentifier,
    aave_usdc: TradingPairIdentifier,
    start_ts,
):
    """"Create trades for a portfolio to go from 100% ETH to 50% AAVE / 50% ETH.

    Uses AlphaModel based approach.
    """

    portfolio = single_asset_portfolio

    state = State(portfolio=portfolio)

    # Check we have WETH-USDC open
    position = state.portfolio.get_position_by_trading_pair(weth_usdc)
    assert position.get_quantity() > 0
    weth_quantity = position.get_quantity()
    assert position.get_value() == pytest.approx(157.7)

    # Create the PositionManager that
    # will create buy/sell trades based on our
    # trading universe and mock price feeds
    position_manager = PositionManager(
        start_ts + datetime.timedelta(days=1),  # Trade on t plus 1 day
        strategy_universe.data_universe,
        state,
        pricing_model,
    )

    # Go 50% in to AAVE
    alpha_model = AlphaModel()
    alpha_model.set_signal(aave_usdc, 0.5)
    alpha_model.set_signal(weth_usdc, 0.5)
    alpha_model.select_top_signals(9999)
    alpha_model.assign_weights(method=weight_passthrouh)
    alpha_model.normalise_weights()

    # Check we have 50% / 50%
    for signal in alpha_model.iterate_signals():
        assert signal.raw_weight == 0.5, f"Bad signal: {signal}"
        assert signal.normalised_weight == 0.5, f"Bad signal: {signal}"

    # Load in old weight for each trading pair signal,
    # so we can calculate the adjustment trade size
    alpha_model.update_old_weights(state.portfolio)
    assert alpha_model.get_signal_by_pair(weth_usdc).old_value == pytest.approx(157.7)

    # Calculate how much dollar value we want each individual position to be on this strategy cycle,
    # based on our total available equity
    portfolio = position_manager.get_current_portfolio()
    portfolio_target_value = portfolio.get_position_equity_and_loan_nav()
    alpha_model.calculate_target_positions(position_manager, portfolio_target_value)

    # Check we have 50% / 50%
    assert alpha_model.get_signal_by_pair(weth_usdc).position_adjust_usd < 0
    assert alpha_model.get_signal_by_pair(aave_usdc).position_adjust_usd > 0

    # Shift portfolio from current positions to target positions
    # determined by the alpha signals (momentum)
    trades = alpha_model.generate_rebalance_trades_and_triggers(position_manager)

    assert len(trades) == 2, f"Got trades: {trades}"

    # Sells go first,
    # sell 50% of ETH
    t = trades[0]
    assert t.is_sell()
    assert t.is_planned()
    assert t.pair == weth_usdc
    assert t.planned_price == pytest.approx(1664.99)
    # assert t.planned_quantity == pytest.approx(-weth_quantity / 2)
    # assert t.get_planned_value() == 78.85
    assert t.planned_quantity == pytest.approx(Decimal("-0.04721556886227544491685392813451471738517284393310546875"))
    assert t.get_planned_value() == pytest.approx(78.61345)

    # Buy comes next,
    # buy 50% of AAVE
    t = trades[1]
    assert t.is_buy()
    assert t.is_planned()
    assert t.planned_price == pytest.approx(100.29999999999998)
    assert t.get_planned_value() == 78.85


def test_alpha_model_open_short(
    single_asset_portfolio: Portfolio,
        strategy_universe,
    pricing_model,
    weth_usdc: TradingPairIdentifier,
    aave_usdc: TradingPairIdentifier,
    start_ts,
):
    """"Short asset on a negative signal.

    - On a rebalance short one asset, while longing other
    """

    # Check that shorting is enabled
    assert strategy_universe.can_open_short(start_ts, weth_usdc)
    assert not strategy_universe.can_open_short(start_ts, aave_usdc)

    portfolio = single_asset_portfolio

    state = State(portfolio=portfolio)

    # Check we have WETH-USDC open
    position = state.portfolio.get_position_by_trading_pair(weth_usdc)
    assert position.get_quantity() > 0
    weth_quantity = position.get_quantity()
    assert position.get_value() == pytest.approx(157.7)

    # Create the PositionManager that
    # will create buy/sell trades based on our
    # trading universe and mock price feeds
    position_manager = PositionManager(
        start_ts + datetime.timedelta(days=1),  # Trade on t plus 1 day
        strategy_universe,
        state,
        pricing_model,
    )

    alpha_model = AlphaModel()
    alpha_model.set_signal(aave_usdc, 0.5)  # 50% long AAVE
    alpha_model.set_signal(weth_usdc, -0.5, leverage=1.0)  # 505 short ETH
    alpha_model.select_top_signals(count=5)
    alpha_model.assign_weights(method=weight_passthrouh)
    alpha_model.normalise_weights()

    # Check we have 50% / 50%
    for signal in alpha_model.iterate_signals():
        assert signal.raw_weight == 0.5, f"Bad signal: {signal}"
        assert signal.normalised_weight == 0.5, f"Bad signal: {signal}"

    # Load in old weight for each trading pair signal,
    # so we can calculate the adjustment trade size
    alpha_model.update_old_weights(state.portfolio)
    weth_signal = alpha_model.get_signal_by_pair(weth_usdc)
    assert weth_signal.old_value == pytest.approx(157.7)
    assert weth_signal.old_pair == weth_usdc

    # Calculate how much dollar value we want each individual position to be on this strategy cycle,
    # based on our total available equity
    portfolio = position_manager.get_current_portfolio()
    portfolio_target_value = portfolio.get_position_equity_and_loan_nav()
    alpha_model.calculate_target_positions(position_manager, portfolio_target_value)

    assert weth_signal.position_adjust_usd == pytest.approx(78.85)  # For flipped position, we adjust from zero to size
    assert weth_signal.is_flipping()

    aave_signal = alpha_model.get_signal_by_pair(aave_usdc)
    assert aave_signal.position_adjust_usd > 0  # increase position
    assert not aave_signal.is_flipping()

    # Shift portfolio from current positions to target positions
    # determined by the alpha signals (momentum)
    trades = alpha_model.generate_rebalance_trades_and_triggers(position_manager)

    assert weth_signal.is_short()  # The position flips from spot to short
    assert aave_signal.is_spot()

    # Close spot ETH
    # Open ETH short
    # Open Aave spot
    assert len(trades) == 3, f"Got trades: {trades}"

    # Closing spot ETH comes first,
    # sell 100% of ETH spot
    t = trades[0]
    assert t.is_sell()
    assert t.is_spot()
    assert t.is_planned()
    assert t.pair == weth_usdc
    assert t.planned_price == pytest.approx(1664.99)
    assert t.planned_quantity == pytest.approx(Decimal("-0.09500000000000000111022302463"))  # Close all existing
    assert t.get_planned_value() == pytest.approx(158.17405)

    # Opening ETH short comes next
    # Use 50% of portfolio value to go short on ETH
    weth_usdc_short_pair = strategy_universe.get_shorting_pair(weth_usdc)
    t = trades[2]
    assert t.is_sell(), f"{t}"
    assert t.is_short(), f"{t}"
    assert t.is_planned(), f"{t}"
    assert t.pair == weth_usdc_short_pair
    assert t.planned_price == pytest.approx(1664.99)
    assert t.planned_quantity == pytest.approx(Decimal(-0.04721556886227544569799887059))

    # Spot buy comes next,
    # buy 50% of AAVE
    t = trades[1]
    assert t.is_buy()
    assert t.is_spot()
    assert t.is_planned()
    assert t.planned_price == pytest.approx(100.29999999999998)
    assert t.get_planned_value() == 78.85


def test_alpha_model_increase_short(
    single_asset_portfolio: Portfolio,
    universe: TradingStrategyUniverse,
    pricing_model,
    weth_usdc: TradingPairIdentifier,
    aave_usdc: TradingPairIdentifier,
    start_ts,
    execution_model: BacktestExecution,
    routing_model: BacktestRoutingModel,
    wallet: SimulatedWallet,
):
    """"Increase short position by going from 50% to 75% on the short signal.

    - Follow the steps from the ``test_alpha_model_open_short``,
      and do another cycle where short is increased

    """

    strategy_universe = universe

    portfolio = single_asset_portfolio

    state = State(portfolio=portfolio)

    # Create the PositionManager that
    # will create buy/sell trades based on our
    # trading universe and mock price feeds
    position_manager = PositionManager(
        start_ts + datetime.timedelta(days=1),  # Trade on t plus 1 day
        strategy_universe,
        state,
        pricing_model,
    )

    alpha_model = AlphaModel()
    alpha_model.set_signal(aave_usdc, 0.5)  # 50% long AAVE
    alpha_model.set_signal(weth_usdc, -0.5, leverage=1.0)  # 50% short ETH
    alpha_model.select_top_signals(count=5)
    alpha_model.assign_weights(method=weight_passthrouh)
    alpha_model.normalise_weights()

    # Load in old weight for each trading pair signal,
    # so we can calculate the adjustment trade size
    alpha_model.update_old_weights(state.portfolio)

    # Calculate how much dollar value we want each individual position to be on this strategy cycle,
    # based on our total available equity
    portfolio = position_manager.get_current_portfolio()
    portfolio_target_value = portfolio.get_position_equity_and_loan_nav()
    alpha_model.calculate_target_positions(position_manager, portfolio_target_value)

    # Shift portfolio from current positions to target positions
    # determined by the alpha signals (momentum)
    trades = alpha_model.generate_rebalance_trades_and_triggers(position_manager)

    # Close spot ETH
    # Open ETH short
    # Open Aave spot
    assert len(trades) == 3, f"Got trades: {trades}"

    # Closing spot ETH comes first,
    # sell 100% of ETH spot
    t = trades[0]
    assert t.is_sell()
    assert t.is_spot()

    # Opening ETH short comes next
    # Use 50% of portfolio value to go short on ETH
    t = trades[2]
    assert t.is_sell()
    assert t.is_short()

    # Spot buy comes next,
    # buy 50% of AAVE
    t = trades[1]
    assert t.is_buy()
    assert t.is_spot()

    #
    # Now do another cycle where we go even more short
    #
    balance_1_ts = start_ts + datetime.timedelta(days=1)

    execution_model.execute_trades(
        balance_1_ts,
        state,
        trades,
        routing_model,
        BacktestRoutingState(strategy_universe.data_universe.pairs, wallet),  # Create new routing state at the start of the cycle
    )
    assert any(t.is_success() for t in trades)

    # Check out position status
    p1 = portfolio.closed_positions[1]
    assert p1.is_closed()

    p2 = portfolio.open_positions[2]
    assert p2.pair == aave_usdc
    assert p2.pair.is_spot()
    assert p2.get_value() == pytest.approx(78.85)

    lending_reserves = strategy_universe.data_universe.lending_reserves
    for r in lending_reserves.reserves.items():
        print(r)

    vweth_ausdc = strategy_universe.get_shorting_pair(weth_usdc)
    p3 = portfolio.open_positions[3]
    assert p3.pair == vweth_ausdc
    assert p3.pair.is_short()
    assert p3.get_value() == pytest.approx(78.85)

    assert portfolio.get_net_asset_value() == pytest.approx(658.17405)

    # Increase short
    balance_1_ts = start_ts + datetime.timedelta(days=1)
    alpha_model = AlphaModel()
    alpha_model.set_signal(aave_usdc, 0.3)  # 30% long AAVE
    alpha_model.set_signal(weth_usdc, -0.7, leverage=1.0)  # 70% short ETH
    alpha_model.select_top_signals(count=5)
    alpha_model.assign_weights(method=weight_passthrouh)
    alpha_model.normalise_weights()

    # Load in old weight for each trading pair signal,
    # so we can calculate the adjustment trade size
    alpha_model.update_old_weights(state.portfolio)

    # Calculate how much dollar value we want each individual position to be on this strategy cycle,
    # based on our total available equity
    portfolio = position_manager.get_current_portfolio()
    portfolio_target_value = portfolio.get_position_equity_and_loan_nav()
    alpha_model.calculate_target_positions(position_manager, portfolio_target_value)

    # Shift portfolio from current positions to target positions
    # determined by the alpha signals (momentum)
    trades = alpha_model.generate_rebalance_trades_and_triggers(position_manager)

    # Increase ETH short
    # Decrease Aave spot
    assert len(trades) == 2, f"Got trades: {trades}"

    balance_2_ts = balance_1_ts + datetime.timedelta(days=1)

    execution_model.execute_trades(
        balance_2_ts,
        state,
        trades,
        routing_model,
        BacktestRoutingState(strategy_universe.data_universe.pairs, wallet),  # Create new routing state at the start of the cycle
    )
    assert any(t.is_success() for t in trades)

    assert len(portfolio.open_positions) == 2

    assert p2.pair == aave_usdc
    assert p2.is_spot()
    assert p2.get_value() == pytest.approx(47.21538)  # Down in value

    assert p3.pair == vweth_ausdc
    assert p3.is_short()
    assert p3.get_value() == pytest.approx(110.39)  # Up in value

    assert portfolio.get_net_asset_value() == pytest.approx(657.98481)


def test_alpha_model_decrease_short(
    single_asset_portfolio: Portfolio,
    universe: TradingStrategyUniverse,
    pricing_model,
    weth_usdc: TradingPairIdentifier,
    aave_usdc: TradingPairIdentifier,
    start_ts,
    execution_model: BacktestExecution,
    routing_model: BacktestRoutingModel,
    wallet: SimulatedWallet,
):
    """"Decrease short position by going from 50% to 25% on the short signal.

    - Follow the steps from the ``test_alpha_model_open_short``,
      and do another cycle where short is increased
    """

    strategy_universe = universe

    portfolio = single_asset_portfolio

    state = State(portfolio=portfolio)

    # Create the PositionManager that
    # will create buy/sell trades based on our
    # trading universe and mock price feeds
    position_manager = PositionManager(
        start_ts + datetime.timedelta(days=1),  # Trade on t plus 1 day
        strategy_universe,
        state,
        pricing_model,
    )

    alpha_model = AlphaModel()
    alpha_model.set_signal(aave_usdc, 0.5)  # 50% long AAVE
    alpha_model.set_signal(weth_usdc, -0.5, leverage=1.0)  # 50% short ETH
    alpha_model.select_top_signals(count=5)
    alpha_model.assign_weights(method=weight_passthrouh)
    alpha_model.normalise_weights()

    # Load in old weight for each trading pair signal,
    # so we can calculate the adjustment trade size
    alpha_model.update_old_weights(state.portfolio)

    # Calculate how much dollar value we want each individual position to be on this strategy cycle,
    # based on our total available equity
    portfolio = position_manager.get_current_portfolio()
    portfolio_target_value = portfolio.get_position_equity_and_loan_nav()
    alpha_model.calculate_target_positions(position_manager, portfolio_target_value)

    # Shift portfolio from current positions to target positions
    # determined by the alpha signals (momentum)
    trades = alpha_model.generate_rebalance_trades_and_triggers(position_manager)

    # Close spot ETH
    # Open ETH short
    # Open Aave spot
    assert len(trades) == 3, f"Got trades: {trades}"

    # Closing spot ETH comes first,
    # sell 100% of ETH spot
    t = trades[0]
    assert t.is_sell()
    assert t.is_spot()

    # Opening ETH short comes next
    # Use 50% of portfolio value to go short on ETH
    t = trades[2]
    assert t.is_sell()
    assert t.is_short()

    # Spot buy comes next,
    # buy 50% of AAVE
    t = trades[1]
    assert t.is_buy()
    assert t.is_spot()

    #
    # Now do another cycle where we go even more short
    #
    balance_1_ts = start_ts + datetime.timedelta(days=1)

    execution_model.execute_trades(
        balance_1_ts,
        state,
        trades,
        routing_model,
        BacktestRoutingState(strategy_universe.data_universe.pairs, wallet),  # Create new routing state at the start of the cycle
    )
    assert any(t.is_success() for t in trades)

    # Check out position status
    p1 = portfolio.closed_positions[1]
    assert p1.is_closed()

    p2 = portfolio.open_positions[2]
    assert p2.pair == aave_usdc
    assert p2.pair.is_spot()
    assert p2.get_value() == pytest.approx(78.85)

    lending_reserves = strategy_universe.data_universe.lending_reserves
    for r in lending_reserves.reserves.items():
        print(r)

    vweth_ausdc = strategy_universe.get_shorting_pair(weth_usdc)
    p3 = portfolio.open_positions[3]
    assert p3.pair == vweth_ausdc
    assert p3.pair.is_short()
    assert p3.get_value() == pytest.approx(78.85)
    assert p3.loan.get_leverage() == pytest.approx(0.997)

    assert portfolio.get_net_asset_value() == pytest.approx(658.17405)
    assert portfolio.get_cash() == pytest.approx(500.47405000000003)

    # Increase short
    alpha_model = AlphaModel()
    alpha_model.set_signal(aave_usdc, 0.75)  # 30% long AAVE
    alpha_model.set_signal(weth_usdc, -0.25, leverage=1.0)  # 70% short ETH
    alpha_model.select_top_signals(count=5)
    alpha_model.assign_weights(method=weight_passthrouh)
    alpha_model.normalise_weights()

    # Load in old weight for each trading pair signal,
    # so we can calculate the adjustment trade size
    alpha_model.update_old_weights(state.portfolio)

    # Calculate how much dollar value we want each individual position to be on this strategy cycle,
    # based on our total available equity
    portfolio = position_manager.get_current_portfolio()
    portfolio_target_value = portfolio.get_position_equity_and_loan_nav()
    alpha_model.calculate_target_positions(position_manager, portfolio_target_value)

    # Shift portfolio from current positions to target positions
    # determined by the alpha signals (momentum)
    trades = alpha_model.generate_rebalance_trades_and_triggers(position_manager)

    # Increase ETH short
    # Decrease Aave spot
    assert len(trades) == 2, f"Got trades: {trades}"

    balance_2_ts = balance_1_ts + datetime.timedelta(days=1)
    execution_model.execute_trades(
        balance_2_ts,
        state,
        trades,
        routing_model,
        BacktestRoutingState(strategy_universe.data_universe.pairs, wallet),  # Create new routing state at the start of the cycle
    )
    assert any(t.is_success() for t in trades)

    assert len(portfolio.open_positions) == 2
    assert portfolio.get_cash() == pytest.approx(500.47405000000003)

    assert p2.pair == aave_usdc
    assert p2.is_spot()
    assert p2.get_value() == pytest.approx(118.275)  # Up in value

    assert p3.pair == vweth_ausdc
    assert p3.is_short()
    assert p3.loan.get_leverage() == pytest.approx(0.991044785047922)
    assert p3.get_value() == pytest.approx(39.542920175)  # Down in value

    assert portfolio.get_net_asset_value() == pytest.approx(658.291970175)


def test_alpha_model_normalise_weight_capped(
    single_asset_portfolio: Portfolio,
    strategy_universe,
    pricing_model,
    weth_usdc: TradingPairIdentifier,
    aave_usdc: TradingPairIdentifier,
    start_ts,
):
    """"Cap the max allocation per asset."""

    portfolio = single_asset_portfolio

    state = State(portfolio=portfolio)

    # Check we have WETH-USDC open
    position = state.portfolio.get_position_by_trading_pair(weth_usdc)
    assert position.get_quantity() > 0
    weth_quantity = position.get_quantity()
    assert position.get_value() == pytest.approx(157.7)

    # Create the PositionManager that
    # will create buy/sell trades based on our
    # trading universe and mock price feeds
    position_manager = PositionManager(
        start_ts + datetime.timedelta(days=1),  # Trade on t plus 1 day
        strategy_universe.data_universe,
        state,
        pricing_model,
    )

    # Go 50% in to AAVE
    alpha_model = AlphaModel()
    alpha_model.set_signal(aave_usdc, 0.5)
    alpha_model.set_signal(weth_usdc, 0.5)
    alpha_model.select_top_signals(9999)
    alpha_model.assign_weights(method=weight_passthrouh)
    alpha_model.normalise_weights(max_weight=0.1)

    # Check we have 50% / 50%
    for signal in alpha_model.iterate_signals():
        assert signal.raw_weight == 0.5, f"Bad signal: {signal}"
        assert signal.normalised_weight == 0.1, f"Bad signal: {signal}"

    # Load in old weight for each trading pair signal,
    # so we can calculate the adjustment trade size
    alpha_model.update_old_weights(state.portfolio)
    assert alpha_model.get_signal_by_pair(weth_usdc).old_value == pytest.approx(157.7)

    # Calculate how much dollar value we want each individual position to be on this strategy cycle,
    # based on our total available equity
    portfolio = position_manager.get_current_portfolio()
    portfolio_target_value = portfolio.get_position_equity_and_loan_nav()
    alpha_model.calculate_target_positions(position_manager, portfolio_target_value)

    # Check we have 50% / 50%
    assert alpha_model.get_signal_by_pair(weth_usdc).position_adjust_usd < 0
    assert alpha_model.get_signal_by_pair(aave_usdc).position_adjust_usd > 0

    # Shift portfolio from current positions to target positions
    # determined by the alpha signals (momentum)
    trades = alpha_model.generate_rebalance_trades_and_triggers(position_manager)

    assert len(trades) == 2, f"Got trades: {trades}"

    # Sells go first,
    # sell 50% of ETH
    t = trades[0]
    assert t.is_sell()
    assert t.is_planned()
    assert t.pair == weth_usdc
    assert t.planned_price == pytest.approx(1664.99)
    # assert t.planned_quantity == pytest.approx(-weth_quantity / 2)
    # assert t.get_planned_value() == 78.85
    assert t.planned_quantity == pytest.approx(Decimal("-0.08498802395209580085033707064212649129331111907958984375"))
    assert t.get_planned_value() == pytest.approx(141.50421)

    # Buy comes next,
    # buy 50% of AAVE
    t = trades[1]
    assert t.is_buy()
    assert t.is_planned()
    assert t.planned_price == pytest.approx(100.29999999999998)
    assert t.get_planned_value() == pytest.approx(15.769999999999998)


def test_alpha_model_normalise_weight_size_risk(
    single_asset_portfolio: Portfolio,
    strategy_universe,
    pricing_model,
    weth_usdc: TradingPairIdentifier,
    aave_usdc: TradingPairIdentifier,
    start_ts,
):
    """"Cap the max allocation per asset using SizeRiskModel."""

    portfolio = single_asset_portfolio

    state = State(portfolio=portfolio)

    # Check we have WETH-USDC open
    position = state.portfolio.get_position_by_trading_pair(weth_usdc)
    assert position.get_quantity() > 0
    assert position.get_value() == pytest.approx(157.7)

    # Create the PositionManager that
    # will create buy/sell trades based on our
    # trading universe and mock price feeds
    position_manager = PositionManager(
        start_ts + datetime.timedelta(days=1),  # Trade on t plus 1 day
        strategy_universe.data_universe,
        state,
        pricing_model,
    )

    # Set the limits how large US-nominated positions can be.
    # We use artificially low 40 USD per position here and
    # both positions should be reduced to 40 USD.
    size_risker = FixedSizeRiskModel(
        pricing_model=pricing_model,
        per_trade_cap=5000,  # Limit individual trades to 5000 USD
        per_position_cap=40,  # Limit individual position sizes to 40 USD
    )

    # Calculate how much dollar value we want each individual position to be on this strategy cycle,
    # based on our total available equity
    portfolio = position_manager.get_current_portfolio()
    portfolio_target_value = portfolio.get_position_equity_and_loan_nav()

    # Try to Go 50% in to AAVE / 50% ETH
    # but we will be capped
    alpha_model = AlphaModel()
    alpha_model.set_signal(aave_usdc, 0.5)
    alpha_model.set_signal(weth_usdc, 0.5)
    alpha_model.select_top_signals(9999)
    alpha_model.assign_weights(method=weight_passthrouh)

    # Calculate weighted normals, capped by size risk
    alpha_model.normalise_weights(
        investable_equity=portfolio_target_value,
        size_risk_model=size_risker,
    )

    # Load in old weight for each trading pair signal,
    # so we can calculate the adjustment trade size
    alpha_model.update_old_weights(state.portfolio)
    assert alpha_model.get_signal_by_pair(weth_usdc).old_value == pytest.approx(157.7)

    alpha_model.calculate_target_positions(
        position_manager,
        portfolio_target_value,
    )

    # Check that signals are capped
    for signal in alpha_model.iterate_signals():
        assert isinstance(signal.position_size_risk, SizeRisk)
        assert signal.position_size_risk.asked_size > 40
        assert signal.position_size_risk.accepted_size == 40
        assert signal.position_size_risk.diagnostics_data["cap"] == 40
        assert signal.position_target == 40.0

    # Shift portfolio from current positions to target positions
    # determined by the alpha signals (momentum)
    trades = alpha_model.generate_rebalance_trades_and_triggers(position_manager)

    assert len(trades) == 2, f"Got trades: {trades}"

    # Sells go first,
    # sell ETH until we hit 40 USD
    t = trades[0]
    assert t.is_sell()
    assert t.is_planned()
    assert t.pair == weth_usdc
    assert t.planned_price == pytest.approx(1664.99)
    assert t.planned_quantity == pytest.approx(Decimal("-0.070479041916167661785408427022048272192478179931640625"))
    assert t.get_planned_value() == pytest.approx(117.3468999999999)  # 157 - 117 = 40
    assert isinstance(t.position_size_risk, SizeRisk)

    # Buy comes next,
    # buy Aave, enter max 40 USD
    t = trades[1]
    assert t.is_buy()
    assert t.is_planned()
    assert t.planned_price == pytest.approx(100.29999999999998)
    assert t.get_planned_value() == pytest.approx(40)
    assert isinstance(t.position_size_risk, SizeRisk)


def test_alpha_model_normalise_weight_size_risk_partial(
    single_asset_portfolio: Portfolio,
    strategy_universe,
    pricing_model,
    weth_usdc: TradingPairIdentifier,
    aave_usdc: TradingPairIdentifier,
    start_ts,
):
    """"Cap the max allocation per asset using SizeRiskModel, but only one of the asset is size risked."""

    portfolio = single_asset_portfolio

    state = State(portfolio=portfolio)

    # Check we have WETH-USDC open
    position = state.portfolio.get_position_by_trading_pair(weth_usdc)
    assert position.get_quantity() > 0
    assert position.get_value() == pytest.approx(157.7)

    # Create the PositionManager that
    # will create buy/sell trades based on our
    # trading universe and mock price feeds
    position_manager = PositionManager(
        start_ts + datetime.timedelta(days=1),  # Trade on t plus 1 day
        strategy_universe.data_universe,
        state,
        pricing_model,
    )

    # Set the limits how large US-nominated positions can be.
    # We use artificially low 50 USD per position here and
    # both positions should be reduced to 50 USD.
    size_risker = FixedSizeRiskModel(
        pricing_model=pricing_model,
        per_trade_cap=5000,  # Not relevant for this test
        per_position_cap=50,
    )

    # Calculate how much dollar value we want each individual position to be on this strategy cycle,
    # based on our total available equity
    portfolio = position_manager.get_current_portfolio()
    portfolio_target_value = portfolio.get_position_equity_and_loan_nav()

    # Try to go 30% Aave, 70% ETH - cap is set to $50 per position.
    # Uncapped this would be
    # 70% * 157 USD for ETH = $110
    # 30% * 157 USD for Aave = $47.1
    # Only ETH position will be capped.
    # The remaining equity from the capped ETH position is distributed Aave position,
    # so that Aave will be $47.1 -> $50.
    alpha_model = AlphaModel()
    alpha_model.set_signal(aave_usdc, 0.3)
    alpha_model.set_signal(weth_usdc, 0.7)
    alpha_model.select_top_signals(9999)
    alpha_model.assign_weights(method=weight_passthrouh)

    # Calculate weighted normals, capped by size risk.
    alpha_model.normalise_weights(
        investable_equity=portfolio_target_value,
        size_risk_model=size_risker,
    )

    # Load in old weight for each trading pair signal,
    # so we can calculate the adjustment trade size
    alpha_model.update_old_weights(state.portfolio)
    assert alpha_model.get_signal_by_pair(weth_usdc).old_value == pytest.approx(157.7)

    alpha_model.calculate_target_positions(
        position_manager,
    )

    eth_signal = alpha_model.signals[weth_usdc.internal_id]
    aave_signal = alpha_model.signals[aave_usdc.internal_id]

    assert eth_signal.position_size_risk.capped
    assert eth_signal.position_size_risk.accepted_size == pytest.approx(50)
    assert aave_signal.position_size_risk.capped
    assert aave_signal.position_size_risk.accepted_size == pytest.approx(50)
    assert alpha_model.investable_equity == pytest.approx(157.7)
    assert alpha_model.accepted_investable_equity == pytest.approx(100)

    # Shift portfolio from current positions to target positions
    # determined by the alpha signals (momentum)
    trades = alpha_model.generate_rebalance_trades_and_triggers(position_manager)

    assert len(trades) == 2, f"Got trades: {trades}"

    # Sells go first,
    # sell ETH until we hit 50 USD
    t = trades[0]
    assert t.is_sell()
    assert t.is_planned()
    assert t.pair == weth_usdc
    assert t.planned_price == pytest.approx(1664.99)
    assert t.planned_quantity == pytest.approx(Decimal("-0.06449101796407184783443966580307460390031337738037109375"))
    assert t.get_planned_value() == pytest.approx(107.3768999999999)  # 157 - 107 = 50
    assert isinstance(t.position_size_risk, SizeRisk)

    # Buy comes next,
    # buy Aave, enter max 40 USD
    t = trades[1]
    assert t.is_buy()
    assert t.is_planned()
    assert t.planned_price == pytest.approx(100.29999999999998)
    assert t.get_planned_value() == pytest.approx(50)
    assert isinstance(t.position_size_risk, SizeRisk)


def test_alpha_model_vault_weights(universe):
    """Test that old weights are calculated correctly when vault positions are present.
    
    This tests the bug where old weights were calculated using total equity including vaults,
    while new weights were calculated using only spot positions, causing incorrect rebalancing.
    """
    ts = datetime.datetime(2021, 6, 1)
    state = State()
    usdc = AssetIdentifier(1, "0xA0b86a33E6441fae3B40b40bfab71fEe3", "USDC", 6)
    
    # Set up reserves
    state.portfolio.reserves = {
        usdc: ReservePosition(
            asset=usdc,
            quantity=Decimal(10000),
            last_sync_at=ts,
            reserve_token_price=USDollarAmount(1.0),
            last_pricing_at=ts,
            initial_deposit=Decimal(10000)
        )
    }
    
    # Create vault pair (yield-bearing stablecoin) 
    vault_pair = TradingPairIdentifier(
        base=AssetIdentifier(1, "0x1234567890123456789012345678901234567890", "aUSDC", 6),
        quote=usdc,
        pool_address="0x1234567890123456789012345678901234567891",
        exchange_address="0x1234567890123456789012345678901234567892", 
        internal_id=100,
        kind=TradingPairKind.vault,
        fee=0,
    )
    
    # Create spot pair (WETH/USDC)
    weth = AssetIdentifier(1, "0xC02aaA39b223FE8D0A0e5C4F27eAD9083C756Cc2", "WETH", 18)
    weth_usdc = TradingPairIdentifier(
        base=weth,
        quote=usdc,
        pool_address="0x1234567890123456789012345678901234567893",
        exchange_address="0x1234567890123456789012345678901234567894",
        internal_id=1,
        kind=TradingPairKind.spot_market_hold,
        fee=0,
    )
    
    # Create vault position worth $5000
    vault_position = TradingPosition(
        position_id=1,
        opened_at=ts,
        pair=vault_pair,
        last_pricing_at=ts,
        last_token_price=USDollarPrice(1.0),
        last_reserve_price=USDollarPrice(1.0),
        reserve_currency=usdc,
    )
    vault_trade = TradeExecution(
        trade_id=1,
        position_id=1,
        trade_type=TradeType.rebalance,
        pair=vault_pair,
        opened_at=ts,
        planned_quantity=Decimal(5000),
        executed_quantity=Decimal(5000),
        planned_price=USDollarPrice(1.0),
        executed_price=USDollarPrice(1.0),
        lp_fees_estimated=USDollarAmount(0),
        planned_reserve=USDollarAmount(5000),
        executed_reserve=USDollarAmount(5000),
        executed_at=ts,
        reserve_currency=usdc,
    )
    vault_position.trades[1] = vault_trade
    
    # Create spot position worth $3000  
    spot_position = TradingPosition(
        position_id=2,
        opened_at=ts,
        pair=weth_usdc,
        last_pricing_at=ts,
        last_token_price=USDollarPrice(1500.0),
        last_reserve_price=USDollarPrice(1.0),
        reserve_currency=usdc,
    )
    spot_trade = TradeExecution(
        trade_id=2,
        position_id=2,
        trade_type=TradeType.rebalance,
        pair=weth_usdc,
        opened_at=ts,
        planned_quantity=Decimal(2),  # 2 WETH
        executed_quantity=Decimal(2),
        planned_price=USDollarPrice(1500.0),
        executed_price=USDollarPrice(1500.0),
        lp_fees_estimated=USDollarAmount(0),
        planned_reserve=USDollarAmount(3000),
        executed_reserve=USDollarAmount(3000),
        executed_at=ts,
        reserve_currency=usdc,
    )
    spot_position.trades[2] = spot_trade
    
    # Add positions to portfolio
    state.portfolio.open_positions = {1: vault_position, 2: spot_position}
    state.portfolio.next_position_id = 3
    
    # Verify total portfolio equity is correct: $5000 vault + $3000 spot = $8000
    total_equity = state.portfolio.get_position_equity_and_loan_nav()
    assert total_equity == pytest.approx(8000, rel=0.01)
    
    # Verify spot-only equity is correct: $3000 (WETH only, excluding vault)
    spot_equity = sum(
        position.get_value()
        for position in state.portfolio.open_positions.values()
        if not (position.is_credit_supply() or position.is_vault())
    )
    assert spot_equity == pytest.approx(3000, rel=0.01)
    
    # Test alpha model update_old_weights
    alpha_model = AlphaModel(timestamp=ts)
    
    # First set a signal for the weth position so the alpha model knows about it
    alpha_model.set_signal(weth_usdc, 1.0)  # Set a trading signal
    
    # Update old weights - this should exclude vault positions from denominator  
    alpha_model.update_old_weights(
        state.portfolio,
        portfolio_pairs=[weth_usdc],  # Only spot pairs
        ignore_credit=True  # Exclude vault positions
    )
    
    # Verify old weights calculated correctly
    signal = alpha_model.get_signal_by_pair(weth_usdc)
    assert signal is not None
    assert signal.old_weight == pytest.approx(1.0, rel=0.01)  # $3000 / $3000 spot = 100%
    assert signal.old_value == pytest.approx(3000, rel=0.01)


def test_alpha_model_carries_forward_locked_hypercore_vault(
    strategy_universe: TradingStrategyUniverse,
    pricing_model: BacktestPricing,
    aave_usdc: TradingPairIdentifier,
    start_ts: datetime.datetime,
    usdc: AssetIdentifier,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Check AlphaModel does not rebalance away capital from a locked Hypercore vault.

    1. Build a portfolio with one open Hypercore vault position and some free USDC cash.
    2. Mark the Hypercore vault as non-redeemable and carry it forward before sizing a new AAVE target.
    3. Verify the locked vault stays pinned with zero adjustment and only the free cash becomes a buy trade.
    """
    state = State()
    state.portfolio.reserves = {
        usdc: ReservePosition(
            asset=usdc,
            quantity=Decimal(2500),
            last_sync_at=start_ts,
            reserve_token_price=USDollarAmount(1.0),
            last_pricing_at=start_ts,
            initial_deposit=Decimal(2500),
        )
    }

    hypercore_vault_pair = TradingPairIdentifier(
        base=AssetIdentifier(1, "0x1234567890123456789012345678901234567890", "pmalt", 18),
        quote=usdc,
        pool_address="0x1234567890123456789012345678901234567891",
        exchange_address="0x1234567890123456789012345678901234567892",
        internal_id=100,
        kind=TradingPairKind.vault,
        fee=0,
    )
    hypercore_vault_pair.other_data["vault_protocol"] = "hypercore"

    locked_position = TradingPosition(
        position_id=1,
        opened_at=start_ts,
        pair=hypercore_vault_pair,
        last_pricing_at=start_ts,
        last_token_price=USDollarPrice(1.0),
        last_reserve_price=USDollarPrice(1.0),
        reserve_currency=usdc,
    )
    locked_trade = TradeExecution(
        trade_id=1,
        position_id=1,
        trade_type=TradeType.rebalance,
        pair=hypercore_vault_pair,
        opened_at=start_ts,
        planned_quantity=Decimal(5000),
        executed_quantity=Decimal(5000),
        planned_price=USDollarPrice(1.0),
        executed_price=USDollarPrice(1.0),
        lp_fees_estimated=USDollarAmount(0),
        planned_reserve=USDollarAmount(5000),
        executed_reserve=USDollarAmount(5000),
        executed_at=start_ts,
        reserve_currency=usdc,
    )
    locked_position.trades[1] = locked_trade
    locked_position.other_data["vault_lockup_expires_at"] = "2022-01-03T00:00:00"
    state.portfolio.open_positions = {1: locked_position}

    position_manager = PositionManager(
        start_ts + datetime.timedelta(days=1),
        strategy_universe.data_universe,
        state,
        pricing_model,
    )
    original_get_mid_price = pricing_model.get_mid_price
    monkeypatch.setattr(
        pricing_model,
        "get_mid_price",
        lambda ts, pair: 1.0 if pair == hypercore_vault_pair else original_get_mid_price(ts, pair),
    )

    monkeypatch.setattr(
        pricing_model,
        "check_redemption",
        lambda ts, pair, **kwargs: RedemptionCheckResult(
            timestamp=ts,
            stage=kwargs["stage"],
            can_redeem=pair != hypercore_vault_pair,
            reason_code=(
                RedemptionBlockReason.user_lockup_not_expired
                if pair == hypercore_vault_pair
                else None
            ),
            pair_ticker=pair.get_ticker(),
            vault_address=pair.pool_address,
            safe_address="0x0000000000000000000000000000000000000abc",
            position_recorded_lockup_expires_at=(
                datetime.datetime(2022, 1, 3)
                if pair == hypercore_vault_pair
                else None
            ),
            user_lockup_expires_at=(
                datetime.datetime(2022, 1, 3)
                if pair == hypercore_vault_pair
                else None
            ),
            message=(
                "Hypercore user lockup has not expired yet"
                if pair == hypercore_vault_pair
                else None
            ),
            max_redemption=0.0 if pair == hypercore_vault_pair else None,
        ),
    )

    alpha_model = AlphaModel(timestamp=position_manager.timestamp)
    alpha_model.set_signal(aave_usdc, 1.0)

    # 1. Build a portfolio with one open Hypercore vault position and some free USDC cash.
    locked_position_value = alpha_model.carry_forward_non_redeemable_positions(position_manager)

    # 2. Mark the Hypercore vault as non-redeemable and carry it forward before sizing a new AAVE target.
    alpha_model.select_top_signals(count=5)
    alpha_model.assign_weights(method=weight_passthrouh)
    alpha_model.normalise_weights(max_weight=1.0)
    alpha_model.update_old_weights(state.portfolio, ignore_credit=False)
    alpha_model.calculate_target_positions(position_manager, investable_equity=2500.0)

    trades = alpha_model.generate_rebalance_trades_and_triggers(
        position_manager,
        min_trade_threshold=0.01,
        individual_rebalance_min_threshold=0.01,
        sell_rebalance_min_threshold=0.01,
    )

    locked_signal = alpha_model.get_signal_by_pair(hypercore_vault_pair)
    assert locked_position_value == pytest.approx(5000.0)
    assert locked_signal is not None

    # 3. Verify the locked vault stays pinned with zero adjustment and only the free cash becomes a buy trade.
    assert locked_signal.position_adjust_usd == pytest.approx(0.0)
    assert TradingPairSignalFlags.cannot_redeem in locked_signal.flags
    assert len(locked_signal.redemption_check_results) == 1
    assert locked_signal.redemption_check_results[0].stage == RedemptionCheckStage.carry_forward
    assert locked_signal.redemption_check_results[0].reason_code == RedemptionBlockReason.user_lockup_not_expired
    assert locked_signal.other_data["missed_redemption_usd"] == pytest.approx(5000.0)
    assert alpha_model.get_missed_vault_events() == [
        {
            "vault_name": locked_signal.pair.get_vault_name() or locked_signal.pair.get_ticker(),
            "pair_ticker": locked_signal.pair.get_ticker(),
            "vault_address": locked_signal.pair.pool_address,
            "event_type": "redemption",
            "missed_usd": 5000.0,
        }
    ]

    restored_signal = locked_signal.__class__.from_json(locked_signal.to_json())
    assert len(restored_signal.redemption_check_results) == 1
    assert restored_signal.redemption_check_results[0].stage == RedemptionCheckStage.carry_forward

    assert all(trade.pair != hypercore_vault_pair for trade in trades)
    assert len(trades) == 1
    assert trades[0].is_buy()
    assert trades[0].pair == aave_usdc
    assert trades[0].get_planned_value() == pytest.approx(2500.0)


def test_alpha_model_skips_sell_rebalance_for_non_redeemable_position(
    start_ts: datetime.datetime,
    strategy_universe: TradingStrategyUniverse,
    pricing_model: BacktestPricing,
    usdc: AssetIdentifier,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Check AlphaModel stores sell-side redemption diagnostics when a reduction is blocked.

    1. Build a portfolio with one open Hypercore vault position and no carry-forward pinning.
    2. Ask the alpha model to shrink that position while the pricing model reports it as non-redeemable.
    3. Verify the sell rebalance is skipped and the signal stores the sell-stage diagnostics.
    """
    state = State()
    hypercore_vault_pair = TradingPairIdentifier(
        base=AssetIdentifier(1, "0x1234567890123456789012345678901234567890", "pmalt", 18),
        quote=usdc,
        pool_address="0x1234567890123456789012345678901234567891",
        exchange_address="0x1234567890123456789012345678901234567892",
        internal_id=101,
        kind=TradingPairKind.vault,
        fee=0,
    )
    hypercore_vault_pair.other_data["vault_protocol"] = "hypercore"

    locked_position = TradingPosition(
        position_id=1,
        opened_at=start_ts,
        pair=hypercore_vault_pair,
        last_pricing_at=start_ts,
        last_token_price=USDollarPrice(1.0),
        last_reserve_price=USDollarPrice(1.0),
        reserve_currency=usdc,
    )
    locked_position.other_data["vault_lockup_expires_at"] = "2022-01-03T00:00:00"
    locked_trade = TradeExecution(
        trade_id=1,
        position_id=1,
        trade_type=TradeType.rebalance,
        pair=hypercore_vault_pair,
        opened_at=start_ts,
        planned_quantity=Decimal(5000),
        executed_quantity=Decimal(5000),
        planned_price=USDollarPrice(1.0),
        executed_price=USDollarPrice(1.0),
        lp_fees_estimated=USDollarAmount(0),
        planned_reserve=USDollarAmount(5000),
        executed_reserve=USDollarAmount(5000),
        executed_at=start_ts,
        reserve_currency=usdc,
    )
    locked_position.trades[1] = locked_trade
    state.portfolio.open_positions = {1: locked_position}

    position_manager = PositionManager(
        start_ts + datetime.timedelta(days=1),
        strategy_universe.data_universe,
        state,
        pricing_model,
    )
    original_get_mid_price = pricing_model.get_mid_price
    monkeypatch.setattr(
        pricing_model,
        "get_mid_price",
        lambda ts, pair: 1.0 if pair == hypercore_vault_pair else original_get_mid_price(ts, pair),
    )

    monkeypatch.setattr(
        pricing_model,
        "check_redemption",
        lambda ts, pair, **kwargs: RedemptionCheckResult(
            timestamp=ts,
            stage=kwargs["stage"],
            can_redeem=False,
            reason_code=RedemptionBlockReason.user_lockup_not_expired,
            pair_ticker=pair.get_ticker(),
            vault_address=pair.pool_address,
            safe_address="0x0000000000000000000000000000000000000abc",
            position_recorded_lockup_expires_at=datetime.datetime(2022, 1, 3),
            user_lockup_expires_at=datetime.datetime(2022, 1, 3),
            message="Hypercore user lockup has not expired yet",
            max_redemption=0.0,
        ),
    )

    alpha_model = AlphaModel(timestamp=position_manager.timestamp)
    alpha_model.set_signal(hypercore_vault_pair, 1.0)

    # 1. Build a portfolio with one open Hypercore vault position and no carry-forward pinning.
    alpha_model.select_top_signals(count=5)
    alpha_model.assign_weights(method=weight_passthrouh)
    alpha_model.normalise_weights(max_weight=1.0)
    alpha_model.update_old_weights(state.portfolio, ignore_credit=False)
    alpha_model.calculate_target_positions(position_manager, investable_equity=1000.0)

    # 2. Ask the alpha model to shrink that position while the pricing model reports it as non-redeemable.
    trades = alpha_model.generate_rebalance_trades_and_triggers(
        position_manager,
        min_trade_threshold=0.01,
        individual_rebalance_min_threshold=0.01,
        sell_rebalance_min_threshold=0.01,
    )

    signal = alpha_model.get_signal_by_pair(hypercore_vault_pair)
    assert signal is not None

    # 3. Verify the sell rebalance is skipped and the signal stores the sell-stage diagnostics.
    assert trades == []
    assert signal.position_adjust_ignored is True
    assert signal.position_adjust_usd == pytest.approx(0.0)
    assert signal.position_adjust_quantity == pytest.approx(0.0)
    assert TradingPairSignalFlags.cannot_redeem in signal.flags
    assert signal.other_data["missed_redemption_usd"] == pytest.approx(4000.0)
    assert len(signal.redemption_check_results) == 1
    assert signal.redemption_check_results[0].stage == RedemptionCheckStage.sell_rebalance
    assert signal.redemption_check_results[0].reason_code == RedemptionBlockReason.user_lockup_not_expired


def _create_hypercore_position_for_rebalance_test(
    state: State,
    start_ts: datetime.datetime,
    usdc: AssetIdentifier,
    last_token_price: float = 2.0,
    reserve_amount: Decimal = Decimal(50),
) -> TradingPairIdentifier:
    """Create one open Hypercore vault position for alpha-model rebalance tests."""
    pair = create_hypercore_vault_pair(
        quote=usdc,
        vault_address=HLP_VAULT_ADDRESS["mainnet"],
        internal_id=101,
    )

    state.portfolio.initialise_reserves(usdc, reserve_token_price=1.0)

    position, trade, _created = state.create_trade(
        strategy_cycle_at=start_ts,
        pair=pair,
        quantity=None,
        reserve=reserve_amount,
        assumed_price=1.0,
        trade_type=TradeType.rebalance,
        reserve_currency=usdc,
        reserve_currency_price=1.0,
        notes="Test Hypercore vault position",
    )
    trade.mark_success(
        executed_at=start_ts,
        executed_price=1.0,
        executed_quantity=reserve_amount,
        executed_reserve=reserve_amount,
        lp_fees=0,
        native_token_price=0,
        force=True,
    )
    position.last_token_price = last_token_price
    position.last_reserve_price = 1.0
    position.last_pricing_at = start_ts
    return pair


def _patch_hypercore_pricing(
    monkeypatch: pytest.MonkeyPatch,
    pricing_model: BacktestPricing,
    hypercore_vault_pair: TradingPairIdentifier,
) -> None:
    """Price the synthetic HyperCore pair without requiring candles in the spot fixture.

    Rebalance tests use this helper for buys, sells and portfolio valuation;
    all other pairs retain the fixture's normal backtest pricing.
    """
    original_get_mid_price = pricing_model.get_mid_price
    original_get_sell_price = pricing_model.get_sell_price
    original_get_buy_price = pricing_model.get_buy_price

    monkeypatch.setattr(
        pricing_model,
        "get_mid_price",
        lambda ts, pair: 1.0 if pair == hypercore_vault_pair else original_get_mid_price(ts, pair),
    )
    monkeypatch.setattr(
        pricing_model,
        "get_buy_price",
        lambda ts, pair, reserve: (
            TradePricing(price=1.0, mid_price=1.0, lp_fee=[0.0], pair_fee=[0.0])
            if pair == hypercore_vault_pair
            else original_get_buy_price(ts, pair, reserve)
        ),
    )
    monkeypatch.setattr(
        pricing_model,
        "get_sell_price",
        lambda ts, pair, quantity: (
            TradePricing(price=1.0, mid_price=1.0, lp_fee=[0.0], pair_fee=[0.0])
            if pair == hypercore_vault_pair
            else original_get_sell_price(ts, pair, quantity)
        ),
    )


def test_alpha_model_skips_buy_when_vault_deposits_closed(
    start_ts: datetime.datetime,
    strategy_universe: TradingStrategyUniverse,
    pricing_model: BacktestPricing,
    usdc: AssetIdentifier,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Check AlphaModel does not add capital to a vault whose deposits are closed.

    1. Build an empty portfolio with free USDC and one Hypercore vault buy signal.
    2. Mock the pricing model so the vault has deterministic pricing but closed deposits.
    3. Verify no buy trade is generated and the signal records the deposit block.
    """
    state = State()
    state.portfolio.reserves = {
        usdc: ReservePosition(
            asset=usdc,
            quantity=Decimal(2500),
            last_sync_at=start_ts,
            reserve_token_price=USDollarAmount(1.0),
            last_pricing_at=start_ts,
            initial_deposit=Decimal(2500),
        )
    }
    hypercore_vault_pair = create_hypercore_vault_pair(
        quote=usdc,
        vault_address=HLP_VAULT_ADDRESS["mainnet"],
        internal_id=102,
    )

    # 1. Build an empty portfolio with free USDC and one Hypercore vault buy signal.
    position_manager = PositionManager(
        start_ts + datetime.timedelta(days=1),
        strategy_universe.data_universe,
        state,
        pricing_model,
    )
    _patch_hypercore_pricing(monkeypatch, pricing_model, hypercore_vault_pair)

    # 2. Mock the pricing model so the vault has deterministic pricing but closed deposits.
    # PricingModel is the shared live/backtest gate for venue-specific deposit availability.
    monkeypatch.setattr(
        pricing_model,
        "check_deposit",
        lambda ts, pair, *, stage: DepositCheckResult(
            timestamp=ts,
            stage=stage,
            can_deposit=pair != hypercore_vault_pair,
            reason_code=DepositBlockReason.vault_deposits_closed if pair == hypercore_vault_pair else None,
            message="Vault deposits closed for test" if pair == hypercore_vault_pair else None,
            pair_ticker=pair.get_ticker(),
            vault_address=pair.pool_address,
        ),
    )

    alpha_model = AlphaModel(timestamp=position_manager.timestamp)
    alpha_model.set_signal(hypercore_vault_pair, 1.0)
    alpha_model.select_top_signals(count=5)
    alpha_model.assign_weights(method=weight_passthrouh)
    alpha_model.normalise_weights(max_weight=1.0)
    alpha_model.update_old_weights(state.portfolio, ignore_credit=False)
    alpha_model.calculate_target_positions(position_manager, investable_equity=2500.0)

    trades = alpha_model.generate_rebalance_trades_and_triggers(
        position_manager,
        min_trade_threshold=0.01,
        individual_rebalance_min_threshold=0.01,
        sell_rebalance_min_threshold=0.01,
    )

    signal = alpha_model.get_signal_by_pair(hypercore_vault_pair)
    assert signal is not None

    # 3. Verify no buy trade is generated and the signal records the deposit block.
    assert trades == []
    assert signal.position_adjust_ignored is True
    assert signal.position_adjust_usd == pytest.approx(0.0)
    assert signal.position_adjust_quantity == pytest.approx(0.0)
    assert alpha_model.max_position_adjust_usd == pytest.approx(0.0)
    assert TradingPairSignalFlags.cannot_deposit in signal.flags
    assert TradingPairSignalFlags.cannot_redeem not in signal.flags
    assert signal.other_data["missed_deposit_usd"] == pytest.approx(2500.0)
    assert signal.deposit_check_results[0].reason_code == DepositBlockReason.vault_deposits_closed
    assert signal.other_data["deposit_check"]["message"] == "Vault deposits closed for test"
    restored_signal = signal.__class__.from_json(signal.to_json())
    assert len(restored_signal.deposit_check_results) == 1
    assert restored_signal.deposit_check_results[0].stage == DepositCheckStage.buy_rebalance
    assert restored_signal.deposit_check_results[0].reason_code == DepositBlockReason.vault_deposits_closed
    missed_events = alpha_model.get_missed_vault_events()
    assert missed_events == [
        {
            "vault_name": signal.pair.get_vault_name() or signal.pair.get_ticker(),
            "pair_ticker": signal.pair.get_ticker(),
            "vault_address": signal.pair.pool_address,
            "event_type": "deposit",
            "missed_usd": 2500.0,
            "reason_code": "vault_deposits_closed",
            "reason_message": "Vault deposits closed for test",
            "max_deposit": None,
        }
    ]
    assert alpha_model.get_unallocatable_signals() == [
        {
            "asset_label": signal.pair.get_chart_label(),
            "pair_ticker": signal.pair.get_ticker(),
            "vault_name": signal.pair.get_vault_name(),
            "vault_address": signal.pair.pool_address,
            "target_weight": 1.0,
            "target_usd": 2500.0,
            "unallocatable_weight": 1.0,
            "unallocatable_usd": 2500.0,
        }
    ]


@pytest.mark.parametrize(
    ("block_vault", "buy_threshold", "enforce_cap", "deposit_cap", "already_held"),
    [
        (False, None, False, 950, False),
        (False, 0.01, False, 950, False),
        (True, None, False, None, False),
        (True, 0.01, False, None, False),
        (False, None, True, 950, False),
        (False, None, True, 950, True),
        (False, 0.01, True, None, False),
        (False, 0.01, True, 4, False),
        (False, 0.01, True, 5, False),
    ],
)
def test_hypercore_deposit_result_is_shared_with_sync_cash_sizing(
    start_ts: datetime.datetime,
    strategy_universe: TradingStrategyUniverse,
    pricing_model: BacktestPricing,
    usdc: AssetIdentifier,
    weth_usdc: TradingPairIdentifier,
    monkeypatch: pytest.MonkeyPatch,
    block_vault: bool,
    buy_threshold: float | None,
    enforce_cap: bool,
    deposit_cap: float | None,
    already_held: bool,
) -> None:
    """Cash sizing and emitted buys must use the same deposit observation.

    1. Target two $2,500 buys with only $2,500 of available reserve cash.
    2. Provide a vault check that would change its answer on a second read.
    3. Verify one vault read and total buys within the available cash, with
       the amount applied only to an enforceable live limit.
    """
    # 1. The target book is larger than executable cash this cycle.
    state = State()
    if already_held:
        vault_pair = _create_hypercore_position_for_rebalance_test(state, start_ts, usdc, reserve_amount=Decimal(500))
    else:
        vault_pair = create_hypercore_vault_pair(quote=usdc, vault_address=HLP_VAULT_ADDRESS["mainnet"], internal_id=102)
    state.portfolio.reserves = {
        usdc: ReservePosition(
            asset=usdc,
            quantity=Decimal(2500),
            last_sync_at=start_ts,
            reserve_token_price=USDollarAmount(1.0),
            last_pricing_at=start_ts,
            initial_deposit=Decimal(2500),
        )
    }
    manager = PositionManager(start_ts + datetime.timedelta(days=1), strategy_universe.data_universe, state, pricing_model)
    _patch_hypercore_pricing(monkeypatch, pricing_model, vault_pair)

    # 2. Model a changing API locally. can_deposit delegates to check_deposit
    # as it does in live pricing, so inconsistent reads reproduce overspending.
    vault_reads = 0

    def check_deposit(ts: datetime.datetime, pair: TradingPairIdentifier, *, stage: DepositCheckStage = DepositCheckStage.unknown) -> DepositCheckResult:
        """Return the opposite vault permission if sizing fetches it twice."""
        nonlocal vault_reads
        allowed = True
        if pair == vault_pair:
            vault_reads += 1
            allowed = not block_vault if vault_reads == 1 else block_vault
        return DepositCheckResult(
            timestamp=ts,
            stage=stage,
            can_deposit=allowed,
            reason_code=DepositBlockReason.vault_deposits_closed if not allowed else None,
            message="Vault deposits closed for test" if not allowed else None,
            max_deposit=deposit_cap if pair == vault_pair else None,
            requires_deposit_limit=pair == vault_pair and enforce_cap,
        )

    monkeypatch.setattr(pricing_model, "check_deposit", check_deposit)
    monkeypatch.setattr(pricing_model, "can_deposit", lambda ts, pair: check_deposit(ts, pair).can_deposit)

    def check_minimum(pair: TradingPairIdentifier, amount: Decimal, *, is_buy: bool) -> VaultTradeMinimumCheckResult | None:
        """Supply the 5 USDC HyperCore floor without replacing historical pricing."""
        if pair == vault_pair and is_buy and amount < 5:
            return VaultTradeMinimumCheckResult(VaultTradeMinimumReason.below_minimum, "Below deposit minimum")
        return None

    monkeypatch.setattr(pricing_model, "check_vault_trade_minimum", check_minimum)
    model = AlphaModel(timestamp=manager.timestamp)
    model.set_signal(vault_pair, 0.5)
    model.set_signal(weth_usdc, 0.5)
    model.select_top_signals(count=2)
    model.assign_weights(method=weight_passthrouh)
    model.normalise_weights(max_weight=1.0)
    model.update_old_weights(state.portfolio, ignore_credit=False)
    model.calculate_target_positions(manager, investable_equity=5000.0)

    # 3. An allowed vault shares the cash, using only an enforceable cap.
    trades = model.generate_rebalance_trades_and_triggers(
        manager,
        min_trade_threshold=0.01,
        individual_rebalance_min_threshold=buy_threshold,
        sell_rebalance_min_threshold=0.01,
        cap_buys_to_sync_cash=True,
    )
    assert vault_reads == 1
    if block_vault or (enforce_cap and (deposit_cap is None or deposit_cap <= 5)):
        assert len(trades) == 1
        assert trades[0].pair == weth_usdc
        if deposit_cap == 5:
            # The order passed the early floor and was scaled under it by the cash cap.
            assert float(trades[0].get_planned_reserve()) == pytest.approx(2500 * 2500 / 2505)
        else:
            assert float(trades[0].get_planned_reserve()) == pytest.approx(2500)
        if block_vault or deposit_cap is None:
            assert model.get_signal_by_pair(vault_pair).other_data["missed_deposit_usd"] == pytest.approx(2500)
    else:
        assert len(trades) == 2
        planned = {trade.pair: float(trade.get_planned_reserve()) for trade in trades}
        expected_vault = 2500 * 950 / (2500 + 950) if enforce_cap else 1250
        assert planned[vault_pair] == pytest.approx(expected_vault)
        assert planned[weth_usdc] == pytest.approx(2500 - expected_vault)


def test_alpha_model_allows_sell_when_vault_deposits_closed_but_redemptions_open(
    start_ts: datetime.datetime,
    strategy_universe: TradingStrategyUniverse,
    pricing_model: BacktestPricing,
    usdc: AssetIdentifier,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Check a deposit-closed vault can still be reduced when redemptions are open.

    1. Create an open Hypercore vault position that needs to be reduced.
    2. Mock deposits as closed but redemptions as open for the same vault.
    3. Verify the alpha model emits a sell and does not mark the signal deposit-blocked.
    """
    state = State()
    hypercore_vault_pair = _create_hypercore_position_for_rebalance_test(state, start_ts, usdc)

    # 1. Create an open Hypercore vault position that needs to be reduced.
    position_manager = PositionManager(
        start_ts + datetime.timedelta(days=1),
        strategy_universe.data_universe,
        state,
        pricing_model,
    )
    _patch_hypercore_pricing(monkeypatch, pricing_model, hypercore_vault_pair)

    # 2. Mock deposits as closed but redemptions as open for the same vault.
    # This separates the buy-side deposit gate from the sell-side redemption gate.
    monkeypatch.setattr(
        pricing_model,
        "can_deposit",
        lambda ts, pair: pair != hypercore_vault_pair,
    )
    monkeypatch.setattr(
        pricing_model,
        "check_redemption",
        lambda ts, pair, **kwargs: RedemptionCheckResult(
            timestamp=ts,
            stage=kwargs["stage"],
            can_redeem=True,
            pair_ticker=pair.get_ticker(),
            vault_address=pair.pool_address,
            safe_address="0x0000000000000000000000000000000000000abc",
            max_withdrawable=None,
            max_redemption=None,
            message="Vault redemptions are open",
        ),
    )

    alpha_model = AlphaModel(timestamp=position_manager.timestamp)
    alpha_model.set_signal(hypercore_vault_pair, 1.0)
    alpha_model.select_top_signals(count=5)
    alpha_model.assign_weights(method=weight_passthrouh)
    alpha_model.normalise_weights(max_weight=1.0)
    alpha_model.update_old_weights(state.portfolio, ignore_credit=False)
    alpha_model.calculate_target_positions(position_manager, investable_equity=20.0)

    trades = alpha_model.generate_rebalance_trades_and_triggers(
        position_manager,
        min_trade_threshold=0.01,
        individual_rebalance_min_threshold=0.01,
        sell_rebalance_min_threshold=0.01,
    )

    signal = alpha_model.get_signal_by_pair(hypercore_vault_pair)
    assert signal is not None

    # 3. Verify the alpha model emits a sell and does not mark the signal deposit-blocked.
    assert len(trades) == 1
    assert trades[0].is_sell()
    assert TradingPairSignalFlags.cannot_deposit not in signal.flags
    assert TradingPairSignalFlags.cannot_redeem not in signal.flags
    assert alpha_model.get_missed_vault_events() == []


def test_alpha_model_caps_profitable_hypercore_sell_before_trade_generation(
    start_ts: datetime.datetime,
    strategy_universe: TradingStrategyUniverse,
    pricing_model: BacktestPricing,
    usdc: AssetIdentifier,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Check Hypercore sell sizing uses live position price and capped quantity before trade creation.

    1. Create a profitable Hypercore position whose marked value is above its stored quantity.
    2. Cap redemption below the requested sell so the alpha model must reserve safety headroom and recompute the effective sell.
    3. Verify the signal and sell trade use the safety-adjusted cap rather than the raw live cap.
    """
    state = State()
    hypercore_vault_pair = _create_hypercore_position_for_rebalance_test(state, start_ts, usdc)

    # 1. Create a profitable Hypercore position whose marked value is above its stored quantity.
    position_manager = PositionManager(
        start_ts + datetime.timedelta(days=1),
        strategy_universe.data_universe,
        state,
        pricing_model,
    )
    _patch_hypercore_pricing(monkeypatch, pricing_model, hypercore_vault_pair)
    monkeypatch.setattr(
        pricing_model,
        "check_redemption",
        lambda ts, pair, **kwargs: RedemptionCheckResult(
            timestamp=ts,
            stage=kwargs["stage"],
            can_redeem=True,
            pair_ticker=pair.get_ticker(),
            vault_address=pair.pool_address,
            safe_address="0x0000000000000000000000000000000000000abc",
            max_withdrawable=10.0,
            max_redemption=10.0,
            message="Hypercore sell is partially redeemable",
        ),
    )

    alpha_model = AlphaModel(timestamp=position_manager.timestamp)
    alpha_model.set_signal(hypercore_vault_pair, 1.0)
    alpha_model.select_top_signals(count=5)
    alpha_model.assign_weights(method=weight_passthrouh)
    alpha_model.normalise_weights(max_weight=1.0)
    alpha_model.update_old_weights(state.portfolio, ignore_credit=False)
    alpha_model.calculate_target_positions(position_manager, investable_equity=20.0)

    # 2. Cap redemption below the requested sell so the alpha model must reserve safety headroom and recompute the effective sell.
    trades = alpha_model.generate_rebalance_trades_and_triggers(
        position_manager,
        min_trade_threshold=0.01,
        individual_rebalance_min_threshold=0.01,
        sell_rebalance_min_threshold=0.01,
    )

    signal = alpha_model.get_signal_by_pair(hypercore_vault_pair)
    assert signal is not None

    # 3. Verify the signal and sell trade use the safety-adjusted cap rather than the raw live cap.
    assert signal.position_adjust_usd == pytest.approx(-8.5)
    assert signal.position_adjust_quantity == pytest.approx(-4.25)
    assert len(trades) == 1
    assert trades[0].is_sell()
    assert trades[0].planned_quantity == Decimal("-4.25")
    assert trades[0].planned_reserve == Decimal("8.50")
    assert trades[0].planned_price == pytest.approx(2.0)


def test_alpha_model_keeps_hypercore_partial_sell_value_and_quantity_separate(
    start_ts: datetime.datetime,
    strategy_universe: TradingStrategyUniverse,
    pricing_model: BacktestPricing,
    usdc: AssetIdentifier,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Check IKAGI-shaped Hypercore partial sell keeps vault units separate from USDC value.

    1. Create a profitable Hypercore position whose live valuation implies a share price above 1.
    2. Generate a rebalance sell matching the IKAGI production value/quantity shape.
    3. Verify the trade withdraws USDC value, not the vault-unit quantity as USDC.
    """
    state = State()
    tracked_quantity = Decimal("289.642733")
    live_equity = Decimal("838.06408")
    target_value = Decimal("707.1863490192")
    expected_sell_value = live_equity - target_value
    expected_sell_quantity = Decimal("45.23255988983288489180267788")
    live_share_price = live_equity / tracked_quantity
    hypercore_vault_pair = _create_hypercore_position_for_rebalance_test(
        state,
        start_ts,
        usdc,
        last_token_price=float(live_share_price),
        reserve_amount=tracked_quantity,
    )

    # 1. Create a profitable Hypercore position whose live valuation implies a share price above 1.
    position_manager = PositionManager(
        start_ts + datetime.timedelta(days=1),
        strategy_universe.data_universe,
        state,
        pricing_model,
    )
    _patch_hypercore_pricing(monkeypatch, pricing_model, hypercore_vault_pair)
    monkeypatch.setattr(
        pricing_model,
        "check_redemption",
        lambda ts, pair, **kwargs: RedemptionCheckResult(
            timestamp=ts,
            stage=kwargs["stage"],
            can_redeem=True,
            pair_ticker=pair.get_ticker(),
            vault_address=pair.pool_address,
            safe_address="0x0000000000000000000000000000000000000abc",
            max_withdrawable=None,
            max_redemption=None,
            message="Hypercore sell is redeemable",
        ),
    )

    alpha_model = AlphaModel(timestamp=position_manager.timestamp)
    alpha_model.set_signal(hypercore_vault_pair, 1.0)
    alpha_model.select_top_signals(count=5)
    alpha_model.assign_weights(method=weight_passthrouh)
    alpha_model.normalise_weights(max_weight=1.0)
    alpha_model.update_old_weights(state.portfolio, ignore_credit=False)
    alpha_model.calculate_target_positions(position_manager, investable_equity=float(target_value))

    # 2. Generate a rebalance sell matching the IKAGI production value/quantity shape.
    trades = alpha_model.generate_rebalance_trades_and_triggers(
        position_manager,
        min_trade_threshold=0.01,
        individual_rebalance_min_threshold=0.01,
        sell_rebalance_min_threshold=0.01,
    )

    signal = alpha_model.get_signal_by_pair(hypercore_vault_pair)
    assert signal is not None

    # 3. Verify the trade withdraws USDC value, not the vault-unit quantity as USDC.
    assert signal.position_adjust_usd == pytest.approx(-float(expected_sell_value))
    assert signal.position_adjust_quantity == pytest.approx(-float(expected_sell_quantity))
    assert len(trades) == 1
    trade = trades[0]
    assert trade.is_sell()
    assert trade.planned_quantity == pytest.approx(-expected_sell_quantity)
    assert trade.planned_reserve == pytest.approx(expected_sell_value)
    assert trade.planned_reserve != pytest.approx(abs(trade.planned_quantity))
    assert trade.planned_price == pytest.approx(float(live_share_price))


def test_alpha_model_preserves_full_close_flag_with_capped_hypercore_funding(
    start_ts: datetime.datetime,
    strategy_universe: TradingStrategyUniverse,
    pricing_model: BacktestPricing,
    usdc: AssetIdentifier,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Check a capped zero-target HyperCore signal remains a full-close trade.

    1. Create a loss-making Hypercore position with share price below 1.
    2. Cap the redemption in USD below the requested sell and reserve safety headroom.
    3. Verify cash planning keeps the conservative amount while the emitted trade closes the full quantity.
    4. Verify the cash tripwire does not treat the full accounting quantity as guaranteed proceeds.

    Pricing and redemption capacity are mocked to isolate alpha-to-trade propagation.
    """
    state = State()
    hypercore_vault_pair = _create_hypercore_position_for_rebalance_test(
        state,
        start_ts,
        usdc,
        last_token_price=0.5,
    )

    # 1. Create a loss-making Hypercore position with share price below 1.
    position_manager = PositionManager(
        start_ts + datetime.timedelta(days=1),
        strategy_universe.data_universe,
        state,
        pricing_model,
    )
    _patch_hypercore_pricing(monkeypatch, pricing_model, hypercore_vault_pair)
    monkeypatch.setattr(
        pricing_model,
        "check_redemption",
        lambda ts, pair, **kwargs: RedemptionCheckResult(
            timestamp=ts,
            stage=kwargs["stage"],
            can_redeem=True,
            pair_ticker=pair.get_ticker(),
            vault_address=pair.pool_address,
            safe_address="0x0000000000000000000000000000000000000abc",
            max_withdrawable=10.0,
            max_redemption=10.0,
            message="Hypercore sell is partially redeemable",
        ),
    )

    alpha_model = AlphaModel(timestamp=position_manager.timestamp)
    alpha_model.close_position_weight_epsilon = 0.0
    alpha_model.set_signal(hypercore_vault_pair, 0.0)
    alpha_model.select_top_signals(count=5)
    alpha_model.assign_weights(method=weight_passthrouh)
    alpha_model.normalise_weights(max_weight=1.0)
    alpha_model.update_old_weights(state.portfolio, ignore_credit=False)
    alpha_model.calculate_target_positions(position_manager, investable_equity=20.0)

    # 2. Cap the redemption in USD below the requested sell and reserve safety headroom.
    trades = alpha_model.generate_rebalance_trades_and_triggers(
        position_manager,
        min_trade_threshold=0.01,
        individual_rebalance_min_threshold=0.01,
        sell_rebalance_min_threshold=0.01,
    )

    signal = alpha_model.get_signal_by_pair(hypercore_vault_pair)
    assert signal is not None

    # 3. Verify cash planning keeps the conservative amount while the emitted trade closes the full quantity.
    assert signal.position_adjust_usd == pytest.approx(-8.5)
    assert signal.position_adjust_quantity == pytest.approx(-17.0)
    assert len(trades) == 1
    trade = trades[0]
    assert trade.is_sell()
    assert trade.planned_quantity == Decimal("-50")
    assert trade.planned_reserve == Decimal("25.00")
    assert trade.planned_price == pytest.approx(0.5)
    assert trade.closing is True
    assert TradeFlag.close in trade.flags
    assert TradeFlag.reduce in trade.flags
    assert trade.other_data["hypercore_first_stage_conservative_reserve_usd"] == "8.5"
    assert trade.other_data["hypercore_max_redemption_usd"] == "10.0"

    # 4. Verify the cash tripwire does not treat the full accounting quantity as guaranteed proceeds.
    buy_trade = MagicMock()
    buy_trade.is_spot.return_value = True
    buy_trade.is_credit_supply.return_value = False
    buy_trade.is_buy.return_value = True
    buy_trade.is_sell.return_value = False
    buy_trade.planned_reserve = Decimal("9")
    monkeypatch.setattr(position_manager, "get_current_cash", lambda: 0.0)
    with pytest.raises(NotEnoughCasForBuys):
        position_manager.check_enough_cash([trade, buy_trade])


def test_alpha_model_skips_hypercore_sell_below_threshold_after_capping(
    start_ts: datetime.datetime,
    strategy_universe: TradingStrategyUniverse,
    pricing_model: BacktestPricing,
    usdc: AssetIdentifier,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Check Hypercore sell thresholds are evaluated after the live redemption cap is applied.

    1. Create a profitable Hypercore position whose requested marked-value reduction is large.
    2. Apply safety headroom to the redeemable cap so the effective sell becomes smaller than the sell threshold.
    3. Verify the alpha model skips the trade instead of emitting a dust Hypercore withdrawal.
    """
    state = State()
    hypercore_vault_pair = _create_hypercore_position_for_rebalance_test(state, start_ts, usdc)

    # 1. Create a profitable Hypercore position whose requested marked-value reduction is large.
    position_manager = PositionManager(
        start_ts + datetime.timedelta(days=1),
        strategy_universe.data_universe,
        state,
        pricing_model,
    )
    _patch_hypercore_pricing(monkeypatch, pricing_model, hypercore_vault_pair)
    monkeypatch.setattr(
        pricing_model,
        "check_redemption",
        lambda ts, pair, **kwargs: RedemptionCheckResult(
            timestamp=ts,
            stage=kwargs["stage"],
            can_redeem=True,
            pair_ticker=pair.get_ticker(),
            vault_address=pair.pool_address,
            safe_address="0x0000000000000000000000000000000000000abc",
            max_withdrawable=2.0,
            max_redemption=2.0,
            message="Hypercore sell is capped to dust size",
        ),
    )

    alpha_model = AlphaModel(timestamp=position_manager.timestamp)
    alpha_model.set_signal(hypercore_vault_pair, 1.0)
    alpha_model.select_top_signals(count=5)
    alpha_model.assign_weights(method=weight_passthrouh)
    alpha_model.normalise_weights(max_weight=1.0)
    alpha_model.update_old_weights(state.portfolio, ignore_credit=False)
    alpha_model.calculate_target_positions(position_manager, investable_equity=20.0)

    # 2. Apply safety headroom to the redeemable cap so the effective sell becomes smaller than the sell threshold.
    trades = alpha_model.generate_rebalance_trades_and_triggers(
        position_manager,
        min_trade_threshold=0.01,
        individual_rebalance_min_threshold=5.0,
        sell_rebalance_min_threshold=5.0,
    )

    signal = alpha_model.get_signal_by_pair(hypercore_vault_pair)
    assert signal is not None

    # 3. Verify the alpha model skips the trade instead of emitting a dust Hypercore withdrawal.
    assert trades == []
    assert signal.position_adjust_usd == pytest.approx(-0.5)
    assert signal.position_adjust_quantity == pytest.approx(-0.25)
    assert TradingPairSignalFlags.individual_trade_size_too_small in signal.flags


def test_alpha_model_full_close_bypasses_hypercore_rebalance_softbands(
    start_ts: datetime.datetime,
    strategy_universe: TradingStrategyUniverse,
    pricing_model: BacktestPricing,
    usdc: AssetIdentifier,
    weth_usdc: TradingPairIdentifier,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Check a small zero-target Hypercore position closes despite rebalance softbands.

    1. Create a 4 USD Hypercore position, give it a zero target, and add a 4 USD buy.
    2. Use 75 USD portfolio and individual sell softbands that would suppress both adjustments.
    3. Verify only the full close is generated and records the bypass diagnostic and its redemption limit.
    """
    state = State()
    hypercore_vault_pair = _create_hypercore_position_for_rebalance_test(
        state,
        start_ts,
        usdc,
        last_token_price=2.0,
        reserve_amount=Decimal(2),
    )

    # 1. A zero signal produces full-close intent for the existing position.
    position_manager = PositionManager(
        start_ts + datetime.timedelta(days=1),
        strategy_universe.data_universe,
        state,
        pricing_model,
    )
    _patch_hypercore_pricing(monkeypatch, pricing_model, hypercore_vault_pair)
    monkeypatch.setattr(
        pricing_model,
        "check_redemption",
        lambda ts, pair, **kwargs: RedemptionCheckResult(
            timestamp=ts,
            stage=kwargs["stage"],
            can_redeem=True,
            pair_ticker=pair.get_ticker(),
            vault_address=pair.pool_address,
            safe_address="0x0000000000000000000000000000000000000abc",
            max_withdrawable=50.0,
            max_redemption=50.0,
            message="Hypercore sell is redeemable",
        ),
    )
    alpha_model = AlphaModel(timestamp=position_manager.timestamp)
    alpha_model.set_signal(hypercore_vault_pair, 0.0)
    alpha_model.set_signal(weth_usdc, 1.0)
    alpha_model.select_top_signals(count=5)
    alpha_model.assign_weights(method=weight_passthrouh)
    alpha_model.normalise_weights(max_weight=1.0)
    alpha_model.update_old_weights(state.portfolio, ignore_credit=False)
    alpha_model.calculate_target_positions(position_manager, investable_equity=4.0)

    # 2. The close is smaller than both softbands and the portfolio-wide threshold.
    trades = alpha_model.generate_rebalance_trades_and_triggers(
        position_manager,
        min_trade_threshold=75.0,
        individual_rebalance_min_threshold=75.0,
        sell_rebalance_min_threshold=75.0,
    )
    signal = alpha_model.get_signal_by_pair(hypercore_vault_pair)
    buy_signal = alpha_model.get_signal_by_pair(weth_usdc)
    assert signal is not None
    assert buy_signal is not None

    # 3. Full-close intent bypasses the softbands; the unrelated buy stays suppressed.
    assert len(trades) == 1
    assert trades[0].is_sell()
    assert trades[0].other_data["hypercore_max_redemption_usd"] == "50.0"
    assert TradingPairSignalFlags.full_close_softband_bypassed in signal.flags
    assert signal.other_data["full_close_softband_bypassed"] is True
    assert buy_signal.position_adjust_ignored is True
    assert buy_signal.position_adjust_usd == 0.0
    assert buy_signal.position_adjust_quantity == 0.0


def test_alpha_model_compares_hypercore_sell_dust_in_share_units(
    start_ts: datetime.datetime,
    strategy_universe: TradingStrategyUniverse,
    pricing_model: BacktestPricing,
    usdc: AssetIdentifier,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Check Hypercore sell dust converts its USD boundary to vault share units.

    1. Create a high-share-price Hypercore position that needs a small rebalance sell.
    2. Keep the USD sell above the configured sell threshold and above the converted share dust boundary.
    3. Verify the alpha model creates the reduction instead of treating USD as a share quantity.
    """
    state = State()
    hypercore_vault_pair = _create_hypercore_position_for_rebalance_test(
        state,
        start_ts,
        usdc,
        last_token_price=60.0,
    )

    # 1. Create a high-share-price Hypercore position that needs a small rebalance sell.
    position_manager = PositionManager(
        start_ts + datetime.timedelta(days=1),
        strategy_universe.data_universe,
        state,
        pricing_model,
    )
    _patch_hypercore_pricing(monkeypatch, pricing_model, hypercore_vault_pair)
    monkeypatch.setattr(
        pricing_model,
        "check_redemption",
        lambda ts, pair, **kwargs: RedemptionCheckResult(
            timestamp=ts,
            stage=kwargs["stage"],
            can_redeem=True,
            pair_ticker=pair.get_ticker(),
            vault_address=pair.pool_address,
            safe_address="0x0000000000000000000000000000000000000abc",
            max_withdrawable=None,
            max_redemption=None,
            message="Hypercore sell is redeemable",
        ),
    )

    alpha_model = AlphaModel(timestamp=position_manager.timestamp)
    alpha_model.set_signal(hypercore_vault_pair, 1.0)
    alpha_model.select_top_signals(count=5)
    alpha_model.assign_weights(method=weight_passthrouh)
    alpha_model.normalise_weights(max_weight=1.0)
    alpha_model.update_old_weights(state.portfolio, ignore_credit=False)
    alpha_model.calculate_target_positions(position_manager, investable_equity=2958.0)

    # 2. At 60 USD/share, a 2 USD dust boundary is only 0.033 shares, not 2 shares.
    trades = alpha_model.generate_rebalance_trades_and_triggers(
        position_manager,
        min_trade_threshold=0.01,
        individual_rebalance_min_threshold=10.0,
        sell_rebalance_min_threshold=10.0,
    )

    signal = alpha_model.get_signal_by_pair(hypercore_vault_pair)
    assert signal is not None

    # 3. Verify the valid 0.7-share reduction is not skipped as dust.
    assert len(trades) == 1
    assert trades[0].is_sell()
    assert signal.position_adjust_usd == pytest.approx(-42.0)
    assert signal.position_adjust_quantity == pytest.approx(-0.7)
    assert TradingPairSignalFlags.individual_trade_quantity_too_small not in signal.flags


def test_alpha_model_uses_capped_hypercore_cash_release_for_buy_checks(
    start_ts: datetime.datetime,
    strategy_universe: TradingStrategyUniverse,
    pricing_model: BacktestPricing,
    aave_usdc: TradingPairIdentifier,
    usdc: AssetIdentifier,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Check same-cycle cash planning uses capped Hypercore cash release, not marked value reduction.

    1. Create a profitable Hypercore position and a second buy signal competing for the released cash.
    2. Apply safety headroom to the Hypercore cap so its released cash is smaller than the buy that follows in the same cycle.
    3. Verify check_enough_cash() fails against the safety-adjusted reserve instead of the larger marked-value reduction.
    """
    state = State()
    hypercore_vault_pair = _create_hypercore_position_for_rebalance_test(state, start_ts, usdc)

    # 1. Create a profitable Hypercore position and a second buy signal competing for the released cash.
    position_manager = PositionManager(
        start_ts + datetime.timedelta(days=1),
        strategy_universe.data_universe,
        state,
        pricing_model,
    )
    _patch_hypercore_pricing(monkeypatch, pricing_model, hypercore_vault_pair)
    monkeypatch.setattr(
        pricing_model,
        "check_redemption",
        lambda ts, pair, **kwargs: RedemptionCheckResult(
            timestamp=ts,
            stage=kwargs["stage"],
            can_redeem=True,
            pair_ticker=pair.get_ticker(),
            vault_address=pair.pool_address,
            safe_address="0x0000000000000000000000000000000000000abc",
            max_withdrawable=10.0,
            max_redemption=10.0,
            message="Hypercore sell is partially redeemable",
        ),
    )

    alpha_model = AlphaModel(timestamp=position_manager.timestamp)
    alpha_model.set_signal(hypercore_vault_pair, 2.0)
    alpha_model.set_signal(aave_usdc, 1.0)
    alpha_model.select_top_signals(count=5)
    alpha_model.assign_weights(method=weight_passthrouh)
    alpha_model.normalise_weights(max_weight=1.0)
    alpha_model.update_old_weights(state.portfolio, ignore_credit=False)
    alpha_model.calculate_target_positions(position_manager, investable_equity=45.0)

    # 2. Apply safety headroom to the Hypercore cap so its released cash is smaller than the buy that follows in the same cycle.
    trades = alpha_model.generate_rebalance_trades_and_triggers(
        position_manager,
        min_trade_threshold=0.01,
        individual_rebalance_min_threshold=0.01,
        sell_rebalance_min_threshold=0.01,
    )

    hypercore_sell = next(t for t in trades if t.pair == hypercore_vault_pair)
    aave_buy = next(t for t in trades if t.pair == aave_usdc)

    # 3. Verify check_enough_cash() fails against the safety-adjusted reserve instead of the larger marked-value reduction.
    assert hypercore_sell.planned_reserve == Decimal("8.50")
    assert aave_buy.planned_reserve == Decimal("15")
    with pytest.raises(NotEnoughCasForBuys):
        position_manager.check_enough_cash(trades)


def test_generic_pricing_delegates_check_redemption_with_diagnostics(
    strategy_universe: TradingStrategyUniverse,
    pricing_model: BacktestPricing,
    start_ts: datetime.datetime,
    usdc: AssetIdentifier,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """GenericPricing must delegate check_redemption to the route so that
    carry-forward diagnostics propagate to collect_blocked_redemption_results.

    1. Build a GenericPricing that routes vault pairs to a mock Hypercore pricing model.
    2. Use GenericPricing in a PositionManager and run carry_forward_non_redeemable_positions.
    3. Verify collect_blocked_redemption_results returns the rich result with reason_code intact.
    """
    from tradeexecutor.strategy.generic.generic_pricing_model import GenericPricing
    from tradeexecutor.strategy.generic.pair_configurator import PairConfigurator
    from tradeexecutor.strategy.redemption import collect_blocked_redemption_results

    hypercore_vault_pair = TradingPairIdentifier(
        base=AssetIdentifier(1, "0x1234567890123456789012345678901234567890", "pmalt", 18),
        quote=usdc,
        pool_address="0x1234567890123456789012345678901234567891",
        exchange_address="0x1234567890123456789012345678901234567892",
        internal_id=100,
        kind=TradingPairKind.vault,
        fee=0,
    )
    hypercore_vault_pair.other_data["vault_protocol"] = "hypercore"

    # 1. Build a GenericPricing that routes vault pairs to a mock Hypercore pricing model.
    class MockHypercorePricing:
        """Mimics HypercoreVaultPricing returning a rich blocked result."""

        def get_mid_price(self, ts, pair):
            return 1.0

        def check_redemption(self, ts, pair, *, stage=RedemptionCheckStage.unknown, position=None):
            return RedemptionCheckResult(
                timestamp=ts,
                stage=stage,
                can_redeem=False,
                reason_code=RedemptionBlockReason.user_lockup_not_expired,
                pair_ticker=pair.get_ticker(),
                vault_address=pair.pool_address,
                safe_address="0x0000000000000000000000000000000000000abc",
                position_recorded_lockup_expires_at=datetime.datetime(2022, 1, 3),
                user_lockup_expires_at=datetime.datetime(2022, 1, 3),
                message="Hypercore user lockup has not expired yet",
                max_redemption=0.0,
            )

    mock_hypercore = MockHypercorePricing()

    class MockConfigurator(PairConfigurator):
        """Routes vault pairs to the mock Hypercore pricing model."""

        def __init__(self):
            pass

        def get_pricing(self, pair):
            return mock_hypercore

        def get_supported_routers(self):
            return set()

        def match_router(self, pair):
            return None

        def create_config(self, routing_id, **kwargs):
            return None

    generic_pricing = GenericPricing(MockConfigurator())

    state = State()
    state.portfolio.reserves = {
        usdc: ReservePosition(
            asset=usdc,
            quantity=Decimal(2500),
            last_sync_at=start_ts,
            reserve_token_price=USDollarAmount(1.0),
            last_pricing_at=start_ts,
            initial_deposit=Decimal(2500),
        )
    }

    locked_position = TradingPosition(
        position_id=1,
        opened_at=start_ts,
        pair=hypercore_vault_pair,
        last_pricing_at=start_ts,
        last_token_price=USDollarPrice(1.0),
        last_reserve_price=USDollarPrice(1.0),
        reserve_currency=usdc,
    )
    locked_trade = TradeExecution(
        trade_id=1,
        position_id=1,
        trade_type=TradeType.rebalance,
        pair=hypercore_vault_pair,
        opened_at=start_ts,
        planned_quantity=Decimal(5000),
        executed_quantity=Decimal(5000),
        planned_price=USDollarPrice(1.0),
        executed_price=USDollarPrice(1.0),
        lp_fees_estimated=USDollarAmount(0),
        planned_reserve=USDollarAmount(5000),
        executed_reserve=USDollarAmount(5000),
        executed_at=start_ts,
        reserve_currency=usdc,
    )
    locked_position.trades[1] = locked_trade
    state.portfolio.open_positions = {1: locked_position}

    # 2. Use GenericPricing in a PositionManager and run carry_forward_non_redeemable_positions.
    position_manager = PositionManager(
        start_ts + datetime.timedelta(days=1),
        strategy_universe.data_universe,
        state,
        generic_pricing,
    )
    alpha_model = AlphaModel(timestamp=position_manager.timestamp)
    locked_value = alpha_model.carry_forward_non_redeemable_positions(position_manager)
    alpha_model.select_top_signals(count=5)

    # 3. Verify collect_blocked_redemption_results returns the rich result with reason_code.
    assert locked_value == pytest.approx(5000.0)
    locked_signal = alpha_model.get_signal_by_pair(hypercore_vault_pair)
    assert locked_signal is not None
    assert TradingPairSignalFlags.cannot_redeem in locked_signal.flags
    assert len(locked_signal.redemption_check_results) == 1
    assert locked_signal.redemption_check_results[0].reason_code == RedemptionBlockReason.user_lockup_not_expired
    assert locked_signal.redemption_check_results[0].safe_address == "0x0000000000000000000000000000000000000abc"
    assert locked_signal.redemption_check_results[0].stage == RedemptionCheckStage.carry_forward

    blocked_results = collect_blocked_redemption_results(alpha_model.signals)
    assert len(blocked_results) == 1
    assert blocked_results[0].reason_code == RedemptionBlockReason.user_lockup_not_expired
    assert blocked_results[0].message == "Hypercore user lockup has not expired yet"


def test_analyse_missed_vault_deposit_redemption_events(start_ts: datetime.datetime) -> None:
    """Check missed vault deposit and redemption event analysis table.

    1. Store compact missed vault events for two strategy cycles.
    2. Build the missed event analysis table from state visualisation calculations.
    3. Verify deposit and redemption counts and US dollar sums are grouped by vault name.
    """
    state = State()

    # 1. Store compact missed vault events for two strategy cycles.
    state.visualisation.add_calculations(
        start_ts,
        {
            "missed_vault_events": [
                {
                    "vault_name": "Vault A",
                    "event_type": "deposit",
                    "missed_usd": 100.0,
                },
                {
                    "vault_name": "Vault A",
                    "event_type": "redemption",
                    "missed_usd": 40.0,
                },
            ],
        },
    )
    state.visualisation.add_calculations(
        start_ts + datetime.timedelta(days=1),
        {
            "missed_vault_events": [
                {
                    "vault_name": "Vault A",
                    "event_type": "deposit",
                    "missed_usd": 25.0,
                },
                {
                    "vault_name": "Vault B",
                    "event_type": "redemption",
                    "missed_usd": 300.0,
                },
            ],
        },
    )

    # 2. Build the missed event analysis table from state visualisation calculations.
    df = analyse_missed_vault_deposit_redemption_events(state)

    # 3. Verify deposit and redemption counts and US dollar sums are grouped by vault name.
    rows = df.set_index("Vault name").to_dict("index")
    assert rows["Vault A"]["Missed deposit count"] == 2
    assert rows["Vault A"]["Missed deposit US dollar"] == pytest.approx(125.0)
    assert rows["Vault A"]["Missed redemption count"] == 1
    assert rows["Vault A"]["Missed redemption US dollar"] == pytest.approx(40.0)
    assert rows["Vault B"]["Missed deposit count"] == 0
    assert rows["Vault B"]["Missed deposit US dollar"] == pytest.approx(0.0)
    assert rows["Vault B"]["Missed redemption count"] == 1
    assert rows["Vault B"]["Missed redemption US dollar"] == pytest.approx(300.0)


def test_analyse_missed_vault_deposit_redemption_event_timeline(start_ts: datetime.datetime) -> None:
    """Check missed vault event timeline analysis and currency table formatting.

    1. Store compact missed vault events for two strategy cycles.
    2. Build the missed event timeline from state visualisation calculations.
    3. Verify events are grouped by cycle, vault, and event type.
    4. Format the summary table and verify dollar values are rendered as currency.
    """
    state = State()

    # 1. Store compact missed vault events for two strategy cycles.
    state.visualisation.add_calculations(
        start_ts,
        {
            "missed_vault_events": [
                {
                    "vault_name": "Vault A",
                    "event_type": "deposit",
                    "missed_usd": 1000.0,
                },
                {
                    "vault_name": "Vault A",
                    "event_type": "deposit",
                    "missed_usd": 250.0,
                },
            ],
        },
    )
    state.visualisation.add_calculations(
        start_ts + datetime.timedelta(days=1),
        {
            "missed_vault_events": [
                {
                    "vault_name": "Vault B",
                    "event_type": "redemption",
                    "missed_usd": 300.0,
                },
            ],
        },
    )

    # 2. Build the missed event timeline from state visualisation calculations.
    timeline_df = analyse_missed_vault_deposit_redemption_event_timeline(state)

    # 3. Verify events are grouped by cycle, vault, and event type.
    rows = timeline_df.set_index(["Timestamp", "Event type", "Vault name"]).to_dict("index")
    deposit_row = rows[(pd.Timestamp(start_ts), "deposit", "Vault A")]
    redemption_row = rows[(pd.Timestamp(start_ts + datetime.timedelta(days=1)), "redemption", "Vault B")]
    assert deposit_row["Missed event count"] == 2
    assert deposit_row["Missed US dollar"] == pytest.approx(1250.0)
    assert redemption_row["Missed event count"] == 1
    assert redemption_row["Missed US dollar"] == pytest.approx(300.0)

    # 4. Format the summary table and verify dollar values are rendered as currency.
    summary_df = analyse_missed_vault_deposit_redemption_events(state)
    html = format_missed_vault_deposit_redemption_events(summary_df).to_html()
    assert "$1,250.00" in html
    assert "$300.00" in html
    assert "1.250000e+03" not in html


def test_calculate_unallocatable_signal_weights(start_ts: datetime.datetime) -> None:
    """Check blocked allocation weights are retained across strategy cycles."""
    state = State()
    state.visualisation.add_calculations(
        start_ts,
        {
            "unallocatable_signals": [
                {
                    "asset_label": "Vault A",
                    "unallocatable_weight": 0.25,
                },
            ],
        },
    )
    state.visualisation.add_calculations(
        start_ts + datetime.timedelta(days=1),
        {
            "unallocatable_signals": [
                {
                    "asset_label": "Vault B",
                    "unallocatable_weight": 0.10,
                },
            ],
        },
    )

    weights = calculate_unallocatable_signal_weights(state)

    assert weights.loc[(pd.Timestamp(start_ts), "Vault A")] == pytest.approx(0.25)
    assert weights.loc[(pd.Timestamp(start_ts), "Vault B")] == pytest.approx(0.0)
    assert weights.loc[(pd.Timestamp(start_ts + datetime.timedelta(days=1)), "Vault A")] == pytest.approx(0.0)
    assert weights.loc[(pd.Timestamp(start_ts + datetime.timedelta(days=1)), "Vault B")] == pytest.approx(0.10)


def test_update_old_weights_reads_position_value_once(
    single_asset_portfolio: Portfolio,
    weth_usdc: TradingPairIdentifier,
    monkeypatch,
):
    """update_old_weights() should reuse the computed position value within the method."""
    position = single_asset_portfolio.open_positions[1]
    original_get_value = position.get_value
    calls = {"get_value": 0}

    def get_value_wrapper():
        calls["get_value"] += 1
        return original_get_value()

    monkeypatch.setattr(position, "get_value", get_value_wrapper)

    alpha_model = AlphaModel(timestamp=position.opened_at)
    alpha_model.set_signal(weth_usdc, 1.0)
    alpha_model.update_old_weights(single_asset_portfolio)

    signal = alpha_model.get_signal_by_pair(weth_usdc)
    assert signal is not None
    assert signal.old_weight == pytest.approx(1.0)
    assert signal.old_value == pytest.approx(original_get_value())
    assert calls["get_value"] == 1


def test_alpha_model_no_trade_band_sell_does_not_fund_buy(
    single_asset_portfolio: Portfolio,
    strategy_universe: TradingStrategyUniverse,
    pricing_model: BacktestPricing,
    weth_usdc: TradingPairIdentifier,
    aave_usdc: TradingPairIdentifier,
    start_ts: datetime.datetime,
):
    """A band-suppressed sell emits no trade and does not fund same-cycle buys.

    The no-trade band runs between target calculation and trade generation. A
    suppressed sell must leave no trace in the later stages: no trade, and no
    proceeds counted by the synchronous cash cap when it sizes buys.

    1. Hold $500 cash and about $158 of WETH; target WETH $150 and AAVE $600.
    2. Apply a 15% target-relative band: the $8.65 WETH trim is inside its $22.50 band.
    3. Generate trades with the synchronous cash cap.
    4. Only the AAVE buy is emitted, sized to the cash alone.
    """
    # 1. Hold $500 cash and about $158 of WETH; target WETH $150 and AAVE $600.
    state = State(portfolio=single_asset_portfolio)
    position_manager = PositionManager(
        start_ts + datetime.timedelta(days=1),
        strategy_universe.data_universe,
        state,
        pricing_model,
    )
    alpha_model = AlphaModel(start_ts + datetime.timedelta(days=1))
    alpha_model.set_signal(weth_usdc, 0.2)
    alpha_model.set_signal(aave_usdc, 0.8)
    alpha_model.select_top_signals(9999)
    alpha_model.assign_weights(method=weight_passthrouh)
    alpha_model.normalise_weights()
    alpha_model.update_old_weights(state.portfolio)
    alpha_model.calculate_target_positions(position_manager, 750.0)
    weth_signal = alpha_model.get_signal_by_pair(weth_usdc)
    aave_signal = alpha_model.get_signal_by_pair(aave_usdc)
    assert weth_signal.position_adjust_usd == pytest.approx(150.0 - weth_signal.old_value)
    assert -22.5 < weth_signal.position_adjust_usd < 0

    # 2. Apply a 15% target-relative band: the $8.65 WETH trim is inside its $22.50 band.
    suppressed = alpha_model.apply_no_trade_band(NoTradeBandPolicy(default=NoTradeBandRule(pct=0.15)))
    assert suppressed == [weth_signal]
    assert TradingPairSignalFlags.inside_no_trade_band in weth_signal.flags

    # 3. Generate trades with the synchronous cash cap.
    trades = alpha_model.generate_rebalance_trades_and_triggers(
        position_manager,
        cap_buys_to_sync_cash=True,
        sync_cash_headroom_usd=0.5,
    )

    # 4. Only the AAVE buy is emitted, sized to the cash alone.
    assert [t.pair for t in trades] == [aave_usdc]
    assert trades[0].is_buy()
    assert TradingPairSignalFlags.capped_by_sync_cash in aave_signal.flags
    assert trades[0].get_planned_value() == pytest.approx(499.5, rel=1e-3)
