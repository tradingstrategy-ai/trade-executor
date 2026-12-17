"""Calculate portfolio benchmark tables for multiple assets side-by-side.

"""
import datetime
import logging
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from eth_defi.compat import native_datetime_utc_now
from eth_defi.vault_report.benchmarks import fetch_crypto_prices
from tradeexecutor.analysis.advanced_metrics import (
    AdvancedMetricsMode, calculate_advanced_metrics)
from tradeexecutor.analysis.curve import DEFAULT_BENCHMARK_COLOURS, CurveType
from tradeexecutor.state.identifier import TradingPairIdentifier
from tradeexecutor.state.state import State
from tradeexecutor.state.types import USDollarAmount
from tradeexecutor.strategy.trading_strategy_universe import (
    TradingStrategyUniverse, translate_trading_pair)
from tradeexecutor.visual.equity_curve import (calculate_equity_curve,
                                               calculate_returns,
                                               resample_returns)
from tradingstrategy.timebucket import TimeBucket
from tradingstrategy.types import TokenSymbol

logger = logging.getLogger(__name__)

#: Set this key in TradingStrategyUniverse.other_data to ("ETH" or "BTC", cache directory).
COINBASE_BENCHMARK_KEY = "coinbase_benchmark"

#: What is the priority of buy-and-hold assets to shown in the benchmarks
DEFAULT_BENCHMARK_ASSETS = (
    "BTC",
    "WBTC",
    "WBTC.e",  # Avalanche
    "cbBTC",  # Coinbase
    "ETH",
    "WETH",
    "WETH.e",  # Avalanche
    "WMATIC",
    "MATIC",
    "ARB",
    "WARB",
    "SOL",
    "WSOL",
    "WAVAX",
    "WBNB",
)


def _find_benchmark_pair(strategy_universe: TradingStrategyUniverse, token_symbol: TokenSymbol) -> TradingPairIdentifier | None:
    """Try to find the price series for our comparison asset in the trading universe."""
    for dex_pair in strategy_universe.data_universe.pairs.iterate_pairs():
        pair = translate_trading_pair(dex_pair)
        if pair.base.token_symbol == token_symbol:
            return pair

    return None


def get_benchmark_window(
    state: State,
    strategy_universe: TradingStrategyUniverse,
) -> tuple[datetime.datetime | None, datetime.datetime | None, USDollarAmount | None]:
    """Return the report start, end and any live starting equity.

    A live portfolio can be funded after creation and valued between trading
    cycles. Anchor the daily comparison to those valuations. Without a funded
    sample there is no start price to compare against.
    """
    if state.backtest_data is None and COINBASE_BENCHMARK_KEY in strategy_universe.other_data:
        samples = state.stats.portfolio
        first = next((sample for sample in samples if sample.total_equity > 0), None)
        if first is None:
            return None, None, None
        return first.calculated_at, samples[-1].calculated_at, first.total_equity

    start_at, end_at = state.get_trading_time_range()
    return start_at, end_at, None


def _completed_days(start_at: datetime.datetime, end_at: datetime.datetime | None) -> pd.DatetimeIndex:
    """Return UTC candle dates, excluding the current day and the report end day."""
    today = pd.Timestamp(native_datetime_utc_now()).normalize()
    end_day = min(pd.Timestamp(end_at).normalize(), today) if end_at is not None else today
    return pd.date_range(pd.Timestamp(start_at).normalize(), end_day, freq="D", inclusive="left")


def _load_coinbase_benchmark(
    symbol: str,
    cache_dir: Path,
    start_at: pd.Timestamp | None,
    end_at: pd.Timestamp | None,
) -> pd.Series | None:
    """Read daily USD closes for ETH or BTC, indexed by UTC candle date.

    :py:func:`eth_defi.vault_report.benchmarks.fetch_crypto_prices` caches
    each product and date range as CSV and allows five seconds per request
    here. Omit the comparison if the cache or download cannot supply a
    positive, finite close for every completed day.
    """
    if start_at is None:
        logger.info("Skipping %s benchmark because the report start is unknown", symbol)
        return None

    days = _completed_days(start_at, end_at)
    if len(days) < 2:
        logger.info("Skipping %s benchmark because the report has fewer than two completed days", symbol)
        return None

    try:
        prices = fetch_crypto_prices(symbol, days[0], days[-1], cache_dir, timeout=5)
        if prices is not None:
            prices = prices.reindex(days).astype(float)
            if (np.isfinite(prices) & prices.gt(0)).all():
                return prices
    except (OSError, ValueError, TypeError, IndexError, KeyError) as exc:
        logger.warning("Skipping %s benchmark because its prices could not be read: %s", symbol, exc)
        return None

    logger.warning("Skipping %s benchmark because daily closes are missing or invalid", symbol)
    return None


def get_benchmark_data(
    strategy_universe: TradingStrategyUniverse,
    max_count=2,
    interesting_assets=DEFAULT_BENCHMARK_ASSETS,
    cumulative_with_initial_cash: USDollarAmount =0.0,
    asset_colours=DEFAULT_BENCHMARK_COLOURS,
    start_at: pd.Timestamp | None = None,
    include_price_series=False,
    end_at: pd.Timestamp | None = None,
) -> pd.DataFrame | tuple[pd.DataFrame, pd.DataFrame]:
    """Get returns series for benchmark assets from the universe or Coinbase.

    A universe with ``COINBASE_BENCHMARK_KEY`` uses only its configured
    symbol, when requested. Other universes use their own trading pairs.

    To be used with :py:func:`compare_multiple_portfolios` and :py:func:`tradeexecutor.visual.benchmark.visualise_equity_curve_benchmark`.

    Example:

    .. code-block:: python

        from tradeexecutor.analysis.multi_asset_benchmark import get_benchmark_data
        from tradeexecutor.visual.benchmark import visualise_equity_curve_benchmark

        benchmark_indexes = get_benchmark_data(
            strategy_universe,
            cumulative_with_initial_cash=state.portfolio.get_initial_cash()
        )

        fig = visualise_equity_curve_benchmark(
            name=state.name,
            portfolio_statistics=state.stats.portfolio,
            all_cash=state.portfolio.get_initial_cash(),
            benchmark_indexes=benchmark_indexes,
            height=800,
            log_y=False,
        )

        fig.show()

    :param max_count:
        Return this many benchmark series

    :param interesting_assets:
        Choose to benchmark from these.

        Pair lookup also supports wrapped tokens.

    :param cumulative_with_initial_cash:
        Get cumulative returns instead of daily returns.

        Set to the cumulative initial cash value.

    :param include_price_series:
        Include price series for the comparison.

        Changes return type.

    :param start_at:
        Report start in naive UTC. Required for Coinbase comparisons.

    :param end_at:
        Report end in naive UTC. Only used for Coinbase daily benchmarks.

    :return:
        DataFrame with returns series for each asset.

        Each series has colour and name metadata added to the `series.attr`.
    """

    benchmark_assets: dict[str, TradingPairIdentifier | None] = {}
    if COINBASE_BENCHMARK_KEY in strategy_universe.other_data:
        symbol, cache_dir = strategy_universe.other_data[COINBASE_BENCHMARK_KEY]
        if symbol in interesting_assets and max_count > 0:
            benchmark_assets[symbol] = None
    else:
        for asset in interesting_assets:
            pair = _find_benchmark_pair(strategy_universe, asset)
            if pair:
                unwrapped_name = asset[1:] if asset.startswith("W") else asset
                benchmark_assets[unwrapped_name] = pair
                if len(benchmark_assets) >= max_count:
                    break

    df = pd.DataFrame()

    # Check that we have a good source for daily returns
    # If we have only weekly candles we cannot really calculate daily returns
    # and will get funny results. In this case, check the availability
    # of resampling price series from stop loss backtesting data.
    candle_source = None
    candle_source_freq = None
    if strategy_universe.data_universe.time_bucket > TimeBucket.d1:
        # Check if we can use stop loss data
        if strategy_universe.backtest_stop_loss_time_bucket:
            if strategy_universe.backtest_stop_loss_time_bucket <= TimeBucket.d1:
                candle_source = strategy_universe.backtest_stop_loss_candles
                candle_source_freq = strategy_universe.backtest_stop_loss_time_bucket

    else:
        candle_source = strategy_universe.data_universe.candles
        candle_source_freq = strategy_universe.data_universe.time_bucket

    price_data = pd.DataFrame()
    for name, pair in benchmark_assets.items():
        if pair is None:
            price_series = _load_coinbase_benchmark(
                name, cache_dir, start_at, end_at or strategy_universe.data_load_end_at,
            )
            if price_series is None:
                continue
            price_freq = TimeBucket.d1
        else:
            assert candle_source, (
                "Could not find daily or shorter candles for the benchmark. "
                f"Candle time bucket: {strategy_universe.data_universe.time_bucket}. "
                f"Stop-loss candle time bucket: {strategy_universe.backtest_stop_loss_time_bucket}."
            )
            pair_data = candle_source.get_candles_by_pair(pair.internal_id)
            if pair_data is None:
                continue
            price_series = pair_data["close"]
            if start_at:
                price_series = price_series.loc[start_at:]
            price_freq = candle_source_freq

        price_data[name] = price_series

        assert len(price_series.dropna()) != 0, f"Failed to read benchmark price series for {name}: {pair}"
        if isinstance(price_series.index, pd.MultiIndex):
            index_fixed_series = pd.Series(data=price_series.values, index=price_series.index.get_level_values(1))
        else:
            index_fixed_series = price_series

        if price_freq == TimeBucket.d1:
            daily_returns = index_fixed_series.pct_change()
            if pair is None:
                daily_returns.iloc[0] = 0.0
        elif price_freq < TimeBucket.d1:
            daily_returns = index_fixed_series.resample("D").ffill().pct_change()
        else:
            raise NotImplementedError("Cannot correctly fill in the data")

        if cumulative_with_initial_cash:
            cumulative_returns = (1 + daily_returns).cumprod()
            equity_curve = cumulative_returns * cumulative_with_initial_cash
            if pair is None:
                # A daily close becomes observable at the next UTC midnight.
                equity_curve.index = equity_curve.index + pd.Timedelta(days=1)

            # Merge df and equity_curve_df with an outer join
            # since indexes can differ
            equity_curve_df = equity_curve.to_frame(name=name)
            df = df.merge(equity_curve_df, left_index=True, right_index=True, how='outer')

            df[name] = equity_curve
        else:
            df[name] = daily_returns
            
    # reassign attrs after merge since they are lost
    for column in df.columns:
        name = df[column].name
        if cumulative_with_initial_cash:
            df[name].attrs["name"] = name
            df[name].attrs["colour"] = asset_colours.get(name)
            df[name].attrs["returns_series_type"] = "cumulative_returns"
            df[name].attrs["curve"] = CurveType.equity
        else:
            df[name].attrs["returns_series_type"] = "daily_returns"
            df[name].attrs["period"] = "D"
            df[name].attrs["curve"] = CurveType.returns

    if include_price_series:
        return df, price_data

    return df


def compare_multiple_portfolios(
    portfolios: pd.DataFrame,
    indexes: pd.DataFrame | None = None,
    mode: AdvancedMetricsMode=AdvancedMetricsMode.full,
    periods_per_year=365,
    display=False,
) -> pd.DataFrame:
    """Compare multiple portfolios.

    - Assets against each other: BTC vs. ETH

    - Strategy against index: Strategy vs. BTC

    - Multiple assets in the same table: Strategt vs. BTC vs. ETH

    :param portfolios:
        A DataFrame of different daily series of actively trading portfolios.

        See :py:func:`tradeexecutor.visual.equity_curve.calculate_returns`.

        Each portfolio must have the returns series for the same time period,
        time periods are not matched.

    :param indexes:
        A DataFrame of different daily returns passive buy and hold indexes.

    :return:
        QuantStats comparison of all different returns.
    """

    result_table = pd.DataFrame()

    assert len(portfolios.columns) + len(indexes.columns) >= 1, f"Need at least one portfolios to benchmark: {portfolios.columns}, {indexes.columns}"

    for name, portfolio_series in portfolios.items():
        metrics = calculate_advanced_metrics(
            portfolio_series,
            mode=mode,
            periods_per_year=periods_per_year,
            convert_to_daily=False,
            display=display,
        )
        assert "Strategy" in metrics.columns, f"We got {metrics.columns}"
        result_table[name] = metrics["Strategy"]
        last_series = portfolio_series

    # Add benchmark indexes to the result table
    for name, index_series in indexes.items():
        metrics = calculate_advanced_metrics(
            last_series,
            benchmark=index_series,
            mode=mode,
            periods_per_year=periods_per_year,
            convert_to_daily=False,
            display=display,
        )
        result_table[name] = metrics["Benchmark"]

    return result_table


def compare_strategy_backtest_to_multiple_assets(
    state: State | None,
    strategy_universe: TradingStrategyUniverse,
    returns: pd.Series | None = None,
    display=False,
    asset_count=3,
    verbose=True,
    interesting_assets=DEFAULT_BENCHMARK_ASSETS,
    clip_to_trades=False,
) -> pd.DataFrame:
    """Backtest comparison of strategy against buy and hold assets.

    Backtests start at :py:meth:`State.mark_ready` when available.
    Live Coinbase comparisons use the first funded valuation. Subsequent
    deposits and withdrawals still affect raw equity returns.

    :param state:
        Needed to extract the trust decidable backtesting range

    :param clip_to_trades:
        Remove any periods of backtesting at start and end when trades were not made

    :return:
        DataFrame with QuantStats results.

        One column for strategy and for each benchmark asset we have loaded in the strategy universe.
    """

    if verbose:
        if strategy_universe.data_universe.time_bucket >= TimeBucket.d7:
            print("Some of the performance metrics might be incorrect for the strategy, because the trading time frame is longer than 1 day")

    start_at, end_at, live_equity = get_benchmark_window(state, strategy_universe) if state else (None, None, None)
    if returns is None:
        assert state, "State must be given if no returns are given"
        equity = calculate_equity_curve(state)
        if live_equity is not None:
            # Exclude the initial deposit from percentage returns.
            equity = equity.loc[start_at:]
        returns = calculate_returns(equity)

    daily_returns = resample_returns(returns, "D")

    if clip_to_trades:
        all_trades = list(state.portfolio.get_all_trades())
        if len(all_trades) >= 1:
            first_trade = all_trades[0]
            last_trade = all_trades[-1]
            daily_returns = daily_returns.loc[first_trade.executed_at : last_trade.executed_at]
            start_at = daily_returns.index[0]
            end_at = daily_returns.index[-1] + pd.Timedelta(days=1)

    benchmarks, price_data = get_benchmark_data(
        strategy_universe,
        max_count=asset_count,
        include_price_series=True,
        start_at=start_at,
        interesting_assets=interesting_assets,
        end_at=end_at,
    )

    if COINBASE_BENCHMARK_KEY in strategy_universe.other_data:
        # Keep the strategy period the same even if Coinbase is unavailable.
        if start_at is not None and end_at is not None:
            days = _completed_days(start_at, end_at)
            daily_returns = daily_returns.loc[daily_returns.index.intersection(days)]
            start_at = pd.Timestamp(start_at).normalize()
        if len(daily_returns) < 2:
            # QuantStats cannot annualise a single daily observation.
            return pd.DataFrame({"Strategy": {"Daily observations": len(daily_returns)}})

    portfolios = pd.DataFrame({"Strategy": daily_returns})

    table = compare_multiple_portfolios(
        portfolios=portfolios,
        indexes=benchmarks,
        display=display,
    )

    # Add start and end prices
    start_price = {"Strategy": pd.NA}
    end_price = {"Strategy": pd.NA}
    diff = {"Strategy": pd.NA}
    multiplier = {"Strategy": pd.NA}
    first_price_at = {"Strategy": pd.Timestamp(start_at) if start_at is not None else pd.NA}
    price_freq = {"Strategy": pd.NA}
    for asset_name, price_series in price_data.items():
        start_price[asset_name] = price_series.iloc[0]
        end_price[asset_name] = price_series.iloc[-1]
        diff[asset_name] = (end_price[asset_name] - start_price[asset_name]) / start_price[asset_name]
        multiplier[asset_name] = (end_price[asset_name] - start_price[asset_name]) / start_price[asset_name] + 1
        first_price_at[asset_name] = price_series.index[0]
        price_freq[asset_name] =  price_series.index[1] - price_series.index[0]

    index = ["Benchmark start", "Start price", "End price", "Price diff", "Multiplier X", "Candle freq"]

    with warnings.catch_warnings():
        # Inferring datetime64[ns] from data containing strings is deprecated and will be removed in a future version. To retain the old behavior explicitly pass Series(data, dtype=datetime64[ns])
        warnings.simplefilter(action='ignore', category=FutureWarning)

        prices_table = pd.DataFrame(
            [first_price_at, start_price, end_price, diff, multiplier, price_freq],
            index=index
        )

    prices_table = prices_table.map(lambda x: f"{x:.2f}" if isinstance(x, (float, np.float64)) else x)
    prices_table = prices_table.fillna("-")

    table = pd.concat([table, prices_table])

    return table

