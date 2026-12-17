"""Equity curve charts."""

from plotly.graph_objects import Figure

from tradeexecutor.strategy.chart.definition import ChartInput
from tradeexecutor.analysis.multi_asset_benchmark import (
    DEFAULT_BENCHMARK_ASSETS,
    get_benchmark_data,
    get_benchmark_window,
)
from tradeexecutor.visual.benchmark import visualise_equity_curve_benchmark
from tradeexecutor.visual.equity_curve import calculate_equity_curve, calculate_returns, visualise_equity_curve
from matplotlib.figure import Figure as MatplotlibFigure

def equity_curve(
    input: ChartInput,
    max_benchmark_count=4,
    benchmark_token_symbols: list[str] | None = None,
) -> Figure:
    """Render equity curve for the strategy.

    The live Coinbase comparison starts with the first funded valuation.
    Later deposits and withdrawals affect strategy equity. The benchmark
    remains a buy-and-hold investment of the initial amount.

    :param max_benchmark_count:
        Max number of benchmark assets

    :param benchmark_token_symbols:
        What tokens we wish to show in the equity curve as a benchmark.

        Use the configured daily benchmark or prices from the strategy universe.

    :return:
        Equity curve figure
    """
    state = input.state
    strategy_universe = input.strategy_universe

    if benchmark_token_symbols is None:
        benchmark_token_symbols = DEFAULT_BENCHMARK_ASSETS

    if not state.stats.portfolio:
        return Figure().add_annotation(text="Waiting for the first portfolio valuation", showarrow=False)

    start_at, end_at, initial_cash = get_benchmark_window(state, strategy_universe)
    if initial_cash is None:
        initial_cash = state.portfolio.get_initial_cash()
    benchmark_indexes = get_benchmark_data(
        strategy_universe,
        cumulative_with_initial_cash=initial_cash,
        max_count=max_benchmark_count,
        start_at=start_at,
        interesting_assets=benchmark_token_symbols,
        end_at=end_at,
    )

    fig = visualise_equity_curve_benchmark(
        state=state,
        start_at=start_at,
        end_at=end_at,
        benchmark_indexes=benchmark_indexes,
        height=800,
        log_y=True,
    )
    return fig


def equity_curve_with_drawdown(
    input: ChartInput,
) -> MatplotlibFigure:
    """Equity curve with drawdown.

    - Render the backtesting or live trade equity curve based on the state

    :return:
        Matplotlib figure
    """
    state = input.state
    curve = calculate_equity_curve(state)
    returns = calculate_returns(curve)
    fig = visualise_equity_curve(returns)
    return fig
