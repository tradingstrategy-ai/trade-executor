"""Trade executor main loop.

TODO: This execution loop needs to be re-architect to two separate subclasses,

- One for backtesting

- One for live execution
"""

import logging
import datetime
import pickle
import random
import threading
from dataclasses import replace
from tempfile import TemporaryDirectory

from eth_defi.compat import native_datetime_utc_fromtimestamp, native_datetime_utc_now
from pathlib import Path
from queue import Queue
from typing import Optional, Callable, List, cast, Tuple

import pandas as pd
from apscheduler.events import EVENT_JOB_ERROR, EVENT_JOB_MAX_INSTANCES, EVENT_JOB_MISSED

from tradingstrategy.candle import GroupedCandleUniverse
from tradingstrategy.chain import ChainId
from tradingstrategy.client import BaseClient
from tradingstrategy.timebucket import TimeBucket

from tradeexecutor.analysis.pair import display_strategy_universe
from tradeexecutor.ethereum.nonce import refresh_hot_wallet_nonces
from tradeexecutor.cli.watchdog import create_watchdog_registry, register_worker, mark_alive, start_background_watchdog, \
    WatchdogMode
from tradeexecutor.state.metadata import Metadata
from tradeexecutor.state.types import Percent
from tradeexecutor.statistics.in_memory_statistics import refresh_run_state
from tradeexecutor.statistics.statistics_table import serialise_long_short_stats_as_json_table
from tradeexecutor.strategy.account_correction import UnexpectedAccountingCorrectionIssue
from tradeexecutor.state.trade import has_unresolved_hypercore_accounting
from tradeexecutor.strategy.dummy import DummyExecutionModel
from tradeexecutor.strategy.generic.generic_pricing_model import GenericPricing
from tradeexecutor.strategy.pandas_trader.decision_trigger import wait_for_universe_data_availability_jsonl
from tradeexecutor.strategy.pandas_trader.indicator import CreateIndicatorsProtocol
from tradeexecutor.strategy.pandas_trader.strategy_input import StrategyInputIndicators
from tradeexecutor.strategy.parameters import StrategyParameters
from tradeexecutor.strategy.routing import RoutingModel
from tradeexecutor.strategy.run_state import RunState
from tradeexecutor.strategy.strategy_cycle_trigger import StrategyCycleTrigger
from tradeexecutor.strategy.hypercore_data_availability import (
    HYPERCORE_CHAIN_ID,
    HYPERCORE_READINESS_WINDOW,
    calculate_hypercore_slot_schedule,
    fetch_current_hypercore_snapshot,
    hypercore_manifest_is_ready,
    poll_hypercore_decision_snapshot,
    next_hypercore_poll,
)
from tradeexecutor.strategy.strategy_module import CreateChartsProtocol, StrategyTickHookInput, StrategyTickHookProtocol
from tradeexecutor.strategy.valuation_update import update_position_valuations
from tradeexecutor.backtest.backtest_pricing import BacktestPricing
from tradeexecutor.state.state import State, BacktestData
from tradeexecutor.state.store import StateStore
from tradeexecutor.strategy.sync_model import SyncModel, UnconfirmedTreasurySync
from tradeexecutor.state.trade import TradeExecution
from tradeexecutor.state.validator import validate_state_serialisation
from tradeexecutor.statistics.core import update_statistics
from tradeexecutor.statistics.statistics_table import StatisticsTable
from tradeexecutor.strategy.approval import ApprovalModel
from tradeexecutor.strategy.description import StrategyExecutionDescription
from tradeexecutor.strategy.execution_model import ExecutionModel
from tradeexecutor.strategy.execution_context import ExecutionMode, ExecutionContext
from tradeexecutor.strategy.factory import StrategyFactory
from tradeexecutor.strategy.pricing_model import PricingModelFactory
from tradeexecutor.strategy.runner import StrategyRunner
from tradeexecutor.strategy.cycle import CycleDuration, snap_to_next_tick, snap_to_previous_tick, round_datetime_up
from tradeexecutor.strategy.trading_strategy_universe import TradingStrategyUniverse, TradingStrategyUniverseModel, create_vault_data_client
from tradeexecutor.strategy.universe_model import UniverseModel, StrategyExecutionUniverse, UniverseOptions
from tradeexecutor.strategy.valuation import ValuationModelFactory
from tradeexecutor.strategy.webhook_data import populate_webhook_run_state
from eth_defi.compat import native_datetime_utc_fromtimestamp, native_datetime_utc_now

try:
    from apscheduler.executors.pool import ThreadPoolExecutor
    from apscheduler.schedulers.blocking import BlockingScheduler
except ImportError:
    # apscheduler is only required in live trading,
    # not in backtesting
    pass

try:
    from tqdm_loggable.auto import tqdm
except ImportError:
    # tqdm_loggable is only available at the live execution,
    # but fallback to normal TQDM auto mode
    from tqdm.auto import tqdm

logger = logging.getLogger(__name__)


def load_latest_live_cycle_end(state: State) -> datetime.datetime | None:
    """Load the latest successful live cycle end timestamp from the persistent state."""

    latest_cycle_end = None

    if state.other_data is not None:
        latest_cycle_end = state.other_data.load_latest("decision_cycle_ended_at")

    if latest_cycle_end is not None:
        if isinstance(latest_cycle_end, str):
            latest_cycle_end = datetime.datetime.fromisoformat(latest_cycle_end)

        assert isinstance(latest_cycle_end, datetime.datetime), f"Unexpected live cycle end timestamp type: {type(latest_cycle_end)}"
        return latest_cycle_end

    if state.uptime.cycles_completed_at:
        latest_cycle = max(state.uptime.cycles_completed_at.keys())
        latest_cycle_end = state.uptime.cycles_completed_at[latest_cycle]
        # After JSON round-trip, dataclasses_json deserialises datetime values
        # in Dict[int, datetime] as epoch timestamps (int/float), not datetime objects.
        # States created before other_data tracking hit this fallback path.
        # Fix for hyper-ai production crash 2026-03-21.
        if isinstance(latest_cycle_end, str):
            latest_cycle_end = datetime.datetime.fromisoformat(latest_cycle_end)
        elif isinstance(latest_cycle_end, (int, float)):
            latest_cycle_end = datetime.datetime.fromtimestamp(latest_cycle_end, datetime.UTC).replace(tzinfo=None)
        assert isinstance(latest_cycle_end, datetime.datetime), f"Unexpected uptime cycle end type: {type(latest_cycle_end)}"
        return latest_cycle_end

    return None


def calculate_live_strategy_cycle_timestamp(
    strategy_cycle_trigger: StrategyCycleTrigger,
    cycle_duration: CycleDuration,
    now_: datetime.datetime,
    state: State | None = None,
) -> datetime.datetime:
    """Calculate the logical strategy cycle timestamp for a live cycle."""

    if strategy_cycle_trigger == StrategyCycleTrigger.since_last_cycle_end:
        assert state is not None, "State is required for since_last_cycle_end scheduling"
        latest_cycle_end = load_latest_live_cycle_end(state)
        if latest_cycle_end is None:
            return now_
        return latest_cycle_end + cycle_duration.to_timedelta()

    return snap_to_previous_tick(now_, cycle_duration)


def calculate_since_last_cycle_end_schedule(
    state: State,
    cycle_duration: CycleDuration,
    now_: datetime.datetime,
) -> tuple[datetime.datetime, datetime.datetime]:
    """Calculate the logical cycle timestamp and wake-up time for rolling live cycles."""

    strategy_cycle_timestamp = calculate_live_strategy_cycle_timestamp(
        StrategyCycleTrigger.since_last_cycle_end,
        cycle_duration,
        now_,
        state,
    )

    if strategy_cycle_timestamp <= now_:
        return strategy_cycle_timestamp, now_

    return strategy_cycle_timestamp, strategy_cycle_timestamp


class LiveSchedulingTaskFailed(Exception):
    """Main loop dies uncleanly.

    Any of live trading looop scheduled tasks can die with an exception.
    Raise this and wrap the underlying exception if we need to crash the trading loop.
    """


class ExecutionTestHook:
    """A test helper to allow to hook into backtest execution to inject events.

    Mostly used to simulate deposits/redemptions.
    """

    def on_before_cycle(
            self,
            cycle: int,
            cycle_st: datetime.datetime,
            state: State,
            sync_model: SyncModel,
    ):
        """Called before entering the strategy tick."""


class ExecutionLoop:
    """Live or backtesting trade execution loop.

    This is the main loop of any strategy execution.

    - Run scheduled tasks for different areas (trade cycle, position revaluation, stop loss triggers)

    - Call :py:class:`ExecutionModel` to perform ticking through the strategy

    - Manage the persistent state of the strategy
    """

    def __init__(
            self,
            *ignore,
            name: str,
            command_queue: Queue,
            execution_model: ExecutionModel,
            execution_context: ExecutionContext,
            sync_model: SyncModel,
            approval_model: ApprovalModel,
            pricing_model_factory: PricingModelFactory,
            valuation_model_factory: ValuationModelFactory,
            store: StateStore,
            client: Optional[BaseClient],
            strategy_factory: Optional[StrategyFactory],
            cycle_duration: CycleDuration,
            stats_refresh_frequency: Optional[datetime.timedelta],
            stats_refresh_unit_testing: bool = False,
            position_trigger_check_frequency: Optional[datetime.timedelta],
            max_data_delay: Optional[datetime.timedelta] = None,
            reset=False,
            max_cycles: Optional[int] = None,
            debug_dump_file: Optional[Path] = None,
            backtest_start: Optional[datetime.datetime] = None,
            backtest_end: Optional[datetime.datetime] = None,
            backtest_setup: Optional[Callable[[State], None]] = None,
            backtest_candle_time_frame_override: Optional[TimeBucket] = None,
            backtest_stop_loss_time_frame_override: Optional[TimeBucket] = None,
            backtest_strategy_indicators: Optional[StrategyInputIndicators] = None,
            stop_loss_check_frequency: Optional[TimeBucket] = None,
            tick_offset: datetime.timedelta = datetime.timedelta(minutes=0),
            trade_immediately=False,
            run_state: Optional[RunState] = None,
            strategy_cycle_trigger: StrategyCycleTrigger = StrategyCycleTrigger.cycle_offset,
            routing_model: Optional[RoutingModel] = None,
            execution_test_hook: Optional[ExecutionTestHook] = None,
            metadata: Optional[Metadata] = None,
            check_accounts: Optional[bool] = None,
            minimum_data_lookback_range: Optional[datetime.timedelta] = None,
            universe_options: Optional[UniverseOptions] = None,
            sync_treasury_on_startup: bool = False,
            create_indicators: CreateIndicatorsProtocol = None,
            create_charts: CreateChartsProtocol = None,
            before_strategy_tick: StrategyTickHookProtocol | None = None,
            after_strategy_tick: StrategyTickHookProtocol | None = None,
            parameters: StrategyParameters = None,
            visualisation: bool = True,
            max_price_impact: Percent | None = None,
    ):
        """See main.py for details."""

        #
        # TODO: Initialisation needs a major rewrite
        #

        if ignore:
            # https://www.python.org/dev/peps/pep-3102/
            raise TypeError("Only keyword arguments accepted")

        assert isinstance(sync_model, SyncModel)
        self.sync_model = sync_model

        self.cycle_duration = cycle_duration
        self.stop_loss_check_frequency = stop_loss_check_frequency
        self.strategy_factory = strategy_factory
        self.reset = reset
        self.routing_model = routing_model
        self.execution_model = execution_model
        self.execution_test_hook = execution_test_hook
        self.metadata = metadata
        self.check_accounts = check_accounts
        self.execution_context = execution_context
        self.sync_treasury_on_startup = sync_treasury_on_startup
        self.store = store
        self.name = name
        self.trade_immediately = trade_immediately
        self.create_charts = create_charts

        self.backtest_start = backtest_start
        self.backtest_end = backtest_end
        self.backtest_strategy_indicators = backtest_strategy_indicators
        self.create_indicators = create_indicators
        self.parameters = parameters

        # TODO: Spell out individual variables for type hinting support
        args = locals().copy()
        args.pop("self")

        assert "execution_context" in args, "execution_context required"

        self.__dict__.update(args)

        self.timed_task_context_manager = self.execution_context.timed_task_context_manager

        self.runner: Optional[StrategyRunner] = None
        self.universe_model: Optional[UniverseModel] = None
        self.strategy_cycle_trigger = strategy_cycle_trigger
        self.max_cycles = max_cycles
        self.max_data_delay = max_data_delay

        # Crash the strategy execution if we get more lag than this.
        # This is how old the last candle can be.
        self.max_live_data_lag_tolerance = datetime.timedelta(minutes=30)

        # cycle -> dump mappings
        self.debug_dump_state = {}

        # Hook in any overrides for strategy cycles
        if universe_options:
            self.universe_options = universe_options
        else:
            self.universe_options = UniverseOptions(
                candle_time_bucket_override=self.backtest_candle_time_frame_override,
                stop_loss_time_bucket_override=self.backtest_stop_loss_time_frame_override,
            )

        self.minimum_data_lookback_range = minimum_data_lookback_range

        # We hide once-downloaded universe here for live loop
        # tests that perform live trading against forked chain in a fast cycle (1s)
        self.unit_testing_universe: StrategyExecutionUniverse | None = None
        self.preloaded_live_universe: TradingStrategyUniverse | None = None
        self.visulisation = visualisation

    def is_backtest(self) -> bool:
        """Are we doing a backtest execution."""
        return self.backtest_start is not None

    def is_live_trading_unit_test(self) -> bool:
        """Are we attempting to test live trading functionality in unit tests.

        See `test_cli_commands.py`
        """
        return self.max_cycles == 0 and not self.stats_refresh_unit_testing

    def init_state(self) -> State:
        """Initialize the state for this run.

        - If we are doing live trading, load the last saved state

        - In backtesting the state is always reset.
          We do not support resumes for crashed backetsting.

        """
        store: StateStore = self.store
        if self.reset:
            logger.info("Resetting the existing state file %s", store)
            # Create empty state and save it
            state = store.create(self.name)
            state.name = self.name
            store.sync(state)
        else:
            if store.is_pristine():
                logger.info("State is unwritten, creating new one %s", store)
                # Create empty state and save it
                state = store.create(self.name)
                state.name = self.name
                store.sync(state)
            else:
                logger.info("Loading state file %s", store)
                state = store.load()

        # Check that we did not corrupt the state while writing it to the disk
        state.perform_integrity_check()

        return state

    def init_execution_model(self):
        """Initialise the execution.

        Perform preflight checks e.g. to see if our trading accounts look sane.
        """
        self.execution_model.initialize()
        if not self.is_live_trading_unit_test():
            self.execution_model.preflight_check()
            logger.info("Preflight checks ok")

    def init_simulation(
            self,
            universe_model: UniverseModel,
            runner: StrategyRunner,
    ):
        """Set up running on a simulated blockchain.

        Used with :py:mod:`tradeexecutor.testing.simulated_execution_loop`
        to allow fine granularity manipulation of in-memory blockchain
        to simulate trigger conditions in testing.
        """
        assert self.execution_context.mode == ExecutionMode.simulated_trading
        self.init_execution_model()
        self.universe_model = universe_model
        self.runner = runner

    def init_live_run_state(self, run_description: StrategyExecutionDescription):
        """Initialise run-state object.

        We do need to do these updates only once on the startup,
        as there run-state variables do not change over the process lifetime.
        """

        # Expose source code to webhook
        if self.run_state:
            self.run_state.source_code = run_description.source_code

    def refresh_live_run_state(
            self,
            state: State,
            visualisation=False,
            universe: TradingStrategyUniverse = None,
            cycle_duration: CycleDuration = None,
    ):
        """Update the in-process strategy context which we serve over the webhook.

        .. note::

            There is still a gap between be able to serve the full run state and the webhook startup.
            This is because for the full run state, we need to have visualisations
            and we do not have those availble until we have loaded the trading universe data,
            which may take some time.

        :param visualisation:
            Also update technical charts
        """

        assert cycle_duration is not None, "CycleDuration is required, got None"

        if state.portfolio.has_incomplete_lighter_valuation():
            logger.info("Deferring summary refresh while Lighter collateral valuation is incomplete")
            return

        run_state = self.run_state

        refresh_run_state(
            run_state,
            state,
            self.execution_context,
            visualisation,
            universe,
            self.sync_model,
            self.metadata.backtested_state,
            self.metadata.key_metrics_backtest_cut_off,
            cycle_duration,
        )

        # Mark last refreshed
        run_state.bumb_refreshed()

    def _run_live_preflight(self, universe, live: bool):
        """Validate chains, gas and cross-chain contracts before a live cycle trades.

        Runs on every live tick — not only when a fresh universe is constructed —
        because ``run_live()`` warms the universe up front and reuses it across
        cycles. A missing Lagoon satellite module must fail fast here rather than
        after an irreversible CCTP bridge.
        """
        if not live:
            return

        web3config = getattr(self.execution_model, 'web3config', None)
        if web3config is None:
            return

        from tradeexecutor.cli.bootstrap import (
            check_universe_chains_have_rpc,
            check_universe_chains_have_gas,
            check_universe_contracts_resolve,
        )
        check_universe_chains_have_rpc(web3config, universe)
        wallet_address = self.execution_model.tx_builder.get_gas_wallet_address()
        min_gas_balance = getattr(self.execution_model, 'min_balance_threshold', 0)
        check_universe_chains_have_gas(web3config, universe, wallet_address, min_gas_balance)
        check_universe_contracts_resolve(web3config, universe, self.execution_model)

    def tick(
            self,
            unrounded_timestamp: datetime.datetime,
            cycle_duration: CycleDuration,
            state: State,
            cycle: int,
            live: bool,
            existing_universe: Optional[StrategyExecutionUniverse] = None,
            strategy_cycle_timestamp: Optional[datetime.datetime] = None,
            extra_debug_data: Optional[dict] = None,
            indicators: StrategyInputIndicators | None = None,
    ) -> StrategyExecutionUniverse:
        """Run one trade execution tick.

        :param unrounded_timestamp:
            The approximately time when this ticket was triggered.
            Alawys after the tick timestamp.
            Will be rounded to the nearest cycle duration timestamps.

        :param strategy_cycle_timestamp:
            Precalculated strategy cycle timestamp based on unrounded timestamp

        :param state:
            The current state of the strategy

        :param cycle:
            The number of this cycle

        :param cycle_duration:
            Cycle duration for this cycle. Either from the strategy module,
            or a backtest override.

        :param live:
            We are doing live trading.

        :param existing_universe:
            If passed, use this universe instead of trying to download
            and filter new one. This is shortcut for backtesting
            where the universe does not change between cycles
            (as opposite to live trading new pairs pop in to the existence).

        :param extra_debug_data:
            Extra data to be passed to the debug dump used in unit testing.

        :return:
            The universe where we are trading.
        """

        assert isinstance(unrounded_timestamp, datetime.datetime)
        assert isinstance(state, State)
        assert isinstance(cycle_duration, CycleDuration)

        if strategy_cycle_timestamp:
            ts = strategy_cycle_timestamp
        else:
            live_strategy_cycle_trigger = self.strategy_cycle_trigger if live else StrategyCycleTrigger.cycle_offset
            ts = calculate_live_strategy_cycle_timestamp(
                live_strategy_cycle_trigger,
                cycle_duration,
                unrounded_timestamp,
                state if live else None,
            )

        # This Python dict collects internal debugging data through this cycle.
        # Any submodule of strategy execution can add internal information here for
        # unit testing and manual diagnostics. Any data added must be JSON serializable.
        debug_details = {
            "cycle": cycle,
            "unrounded_timestamp": unrounded_timestamp,
            "timestamp": ts,
            "strategy_cycle_trigger": self.strategy_cycle_trigger.value,
        }
        # DecisionRecorder captures StrategyInput.other_data before the
        # strategy executes. Include the receipt and ETag at that boundary,
        # not merely in the debug dump written after execution finishes.
        if extra_debug_data is not None:
            debug_details.update(extra_debug_data)

        logger.trade(
            "Performing strategy tick #%d for timestamp %s, cycle length is %s, trigger time was %s, live trading is %s, trading universe is %s, version %s, max cycles %s",
            cycle,
            ts,
            cycle_duration.value,
            unrounded_timestamp,
            live,
            existing_universe,
            self.execution_context.engine_version,
            self.max_cycles,
        )

        if existing_universe is None:

            # We are running backtesting and the universe is not yet loaded.
            # Unlike live trading, we do not need to reconstruct the universe between
            # trade cycles.

            # Refresh the trading universe for this cycle
            if self.strategy_cycle_trigger in (
                StrategyCycleTrigger.cycle_offset,
                StrategyCycleTrigger.since_last_cycle_end,
                StrategyCycleTrigger.hypercore_data_available,
            ) or self.trade_immediately:
                logger.info("Creating new universe from the scratch using create_trading_universe()")
                universe = self.universe_model.construct_universe(
                    ts=ts,
                    mode=self.execution_context.mode,
                    options=self._get_live_universe_options(state) if live else self.universe_options,
                    execution_model=self.execution_model,
                    strategy_parameters=self.parameters,
                    state=state,
                )

                # Check if our data is stagnated and we cannot execute the strategy
                if self.max_data_delay is not None:
                    self.universe_model.check_data_age(ts, universe, self.max_data_delay)
            elif self.strategy_cycle_trigger == StrategyCycleTrigger.trading_pair_data_availability:
                assert existing_universe is not None, "StrategyCycleTrigger.trading_pair_data_availability needs to retain the previous universe"
            else:
                raise NotImplementedError()
        else:
            # Recycle the universe instance
            logger.info("Reusing previously loaded universe: %s", existing_universe)
            universe = existing_universe

        # Validate chains, gas and cross-chain custody/vault/satellite contracts
        # before trading. Runs on every live tick, including the warmed-up universe
        # reused by run_live(), so a missing satellite module fails fast here rather
        # than after an irreversible CCTP bridge.
        self._run_live_preflight(universe, live)

        # Run cycle checks
        if live:
            self.runner.pretick_check(ts, universe)

        if cycle == 1 and self.backtest_setup is not None:
            # The hook to set up backtest initial balance.
            # TODO: Legacy - remove.
            logger.info("Performing initial backtest account funding")
            self.backtest_setup(state, universe, self.sync_model)

        # TODO: This setup repeated in tick().
        # Modify tick() to take these as argument
        routing_setup = self.runner.setup_routing_context(universe)

        if self.execution_context.mode.is_live_trading() and not (self.execution_context.mode == ExecutionMode.simulated_trading):
            # In live trading, the interest follows clock
            # (chain blocks)
            interest_timestamp = native_datetime_utc_now()
            logger.info("Doing live trading interest sync at %s", interest_timestamp)
        else:
            # In backtesting do discreet steps
            interest_timestamp = ts
            logger.info("Doing backtesting interest sync at %s", interest_timestamp)

        tick_hook_input = StrategyTickHookInput(
            cycle=cycle,
            timestamp=ts,
            state=state,
            universe=universe,
            pricing_model=routing_setup.pricing_model,
            execution_context=self.execution_context,
            execution_loop=self,
            store=self.store,
        )
        if self.before_strategy_tick is not None:
            self.before_strategy_tick(tick_hook_input)

        interest_events = self.sync_model.sync_interests(
            interest_timestamp,
            state,
            cast(TradingStrategyUniverse, universe),
            routing_setup.pricing_model,
        )
        logger.info("Generated %d sync interest events", len(interest_events))

        if live:
            long_short_metrics_latest = (
                self.extract_long_short_stats_from_state(state)
            )
        else:
            long_short_metrics_latest = None

        # Execute the strategy tick and trades
        self.runner.tick(
            strategy_cycle_timestamp=ts,
            universe=universe,
            state=state,
            debug_details=debug_details,
            cycle_duration=cycle_duration,
            cycle=cycle,
            store=self.store,
            long_short_metrics_latest=long_short_metrics_latest,
            indicators=indicators,
            allow_unaligned_strategy_cycle_timestamp=live and self.strategy_cycle_trigger == StrategyCycleTrigger.since_last_cycle_end,
        )

        if self.after_strategy_tick is not None:
            self.after_strategy_tick(tick_hook_input)

        # Update portfolio and position historical data tracking.
        #
        # Statistics are updated on live_positions().
        # However if any position was opened,
        # we need at least one good entry with valuation in
        # PositionStatistics().
        #
        # Thus we need to update statistics right after,
        # otherwise a stop loss can close the position
        # and it never get any good samples to position
        # statistics out of it.
        #
        # TODO: We have update_statistics() and
        # calculate_summary_statistics().
        # Rename other to avoid confusion.
        #
        if live:
            # To be extra careful,
            # save the state if we are going to crash
            # in statistics calculations, so we have a trace
            # of broadcasted transactions
            self.store.sync(state)

            # Perform post-execution accounting check
            # only if we had any trades
            trades = debug_details.get("approved_trades")
            if trades:
                # This will raise an exception if there are issues
                # TODO: Handle deposits during trade executoin
                try:
                    self.runner.check_balances_post_execution(
                        universe,
                        state,
                        cycle
                    )
                except UnexpectedAccountingCorrectionIssue as e:
                    raise RuntimeError(f"Execution aborted at cycle {ts} #{cycle} because on-chain balances were different what expected after executing the trades") from e

            assert long_short_metrics_latest, "long_short_metrics_latest cannot be None during live trading"

            update_statistics(
                native_datetime_utc_now(),
                state.stats,
                state.portfolio,
                ExecutionMode.real_trading,
                strategy_cycle_or_wall_clock=strategy_cycle_timestamp,
                long_short_metrics_latest=long_short_metrics_latest,
                treasury=state.sync.treasury,
            )

        state.record_cycle_end(cycle, live=live)

        # Check that state is good before writing it to the disk.
        # Skip for backtesting as IDs are assigned sequentially
        # and cannot collide, and it's called again in
        # update_position_valuations().
        if self.execution_context.mode != ExecutionMode.backtesting:
            state.perform_integrity_check()

        # Store the current state to disk
        self.store.sync(state)

        # Store debug trace
        self.debug_dump_state[cycle] = debug_details

        if self.debug_dump_file is not None:
            # Record and write out the internal debug states after every tick
            with open(self.debug_dump_file, "wb") as out:
                pickle.dump(self.debug_dump_state, out)

        # Assume universe stays static between cycles
        # for hourly revaluations
        return universe

    def refresh_nonces(self, context: str):
        """Re-read hot wallet nonces from the chain before a scheduled task signs anything.

        The in-memory nonce counter desynchronises whenever the same private key
        is used outside this process, for example a manual Safe transaction or an
        operator running a CLI command against a live strategy. Refreshing at the
        start of every scheduled task means the counter is corrected before any
        transaction is signed, instead of the executor signing with a spent nonce
        and getting a permanent ``nonce too low`` rejection.

        Does nothing for execution models without a hot wallet, such as
        backtesting and dummy execution.

        See :py:func:`tradeexecutor.ethereum.nonce.refresh_hot_wallet_nonces`.

        :param context:
            Name of the scheduled task, included in the log messages.
        """

        web3config = getattr(self.execution_model, "web3config", None)
        if web3config is None:
            return

        hot_wallet = self.sync_model.get_hot_wallet()
        if hot_wallet is None:
            return

        # The wallet's nonce counter belongs to the chain its transaction builder
        # signs for. Satellite chain wallets are created and synced per trade in
        # GenericRouting.setup_trades() and are not tracked here.
        tx_builder = getattr(self.execution_model, "tx_builder", None)
        tx_builder_chain_id = getattr(tx_builder, "chain_id", None)
        if isinstance(tx_builder_chain_id, int):
            chain_id = ChainId(tx_builder_chain_id)
        else:
            chain_id = web3config.default_chain_id

        if chain_id is None:
            logger.warning("Cannot refresh hot wallet %s nonce (%s): chain id unknown", hot_wallet.address, context)
            return

        refresh_hot_wallet_nonces(
            web3config,
            {chain_id: hot_wallet},
            context=context,
        )

    def update_position_valuations(
            self,
            clock: datetime.datetime,
            state: State,
            universe: StrategyExecutionUniverse,
            execution_mode: ExecutionMode = None,
            interest=True,
            skip_statistics: bool = False,
    ):
        """Revalue positions and update statistics.

        A new statistics entry is calculated for portfolio and all of its positions
        and added to the state.

        :param clock: Real-time or historical clock

        :param execution_mode:
            Legacy argument, ignored.

        :param skip_statistics:
            Revalue positions but hold the statistics write.

            Used by :py:func:`live_positions` when post-valuation treasury
            settlement must reconcile reserve cash first.
        """

        if execution_mode is None:
            execution_mode = self.execution_context.mode

        assert execution_mode == self.execution_context.mode, f"ExecutionMode given: {execution_mode}, context has: {self.execution_context.mode}"

        # Set up the execution to perform the valuation

        long_short_metrics_latest = (
            self.extract_long_short_stats_from_state(state)
        )

        if len(state.portfolio.reserves) == 0:
            logger.info("The strategy has no reserves or deposits yet")

        routing_state, pricing_model, valuation_model = self.runner.setup_routing(universe)

        # Skip duplicate interest sync for backtesting —
        # already called in tick() before runner.tick().
        if interest and self.execution_context.mode != ExecutionMode.backtesting:
            interest_events = self.sync_model.sync_interests(
                clock,
                state,
                cast(TradingStrategyUniverse, universe),
                pricing_model,
            )
            logger.info("Generated %d sync interest events", len(interest_events))

        update_position_valuations(
            timestamp=clock,
            state=state,
            universe=universe,
            execution_context=self.execution_context,
            routing_state=routing_state,
            valuation_model=valuation_model,
            long_short_metrics_latest=long_short_metrics_latest,
            skip_statistics=skip_statistics,
        )

        # Check that state is good before writing it to the disk.
        # Skip for backtesting — IDs are assigned sequentially.
        if self.execution_context.mode != ExecutionMode.backtesting:
            state.perform_integrity_check()

        # Store the current state to disk
        self.store.sync(state)

    def extract_long_short_stats_from_state(self, state) -> StatisticsTable:
        """Extracts the latest long short metrics from the state and execution loop
        
        :param state: Current state for the strategy
        
        :return: StatisticsTable of the latest long short metrics
        """
        long_short_metrics_latest = None

        if self.execution_context.mode.is_live_trading():
            backtested_state = self.metadata.backtested_state if self.metadata else None
            backtest_cutoff = self.metadata.key_metrics_backtest_cut_off if self.metadata else datetime.timedelta(days=90)
            long_short_metrics_latest = serialise_long_short_stats_as_json_table(
                state, backtested_state
            )

        return long_short_metrics_latest

    def check_position_triggers(
            self,
            ts: datetime.datetime,
            state: State,
            universe: TradingStrategyUniverse
    ) -> List[TradeExecution]:
        """Run stop loss/take profit/market limit price checks.

        Used for live stop loss check; backtesting
        uses optimised :py:meth:`run_backtest_stop_loss_checks`.

        :param ts:
            Timestamp of this check cycle

        param universe:
            Trading universe containing price data for stoploss checks.

        :return:
            List of generated trigger trades
        """

        logger.info("Starting stop loss checks at %s", ts)

        if len(state.portfolio.reserves) == 0:
            logger.info("The strategy has no reserves or deposits yet")
            return []

        routing_state, pricing_model, valuation_method = self.runner.setup_routing(universe)

        long_short_metrics_latest = (
            self.extract_long_short_stats_from_state(state)
        )

        # Do stop loss checks for every time point between now and next strategy cycle
        trades = self.runner.check_position_triggers(
            ts,
            state,
            universe,
            pricing_model,
            routing_state,
            long_short_metrics_latest=long_short_metrics_latest,
            state_sync_callback=lambda: self.store.sync(state),
        )

        # Check that state is good before writing it to the disk
        state.perform_integrity_check()

        # Store the current state to disk
        self.store.sync(state)

        if trades:
            # Recalculate statistics if we got any executed trades
            update_statistics(
                native_datetime_utc_now(),
                state.stats,
                state.portfolio,
                ExecutionMode.real_trading,
                strategy_cycle_or_wall_clock=ts,
                long_short_metrics_latest=long_short_metrics_latest,
                treasury=state.sync.treasury,
            )
        return trades

    def warm_up_backtest(self) -> TradingStrategyUniverse:
        """Load backtesting trading universe.

        Display progress bars for data downloads.
        """
        logger.info("Warming up backesting, universe options are %s", self.universe_options)
        return self.universe_model.preload_universe(self.universe_options, self.execution_context)

    def _get_live_universe_options(self, state: State) -> UniverseOptions:
        """Attach current custody and eligibility to vault freshness diagnostics.

        Startup and every live rebuild must use fresh holdings so an old low-TVL
        history can be quiet only while the strategy has no capital tied to it.
        """
        positions = (
            *state.portfolio.open_positions.values(),
            *state.portfolio.frozen_positions.values(),
            *state.portfolio.pending_positions.values(),
        )
        min_tvl = self.parameters.get("min_tvl_usd") if self.parameters is not None else None
        return replace(
            self.universe_options,
            vault_history_min_tvl=float(min_tvl) if min_tvl is not None else None,
            vault_history_held_addresses=frozenset(
                position.pair.pool_address.lower()
                for position in positions
                if position.pair.is_vault()
            ),
        )

    def warm_up_live_trading(self, state: State | None = None) -> TradingStrategyUniverse:
        """Load live trading universe.

        Display progress bars for data downloads.

        :param state:
            Executor state, so the universe can resolve deployment facts
            recorded in it, such as exchange sub-accounts.
        """

        assert self.execution_context.mode.is_live_trading()
        if self.preloaded_live_universe is not None:
            logger.info("Using preloaded live trading universe")
            return self.preloaded_live_universe

        universe = self.universe_model.preload_universe(
            self.universe_options,
            self.execution_context,
            execution_model=self.execution_model,
            strategy_parameters=self.parameters,
            state=state,
        )
        universe = cast(TradingStrategyUniverse, universe)

        ts = native_datetime_utc_now()
        time_bucket = universe.data_universe.time_bucket
        if time_bucket != TimeBucket.not_applicable:
            rounded_ts = time_bucket.floor(pd.Timestamp(ts)).to_pydatetime()
        else:
            # Unit test path
            rounded_ts = ts

        logger.info(
            "Warming up live trading universe, max data delay is %s, timestamp is %s, rounded timestamp is %s\nUniverse options are %s, mode is %s",
            ts,
            rounded_ts,
            self.max_data_delay,
            self.universe_options,
            self.execution_context,
        )

        # Check that we have fresh enough data to start trading
        if self.max_data_delay:
            TradingStrategyUniverseModel.check_data_age(
                rounded_ts,
                universe,
                self.max_data_delay,
                best_before_duration_liquidity=self.max_data_delay,
            )

        logger.info("Warmed up universe %s", universe)
        return universe

    def preload_webhook_data(self, state: State) -> TradingStrategyUniverse:
        """Preload webhook-facing data before the first live cycle."""

        assert self.execution_context.mode.is_live_trading(), "Webhook preload only applies to live trading modes"
        if self.strategy_cycle_trigger == StrategyCycleTrigger.hypercore_data_available:
            raise RuntimeError(
                "PRELOAD_WEBHOOK_DATA is incompatible with hypercore_data_available; "
                "the live loop loads a verified start-up snapshot instead"
            )

        self.universe_options = self._get_live_universe_options(state)
        universe = self.warm_up_live_trading(state)
        self.preloaded_live_universe = universe

        populate_webhook_run_state(
            self.run_state,
            universe,
            self.execution_context,
            self.parameters,
            create_charts=self.create_charts,
            create_indicators=self.create_indicators,
        )

        self.refresh_live_run_state(
            state,
            visualisation=self.visulisation,
            universe=universe,
            cycle_duration=self.cycle_duration,
        )

        return universe

    def run_backtest_trigger_checks(
            self,
            start_ts: datetime.datetime,
            end_ts: datetime.datetime,
            state: State,
            universe: TradingStrategyUniverse
    ) -> Tuple[int, int]:
        """Generate stop loss price checks.

        Backtests may use finer grade data for stop loss signals,
        to be more realistic with actual trading.

        Here we use the finer grade data to check the stop losses
        on a given time period.

        For live trading see :py:meth:`check-position_triggers`

        :param start_ts:
            When to start testing (exclusive).
            We test for the next available timestamp.

        :param end_ts:
            When to stop testing (exclusive).

        :param universe:
            Trading universe containing price data for stoploss checks.

        :return:
            Tuple (take profit, stop loss) count triggered
        """

        assert universe.backtest_stop_loss_candles is not None

        # What is the granularity of our price feed
        # for stop loss checks.
        tick_size = universe.backtest_stop_loss_time_bucket

        logger.info("run_backtest_stop_loss_checks with frequency of %s", tick_size.value)

        assert tick_size.to_pandas_timedelta() > pd.Timedelta(0), f"Cannot do stop loss checks, because no stop loss cycle duration was given"

        # Hop to the next tick
        ts = round_datetime_up(start_ts, tick_size.to_timedelta())

        routing_state, pricing_model, valuation_model = self.runner.setup_routing(universe)
        assert pricing_model, "Routing did not provide pricing_model"
        routing_model = self.runner.routing_model

        if isinstance(pricing_model, BacktestPricing):
            stop_loss_pricing_model = BacktestPricing(
                universe.backtest_stop_loss_candles,
                routing_model,
                portfolio=state.portfolio,
                time_bucket=universe.backtest_stop_loss_time_bucket,
                allow_missing_fees=pricing_model.allow_missing_fees,
                pairs=universe.data_universe.pairs,
                three_leg_resolution=routing_model.three_leg_resolution,
            )
        elif isinstance(pricing_model, GenericPricing):
            # TODO: This needs have a test coverage / figured out if correct
            stop_loss_pricing_model = BacktestPricing(
                universe.backtest_stop_loss_candles,
                routing_model,
                portfolio=state.portfolio,
                time_bucket=universe.backtest_stop_loss_time_bucket,
                allow_missing_fees=False,
                pairs=universe.data_universe.pairs,
                three_leg_resolution=routing_model.three_leg_resolution,
            )
        else:
            raise AssertionError(f"Don't know how to deal with {pricing_model}")

        # Do stop loss checks for every time point between now and next strategy cycle
        tp = 0
        sl = 0

        long_short_metrics_latest = (
            self.extract_long_short_stats_from_state(state)
        )

        assert long_short_metrics_latest == None, "long_short_metrics_latest must be None during backtesting"

        while ts < end_ts:
            logger.debug("Backtesting take profit/stop loss at %s", ts)
            trades = self.runner.check_position_triggers(
                ts,
                state,
                universe,
                stop_loss_pricing_model,
                routing_state,
                long_short_metrics_latest=long_short_metrics_latest,
            )

            if trades:
                # Recalculate statistics if we got any executed trades.
                # This gives value_at_open statitics for each position that are needed
                # to calculate weights later.
                update_statistics(
                    ts,
                    state.stats,
                    state.portfolio,
                    self.execution_context.mode,
                    strategy_cycle_or_wall_clock=ts,
                    long_short_metrics_latest=long_short_metrics_latest,
                    treasury=state.sync.treasury,
                )

            for t in trades:
                if t.is_stop_loss():
                    sl += 1
                elif t.is_take_profit():
                    tp += 1
            ts += tick_size.to_timedelta()

        return tp, sl

    def run_backtest(self, state: State) -> dict:
        """Backtest loop."""

        if not state.name:
            state.name = self.name

        if self.backtest_end or self.backtest_start:
            assert self.backtest_start and self.backtest_end, f"If backtesting both start and end must be given, we have {self.backtest_start} - {self.backtest_end}"

        ts = self.backtest_start

        cycle = state.cycle

        range = self.backtest_end - self.backtest_start

        ts_format = "%Y-%m-%d"

        friendly_start = self.backtest_start.strftime(ts_format)
        friendly_end = self.backtest_end.strftime(ts_format)

        seconds = int(range.total_seconds())

        universe = self.warm_up_backtest()

        logger.info(
            "run_backtest(): Strategy is executed in backtesting mode\n"
            "  starting at %s\n"
            "  cycle duration is %s\n"
            "  execution context is %s\n"
            "  universe is %s\n",
            ts,
            self.cycle_duration.value,
            self.execution_context,
            universe,
        )

        assert universe is not None, "warm_up_backtest(): Failed to load trading universe in backtesting"

        # Allow backtest step to be overwritten from the command line
        if self.universe_options.candle_time_bucket_override:
            backtest_step = CycleDuration.from_timebucket(self.universe_options.candle_time_bucket_override)
        else:
            backtest_step = self.cycle_duration

        cycle_name = backtest_step.value

        assert backtest_step != CycleDuration.cycle_unknown

        # Fix out some legacy data passing
        assert not isinstance(self.backtest_start, pd.Timestamp), f"Expected *not* pandas.Timestamp, got {self.backtest_start.__class__}: {self.backtest_start}"
        assert not isinstance(self.backtest_end, pd.Timestamp), f"Expected *not* pandas.Timestamp, got {self.backtest_end.__class__}: {self.backtest_end}"

        assert isinstance(self.backtest_start, datetime.datetime)
        assert isinstance(self.backtest_end, datetime.datetime)
        assert self.backtest_start < self.backtest_end
        if universe.backtest_stop_loss_candles is not None:
            assert isinstance(universe.backtest_stop_loss_candles, GroupedCandleUniverse), f"Got {universe.backtest_stop_loss_candles.__class__}"

        state.backtest_data = BacktestData(
            start_at=self.backtest_start,
            end_at=self.backtest_end,
            decision_cycle_duration=backtest_step,
        )

        execution_test_hook = self.execution_test_hook or ExecutionTestHook()

        # Throttle TQDM updates to 1 per second because
        # otherwise we crash PyCharm
        # https://stackoverflow.com/q/43288550/315168
        last_progress_update = native_datetime_utc_fromtimestamp(0)
        progress_update_threshold = datetime.timedelta(seconds=0.1)
        last_update_ts = None  # The last pushed timestamp to tqdm
        trigger_checks = 0
        stop_losses = take_profits = 0

        def set_progress_bar_postfix(state, progress_bar, trade_count, cycle, take_profits, stop_losses):
            """Set the values for the progress bar."""
            assert progress_bar is not None
            rolling_profit = state.stats.get_naive_rolling_pnl_pct()
            progress_bar.set_postfix({
                "trades": trade_count,
                "cycles": cycle,
                "TPs": take_profits,
                "SLs": stop_losses,
                "PnL": f"{rolling_profit * 100:.2f}%",
            })

        if not self.execution_context.grid_search and self.execution_context.is_progress_bar_enabled():
            # In grid search do not display
            # progress bar for individual backtests
            progress_bar = tqdm(total=seconds)
        else:
            # Grid search, do not do progress bar for this backtest
            progress_bar = None

        while True:
            ts = snap_to_previous_tick(ts, backtest_step)

            # Bump progress bar forward and update backtest status
            if native_datetime_utc_now() - last_progress_update > progress_update_threshold:
                friedly_ts = ts.strftime(ts_format)
                trade_count = sum(len(p.trades) for p in state.portfolio.get_all_positions())
                if progress_bar:
                    progress_bar.set_description(f"Backtesting {self.name}, {friendly_start} - {friendly_end} at {friedly_ts} ({cycle_name})")
                    set_progress_bar_postfix(state, progress_bar, trade_count, cycle, take_profits, stop_losses)
                last_progress_update = native_datetime_utc_now()
                if last_update_ts:
                    # Push update for the period
                    passed_seconds = (ts - last_update_ts).total_seconds()
                    if progress_bar:
                        progress_bar.update(int(passed_seconds))
                last_update_ts = ts

            execution_test_hook.on_before_cycle(
                cycle,
                ts,
                state,
                self.sync_model,
            )

            # Decide trades and everything for this cycle
            universe: TradingStrategyUniverse = self.tick(
                ts,
                backtest_step,
                state,
                cycle,
                live=False,
                strategy_cycle_timestamp=ts,
                existing_universe=universe,
                indicators=self.backtest_strategy_indicators,
            )

            # Revalue our portfolio
            self.update_position_valuations(ts, state, universe)

            # Check for termination in integration testing.
            # TODO: Get rid of this and only support date ranges to run tests
            if self.max_cycles is not None:
                if cycle >= self.max_cycles:
                    logger.info("Max backtest cycles reached")
                    break

            # Backtesting
            next_tick = snap_to_next_tick(ts + datetime.timedelta(seconds=1), backtest_step, self.tick_offset)

            # If we have stop loss checks enabled on a separate price feed,
            # run backtest stop loss checks until the next time
            if universe.backtest_stop_loss_candles is not None:
                res = self.run_backtest_trigger_checks(
                    ts,
                    next_tick,
                    state,
                    universe,
                )
                take_profits += res[0]
                stop_losses += res[1]

            if next_tick >= self.backtest_end:
                # Backteting has ended
                logger.info("Terminating backtesting. Backtest end %s, current timestamp %s", self.backtest_end, next_tick)
                trade_count = sum(len(p.trades) for p in state.portfolio.get_all_positions())
                passed_seconds = (ts - last_update_ts).total_seconds()
                if progress_bar:
                    set_progress_bar_postfix(state, progress_bar, trade_count, cycle, take_profits, stop_losses)
                    progress_bar.update(int(passed_seconds))
                break

            # Add some fuzziness to backtesting timestamps
            # TODO: Make this configurable - sub 1h strategies do not work
            ts = next_tick + datetime.timedelta(minutes=random.randint(0, 4))

            cycle += 1
            state.cycle = cycle
            state.last_cycle_at = ts
            if len(state.portfolio.open_positions):
                state.last_open_positions_cycle_at = ts

        if progress_bar is not None:
            progress_bar.close()

        # Validate the backtest state at the end.
        # We want to avoid situation where we have stored
        # non-serialisable types in the state.
        # Skip for grid search, optimiser and backtesting
        # as the validation is expensive (~3s for dataclasses_json serialisation)
        # and unlikely to find issues in these modes.
        if not (self.execution_context.grid_search or self.execution_context.optimiser or self.execution_context.mode == ExecutionMode.backtesting):
            validate_state_serialisation(state)

        return self.debug_dump_state

    def run_live(self, state: State):
        """Run the executor with private vault snapshots removed on shutdown.

        The HyperCore trigger uses this process-owned directory for both the
        immediate start-up valuation universe and each later decision. Shared
        cache writers cannot replace their verified price data. Other trigger
        modes need no temporary price storage.
        """
        if self.strategy_cycle_trigger == StrategyCycleTrigger.hypercore_data_available:
            with TemporaryDirectory(prefix="hypercore-decision-") as snapshot_dir:
                return self._run_live(state, Path(snapshot_dir))
        return self._run_live(state)

    def _run_live(self, state: State, snapshot_dir: Path | None = None):
        """Run live trading cycle.

        :raise LiveSchedulingTaskFailed:
            If any of live trading concurrent tasks crashes with an exception
        """

        logger.info("run_live(): Strategy is executed in live trading mode")

        # Every startup claim must save its exact signed transaction first.
        self.execution_model.set_pre_broadcast_state_sync_callback(lambda: self.store.sync(state))

        # Safety checks
        assert not self.is_backtest()
        assert self.backtest_start is None
        assert self.backtest_end is None

        # Start the watchdog process killer
        watchdog_registry = create_watchdog_registry(WatchdogMode.thread_based)
        start_background_watchdog(watchdog_registry)
        # Create a watchdog thread that checks that the live trading cycle
        # has completed for every candle + some tolerance minutes.
        # This will terminate the live trading process if it has hung for a reason or another.
        # T TODO: Added duration * 2 instead of duration * 1 to debug some issues.
        live_cycle_max_delay = (self.cycle_duration.to_timedelta() * 2 + datetime.timedelta(minutes=15)).total_seconds()
        register_worker(
            watchdog_registry,
            "live_cycle",
            live_cycle_max_delay)

        logger.trade("The execution state was last saved %s", state.last_updated_at)

        if self.is_live_trading_unit_test():
            # Test app initialisation.
            # Do not start any background threads.
            logger.info("Unit test live trading checkup test detected - aborting.")
            return self.debug_dump_state

        cycle = state.cycle
        universe: Optional[TradingStrategyUniverse] = None
        execution_context = self.execution_context
        run_state: RunState = self.run_state
        crash_exception: Optional[Exception] = None
        stats_refresh_shutdown_requested = False
        shutdown_event = threading.Event()
        initial_hypercore_slot: datetime.datetime | None = None
        initial_hypercore_manifest = None
        hypercore_poll_count = 0

        # Build a valuation universe immediately from the latest verified
        # snapshot. It need not be ready for the pending decision slot: that
        # slot must still pass the manifest gate and rebuild its universe.
        if self.strategy_cycle_trigger == StrategyCycleTrigger.hypercore_data_available:
            unresolved = [
                trade.trade_id for trade in state.portfolio.get_all_trades()
                if has_unresolved_hypercore_accounting(trade)
            ]
            if unresolved:
                raise RuntimeError(
                    f"HyperCore trade(s) {unresolved} still have unresolved capital; "
                    "run correct-accounts --dry-run before restarting"
                )
            if self.trade_immediately:
                raise RuntimeError("trade_immediately cannot bypass hypercore_data_available readiness")
            if self.client is None:
                raise RuntimeError("hypercore_data_available requires a Trading Strategy client")
            now = native_datetime_utc_now()
            initial_hypercore_slot = calculate_hypercore_slot_schedule(now, self.cycle_duration, state)
            state.pending_data_availability_slot = initial_hypercore_slot
            self.store.sync(state)
            startup_manifest, receipt_time = fetch_current_hypercore_snapshot(
                create_vault_data_client(self.client),
                snapshot_dir / "vault-prices.parquet",
            )
            if (
                initial_hypercore_slot <= receipt_time < initial_hypercore_slot + HYPERCORE_READINESS_WINDOW
                and hypercore_manifest_is_ready(startup_manifest, initial_hypercore_slot)
            ):
                initial_hypercore_manifest = startup_manifest
            logger.info(
                "HyperCore start-up snapshot %s loaded for valuation; decision slot %s ready=%s",
                startup_manifest["published_at"],
                initial_hypercore_slot,
                initial_hypercore_manifest is not None,
            )
            self.universe_options = replace(
                self.universe_options,
                end_at=now - datetime.timedelta(microseconds=1),
                vault_price_snapshot=snapshot_dir / "vault-prices.parquet",
            )

        tick_offset = self.tick_offset

        # We use trading pair data availability endpoint poll
        # to trigger the cycle.
        # Start the cycle warmup immediately,
        # but later wait down in the loop for the data availability.
        if self.strategy_cycle_trigger == StrategyCycleTrigger.trading_pair_data_availability:
            tick_offset = datetime.timedelta(0)

        assert execution_context, "ExecutionContext missing"

        self.universe_options = self._get_live_universe_options(state)
        universe = self.warm_up_live_trading(state)
        if (
            self.strategy_cycle_trigger == StrategyCycleTrigger.hypercore_data_available
            and native_datetime_utc_now() >= initial_hypercore_slot + HYPERCORE_READINESS_WINDOW
            and initial_hypercore_manifest is None
        ):
            raise TimeoutError(f"HyperCore data was not available for slot {initial_hypercore_slot} before its deadline")

        # Interrupted exchange-account transfers fail closed at start-up.
        # Use check-accounts, correct-accounts, or repair to reconcile an
        # already-mined transaction without submitting another transfer.
        state.check_if_clean()

        # Set up web server chart exports
        if self.create_charts:
            run_state.chart_registry = self.create_charts(
                timestamp=native_datetime_utc_now(),
                parameters=self.parameters,
                strategy_universe=universe,
                execution_context=self.execution_context,
            )
            # Expose to the unit testing
            chart_count = run_state.chart_registry.get_chart_count()
            state.other_data.save(cycle, "loaded_chart_count", chart_count)
            logger.info(
                "Creating the chart registry for live trading, using hook %s, created %d charts",
                self.create_charts,
                chart_count,
            )
        else:
            logger.info("The strategy does not provide any charts")

        # Display our current trading universe at the startup
        universe_diagnose_df = display_strategy_universe(universe)
        with pd.option_context('display.max_rows', None, 'display.max_columns', None, 'display.width', 140):
            logger.trade("Trading universe is:\n%s", str(universe_diagnose_df))

        # Resolve CCTP bridge trades stuck in transit from a previous run BEFORE
        # the treasury sync and the accounting check below. A satellite->hub
        # bridge-back that settled on-chain while the executor was down raises the
        # real hub USDC balance, but state only credits the reserve when the retry
        # calls mark_trade_success(). If the treasury sync ran first it would
        # reconcile the reserve to the raised on-chain balance and the retry would
        # then credit it again (double count); if the accounting check ran first it
        # would see a spurious mismatch. Resolving in-transit transfers first keeps
        # capital accounting correct. Automatic idle-capital sweeps (issue #1562)
        # make in-transit bridge-backs routine, so this ordering is load-bearing.
        web3config = getattr(self.execution_model, 'web3config', None)
        if web3config is not None:
            from tradeexecutor.ethereum.cctp.retry import check_and_retry_cctp_in_transit
            resolved = check_and_retry_cctp_in_transit(
                state=state,
                execution_model=self.execution_model,
                web3config=web3config,
            )
            if resolved:
                logger.trade("Resolved %d CCTP in-transit trade(s) on startup", len(resolved))
                self.store.sync(state)

            # Check if any remain unresolved — halt if so
            from tradeexecutor.state.trade import TradeStatus
            unresolved = []
            for position in state.portfolio.open_positions.values():
                for trade in position.trades.values():
                    if trade.get_status() == TradeStatus.cctp_in_transit:
                        unresolved.append(trade)
            if unresolved:
                trade_ids = [t.trade_id for t in unresolved]
                raise RuntimeError(
                    f"Cannot start live trading: {len(unresolved)} CCTP bridge trade(s) "
                    f"still in transit after startup retry. Trade IDs: {trade_ids}. "
                    f"Resolve manually with trade-executor bridge-retry or receiveMessage."
                )

        # Resolve every vault through the shared hook before treasury valuation
        # and account checks. Ordinary settlement delays remain pending.
        vault_resolved = self.execution_model.resolve_pending_vault_settlements(
            state=state, ts=native_datetime_utc_now(),
        )
        if vault_resolved:
            logger.trade("Resolved %d vault settlement pending trade(s) on startup", len(vault_resolved))
        self.store.sync(state)

        if self.sync_treasury_on_startup:

            reserve_assets = list(universe.reserve_assets)
            startup_time = native_datetime_utc_now()
            logger.info(
                "Syncing treasury events for startup, startup time is %s",
                startup_time,
            )

            if self.sync_model.has_async_deposits():
                # Need value portfolio to sync Lagoon treasury

                logger.info("Async deposits - revaluing the portfolio before processing the deposit queue")
                self.update_position_valuations(
                    clock=startup_time,
                    state=state,
                    universe=universe,
                    execution_mode=execution_context.mode,
                    interest=True,
                )

            self.sync_model.sync_treasury(
                native_datetime_utc_now(),
                state,
                reserve_assets,
                post_valuation=True,
            )

            if self.sync_model.has_position_sync():
                logger.warning(
                    "sync_positions() requested by %s, but not supported on the startup sync. TODO.",
                    self.sync_model,
                )

            self.store.sync(state)

        if self.check_accounts is not False:
            logger.info("Performing startup accounting check")
            self.runner.check_accounts(
                universe,
                state
            )
        else:
            logger.info("Startup accounting check disabled (CHECK_ACCOUNTS=false)")

        # Store summary statistics in memory before doing anything else
        self.refresh_live_run_state(state, visualisation=self.visulisation, universe=universe, cycle_duration=self.cycle_duration)

        # A test path: do not wait until making the first trade
        # The first trade will be execute immediately, despite the time offset or tick
        if self.trade_immediately:
            ts = native_datetime_utc_now()
            if self.strategy_cycle_trigger == StrategyCycleTrigger.since_last_cycle_end:
                # Manual override path:
                #
                # `since_last_cycle_end` normally derives the logical strategy cycle
                # timestamp from the latest persisted successful cycle end timestamp.
                # That is the behaviour used by the rolling scheduler in live_cycle().
                #
                # However `trade_immediately` is intentionally a "run now" shortcut
                # used by startup/manual execution paths such as `--run-single-cycle`.
                # If we reused the persisted anchor here and the next anchored due time
                # was still in the future, we would stamp this immediate manual cycle
                # with a future logical timestamp, which is more misleading than using
                # the actual wall clock time for the forced run.
                #
                # Because of that, this first immediate cycle is intentionally
                # unanchored for `since_last_cycle_end`: it uses the current wall clock
                # timestamp instead of `last_end + cycle_duration`.
                #
                # This exception is temporary and local to the forced immediate cycle.
                # Once the cycle completes, `decision_cycle_ended_at` is persisted and
                # the following scheduled live cycles return to the normal anchored
                # `since_last_cycle_end` behaviour.
                strategy_cycle_timestamp = ts
            else:
                strategy_cycle_timestamp = calculate_live_strategy_cycle_timestamp(
                    self.strategy_cycle_trigger,
                    self.cycle_duration,
                    ts,
                    state,
                )
            logger.info("Trade immediately triggered, using timestamp %s, cycle is %d", ts, cycle)
            universe = self.tick(
                ts,
                self.cycle_duration,
                state,
                cycle,
                live=True,
                existing_universe=universe,
                strategy_cycle_timestamp=strategy_cycle_timestamp,
            )

        def die(exc: Exception):
            # Shutdown the scheduler and mark an clean exit
            nonlocal crash_exception
            logger.exception(exc)
            shutdown_event.set()
            scheduler.shutdown(wait=False)
            crash_exception = exc

        # Timed task to do the live trading cycles
        def live_cycle(strategy_cycle_timestamp: datetime.datetime | None = None):
            nonlocal cycle
            nonlocal universe
            nonlocal initial_hypercore_manifest
            nonlocal hypercore_poll_count
            try:

                # Correct the hot wallet nonce counter before we sign any trade,
                # in case the private key was used outside this process
                self.refresh_nonces("live_cycle")

                extra_debug_data = {}

                # Wall clock time
                unrounded_timestamp = native_datetime_utc_now()
                if strategy_cycle_timestamp is None:
                    strategy_cycle_timestamp = calculate_live_strategy_cycle_timestamp(
                        self.strategy_cycle_trigger,
                        self.cycle_duration,
                        unrounded_timestamp,
                        state,
                    )

                logger.info("Executing live strategy cycle %d, now is %s, decision slot is %s",
                            cycle,
                            unrounded_timestamp,
                            strategy_cycle_timestamp
                            )

                # If we are in trigger mode, poll until we have data available
                # and then immediately trigger the decision
                if self.strategy_cycle_trigger == StrategyCycleTrigger.trading_pair_data_availability:
                    universe_update_result = wait_for_universe_data_availability_jsonl(
                        strategy_cycle_timestamp,
                        self.client,
                        universe,
                        max_wait=self.max_data_delay,
                    )
                    logger.trade("Strategy cycle %d, universe updated result received: %s", cycle, universe_update_result)
                    universe = universe_update_result.updated_universe
                    extra_debug_data["universe_update_poll_cycles"] = universe_update_result.poll_cycles

                    # Do a data lag check.
                    # This is not 100% fool-proof check for multipair strategies,
                    # as we randomly pick one pair. However it should detect most of market data feed
                    # stale situtations.
                    last_candle_timestamp = universe.data_universe.candles.df.iloc[-1]["timestamp"].to_pydatetime().replace(tzinfo=None)
                    # We allow 30 minutes + time bucket size lag
                    if last_candle_timestamp is not None:
                        max_allowed_lag = self.max_live_data_lag_tolerance + universe.data_universe.time_bucket.to_timedelta()
                        lag = strategy_cycle_timestamp - last_candle_timestamp
                        if lag > max_allowed_lag:
                            logger.error("Aborting and waiting for manual restart after the data feed is fixed")
                            raise RuntimeError(f"Strategy market data lag exceeded.\n"
                                               f"Currently lag to the start of the last candle is {lag}, allowed max lag is {max_allowed_lag}.\n"
                                               f"Last candle is at {last_candle_timestamp}")
                elif self.strategy_cycle_trigger == StrategyCycleTrigger.hypercore_data_available:
                    if self.client is None:
                        raise RuntimeError("hypercore_data_available requires a Trading Strategy client")
                    state.pending_data_availability_slot = strategy_cycle_timestamp
                    self.store.sync(state)
                    if initial_hypercore_manifest is not None and strategy_cycle_timestamp == initial_hypercore_slot:
                        manifest = initial_hypercore_manifest
                        initial_hypercore_manifest = None
                        poll_count = 1
                    else:
                        manifest, poll_count = poll_hypercore_decision_snapshot(
                            create_vault_data_client(self.client),
                            strategy_cycle_timestamp,
                            snapshot_dir / "vault-prices.parquet",
                        )
                        if shutdown_event.is_set():
                            return
                        if manifest is None:
                            hypercore_poll_count += poll_count
                            # Release the single state-mutating worker between
                            # probes so valuation and settlement can still run.
                            schedule_live_cycle(
                                next_hypercore_poll(strategy_cycle_timestamp, native_datetime_utc_now()),
                                strategy_cycle_timestamp,
                            )
                            return
                    if shutdown_event.is_set():
                        return
                    hypercore_poll_count += poll_count
                    poll_count = hypercore_poll_count
                    hypercore_poll_count = 0
                    self.universe_options = replace(
                        self.universe_options,
                        end_at=strategy_cycle_timestamp - datetime.timedelta(microseconds=1),
                        vault_price_snapshot=snapshot_dir / "vault-prices.parquet",
                    )
                    extra_debug_data["hypercore_manifest_poll_count"] = poll_count
                    extra_debug_data["hypercore_manifest_published_at"] = manifest["published_at"]
                    extra_debug_data["hypercore_manifest_price_file_etag"] = manifest["price_file"]["etag"]
                    hypercore_chain = manifest["chains"].get(HYPERCORE_CHAIN_ID)
                    if hypercore_chain is not None:
                        extra_debug_data["hypercore_manifest_scan_ended_at"] = hypercore_chain["last_successful_price_scan_ended_at"]
                        extra_debug_data["hypercore_manifest_last_candle_at"] = hypercore_chain["last_candle_at"]
                    # The verified receipt gates the decision universe rebuild.
                    # A ready start-up receipt can already have supplied its bytes.
                    universe = None
                else:
                    # Force universe recreation on every cycle
                    universe = None

                # Shortcut universe downlado in forked mainnet test strategies
                if self.execution_context.mode == ExecutionMode.unit_testing_trading and not isinstance(self.execution_model, DummyExecutionModel):
                    # Dummy execution marks special test_trading_data_availability_based_strategy_cycle_trigger
                    universe = self.unit_testing_universe

                # Run the main strategy logic
                universe = self.tick(
                    unrounded_timestamp,
                    self.cycle_duration,
                    state,
                    cycle=cycle,
                    strategy_cycle_timestamp=strategy_cycle_timestamp,
                    existing_universe=universe,
                    live=True,
                    extra_debug_data=extra_debug_data,
                )

                if self.execution_context.mode == ExecutionMode.unit_testing_trading:
                    self.unit_testing_universe = universe

                logger.info("run_live() tick complete, universe is now %s", universe)

                if self.strategy_cycle_trigger == StrategyCycleTrigger.hypercore_data_available:
                    # Persist completion and clearing the pending slot together,
                    # so a restart inside this window cannot repeat the decision.
                    state.last_cycle_at = strategy_cycle_timestamp
                    state.cycle = cycle + 1
                    state.pending_data_availability_slot = None
                    self.store.sync(state)

                if self.strategy_cycle_trigger == StrategyCycleTrigger.since_last_cycle_end:
                    next_strategy_cycle_timestamp, next_run_at = calculate_since_last_cycle_end_schedule(
                        state,
                        self.cycle_duration,
                        native_datetime_utc_now(),
                    )
                    logger.info(
                        "Cycle %d completed, next rolling cycle timestamp is %s and wake-up is at %s",
                        cycle,
                        next_strategy_cycle_timestamp,
                        next_run_at,
                    )
                    schedule_live_cycle(next_run_at, next_strategy_cycle_timestamp)
                elif self.strategy_cycle_trigger == StrategyCycleTrigger.hypercore_data_available:
                    next_strategy_cycle_timestamp = strategy_cycle_timestamp + self.cycle_duration.to_timedelta()
                    schedule_live_cycle(next_strategy_cycle_timestamp, next_strategy_cycle_timestamp)

                # Post execution, update our statistics
                try:
                    # TODO: Visualisations are internally refreshed by runner
                    # this is somewhat bad architecture and refreshing run state should be a responsibility
                    # of a single component
                    self.refresh_live_run_state(state, cycle_duration=self.cycle_duration)
                except Exception as e:
                    # Failing to do the performance statistics is not fatal,
                    # because this does not contain any state changing events
                    logger.warning("refresh_live_run_state() failed in the live cycle: %s", e)
                    logger.exception(e)
                    pass

                # Go to sleep and
                # and advance to the next cycle
                cycle += 1
                state.cycle = cycle
                state.last_cycle_at = strategy_cycle_timestamp
                if len(state.portfolio.open_positions):
                    state.last_open_positions_cycle_at = strategy_cycle_timestamp

            except Exception as e:
                die(e)

            # Unit testing mode
            # Used e.g. test_strategy_cycle_trigger.py
            if self.max_cycles is not None:
                if cycle >= self.max_cycles:
                    logger.info("Max cycles reached. Cycle %d, max %d", cycle, self.max_cycles)
                    shutdown_event.set()
                    scheduler.shutdown(wait=False)

            run_state.completed_cycle = cycle
            run_state.cycles += 1
            self.refresh_live_run_state(state, cycle_duration=self.cycle_duration)

            # Reset the background watchdog timer
            mark_alive(watchdog_registry, "live_cycle")

        # Timed task to update the valuation of open positions and collect statistics
        def live_positions():
            nonlocal universe
            nonlocal stats_refresh_shutdown_requested

            # We cannot update valuations until we know
            # trading pair universe, because to know the valuation of the position
            # we need to know the route how to sell the token of the position
            if universe is None:
                logger.info("Universe not yet downloaded")
                return

            try:
                ts = native_datetime_utc_now()

                # Post-valuation settlement below broadcasts an on-chain NAV update,
                # so correct the nonce counter before anything is signed
                self.refresh_nonces("live_positions")

                # Post-valuation settlement runs automatically for all Lagoon-style
                # vaults (async deposits) — no environment variable to misconfigure
                # between deployments. It reconciles reserve cash from on-chain before
                # the statistics point is written. This matters most for GMX strategies,
                # where an external FreqTrade instance moves reserve cash between the
                # Lagoon Safe and GMX outside the trade executor, leaving the tracked
                # reserve balance stale; recording statistics before reconciliation
                # produced spurious NAV spikes on the public equity curve. See
                # https://github.com/tradingstrategy-ai/trade-executor/pull/1558#issuecomment-4925733588
                post_settlement = self.sync_model.has_async_deposits()

                logger.info(
                    "Starting live position valuation refresh at %s, post valuation settlement: %s",
                    ts,
                    post_settlement,
                )

                # Recover consumed withdrawal tickets before valuation, using the
                # same persisted trades and pre-broadcast callback as live ticks.
                # The scheduler serialises all state writers on its single worker.
                self.execution_model.resolve_pending_vault_settlements(state=state, ts=ts)
                self.store.sync(state)

                # Revalue positions first so sync_treasury()'s position freshness check
                # and on-chain NAV posting see fresh valuations, but hold the statistics
                # write until treasury settlement has reconciled reserve cash to on-chain.
                # Writing statistics before reconciliation combines a stale reserve balance
                # with a fresh position valuation and records a spurious NAV spike when
                # an external system (e.g. FreqTrade) has moved cash in or out of the vault.
                self.update_position_valuations(ts, state, universe, execution_context.mode, skip_statistics=post_settlement)

                if post_settlement:
                    logger.info("Running post-valuation treasury settlement after live position valuation refresh")
                    self.sync_model.sync_treasury(
                        ts,
                        state,
                        list(universe.reserve_assets),
                        post_valuation=True,
                    )
                    state.uptime.record_post_valuation_settlement_complete()

                    # The single statistics write of this refresh:
                    # reconciled reserve cash + freshly revalued positions.
                    self.update_position_valuations(ts, state, universe, execution_context.mode)

                state.uptime.record_stats_refresh_complete()

                self.store.sync(state)

                self.refresh_live_run_state(state, cycle_duration=self.cycle_duration)
            except UnconfirmedTreasurySync as e:
                logger.warning("Live position treasury sync deferred: %s", e)
                self.store.sync(state)
                return
            except Exception as e:
                logger.exception("Live position valuation refresh failed")
                die(e)
                return

            run_state.position_revaluations += 1
            run_state.bumb_refreshed()
            logger.info(
                "Live position valuation refresh finished, position_revaluations=%d, stats_refresh_completed=%d",
                run_state.position_revaluations,
                state.uptime.stats_refresh_completed,
            )

            if self.stats_refresh_unit_testing and self.execution_context.mode == ExecutionMode.unit_testing_trading:
                if not stats_refresh_shutdown_requested:
                    logger.info("Stats refresh unit testing hook triggered, shutting down after the first refresh")
                    stats_refresh_shutdown_requested = True
                    shutdown_event.set()
                    scheduler.shutdown(wait=False)

        # Timed task to do the stop loss checks
        def live_trigger_checks():
            nonlocal universe

            # We cannot update valuations until we know
            # trading pair universe, because to know the valuation of the position
            # we need to know the route how to sell the token of the position
            if universe is None:
                logger.info("Universe not yet downloaded")
                return

            try:
                ts = native_datetime_utc_now()

                # Stop loss and take profit triggers may execute trades
                self.refresh_nonces("live_trigger_checks")

                self.check_position_triggers(ts, state, universe)
            except Exception as e:
                die(e)

            run_state.position_trigger_checks += 1
            run_state.bumb_refreshed()

        # Set up live trading tasks using APScheduler
        executors = {
            'default': ThreadPoolExecutor(1),  # Background executor for all state-mutating tasks
        }
        start_time = datetime.datetime(1970, 1, 1)
        logger.info(
            "Live scheduler configuration: cycle_duration=%s, strategy_cycle_trigger=%s, "
            "stats_refresh_frequency=%s, "
            "position_trigger_check_frequency=%s",
            self.cycle_duration,
            self.strategy_cycle_trigger,
            self.stats_refresh_frequency,
            self.position_trigger_check_frequency,
        )

        # We use a single worker thread to run our various tasks.
        # Any task blocks other tasks - there is no parallelism or multithread support at the moment.
        # Multithread support would need making the architecture more complex with various locks
        # that could then be additional source of bugs.
        scheduler = BlockingScheduler(
            executors=executors,
            timezone=datetime.timezone.utc
        )

        def schedule_live_cycle(run_at: datetime.datetime, strategy_cycle_timestamp: datetime.datetime):
            """Schedule the next rolling live cycle as a one-shot task."""

            logger.info(
                "Scheduling rolling live cycle for wake-up at %s with logical cycle timestamp %s",
                run_at,
                strategy_cycle_timestamp,
            )
            scheduler.add_job(
                live_cycle,
                "date",
                run_date=run_at,
                args=[strategy_cycle_timestamp],
                id="live_cycle_rolling",
                executor="default",
                replace_existing=True,
                misfire_grace_time=None,
            )

        if self.strategy_cycle_trigger == StrategyCycleTrigger.since_last_cycle_end:
            next_strategy_cycle_timestamp, next_run_at = calculate_since_last_cycle_end_schedule(
                state,
                self.cycle_duration,
                native_datetime_utc_now(),
            )
            logger.info(
                "Live cycle set to trigger from previous cycle end, next logical cycle timestamp is %s and wake-up is at %s",
                next_strategy_cycle_timestamp,
                next_run_at,
            )
            schedule_live_cycle(next_run_at, next_strategy_cycle_timestamp)
        elif self.strategy_cycle_trigger == StrategyCycleTrigger.hypercore_data_available:
            # A verified receipt obtained before the deadline remains usable
            # after warm-up; otherwise an expired slot failed above.
            next_run_at = native_datetime_utc_now()
            next_strategy_cycle_timestamp = initial_hypercore_slot
            logger.info(
                "Live cycle set to trigger on HyperCore data availability for slot %s, wake-up at %s",
                next_strategy_cycle_timestamp,
                next_run_at,
            )
            schedule_live_cycle(next_run_at, next_strategy_cycle_timestamp)
        elif self.cycle_duration == CycleDuration.cycle_7d and self.max_cycles == None:
            # Assume 7d without offset is Monday midnight
            logger.info("Live cycle set to trigger Monday midnight")
            # https://apscheduler.readthedocs.io/en/3.x/modules/triggers/cron.htmlgit-ad
            scheduler.add_job(
                live_cycle,
                'cron',  # Use fixed timepoint instead of internal
                day_of_week=0,
                hour=0,
                minute=0,
                second=0,
                id="live_cycle_cron",
                executor="default",
                replace_existing=True,
                misfire_grace_time=None,  # Will always run the job no matter how late it is
            )
        else:
            # Core live trade execution loop
            seconds = self.cycle_duration.to_timedelta().total_seconds()
            logger.info(
                "Live cycle set to trigger seconds %d, start time %s, offset %s",
                seconds,
                start_time,
                tick_offset
            )
            scheduler.add_job(
                live_cycle,
                'interval',
                seconds=seconds,
                start_date=start_time + tick_offset,
                id="live_cycle_interval",
                executor="default",
                replace_existing=True,
                misfire_grace_time=None,  # Will always run the job no matter how late it is
            )

        if self.stats_refresh_frequency not in (datetime.timedelta(0), None):
            scheduler.add_job(
                live_positions,
                'interval',
                seconds=self.stats_refresh_frequency.total_seconds(),
                start_date=start_time,
                id="live_positions",
                executor="default",
                replace_existing=True,
                misfire_grace_time=None,
            )
        else:
            logger.info("Live position valuation refresh job disabled: stats_refresh_frequency=%s", self.stats_refresh_frequency)

        if self.position_trigger_check_frequency not in (datetime.timedelta(0), None):
            scheduler.add_job(
                live_trigger_checks,
                'interval',
                seconds=self.position_trigger_check_frequency.total_seconds(),
                start_date=start_time,
                id="live_trigger_checks",
                executor="default",
                replace_existing=True,
                misfire_grace_time=None,
            )
        else:
            logger.info("Live trigger check job disabled: position_trigger_check_frequency=%s", self.position_trigger_check_frequency)

        for job in scheduler.get_jobs():
            logger.info(
                "Scheduled live job: id=%s, trigger=%s, executor=%s, next_run_time=%s",
                job.id,
                job.trigger,
                job.executor,
                getattr(job, "next_run_time", None),
            )

        def listen_error(event):
            if event.code == EVENT_JOB_MAX_INSTANCES:
                logger.warning("Scheduled task skipped because max instances are already running. event: %s", event)
            elif event.code == EVENT_JOB_MISSED:
                logger.warning("Scheduled task missed its run time. event: %s", event)
            elif hasattr(event, 'exception') and event.exception:
                logger.info("Scheduled task received exception. event: %s, exception: %s", event, event.exception)
            else:
                logger.error("Should not happen")

        scheduler.add_listener(listen_error, EVENT_JOB_ERROR | EVENT_JOB_MISSED | EVENT_JOB_MAX_INSTANCES)

        # Display version information on the trade log
        version_info = self.run_state.version
        logger.trade(str(version_info))

        single_shot = self.trade_immediately and self.max_cycles == 1

        # Avoid starting a scheduler if we do --run-single-cycle
        if not single_shot:
            try:
                # https://github.com/agronholm/apscheduler/discussions/683
                scheduler.start()
            except KeyboardInterrupt:
                # https://github.com/agronholm/apscheduler/issues/338
                shutdown_event.set()
                scheduler.shutdown(wait=False)
                raise
            except Exception as e:
                shutdown_event.set()
                logger.error("Scheduler raised an exception %s", e)
                raise

            logger.info("Scheduler finished - down the live trading loop")

        if crash_exception:
            raise LiveSchedulingTaskFailed("trade-executor closed because one of the scheduled tasks failed") from crash_exception

        return self.debug_dump_state

    def setup(self) -> State:
        """Set up the main loop of trade executor.

        Main entry point to the loop.

        - Chooses between live and backtesting execution mode

        - Loads or creates the initial state

        - Sets up strategy runner

        :return:
            Loaded execution state
        """

        state = self.init_state()

        if not self.is_backtest():
            if not self.sync_model.is_ready_for_live_trading(state):
                raise RuntimeError(f"{self.sync_model} not initialised for live trading - run trade-executor init command first")

        self.init_execution_model()

        run_description: StrategyExecutionDescription = self.strategy_factory(
            execution_model=self.execution_model,
            execution_context=self.execution_context,
            timed_task_context_manager=self.timed_task_context_manager,
            sync_model=self.sync_model,
            valuation_model_factory=self.valuation_model_factory,
            pricing_model_factory=self.pricing_model_factory,
            approval_model=self.approval_model,
            client=self.client,
            routing_model=self.routing_model,
            run_state=self.run_state,
            create_indicators=self.create_indicators,
            parameters=self.parameters,
            visualisation=self.visulisation,
            max_price_impact=self.max_price_impact,
            check_accounts=self.check_accounts,
            state_path=getattr(self.store, "path", None),
            strategy_id=self.run_state.executor_id if self.run_state else None,
        )

        self.init_live_run_state(run_description)

        # Deconstruct strategy input
        self.runner: StrategyRunner = run_description.runner

        self.universe_model = run_description.universe_model

        # TODO: Do this only when doing backtesting in a notebook
        # self.set_start_and_end()

        # Load cycle_duration from v0.1 strategies,
        # if not given from the command line to override backtesting data
        if run_description.cycle_duration and not self.cycle_duration:
            self.cycle_duration = run_description.cycle_duration

        assert self.cycle_duration is not None, "Did not get strategy cycle duration from constructor or strategy run description"

        return state

    def set_backtest_start_and_end(self):
        """Set up backtesting start and end times. If no start, end, or lookback info provided, will set automatically to the entire available data range."""
        if self.minimum_data_lookback_range is not None:
            assert not self.backtest_start or not self.backtest_end, "You must not give start_at and end_at if you give minimum_data_lookback_range. minimum_data_lookback_range automatically ends at the current time."
            assert isinstance(self.minimum_data_lookback_range, datetime.timedelta), "minimum_data_lookback_range must be a datetime.timedelta"

            self.backtest_end = datetime.datetime.now()
            self.backtest_start = self.backtest_end - self.minimum_data_lookback_range

        # set automatically if not given
        if self.backtest_start is None:
            u = self.universe_model.construct_universe(
                ts=self.backtest_start,
                mode=self.execution_context.mode,
                options=self.universe_options,
                execution_model=self.execution_model,
                strategy_parameters=self.parameters,
            )

            if u.universe.candles is not None:
                s, e = u.universe.candles.get_timestamp_range()
                self.backtest_start = s.to_pydatetime().replace(tzinfo=None)
                self.backtest_end = e.to_pydatetime().replace(tzinfo=None)

                logger.info("Automatically using %s - %s for backtest start and end", self.backtest_start, self.backtest_end)

    def run_with_state(self, state: State) -> dict:
        """Run live or backtest execution with an already prepared state.

        :meth:`run` calls this after setup, while tests may call it directly
        with fixture state. Centralising dispatch here guarantees runner-owned
        resources are closed on a normal stop, unit-test early stop, or error;
        the live decision recorder depends on this to checkpoint and release
        its DuckDB connection.

        :return:
            Debug state where each key is the cycle number

        :raise:
            Any exception thrown from this function should be considered as live execution error,
            not a start up error.

        The runner is always closed before returning or propagating an error.
        """
        # TODO: Refactor
        try:
            if self.is_backtest():
                # Walk through backtesting range
                return self.run_backtest(state)
            else:
                return self.run_live(state)
        finally:
            # The recorder owns a DuckDB connection. Close it on normal exit,
            # unit-test early exit, and strategy failure alike.
            close = getattr(self.runner, "close", None)
            if callable(close):
                close()

    def run(self):
        """Start the execution.

        .. note::

            Legacy entry point
        """
        # TODO: Refactor
        state = self.setup()
        return self.run_with_state(state)

    def run_and_setup_backtest(self):
        state = self.setup()
        return self.run_backtest(state)
