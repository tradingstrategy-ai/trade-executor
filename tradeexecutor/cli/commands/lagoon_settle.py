"""Settle Lagoon NAV and pending investor subscriptions or redemptions.

State writer ownership is acquired at the command boundary. See
:func:`lagoon_settle` for non-writing modes and contention behaviour.

- Works in theory with any other similar vault, but has not been tested
"""

import datetime
from pathlib import Path
from typing import Optional
from typer import Option

from . import shared_options
from .app import app
from tradeexecutor.cli.state_lock import with_state_lock
from ..bootstrap import prepare_executor_id, prepare_cache_and_token_cache, create_web3_config, create_state_store, \
    create_execution_and_sync_model, resolve_deployment_file, create_client, configure_default_chain
from .lagoon_utils import resolve_state_store
from ..log import setup_logging
from ...strategy.approval import UncheckedApprovalModel
from ...strategy.bootstrap import make_factory_from_strategy_mod
from ...strategy.description import StrategyExecutionDescription
from ...strategy.execution_context import ExecutionContext, ExecutionMode
from ...strategy.execution_model import AssetManagementMode
from ...strategy.run_state import RunState
from ...strategy.strategy_module import read_strategy_module, StrategyModuleInformation
from ...strategy.trading_strategy_universe import TradingStrategyUniverseModel
from ...utils.timer import timed_task
from tradeexecutor.cli.settle_vault import settle_vault
from eth_defi.compat import native_datetime_utc_now


@app.command()
@shared_options.with_json_rpc_options()
@with_state_lock(read_only=lambda options: options["simulate"])
def lagoon_settle(
    id: str = shared_options.id,

    strategy_file: Path = shared_options.strategy_file,
    trading_strategy_api_key: str = shared_options.trading_strategy_api_key,
    vault_pro_api_key: str = shared_options.vault_pro_api_key,
    state_file: Optional[Path] = shared_options.state_file,
    cache_path: Optional[Path] = shared_options.cache_path,

    log_level: str = shared_options.log_level,
    rpc_kwargs: dict | None = None,
    private_key: str = shared_options.private_key,

    asset_management_mode: AssetManagementMode = shared_options.asset_management_mode,
    vault_address: Optional[str] = shared_options.vault_address,
    vault_adapter_address: Optional[str] = shared_options.vault_adapter_address,
    vault_payment_forwarder_address: Optional[str] = shared_options.vault_payment_forwarder,
    min_gas_balance: Optional[float] = shared_options.min_gas_balance,
    max_slippage: float = shared_options.max_slippage,

    confirmation_block_count: int = shared_options.confirmation_block_count,

    # Test EVM backend when running e2e tests
    test_evm_uniswap_v2_router: Optional[str] = shared_options.test_evm_uniswap_v2_router,
    test_evm_uniswap_v2_factory: Optional[str] = shared_options.test_evm_uniswap_v2_factory,
    test_evm_uniswap_v2_init_code_hash: Optional[str] = shared_options.test_evm_uniswap_v2_init_code_hash,

    unit_testing: bool = shared_options.unit_testing,
    simulate: bool = shared_options.simulate,
    sync_interest: bool = True,
    force_valuation: bool = Option(False, "--force-valuation", help="Post the calculated NAV even below the usual change threshold, for example before a final investor withdrawal. Guard limits and cooldowns still apply."),
    hypersync_api_key: str | None = shared_options.hypersync_api_key,
    use_hypersync: bool = shared_options.use_hypersync,
):
    """Settle the Lagoon vault NAV and deposits.

    - Updates vault NAV
    - Syncs the latest reserve deposits and redemptions
    - Optionally syncs lending interest rates before valuation (default: True)

    A writing invocation exclusively owns the state file through cleanup. If
    another writer owns it, the command exits with status 1 before loading state or
    submitting transactions. Stop the daemon before running a writing command.

    Simulation does not acquire writer ownership or save state.

    :param state_file:
        Executor JSON path, resolved before locking and used for all state
        operations. CLI option help describes the remaining arguments and
        environment variables.
    :raises click.ClickException:
        Another writer owns the selected state file.
    """
    hypersync_api_key = hypersync_api_key if use_hypersync and not simulate else None
    id = prepare_executor_id(id, strategy_file)

    logger = setup_logging(log_level=log_level)

    mod: StrategyModuleInformation = read_strategy_module(strategy_file)

    cache_path, token_cache = prepare_cache_and_token_cache(
        id,
        cache_path,
        unit_testing=unit_testing,
    )

    web3config = create_web3_config(**rpc_kwargs, simulate=simulate)

    if not web3config.has_any_connection():
        raise RuntimeError("Vault deploy requires that you pass JSON-RPC connection to one of the networks")

    configure_default_chain(web3config, mod)

    execution_model, sync_model, valuation_model_factory, pricing_model_factory = create_execution_and_sync_model(
        asset_management_mode=asset_management_mode,
        private_key=private_key,
        web3config=web3config,
        confirmation_timeout=datetime.timedelta(seconds=60),
        confirmation_block_count=confirmation_block_count,
        min_gas_balance=min_gas_balance,
        max_slippage=max_slippage,
        vault_address=vault_address,
        vault_adapter_address=vault_adapter_address,
        vault_payment_forwarder_address=vault_payment_forwarder_address,
        routing_hint=mod.trade_routing,
        unit_testing=unit_testing,
        token_cache=token_cache,
        deployment_file=resolve_deployment_file(id, state_file),
        hypersync_api_key=hypersync_api_key,
    )

    client, routing_model = create_client(
        mod=mod,
        web3config=web3config,
        trading_strategy_api_key=trading_strategy_api_key,
        vault_pro_api_key=vault_pro_api_key,
        cache_path=cache_path,
        test_evm_uniswap_v2_factory=test_evm_uniswap_v2_factory,
        test_evm_uniswap_v2_router=test_evm_uniswap_v2_router,
        test_evm_uniswap_v2_init_code_hash=test_evm_uniswap_v2_init_code_hash,
        clear_caches=False,
    )
    # Static/code-defined universes can settle a Lagoon vault without a
    # Trading Strategy API client.  This is used by external-account monitors
    # whose valuation comes from the protocol's public API instead of candle
    # data.

    state_path, store = resolve_state_store(id, state_file)

    assert not store.is_pristine(), f"Strategy state file does not exist: {state_path}"
    state = store.load()
    if not simulate:
        execution_model.set_pre_broadcast_state_sync_callback(lambda: store.sync(state))

    if simulate:
        def break_sync(x):
            """Reject accidental persistence from the simulated settlement path.

            :param x:
                Unused state argument required by the store sync interface.
            :raises NotImplementedError:
                Every call is refused so fork-only settlement cannot be saved.
            """
            raise NotImplementedError("Cannot save state when simulating")
        store.sync = break_sync

        logger.info("Simulating test trades")

    interactive = not (unit_testing or simulate)

    execution_context = ExecutionContext(
        mode=ExecutionMode.one_off,
        timed_task_context_manager=timed_task,
        engine_version=mod.trading_strategy_engine_version,
    )

    # Set up the strategy engine
    factory = make_factory_from_strategy_mod(mod)
    run_description: StrategyExecutionDescription = factory(
        execution_model=execution_model,
        execution_context=execution_context,
        timed_task_context_manager=execution_context.timed_task_context_manager,
        sync_model=sync_model,
        valuation_model_factory=valuation_model_factory,
        pricing_model_factory=pricing_model_factory,
        approval_model=UncheckedApprovalModel(),
        client=client,
        routing_model=routing_model,
        run_state=RunState(),
    )

    universe_options = mod.get_universe_options(execution_context.mode)

    # We construct the trading universe to know what's our reserve asset.
    # Pass the state: a universe built in code, such as a Lighter vault with
    # sub-accounts, resolves its deployed account indices from it.
    universe_model: TradingStrategyUniverseModel = run_description.universe_model
    ts = native_datetime_utc_now()
    universe = universe_model.construct_universe(
        ts,
        execution_context.mode,
        universe_options,
        strategy_parameters=mod.parameters,
        execution_model=execution_model,
        state=state,
    )

    runner = run_description.runner
    routing_state, pricing_model, valuation_model = runner.setup_routing(universe)

    settle_vault(
        web3config.get_default(),
        execution_model=execution_model,
        pricing_model=pricing_model,
        sync_model=sync_model,
        state=state,
        universe=universe,
        routing_model=runner.routing_model,
        routing_state=routing_state,
        unit_testing=unit_testing,
        valuation_model=valuation_model,
        sync_interest=sync_interest,
        execution_context=execution_context,
        force_valuation=force_valuation,
    )

    # Store the test trade data in the strategy history
    if not simulate:
        store.sync(state)

    logger.info("All ok")
