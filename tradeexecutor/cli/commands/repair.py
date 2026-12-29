"""Repair interrupted trades and inconsistent executor position state.

State writer ownership is acquired at the command boundary. See
:func:`repair` for non-writing modes and contention behaviour.
"""
import datetime
from pathlib import Path
from typing import Optional
from typer import Option

from eth_defi.compat import native_datetime_utc_now

from . import shared_options
from .app import app
from tradeexecutor.cli.state_lock import with_state_lock
from ..bootstrap import prepare_executor_id, create_execution_and_sync_model, resolve_deployment_file, prepare_cache, create_web3_config, create_client, configure_default_chain, backup_state
from ..log import setup_logging
from ...ethereum.lagoon.vault import LagoonVaultSyncModel
from ...ethereum.rebroadcast import rebroadcast_all
from ...ethereum.vault.hypercore_withdrawal_recovery import clear_rejected_first_stage_withdrawals
from ...ethereum.velvet.execution import VelvetExecution
from ...ethereum.velvet.vault import VelvetVaultSyncModel
from ...ethereum.velvet.velvet_enso_routing import VelvetEnsoRouting
from ...ethereum.lighter.lighter_pool_routing import recover_refused_lighter_pool_mints
from ...ethereum.lighter.transfer_verification import reconcile_verified_lighter_transfers, recover_unmined_lighter_deposits
from ...exchange_account.lighter_operator import load_lighter_signers
from ...state.repair import repair_trades, repair_tx_not_generated, repair_zero_quantity
from ...state.trade import has_unresolved_hypercore_accounting
from ...strategy.approval import UncheckedApprovalModel
from ...strategy.bootstrap import make_factory_from_strategy_mod
from ...strategy.description import StrategyExecutionDescription
from ...strategy.execution_context import ExecutionContext, ExecutionMode
from ...strategy.execution_model import AssetManagementMode
from ...strategy.generic.generic_pricing_model import GenericPricing
from ...strategy.run_state import RunState
from ...strategy.strategy_module import read_strategy_module
from ...strategy.trading_strategy_universe import TradingStrategyUniverseModel, refresh_vault_universe_metadata_cache
from ...strategy.universe_model import UniverseOptions
from ...utils.timer import timed_task


@app.command()
@shared_options.with_json_rpc_options()
@with_state_lock()
def repair(
    id: str = shared_options.id,
    name: Optional[str] = shared_options.name,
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
    auto_approve: bool = Option(False, envvar="AUTO_APPROVE", help="Approve the repair trade without asking for confirmation"),
    lighter_operator_record_file: Path | None = shared_options.lighter_operator_record_file,
    lighter_sub_account_operator_record_files: str | None = shared_options.lighter_sub_account_operator_record_files,
    hypersync_api_key: str | None = shared_options.hypersync_api_key,
    use_hypersync: bool = shared_options.use_hypersync,
):
    """Repair broken state.

    Attempt to repair a broken strategy execution state.

    The actions may include

    - If a trade failed and blockchain tx has been marked as reverted,
      undo this trade in the internal accounting

    - If a transaction has been broadcast and can now be confirmed,
      confirm this trade

    - If Lighter refused a pool purchase after its USDC was deposited, check
      the Lighter account, undo the purchase and keep the USDC as idle collateral

    - For an unfinished broadcast trade without a HyperCore capital-at-risk
      marker, inspect its recorded transactions before attempting rebroadcast

    A zero-quantity HyperCore position can still have USDC in transit. Such a
    trade is not refunded or rebroadcast. Repairs for unrelated never-broadcast
    trades are saved. The command warns about unresolved capital, which must
    be reconciled with ``correct-accounts`` before restarting the executor.
    Review ``correct-accounts --dry-run`` before any live recovery.

    See also check-accounts and correct-accounts commands.

    A writing invocation exclusively owns the state file through cleanup. If
    another writer owns it, the command exits with status 1 before loading state or
    submitting transactions. Stop the daemon before running a writing command.

    :param state_file:
        Executor JSON path, resolved before locking and used for all state
        operations. CLI option help describes the remaining arguments and
        environment variables.
    :raises click.ClickException:
        Another writer owns the selected state file.
    """

    hypersync_api_key = hypersync_api_key if use_hypersync else None
    id = prepare_executor_id(id, strategy_file)

    logger = setup_logging(log_level=log_level)

    mod = read_strategy_module(strategy_file)

    cache_path = prepare_cache(id, cache_path)

    execution_context = ExecutionContext(
        mode=ExecutionMode.one_off,
        timed_task_context_manager=timed_task,
        engine_version=mod.trading_strategy_engine_version,
    )

    web3config = create_web3_config(
        **rpc_kwargs,
        unit_testing=unit_testing,
    )

    assert web3config, "No RPC endpoints given. A working JSON-RPC connection is needed for check-wallet"

    if not web3config.has_any_connection():
        raise RuntimeError("Repair requires that you pass JSON-RPC connection to one of the networks")

    configure_default_chain(web3config, mod)
    web3 = web3config.get_default()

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
        asset_management_mode=asset_management_mode,  # Needed for Velvet
    )
    # Static code-defined universes, including Lighter account monitoring, do
    # not need a Trading Strategy data client. Vault metadata refresh remains
    # available for data-backed strategies when a client was configured.
    if client is not None:
        refresh_vault_universe_metadata_cache(client)

    if not state_file:
        state_file = f"state/{id}.json"

    store, state = backup_state(state_file, unit_testing=unit_testing)
    if isinstance(sync_model, LagoonVaultSyncModel):
        recover_unmined_lighter_deposits(
            state,
            web3,
            safe_address=sync_model.get_token_storage_address(),
            interactive=not auto_approve,
            save=lambda: store.sync(state),
        )
        recovered_mints = recover_refused_lighter_pool_mints(
            state,
            sync_model.lighter_pool_account,
            interactive=not auto_approve,
            save=lambda: store.sync(state),
        )
        if recovered_mints:
            logger.info("Repaired refused Lighter pool buy(s) %s", [trade.trade_id for trade in recovered_mints])

    reconciled_transfers = reconcile_verified_lighter_transfers(
        state,
        web3,
        mutate=True,
        signers=load_lighter_signers(lighter_operator_record_file, lighter_sub_account_operator_record_files),
        hypersync_api_key=hypersync_api_key,
    )
    if reconciled_transfers:
        store.sync(state)
        logger.info(
            "Reconciled %d completed external-account transfer(s)",
            len(reconciled_transfers),
        )

    # A HyperCore withdrawal rejected after its EVM receipt may carry a
    # stranded-perp marker although the vault kept the funds. Clear it from
    # a fresh equity read so the failed sell is repaired below instead of
    # being deferred to a transit recovery that has nothing to recover.
    if isinstance(sync_model, LagoonVaultSyncModel):
        cleared_withdrawals = clear_rejected_first_stage_withdrawals(
            state.portfolio.get_all_trades(),
            safe_address=sync_model.get_token_storage_address(),
        )
        if cleared_withdrawals:
            store.sync(state)
            logger.info(
                "Cleared rejected HyperCore withdrawal marker(s) from trade(s) %s",
                [trade.trade_id for trade in cleared_withdrawals],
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

    # We construct the trading universe to know what's our reserve asset
    universe_model: TradingStrategyUniverseModel = run_description.universe_model
    ts = native_datetime_utc_now()
    universe = universe_model.construct_universe(
        ts,
        ExecutionMode.preflight_check,
        universe_options,
        execution_model=run_description.runner.execution_model,
        strategy_parameters=mod.parameters,
        state=state,
    )

    runner = run_description.runner
    routing_model = runner.routing_model
    routing_state, pricing_model, valuation_method = runner.setup_routing(universe)

    # Trip wire for Velvet integration, as Velvet needs its special Enso path
    if asset_management_mode == AssetManagementMode.velvet:
        assert isinstance(execution_model, VelvetExecution), f"Got: {execution_model}"
        assert isinstance(sync_model, VelvetVaultSyncModel), f"Got: {sync_model}"
        assert isinstance(pricing_model, GenericPricing), f"Got: {pricing_model}"
        # TODO: Clean up this parameter passing in some point
        assert isinstance(runner.routing_model, VelvetEnsoRouting), f"Got: {runner.routing_model}"
        assert routing_model is None, f"Got: {routing_model}"

    # Persist no-transaction repairs before examining broadcast trades: a
    # later custody error must not discard the safe partial progress.
    repair_tx_not_generated(state, interactive=(not auto_approve))
    store.sync(state)

    sync_model.resync_nonce()

    trades, txs = rebroadcast_all(
        web3,
        state,
        execution_model,
        runner.routing_model,  # runner. -> Needed for Velvet
        routing_state
    )
    logger.info("Rebroadcast fixed %d trades", len(trades))
    for t in trades:
        logger.info("Trade %s", t)
        for tx in t.blockchain_transactions:
            logger.info("Transaction %s", tx)

    store.sync(state)

    repair_zero_quantity(
        state,
        interactive=(not auto_approve),
    )

    report = repair_trades(
        state,
        attempt_repair=True,
        interactive=(not auto_approve),
    )

    store.sync(state)

    logger.info(f"Repair report:\n{report}")
    unresolved = [
        trade.trade_id
        for trade in state.portfolio.get_all_trades()
        if has_unresolved_hypercore_accounting(trade)
    ]
    if unresolved:
        logger.warning(
            "Repair deferred HyperCore trade(s) %s: live custody still requires reconciliation with correct-accounts; review correct-accounts --dry-run first",
            unresolved,
        )
