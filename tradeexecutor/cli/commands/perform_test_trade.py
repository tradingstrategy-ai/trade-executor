"""Exercise selected trading routes with small test trades.

State writer ownership is acquired at the command boundary. See
:func:`perform_test_trade` for non-writing modes and contention behaviour.

To test a spot trading pair:

.. code-block:: python

    cli.main(args=["perform-test-trade", "--pair", "(arbitrum, vault, gmUSDC, USDC)"], standalone_mode=False)

To test a vault:
"""

import datetime
from decimal import Decimal
from pathlib import Path
from typing import Optional
from typer import Option

from eth_defi.compat import native_datetime_utc_now
from tradingstrategy.chain import ChainId

from .app import app
from tradeexecutor.cli.state_lock import with_state_lock
from .pair_mapping import parse_pair_data
from ..bootstrap import prepare_executor_id, prepare_cache_and_token_cache, create_web3_config, create_state_store, \
    create_execution_and_sync_model, create_lighter_key_management, resolve_deployment_file, create_client, configure_default_chain, \
    check_universe_chains_have_rpc, check_universe_chains_have_gas, \
    check_universe_contracts_resolve
from ..log import setup_logging
from ..slippage import configure_max_slippage_tolerance
from ..testtrade import get_lighter_transfer_signer_accounts, make_lighter_transfer_test_trade, make_test_trade, parse_lighter_transfer
from ...exchange_account.lighter import get_lighter_master_pair, has_lighter_exchange_account_pairs
from ...ethereum.routing_state import OutOfBalance
from ...ethereum.velvet.execution import VelvetExecution
from ...ethereum.velvet.vault import VelvetVaultSyncModel
from ...ethereum.velvet.velvet_enso_routing import VelvetEnsoRouting
from ...strategy.approval import UncheckedApprovalModel
from ...strategy.bootstrap import make_factory_from_strategy_mod
from ...strategy.description import StrategyExecutionDescription
from ...strategy.execution_context import ExecutionContext, ExecutionMode
from ...strategy.execution_model import AssetManagementMode, ExecutionModel
from ...strategy.generic.generic_pricing_model import GenericPricing
from ...strategy.run_state import RunState
from ...strategy.strategy_module import read_strategy_module, StrategyModuleInformation
from ...strategy.trading_strategy_universe import TradingStrategyUniverseModel
from ...strategy.valuation_update import update_position_valuations
from ...utils.timer import timed_task
from tradeexecutor.cli.commands import shared_options
from eth_defi.compat import native_datetime_utc_now


@app.command()
@shared_options.with_json_rpc_options()
@with_state_lock(read_only=lambda options: options["simulate"])
def perform_test_trade(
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
    confirmation_timeout: int = shared_options.confirmation_timeout,

    # Test EVM backend when running e2e tests
    test_evm_uniswap_v2_router: Optional[str] = shared_options.test_evm_uniswap_v2_router,
    test_evm_uniswap_v2_factory: Optional[str] = shared_options.test_evm_uniswap_v2_factory,
    test_evm_uniswap_v2_init_code_hash: Optional[str] = shared_options.test_evm_uniswap_v2_init_code_hash,
    unit_testing: bool = shared_options.unit_testing,

    # for multipair strategies
    pair: Optional[str] = shared_options.pair,
    lending_reserve: Optional[str] = Option(None, "--lending-reserve", envvar="LENDING_RESERVE", help="A lending reserve description to test Aave deposits"),
    all_pairs: bool = shared_options.all_pairs,
    all_vaults: bool = shared_options.all_vaults,

    buy_only: bool = Option(False, "--buy-only/--no-buy-only", help="Only perform the buy side of the test trade - leave position open."),
    close_only: bool = Option(False, "--close-only", help="Close or resume one home-chain vault test position with synchronous deposits selected with --pair; do not deposit again."),
    single_pair: bool = Option(False, help="Test single pair in the trading universe."),
    test_short: bool = Option(True, "--test-short/--no-test-short", help="Perform test short trades as well."),
    test_credit_supply: bool = Option(False,"--test-credit-supply/--no-test-credit-supply", help="Deprecated argument. Do not use anymore. Inistead, specify --pair (...lending pair description...)"),
    amount: float = Option(1.0, envvar="AMOUNT", help="The USD value of the test trade. For a Lighter account, 1.0 is Lighter's minimum transfer."),
    simulate: bool = shared_options.simulate,
    lighter_operator_record_file: Path | None = shared_options.lighter_operator_record_file,
    lighter_sub_account_operator_record_files: str | None = shared_options.lighter_sub_account_operator_record_files,
    lighter_withdrawal_timeout: int = shared_options.lighter_withdrawal_timeout,
    lighter_transfer_timeout: int = shared_options.lighter_transfer_timeout,
    lighter_transfer: str | None = Option(
        None,
        "--lighter-transfer",
        help="Move --amount USDC between two Lighter accounts of the vault, given as SOURCE:DESTINATION account ids such as trend:arb or master:trend, and back again unless --buy-only. Any Lighter fee is charged on top of each leg, so a round trip needs the destination to cover the return fee.",
    ),
    hypersync_api_key: str | None = shared_options.hypersync_api_key,
    use_hypersync: bool = shared_options.use_hypersync,
):
    """Perform a small test swap.

    Tests that the private wallet and the exchange can trade by making 1 USD trade using
    the routing configuration from the strategy.

    The trade will be recorded on the state as a position.

    Test single pair:

        trade-executor perform-test-trade --pair "(base, uniswap-v3, KEYCAT, WETH, 0.0030)"

    Test all vaults by its vault address:

        trade-executor perform-test-trade --pair "(ethereum, 0x959f3807f0aa7921e18c78b00b2819ba91e52fef)"

    Test single vault:

        trade-executor perform-test-trade --all-vaults

    Test supply credit:

        trade-executor perform-test-trade --lending-reserve "(base, aave-v3, USDC)"

    Test a Lighter vault: ``--single-pair`` moves ``--amount`` USDC from the
    Safe to the Lighter master account and back; ``--all-pairs`` does the
    same for the master and, through the master, for every sub-account.
    ``--pair "(ethereum, lighter, LIGHTER-<id>, USDC)"`` tests one
    sub-account. ``--lighter-transfer SOURCE:DESTINATION`` moves the amount
    between two accounts, ``master`` or sub-account ids, and back unless
    ``--buy-only``; the executor must hold every signer the legs need,
    given with ``LIGHTER_SUB_ACCOUNT_OPERATOR_RECORD_FILES``, and the command
    checks them all before the first leg.
    ``LIGHTER_OPERATOR_RECORD_FILE`` is required for any Lighter vault; the
    command refuses before moving anything without it. Each movement is the
    custody trade ``start`` would make, and a withdrawal waits up to
    ``LIGHTER_WITHDRAWAL_TIMEOUT`` for Lighter to make it claimable.

    Live EVM trades save their signed identity before broadcast and save
    completed legs. Run with one state writer. ``--close-only`` never adds
    capital and refuses positions containing ordinary strategy trades.
    A saved queued vault exit resumes through the existing settlement resolver;
    other unresolved trades require reconciliation before another test.
    An interrupted Lighter withdrawal must still be claimed into the Safe
    as described in README-Lighter.md.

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
    if close_only:
        if buy_only or not pair or lending_reserve or single_pair or all_pairs or all_vaults or lighter_transfer:
            raise ValueError("--close-only requires one --pair and cannot be combined with --buy-only or bulk/transfer selections")

    if lighter_transfer:
        assert not (pair or lending_reserve or single_pair or all_pairs or all_vaults), "--lighter-transfer cannot be combined with --pair, --lending-reserve, --single-pair, --all-pairs or --all-vaults"
        lighter_transfer_accounts = parse_lighter_transfer(lighter_transfer)

    if pair:
        assert not all_pairs, "Cannot specify both --pair and --all-pairs"
        try:
            pair = parse_pair_data(pair)
        except Exception as e:
            raise ValueError(f"Failed to parse pair data: {pair}") from e

    if lending_reserve:
        # (base, aave-v3, USDC)
        lending_reserve = [p.strip() for p in lending_reserve.strip().strip("()").split(",")]

    if test_credit_supply:
        raise NotImplementedError("--test-credit-supply is deprecated and no longer supported. Use --lending-reserve=(base, aave-v3, USDC) instead.")

    assert pair or lending_reserve or single_pair or all_vaults or all_pairs or lighter_transfer, "You must specify either --pair, --lending-reserve, --single-pair, --all-vaults, --all-pairs or --lighter-transfer to perform a test trade"

    id = prepare_executor_id(id, strategy_file)

    logger = setup_logging(log_level=log_level)

    mod: StrategyModuleInformation = read_strategy_module(strategy_file)

    cache_path, token_cache = prepare_cache_and_token_cache(
        id,
        cache_path,
        unit_testing=unit_testing,
    )

    execution_context = ExecutionContext(
        mode=ExecutionMode.preflight_check,
        timed_task_context_manager=timed_task,
        engine_version=mod.trading_strategy_engine_version,
    )

    web3config = create_web3_config(
        **rpc_kwargs,
        unit_testing=unit_testing,
        simulate=simulate,
    )

    if not web3config.has_any_connection():
        raise RuntimeError("perform-test-trade requires that you pass JSON-RPC connection to one of the networks")

    configure_default_chain(web3config, mod)

    max_slippage = configure_max_slippage_tolerance(max_slippage, mod)

    # A Lighter test trade needs the master's signer whether or not the strategy manages its cash automatically.
    lighter_key_management = (
        create_lighter_key_management(lighter_operator_record_file, lighter_sub_account_operator_record_files, lighter_withdrawal_timeout, lighter_transfer_timeout)
        if asset_management_mode == AssetManagementMode.lagoon and lighter_operator_record_file is not None
        else None
    )
    execution_model, sync_model, valuation_model_factory, pricing_model_factory = create_execution_and_sync_model(
        asset_management_mode=asset_management_mode,
        private_key=private_key,
        web3config=web3config,
        confirmation_timeout=datetime.timedelta(seconds=confirmation_timeout),
        confirmation_block_count=confirmation_block_count,
        min_gas_balance=min_gas_balance,
        max_slippage=max_slippage,
        vault_address=vault_address,
        vault_adapter_address=vault_adapter_address,
        vault_payment_forwarder_address=vault_payment_forwarder_address,
        routing_hint=mod.trade_routing,
        token_cache=token_cache,
        # Auto-discover satellite modules from the deployment artifact written
        # next to the state file by lagoon-deploy-vault. Derive from state_file so
        # a custom STATE_FILE location is honoured (matches the deploy side).
        deployment_file=resolve_deployment_file(id, state_file),
        lighter_key_management=lighter_key_management,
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
        asset_management_mode=asset_management_mode,
    )
    if client is None:
        # A universe built in code, such as Lighter's, needs no market data; one that does fails at construction.
        logger.warning("No Trading Strategy client: the strategy universe must not need market data")

    if not state_file:
        state_file = f"state/{id}.json"

    store = create_state_store(Path(state_file), simulate=simulate)

    if store.is_pristine():
        assert name, "Strategy state file has not been created. You must pass strategy name to create."
        state = store.create(name)
    else:
        state = store.load()

    def sync_state() -> None:
        """Checkpoint the command's state before a real transaction is broadcast.

        The closure reuses the store and writer ownership held by the command.
        Simulation skips persistence because its transaction hashes exist only
        on the local fork.
        """
        if not simulate:
            store.sync(state)

    execution_model.set_pre_broadcast_state_sync_callback(sync_state)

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
        routing_model=routing_model,  # None unless test EVM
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
        strategy_parameters=mod.parameters,
        execution_model=execution_model,
        state=state,
    )

    # Validate all universe chains have RPC and gas before starting trades.
    # This prevents bridging USDC to a chain we cannot reach.
    check_universe_chains_have_rpc(web3config, universe)
    wallet_address = execution_model.tx_builder.get_gas_wallet_address()
    min_gas = getattr(execution_model, 'min_balance_threshold', 0)
    check_universe_chains_have_gas(web3config, universe, wallet_address, min_gas)

    # Resolve every vault, satellite Safe and trading strategy module on-chain
    # before trading, so a missing SATELLITE_MODULES entry fails fast here rather
    # than after an irreversible cross-chain CCTP bridge.
    check_universe_contracts_resolve(web3config, universe, execution_model)

    if any(p.is_lighter_pool() for p in universe.iterate_pairs()) and lighter_key_management is None and asset_management_mode == AssetManagementMode.lagoon:
        # Refuse before any trade: a pool exit cannot be signed without the master's key.
        raise ValueError("Lighter pool trades need --lighter-operator-record-file or LIGHTER_OPERATOR_RECORD_FILE. Nothing was moved.")
    if has_lighter_exchange_account_pairs(universe) and lighter_key_management is None:
        # Refuse before any trade: without the master's signer the withdrawal would fail after the deposit moved funds.
        raise ValueError("A Lighter test trade needs the master's operator record: set LIGHTER_OPERATOR_RECORD_FILE")

    if lighter_transfer:
        if lighter_key_management is None:
            raise ValueError("A Lighter transfer test trade needs the master's operator record: set LIGHTER_OPERATOR_RECORD_FILE")
        # Check every signer before the first leg: the routing layer checks
        # only each transfer's own sender, after earlier legs moved funds.
        source, destination = lighter_transfer_accounts
        signers = get_lighter_transfer_signer_accounts(universe, source, destination, buy_only)
        missing = [account for account, index in signers.items() if lighter_key_management.get_operator_record(index) is None]
        if missing:
            raise ValueError(
                f"The executor holds no signer for Lighter account(s) {missing}; pass their hand-over records with "
                "LIGHTER_SUB_ACCOUNT_OPERATOR_RECORD_FILES before running --lighter-transfer. Nothing was moved."
            )

    if single_pair:
        # A Lighter vault has one pair per account; its single test pair is the master.
        pair = get_lighter_master_pair(universe.iterate_pairs()) if has_lighter_exchange_account_pairs(universe) else universe.get_single_pair()
        logger.info("Using single pair from the universe: %s", pair)

    runner = run_description.runner
    routing_state, pricing_model, valuation_method = runner.setup_routing(universe)

    def revalue_positions() -> None:
        """Refresh position values before a test trade posts NAV, in ``lagoon-settle``'s order.

        Saved vault claims complete first: valuation refuses a consumed ticket
        whose receipt has not been accounted for, which would block its recovery.
        """
        if sync_model.has_async_deposits():
            execution_model.resolve_pending_vault_settlements(state=state, ts=native_datetime_utc_now())
            sync_state()
            update_position_valuations(
                timestamp=native_datetime_utc_now(),
                state=state,
                universe=universe,
                execution_context=execution_context,
                routing_state=routing_state,
                valuation_model=valuation_method,
                long_short_metrics_latest=None,
                skip_statistics=True,
            )

    if simulate:
        logger.info("Simulating test trades")
    else:
        logger.info("Performing real trades")

    # Trip wire for Velvet integration, as Velvet needs its special Enso path
    if asset_management_mode == AssetManagementMode.velvet:
        assert isinstance(execution_model, VelvetExecution), f"Got: {execution_model}"
        assert isinstance(sync_model, VelvetVaultSyncModel), f"Got: {sync_model}"
        assert isinstance(pricing_model, GenericPricing), f"Got: {pricing_model}"
        # TODO: Clean up this parameter passing in some point
        assert isinstance(runner.routing_model, VelvetEnsoRouting), f"Got: {runner.routing_model}"
        assert routing_model is None, f"Got: {routing_model}"

    assert not (all_vaults and all_pairs), "Cannot specify both --all-vaults and --all-pairs"

    try:
        if lighter_transfer:
            source, destination = lighter_transfer_accounts
            logger.info("Lighter transfer test trade: %s USDC from %s to %s%s", amount, source, destination, "" if buy_only else " and back")
            make_lighter_transfer_test_trade(
                execution_model,
                state,
                universe,
                runner.routing_model,
                routing_state,
                pricing_model,
                source=source,
                destination=destination,
                amount=Decimal(str(amount)),
                buy_only=buy_only,
            )
        elif all_vaults:
            logger.info("Testing all vaults")

            vault_pairs = [p for p in universe.iterate_pairs() if p.is_vault()]
            logger.info("Testing total of %d vaults", len(vault_pairs))

            for pair in vault_pairs:

                logger.info("Making test trade for vault %s (%s)", pair.get_vault_name(), pair.base.token_symbol)

                make_test_trade(
                    web3config.get_default(),
                    execution_model,
                    pricing_model,
                    sync_model,
                    state,
                    universe,
                    runner.routing_model,
                    routing_state,
                    max_slippage=max_slippage,
                    pair=pair,
                    buy_only=buy_only,
                    test_short=test_short,
                    amount=Decimal(str(amount)),
                    web3config=web3config,
                    sync_state_callback=sync_state,
                    revalue_positions=revalue_positions,
                    test_trade_checks=True,
                )
        elif all_pairs:
            tradeable_pairs = [p for p in universe.iterate_pairs() if not p.is_cctp_bridge()]
            logger.info("Testing all pairs, we have %d tradeable pairs (excluding bridge pairs)", len(tradeable_pairs))

            if not simulate:
                assert len(tradeable_pairs) < 10, "Too many pairs to test"

            for pair in tradeable_pairs:

                chain_name = ChainId(pair.chain_id).get_name()
                logger.info("Making test trade for %s on %s", pair, chain_name)

                make_test_trade(
                    web3config.get_default(),
                    execution_model,
                    pricing_model,
                    sync_model,
                    state,
                    universe,
                    runner.routing_model,
                    routing_state,
                    max_slippage=max_slippage,
                    pair=pair,
                    buy_only=buy_only,
                    test_short=test_short,
                    amount=Decimal(str(amount)),
                    web3config=web3config,
                    sync_state_callback=sync_state,
                    revalue_positions=revalue_positions,
                    test_trade_checks=True,
                )
        else:

            assert pair or lending_reserve, "You must specify either --pair or --lending-reserve to perform a single pair test trade"

            logger.info("Single pair test trade for %s", pair)
            make_test_trade(
                web3config.get_default(),
                execution_model,
                pricing_model,
                sync_model,
                state,
                universe,
                runner.routing_model,
                routing_state,
                max_slippage=max_slippage,
                pair=pair,
                lending_reserve_description=lending_reserve,
                buy_only=buy_only,
                test_short=test_short,
                amount=Decimal(str(amount)),
                web3config=web3config,
                close_only=close_only,
                sync_state_callback=sync_state,
                revalue_positions=revalue_positions,
                test_trade_checks=True,
            )
    except OutOfBalance as e:
        raise RuntimeError(f"Failed to a test trade, as we run out of balance. Make sure vault has enough stablecoins deposited for the test trades.") from e
    finally:
        # Preserve confirmed and uncertain execution even when later analysis
        # or the return leg fails. Simulation's callback never writes the file.
        sync_state()

    if simulate:
        logger.info("Simulation, no state changes")

    logger.info("All ok")
