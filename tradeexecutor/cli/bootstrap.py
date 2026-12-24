"""Shared initialisation and resource setup for executor CLI commands.

Commands pass parsed settings here to construct state stores, providers and
execution models. :func:`locked_state_file` supplies command-lifetime writer
ownership and translates contention into an operator-facing CLI error. State
stores and recovery helpers reuse that ownership without acquiring it again.
"""

import datetime
import json
import logging
import os
import shutil
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from decimal import Decimal
from pathlib import Path
from typing import Optional, Tuple, Set, cast

import pandas as pd
import click
from eth_typing import HexAddress

from eth_defi.compat import native_datetime_utc_now
from eth_defi.enzyme.vault import Vault
from eth_defi.event_reader.reorganisation_monitor import create_reorganisation_monitor
from eth_defi.gas import GasPriceMethod
from eth_defi.hotwallet import HotWallet
from web3 import Web3

from eth_defi.erc_4626.vault_protocol.lagoon.vault import LagoonVault, LagoonSatelliteVault
from eth_defi.vault.base import VaultSpec
from eth_defi.velvet import VelvetVault
from tradeexecutor.ethereum.lagoon.execution import LagoonExecution
from tradeexecutor.ethereum.lighter.lighter_routing import LighterKeyManagement
from tradeexecutor.state.identifier import normalise_custody_chain_id
from tradeexecutor.exchange_account.lighter_operator import load_lighter_operator_record, load_lighter_sub_account_operator_records
from tradeexecutor.ethereum.lagoon.vault import (
    LagoonVaultSyncModel,
    fetch_lagoon_guard_v0_settlement_metadata,
)
from tradeexecutor.ethereum.velvet.velvet_enso_routing import VelvetEnsoRouting

from tradingstrategy.chain import ChainId
from tradingstrategy.client import BaseClient, Client
from tradingstrategy.testing.uniswap_v2_mock_client import UniswapV2MockClient


from tradeexecutor.backtest.backtest_execution import BacktestExecution
from tradeexecutor.backtest.backtest_pricing import backtest_pricing_factory
from tradeexecutor.backtest.backtest_sync import BacktestSyncModel
from tradeexecutor.backtest.backtest_valuation import backtest_valuation_factory
from tradeexecutor.backtest.simulated_wallet import SimulatedWallet
from tradeexecutor.cli.approval import CLIApprovalModel
from tradeexecutor.ethereum.address_sync_model import AddressSyncModel
from tradeexecutor.ethereum.enzyme.vault import EnzymeVaultSyncModel
from tradeexecutor.ethereum.hot_wallet_sync_model import HotWalletSyncModel
from tradeexecutor.ethereum.tx import TransactionBuilder
from tradeexecutor.ethereum.one_delta.one_delta_execution import OneDeltaExecution
from tradeexecutor.ethereum.one_delta.one_delta_live_pricing import (
    one_delta_live_pricing_factory,
)
from tradeexecutor.ethereum.one_delta.one_delta_valuation import (
    one_delta_valuation_factory,
)
from tradeexecutor.ethereum.uniswap_v2.uniswap_v2_execution import UniswapV2Execution
from tradeexecutor.ethereum.uniswap_v2.uniswap_v2_live_pricing import (
    uniswap_v2_live_pricing_factory,
)
from tradeexecutor.ethereum.uniswap_v2.uniswap_v2_routing import UniswapV2Routing
from tradeexecutor.ethereum.uniswap_v2.uniswap_v2_valuation import (
    uniswap_v2_sell_valuation_factory,
)
from tradeexecutor.ethereum.uniswap_v3.uniswap_v3_execution import UniswapV3Execution
from tradeexecutor.ethereum.uniswap_v3.uniswap_v3_live_pricing import (
    uniswap_v3_live_pricing_factory,
)
from tradeexecutor.ethereum.uniswap_v3.uniswap_v3_valuation import (
    uniswap_v3_sell_valuation_factory,
)
from tradeexecutor.ethereum.velvet.execution import VelvetExecution
from tradeexecutor.ethereum.velvet.vault import VelvetVaultSyncModel
from tradeexecutor.ethereum.web3config import TEST_CHAIN_IDS, Web3Config, get_rpc_env_var_name
from tradeexecutor.ethereum.token_cache import get_default_token_cache
from tradeexecutor.monkeypatch.dataclasses_json import patch_dataclasses_json
from tradeexecutor.state.metadata import Metadata, OnChainData
from tradeexecutor.state.deployment_info import DeploymentInfo, DeploymentInfoChange
from tradeexecutor.state.state import State
from tradeexecutor.state.store import JSONFileStore, SimulateStore
from tradeexecutor.state.lock import StateFileLocked, state_file_lock
from tradeexecutor.strategy.default_routing_options import TradeRouting
from tradeexecutor.strategy.generic.generic_pricing_model import (
    EthereumGenericPricingFactory,
)
from tradeexecutor.strategy.generic.generic_router import GenericRouting
from tradeexecutor.strategy.generic.generic_valuation import (
    GenericValuationModelFactory,
)
from tradeexecutor.strategy.pricing_model import PricingModelFactory
from tradeexecutor.strategy.routing import RoutingModel
from tradeexecutor.strategy.strategy_module import StrategyModuleInformation
from tradeexecutor.strategy.tag import StrategyTag
from tradeexecutor.strategy.sync_model import SyncModel, DummySyncModel
from tradeexecutor.strategy.valuation import ValuationModelFactory
from tradeexecutor.strategy.approval import (
    UncheckedApprovalModel,
    ApprovalType,
    ApprovalModel,
)
from tradeexecutor.strategy.dummy import DummyExecutionModel
from tradeexecutor.strategy.execution_model import AssetManagementMode, ExecutionModel
from eth_defi.compat import native_datetime_utc_now
from tradeexecutor.utils.key import ensure_0x_prefixed_private_key

logger = logging.getLogger(__name__)


def validate_executor_id(id: str):
    """Check that given executor id is good.

    No spaces.

    - Will be used in filenames

    - Will be used in URLs

    :raise AssertionError:
        If the user gives us non-id like id
    """

    assert id, f"EXECUTOR_ID must be given so that executor instances can be identified"
    assert " " not in id, f"Bad EXECUTOR_ID: {id}"


def create_web3_config(
    json_rpc_binance,
    json_rpc_polygon,
    json_rpc_avalanche,
    json_rpc_ethereum,
    json_rpc_arbitrum,
    json_rpc_base,
    json_rpc_anvil,
    json_rpc_derive=None,
    json_rpc_arbitrum_sepolia=None,
    json_rpc_base_sepolia=None,
    json_rpc_hyperliquid=None,
    json_rpc_hyperliquid_testnet=None,
    json_rpc_monad=None,
    gas_price_method: Optional[GasPriceMethod] = None,
    unit_testing: bool = False,
    simulate: bool = False,
    mev_endpoint_disabled: bool = False,
    simulate_http_timeout: tuple[float, float] | None = None,
    rpc_proxy_verbose: bool = False,
    anvil_verbose: bool = False,
    anvil_inherit_stdio: bool = False,
    anvil_warm_up_block: bool = False,
    simulate_fork_blocks: dict[ChainId, int] | None = None,
) -> Web3Config:
    """Create Web3 connection to the live node we are executing against.

    :param simulate:
        Set up a mainnet fork with Anvil for transaction simulation.

    :param mev_endpoint_disabled:
        MEV endpoints do not work when deploying contracts with Forge.

    :return web3:
        Connect to any passed JSON RPC URL

    Environment variables
    ---------------------

    ``MAINNET_FORK``
        Set to ``true`` to signal mainnet fork mode when Anvil forks
        are created externally (outside the CLI).  This sets
        ``web3config.mainnet_fork_simulation = True`` without launching
        a new Anvil instance, enabling simulate-mode behaviour in
        routing models (e.g. batched multicall in
        :py:class:`~tradeexecutor.ethereum.vault.hypercore_routing.HypercoreVaultRouting`).
    """
    web3config = Web3Config.setup_from_environment(
        gas_price_method,
        json_rpc_ethereum=json_rpc_ethereum,
        json_rpc_base=json_rpc_base,
        json_rpc_binance=json_rpc_binance,
        json_rpc_polygon=json_rpc_polygon,
        json_rpc_avalanche=json_rpc_avalanche,
        json_rpc_arbitrum=json_rpc_arbitrum,
        json_rpc_anvil=json_rpc_anvil,
        json_rpc_derive=json_rpc_derive,
        json_rpc_arbitrum_sepolia=json_rpc_arbitrum_sepolia,
        json_rpc_base_sepolia=json_rpc_base_sepolia,
        json_rpc_hyperliquid=json_rpc_hyperliquid,
        json_rpc_hyperliquid_testnet=json_rpc_hyperliquid_testnet,
        json_rpc_monad=json_rpc_monad,
        unit_testing=unit_testing,
        simulate=simulate,
        mev_endpoint_disabled=mev_endpoint_disabled,
        simulate_http_timeout=simulate_http_timeout,
        rpc_proxy_verbose=rpc_proxy_verbose,
        anvil_verbose=anvil_verbose,
        anvil_inherit_stdio=anvil_inherit_stdio,
        anvil_warm_up_block=anvil_warm_up_block,
        simulate_fork_blocks=simulate_fork_blocks,
    )

    # Allow externally-created Anvil forks to signal mainnet fork mode
    # without launching a new Anvil instance.  Used when the test harness
    # forks mainnets itself and passes the Anvil RPC URLs as JSON_RPC_xxx.
    if os.environ.get("MAINNET_FORK", "").lower() in ("true", "1", "yes"):
        web3config.mainnet_fork_simulation = True

    return web3config


def create_lighter_key_management(
    operator_record_file: Path,
    sub_account_operator_record_files: str | None,
    withdrawal_timeout: int,
    transfer_timeout: int,
) -> LighterKeyManagement:
    """Load the Lighter API keys a command was given, with its wait settings.

    :param operator_record_file:
        Owner-only master operator record.
    :param sub_account_operator_record_files:
        Comma-separated sub-account hand-over records the executor may sign with.
    :param withdrawal_timeout:
        Seconds to wait for a withdrawal to become claimable.
    :param transfer_timeout:
        Seconds to wait for a transfer between accounts to appear in history.
    :return:
        The loaded keys and wait settings.
    """
    return LighterKeyManagement(
        operator_record=load_lighter_operator_record(operator_record_file),
        sub_account_operator_records=load_lighter_sub_account_operator_records(sub_account_operator_record_files),
        withdrawal_timeout=withdrawal_timeout,
        transfer_timeout=transfer_timeout,
    )


def create_execution_model(
    asset_management_mode: AssetManagementMode,
    routing_hint: Optional[TradeRouting],
    tx_builder: Optional[TransactionBuilder],
    confirmation_timeout: datetime.timedelta,
    confirmation_block_count: int,
    max_slippage: float,
    sync_model: SyncModel,
    min_gas_balance: Optional[Decimal],
    mainnet_fork=False,
    lighter_key_management: LighterKeyManagement | None = None,
    hypersync_api_key: str | None = None,
):
    """Set up the code transaction building logic.

    Choose between Uniswap v2 and v3 trade routing.
    """

    logger.info(
        "create_execution_model(): confirmation_timeout: %s", confirmation_timeout
    )
    # TODO: user_supplied_routing_model can be uni v3 as well
    if asset_management_mode == AssetManagementMode.velvet:
        # Velvet vaults are hardcoded to use Enzo
        assert isinstance(sync_model, VelvetVaultSyncModel)
        logger.info("Velvet + Enso execution model")
        execution_model = VelvetExecution(
            vault=sync_model.vault,
            tx_builder=tx_builder,
            confirmation_timeout=confirmation_timeout,
            confirmation_block_count=confirmation_block_count,
            max_slippage=max_slippage,
            min_balance_threshold=min_gas_balance,
            mainnet_fork=mainnet_fork,
            lighter_key_management=lighter_key_management,
            hypersync_api_key=hypersync_api_key,
        )
        valuation_model_factory = GenericValuationModelFactory()
        pricing_model_factory = EthereumGenericPricingFactory(sync_model.web3)
    elif asset_management_mode == AssetManagementMode.lagoon:
        # Velvet vaults are hardcoded to use Enzo
        assert isinstance(sync_model, LagoonVaultSyncModel)
        logger.info("Lagoon execution model for vault: %s", sync_model.vault)
        execution_model = LagoonExecution(
            vault=sync_model.vault,
            tx_builder=tx_builder,
            confirmation_timeout=confirmation_timeout,
            confirmation_block_count=confirmation_block_count,
            max_slippage=max_slippage,
            min_balance_threshold=min_gas_balance,
            mainnet_fork=mainnet_fork,
            lighter_key_management=lighter_key_management,
            hypersync_api_key=hypersync_api_key,
        )
        valuation_model_factory = GenericValuationModelFactory()
        pricing_model_factory = EthereumGenericPricingFactory(sync_model.web3)
    elif (
        routing_hint is None
        or routing_hint.is_uniswap_v2()
        or routing_hint == TradeRouting.user_supplied_routing_model
    ):
        logger.info("Uniswap v2 like exchange. Routing hint is %s", routing_hint)
        execution_model = UniswapV2Execution(
            tx_builder,
            confirmation_timeout=confirmation_timeout,
            confirmation_block_count=confirmation_block_count,
            max_slippage=max_slippage,
            min_balance_threshold=min_gas_balance,
            mainnet_fork=mainnet_fork,
        )
        valuation_model_factory = uniswap_v2_sell_valuation_factory
        pricing_model_factory = uniswap_v2_live_pricing_factory
    elif routing_hint.is_uniswap_v3():
        logger.info("Uniswap v3 like exchange. Routing hint is %s", routing_hint)
        execution_model = UniswapV3Execution(
            tx_builder,
            confirmation_timeout=confirmation_timeout,
            confirmation_block_count=confirmation_block_count,
            max_slippage=max_slippage,
            min_balance_threshold=min_gas_balance,
            mainnet_fork=mainnet_fork,
        )
        valuation_model_factory = uniswap_v3_sell_valuation_factory
        pricing_model_factory = uniswap_v3_live_pricing_factory
    elif routing_hint.is_one_delta():
        logger.info("1delta routing. Routing hint is %s", routing_hint)
        execution_model = OneDeltaExecution(
            tx_builder,
            confirmation_timeout=confirmation_timeout,
            confirmation_block_count=confirmation_block_count,
            max_slippage=max_slippage,
            min_balance_threshold=min_gas_balance,
            mainnet_fork=mainnet_fork,
        )
        valuation_model_factory = one_delta_valuation_factory
        pricing_model_factory = one_delta_live_pricing_factory
    elif routing_hint == TradeRouting.ignore:
        # For strategies that don't do any on-chain trading (e.g., exchange account monitoring)
        # Use a dummy execution model with basic valuation
        logger.info("Ignoring routing - no on-chain trading expected")
        execution_model = DummyExecutionModel(sync_model.web3)
        valuation_model_factory = GenericValuationModelFactory()
        pricing_model_factory = EthereumGenericPricingFactory(sync_model.web3)
    else:
        raise RuntimeError(f"Does not know how to route: {routing_hint}")

    return execution_model, valuation_model_factory, pricing_model_factory


def resolve_satellite_modules(deployment_file: "Path | None") -> dict:
    """Resolve ``{chain_slug: module_address}`` for multichain Lagoon satellites.

    Source priority:

    1. ``SATELLITE_MODULES`` env var (explicit JSON override), e.g.
       ``{"base": "0x<module address>"}``.
    2. The deployment artifact (``state/{id}.deployment.json``) emitted by
       ``lagoon-deploy-vault``, auto-discovered next to the state file. Satellite
       chains are the ``deployments`` entries flagged ``is_satellite``.

    Deploying a guard with ``lagoon-deploy-vault`` does not wire satellites into
    the running executor by itself; this discovery removes that manual hand-off so
    every CLI command picks up satellites from the deployment artifact.

    :param deployment_file:
        Path to the deployment JSON next to the state file, or ``None`` to rely on
        the env var only.

    :return:
        Mapping of chain slug to satellite trading strategy module address. Empty
        when neither source provides satellites.
    """
    env_json = os.environ.get("SATELLITE_MODULES")
    if env_json:
        return json.loads(env_json)

    if deployment_file is not None and deployment_file.exists():
        data = json.loads(deployment_file.read_text())
        if data.get("multichain"):
            modules = {}
            for slug, dep in (data.get("deployments") or {}).items():
                if dep.get("is_satellite") and dep.get("module_address"):
                    modules[slug] = dep["module_address"]
            if modules:
                logger.info(
                    "Discovered %d satellite module(s) from deployment artifact %s",
                    len(modules),
                    deployment_file,
                )
            return modules

    return {}


def log_multichain_deployment_information(deployment_file: "Path | None") -> None:
    """Log the multichain deployment artifact summary at startup."""

    if deployment_file is None or not deployment_file.exists():
        return

    data = json.loads(deployment_file.read_text())
    if not data.get("multichain"):
        return

    deployments = data.get("deployments") or {}
    logger.info(
        "Using multichain deployment artifact %s, deployment_mode=%s, safe_salt_nonce=%s, chains=%s",
        deployment_file,
        data.get("deployment_mode"),
        data.get("safe_salt_nonce"),
        ", ".join(deployments.keys()),
    )

    for slug, dep in deployments.items():
        role = "satellite" if dep.get("is_satellite") else "master"
        logger.info(
            "Multichain deployment %s (%s): vault=%s, safe=%s, module=%s, asset_manager=%s, valuation_manager=%s, deployment_mode=%s",
            slug,
            role,
            dep.get("vault_address"),
            dep.get("safe_address"),
            dep.get("module_address"),
            dep.get("asset_manager"),
            dep.get("valuation_manager"),
            dep.get("deployment_mode"),
        )
        _log_multichain_deployment_section(
            slug, "Deployment", dep.get("deployment_data") or {}
        )
        _log_multichain_deployment_section(
            slug, "Lagoon config", dep.get("config") or {}
        )
        _log_multichain_deployment_section(
            slug, "Guard whitelist", {"entries": dep.get("whitelisted_items") or []}
        )
        if dep.get("guard_migration"):
            _log_multichain_deployment_section(
                slug, "Guard migration", dep.get("guard_migration") or {}
            )


def _log_multichain_deployment_section(
    chain_slug: str, section: str, values: object, prefix: str = ""
) -> None:
    """Log deployment artifact data in the same sections as lagoon-deploy-vault."""

    if values is None:
        return

    if isinstance(values, dict):
        for key, value in values.items():
            label = f"{section}.{prefix}{key}"
            if key == "ABI":
                logger.debug("Multichain deployment %s %s: <omitted>", chain_slug, label)
                continue

            next_prefix = f"{prefix}{key}."
            if isinstance(value, (dict, list)):
                _log_multichain_deployment_section(
                    chain_slug, section, value, next_prefix
                )
            else:
                logger.debug("Multichain deployment %s %s: %s", chain_slug, label, value)
    elif isinstance(values, list):
        if not values:
            label = f"{section}.{prefix[:-1]}" if prefix else section
            logger.debug("Multichain deployment %s %s: []", chain_slug, label)
        for idx, value in enumerate(values, start=1):
            next_prefix = f"{prefix}{idx}."
            label = f"{section}.{prefix}{idx}"
            if isinstance(value, (dict, list)):
                _log_multichain_deployment_section(
                    chain_slug, section, value, next_prefix
                )
            else:
                logger.debug("Multichain deployment %s %s: %s", chain_slug, label, value)
    else:
        logger.debug("Multichain deployment %s %s: %s", chain_slug, section, values)


def strip_deployment_state_abi(data: object) -> object:
    """Strip ABI blobs from deployment data before persisting it to state.

    The deployment state only needs the function/name/address tree for diagnostics.
    Full ABI blobs are large and can be recovered later from deployment artifacts
    or block explorers.
    """

    if isinstance(data, dict):
        return {
            key: strip_deployment_state_abi(value)
            for key, value in data.items()
            if str(key).lower() != "abi"
        }
    elif isinstance(data, list):
        return [strip_deployment_state_abi(item) for item in data]
    else:
        return data


def update_strategy_file_deployment_info(
    state: State, deployment_file: "Path | None"
) -> bool:
    """Persist strategy-file deployment information to the state if it changed.

    Only multichain strategy-file deployment artifacts are recorded here. Legacy
    deployment sync data remains under ``state.sync.deployment``.
    """

    if deployment_file is None or not deployment_file.exists():
        return False

    data = json.loads(deployment_file.read_text())
    if not data.get("multichain"):
        return False

    deployment_data = {
        "multichain": True,
        "deployment_mode": data.get("deployment_mode"),
        "safe_salt_nonce": data.get("safe_salt_nonce"),
        "deployments": strip_deployment_state_abi(data.get("deployments") or {}),
    }
    _normalise_guard_migration_artifact(deployment_data)
    if state.deployment_info is None:
        state.deployment_info = DeploymentInfo()
    else:
        _preserve_live_guard_migration_status(
            state.deployment_info.data,
            deployment_data,
        )

    return state.deployment_info.update_strategy_file_deployment_data(
        str(deployment_file),
        deployment_data,
    )


def _normalise_guard_migration_artifact(deployment_data: dict) -> None:
    """Mark guard migration data from the deployment artefact as historical.

    The Safe module list and transaction plan are generated before the Safe
    owners perform the migration.  Older artefacts called these values
    ``currently_enabled_modules`` and ``safe_transactions``, which falsely
    suggested that they reflected current chain state.
    """
    for deployment in (deployment_data.get("deployments") or {}).values():
        migration = deployment.get("guard_migration")
        if not migration:
            continue

        if "currently_enabled_modules" in migration:
            migration["enabled_modules_at_deployment"] = migration.pop("currently_enabled_modules")
        if "safe_transactions" in migration:
            migration["proposed_safe_transactions"] = migration.pop("safe_transactions")


def _normalise_address(address: object) -> str | None:
    """Return a case-insensitive address comparison key, if valid."""
    if isinstance(address, str):
        return address.lower()
    return None


def _preserve_live_guard_migration_status(
    current_data: dict,
    deployment_data: dict,
) -> None:
    """Keep live Safe observations when refreshing the static deployment artefact.

    The deployment artefact is immutable. Do not overwrite a later chain
    observation whenever the executor starts.
    """
    current_deployments = current_data.get("deployments") or {}
    deployment_deployments = deployment_data.get("deployments") or {}

    for slug, deployment in deployment_deployments.items():
        current_deployment = current_deployments.get(slug) or {}
        current_migration = current_deployment.get("guard_migration") or {}
        migration = deployment.get("guard_migration") or {}

        # Older state files used this key for a deployment-time snapshot. Only
        # retain values that this process previously read from the live Safe.
        if "observed_at" not in current_migration:
            continue

        current_safe = _normalise_address(current_migration.get("safe_address"))
        current_new_guard = _normalise_address(current_migration.get("new_guard_address"))
        safe = _normalise_address(migration.get("safe_address"))
        new_guard = _normalise_address(migration.get("new_guard_address"))
        if current_safe != safe or current_new_guard != new_guard:
            continue

        for key in (
            "currently_enabled_modules",
            "status",
            "manual_intervention_required",
            "observed_at",
        ):
            if key in current_migration:
                migration[key] = current_migration[key]


def refresh_lagoon_guard_migration_state(state: State, vault: LagoonVault) -> bool:
    """Refresh the primary Lagoon guard migration with the Safe's live modules.

    The deployment artefact records the modules that were enabled while the
    replacement guard was deployed.  Safe owners execute the module migration
    separately, so its result needs an on-chain read at executor start-up.

    :return:
        ``True`` when the persisted state changed.
    """
    if state.deployment_info is None:
        return False

    deployments = state.deployment_info.data.get("deployments") or {}
    matching_migrations: list[tuple[str, dict]] = []
    safe_address = _normalise_address(vault.safe_address)

    for slug, deployment in deployments.items():
        migration = deployment.get("guard_migration")
        if not migration or deployment.get("is_satellite"):
            continue
        if _normalise_address(migration.get("safe_address")) == safe_address:
            matching_migrations.append((slug, migration))

    if not matching_migrations:
        return False

    try:
        modules = list(vault.safe.retrieve_modules())
    except Exception as e:
        logger.warning("Could not refresh Lagoon guard migration status for Safe %s: %s", vault.safe_address, e)
        return False

    normalised_modules = {_normalise_address(module) for module in modules}
    changed = False

    for slug, migration in matching_migrations:
        old_guard_address = _normalise_address(migration.get("old_guard_address"))
        new_guard_address = _normalise_address(migration.get("new_guard_address"))
        if old_guard_address is None or new_guard_address is None:
            logger.warning("Skipping incomplete Lagoon guard migration state for %s", slug)
            continue

        if new_guard_address in normalised_modules and old_guard_address not in normalised_modules:
            status = "completed"
        elif old_guard_address in normalised_modules and new_guard_address not in normalised_modules:
            status = "pending"
        elif old_guard_address in normalised_modules and new_guard_address in normalised_modules:
            status = "both_enabled"
        else:
            status = "no_expected_guard_enabled"

        manual_intervention_required = status != "completed"
        updates = {
            "currently_enabled_modules": modules,
            "status": status,
            "manual_intervention_required": manual_intervention_required,
        }
        if all(migration.get(key) == value for key, value in updates.items()):
            continue

        migration.update(updates)
        migration["observed_at"] = native_datetime_utc_now().isoformat()
        state.deployment_info.modified.append(
            DeploymentInfoChange(
                change_summary_message=(
                    f"Updated Lagoon guard migration status for {slug} from the live Safe"
                ),
            )
        )
        changed = True

    return changed


def resolve_deployment_file(id: str, state_file: "str | Path | None" = None) -> Path:
    """Resolve the path to the ``{id}.deployment.json`` artifact next to the state file.

    The deployment artifact is written by ``lagoon-deploy-vault`` alongside the
    state file and carries the multichain satellite module addresses consumed by
    :py:func:`resolve_satellite_modules`. Every CLI command that builds an
    execution model for a potentially-multichain Lagoon vault must pass this path
    into :py:func:`create_execution_and_sync_model`, otherwise ``satellite_vaults``
    is left empty and cross-chain (CCTP) trades — or valuation of satellite-chain
    positions — crash with "No satellite vault configured for chain ...".

    :param id:
        Executor id, used to derive the default ``state/{id}.json`` path when
        ``state_file`` is not given.

    :param state_file:
        Explicit state file path (CLI ``--state-file`` / ``STATE_FILE`` env), or
        ``None`` to use the ``state/{id}.json`` default. The deployment artifact is
        always resolved as a sibling named ``{id}.deployment.json``.

    :return:
        Path to the deployment artifact. The file need not exist;
        :py:func:`resolve_satellite_modules` tolerates a missing artifact.
    """
    base = Path(state_file) if state_file else Path(f"state/{id}.json")
    return base.with_name(f"{id}.deployment.json")


def create_execution_and_sync_model(
    asset_management_mode: AssetManagementMode,
    private_key: str,
    web3config: Web3Config,
    confirmation_timeout: datetime.timedelta,
    confirmation_block_count: int,
    max_slippage: float,
    min_gas_balance: Optional[Decimal],
    vault_address: Optional[str],
    vault_adapter_address: Optional[str],
    vault_payment_forwarder_address: Optional[str],
    routing_hint: Optional[TradeRouting] = None,
    unit_testing: bool = False,
    token_cache: "TokenDiskCache | None" = None,
    deployment_file: "Path | None" = None,
    lighter_key_management: LighterKeyManagement | None = None,
    hypersync_api_key: str | None = None,
) -> Tuple[ExecutionModel, SyncModel, ValuationModelFactory, PricingModelFactory]:
    """Construct execution, accounting and pricing components from CLI settings.

    Live modes share one wallet and provider configuration across execution and
    synchronisation. Lagoon deployments also load satellite vaults so the same
    execution model can route and value cross-chain positions. Settings must
    already be parsed by the command entry point.

    :param asset_management_mode:
        Deployment mode selecting live, dummy or legacy backtest components.
    :param private_key:
        Signer key required for live trading; unused in dummy and backtest modes.
    :param web3config:
        Configured providers and default chain selected by the command.
    :param confirmation_timeout:
        Maximum time to wait for transaction confirmation.
    :param confirmation_block_count:
        Required confirmation depth for executed transactions.
    :param max_slippage:
        Default execution slippage tolerance as a fraction.
    :param min_gas_balance:
        Minimum signer gas balance, or None to use the execution model's policy.
    :param vault_address:
        Managed vault address for vault-based deployments.
    :param vault_adapter_address:
        Adapter or trading-strategy module authorised to execute vault trades.
    :param vault_payment_forwarder_address:
        Optional payment forwarder used by the selected vault integration.
    :param routing_hint:
        Strategy routing choice used to select execution and pricing models.
    :param unit_testing:
        Enable the existing test-specific provider and model behaviour.
    :param token_cache:
        Shared token metadata cache, when provided by the command.
    :param deployment_file:
        State-sibling deployment artefact containing satellite module addresses.
        See :func:`resolve_deployment_file` for the canonical location.
    :param lighter_key_management:
        Explicit Lighter signer records and transfer timeouts for live execution.
    :return:
        For live and dummy modes, a tuple of execution model, sync model,
        valuation-model factory and pricing-model factory. The legacy backtest
        setup branch currently returns None.
    :raises RuntimeError:
        The requested asset-management mode is unsupported.
    :raises AssertionError:
        Required live credentials or the confirmation-timeout type are invalid.
    """

    assert isinstance(confirmation_timeout, datetime.timedelta), (
        f"Got {confirmation_timeout}"
    )

    if asset_management_mode == AssetManagementMode.dummy:
        # Used in test_strategy_cycle_trigger.py
        web3 = web3config.get_default()
        execution_model = DummyExecutionModel(web3)
        valuation_model_factory = uniswap_v2_sell_valuation_factory
        pricing_model_factory = uniswap_v2_live_pricing_factory
        sync_model = DummySyncModel()
        return (
            execution_model,
            sync_model,
            valuation_model_factory,
            pricing_model_factory,
        )
    elif asset_management_mode.is_live_trading():
        assert private_key, "Private key is needed for live trading"
        web3 = web3config.get_default()
        hot_wallet = HotWallet.from_private_key(
            ensure_0x_prefixed_private_key(private_key)
        )
        # Every component signing for any chain gets its wallet from here
        web3config.set_hot_wallet(web3config.default_chain_id, hot_wallet)
        sync_model = create_sync_model(
            asset_management_mode,
            web3,
            hot_wallet,
            vault_address,
            vault_adapter_address,
            vault_payment_forwarder_address,
            unit_testing=unit_testing,
            token_cache=token_cache,
            hypersync_api_key=hypersync_api_key,
        )

        # Pass web3config for multichain balance queries (e.g. CCTP bridge)
        if isinstance(sync_model, AddressSyncModel):
            sync_model.web3config = web3config

        logger.info(
            "Creating execution model. Asset management mode is %s, routing hint is %s, confirmation timeout %s",
            asset_management_mode.value,
            routing_hint,
            confirmation_timeout,
        )

        execution_model, valuation_model_factory, pricing_model_factory = (
            create_execution_model(
                asset_management_mode=asset_management_mode,
                routing_hint=routing_hint,
                tx_builder=sync_model.create_transaction_builder(),
                confirmation_timeout=confirmation_timeout,
                confirmation_block_count=confirmation_block_count,
                max_slippage=max_slippage,
                min_gas_balance=min_gas_balance,
                mainnet_fork=web3config.is_mainnet_fork(),
                sync_model=sync_model,
                lighter_key_management=lighter_key_management,
                hypersync_api_key=hypersync_api_key,
            )
        )

        # Pass web3config for multichain execution (e.g. CCTP bridge)
        execution_model.web3config = web3config
        execution_model.token_cache = token_cache

        # Populate satellite vaults for multichain Lagoon deployments.
        # Satellites come from the SATELLITE_MODULES env var (explicit override) or
        # the deployment artifact written next to the state file by
        # lagoon-deploy-vault. See resolve_satellite_modules().
        if isinstance(execution_model, LagoonExecution):
            satellite_modules = resolve_satellite_modules(deployment_file)
            if satellite_modules:
                # The Safe address is shared across all chains (CREATE2)
                safe_address = sync_model.vault.safe_address
                satellite_vaults = {}
                for chain_slug, module_address in satellite_modules.items():
                    sat_chain_id = ChainId[chain_slug]
                    sat_web3 = web3config.get_connection(sat_chain_id)
                    assert sat_web3, (
                        f"No Web3 connection for satellite chain {chain_slug}"
                    )
                    sat_vault = LagoonSatelliteVault(
                        sat_web3,
                        safe_address=sat_web3.to_checksum_address(safe_address),
                        trading_strategy_module_address=sat_web3.to_checksum_address(
                            module_address
                        ),
                    )
                    satellite_vaults[sat_chain_id.value] = sat_vault
                    logger.info(
                        "Satellite vault on %s: safe=%s, module=%s",
                        chain_slug,
                        safe_address,
                        module_address,
                    )
                execution_model.satellite_vaults = satellite_vaults

            configure_lighter_pool_nav(sync_model, deployment_file)

        return (
            execution_model,
            sync_model,
            valuation_model_factory,
            pricing_model_factory,
        )

    elif asset_management_mode == AssetManagementMode.backtest:
        logger.info(
            "TODO: Command line backtests are always executed with initial deposit of $10,000"
        )
        wallet = SimulatedWallet()
        execution_model = BacktestExecution(
            wallet, max_slippage=0.01, stop_loss_data_available=True
        )
        sync_model = BacktestSyncModel(wallet, Decimal(10_000))
        pricing_model_factory = backtest_pricing_factory
        valuation_model_factory = backtest_valuation_factory
        return (
            execution_model,
            sync_model,
            valuation_model_factory,
            pricing_model_factory,
        )
    else:
        raise NotImplementedError(
            f"Unsupported asset management mode: {asset_management_mode} - did you pass ASSET_MANAGEMENT_MODE environment variable?"
        )


def read_lighter_pool_account(deployment_file: Path | None) -> tuple[int, str] | None:
    """Read the public account index and owner from an Ethereum satellite artefact."""
    if deployment_file is None or not deployment_file.exists():
        return
    payload = json.loads(deployment_file.read_text())
    deployment = (payload.get("deployments") or {}).get("ethereum") or {}
    setup = deployment.get("lighter_account_setup")
    if not deployment.get("is_satellite") or not setup:
        return
    return int(setup["account_index"]), deployment["safe_address"]


def configure_lighter_pool_nav(sync_model: LagoonVaultSyncModel, deployment_file: Path | None) -> None:
    """Configure public pool-account NAV without loading private operator keys.

    Ethereum-home exchange-account strategies retain their existing valuation
    path; pool custody metadata must identify the hub's Safe.
    """
    account = read_lighter_pool_account(deployment_file)
    if account is None:
        return
    _, safe = account
    if safe.lower() != sync_model.vault.safe_address.lower():
        raise ValueError("Lighter satellite metadata belongs to another Safe")
    sync_model.lighter_pool_account = account


def create_approval_model(approval_type: ApprovalType) -> ApprovalModel:
    """Select how proposed trades receive operator approval.

    :param approval_type:
        Parsed CLI approval policy: unchecked execution or interactive approval.
    :return:
        Approval model implementing the selected policy.
    :raises NotImplementedError:
        The requested approval policy has no implementation.
    """
    if approval_type == ApprovalType.unchecked:
        return UncheckedApprovalModel()
    elif approval_type == ApprovalType.cli:
        return CLIApprovalModel()
    else:
        raise NotImplementedError()


@contextmanager
def locked_state_file(path: Path | str | None, *, enabled: bool = True) -> Iterator[Path | None]:
    """Hold state-file ownership and report contention as a clean CLI failure.

    Keep the context open from before the first working-state read until all
    saves and cleanup finish. The underlying lock is released on context exit
    or process death; its file is retained for later writers.

    :param path:
        State JSON path, resolved to an absolute path before use. Pass ``None``
        for a non-file store; no lock is created in that case.
    :param enabled:
        Whether to acquire writer ownership. False is for non-writing modes;
        a supplied path is still resolved and yielded without acquiring a lock.
    :return:
        A context manager yielding the canonical :class:`pathlib.Path`, or
        ``None`` for a non-file store. Use the yielded path for state operations.
    :raises click.ClickException:
        Another writer holds the lock. The message identifies both paths and
        tells the operator to stop the other process; the CLI exits with code 1.
    :raises OSError:
        A filesystem operation fails for a reason other than lock contention.
    """
    canonical = Path(path).resolve() if path is not None else None
    context = state_file_lock(canonical) if enabled and canonical is not None else nullcontext(canonical)
    try:
        with context as resolved:
            yield resolved
    except StateFileLocked as exc:
        raise click.ClickException(str(exc)) from exc


def create_state_store(
    state_file: Path, simulate: bool = False
) -> JSONFileStore | SimulateStore:
    """Construct the existing state backend for a command's execution mode.

    This factory does not acquire ownership. Writing callers must already hold
    :func:`locked_state_file` across loading, execution and saving.

    :param state_file:
        State JSON path, normally the canonical path yielded by the writer lock.
    :param simulate:
        Select a store whose sync callback does not persist simulated changes.
    :return:
        A JSONFileStore for writing, or a non-writing SimulateStore.
    """
    if simulate:
        return SimulateStore(state_file)
    return JSONFileStore(state_file)


def prepare_cache(
    executor_id: str,
    cache_path: Optional[Path],
    unit_testing=False,
) -> Path:
    """Prepare a cache location for this trade-executor.

    - Fail early if the cache path is not writable.
      Otherwise Docker might spit misleading "Device or resource busy" message.

    - Default is `./cache/$EXECUTOR_ID`

    - Unit tests share a fixed cache path across tests to speed
      up them
    """

    assert executor_id

    if not cache_path:
        # Avoid polluting user caches during test runs,
        # so we use different default
        generated = True
        if unit_testing:
            cache_path = Path("/tmp/trading-strategy-tests")
        else:
            # Default is ./cache/$EXECUTOR_ID
            cache_path = Path("cache").joinpath(executor_id)
    else:
        generated = False

    logger.info(
        "Dataset cache is %s, was generated from the executor id %s",
        os.path.realpath(cache_path),
        generated,
    )

    os.makedirs(cache_path, exist_ok=True)

    # Check that the cache is writable
    with open(cache_path.joinpath("cache.pid"), "wt") as out:
        print(os.getpid(), file=out)

    return cache_path


def prepare_token_cache(
    cache_path: Path,
    unit_testing: bool = False,
) -> "TokenDiskCache":
    """Prepare token cache for this trade-executor.

    - Token cache stores ERC-20 token metadata (symbol, decimals, name) to avoid
      repeated RPC calls when working with vaults and token contracts

    - Uses SQLite for persistent storage across executor runs

    - Stored as `{cache_path}/eth-defi-tokens.sqlite`

    :param cache_path:
        Cache directory path, already prepared by prepare_cache()

    :param unit_testing:
        Pass through to get_default_token_cache() to ensure consistent
        cache location with tradingstrategy.Client in test fixtures

    :return:
        Initialised token disk cache instance
    """

    assert cache_path, "cache_path must be provided"
    assert cache_path.exists(), (
        f"Cache path {cache_path} does not exist - call prepare_cache() first"
    )

    token_cache = get_default_token_cache(cache_path, unit_testing=unit_testing)

    logger.info(
        "Token cache initialised at %s with %d entries",
        token_cache.filename,
        len(token_cache),
    )

    return token_cache


def prepare_cache_and_token_cache(
    executor_id: str,
    cache_path: Optional[Path],
    unit_testing: bool = False,
) -> tuple[Path, "TokenDiskCache"]:
    """Prepare both dataset cache and token cache for a CLI command."""

    resolved_cache_path = prepare_cache(
        executor_id,
        cache_path,
        unit_testing=unit_testing,
    )
    token_cache = prepare_token_cache(
        resolved_cache_path,
        unit_testing=unit_testing,
    )
    return resolved_cache_path, token_cache


def create_metadata(
    name,
    short_description,
    long_description,
    icon_url,
    asset_management_mode: AssetManagementMode,
    chain_id: ChainId,
    vault: Optional[Vault | VelvetVault | LagoonVault],
    backtest_result: Optional[Path] = None,
    backtest_notebook: Optional[Path] = None,
    backtest_html: Optional[Path] = None,
    key_metrics_backtest_cut_off_days: float = 90,
    badges: Optional[str] = None,
    tags: Optional[Set[StrategyTag]] = None,
    hot_wallet: Optional[HotWallet] = None,
    sort_priority=0,
    fees=None,
    derive_addresses: dict[str, str] | None = None,
) -> Metadata:
    """Create metadata object from the configuration variables.

    - This metadata is exposed to frontend to be displayed on the website

    """

    on_chain_data = OnChainData(
        asset_management_mode=asset_management_mode,
        chain_id=chain_id,
        trade_executor_hot_wallet=hot_wallet.address if hot_wallet else None,
    )

    if vault:
        assert asset_management_mode.is_vault()

        match asset_management_mode:
            case AssetManagementMode.enzyme:
                assert isinstance(vault, Vault)
                on_chain_data.owner = vault.get_owner()
                on_chain_data.smart_contracts.update(
                    vault.deployment.contracts.get_all_addresses()
                )
                on_chain_data.smart_contracts.update(
                    {
                        "vault": vault.vault.address,
                        "comptroller": vault.comptroller.address,
                        "generic_adapter": vault.generic_adapter.address,
                        "payment_forwarder": vault.payment_forwarder.address
                        if vault.payment_forwarder
                        else None,
                        "terms_of_service": vault.terms_of_service_contract.address
                        if vault.terms_of_service_contract
                        else None,
                        "guard": vault.guard_contract.address
                        if vault.guard_contract
                        else None,
                    }
                )

                if vault.deployment.contracts.fund_value_calculator is None:
                    # Hot fix for Polygon
                    # TODO: Fix properly, legacy
                    match vault.web3.eth.chain_id:
                        case 137 | 31337:
                            on_chain_data.smart_contracts.update(
                                {
                                    "fund_value_calculator": "0xcdf038Dd3b66506d2e5378aee185b2f0084B7A33",
                                }
                            )
                        case 1:
                            on_chain_data.smart_contracts.update(
                                {
                                    "fund_value_calculator": "0x490e64E0690b4aa481Fb02255aED3d052Bad7BF1",
                                }
                            )
                        case 42161:
                            on_chain_data.smart_contracts.update(
                                {
                                    "fund_value_calculator": "0xea609eeb38d1ee8e8719597d47cc9276df9f8707",
                                }
                            )
                        case _:
                            raise NotImplementedError(
                                f"Chain {vault.web3.eth.chain_id}"
                            )
            case AssetManagementMode.velvet:
                assert isinstance(vault, VelvetVault)
                on_chain_data.smart_contracts.update(vault.info)
                on_chain_data.owner = vault.owner_address
            case AssetManagementMode.lagoon:
                assert isinstance(vault, LagoonVault)
                on_chain_data.smart_contracts.update(vault.info)
                # GuardV0 caps cumulative gross flow in a fixed settlement
                # window. Publish the live budget separately from contract
                # addresses so the frontend can explain when a Lagoon queue
                # needs direct Safe-governance settlement.
                guard_v0_metadata = fetch_lagoon_guard_v0_settlement_metadata(vault)
                if guard_v0_metadata is not None:
                    on_chain_data.smart_contracts["lagoon_guard_v0"] = guard_v0_metadata
                on_chain_data.owner = vault.safe_address
            case _:
                raise NotImplementedError(
                    f"Unsupported asset management mode: {asset_management_mode}"
                )

    if derive_addresses:
        on_chain_data.smart_contracts.update(derive_addresses)

    if backtest_result is not None:
        backtested_state = State.read_json_file(backtest_result)
    else:
        backtested_state = None

    metadata = Metadata(
        name,
        short_description,
        long_description,
        icon_url,
        native_datetime_utc_now(),
        executor_running=True,
        on_chain_data=on_chain_data,
        backtested_state=backtested_state,
        backtest_notebook=backtest_notebook,
        backtest_html=backtest_html,
        key_metrics_backtest_cut_off=datetime.timedelta(
            days=key_metrics_backtest_cut_off_days
        ),
        badges=Metadata.parse_badges_configuration(badges),
        tags=tags or set(),  # Always fill empty set
        sort_priority=sort_priority,
        fees=fees,
    )

    return metadata


def prepare_executor_id(id: Optional[str], strategy_file: Path) -> str:
    """Autodetect exeuctor id."""

    if id:
        # Explicitly passed
        pass
    else:
        # Guess id from the strategy file
        if strategy_file:
            id = Path(strategy_file).stem
            pass
        else:
            raise RuntimeError("EXECUTOR_ID or STRATEGY_FILE must be given")

    validate_executor_id(id)

    return id


def monkey_patch():
    """Apply all monkey patches."""
    patch_dataclasses_json()


def create_sync_model(
    asset_management_mode: AssetManagementMode,
    web3: Web3,
    hot_wallet: HotWallet,
    vault_address: Optional[str] = None,
    vault_adapter_address: Optional[str] = None,
    vault_payment_forwarder_address: Optional[str] = None,
    init=False,
    unit_testing=False,
    token_cache: "TokenDiskCache | None" = None,
    hypersync_api_key: str | None = None,
) -> SyncModel:
    """Create sync model for wallet type

    :param init:
        This is for state init only - no chain functions called
    :param hypersync_api_key:
        Explicit HyperSync credential; disabled or absent credentials use RPC in executor callers.
    """
    match asset_management_mode:
        case AssetManagementMode.hot_wallet:
            return HotWalletSyncModel(web3, hot_wallet)
        case AssetManagementMode.enzyme:
            reorg_mon = create_reorganisation_monitor(web3)
            return EnzymeVaultSyncModel(
                web3,
                vault_address,
                reorg_mon,
                only_chain_listener=True,
                hot_wallet=hot_wallet,
                generic_adapter_address=vault_adapter_address,
                vault_payment_forwarder_address=vault_payment_forwarder_address,
                scan_chunk_size=50_000,
            )
        case AssetManagementMode.velvet:
            vault = VelvetVault(
                web3,
                VaultSpec(web3.eth.chain_id, cast(HexAddress, vault_address)),
            )
            vault.check_valid_contract()
            return VelvetVaultSyncModel(vault, hot_wallet)
        case AssetManagementMode.lagoon:
            assert vault_adapter_address, (
                "TradingStrategyModuleV0 address must be given with Lagoon vault using VAULT_ADAPTER_ACCESS env option"
            )
            vault = LagoonVault(
                web3,
                VaultSpec(web3.eth.chain_id, cast(HexAddress, vault_address)),
                trading_strategy_module_address=vault_adapter_address,
                default_block_identifier="latest",
                token_cache=token_cache,
            )
            return LagoonVaultSyncModel(
                vault,
                hot_wallet,
                unit_testing=unit_testing,
                valuation_data_freshness=datetime.timedelta(days=2)
                if unit_testing
                else datetime.timedelta(hours=4),
                hypersync_api_key=hypersync_api_key,
            )
        case _:
            raise NotImplementedError()


def create_client(
    mod: StrategyModuleInformation,
    web3config: Web3Config,
    trading_strategy_api_key: Optional[str],
    cache_path: Optional[Path],
    test_evm_uniswap_v2_factory: Optional[str],
    test_evm_uniswap_v2_router: Optional[str],
    test_evm_uniswap_v2_init_code_hash: Optional[str],
    clear_caches: bool,
    asset_management_mode: AssetManagementMode | None = None,
    vault_pro_api_key: Optional[str] = None,
) -> Tuple[BaseClient | None, RoutingModel | None]:
    """Create a Trading Strategy client instance.

    - Read env inputs to determine which kind of enviroment/client we need to have

    - May create mock client if we run e2e tests

    - Otherwise create a real client

    :param vault_pro_api_key:
        Creem licence key for the paid vault datasets.

        Carried by the returned client, which is the object that reaches every
        place datasets are loaded, including strategy modules that only receive
        a client.

    :return:
        Client, routing model tuple.

        Routing  model is only returned if a test EVM routing set up is used (smart contracts
        deployed in the test).
    """

    client = None
    routing_model = None

    # Create our data client
    if test_evm_uniswap_v2_factory:
        # Running against a local dev chain
        client = UniswapV2MockClient(
            web3config.get_default(),
            test_evm_uniswap_v2_factory,
            test_evm_uniswap_v2_router,
            test_evm_uniswap_v2_init_code_hash,
        )

        client.initialise_mock_data()

        # For test strategies, running against a locally deployed Uniswap v2
        if mod.trade_routing == TradeRouting.user_supplied_routing_model:
            routing_model = UniswapV2Routing(
                factory_router_map={
                    test_evm_uniswap_v2_factory: (
                        test_evm_uniswap_v2_router,
                        test_evm_uniswap_v2_init_code_hash,
                    )
                },
                allowed_intermediary_pairs={},
                reserve_token_address=client.get_default_quote_token_address(),
            )

    elif trading_strategy_api_key:
        # Backtest / real trading
        client = Client.create_live_client(
            trading_strategy_api_key,
            cache_path=cache_path,
            settings_path=None,  # No interactive settings file with live execution
            vault_pro_api_key=vault_pro_api_key,
        )
        if clear_caches:
            client.clear_caches()
    else:
        # This run does not need to download any data
        pass

    # TODO: Move this to its own function
    if mod.trade_routing == TradeRouting.default:
        if asset_management_mode == AssetManagementMode.velvet:
            # Will be created later?
            routing_model = None
        else:
            # We eill call GenericRouting.initialise() later with pair universe data loaded
            logger.info("Using GenericRouting for Ethereum chains")
            routing_model = GenericRouting(pair_configurator=None)

    return client, routing_model


def backup_state(
    state_file: Path | str, backup_suffix="backup", unit_testing=False
) -> Tuple[JSONFileStore, State]:
    """Take a copy of the state file, then read the original file."""

    logger.info("Backing up %s", state_file)

    state_file = Path(state_file)
    store = create_state_store(state_file)
    assert not store.is_pristine(), f"State does not exists yet: {state_file}"

    # Make a backup
    # https://stackoverflow.com/a/47528275/315168
    backup_file = None
    # Several maintenance commands may run against the same copied test state.
    # Never treat an existing backup as permission to mutate without a new one.
    backup_attempts = 10 if unit_testing else 99
    for i in range(1, backup_attempts + 1):
        backup_file = state_file.with_suffix(f".{backup_suffix}-{i}.json")
        if os.path.exists(backup_file):
            continue

        shutil.copy(state_file, backup_file)
        break
    else:
        raise RuntimeError(f"Could not create backup {backup_file}")

    logger.info("Old state backed up as %s", backup_file)

    state = store.load()
    return store, state


def configure_default_chain(
    web3config: Web3Config,
    mod: StrategyModuleInformation,
):
    """Select a provider matching the strategy's declared default chain.

    This prevents a multichain command from using an arbitrary provider for
    vault calls. Existing single-chain and Anvil-fork selection rules are kept;
    legacy strategy metadata uses the historical BNB Chain default.

    :param web3config:
        Provider configuration updated in place, or None to skip selection.
    :param mod:
        Loaded strategy metadata supplying its default chain, when available.
    :raises RuntimeError:
        A declared default chain has neither a configured provider nor the
        supported local Anvil-fork connection.
    """
    if web3config is not None:
        if isinstance(mod, StrategyModuleInformation):
            # This path is not enabled for legacy strategy modules
            default_chain_id = mod.get_default_chain_id()
            if default_chain_id and default_chain_id in web3config.connections:
                # Strategy tells what chain to use and we have a matching connection.
                # For multichain strategies this picks the right chain for vault
                # contract calls instead of the first connection (see #1483).
                web3config.set_default_chain(default_chain_id)
                web3config.check_default_chain_id()
            elif default_chain_id and ChainId.anvil in web3config.connections:
                # The strategy's chain is not directly connected, but we have a local
                # Anvil mainnet fork passed as JSON_RPC_ANVIL. It is keyed as
                # ChainId.anvil even though it forks the strategy's real chain (e.g.
                # Ethereum), so use that single fork connection. Used by unit tests.
                web3config.choose_single_chain()
            elif default_chain_id:
                # Strategy declares a live chain we have no JSON-RPC connection for, and
                # this is not a test/fork setup. Fail fast instead of silently running
                # on whatever single chain happens to be configured.
                raise RuntimeError(
                    f"Strategy default chain {default_chain_id.name} ({default_chain_id.value}) "
                    f"has no JSON-RPC connection configured. "
                    f"Connected chains: {[c.name for c in web3config.connections]}. "
                    f"Set {get_rpc_env_var_name(default_chain_id)}."
                )
            else:
                # Strategy declares no default chain: single-chain setup, use the sole
                # configured connection.
                web3config.choose_single_chain()

        else:
            # Legacy unit testing path.
            # All chain_ids are 56 (BNB Chain)
            logger.warning("Legacy strategy module: makes assumption of BNB Chain")
            web3config.set_default_chain(ChainId.bsc)


def check_universe_chains_have_rpc(
    web3config: "Web3Config",
    universe: "TradingStrategyUniverse",
):
    """Validate that all chains in the trading universe have RPC connections configured.

    Call after create_trading_universe() to catch missing JSON-RPC
    configurations early, rather than failing during trade execution.

    :param web3config:
        Web3 configuration with RPC connections.

    :param universe:
        Trading universe with chains to check.
    :return:
        None. Missing RPC configuration is reported through an exception. Checks
        are skipped without a provider configuration or on configured test chains.
    :raises RuntimeError:
        A required chain has no usable RPC configuration, including its supported
        execution-chain mapping for non-EVM vault protocols.
    """
    if web3config is None:
        return

    configured_chains = set(web3config.connections.keys())

    # Skip check when running on test chains (e.g. Anvil forks of mainnet)
    # because the fork simulates a different chain than its chain ID suggests
    if configured_chains & set(TEST_CHAIN_IDS):
        return

    universe_chains = universe.data_universe.chains

    missing = set(universe_chains) - configured_chains

    # Hypercore (9999) shares the same RPC as Hyperliquid (999),
    # so don't flag it as missing when Hyperliquid is configured
    if ChainId.hypercore in missing and ChainId.hyperliquid in configured_chains:
        missing.discard(ChainId.hypercore)

    # Lighter pools (9998) are reached through the Ethereum RPC.
    if ChainId.lighter in missing and ChainId.ethereum in configured_chains:
        missing.discard(ChainId.lighter)

    if missing:
        missing_names = ", ".join(
            f"{c.get_name()} ({get_rpc_env_var_name(c)})"
            for c in sorted(missing, key=lambda c: c.value)
        )
        configured_names = ", ".join(
            c.get_name() for c in sorted(configured_chains, key=lambda c: c.value)
        )
        raise RuntimeError(
            f"Strategy universe uses chains that do not have JSON-RPC connections configured.\n"
            f"Missing RPCs for: {missing_names}\n"
            f"Configured RPCs for: {configured_names}\n"
            f"Set the corresponding environment variables listed above."
        )


def check_universe_chains_have_gas(
    web3config: "Web3Config",
    universe: "TradingStrategyUniverse",
    wallet_address: str,
    min_gas_balance: float = 0,
):
    """Check that the hot wallet has native token for gas on all universe chains.

    :param web3config:
        Web3 configuration with RPC connections.

    :param universe:
        Trading universe with chains to check.

    :param wallet_address:
        The hot wallet address (same across all chains).

    :param min_gas_balance:
        Minimum native token balance required per chain.
    """
    if web3config is None:
        return

    if min_gas_balance <= 0:
        return

    universe_chains = universe.data_universe.chains
    low_balance_chains = []

    for chain_id in universe_chains:
        try:
            web3 = web3config.get_connection(chain_id)
        except KeyError:
            continue  # Already handled by check_universe_chains_have_rpc

        if web3 is None:
            continue

        raw_balance = web3.eth.get_balance(wallet_address)
        balance = Decimal(raw_balance) / Decimal(10**18)

        if balance < min_gas_balance:
            low_balance_chains.append((chain_id, balance))

    if low_balance_chains:
        details = "\n".join(
            f"  {c.get_name()}: {balance:.8f} native tokens"
            for c, balance in low_balance_chains
        )
        raise RuntimeError(
            f"Hot wallet {wallet_address} does not have enough gas on all universe chains.\n"
            f"Minimum required: {min_gas_balance} native tokens per chain.\n"
            f"Low balance chains:\n{details}\n"
            f"Top up the wallet or adjust MIN_GAS_BALANCE environment variable."
        )


def check_universe_contracts_resolve(
    web3config: "Web3Config",
    universe: "TradingStrategyUniverse",
    execution_model,
):
    """Validate that every on-chain contract the universe will trade resolves before trading.

    Cross-chain (CCTP) trades bridge USDC to a destination chain and then deposit
    into a destination-chain vault. The bridge burn is irreversible, so we must
    fail fast here rather than stranding funds on a chain whose satellite Lagoon
    module is missing or whose contracts do not exist.

    For a multichain Lagoon deployment this checks:

    1. Every non-primary chain that carries a tradeable pair has a satellite Lagoon
       vault configured. Satellites come from the ``SATELLITE_MODULES`` env var
       (see :py:func:`create_execution_and_sync_model`); deploying the guard with
       ``lagoon-deploy-vault`` does NOT wire this up automatically.
    2. Each configured satellite Safe and its trading strategy module have on-chain
       code on their chain (catches CREATE2 mismatches and wrong module addresses).
    3. Each tradeable vault contract has on-chain code on its chain.

    :param web3config:
        Web3 configuration with RPC connections.

    :param universe:
        Trading universe constructed for the run.

    :param execution_model:
        Execution model; satellite vaults and the primary chain are read from it.

    :return:
        None after validation. Empty configurations and test-chain providers
        skip the contract-resolution checks.

    :raises RuntimeError:
        With actionable guidance when a chain is unconfigured or a contract does
        not resolve on-chain.
    """
    if web3config is None or universe is None:
        return

    configured_chains = set(web3config.connections.keys())

    # Skip on Anvil forks: forked addresses differ from the chain they simulate.
    if configured_chains & set(TEST_CHAIN_IDS):
        return

    satellite_vaults = getattr(execution_model, "satellite_vaults", {}) or {}

    # Primary chain = the master vault chain. Fall back to the first universe chain.
    primary_chain_id = None
    tx_builder = getattr(execution_model, "tx_builder", None)
    if tx_builder is not None:
        primary_chain_id = getattr(tx_builder, "chain_id", None)
    if primary_chain_id is None:
        primary_chain_id = universe.get_primary_chain().value

    # Satellite modules are only required for vault/Safe custody (e.g. Lagoon),
    # where each chain needs its own Safe + guard module. Hot-wallet custody uses
    # the same EOA on every chain, so cross-chain bridging needs no satellites and
    # must not be flagged. This mirrors the custody resolver: a tx_builder with a
    # ``vault`` resolves the mint recipient to the per-chain Safe, whereas a plain
    # hot-wallet tx_builder uses its own address everywhere.
    requires_satellites = (
        tx_builder is not None and getattr(tx_builder, "vault", None) is not None
    )

    errors: list[str] = []

    def _has_code(chain_id_value: int, address: str) -> bool | None:
        """Check contract bytecode on the requested configured chain.

        :param chain_id_value:
            Numeric chain identifier used to select a provider.
        :param address:
            Contract address converted to checksum form before the RPC call.
        :return:
            True for non-empty bytecode, False for no code, or None when the
            chain lacks a provider and its configuration error is handled elsewhere.
        """
        # Returns True/False, or None when the chain has no RPC
        # (already reported by check_universe_chains_have_rpc()).
        try:
            web3 = web3config.get_connection(ChainId(chain_id_value))
        except KeyError:
            return None
        if web3 is None:
            return None
        code = web3.eth.get_code(web3.to_checksum_address(address))
        return code is not None and len(code) > 0

    # Collect chains that carry tradeable (non-bridge) pairs, and check vault contracts.
    tradeable_chains: set[int] = set()
    for pair in universe.iterate_pairs():
        if pair.is_cctp_bridge():
            continue
        # HyperCore (Hyperliquid) vault pairs use a synthetic chain id (9999) and
        # are not EVM contracts — they have their own multi-phase settlement and
        # need no CCTP satellite. The CCTP planner skips them for the same reason,
        # so they must neither require a satellite module nor be get_code()-checked.
        if pair.is_hyperliquid_vault():
            continue
        # Lighter pools (synthetic chain 9998) are API holdings of the
        # Ethereum Safe's Lighter account: they need the Ethereum satellite,
        # but have no contract to resolve.
        if pair.is_lighter_pool():
            tradeable_chains.add(normalise_custody_chain_id(pair.chain_id))
            continue
        tradeable_chains.add(pair.chain_id)

        # (3) The vault contract must resolve on its own chain.
        if pair.is_vault():
            resolved = _has_code(pair.chain_id, pair.base.address)
            if resolved is False:
                errors.append(
                    f"Vault contract {pair.base.address} ({pair.get_vault_name()}) "
                    f"has no code on {ChainId(pair.chain_id).get_name()}."
                )

    # (1) For vault/Safe custody, every non-primary tradeable chain needs a
    #     satellite Lagoon module. Skipped for hot-wallet custody (same EOA on all
    #     chains, so no satellite is required for cross-chain bridging).
    for chain_id_value in sorted(c for c in tradeable_chains if c != primary_chain_id):
        if requires_satellites and chain_id_value not in satellite_vaults:
            configured = [ChainId(c).get_slug() for c in satellite_vaults] or ["none"]
            errors.append(
                f"Universe trades on {ChainId(chain_id_value).get_name()} "
                f"(chain {chain_id_value}) but no Lagoon satellite module is configured for it. "
                f"Cross-chain trades bridge USDC there irreversibly and then cannot deposit. "
                f"Add this chain to the SATELLITE_MODULES env var "
                f'(JSON like {{"{ChainId(chain_id_value).get_slug()}": "0x<module address>"}}); '
                f"the module address is in your lagoon-deploy-vault report. "
                f"Configured satellite chains: {configured}."
            )

    # (2) Configured satellite Safe + trading strategy module must resolve on-chain.
    for chain_id_value, satellite_vault in satellite_vaults.items():
        safe_address = getattr(satellite_vault, "safe_address", None)
        module_address = getattr(
            satellite_vault, "trading_strategy_module_address", None
        )
        if safe_address and _has_code(chain_id_value, safe_address) is False:
            errors.append(
                f"Satellite Safe {safe_address} has no code on "
                f"{ChainId(chain_id_value).get_name()} - the master Safe may not be "
                f"deployed there (CREATE2 mismatch)."
            )
        if module_address and _has_code(chain_id_value, module_address) is False:
            errors.append(
                f"Satellite trading strategy module {module_address} has no code on "
                f"{ChainId(chain_id_value).get_name()}."
            )

    if errors:
        bullet = "\n".join(f"  - {e}" for e in errors)
        raise RuntimeError(
            f"Cannot resolve all required contracts before trading:\n{bullet}"
        )
