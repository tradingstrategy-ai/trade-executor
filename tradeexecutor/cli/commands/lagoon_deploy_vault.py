"""lagoon-deploy-vault CLI command.

See :ref:`vault deployment` for the full documentation how to use this command.

Example how to manually test:

.. code-block:: shell

    export SIMULATE=true
    export FUND_NAME="Up only and then more"
    export FUND_SYMBOL="UP"
    export VAULT_RECORD_FILE="/tmp/sample-vault-deployment.json"
    export OWNER_ADDRESS="0x238B0435F69355e623d99363d58F7ba49C408491"

    #
    # Asset configuration
    #

    # USDC
    export DENOMINATION_ASSET="0x2791Bca1f2de4661ED88A30C99A7a9449Aa84174"
    # Whitelisted tokens for Polygon: WETH, WMATIC
    export WHITELISTED_ASSETS="0x7ceb23fd6bc0add59e62ac25578270cff1b9f619 0x0d500B1d8E8eF31E21C99d1Db9A6444d3ADf1270"

    #
    # Secret configuration
    #

    export JSON_RPC_POLYGON=
    export PRIVATE_KEY=
    # Is Polygonscan.com API key, passed to Forge
    export ETHERSCAN_API_KEY=

    #
    # Verifier configuration (optional)
    #

    # For Blockscout-based chains (e.g., Derive Chain):
    # export VERIFIER=blockscout
    # export VERIFIER_URL=https://explorer.derive.xyz/api

    #
    # Asset managers (optional, defaults to PRIVATE_KEY address)
    #

    # Ordered comma-separated list. The first address becomes the
    # primary asset manager and Lagoon valuation manager. Any later
    # addresses become secondary asset managers with guard sender
    # permissions only.
    #
    # export ASSET_MANAGER="0x..., 0x..."

    trade-executor lagoon-deploy-vault

To deploy a restrictive Hyperliquid guard from a strategy universe, pass
``--strategy-file`` and ``--whitelist-known-hyperliquid-vaults``. This keeps
both ``anyAsset`` and ``anyHypercoreVault`` disabled while whitelisting each
native vault known when the guard is deployed.

To activate a Safe-owned Lighter account during a fresh Ethereum deployment,
use ``--generate-lighter-api-key`` (optionally with
``--lighter-api-key-index``). This subscribes 1 USDC through Lagoon, deposits
all of it to activate Lighter and registers the public key before the Safe
ownership ceremony is finished. Sub-accounts need ``--strategy-file`` naming a
module whose ``Parameters.lighter_sub_accounts`` declares them (optionally
with ``--lighter-sub-account-api-key-index``); one Lighter sub-account with
its own key is created per declaration and its key is written to a private
hand-over file named after the sub-account id. The human text record, Markdown report and runtime state artefact
contain public account metadata only. The paired JSON record is the sole
secret-bearing output; back it up in a secret store immediately, never paste
it into tickets or chat, and use the text/Markdown artefacts for support.
Lighter valuation uses the public API and does not load this private key. Stop
the executor while collateral is moving between the Safe and Lighter, and
resume only after the public account response reflects the settlement.
"""

import json
import logging
import os
import random
import re
import sys
from dataclasses import dataclass, field, fields, is_dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, cast

from eth_defi.aave_v3.constants import AAVE_V3_DEPLOYMENTS
from eth_defi.aave_v3.deployment import \
    fetch_deployment as fetch_aave_deployment
from eth_defi.abi import ONE_ADDRESS_STR
from eth_defi.erc_4626.classification import create_vault_instance
from eth_defi.erc_4626.core import ERC4626Feature
from eth_defi.erc_4626.vault import ERC4626Vault
from eth_defi.erc_4626.vault_protocol.lagoon.config import \
    get_lagoon_chain_config
from eth_defi.erc_4626.vault_protocol.lagoon.deployment import (
    DEFAULT_LAGOON_SETTLEMENT_WINDOW, DEFAULT_MANAGEMENT_RATE, DEFAULT_PERFORMANCE_RATE,
    LIGHTER_BOOTSTRAP_SUBSCRIPTION, LagoonDeploymentParameters, LagoonMultichainDeployment, LighterAccountSetup,
    deploy_automated_lagoon_vault, deploy_multichain_lagoon_vault)
from eth_defi.erc_4626.vault_protocol.lagoon.lighter import LIGHTER_MULTICHAIN_BOOTSTRAP_SUBSCRIPTION, LagoonLighterActivation
from eth_defi.hotwallet import HotWallet
from eth_defi.compat import native_datetime_utc_now
from eth_defi.lighter.api import LIGHTER_MIN_MAINNET_USDC
from eth_defi.lighter.api_key import LighterApiKey
from eth_defi.lighter.constants import LIGHTER_L1_CONTRACT, LIGHTER_USDC_ETHEREUM
from eth_defi.lighter.deployment import LighterDeployment
from eth_defi.lighter.pubkey import MIN_API_KEY_INDEX
from eth_defi.safe.deployment import fetch_safe_deployment
from eth_defi.token import TokenDetails, TokenDiskCache, fetch_erc20_details
from eth_defi.uniswap_v2.constants import UNISWAP_V2_DEPLOYMENTS
from eth_defi.uniswap_v2.deployment import fetch_deployment
from eth_defi.uniswap_v3.constants import UNISWAP_V3_DEPLOYMENTS
from eth_defi.uniswap_v3.deployment import \
    fetch_deployment as fetch_deployment_uni_v3
from tradingstrategy.chain import ChainId
from typer import Option
from web3 import Web3

from tradeexecutor.cli.bootstrap import (create_web3_config, prepare_cache,
                                         prepare_executor_id, prepare_token_cache,
                                         resolve_deployment_file)
from tradeexecutor.cli.commands import shared_options
from tradeexecutor.cli.commands.app import app
from tradeexecutor.cli.commands.lagoon_utils import create_hot_wallet
from tradeexecutor.cli.commands.shared_options import \
    parse_comma_separated_list
from tradeexecutor.cli.log import setup_logging
from tradeexecutor.ethereum.lagoon.deploy_report import (
    add_module_verification_report,
    generate_multichain_deployment_report,
    print_deployment_report,
)
from tradeexecutor.ethereum.lagoon.guard_proposal import describe_pending_guard_migration, prepare_guard_proposal, submit_guard_migration
from tradeexecutor.ethereum.lagoon.preflight_report import log_deployment_preflight_report
from tradeexecutor.ethereum.lagoon.universe_config import (
    normalise_deployment_chain_id,
    translate_trading_universe_to_lagoon_config,
)
from tradeexecutor.exchange_account.lighter import (
    LIGHTER_PUBLIC_METADATA_LABELS,
    format_lighter_sub_account_lines,
    get_public_lighter_metadata,
)
from tradeexecutor.monkeypatch.web3 import \
    construct_sign_and_send_raw_middleware
from tradeexecutor.strategy.execution_context import one_off_execution_context
from tradeexecutor.strategy.pandas_trader.create_universe_wrapper import \
    call_create_trading_universe
from tradeexecutor.exchange_account.lighter_operator import get_lighter_handover_path
from tradeexecutor.exchange_account.sub_account import get_sub_account_ids
from tradeexecutor.strategy.strategy_module import read_strategy_module


logger = logging.getLogger(__name__)


def _calculate_safe_threshold(multisig_owners: list[str]) -> int:
    """Lagoon deployment policy for Safe threshold."""
    return max(1, len(multisig_owners) - 1)


def _validate_lighter_initial_capital(
    denomination_token: TokenDetails,
    hot_wallet: HotWallet,
    web3: Web3,
) -> Decimal:
    """Verify that the deployer can fund a Lighter-enabled Lagoon vault.

    Deployment subscribes :data:`LIGHTER_BOOTSTRAP_SUBSCRIPTION` (1 USDC)
    through Lagoon and deposits all of it to activate the Lighter account, so
    a fresh vault starts with an empty Safe.

    :param denomination_token:
        Canonical Ethereum USDC used as the Lagoon denomination asset.
    :param hot_wallet:
        Deployer and initial asset manager paying the subscription.
    :param web3:
        Ethereum connection used to read the deployer's native gas balance.
    :return:
        Current deployer native-USDC balance.
    :raises ValueError:
        If the deployer cannot fund the required initial subscription.
    """
    balance = denomination_token.fetch_balance_of(hot_wallet.address)
    if balance < LIGHTER_BOOTSTRAP_SUBSCRIPTION:
        raise ValueError(
            f"Lighter-enabled Lagoon deployment requires at least "
            f"{LIGHTER_BOOTSTRAP_SUBSCRIPTION} {denomination_token.symbol} "
            f"for the initial subscription, but deployer {hot_wallet.address} has {balance}",
        )
    if hot_wallet.get_native_currency_balance(web3) <= 0:
        raise ValueError(
            f"Lighter-enabled Lagoon deployment requires native gas tokens, "
            f"but deployer {hot_wallet.address} has no ETH",
        )
    return balance


def _normalize_multisig_owners(multisig_owners: list[str] | None, hot_wallet: HotWallet) -> list[str]:
    """Backwards-compatible owner normalisation helper for simple CLI paths."""
    owners, _ = _resolve_multisig_configuration(
        multisig_owners=multisig_owners,
        hot_wallet=hot_wallet,
    )
    return owners


def _resolve_multisig_configuration(
    *,
    multisig_owners: list[str] | None,
    hot_wallet: HotWallet,
    web3: Web3 | None = None,
    guard_only: bool = False,
    existing_safe_address: str | None = None,
    logger=None,
) -> tuple[list[str], int]:
    """Resolve Safe owners and threshold for deployment.

    Guard-only redeploys should reuse the live Safe configuration when the
    operator did not explicitly provide ``MULTISIG_OWNERS``.
    """
    if multisig_owners:
        return multisig_owners, _calculate_safe_threshold(multisig_owners)

    if guard_only and existing_safe_address:
        assert web3 is not None, "web3 is required to read existing Safe owners"
        safe = fetch_safe_deployment(web3, existing_safe_address)
        owners = [Web3.to_checksum_address(owner) for owner in safe.retrieve_owners()]
        threshold = safe.retrieve_threshold()
        if logger is not None:
            logger.info(
                "Resolved multisig owners from existing Safe %s: owners=%s, threshold=%d",
                existing_safe_address,
                owners,
                threshold,
            )
        return owners, threshold

    owners = [hot_wallet.address]
    return owners, _calculate_safe_threshold(owners)


def _resolve_asset_managers(asset_manager_addresses: list[str] | str | None, hot_wallet: HotWallet) -> list[str]:
    """Resolve ordered asset manager addresses.

    Defaults to the deployer hot wallet when the CLI input is omitted or
    contains only whitespace.
    """
    if isinstance(asset_manager_addresses, str):
        raw_addresses = [asset_manager_addresses]
    elif asset_manager_addresses:
        raw_addresses = list(asset_manager_addresses)
    else:
        return [hot_wallet.address]

    resolved_addresses = [
        Web3.to_checksum_address(address.strip())
        for address in raw_addresses
        if address and address.strip()
    ]
    if resolved_addresses:
        return resolved_addresses
    return [hot_wallet.address]


def _resolve_multichain_fund_metadata(
    *,
    fund_name: str | None,
    fund_symbol: str | None,
    existing_vault_address: str | None,
    universe,
    chain_web3: dict[str, Web3],
    token_cache: TokenDiskCache | None = None,
    logger,
) -> tuple[str, str]:
    """Resolve fund name and symbol for multichain deploys.

    When redeploying a guard against an existing source-chain Lagoon vault,
    re-use the vault's current name and symbol unless explicitly overridden.
    """
    resolved_fund_name = fund_name
    resolved_fund_symbol = fund_symbol

    if existing_vault_address and (resolved_fund_name is None or resolved_fund_symbol is None):
        reserve_asset = list(universe.reserve_assets)[0]
        source_chain_id = normalise_deployment_chain_id(reserve_asset.chain_id)
        source_chain_slug = ChainId(source_chain_id).get_slug()
        source_web3 = chain_web3[source_chain_slug]
        existing_vault = create_vault_instance(
            source_web3,
            existing_vault_address,
            {ERC4626Feature.lagoon_like},
            token_cache=token_cache,
        )
        if resolved_fund_name is None:
            resolved_fund_name = existing_vault.name
        if resolved_fund_symbol is None:
            resolved_fund_symbol = existing_vault.symbol
        logger.info(
            "Resolved existing multichain vault metadata from %s on %s: name=%s, symbol=%s",
            existing_vault_address,
            source_chain_slug,
            resolved_fund_name,
            resolved_fund_symbol,
        )

    return resolved_fund_name or "Strategy Vault", resolved_fund_symbol or "CSV"


def _write_file(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wt") as out:
        out.write(content)


def _write_json_file(path: Path, data: Any, *, indent: int | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wt") as out:
        out.write(json.dumps(data, indent=indent))


def _resolve_deployment_artifact_paths(
    vault_record_file: Path | None,
) -> tuple[Path | None, Path | None]:
    """Resolve human text and operator JSON paths without crossing payloads."""
    if vault_record_file is None:
        return None, None
    if vault_record_file.suffix.lower() == ".json":
        return vault_record_file.with_suffix(".txt"), vault_record_file
    return vault_record_file, vault_record_file.with_suffix(".json")


def _validate_private_record_path(vault_record_file: Path | None) -> Path | None:
    """Validate the exclusive operator JSON target before on-chain work."""
    _text_path, json_path = _resolve_deployment_artifact_paths(vault_record_file)
    if json_path is None:
        raise RuntimeError("Lighter activation requires a vault record path")
    json_path.parent.mkdir(parents=True, exist_ok=True)
    if json_path.exists():
        raise RuntimeError(
            f"Private Lighter deployment record already exists: {json_path}"
        )
    if not os.access(json_path.parent, os.W_OK):
        raise RuntimeError(
            f"Cannot write private Lighter deployment record: {json_path}"
        )
    return json_path


def _write_private_json_file(
    path: Path,
    data: Any,
    *,
    indent: int | None = None,
    exclusive: bool,
) -> None:
    """Write an operator JSON record with mode 0600 and optional O_EXCL."""
    payload = json.dumps(data, indent=indent) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    flags = os.O_WRONLY | os.O_CREAT
    if exclusive:
        flags |= os.O_EXCL
    else:
        # Ordinary (non-secret) deployment records retain the historical
        # replacement behaviour.  O_TRUNC is important here: without it a
        # shorter second report would leave trailing JSON from the previous
        # deployment in the file.
        flags |= os.O_TRUNC
    fd = os.open(path, flags, 0o600)
    try:
        out = os.fdopen(fd, "w")
    except Exception:
        os.close(fd)
        raise
    with out:
        out.write(payload)
    os.chmod(path, 0o600)


@dataclass(slots=True)
class LighterKeyBackup:
    """Save each generated Lighter API key to a private file before it is registered.

    ``lagoon-deploy-vault`` writes the private records only after the
    deployment helper returns. Without a backup, a failure after a key was
    registered on Lighter loses it, and the account needs a Safe
    ``changePubKey`` to get a new one. eth-defi calls :py:meth:`save` with
    each key before registering it; the command calls :py:meth:`remove` once
    every record is written, and keeps the files on failure.

    Each file is created exclusively with mode 0600 and named after its
    generation order and public key, so a retried deployment never
    overwrites recovery material from an earlier attempt.
    """

    #: Directory holding the backups, created with mode 0700.
    directory: Path

    #: Files written by this deployment, in generation order.
    saved: list[Path] = field(default_factory=list)

    def save(self, key: LighterApiKey, role: str) -> None:
        """Write one generated key before it is registered.

        :param key:
            Key pair just generated by the deployment.
        :param role:
            ``master`` or ``sub-account <id>``.
        """
        self.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        os.chmod(self.directory, 0o700)
        path = self.directory / f"lighter-api-key-{len(self.saved) + 1}-{key.public_key.removeprefix('0x')[:16]}.json"
        _write_private_json_file(
            path,
            {
                "role": role,
                "created_at": native_datetime_utc_now().isoformat(),
                "api_key_index": key.api_key_index,
                "public_key": key.public_key,
                "private_key": key.private_key,
            },
            indent=2,
            exclusive=True,
        )
        self.saved.append(path)
        logger.warning("Saved the generated Lighter API key of the %s to %s until the deployment records are written", role, path)

    def remove(self) -> None:
        """Delete the backups after every deployment record has been written."""
        for path in self.saved:
            path.unlink(missing_ok=True)
        logger.info("Deployment records written; deleted %d Lighter API key backups from %s", len(self.saved), self.directory)


def _get_lighter_activation_report_path(private_json_path: Path | None, lighter_key_backup: LighterKeyBackup | None) -> Path:
    """Choose the private location of the coordinator's key-bearing activation report.

    The report holds the generated API key before it is registered, so it is
    the multichain counterpart of :py:class:`LighterKeyBackup`. Use the backup
    directory when given, otherwise the operator record's directory.

    :param private_json_path:
        Validated operator record path.
    :param lighter_key_backup:
        Optional ``--lighter-key-backup-dir`` backup.
    :return:
        Report path that must not exist yet.
    """
    if lighter_key_backup is not None:
        lighter_key_backup.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        return lighter_key_backup.directory / "lighter-activation-report.jsonl"
    assert private_json_path is not None, "Lighter activation requires a vault record path"
    return private_json_path.with_name(private_json_path.stem + ".lighter-activation.jsonl")


def _write_lighter_private_record(
    vault_record_file: Path,
    private_json_payload: dict[str, Any],
    logger: logging.Logger,
) -> None:
    """Persist generated Lighter credentials before any report network calls."""
    _text_path, json_path = _resolve_deployment_artifact_paths(vault_record_file)
    assert json_path is not None
    _write_private_json_file(
        json_path,
        _serialise_artifact_value(private_json_payload),
        indent=2,
        exclusive=True,
    )
    logger.info("Saved private Lighter deployment data to %s (mode 0600)", os.path.abspath(json_path))


def _get_lighter_private_setup(lighter_setup: LighterAccountSetup) -> dict[str, Any]:
    """Build the executor's private Lighter record from a deployment setup.

    The executor record holds only the master API key. Sub-account keys
    belong to the external traders and are written to separate hand-over
    files by :py:func:`_write_lighter_handover_records`; an operator may
    also pass those files to the executor with
    ``LIGHTER_SUB_ACCOUNT_OPERATOR_RECORD_FILES``.

    :param lighter_setup:
        Setup returned by the eth-defi deployment.
    :return:
        JSON-friendly master setup with public sub-account metadata.
    """
    payload = {
        field.name: _serialise_artifact_value(getattr(lighter_setup, field.name))
        for field in fields(lighter_setup)
        if field.name != "sub_accounts"
    }
    payload["sub_accounts"] = [sub.as_public_dict() for sub in lighter_setup.sub_accounts]
    return payload


def _write_lighter_handover_records(
    vault_record_file: Path,
    lighter_setup: LighterAccountSetup,
    *,
    safe_address: str,
    vault_address: str | None,
    module_address: str | None,
    logger: logging.Logger,
) -> list[Path]:
    """Write one owner-only hand-over record per Lighter sub-account.

    Each file holds a single sub-account's API key for the external trader,
    such as a Nautilus strategy, and is named after the sub-account id the
    strategy declared. Files are created exclusively with mode ``0600`` next
    to the executor's private record. The executor reads one
    only when an operator passes it in ``LIGHTER_SUB_ACCOUNT_OPERATOR_RECORD_FILES``.

    :param vault_record_file:
        ``VAULT_RECORD_FILE`` path chosen by the operator.
    :param lighter_setup:
        Setup returned by the eth-defi deployment.
    :param safe_address:
        Safe owning the Lighter accounts.
    :param vault_address:
        Lagoon vault address.
    :param module_address:
        Safe trading module address, so the file also loads as an operator record.
    :param logger:
        Command logger.
    :return:
        Written hand-over paths.
    """
    _text_path, json_path = _resolve_deployment_artifact_paths(vault_record_file)
    assert json_path is not None
    paths = []
    for sub in lighter_setup.sub_accounts:
        path = get_lighter_handover_path(json_path, str(sub.label or sub.account_index))
        _write_private_json_file(
            path,
            {**sub.as_handover_dict(safe_address=safe_address, vault_address=vault_address), "module_address": module_address},
            indent=2,
            exclusive=True,
        )
        logger.info("Saved Lighter sub-account %d hand-over record to %s (mode 0600)", sub.account_index, os.path.abspath(path))
        paths.append(path)
    return paths


def _write_deployment_artifacts(
    vault_record_file: Path | None,
    *,
    text_payload: str,
    public_json_payload: Any,
    private_json_payload: Any | None = None,
    simulate: bool,
    logger: logging.Logger,
    include_private_key: bool = False,
    write_json: bool = True,
) -> None:
    """Write text, public and (when enabled) private deployment artifacts."""
    if not vault_record_file or simulate:
        logger.info("Skipping record file because of simulation")
        return

    text_path, json_path = _resolve_deployment_artifact_paths(vault_record_file)
    assert text_path is not None and json_path is not None
    if write_json and include_private_key and json_path.exists():
        raise FileExistsError(f"Private Lighter deployment record already exists: {json_path}")
    if write_json:
        payload = private_json_payload if include_private_key else public_json_payload
        if include_private_key and payload is None:
            raise RuntimeError("Lighter deployment did not produce a private operator record")
        payload = _serialise_artifact_value(payload)
        if not include_private_key:
            # Keep the writer defensive as well as the payload builders: a future
            # report field must not turn the public JSON path into a secret sink.
            payload = _remove_private_key_fields(payload)
        elif isinstance(payload, dict):
            # Keep the human record public even if a custom upstream formatter or
            # caller accidentally put the generated key into its text payload.
            text_payload = _redact_private_keys_from_text(text_payload, payload)
        indent = 2 if isinstance(payload, dict) and payload.get("multichain") else None
    _write_file(text_path, text_payload)
    if write_json:
        _write_private_json_file(
            json_path,
            payload,
            indent=indent,
            exclusive=include_private_key,
        )
    logger.info("Wrote deployment record to %s", os.path.abspath(text_path))


def _update_text_proposal(path: Path, slug: str, proposal: dict, *, multichain: bool) -> None:
    """Keep the human record's current proposal status in step with its JSON."""
    text = path.read_text()
    start = text.find(f"Chain: {slug}\n") if multichain else 0
    if start < 0:
        path.write_text(text.rstrip() + f"\nSafe proposal for {slug}: submitted\nSafe transaction: {proposal['url']}\n")
        return
    next_chain = text.find("\nChain: ", start + 1) if multichain else -1
    report = text.find("\nGuard report\n", start + 1) if multichain else -1
    end = min((position for position in (next_chain, report) if position >= 0), default=len(text))
    section = text[start:end]
    section, count = re.subn(
        r"(?m)^([ \t]*)Safe proposal status: pending$",
        lambda match: f"{match.group(1)}Safe proposal status: submitted\n{match.group(1)}Safe transaction: {proposal['url']}",
        section,
        count=1,
    )
    if not count:
        indent = "    " if multichain else "  "
        section = section.rstrip() + f"\n{indent}Safe proposal status: submitted\n{indent}Safe transaction: {proposal['url']}\n"
    path.write_text(text[:start] + section + text[end:])


def resubmit_guard_migration(
    deployment_file: Path,
    chain_web3: dict[str, Web3],
    private_key: str,
    *,
    chain: str | None = None,
    safe_api_key: str | None = None,
) -> dict[str, dict]:
    """Submit pending proposals from a guard deployment record without redeploying."""
    text_path, json_path = _resolve_deployment_artifact_paths(deployment_file)
    assert json_path is not None
    record = json.loads(json_path.read_text())
    if record.get("multichain"):
        migrations = {
            slug: dep["guard_migration"]
            for slug, dep in record["deployments"].items()
            if dep.get("guard_migration")
        }
    else:
        migration = record.get("Guard migration")
        if not migration:
            migrations = {}
        elif chain:
            if chain not in chain_web3:
                raise ValueError(f"No JSON-RPC connection configured for chain {chain}")
            migrations = {chain: migration}
        elif len(chain_web3) == 1:
            migrations = {next(iter(chain_web3)): migration}
        else:
            raise ValueError("A single-chain deployment record requires one JSON-RPC connection; use --chain-name to select it")
    if not migrations:
        raise ValueError(f"No guard migration found in {json_path}")
    if chain:
        if chain not in migrations:
            raise ValueError(f"No guard migration for chain {chain} in {json_path}")
        migrations = {chain: migrations[chain]}
    results = {}
    errors = []
    for slug, migration in migrations.items():
        proposal = migration.get("safe_proposal") or {}
        if proposal.get("status") == "submitted":
            if not proposal.get("safe_tx_hash") or not proposal.get("url"):
                errors.append(f"{slug}: submitted proposal is missing its hash or URL in the deployment record")
                continue
            results[slug] = proposal
            continue
        if slug not in chain_web3:
            errors.append(f"{slug}: no JSON-RPC connection configured")
            continue
        try:
            context = prepare_guard_proposal(
                chain_web3[slug],
                migration["safe_address"],
                private_key,
                expected_old_guard_address=migration["old_guard_address"],
            )
            result = submit_guard_migration(
                context,
                migration["new_guard_address"],
                private_key,
                safe_api_key=safe_api_key,
                expected_proposal=proposal,
            )
        except Exception as exc:
            errors.append(f"{slug}: {exc}")
            continue
        migration["safe_proposal"] = result
        _write_private_json_file(json_path, record, indent=2, exclusive=False)
        if text_path and text_path.exists():
            _update_text_proposal(text_path, slug, result, multichain=bool(record.get("multichain")))
        results[slug] = result
    if errors:
        raise RuntimeError("Guard proposal submission incomplete: " + "; ".join(errors) + f". Deployment record: {json_path}")
    return results


def _write_markdown_report(vault_record_file: Path | None, markdown_report: str, logger) -> None:
    """Write deployment Markdown report next to other artifacts."""
    if not vault_record_file:
        return

    md_path = vault_record_file.with_name("deployment-report.md")
    _write_file(md_path, markdown_report)
    logger.info("Wrote deployment report to %s", os.path.abspath(md_path))


def _write_state_sibling_deployment_artifact(
    strategy_file: Path | None,
    json_payload: Any,
    *,
    simulate: bool,
    logger,
    executor_id: str | None = None,
    state_file: Path | None = None,
    primary_chain_id: ChainId | None = None,
) -> None:
    """Copy the machine-readable deployment JSON next to the strategy state file.

    The runtime reads ``state/{id}.deployment.json`` to auto-discover satellite
    Lagoon modules (see :py:func:`tradeexecutor.cli.bootstrap.resolve_satellite_modules`),
    so every CLI command picks them up without a manual ``SATELLITE_MODULES`` env var.

    The executor id comes from ``EXECUTOR_ID`` for standalone deployment or is
    derived from the strategy module for the legacy strategy deployment path.
    ``state_file`` is an explicit override used by standalone commands and
    tests; otherwise normal ``STATE_FILE`` environment resolution is preserved.

    Single-chain deploy reports predate the multichain JSON schema.  Supplying
    ``primary_chain_id`` lets this helper wrap that report in the same
    ``deployments`` map consumed by runtime bootstrap.
    """
    if simulate:
        return

    # The runtime artifact is always public.  Normalise Decimal values (for
    # example Lighter observed collateral) before any JSON writer is reached.
    json_payload = _remove_private_key_fields(
        _serialise_artifact_value(json_payload)
    )

    # Resolve the executor id the same way the runtime commands do (EXECUTOR_ID
    # env, falling back to the strategy filename) so the artifact filename matches
    # what start / perform-test-trade look for.
    if executor_id is None:
        if strategy_file is None and not os.environ.get("EXECUTOR_ID"):
            logger.info("Skipping state-sibling deployment artifact because EXECUTOR_ID is not set")
            return
        executor_id = prepare_executor_id(os.environ.get("EXECUTOR_ID"), strategy_file)
    # Derive the artifact path through the same helper the readers use, so writer
    # and readers share a single source of truth and can never drift apart. It
    # honours an explicit STATE_FILE location (artifact lands next to the state
    # file, and tests don't pollute the repo's state/ dir) and otherwise defaults
    # to the state/ convention used by all CLI commands.
    path = resolve_deployment_file(executor_id, state_file or os.environ.get("STATE_FILE"))
    path.parent.mkdir(parents=True, exist_ok=True)
    # Multichain deploy already returns the canonical schema.  Normalise the
    # older flat single-chain report at this writer boundary so readers support
    # one deployment-file format only.
    if "deployments" not in json_payload:
        assert primary_chain_id is not None, "Single-chain deployment artifact requires its chain id"
        vault_address = json_payload.get("Vault")
        module_address = json_payload.get("Trading strategy module")
        if not vault_address or not module_address:
            raise RuntimeError("Single-chain Lagoon deployment report did not contain vault/module addresses")
        json_payload = {
            "multichain": False,
            "deployments": {
                primary_chain_id.get_slug(): {
                    "vault_address": vault_address,
                    "module_address": module_address,
                    "is_satellite": False,
                },
            },
            "deployment_record": json_payload,
        }
    _write_json_file(path, json_payload, indent=2)
    logger.info("Wrote deployment artifact for runtime satellite discovery to %s", os.path.abspath(path))


def _get_deployment_mode_label(*, guard_only: bool) -> str:
    """Human-readable label for persisted deployment records."""
    return "guard redeploy" if guard_only else "fresh deployment"


def _serialise_simple_dataclass(value: Any) -> dict[str, Any]:
    """Serialise a dataclass containing only scalar-ish fields."""
    assert is_dataclass(value), f"Expected dataclass, got {type(value)}"
    return {
        field.name: _serialise_artifact_value(getattr(value, field.name))
        for field in fields(value)
    }


def _serialise_contract_address(contract: Any) -> str | None:
    if contract is None:
        return None
    return getattr(contract, "address", None)


def _serialise_erc_4626_vaults(vaults: list[Any] | None) -> list[dict[str, Any]]:
    if not vaults:
        return []

    return [
        {
            "address": getattr(vault, "vault_address", getattr(vault, "address", None)),
            "name": getattr(vault, "name", None),
            "symbol": getattr(vault, "symbol", None),
        }
        for vault in vaults
    ]


def _serialise_whitelist_entries(entries: tuple[Any, ...] | list[Any]) -> list[dict[str, Any]]:
    return [
        {
            "kind": entry.kind,
            "name": entry.name,
            "address": entry.address,
        }
        for entry in entries
    ]


def _serialise_lagoon_config(config: Any) -> dict[str, Any]:
    """Capture all LagoonConfig fields in a JSON-safe form."""
    return {
        "parameters": _serialise_simple_dataclass(config.parameters),
        "safe_owners": [str(owner) for owner in config.safe_owners],
        "safe_threshold": config.safe_threshold,
        "asset_manager": str(config.asset_manager) if config.asset_manager else None,
        "asset_managers": [str(manager) for manager in config.asset_managers or []],
        "uniswap_v2": {
            "factory": _serialise_contract_address(config.uniswap_v2.factory),
            "router": _serialise_contract_address(config.uniswap_v2.router),
            "weth": _serialise_contract_address(config.uniswap_v2.weth),
            "init_code_hash": config.uniswap_v2.init_code_hash,
        } if config.uniswap_v2 else None,
        "uniswap_v3": {
            "factory": _serialise_contract_address(config.uniswap_v3.factory),
            "router": _serialise_contract_address(config.uniswap_v3.swap_router),
            "position_manager": _serialise_contract_address(config.uniswap_v3.position_manager),
            "quoter": _serialise_contract_address(config.uniswap_v3.quoter),
            "weth": _serialise_contract_address(config.uniswap_v3.weth),
            "quoter_v2": config.uniswap_v3.quoter_v2,
            "router_v2": config.uniswap_v3.router_v2,
        } if config.uniswap_v3 else None,
        "aave_v3": {
            "pool": _serialise_contract_address(config.aave_v3.pool),
            "data_provider": _serialise_contract_address(config.aave_v3.data_provider),
            "oracle": _serialise_contract_address(config.aave_v3.oracle),
            "ausdc": getattr(config.aave_v3.ausdc, "address", None),
        } if config.aave_v3 else None,
        "cowswap": config.cowswap,
        "velora": config.velora,
        "gmx_deployment": _serialise_simple_dataclass(config.gmx_deployment) if config.gmx_deployment else None,
        "lighter_deployment": {
            "zk_lighter": str(config.lighter_deployment.zk_lighter),
            "usdc": str(config.lighter_deployment.usdc),
        } if getattr(config, "lighter_deployment", None) else None,
        "generate_lighter_api_key": getattr(config, "generate_lighter_api_key", False),
        "lighter_api_key_index": getattr(config, "lighter_api_key_index", MIN_API_KEY_INDEX),
        "cctp_deployment": _serialise_simple_dataclass(config.cctp_deployment) if config.cctp_deployment else None,
        "any_asset": config.any_asset,
        "any_hypercore_vault": config.any_hypercore_vault,
        "max_settlement_amount": str(config.max_settlement_amount) if config.max_settlement_amount is not None else None,
        "settlement_window": config.settlement_window if config.max_settlement_amount is not None else None,
        "etherscan_api_key": "<redacted>" if config.etherscan_api_key else None,
        "verifier": config.verifier,
        "verifier_url": config.verifier_url,
        "use_forge": config.use_forge,
        "between_contracts_delay_seconds": config.between_contracts_delay_seconds,
        "group_generic_vaults": config.group_generic_vaults,
        "link_erc4626_lib": config.link_erc4626_lib,
        "erc_4626_vaults": _serialise_erc_4626_vaults(config.erc_4626_vaults),
        "guard_only": config.guard_only,
        "existing_vault_address": config.existing_vault_address,
        "existing_safe_address": config.existing_safe_address,
        "vault_abi": config.vault_abi,
        "factory_contract": config.factory_contract,
        "from_the_scratch": config.from_the_scratch,
        "hypercore_vaults": [str(vault) for vault in config.hypercore_vaults or []],
        "assets": [str(asset) for asset in config.assets or []],
        "safe_salt_nonce": config.safe_salt_nonce,
        "safe_proxy_factory_address": config.safe_proxy_factory_address,
        "forge_cache_dir": str(config.forge_cache_dir) if config.forge_cache_dir else None,
        "deploy_retries": config.deploy_retries,
        "satellite_chain": config.satellite_chain,
    }


def _serialise_artifact_value(value: Any) -> Any:
    """Best-effort conversion for JSON deployment records."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (list, tuple)):
        return [_serialise_artifact_value(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _serialise_artifact_value(item) for key, item in value.items()}
    if is_dataclass(value):
        return _serialise_simple_dataclass(value)
    if hasattr(value, "address"):
        return value.address
    return str(value)


def _remove_private_key_fields(value: Any) -> Any:
    """Defensively remove credential fields from a public artifact tree."""
    secret_field_names = {
        "private_key",
        "privatekey",
        "api_key",
        "apikey",
        "secret",
        "secret_key",
        "secretkey",
    }
    if isinstance(value, dict):
        def is_secret_field(key: Any) -> bool:
            if not isinstance(key, str):
                return False
            normalised_key = key.lower().replace("-", "_").replace(" ", "_")
            if normalised_key == "generate_lighter_api_key":
                return False
            return (
                normalised_key in secret_field_names
                or normalised_key == "private"
                or ("private" in normalised_key and "key" in normalised_key)
                or (
                    "api_key" in normalised_key
                    and not normalised_key.endswith("_index")
                )
                or normalised_key.startswith("secret")
            )

        return {
            key: _remove_private_key_fields(item)
            for key, item in value.items()
            if not is_secret_field(key)
        }
    if isinstance(value, list):
        return [_remove_private_key_fields(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_remove_private_key_fields(item) for item in value)
    return value


def _redact_private_keys_from_text(text: str, payload: Any) -> str:
    """Replace private-key values found in a secret-bearing payload."""
    if isinstance(payload, dict):
        for key, value in payload.items():
            if isinstance(key, str) and key.lower().replace("-", "_") in {
                "private_key",
                "privatekey",
            } and value:
                text = text.replace(str(value), "<redacted>")
            else:
                text = _redact_private_keys_from_text(text, value)
    elif isinstance(payload, (list, tuple)):
        for item in payload:
            text = _redact_private_keys_from_text(text, item)
    return text


def _redact_private_key_from_text(text: str, deploy_info: Any) -> str:
    """Guard human output if a custom upstream formatter ever includes a key."""
    setup = getattr(deploy_info, "lighter_account_setup", None)
    private_key = _get_lighter_private_key(setup)
    if private_key:
        return text.replace(str(private_key), "<redacted>")
    return text


def _get_lighter_private_key(setup: Any) -> str | None:
    """Read generated key material for an internal presence check only."""
    if isinstance(setup, dict):
        return setup.get("private_key")
    return getattr(setup, "private_key", None)


def _get_public_lighter_metadata(deploy_info: Any) -> dict[str, Any] | None:
    """Extract approved public Lighter metadata from an upstream deployment."""
    serialised = getattr(deploy_info, "as_json_friendly_dict", None)
    if serialised is None:
        return None
    metadata = serialised(include_secrets=False).get("lighter_account_setup")
    if not metadata:
        return None
    if not isinstance(metadata, dict):
        raise TypeError(f"Expected Lighter metadata dictionary, got {type(metadata)}")
    return get_public_lighter_metadata(_serialise_artifact_value(metadata))


def _format_lighter_metadata_text(metadata: dict[str, Any] | None) -> str:
    """Format redacted Lighter setup metadata for the text record."""
    if not metadata:
        return ""
    lines = ["Lighter account setup"]
    for key, label in LIGHTER_PUBLIC_METADATA_LABELS.items():
        if key in metadata:
            lines.append(f"{label}: {metadata[key]}")
    lines.extend(format_lighter_sub_account_lines(metadata, indent=""))
    return "\n".join(lines) + "\n"


def _build_single_chain_artifact_payload(
    deploy_info: Any,
    *,
    include_secrets: bool,
) -> dict[str, Any]:
    """Build the legacy summary payload plus explicit Lighter setup metadata."""
    payload = _serialise_artifact_value(deploy_info.get_deployment_data())
    if not include_secrets:
        payload = _remove_private_key_fields(payload)
    if not isinstance(payload, dict):
        raise TypeError("Lagoon deployment summary must serialise to a dictionary")
    serialiser = getattr(deploy_info, "as_json_friendly_dict", None)
    if serialiser is None:
        return payload
    serialised = serialiser(include_secrets=include_secrets)
    lighter_setup = serialised.get("lighter_account_setup")
    if lighter_setup is not None:
        if not include_secrets:
            if not isinstance(lighter_setup, dict):
                raise TypeError(
                    f"Expected Lighter metadata dictionary, got {type(lighter_setup)}"
                )
            lighter_setup = get_public_lighter_metadata(lighter_setup)
        payload["lighter_account_setup"] = _serialise_artifact_value(lighter_setup)
        if not include_secrets:
            payload = _remove_private_key_fields(payload)
    return payload


def _format_multichain_text_section(title: str, values: dict[str, Any], indent: str = "  ") -> list[str]:
    lines = [title]
    for key, value in values.items():
        pretty_key = key.replace("_", " ").replace("-", " ").capitalize()
        if isinstance(value, dict):
            lines.append(f"{indent}{pretty_key}:")
            for child_key, child_value in value.items():
                child_pretty_key = child_key.replace("_", " ").replace("-", " ").capitalize()
                lines.append(f"{indent}  {child_pretty_key}: {child_value}")
        elif isinstance(value, list):
            if not value:
                lines.append(f"{indent}{pretty_key}: []")
            elif all(isinstance(item, dict) for item in value):
                lines.append(f"{indent}{pretty_key}:")
                for idx, item in enumerate(value, start=1):
                    lines.append(f"{indent}  - #{idx}")
                    for child_key, child_value in item.items():
                        child_pretty_key = child_key.replace("_", " ").replace("-", " ").capitalize()
                        lines.append(f"{indent}    {child_pretty_key}: {child_value}")
            else:
                lines.append(f"{indent}{pretty_key}: {', '.join(str(item) for item in value)}")
        else:
            lines.append(f"{indent}{pretty_key}: {value}")
    lines.append("")
    return lines


def _build_multichain_artifact_payload(
    result,
    safe_salt_nonce: int | None,
    chain_configs: dict[str, Any],
    guard_report: str,
    safe_proposals: dict[str, dict[str, Any]] | None = None,
) -> tuple[str, dict[str, Any]]:
    """Build the human-readable and JSON deployment payloads for multichain deploys."""
    guard_only = all(config.guard_only for config in chain_configs.values())
    deployment_mode = _get_deployment_mode_label(guard_only=guard_only)
    deployment_data = {
        "multichain": True,
        "deployment_mode": deployment_mode,
        "safe_salt_nonce": safe_salt_nonce,
        "deployments": {},
        "guard_report": guard_report,
    }
    lines: list[str] = [
        "Multichain Lagoon deployment",
        f"Deployment mode: {deployment_mode}",
        f"Shared Safe: {result.safe_address}",
        "",
    ]
    if safe_salt_nonce is not None:
        lines.insert(1, f"Safe salt nonce: {safe_salt_nonce}")
    for slug, dep in result.deployments.items():
        deployment_fields = _remove_private_key_fields(
            _serialise_artifact_value(dep.get_deployment_data())
        )
        # A satellite can own the Lighter account when an Arbitrum hub trades
        # Lighter pools; export its public account metadata like the hub's.
        public_lighter_metadata = _get_public_lighter_metadata(dep)
        config_snapshot = _serialise_lagoon_config(chain_configs[slug])
        whitelist_entries = _serialise_whitelist_entries(dep.whitelisted_items)
        guard_migration = None
        if chain_configs[slug].guard_only:
            guard_migration = _build_guard_migration_instructions(
                dep,
            )
            if safe_proposals is not None:
                guard_migration["safe_proposal"] = safe_proposals.get(slug, {"status": "pending"})
        deployment_data["deployments"][slug] = {
            "vault_address": dep.vault.address if hasattr(dep.vault, "address") else None,
            "safe_address": dep.safe_address,
            "module_address": dep.trading_strategy_module.address if dep.trading_strategy_module else None,
            "asset_manager": dep.asset_manager,
            "asset_managers": list(dep.asset_managers),
            "valuation_manager": dep.valuation_manager,
            "is_satellite": dep.is_satellite,
            "deployment_mode": _get_deployment_mode_label(guard_only=chain_configs[slug].guard_only),
            "deployment_data": deployment_fields,
            "lighter_account_setup": public_lighter_metadata,
            "whitelisted_items": whitelist_entries,
            "config": config_snapshot,
            "guard_migration": guard_migration,
        }
        lines.append(f"Chain: {slug}")
        lines.append(f"  Deployment mode: {_get_deployment_mode_label(guard_only=chain_configs[slug].guard_only)}")
        lines.append("")
        lines.extend(_format_multichain_text_section("  Deployment", deployment_fields, indent="    "))
        if public_lighter_metadata:
            lines.extend(_format_multichain_text_section("  Lighter account", public_lighter_metadata, indent="    "))
        lines.extend(_format_multichain_text_section("  Lagoon config", config_snapshot, indent="    "))
        lines.extend(_format_multichain_text_section("  Guard whitelist", {"entries": whitelist_entries}, indent="    "))
        if guard_migration:
            lines.append("  Guard migration instructions")
            lines.append(f"    Old guard address: {guard_migration['old_guard_address']}")
            lines.append(f"    New guard address: {guard_migration['new_guard_address']}")
            lines.append(f"    Safe address: {guard_migration['safe_address']}")
            lines.append(f"    Vault address: {guard_migration['vault_address']}")
            lines.append(f"    Enabled Safe modules at deployment: {guard_migration['enabled_modules_at_deployment']}")
            lines.append("    Ordered Safe migration calls:")
            for tx in guard_migration["proposed_safe_transactions"]:
                lines.append(f"    {tx['step']}. {tx['call']}")
            if "safe_proposal" in guard_migration:
                proposal = guard_migration["safe_proposal"]
                lines.append(f"    Safe proposal status: {proposal['status']}")
                if proposal.get("url"):
                    lines.append(f"    Safe transaction: {proposal['url']}")
            lines.append("    Safe ABI needed:")
            lines.extend(f"    {line}" for line in guard_migration["safe_abi"].strip().splitlines())
            lines.append("")

    lines.append("Guard report")
    lines.append(guard_report)
    return "\n".join(lines), deployment_data


def _build_guard_migration_instructions(deploy_info) -> dict[str, Any]:
    """Build manual Safe migration instructions for guard-only redeploys."""
    mods = deploy_info.safe.retrieve_modules()
    assert len(mods) == 1, f"Expected only one module enabled, got: {mods}"

    old_guard_address = deploy_info.old_trading_strategy_module.address if deploy_info.old_trading_strategy_module else mods[0]
    assert old_guard_address.lower() == mods[0].lower(), f"Expected old guard {old_guard_address}, but Safe has {mods[0]}"
    safe_address = deploy_info.safe.address

    transactions = [
        {
            "step": 1,
            "target": safe_address,
            "function": "disableModule",
            "args": [ONE_ADDRESS_STR, old_guard_address],
            "call": f"{safe_address}.disableModule({ONE_ADDRESS_STR}, {old_guard_address})",
        },
        {
            "step": 2,
            "target": safe_address,
            "function": "enableModule",
            "args": [deploy_info.trading_strategy_module.address],
            "call": f"{safe_address}.enableModule({deploy_info.trading_strategy_module.address})",
        },
    ]

    return {
        "old_guard_address": old_guard_address,
        "new_guard_address": deploy_info.trading_strategy_module.address,
        "safe_address": safe_address,
        "vault_address": getattr(deploy_info.vault, "address", None),
        "enabled_modules_at_deployment": list(mods),
        "proposed_safe_transactions": transactions,
        "safe_abi": SAFE_ABI_STR,
    }


def _format_guard_migration_instructions(instructions: dict[str, Any]) -> str:
    """Format manual Safe migration instructions for persisted artefacts."""
    lines = [
        "Guard migration instructions",
        f"  Old guard address: {instructions['old_guard_address']}",
        f"  New guard address: {instructions['new_guard_address']}",
        f"  Safe address: {instructions['safe_address']}",
        f"  Vault address: {instructions['vault_address']}",
        f"  Enabled Safe modules at deployment: {instructions['enabled_modules_at_deployment']}",
        "  Ordered Safe migration calls:",
    ]

    for tx in instructions["proposed_safe_transactions"]:
        lines.append(f"  {tx['step']}. {tx['call']}")

    if "safe_proposal" in instructions:
        proposal = instructions["safe_proposal"]
        lines.append(f"  Safe proposal status: {proposal['status']}")
        if proposal.get("url"):
            lines.append(f"  Safe transaction: {proposal['url']}")

    lines.append("  Safe ABI needed:")
    lines.append(instructions["safe_abi"])
    return "\n".join(lines)


def _augment_guard_only_artifacts(
    deploy_info,
    *,
    text_payload: str,
    json_payload: dict[str, Any],
    safe_proposal: dict[str, Any] | None = None,
) -> tuple[str, dict[str, Any]]:
    """Attach Safe migration instructions to guard-only deploy artefacts."""
    instructions = _build_guard_migration_instructions(deploy_info)
    if safe_proposal is not None:
        instructions["safe_proposal"] = safe_proposal
    augmented_json = dict(json_payload)
    augmented_json["Guard migration"] = instructions
    augmented_text = text_payload.rstrip() + "\n\n" + _format_guard_migration_instructions(instructions) + "\n"
    return augmented_text, augmented_json


def _annotate_single_chain_artifacts(*, text_payload: str, json_payload: dict[str, Any], guard_only: bool) -> tuple[str, dict[str, Any]]:
    """Attach deployment mode information to single-chain artefacts."""
    deployment_mode = _get_deployment_mode_label(guard_only=guard_only)
    annotated_json = dict(json_payload)
    annotated_json["Deployment mode"] = deployment_mode
    annotated_text = f"Deployment mode: {deployment_mode}\n\n{text_payload.lstrip()}"
    return annotated_text, annotated_json


def _log_guard_only_details(deploy_info, logger) -> None:
    """Log manual guard replacement steps for guard-only mode."""
    instructions = _build_guard_migration_instructions(deploy_info)
    logger.info("New guard deployed: %s", instructions["new_guard_address"])
    logger.info("Old guard address: %s", instructions["old_guard_address"])
    logger.info("Safe address: %s", instructions["safe_address"])
    logger.info("Vault address: %s", instructions["vault_address"])
    logger.info("Enabled Safe modules at deployment: %s", instructions["enabled_modules_at_deployment"])
    logger.info("Ordered Safe migration calls:")
    for tx in instructions["proposed_safe_transactions"]:
        logger.info("%d. %s", tx["step"], tx["call"])
    logger.info("Safe ABI needed: %s", instructions["safe_abi"])


def _confirm_deployment(
    *,
    simulate: bool,
    unit_testing: bool,
    verifier: str,
    etherscan_api_key: str | None,
    verifier_url: str | None,
    label: str = "vault",
    lighter_api_key_generation: bool = False,
    lighter_private_json_path: Path | None = None,
) -> None:
    """Handle production deployment confirmation and verifier requirements."""
    if simulate or unit_testing:
        return

    if verifier == "etherscan" and not etherscan_api_key:
        raise RuntimeError("Etherscan API key needed for production deployments with etherscan verifier")
    if verifier == "blockscout" and not verifier_url:
        raise RuntimeError("Verifier URL needed for production deployments with blockscout verifier")

    if lighter_api_key_generation:
        action = f"Deploy {label}" if label != "vault" else "Deploy vault"
        prompt = (
            f"{action}? This will create a Lighter account and API key; "
            f"the private key will be saved to {lighter_private_json_path} [y/n]? "
        )
    else:
        prompt = f"Deploy {label}? [y/n] " if label != "vault" else "Ok [y/n]? "
    confirm = input(prompt)
    if not confirm.lower().startswith("y"):
        print("Aborted")
        sys.exit(1)


@app.command()
@shared_options.with_json_rpc_options(include_chain_name=True)
def lagoon_deploy_vault(
    log_level: str = shared_options.log_level,
    rpc_kwargs: dict | None = None,
    private_key: str = shared_options.private_key,

    # Vault options
    vault_record_file: Path = Option(..., envvar="VAULT_RECORD_FILE", help="Store vault data in this TXT file, paired with a JSON file."),
    fund_name: str | None = Option(None, envvar="FUND_NAME", help="On-chain name for the fund shares"),
    fund_symbol: str | None = Option(None, envvar="FUND_SYMBOL", help="On-chain token symbol for the fund shares"),
    denomination_asset: str | None = Option(None, envvar="DENOMINATION_ASSET", help="Stablecoin asset used for vault denomination"),
    multisig_owners: list[str] | None = Option(None, callback=parse_comma_separated_list, envvar="MULTISIG_OWNERS", help="The list of acconts that are set to the cosigners of the Safe. The multisig threshold is number of cosigners - 1."),
    # terms_of_service_address: str | None = Option(None, envvar="TERMS_OF_SERVICE_ADDRESS", help="The address of the terms of service smart contract"),
    whitelisted_assets: str | None = Option(None, envvar="WHITELISTED_ASSETS", help="Space separarted list of ERC-20 addresses this vault can trade. Denomination asset does not need to be whitelisted separately."),
    any_asset: bool = Option(False, envvar="ANY_ASSET", help="Allow trading of any ERC-20 on Uniswap (unsecure)."),
    whitelist_known_hyperliquid_vaults: bool = Option(False, envvar="WHITELIST_KNOWN_HYPERLIQUID_VAULTS", help="Whitelist all Hyperliquid native vaults in the strategy universe. Requires --strategy-file; cannot be combined with --any-asset."),
    lagoon_max_settlement_amount: str | None = Option(
        None,
        envvar="LAGOON_MAX_SETTLEMENT_AMOUNT",
        help="Maximum cumulative gross underlying-token amount an asset manager may settle in one fixed Lagoon settlement window.",
    ),
    lagoon_settlement_window: int = Option(
        DEFAULT_LAGOON_SETTLEMENT_WINDOW,
        envvar="LAGOON_SETTLEMENT_WINDOW",
        help="Fixed duration in seconds for the cumulative gross automated Lagoon settlement budget. Requires --lagoon-max-settlement-amount. Default: 86400.",
    ),

    unit_testing: bool = shared_options.unit_testing,
    # production: bool = Option(False, envvar="PRODUCTION", help="Set production metadata flag true for the deployment."),
    simulate: bool = Option(False, envvar="SIMULATE", help="Simulate deployment using Anvil mainnet work, when doing manual deployment testing."),
    simulate_timeout: float = Option(90.0, envvar="SIMULATE_TIMEOUT", help="HTTP read timeout in seconds for the simulated Anvil RPC connection. Increase for slow forks."),
    rpc_proxy_verbose: bool = Option(False, envvar="RPC_PROXY_VERBOSE", help="Log all RPC proxy requests and responses at INFO level for debugging upstream provider issues."),
    anvil_verbose: bool = Option(False, envvar="ANVIL_VERBOSE", help="Run the Anvil subprocess in verbose mode."),
    anvil_inherit_stdio: bool = Option(False, envvar="ANVIL_INHERIT_STDIO", help="Let Anvil write directly to the container stdout/stderr so its logs appear live in Docker logs."),
    anvil_warm_up_block: bool = Option(False, envvar="ANVIL_WARM_UP_BLOCK", help="Warm up the pinned fork block with one eth_getBlockByNumber(..., true) call immediately after Anvil starts."),
    etherscan_api_key: str | None = Option(None, envvar="ETHERSCAN_API_KEY", help="Etherscan API key needed to verify contracts on a production deployment."),
    verifier: str = Option("etherscan", envvar="VERIFIER", help="Contract verifier to use: etherscan, blockscout, sourcify, oklink. Default: etherscan."),
    verifier_url: str | None = Option(None, envvar="VERIFIER_URL", help="Verifier API URL for Blockscout or custom verifiers (e.g., https://explorer.derive.xyz/api). Required when verifier=blockscout."),
    asset_manager_address: list[str] | None = Option(None, callback=parse_comma_separated_list, envvar="ASSET_MANAGER", help="Ordered comma-separated list of vault asset manager addresses. If not provided, uses the deployer address (derived from PRIVATE_KEY). The first address becomes the Lagoon valuation manager; later addresses get guard sender permissions only."),
    one_delta: bool = Option(False, envvar="ONE_DELTA", help="Whitelist 1delta interaction with GuardV0 smart contract."),
    aave: bool = Option(False, envvar="AAVE", help="Whitelist Aave aUSDC deposits"),
    uniswap_v2: bool = Option(False, envvar="UNISWAP_V2", help="Whitelist Uniswap v2"),
    uniswap_v3: bool = Option(False, envvar="UNISWAP_V3", help="Whitelist Uniswap v3"),
    cowswap: bool = Option(False, envvar="COWSWAP", help="Whitelist CoW Swap"),
    group_generic_vaults: bool = Option(False, "--group-generic-vaults", help="Register generic ERC-4626 vaults using the fixed v7 guard policy. Chains with no external vaults omit ERC4626Lib and need a new guard to add vaults later."),
    erc_4626_vaults: str | None = Option(None, envvar="ERC_4626_VAULTS", help="Whitelist ERC-4626 vaults, a comma separated list of addresses"),
    verbose: bool = Option(False, envvar="VERBOSE", help="Extra verbosity with deploy commands"),
    performance_fee: int = Option(DEFAULT_PERFORMANCE_RATE, envvar="PERFORMANCE_FEE", help="Performance fee in BPS"),
    management_fee: int = Option(DEFAULT_MANAGEMENT_RATE, envvar="MANAGEMENT_FEE", help="Management fee in BPS"),
    guard_only: bool = Option(False, envvar="GUARD_ONLY", help="Deploy a replacement guard and submit its Safe migration for owner execution."),
    retry_guard_proposal: bool = Option(False, "--retry-guard-proposal", help="Retry pending Safe proposals from --vault-record-file without deploying another guard; use --chain-name for one chain."),
    manual_safe_migration: bool = Option(False, "--manual-safe-migration", help="Deploy a replacement guard with manual Safe migration instructions and no hosted proposal."),
    existing_vault_address: str | None = Option(None, envvar="EXISTING_VAULT_ADDRESS", help="When deploying a guard only, get the existing vault address."),
    existing_safe_address: str | None = Option(None, envvar="EXISTING_SAFE_ADDRESS", help="When deploying a guard only, get the existing safe address."),
    safe_transaction_service_api_key: str | None = Option(None, envvar="SAFE_TRANSACTION_SERVICE_API_KEY", help="Optional Safe Transaction Service API key for reliable guard proposal submission."),
    vault_adapter_address: str = shared_options.vault_adapter_address,
    cache_path: Path | None = shared_options.cache_path,
    strategy_file: Path | None = Option(None, envvar="STRATEGY_FILE", help="Strategy module for multichain deployment. When provided, uses translate_trading_universe_to_lagoon_config() to generate per-chain configs."),
    safe_salt_nonce: int | None = Option(None, envvar="SAFE_SALT_NONCE", help="CREATE2 salt nonce for deterministic Safe address across chains. Random if not given."),
    generate_lighter_api_key: bool = Option(False, envvar="GENERATE_LIGHTER_API_KEY", help="Activate the Safe-owned Lighter account and register a trading API key."),
    lighter_api_key_index: int = Option(MIN_API_KEY_INDEX, envvar="LIGHTER_API_KEY_INDEX", help="Lighter API-key slot to register during a fresh Ethereum deployment."),
    lighter_sub_account_api_key_index: int = Option(MIN_API_KEY_INDEX, envvar="LIGHTER_SUB_ACCOUNT_API_KEY_INDEX", help="API-key slot registered on each Lighter sub-account."),
    lighter_key_backup_dir: Path | None = Option(None, envvar="LIGHTER_KEY_BACKUP_DIR", help="Save each generated Lighter API key to a mode-0600 file in this directory before it is registered, and delete the files once the deployment records are written. Keeps the keys if the deployment fails."),
    trading_strategy_api_key: str | None = shared_options.trading_strategy_api_key,
    hypersync_api_key: str | None = shared_options.hypersync_api_key,
    chain_name: str | None = shared_options.chain_name,
):
    """Deploy a Lagoon vault or modify the vault deployment.

    Deploys a new Lagoon vault, Safe and TradingStrategyModuleV0 guard for automated trading.

    When --strategy-file is provided, performs a multichain deployment using the
    strategy's trading universe to determine per-chain configurations (CCTP bridging,
    Uniswap v3 whitelisting, etc.).

    TODO: Heavily under development.
    """

    assert private_key, "PRIVATE_KEY not set"
    logger = setup_logging(log_level)

    if retry_guard_proposal:
        if simulate:
            raise ValueError("--retry-guard-proposal cannot be combined with --simulate")
        if manual_safe_migration:
            raise ValueError("--retry-guard-proposal cannot be combined with --manual-safe-migration")
        web3config = create_web3_config(**rpc_kwargs, mev_endpoint_disabled=True)
        try:
            if not web3config.has_any_connection():
                raise ValueError("Pass a JSON-RPC connection for the guard migration chain")
            chain_web3 = {chain_id.get_slug(): web3 for chain_id, web3 in web3config.connections.items()}
            results = resubmit_guard_migration(
                vault_record_file,
                chain_web3,
                private_key,
                chain=chain_name,
                safe_api_key=safe_transaction_service_api_key,
            )
            for slug, proposal in results.items():
                logger.info("%s: Safe proposal %s; owner execution is still required: %s", slug, proposal["safe_tx_hash"], proposal["url"])
        finally:
            web3config.close()
        return

    # A fork cannot make the new Lighter account visible to its public API.
    # Reject this before create_web3_config() can launch a managed Anvil.
    if generate_lighter_api_key and simulate:
        raise ValueError("Lighter API-key generation cannot be used with --simulate")
    if generate_lighter_api_key and guard_only:
        raise ValueError("Lighter API-key generation cannot be combined with --guard-only")
    if lighter_key_backup_dir is not None and not generate_lighter_api_key:
        raise ValueError("--lighter-key-backup-dir needs --generate-lighter-api-key")
    lighter_key_backup = LighterKeyBackup(lighter_key_backup_dir) if lighter_key_backup_dir is not None else None
    if manual_safe_migration and not guard_only:
        raise ValueError("--manual-safe-migration requires --guard-only")

    private_json_path = _validate_private_record_path(vault_record_file) if generate_lighter_api_key else None
    # The slot option is deliberately inert for ordinary Lagoon deployments.
    # Normalising it here prevents an unrelated environment value from being
    # forwarded into the upstream deployment API when activation is disabled.
    effective_lighter_api_key_index = (
        lighter_api_key_index if generate_lighter_api_key else MIN_API_KEY_INDEX
    )

    # Prepare cache for token metadata storage
    # Use a fixed executor ID for this deployment command
    executor_id = "lagoon-deploy"
    cache_path = prepare_cache(executor_id, cache_path, unit_testing=unit_testing)
    token_cache = prepare_token_cache(cache_path, unit_testing=unit_testing)

    web3config = create_web3_config(
        **rpc_kwargs,
        simulate=simulate,
        mev_endpoint_disabled=True,
        simulate_http_timeout=(3.0, simulate_timeout) if simulate else None,
        rpc_proxy_verbose=rpc_proxy_verbose,
        anvil_verbose=anvil_verbose,
        anvil_inherit_stdio=anvil_inherit_stdio,
        anvil_warm_up_block=anvil_warm_up_block,
    )

    if not web3config.has_any_connection():
        raise RuntimeError("Vault deploy requires that you pass JSON-RPC connection to one of the networks")

    wallet_sync_web3 = next(iter(web3config.connections.values()))
    hot_wallet = create_hot_wallet(wallet_sync_web3, private_key)
    raw_asset_manager_env = os.environ.get("ASSET_MANAGER")
    if raw_asset_manager_env:
        logger.info("Raw ASSET_MANAGER env value: %s", raw_asset_manager_env)
    else:
        logger.info("Raw ASSET_MANAGER env value not provided; defaulting to deployer hot wallet")
    asset_managers = _resolve_asset_managers(asset_manager_address, hot_wallet)
    logger.info(
        "Resolved %d asset manager(s): %s",
        len(asset_managers),
        ", ".join(asset_managers),
    )
    max_settlement_amount = None
    if lagoon_max_settlement_amount is not None:
        try:
            max_settlement_amount = Decimal(lagoon_max_settlement_amount)
        except InvalidOperation as error:
            raise ValueError(f"Invalid --lagoon-max-settlement-amount: {lagoon_max_settlement_amount}") from error
        if not max_settlement_amount.is_finite():
            raise ValueError("--lagoon-max-settlement-amount must be finite")
        if max_settlement_amount < 0:
            raise ValueError("--lagoon-max-settlement-amount cannot be negative")
    assert not (strategy_file and denomination_asset), \
        "Cannot use both --strategy-file and --denomination-asset. " \
        "When --strategy-file is provided, the reserve asset is read from the strategy's create_trading_universe(). " \
        "Remove --denomination-asset to use the strategy-file deployment path."
    assert not whitelist_known_hyperliquid_vaults or strategy_file, "--whitelist-known-hyperliquid-vaults requires --strategy-file to construct the vault universe."
    assert not (whitelist_known_hyperliquid_vaults and any_asset), "--whitelist-known-hyperliquid-vaults cannot be combined with --any-asset."
    assert max_settlement_amount is not None or lagoon_settlement_window == DEFAULT_LAGOON_SETTLEMENT_WINDOW, (
        "--lagoon-settlement-window requires --lagoon-max-settlement-amount."
    )

    # Strategy-file deployment path: use strategy file to generate per-chain configs
    # via translate_trading_universe_to_lagoon_config(). Handles both multichain
    # and single-chain strategies — protocol detection (GMX, CCTP, Uniswap v3, etc.)
    # is always driven by the strategy's trading universe.
    if strategy_file:
        _deploy_multichain(
            web3config=web3config,
            hot_wallet=hot_wallet,
            asset_managers=asset_managers,
            strategy_file=strategy_file,
            safe_salt_nonce=safe_salt_nonce,
            fund_name=fund_name,
            fund_symbol=fund_symbol,
            multisig_owners=multisig_owners,
            vault_record_file=vault_record_file,
            simulate=simulate,
            unit_testing=unit_testing,
            logger=logger,
            any_asset=any_asset,
            group_generic_vaults=group_generic_vaults,
            whitelist_known_hyperliquid_vaults=whitelist_known_hyperliquid_vaults,
            max_settlement_amount=max_settlement_amount,
            settlement_window=lagoon_settlement_window,
            trading_strategy_api_key=trading_strategy_api_key,
            hypersync_api_key=hypersync_api_key,
            etherscan_api_key=etherscan_api_key,
            verifier=verifier,
            verifier_url=verifier_url,
            guard_only=guard_only,
            manual_safe_migration=manual_safe_migration,
            existing_vault_address=existing_vault_address,
            existing_safe_address=existing_safe_address,
            performance_fee=performance_fee,
            management_fee=management_fee,
            token_cache=token_cache,
            generate_lighter_api_key=generate_lighter_api_key,
            lighter_api_key_index=effective_lighter_api_key_index,
            lighter_sub_account_api_key_index=lighter_sub_account_api_key_index,
            lighter_key_backup=lighter_key_backup,
            private_json_path=private_json_path,
            private_key=private_key,
            expected_old_guard_address=vault_adapter_address,
            safe_api_key=safe_transaction_service_api_key,
        )
        web3config.close()
        logger.info("All ok.")
        return

    # Single-chain deployment path (original flow)
    web3config.choose_single_chain()

    web3 = web3config.get_default()
    chain_id = ChainId(web3.eth.chain_id)

    logger.info("Connected to chain %s", chain_id.name)

    hot_wallet.sync_nonce(web3)
    web3.middleware_onion.add(construct_sign_and_send_raw_middleware(hot_wallet.account))

    assert not whitelisted_assets, "whitelisted_assets: Not implemented"
    whitelisted_asset_details = []

    # Check the chain is online
    logger.info(f"  Chain id is {web3.eth.chain_id:,}")
    logger.info(f"  Latest block is {web3.eth.block_number:,}")

    lagoon_chain_config = get_lagoon_chain_config(chain_id)

    if existing_vault_address:
        existing_vault = create_vault_instance(
            web3,
            existing_vault_address,
            {ERC4626Feature.lagoon_like},
            token_cache=token_cache,
        )
        logger.info("Deploying for existing vault %s", existing_vault.name)
        denomination_token = existing_vault.denomination_token
    else:
        denomination_token = fetch_erc20_details(
            web3,
            denomination_asset,
            cache=token_cache,
            chain_id=web3.eth.chain_id,
        )

    lighter_deployer_usdc_balance = (
        _validate_lighter_initial_capital(denomination_token, hot_wallet, web3)
        if generate_lighter_api_key
        else None
    )

    if simulate:
        logger.info("Simulation deployment")
    else:
        logger.info("Ready to deploy")

    chain_slug = chain_id.get_slug()
    multisig_owners, safe_threshold = _resolve_multisig_configuration(
        multisig_owners=multisig_owners,
        hot_wallet=hot_wallet,
        web3=web3,
        guard_only=guard_only,
        existing_safe_address=existing_safe_address,
        logger=logger,
    )
    proposal_context = None
    if guard_only and not simulate and not manual_safe_migration:
        if not existing_safe_address:
            raise ValueError("--guard-only requires --existing-safe-address to propose the Safe migration")
        proposal_context = prepare_guard_proposal(
            web3,
            existing_safe_address,
            private_key,
            expected_old_guard_address=vault_adapter_address,
        )
    log_deployment_preflight_report(
        hot_wallet=hot_wallet,
        chain_web3={chain_slug: web3},
        fund_name=fund_name,
        fund_symbol=fund_symbol,
        asset_managers=asset_managers,
        multisig_owners=multisig_owners,
        performance_fee=performance_fee,
        management_fee=management_fee,
        etherscan_api_key=etherscan_api_key,
        verifier=verifier,
        verifier_url=verifier_url,
        denomination_token=denomination_token,
        any_asset=any_asset,
        whitelisted_asset_details=whitelisted_asset_details,
        uniswap_v2=uniswap_v2,
        uniswap_v3=uniswap_v3,
        one_delta=one_delta,
        aave=aave,
        erc_4626_vaults=erc_4626_vaults,
        lagoon_chain_config=lagoon_chain_config,
        lighter_api_key_generation=generate_lighter_api_key,
        lighter_api_key_index=effective_lighter_api_key_index,
        lighter_deployment_address=LIGHTER_L1_CONTRACT if generate_lighter_api_key else None,
        lighter_usdc_address=LIGHTER_USDC_ETHEREUM if generate_lighter_api_key else None,
        lighter_activation_amount=LIGHTER_MIN_MAINNET_USDC if generate_lighter_api_key else None,
        lighter_expected_safe_reserve=(
            LIGHTER_BOOTSTRAP_SUBSCRIPTION - LIGHTER_MIN_MAINNET_USDC
            if generate_lighter_api_key
            else None
        ),
        lighter_deployer_usdc_balance=lighter_deployer_usdc_balance,
        lighter_private_json_path=private_json_path,
        simulate=simulate,
        logger=logger,
    )

    _confirm_deployment(
        simulate=simulate,
        unit_testing=unit_testing,
        verifier=verifier,
        etherscan_api_key=etherscan_api_key,
        verifier_url=verifier_url,
        lighter_api_key_generation=generate_lighter_api_key,
        lighter_private_json_path=private_json_path,
    )

    # The first asset manager remains the Lagoon valuation manager.
    # Any later asset managers only receive guard sender permissions.
    parameters = LagoonDeploymentParameters(
        underlying=denomination_token.address,
        name=fund_name,
        symbol=fund_symbol,
        performanceRate=performance_fee,
        managementRate=management_fee,

    )

    chain_slug = chain_id.get_slug()

    if uniswap_v2:
        uniswap_v2_deployment = fetch_deployment(
            web3,
            factory_address=UNISWAP_V2_DEPLOYMENTS[chain_slug]["factory"],
            router_address=UNISWAP_V2_DEPLOYMENTS[chain_slug]["router"],
            init_code_hash=UNISWAP_V2_DEPLOYMENTS[chain_slug]["init_code_hash"],
        )
    else:
        uniswap_v2_deployment = None

    if uniswap_v3:
        chain_slug = chain_id.get_slug()
        deployment_data = UNISWAP_V3_DEPLOYMENTS[chain_slug]
        uniswap_v3_deployment= fetch_deployment_uni_v3(
            web3,
            factory_address=deployment_data["factory"],
            router_address=deployment_data["router"],
            position_manager_address=deployment_data["position_manager"],
            quoter_address=deployment_data["quoter"],
            quoter_v2=deployment_data.get("quoter_v2", False),
            router_v2=deployment_data.get("router_v2", False),
        )
    else:
        uniswap_v3_deployment = None

    if aave:
        chain_slug = chain_id.get_slug()
        deployment_data = AAVE_V3_DEPLOYMENTS[chain_slug]
        assert "ausdc" in deployment_data, f"No aUSDC configuration: {AAVE_V3_DEPLOYMENTS}"
        aave_v3_deployment = fetch_aave_deployment(
            web3,
            pool_address=deployment_data["pool"],
            data_provider_address=deployment_data["data_provider"],
            oracle_address=deployment_data["oracle"],
            ausdc_address=deployment_data["ausdc"],
        )
    else:
        aave_v3_deployment = None

    # Scanning ERC-4626 vaults on a startup for token details takes a long time
    # Token cache already prepared at the start of the command
    logger.info("Using token cache at %s", token_cache.filename)

    if erc_4626_vaults:
        erc_4626_vault_addresses = [Web3.to_checksum_address(a.strip()) for a in erc_4626_vaults.split(",")]
        erc_4626_vaults = []
        for addr in erc_4626_vault_addresses:
            logger.info("Resolving ERC-4626 vault at %s", addr)
            vault = cast(ERC4626Vault, create_vault_instance(web3, addr, token_cache=token_cache))
            assert vault.is_valid(), f"Invalid ERC-4626 vault at {addr}"
            logger.info("Preparing vault %s for whitelisting", addr)
            erc_4626_vaults.append(vault)

    # Capture block before deployment so the report can find guard config events
    # (deploy_info.block_number is set AFTER deployment, missing all events)
    pre_deploy_block = web3.eth.block_number

    lighter_deployment = LighterDeployment.create_ethereum() if generate_lighter_api_key else None

    deploy_info = deploy_automated_lagoon_vault(
        web3=web3,
        deployer=hot_wallet,
        asset_managers=asset_managers,
        parameters=parameters,
        safe_owners=multisig_owners,
        safe_threshold=safe_threshold,
        uniswap_v2=uniswap_v2_deployment,
        uniswap_v3=uniswap_v3_deployment,
        aave_v3=aave_v3_deployment,
        any_asset=any_asset,
        use_forge=True,
        etherscan_api_key=etherscan_api_key,
        verifier=verifier,
        verifier_url=verifier_url,
        guard_only=guard_only,
        existing_vault_address=existing_vault_address,
        existing_safe_address=existing_safe_address,
        erc_4626_vaults=erc_4626_vaults,
        group_generic_vaults=group_generic_vaults,
        factory_contract=lagoon_chain_config.factory_contract,
        from_the_scratch=lagoon_chain_config.from_the_scratch,
        cowswap=cowswap,
        max_settlement_amount=max_settlement_amount,
        settlement_window=lagoon_settlement_window,
        lighter_deployment=lighter_deployment,
        generate_lighter_api_key=generate_lighter_api_key,
        lighter_api_key_index=effective_lighter_api_key_index,
        lighter_sub_account_api_key_index=lighter_sub_account_api_key_index,
        lighter_api_key_callback=lighter_key_backup.save if lighter_key_backup is not None else None,
    )

    if generate_lighter_api_key:
        lighter_setup = getattr(deploy_info, "lighter_account_setup", None)
        if lighter_setup is None or not _get_lighter_private_key(lighter_setup):
            raise RuntimeError("Lighter API-key generation completed without private key material")
        assert vault_record_file is not None
        _write_lighter_private_record(
            vault_record_file,
            {
                "multichain": False,
                "safe_address": deploy_info.safe_address,
                "vault_address": deploy_info.vault.address,
                "module_address": deploy_info.trading_strategy_module.address,
                "lighter_account_setup": _get_lighter_private_setup(lighter_setup),
            },
            logger,
        )
        _write_lighter_handover_records(
            vault_record_file,
            lighter_setup,
            safe_address=deploy_info.safe_address,
            vault_address=deploy_info.vault.address,
            module_address=deploy_info.trading_strategy_module.address,
            logger=logger,
        )
        if lighter_key_backup is not None:
            lighter_key_backup.remove()

    text_payload = _redact_private_key_from_text(deploy_info.pformat(), deploy_info)
    text_payload += _format_lighter_metadata_text(_get_public_lighter_metadata(deploy_info))
    public_json_payload = _build_single_chain_artifact_payload(
        deploy_info,
        include_secrets=False,
    )
    public_json_payload["Initial Lagoon settlement scan block"] = str(pre_deploy_block)
    text_payload, public_json_payload = _annotate_single_chain_artifacts(
        text_payload=text_payload,
        json_payload=public_json_payload,
        guard_only=guard_only,
    )
    if guard_only:
        base_text_payload = text_payload
        pending_proposal = None
        if proposal_context is not None:
            try:
                pending_proposal = describe_pending_guard_migration(
                    proposal_context, deploy_info.trading_strategy_module.address,
                )
            except Exception as exc:
                # The guard exists already; keep its address and manual calls for recovery.
                text_payload, public_json_payload = _augment_guard_only_artifacts(
                    deploy_info,
                    text_payload=base_text_payload,
                    json_payload=public_json_payload,
                    safe_proposal={"status": "pending"},
                )
                _write_deployment_artifacts(
                    vault_record_file,
                    text_payload=text_payload,
                    public_json_payload=public_json_payload,
                    simulate=False,
                    logger=logger,
                )
                raise RuntimeError(
                    f"Guard {deploy_info.trading_strategy_module.address} was deployed, but its Safe proposal could not be built. "
                    f"Retry with lagoon-deploy-vault --retry-guard-proposal --vault-record-file {vault_record_file}: {exc}"
                ) from exc
        text_payload, public_json_payload = _augment_guard_only_artifacts(
            deploy_info,
            text_payload=text_payload,
            json_payload=public_json_payload,
            safe_proposal=pending_proposal,
        )

    _write_deployment_artifacts(
        vault_record_file,
        text_payload=text_payload,
        public_json_payload=public_json_payload,
        simulate=simulate,
        logger=logger,
        write_json=not generate_lighter_api_key,
    )

    if proposal_context is not None:
        try:
            proposal = submit_guard_migration(
                proposal_context,
                deploy_info.trading_strategy_module.address,
                private_key,
                safe_api_key=safe_transaction_service_api_key,
                expected_proposal=pending_proposal,
            )
        except Exception as exc:
            raise RuntimeError(
                f"Guard {deploy_info.trading_strategy_module.address} was deployed, but its Safe proposal failed. "
                f"The migration is pending; retry with lagoon-deploy-vault --retry-guard-proposal --vault-record-file {vault_record_file}: {exc}"
            ) from exc
        text_payload, public_json_payload = _augment_guard_only_artifacts(
            deploy_info,
            text_payload=base_text_payload,
            json_payload=public_json_payload,
            safe_proposal=proposal,
        )
        text_payload += "Owner execution is still required.\n"
        _write_deployment_artifacts(
            vault_record_file,
            text_payload=text_payload,
            public_json_payload=public_json_payload,
            simulate=False,
            logger=logger,
            write_json=not generate_lighter_api_key,
        )
        logger.info("Safe proposal submitted: %s; owner execution is still required: %s", proposal["safe_tx_hash"], proposal["url"])

    # The operator-facing vault record may live at any --vault-record-file path,
    # but vault-test-trade deliberately discovers deployments through the normal
    # state/{executor-id}.deployment.json convention.  Emit that runtime copy for
    # standalone single-chain deployments when EXECUTOR_ID identifies the target,
    # because these have no strategy_file from which to derive it. Simulated
    # deployments return inside the helper and never overwrite a real artefact.
    _write_state_sibling_deployment_artifact(
        None,
        public_json_payload,
        simulate=simulate,
        logger=logger,
        executor_id=os.environ.get("EXECUTOR_ID"),
        state_file=Path(os.environ["STATE_FILE"]) if os.environ.get("STATE_FILE") else None,
        primary_chain_id=chain_id,
    )

    logger.info("Token cache %s contains %d entries", token_cache.filename, len(token_cache))

    if not guard_only:
        logger.info("Lagoon deployed:\n%s", text_payload)
    else:
        _log_guard_only_details(deploy_info, logger)


    # Print deployment guard configuration report
    _, markdown_report = print_deployment_report(
        safe_address=deploy_info.safe_address or deploy_info.safe.address,
        module_address=deploy_info.trading_strategy_module.address,
        web3=web3,
        hypersync_api_key=hypersync_api_key,
        simulate=simulate,
        from_block=pre_deploy_block,
        public_lighter_metadata=_get_public_lighter_metadata(deploy_info),
    )

    if verifier == "etherscan" and etherscan_api_key and not simulate:
        markdown_report = add_module_verification_report(
            markdown_report,
            {web3.eth.chain_id: deploy_info.trading_strategy_module.address},
            etherscan_api_key,
        )

    _write_markdown_report(vault_record_file, markdown_report, logger)

    web3config.close()

    logger.info("All ok.")


def _deploy_and_propose_guard_only_chains(
    *,
    chain_web3: dict[str, Web3],
    configs: dict[str, Any],
    deployer,
    proposal_contexts: dict[str, Any],
    private_key: str,
    safe_api_key: str | None,
    vault_record_file: Path,
    safe_salt_nonce: int | None,
    logger,
) -> tuple[LagoonMultichainDeployment, dict[str, dict[str, Any]]]:
    """Deploy and checkpoint each guard before its external Safe API call."""
    deployments = {}
    safe_proposals: dict[str, dict[str, Any]] = {}
    for slug, web3 in chain_web3.items():
        try:
            one_chain = deploy_multichain_lagoon_vault(
                chain_web3={slug: web3},
                deployer=deployer,
                chain_configs={slug: configs[slug]},
            )
        except Exception as exc:
            raise RuntimeError(
                f"Guard deployment failed on {slug}. Earlier completed chains are recorded in {vault_record_file}: {exc}"
            ) from exc
        dep = one_chain.deployments[slug]
        deployments[slug] = dep
        safe_proposals[slug] = {"status": "pending"}
        partial_result = LagoonMultichainDeployment(
            safe_address=dep.safe_address,
            deployments=dict(deployments),
            safe_salt_nonce=safe_salt_nonce,
        )

        def save_progress() -> None:
            progress_text, progress_json = _build_multichain_artifact_payload(
                partial_result, safe_salt_nonce, configs, "", safe_proposals=safe_proposals,
            )
            progress_json["partial"] = len(deployments) < len(configs)
            _write_deployment_artifacts(
                vault_record_file,
                text_payload=progress_text,
                public_json_payload=progress_json,
                simulate=False,
                logger=logger,
            )

        if any(existing.safe_address.lower() != dep.safe_address.lower() for existing in deployments.values()):
            save_progress()
            raise RuntimeError(f"Safe address on {slug} differs from earlier guard redeployments; inspect {vault_record_file}")
        try:
            safe_proposals[slug] = describe_pending_guard_migration(
                proposal_contexts[slug], dep.trading_strategy_module.address,
            )
        except Exception as exc:
            save_progress()
            raise RuntimeError(
                f"Guard {dep.trading_strategy_module.address} was deployed on {slug}, but its Safe proposal could not be built. "
                f"Retry with lagoon-deploy-vault --retry-guard-proposal --vault-record-file {vault_record_file} --chain-name {slug}: {exc}"
            ) from exc
        save_progress()
        try:
            safe_proposals[slug] = submit_guard_migration(
                proposal_contexts[slug],
                dep.trading_strategy_module.address,
                private_key,
                safe_api_key=safe_api_key,
                expected_proposal=safe_proposals[slug],
            )
        except Exception as exc:
            raise RuntimeError(
                f"Guard {dep.trading_strategy_module.address} was deployed on {slug}, but its Safe proposal failed. "
                f"The migration is pending; retry with lagoon-deploy-vault --retry-guard-proposal --vault-record-file {vault_record_file} --chain-name {slug}: {exc}"
            ) from exc
        save_progress()
        logger.info("Safe proposal submitted on %s: %s; owner execution is still required: %s", slug, safe_proposals[slug]["safe_tx_hash"], safe_proposals[slug]["url"])
    result = LagoonMultichainDeployment(
        safe_address=next(iter(deployments.values())).safe_address,
        deployments=deployments,
        safe_salt_nonce=safe_salt_nonce,
    )
    return result, safe_proposals


def _deploy_multichain(
    web3config,
    hot_wallet: HotWallet,
    asset_managers: list[str],
    strategy_file: Path,
    safe_salt_nonce: int | None,
    fund_name: str | None,
    fund_symbol: str | None,
    multisig_owners: list[str] | None,
    vault_record_file: Path,
    simulate: bool,
    unit_testing: bool,
    logger,
    any_asset: bool = False,
    whitelist_known_hyperliquid_vaults: bool = False,
    group_generic_vaults: bool = False,
    max_settlement_amount: Decimal | None = None,
    settlement_window: int = DEFAULT_LAGOON_SETTLEMENT_WINDOW,
    trading_strategy_api_key: str | None = None,
    hypersync_api_key: str | None = None,
    etherscan_api_key: str | None = None,
    verifier: str = "etherscan",
    verifier_url: str | None = None,
    guard_only: bool = False,
    manual_safe_migration: bool = False,
    existing_vault_address: str | None = None,
    existing_safe_address: str | None = None,
    performance_fee: int = DEFAULT_PERFORMANCE_RATE,
    management_fee: int = DEFAULT_MANAGEMENT_RATE,
    token_cache: TokenDiskCache | None = None,
    generate_lighter_api_key: bool = False,
    lighter_api_key_index: int = MIN_API_KEY_INDEX,
    lighter_sub_account_api_key_index: int = MIN_API_KEY_INDEX,
    lighter_key_backup: LighterKeyBackup | None = None,
    private_json_path: Path | None = None,
    private_key: str | None = None,
    expected_old_guard_address: str | None = None,
    safe_api_key: str | None = None,
):
    """Deploy multichain Lagoon vault from a strategy file.

    Uses the strategy's trading universe to determine per-chain configurations.
    """

    # Keep the option inert for ordinary multichain deployments, including
    # direct callers of this helper that do not pass through the Typer wrapper.
    effective_lighter_api_key_index = (
        lighter_api_key_index if generate_lighter_api_key else MIN_API_KEY_INDEX
    )

    reusing_existing_safe = guard_only and existing_safe_address is not None

    if safe_salt_nonce is None and not reusing_existing_safe:
        safe_salt_nonce = random.randint(1, 2**32)
        logger.info("Generated random safe_salt_nonce: %d", safe_salt_nonce)
    elif reusing_existing_safe:
        logger.info("Reusing existing Safe %s across chains; safe_salt_nonce not needed", existing_safe_address)

    # Create TradingStrategy client if API key is available
    # (needed by strategies that fetch exchange/pair data from the API)
    client = None
    if trading_strategy_api_key:
        from tradingstrategy.client import Client
        client = Client.create_live_client(api_key=trading_strategy_api_key)

    # Load strategy module and create trading universe
    mod = read_strategy_module(strategy_file)
    universe = call_create_trading_universe(
        mod.create_trading_universe,
        client=client,
        strategy_parameters=mod.parameters,
        universe_options=mod.get_universe_options(one_off_execution_context.mode),
        execution_context=one_off_execution_context,
    )
    has_hypercore_vaults = any(pair.is_hyperliquid_vault() for pair in universe.iterate_pairs())
    assert whitelist_known_hyperliquid_vaults or not has_hypercore_vaults, (
        "Strategy universe contains Hyperliquid vaults. "
        "Pass --whitelist-known-hyperliquid-vaults to configure their restrictive guard policy."
    )

    # Build chain_web3 mapping: {chain_slug: web3}
    chain_web3 = {}
    for chain_id, web3 in web3config.connections.items():
        chain_web3[chain_id.get_slug()] = web3

    logger.info("Multichain deployment: chains=%s, strategy=%s", list(chain_web3.keys()), strategy_file)

    # Create independent HotWallet per chain to avoid cross-chain nonce conflicts
    # (each chain has its own nonce counter for the same address)
    chain_hot_wallets: dict[str, HotWallet] = {}
    for slug, web3 in chain_web3.items():
        hw = HotWallet(hot_wallet.account)
        hw.sync_nonce(web3)
        chain_hot_wallets[slug] = hw
        web3.middleware_onion.add(construct_sign_and_send_raw_middleware(hot_wallet.account))
        logger.info("  Chain %s: block %d", slug, web3.eth.block_number)

    resolved_fund_name, resolved_fund_symbol = _resolve_multichain_fund_metadata(
        fund_name=fund_name,
        fund_symbol=fund_symbol,
        existing_vault_address=existing_vault_address,
        universe=universe,
        chain_web3=chain_web3,
        token_cache=token_cache,
        logger=logger,
    )

    source_chain_id = normalise_deployment_chain_id(list(universe.reserve_assets)[0].chain_id)
    source_chain_slug = ChainId(source_chain_id).get_slug()
    source_chain_web3 = chain_web3[source_chain_slug]

    # An Ethereum hub activates its own Lighter account. Another hub holding
    # Lighter pools activates the Ethereum satellite's account through the
    # upstream coordinator, which bridges the activation capital itself.
    coordinated_lighter_activation = generate_lighter_api_key and source_chain_id != ChainId.ethereum.value
    if coordinated_lighter_activation:
        if not any(pair.is_lighter_pool() for pair in universe.iterate_pairs()):
            raise ValueError(
                "Lighter API-key generation from a non-Ethereum hub requires Lighter pools in the strategy universe"
            )
        if "ethereum" not in chain_web3:
            raise ValueError("Lighter pool activation requires JSON_RPC_ETHEREUM for the Ethereum satellite")
        if (mod.parameters or {}).get("lighter_sub_accounts"):
            raise ValueError("Coordinated Lighter activation does not create sub-accounts")

    multisig_owners, safe_threshold = _resolve_multisig_configuration(
        multisig_owners=multisig_owners,
        hot_wallet=hot_wallet,
        web3=source_chain_web3,
        guard_only=guard_only,
        existing_safe_address=existing_safe_address,
        logger=logger,
    )

    # Generate per-chain configs from the strategy universe
    configs = translate_trading_universe_to_lagoon_config(
        universe=universe,
        chain_web3=chain_web3,
        asset_managers=asset_managers,
        safe_owners=multisig_owners,
        safe_threshold=safe_threshold,
        safe_salt_nonce=safe_salt_nonce,
        fund_name=resolved_fund_name,
        fund_symbol=resolved_fund_symbol,
        any_asset=any_asset,
        whitelist_known_hyperliquid_vaults=whitelist_known_hyperliquid_vaults,
        max_settlement_amount=max_settlement_amount,
        settlement_window=settlement_window,
        guard_only=guard_only,
        existing_vault_address=existing_vault_address,
        existing_safe_address=existing_safe_address,
        performance_fee=performance_fee,
        management_fee=management_fee,
    )

    for config in configs.values():
        config.group_generic_vaults = group_generic_vaults

    proposal_contexts = {}
    if guard_only and not simulate and not manual_safe_migration:
        if not existing_safe_address or not private_key:
            raise ValueError("Guard-only redeployment requires EXISTING_SAFE_ADDRESS and PRIVATE_KEY for Safe proposals")
        for slug, config in configs.items():
            proposal_contexts[slug] = prepare_guard_proposal(
                chain_web3[slug],
                config.existing_safe_address,
                private_key,
                expected_old_guard_address=(expected_old_guard_address if slug == source_chain_slug else None),
            )

    # Lighter activation is an opt-in source-chain ceremony.  Keep the
    # general universe translator protocol-agnostic and leave satellites
    # disabled.
    if coordinated_lighter_activation:
        # translate_trading_universe_to_lagoon_config() already set the
        # Ethereum satellite's lighter_deployment; the coordinator checks the
        # 20 USDC hub capital, gas, CCTP and Safe configuration before deploying.
        lighter_deployer_usdc_balance = None
    elif generate_lighter_api_key:
        source_config = configs[source_chain_slug]
        # Lighter is Ethereum-only and accepts canonical Ethereum USDC. Set
        # this before the capital preflight; generic multichain deployment
        # otherwise resolves an unspecified underlying token later.
        source_config.parameters.underlying = LIGHTER_USDC_ETHEREUM
        source_config.lighter_deployment = LighterDeployment.create_ethereum()
        source_config.generate_lighter_api_key = True
        source_config.lighter_api_key_index = effective_lighter_api_key_index
        # One sub-account per SubAccount the strategy declares, keyed by its id.
        source_config.lighter_sub_account_labels = tuple(get_sub_account_ids((mod.parameters or {}).get("lighter_sub_accounts")))
        source_config.lighter_sub_account_api_key_index = lighter_sub_account_api_key_index
        source_config.lighter_api_key_callback = lighter_key_backup.save if lighter_key_backup is not None else None
        source_denomination_token = fetch_erc20_details(
            source_chain_web3,
            source_config.parameters.underlying,
            cache=token_cache,
            chain_id=source_chain_id,
        )
        lighter_deployer_usdc_balance = _validate_lighter_initial_capital(
            source_denomination_token,
            hot_wallet,
            source_chain_web3,
        )
    else:
        lighter_deployer_usdc_balance = None

    chain_word = "chain" if len(configs) == 1 else "chains"
    logger.info("Generated configs for %d %s:", len(configs), chain_word)

    log_deployment_preflight_report(
        hot_wallet=hot_wallet,
        chain_hot_wallets=chain_hot_wallets,
        chain_web3=chain_web3,
        fund_name=resolved_fund_name,
        fund_symbol=resolved_fund_symbol,
        asset_managers=asset_managers,
        multisig_owners=multisig_owners,
        performance_fee=configs[next(iter(configs))].parameters.performanceRate,
        management_fee=configs[next(iter(configs))].parameters.managementRate,
        etherscan_api_key=etherscan_api_key,
        verifier=verifier,
        verifier_url=verifier_url,
        chain_configs=configs,
        lighter_api_key_generation=generate_lighter_api_key,
        lighter_api_key_index=effective_lighter_api_key_index,
        lighter_deployment_address=LIGHTER_L1_CONTRACT if generate_lighter_api_key else None,
        lighter_usdc_address=LIGHTER_USDC_ETHEREUM if generate_lighter_api_key else None,
        lighter_activation_amount=LIGHTER_MIN_MAINNET_USDC if generate_lighter_api_key else None,
        lighter_expected_safe_reserve=(
            # Coordinated activation subscribes 20 USDC on the hub and bridges
            # only the activation deposit; the bridge fee is not known yet.
            (LIGHTER_MULTICHAIN_BOOTSTRAP_SUBSCRIPTION if coordinated_lighter_activation else LIGHTER_BOOTSTRAP_SUBSCRIPTION) - LIGHTER_MIN_MAINNET_USDC
            if generate_lighter_api_key
            else None
        ),
        lighter_deployer_usdc_balance=lighter_deployer_usdc_balance,
        lighter_private_json_path=private_json_path,
        simulate=simulate,
        logger=logger,
    )

    _confirm_deployment(
        simulate=simulate,
        unit_testing=unit_testing,
        verifier=verifier,
        etherscan_api_key=etherscan_api_key,
        verifier_url=verifier_url,
        label="multichain vault" if len(configs) > 1 else "vault",
        lighter_api_key_generation=generate_lighter_api_key,
        lighter_private_json_path=private_json_path,
    )

    # Capture block before deployment so the report can find guard config events
    pre_deploy_blocks = {slug: w3.eth.block_number for slug, w3 in chain_web3.items()}

    safe_proposals: dict[str, dict[str, Any]] = {}
    if proposal_contexts:
        result, safe_proposals = _deploy_and_propose_guard_only_chains(
            chain_web3=chain_web3,
            configs=configs,
            deployer=hot_wallet.account,
            proposal_contexts=proposal_contexts,
            private_key=private_key,
            safe_api_key=safe_api_key,
            vault_record_file=vault_record_file,
            safe_salt_nonce=safe_salt_nonce,
            logger=logger,
        )
    elif coordinated_lighter_activation:
        # The upstream report receives the generated key before registration:
        # it is this deployment's pre-registration key backup, kept private
        # beside the operator record and deleted once that record is written.
        activation_report = _get_lighter_activation_report_path(private_json_path, lighter_key_backup)
        result = deploy_multichain_lagoon_vault(
            chain_web3=chain_web3,
            deployer=hot_wallet.account,
            chain_configs=configs,
            lighter_activation=LagoonLighterActivation(
                hub_chain=source_chain_slug,
                ethereum_chain="ethereum",
                api_key_index=effective_lighter_api_key_index,
                report_path=activation_report,
            ),
        )
    else:
        result = deploy_multichain_lagoon_vault(
            chain_web3=chain_web3,
            deployer=hot_wallet.account,
            chain_configs=configs,
        )

    if coordinated_lighter_activation:
        ethereum_deployment = result.deployments["ethereum"]
        lighter_setup = ethereum_deployment.lighter_account_setup
        if lighter_setup is None or not lighter_setup.private_key:
            raise RuntimeError("Lighter activation completed without private key material")
        _write_lighter_private_record(
            vault_record_file,
            {
                "multichain": True,
                "deployments": {
                    "ethereum": {
                        "safe_address": ethereum_deployment.safe_address,
                        # The Lagoon vault on the hub that owns this satellite Safe.
                        "vault_address": result.deployments[source_chain_slug].vault.address,
                        "module_address": ethereum_deployment.trading_strategy_module.address,
                        "hub_chain": source_chain_slug,
                        "lighter_account_setup": _get_lighter_private_setup(lighter_setup),
                    },
                },
            },
            logger,
        )
        activation_report.unlink(missing_ok=True)
        logger.info("Lighter operator record written; deleted the activation key backup %s", activation_report)
    elif generate_lighter_api_key:
        lighter_setup = result.deployments[source_chain_slug].lighter_account_setup
        if lighter_setup is None or not lighter_setup.private_key:
            raise RuntimeError("Lighter API-key generation completed without private key material")
        _write_lighter_private_record(
            vault_record_file,
            {
                "multichain": True,
                "deployments": {
                    source_chain_slug: {
                        "safe_address": result.deployments[source_chain_slug].safe_address,
                        "vault_address": result.deployments[source_chain_slug].vault.address,
                        "module_address": result.deployments[source_chain_slug].trading_strategy_module.address,
                        "lighter_account_setup": _get_lighter_private_setup(lighter_setup),
                    },
                },
            },
            logger,
        )
        _write_lighter_handover_records(
            vault_record_file,
            lighter_setup,
            safe_address=result.deployments[source_chain_slug].safe_address,
            vault_address=result.deployments[source_chain_slug].vault.address,
            module_address=result.deployments[source_chain_slug].trading_strategy_module.address,
            logger=logger,
        )
        if lighter_key_backup is not None:
            lighter_key_backup.remove()

    logger.info("Deployment complete")
    logger.info("Safe address: %s", result.deployments[next(iter(result.deployments))].safe_address)

    for slug, dep in result.deployments.items():
        kind = "satellite" if dep.is_satellite else "source"
        logger.info(
            "Lagoon deployed on %s (%s):\n%s",
            slug,
            kind,
            _redact_private_key_from_text(dep.pformat(), dep),
        )
        if configs[slug].guard_only:
            logger.info("Guard migration steps for %s:", slug)
            _log_guard_only_details(
                dep,
                logger,
            )

    # Build chain_id-keyed mappings for the multichain report
    chain_id_web3: dict[int, Web3] = {}
    from_block_by_chain_id: dict[int, int] = {}
    for slug, w3 in chain_web3.items():
        cid = w3.eth.chain_id
        chain_id_web3[cid] = w3
        from_block_by_chain_id[cid] = pre_deploy_blocks.get(slug, 0)

    # Generate multichain deployment report (single scan with follow_cctp=True)
    unicode_report, markdown_report = generate_multichain_deployment_report(
        safe_address=result.safe_address,
        chain_web3=chain_id_web3,
        deployment_result=result,
        hypersync_api_key=hypersync_api_key,
        simulate=simulate,
        from_block=from_block_by_chain_id,
    )

    text_payload, json_payload = _build_multichain_artifact_payload(
        result,
        safe_salt_nonce,
        configs,
        unicode_report,
        safe_proposals=safe_proposals if proposal_contexts else None,
    )
    for slug, start_block in pre_deploy_blocks.items():
        json_payload["deployments"][slug]["initial_lagoon_settlement_scan_block"] = start_block
    _write_deployment_artifacts(
        vault_record_file,
        text_payload=text_payload,
        public_json_payload=json_payload,
        simulate=simulate,
        logger=logger,
        write_json=not generate_lighter_api_key,
    )

    # Multichain deployments already contain the complete source/satellite map.
    # Copy that canonical map next to the strategy state so start, trade-ui and
    # vault-test-trade all discover the same modules without SATELLITE_MODULES.
    # The helper derives the executor id from strategy_file on this legacy path.
    _write_state_sibling_deployment_artifact(strategy_file, json_payload, simulate=simulate, logger=logger)

    if verifier == "etherscan" and etherscan_api_key and not simulate:
        markdown_report = add_module_verification_report(
            markdown_report,
            {
                chain_web3[slug].eth.chain_id: deployment.trading_strategy_module.address
                for slug, deployment in result.deployments.items()
            },
            etherscan_api_key,
        )

    _write_markdown_report(vault_record_file, markdown_report, logger)


SAFE_ABI_STR = """
[
    {
      "inputs": [
        {
          "internalType": "address",
          "name": "module",
          "type": "address"
        }
      ],
      "name": "enableModule",
      "outputs": [],
      "stateMutability": "nonpayable",
      "type": "function"
    },
    {
      "inputs": [
        {
          "internalType": "address",
          "name": "prevModule",
          "type": "address"
        },
        {
          "internalType": "address",
          "name": "module",
          "type": "address"
        }
      ],
      "name": "disableModule",
      "outputs": [],
      "stateMutability": "nonpayable",
      "type": "function"
    }
]
"""
