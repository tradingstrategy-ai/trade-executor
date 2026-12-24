"""Sequential vault-test execution and result recording.

This module contains no Typer option handling and no initial deployment setup.
It takes an already constructed :class:`VaultTestRuntime` and processes one
explicit vault specification at a time.  Keeping the state machine here makes
the CLI entry point small and makes deposit/redemption continuation rules
readable without wading through bootstrap code.
"""

import datetime
import logging
import signal
import uuid
from collections import defaultdict, deque
from copy import deepcopy
from dataclasses import dataclass, field
from decimal import Decimal
from math import isfinite
from typing import Any

from eth_typing import HexAddress
from eth_defi.compat import native_datetime_utc_now
from eth_defi.provider.anvil import fund_erc20_on_anvil, is_anvil
from eth_defi.token import BRIDGED_USDC_TOKEN, USDC_NATIVE_TOKEN, USDT_NATIVE_TOKEN
from eth_defi.vault.exception import UnsupportedVaultProtocol
from eth_defi.vault.base import VaultSpec
from eth_defi.vault.deposit_redeem import (
    DepositAcceptanceStatus,
    UnsupportedVaultSimulation,
    VaultFlowUnavailable,
    WhitelistingRequired,
    classify_deposit_refusal,
    validate_closed_deposit_request_with_guard,
)
from tradingstrategy.chain import ChainId

from tradeexecutor.cli.bootstrap import (
    check_universe_chains_have_gas,
    check_universe_chains_have_rpc,
    check_universe_contracts_resolve,
)
from tradeexecutor.cli.testtrade import BridgeProceedsUnavailable, perform_test_trade
from tradeexecutor.cli.vault_trade.core import build_vault_test_universe
from tradeexecutor.cli.vault_trade.state import (
    VAULT_TEST_RESULTS,
    close_simulated_positions,
    capture_vault_test_error,
    capture_rpc_proxy_failures,
    classify_vault_test_failure,
    create_vault_test_diagnostic_pair,
    get_latest_vault_position,
    get_vault_test_status,
    get_vault_trade_position,
    merge_simulated_attempt,
    record_attempt_result,
    redact_vault_test_error_text,
    stamp_position_vault_test_attempt,
)
from tradeexecutor.cli.vault_trade.setup import VaultTestRuntime
from tradeexecutor.cli.vault_trade.simulation import (
    SIMULATED_VAULT_ATTEMPT_TIMEOUT,
    SimulatedVaultAttemptTimeout,
    is_simulated_infrastructure_failure,
    queue_simulated_infrastructure_retry,
    raise_simulated_vault_attempt_timeout,
    restore_simulated_snapshots,
    take_simulated_snapshots,
)
from tradeexecutor.cli.vault_trade.tui import VaultTestAction
from tradeexecutor.ethereum.routing_state import OutOfBalance
from tradeexecutor.ethereum.vault.vault_routing import (
    IncompatibleDepositAsset,
    VaultReceiptAnalysisError,
)
from tradeexecutor.state.identifier import TradingPairIdentifier
from tradeexecutor.state.position import TradingPosition
from tradeexecutor.state.state import State
from tradeexecutor.state.trade import TradeFlag, TradeStatus
from tradeexecutor.strategy.execution_context import ExecutionContext, ExecutionMode
from tradeexecutor.strategy.execution_model import ExecutionHaltableIssue
from tradeexecutor.strategy.generic.generic_pricing_model import GenericPricing
from tradeexecutor.strategy.generic.generic_valuation import GenericValuation
from tradeexecutor.strategy.valuation import revalue_state

logger = logging.getLogger(__name__)

#: Same numeric default as eth-defi publishing, applied to pre-deposit USD TVL.
MIN_VAULT_TEST_TVL_USD = 5_000
SKIPPED_TVL_TOO_SMALL = "skipped_tvl_too_small"


#: Initial estimate plus four proportional raw-unit corrections bound fork work.
VAULT_TEST_MINIMUM_SIZING_MAX_ADJUSTMENTS = 4


class SimulatedAttemptAlarm:
    """Own the SIGALRM lifecycle for one simulated vault attempt.

    The timeout covers RPC and adapter work only.  Call :meth:`disarm` before
    mutating the persisted state so an alarm cannot interrupt an atomic state
    write after the external operation has already returned.
    """

    def __init__(self):
        """Create an inactive alarm that does not yet alter signal handling."""

        self.previous_handler = None
        self.installed = False
        self.armed = False

    def arm(self) -> None:
        """Install the timeout handler and start the per-vault wall clock."""

        self.previous_handler = signal.signal(
            signal.SIGALRM,
            raise_simulated_vault_attempt_timeout,
        )
        self.installed = True
        signal.alarm(SIMULATED_VAULT_ATTEMPT_TIMEOUT)
        self.armed = True

    def disarm(self) -> None:
        """Cancel the pending timeout while retaining the previous handler."""

        if self.armed:
            signal.alarm(0)
            self.armed = False

    def close(self) -> None:
        """Cancel the alarm and restore the process-wide signal handler."""

        self.disarm()
        if self.installed:
            signal.signal(signal.SIGALRM, self.previous_handler)
            self.installed = False


@dataclass(slots=True)
class VaultAttempt:
    """Prepared per-vault objects shared by action selection and execution."""

    spec: VaultSpec
    # Discovery metadata is retained for stable report labels.  The route may
    # resolve this to a richer eth-defi adapter, but that object must not leak
    # into the persisted/reporting schema.
    vault: Any
    # Capability, admission and deposit-window checks must use the same adapter
    # as transaction routing, not the discovery record above.
    executable_vault: Any
    universe: Any
    pair: TradingPairIdentifier
    routing_model: Any
    pricing_model: GenericPricing
    valuation_model: GenericValuation
    routing_state: Any
    previous: TradingPosition | None
    open_trade_position: TradingPosition | None
    bridge_position: TradingPosition | None
    interventions: list[dict] = field(default_factory=list)


@dataclass(slots=True)
class VaultAttemptContext:
    """Immutable attempt identity plus mutable lifecycle phase for diagnostics."""

    attempt_id: str
    original_position_ids: set[int]
    original_trade_ids: set[int]
    provenance: dict
    phase: str = "preflight"
    operation: str | None = None
    operation_original_trade_ids: set[int] | None = None


@dataclass(frozen=True, slots=True)
class SimulatedSuccessOutcome:
    """A successful simulated interaction whose metadata needs a typed result."""

    result: str
    detail: str
    outcome_data: dict


@dataclass(frozen=True, slots=True)
class VaultTestDepositAmount:
    """Resolved fork-only deposit amount and its source-proven constraints."""

    requested_raw: int
    effective_raw: int
    minimum_deposit_raw: int | None
    minimum_redemption_raw: int | None
    estimated_shares_raw: int | None

    def as_provenance(self) -> dict[str, int | None]:
        """Return JSON-native amount evidence without conflating unknown and zero."""
        return {
            "requested_deposit_raw": self.requested_raw,
            "effective_deposit_raw": self.effective_raw,
            "minimum_deposit_raw": self.minimum_deposit_raw,
            "minimum_redemption_raw": self.minimum_redemption_raw,
            "estimated_shares_raw": self.estimated_shares_raw,
        }


def resolve_vault_test_deposit_amount(
    vault: Any,
    deposit_manager: Any,
    owner: HexAddress,
    requested_amount: Decimal,
) -> VaultTestDepositAmount:
    """Increase a simulated deposit only when known minimums require it.

    The adapter is the sole authority for protocol minimums. ``None`` is
    retained in the returned provenance as an unknown value, not converted to
    zero or a claim that no protocol limit exists.
    """
    denomination_token = vault.denomination_token
    requested_raw = denomination_token.convert_to_raw(requested_amount)
    minimum_deposit = vault.fetch_minimum_deposit()
    minimum_deposit_raw = denomination_token.convert_to_raw(minimum_deposit) if minimum_deposit is not None else None
    minimum_redemption = vault.fetch_minimum_redemption()
    minimum_redemption_raw = vault.share_token.convert_to_raw(minimum_redemption) if minimum_redemption is not None else None
    effective_raw = max(requested_raw, minimum_deposit_raw or 0)
    estimated_shares_raw = None

    if minimum_redemption_raw:
        for adjustment in range(VAULT_TEST_MINIMUM_SIZING_MAX_ADJUSTMENTS + 1):
            effective_amount = denomination_token.convert_to_decimals(effective_raw)
            estimated_shares = deposit_manager.estimate_deposit(owner, effective_amount)
            estimated_shares_raw = vault.share_token.convert_to_raw(estimated_shares)
            if estimated_shares_raw >= minimum_redemption_raw:
                break
            if estimated_shares_raw <= 0:
                raise ValueError("Vault deposit estimator returned zero shares for a positive amount")
            if adjustment == VAULT_TEST_MINIMUM_SIZING_MAX_ADJUSTMENTS:
                raise ValueError("Vault deposit estimator did not reach the redemption minimum")
            effective_raw = (effective_raw * minimum_redemption_raw + estimated_shares_raw - 1) // estimated_shares_raw

    return VaultTestDepositAmount(
        requested_raw=requested_raw,
        effective_raw=effective_raw,
        minimum_deposit_raw=minimum_deposit_raw,
        minimum_redemption_raw=minimum_redemption_raw,
        estimated_shares_raw=estimated_shares_raw,
    )


def resolve_simulated_success_result(
    interventions: list[dict],
    simulated_success: SimulatedSuccessOutcome | None,
    *,
    lifecycle_complete: bool = True,
) -> tuple[str | None, str | None, dict | None]:
    """Choose a report status only after the simulated lifecycle succeeded."""
    if not lifecycle_complete:
        return None, None, None
    outcome_data = dict(simulated_success.outcome_data) if simulated_success is not None else {}
    if any(
        intervention.get("kind") == "redemption_capacity_increased"
        and intervention.get("original_preflight_result") == "redemption_capacity_limited"
        for intervention in interventions
    ):
        return (
            "simulated_success_redemption_capacity_limited",
            "Simulated redemption succeeded after a disclosed 40acres capacity increase",
            outcome_data,
        )
    if interventions:
        return (
            "success_simulated_with_intervention",
            "Vault lifecycle succeeded on Anvil after a disclosed simulation intervention",
            outcome_data,
        )
    if simulated_success is not None:
        return (
            simulated_success.result,
            simulated_success.detail,
            simulated_success.outcome_data,
        )
    return None, None, None


def should_leave_deposit_open(
    *,
    operation: str,
    is_async: bool,
    redemption_available: bool,
    manual: bool,
) -> bool:
    """Decide whether a deposit action must stop before redemption.

    Manual deposits are intentionally single-action.  Automatic deposits may
    complete a round trip only when the vault is synchronous and currently
    permits redemption.
    """

    return operation == "deposit" and (manual or is_async or not redemption_available)


def get_vault_manager_capability(vault: Any) -> Any | None:
    """Read the live eth-defi deposit-manager capability, when the adapter has one."""

    get_capability = getattr(vault, "get_deposit_manager_capability", None)
    if get_capability is None:
        return None
    return get_capability()


def has_async_vault_lifecycle(
    pair: TradingPairIdentifier,
    vault: Any,
) -> bool:
    """Detect async directions declared by either routing or manager metadata."""

    if pair.is_async_vault():
        return True

    capability = get_vault_manager_capability(vault)
    if capability is None:
        return False

    return "asynchronous" in (
        getattr(capability, "deposit_flow", None),
        getattr(capability, "redemption_flow", None),
    )


def resolve_redemption_available(
    pair: TradingPairIdentifier,
    vault: Any,
) -> bool:
    """Decide whether the simulation should attempt the redemption leg.

    Neither input is a live chain read, and they mean different things:

    - :py:attr:`VaultDepositManagerCapability.can_redeem` is **static** eth-defi
      integration metadata — whether a complete redemption lifecycle is
      implemented. Its own docstring excludes the vault's live cap, pause,
      allow-list, balance and liquidity state.
    - :py:meth:`TradingPairIdentifier.can_redeem` is a point-in-time Trading
      Strategy data-pipeline snapshot, which can encode observed venue state but
      may be stale.

    ``can_redeem is False`` is therefore used only as a **veto**: if eth-defi
    implements no redemption lifecycle, no chain state can make one work.

    When the adapter does implement redemption, this deliberately attempts the
    leg even if the snapshot says otherwise. ``vault-test-trade`` is a
    diagnostic harness: attempting and recording a typed refusal is more useful
    than silently skipping the leg and reporting a bare
    ``redemption_unavailable``. Plutus Hedge is the motivating case — a stale
    ``False`` hid the adapter's own ``simulation_unsupported_async`` reason.

    .. warning::

        This is safe for ``--auto-simulated``, which is fork-only. In real mode
        the cost of attempting is a failed or pending on-chain request, so live
        gating for a real redemption must come from
        :py:meth:`PricingModel.can_redeem`, which the redeem path already uses.
    """

    capability = get_vault_manager_capability(vault)
    if capability is not None and getattr(capability, "can_redeem", None) is False:
        return False
    return pair.can_redeem() or bool(
        capability is not None and getattr(capability, "can_redeem", None)
    )


def get_redemption_unavailable_detail(vault: Any) -> str:
    """Explain why no redemption was attempted, so the result is never reasonless.

    A ``redemption_unavailable`` row must carry a concrete reason.  Prefer the
    adapter's published reason and otherwise state explicitly that none was
    available, rather than persisting an empty detail.
    """

    capability = get_vault_manager_capability(vault)
    reason = (
        getattr(capability, "redemption_unsupported_reason", None)
        if capability is not None
        else None
    )
    if reason:
        return f"Adapter reports redemption unsupported: {reason}"
    return (
        "Vault metadata reports no redemption path and the adapter published no "
        "reason; the redemption leg was not attempted"
    )


def get_whitelisting_needed_detail(attempt: "VaultAttempt") -> str | None:
    """Return a terminal report detail when the executor Safe lacks vault admission.

    Unknown permission APIs deliberately return ``None`` so the normal adapter
    path can still record its transaction or preflight diagnostics.
    """

    # Ownership is routing-specific, while admission is adapter-specific.
    # Keep those sources separate so a metadata record cannot bypass a live
    # allow-list check.
    route = attempt.pricing_model.route(attempt.pair)
    get_owner_address = getattr(route, "get_owner_address", None)
    if get_owner_address is None:
        return None

    vault = attempt.executable_vault
    try:
        whitelisted = vault.is_whitelisted_deposit()
    except (AttributeError, NotImplementedError):
        return None
    if not whitelisted:
        return None

    owner_address = get_owner_address(attempt.pair)
    if owner_address is None:
        return "Vault requires whitelisting, but the executor Safe address could not be resolved"

    try:
        admitted = vault.is_account_whitelisted(owner_address)
    except (AttributeError, NotImplementedError):
        return None
    if admitted:
        return None

    return f"Vault requires whitelisting for executor Safe {owner_address}"


def get_unknown_deposit_permission_detail(attempt: "VaultAttempt") -> str | None:
    """Return a fail-closed result for an unrecognised deposit gate or hook."""
    metadata = getattr(getattr(attempt, "vault", None), "metadata", None)
    if getattr(metadata, "deposit_permission", None) == "unsupported_protocol":
        raise UnsupportedVaultProtocol("Published metadata marks this protocol unsupported")
    try:
        attempt.executable_vault.is_whitelisted_deposit()
    except UnsupportedVaultProtocol:
        raise
    except NotImplementedError as error:
        reason = redact_vault_test_error_text(error).strip()
        if not reason:
            vault_type = type(attempt.executable_vault)
            reason = f"{vault_type.__module__}.{vault_type.__qualname__} does not implement permission inspection"
        return (
            "Vault deposit permission cannot be determined safely: "
            f"{reason}"
        )
    except AttributeError:
        return None
    return None


def get_incorrect_whitelisting_detail(
    attempt: "VaultAttempt",
) -> tuple[str, dict] | None:
    """Compare downloaded vault JSON policy with the simulated onchain policy.

    The JSON field is a scanner-time, vault-wide policy snapshot.  A simulated
    attempt reads the same policy from the fork before a deposit is attempted,
    so a recognised disagreement is evidence that the downloaded universe is
    stale or incorrectly populated.  ``unknown`` deliberately remains
    non-blocking because it is not a statement about the policy.
    """

    metadata = getattr(attempt.vault, "metadata", None)
    json_permission = getattr(metadata, "deposit_permission", None)
    if json_permission not in {"whitelisted", "permissionless"}:
        return None

    try:
        onchain_whitelisted = attempt.executable_vault.is_whitelisted_deposit()
    except (AttributeError, NotImplementedError):
        return None

    if type(onchain_whitelisted) is not bool:
        return None

    onchain_permission = "whitelisted" if onchain_whitelisted else "permissionless"
    if json_permission == onchain_permission:
        return None

    return (
        "Vault JSON deposit permission "
        f"{json_permission!r} does not match simulated onchain permission "
        f"{onchain_permission!r}",
        {
            "json_deposit_permission": json_permission,
            "onchain_deposit_permission": onchain_permission,
        },
    )


def get_incorrect_deposit_status_reporting(
    attempt: "VaultAttempt",
    onchain_deposit_status: str,
) -> dict | None:
    """Return evidence when an explicit vault JSON status disagrees onchain.

    ``deposit_closed_reason`` is useful context but cannot establish availability:
    it may be stale, absent, or retained after the producer observed a later
    opening. Only the typed ``deposit_status`` field is authoritative. Missing,
    unknown and future producer values deliberately remain non-blocking.
    """

    assert onchain_deposit_status in {"open", "closed"}

    metadata = getattr(attempt.vault, "metadata", None)
    if metadata is None:
        return None

    deposit_status = getattr(metadata, "deposit_status", None)
    deposit_status = getattr(deposit_status, "value", deposit_status)
    if deposit_status not in {"open", "closed"}:
        return None

    if deposit_status == onchain_deposit_status:
        return None

    outcome_data = {
        "vault_json_deposit_status": deposit_status,
        "vault_json_deposit_closed_reason": getattr(
            metadata,
            "deposit_closed_reason",
            None,
        ),
        "onchain_deposit_status": onchain_deposit_status,
    }
    for provenance_field in (
        "deposit_status_source",
        "deposit_status_observed_block",
    ):
        value = getattr(metadata, provenance_field, None)
        if value is not None:
            outcome_data[f"vault_json_{provenance_field}"] = value
    observed_at = getattr(metadata, "deposit_status_observed_at", None)
    if observed_at is not None:
        outcome_data["vault_json_deposit_status_observed_at"] = observed_at.isoformat()

    return outcome_data


def get_adapter_unsupported_detail(
    attempt: "VaultAttempt",
    operation: str,
) -> tuple[str, dict] | None:
    """Return an explicit adapter limitation before a transaction is built."""

    # Some adapters have not adopted eth-defi's optional capability API.
    # Preserve their existing execution path and diagnostics.
    capability = get_vault_manager_capability(attempt.executable_vault)
    if capability is None:
        return None

    supported = (
        capability.can_deposit if operation == "deposit" else capability.can_redeem
    )
    if supported:
        return None

    return (
        f"eth-defi adapter does not support {operation} for this vault",
        {"operation": operation, "capability": capability.as_dict()},
    )


def get_deposit_closed_detail(attempt: "VaultAttempt") -> str | None:
    """Read a protocol-specific deposit closure before requesting a price."""

    fetch_reason = getattr(
        attempt.executable_vault,
        "fetch_deposit_closed_reason",
        None,
    )
    if fetch_reason is None:
        return None

    try:
        return fetch_reason()
    except NotImplementedError:
        return None


def fund_simulated_public_eligibility(
    attempt: "VaultAttempt",
    runtime: VaultTestRuntime,
    owner: HexAddress,
    raw_amount: int,
    error: VaultFlowUnavailable,
) -> dict | None:
    """Fund and disclose a public D2 predicate on an Anvil simulation."""
    if (
        error.protocol != "D2 Finance"
        or error.decoded_error != "InsufficientEligibilityBalance"
        or error.asset_address is None
        or error.minimum_raw_amount is None
    ):
        return None

    denomination_token = attempt.executable_vault.denomination_token
    funding_raw = error.minimum_raw_amount
    if error.asset_address.lower() == denomination_token.address.lower():
        # HYPE++ uses its USDC deposit token as a public economic eligibility
        # predicate. Fund the advertised 1,001 USDC experiment amount before
        # probing it; this is test-wallet setup, not KYC allow-list mutation.
        funding_raw = max(funding_raw, raw_amount)
    chain_web3 = runtime.web3config.get_connection(ChainId(attempt.spec.chain_id))
    if not is_anvil(chain_web3):
        return None
    fund_erc20_on_anvil(
        chain_web3,
        error.asset_address,
        owner,
        funding_raw,
    )
    return {
        "kind": "eligibility_asset_funded",
        "token": error.asset_address,
        "target": owner,
        "raw_amount": str(funding_raw),
        "original_reason": str(error),
        "original_preflight_result": error.preflight_result,
    }


def validate_simulated_closed_deposit(
    attempt: "VaultAttempt",
    runtime: VaultTestRuntime,
    amount: Decimal,
) -> tuple[str, dict] | None:
    """Validate a typed closed deposit through the active simulated Guard.

    The normal manager request is always attempted first. Only its explicit
    ``deposit_closed`` or ``deposit_paused`` preflight unlocks eth-defi's
    non-broadcast validation path.
    """

    route = attempt.pricing_model.route(attempt.pair)
    get_owner_address = getattr(route, "get_owner_address", None)
    if get_owner_address is None:
        return None
    owner = get_owner_address(attempt.pair)
    if owner is None:
        return None

    manager = attempt.executable_vault.get_deposit_manager()
    denomination_token = attempt.executable_vault.denomination_token
    raw_amount = denomination_token.convert_to_raw(amount)
    is_primary_chain = (
        attempt.spec.chain_id == runtime.deployment.primary_chain_id.value
    )
    closure_error: VaultFlowUnavailable | None = None
    try:
        manager.create_deposit_request(
            owner=owner,
            raw_amount=raw_amount,
            # A satellite Safe receives its assets from CCTP later in the normal
            # trade lifecycle. Keep every other production preflight enabled.
            check_enough_token=is_primary_chain,
        )
    except VaultFlowUnavailable as error:
        intervention = fund_simulated_public_eligibility(
            attempt,
            runtime,
            owner,
            raw_amount,
            error,
        )
        if intervention is not None:
            attempt.interventions.append(intervention)
            try:
                manager.create_deposit_request(
                    owner=owner,
                    raw_amount=raw_amount,
                    check_enough_token=is_primary_chain,
                )
            except VaultFlowUnavailable as funded_error:
                error = funded_error
            else:
                return None
        if error.direction != "deposit":
            raise
        if classify_deposit_refusal(error).status not in (DepositAcceptanceStatus.closed, DepositAcceptanceStatus.paused):
            # This helper runs before the automatic simulation funds its Safe.
            # Typed availability outcomes such as ``below_minimum`` therefore
            # belong to the normal funded lifecycle, not this closure probe.
            if error.preflight_result is not None:
                return None
            raise
        closure_error = error
    else:
        return None
    assert closure_error is not None

    execution_model = runtime.execution_model
    execution_vault = (
        getattr(execution_model, "satellite_vaults", {}).get(attempt.spec.chain_id)
        if attempt.spec.chain_id != runtime.deployment.primary_chain_id.value
        else execution_model.tx_builder.vault
    )
    if execution_vault is None:
        raise RuntimeError(
            f"No simulated Lagoon execution vault for chain {attempt.spec.chain_id}"
        )
    if execution_vault.safe_address.lower() != owner.lower():
        raise RuntimeError(
            f"Resolved deposit owner {owner} does not match simulated Safe "
            f"{execution_vault.safe_address} on chain {attempt.spec.chain_id}"
        )

    try:
        validation_request = manager.create_deposit_request_for_guard_validation(
            owner,
            raw_amount,
        )
    except VaultFlowUnavailable as error:
        intervention = fund_simulated_public_eligibility(
            attempt,
            runtime,
            owner,
            raw_amount,
            error,
        )
        if intervention is None:
            raise
        attempt.interventions.append(intervention)
        validation_request = manager.create_deposit_request_for_guard_validation(
            owner,
            raw_amount,
        )
    guard = execution_vault.trading_strategy_module
    asset_manager = execution_model.tx_builder.get_gas_wallet_address()
    evidence = validate_closed_deposit_request_with_guard(
        validation_request,
        closure_error,
        guard,
        asset_manager,
    )

    _result, detail, closure_data = normalise_vault_flow_failure(closure_error)
    outcome_data = {
        **closure_data,
        "deposit_executed": False,
        "guard_validation": {
            "mode": "closed_deposit_guard_v0",
            "guard_address": guard.address,
            "asset_manager": asset_manager,
            "vault_address": evidence.vault_address,
            "owner": evidence.owner,
            "raw_amount": str(evidence.raw_amount),
            "preflight_result": evidence.preflight_result,
            "closure_reason": evidence.closure_reason,
            "calls": [
                {
                    "target": call.target,
                    "selector": call.selector.hex(),
                    "calldata": call.calldata,
                }
                for call in evidence.calls
            ],
        },
    }
    if interventions := getattr(attempt, "interventions", None):
        outcome_data["interventions"] = interventions
    return detail, outcome_data


#: Result codes that the reporter can copy from eth-defi's
#: ``VaultFlowError.preflight_result``. Unknown codes fall back to error-name
#: and quantity checks in :func:`normalise_vault_flow_failure`, so a new adapter
#: result cannot silently become a status that the report cannot display.
ALLOWED_PREFLIGHT_RESULTS: frozenset[str] = frozenset(
    {
        "whitelisting-needed",
        "below_minimum",
        "redemption_capacity_limited",
        "deposit_capacity_limited",
        "deposit_unavailable",
        "redemption_window_closed",
        "redemption_paused",
        "redemption_unavailable",
        "redemption_liquidity_unavailable",
        "redemption_zero_payout",
        "redemption_not_yet_matured",
        "redemption_closed",
        "deposit_closed",
        "deposit_paused",
    }
)

# Copying a preflight result verbatim would write an unrenderable status if it
# were not also a persisted vault-test result, so keep the two sets in step.
assert ALLOWED_PREFLIGHT_RESULTS <= VAULT_TEST_RESULTS, (
    f"Unknown preflight results: {ALLOWED_PREFLIGHT_RESULTS - VAULT_TEST_RESULTS}"
)


def normalise_vault_flow_failure(
    error: BaseException,
) -> tuple[str, str, dict] | None:
    """Keep expected vault refusals distinct from unexpected execution failures.

    Search the exception chain for errors reported by eth-defi. Prefer explicit
    :data:`ALLOWED_PREFLIGHT_RESULTS`, then use known error names and quantities
    for older adapters. In particular, a request above a positive deposit limit
    does not mean deposits are closed to everyone.

    :param error: Failure raised while preparing or executing a vault operation.
    :return: Result code, redacted explanation and supporting fields for the
        report, or ``None`` when no recognised vault failure is present.
    """

    current: BaseException | None = error
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        # Keep reserve/denomination mismatches distinct from protocol closure.
        # The direct route needs the same token in both directions.
        if isinstance(current, IncompatibleDepositAsset):
            return (
                "incompatible_deposit_asset",
                redact_vault_test_error_text(current),
                {
                    "selected_asset": current.selected_asset,
                    "accepted_assets": [
                        {"symbol": symbol, "address": address}
                        for symbol, address in current.accepted_assets
                    ],
                },
            )
        # A missing deposit whitelist is a distinct, first-class admission
        # state.  Check it before the generic VaultFlowUnavailable parent so it
        # is reported as "whitelisting-needed" rather than "deposit_closed".
        if isinstance(current, WhitelistingRequired):
            return (
                "whitelisting-needed",
                redact_vault_test_error_text(current.reason),
                {
                    "protocol": current.protocol,
                    "direction": current.direction,
                    "phase": current.phase,
                    "decoded_error": getattr(current, "decoded_error", None),
                },
            )
        if isinstance(current, VaultFlowUnavailable):
            decoded_error = getattr(current, "decoded_error", None)
            preflight_result = getattr(current, "preflight_result", None)
            outcome_data = {
                "protocol": current.protocol,
                "direction": current.direction,
                "phase": current.phase,
                "decoded_error": decoded_error,
                "preflight_result": preflight_result,
                "requested_raw_amount": str(current.requested_raw_amount)
                if current.requested_raw_amount is not None
                else None,
                "available_raw_amount": str(current.available_raw_amount)
                if current.available_raw_amount is not None
                else None,
            }
            minimum_raw_amount = getattr(current, "minimum_raw_amount", None)
            if minimum_raw_amount is not None:
                outcome_data["minimum_raw_amount"] = str(minimum_raw_amount)
            next_open = getattr(current, "next_open", None)
            if next_open is not None:
                outcome_data["next_open"] = next_open.isoformat()
            access_delay = getattr(current, "access_delay", None)
            if access_delay is not None:
                outcome_data["access_delay"] = access_delay

            reason_text = redact_vault_test_error_text(current.reason)

            # eth-defi's ``preflight_result`` is the authoritative, stable
            # result string for a predictable refusal (the repo-to-repo
            # contract). Copy it verbatim when it is a recognised result, in
            # preference to inferring from the ``decoded_error`` name — protocol
            # adapters use several decoded-error spellings (e.g. InsufficientShares,
            # WithdrawalsPaused, RedemptionPending) that the heuristic below does
            # not enumerate.
            if preflight_result in ALLOWED_PREFLIGHT_RESULTS:
                return (preflight_result, reason_text, outcome_data)

            # Fallback for eth-defi revisions without ``preflight_result``: map
            # the decoded custom-error name to a typed current-state result.
            if decoded_error == "EndOfEpoch":
                return ("redemption_window_closed", reason_text, outcome_data)
            if decoded_error == "WithdrawalsArePaused":
                return ("redemption_paused", reason_text, outcome_data)
            if decoded_error == "InsufficientAmount":
                return ("below_minimum", reason_text, outcome_data)
            # We assume redemptions fill in full, so a reserve/capacity shortfall
            # is reported as a flat refusal. For cSigma this is a simplification:
            # canonically the lender would receive a partial payout now and keep
            # the remainder as a queued FIFO position, so "capacity limited" is
            # stricter than the protocol actually behaves.
            # TODO: once partial fills are modelled, distinguish "partially
            # fillable" (payout + queued remainder) from a true refusal here.
            if decoded_error in ("WithdrawalPending", "ExceededMaxRedeem"):
                return ("redemption_capacity_limited", reason_text, outcome_data)
            if decoded_error == "AddressNotAllowed":
                return ("whitelisting-needed", reason_text, outcome_data)

            if (
                current.direction == "redeem"
                and current.requested_raw_amount is not None
                and current.available_raw_amount is not None
                and current.requested_raw_amount > current.available_raw_amount
            ):
                return (
                    "redemption_capacity_limited",
                    reason_text,
                    outcome_data,
                )
            if current.direction == "deposit":
                # Older adapters may omit the specific result code. A positive
                # remaining amount means this request is too large, not that
                # deposits are closed to everyone.
                if current.requested_raw_amount is not None and current.available_raw_amount is not None and 0 < current.available_raw_amount < current.requested_raw_amount:
                    return ("deposit_capacity_limited", reason_text, outcome_data)
                return (
                    "deposit_closed",
                    reason_text,
                    outcome_data,
                )
            if current.direction == "redeem":
                return (
                    "redemption_unavailable",
                    reason_text,
                    outcome_data,
                )
        if isinstance(current, UnsupportedVaultSimulation):
            # eth-defi carries the stable false-capability contract as fields:
            # retain them verbatim so the report says *why* the async lifecycle
            # cannot be simulated, instead of only the exception prose.
            unsupported_data = {
                "unsupported_reason": getattr(current, "unsupported_reason", None),
                "protocol": getattr(current, "protocol", None),
                "vault_address": getattr(current, "vault_address", None),
                "direction": getattr(current, "direction", None),
                "phase": getattr(current, "phase", None),
            }
            return (
                "simulation_unsupported_async",
                redact_vault_test_error_text(current),
                {
                    key: value
                    for key, value in unsupported_data.items()
                    if value is not None
                },
            )
        if isinstance(current, VaultReceiptAnalysisError):
            return (
                "receipt_analysis_failed",
                redact_vault_test_error_text(current),
                {},
            )
        if isinstance(current, BridgeProceedsUnavailable):
            return (
                "bridge_proceeds_unavailable",
                redact_vault_test_error_text(current),
                {},
            )
        current = current.__cause__ or current.__context__
    return None


def get_latest_attempt_vault_operation(
    state: State,
    original_trade_ids: set[int],
) -> str | None:
    """Infer the failing inner operation from vault trades created by an attempt."""

    latest_vault_trade = max(
        (
            trade
            for trade in state.portfolio.get_all_trades()
            if trade.trade_id not in original_trade_ids and trade.is_vault()
        ),
        key=lambda trade: trade.trade_id,
        default=None,
    )
    if latest_vault_trade is None:
        return None
    return "deposit" if latest_vault_trade.is_buy() else "redeem"


def apply_vault_simulation_options(
    routing_model: Any,
    *,
    simulate_redemption_with_liquidity: bool,
) -> None:
    """Configure existing vault routes for Anvil-only interventions.

    The Anvil-only liquidity flag allows only manager-owned, disclosed
    redemption interventions. Deposits always use the vault denomination;
    alternative stablecoin inputs are handled inside the vault and are not
    part of the executor's trading path.
    """

    configurator = getattr(routing_model, "pair_configurator", None)
    if configurator is not None:
        configurator.vault_simulate_redemption_with_liquidity = (
            simulate_redemption_with_liquidity
        )
    configs = getattr(configurator, "configs", None)
    if not configs:
        return
    for config in configs.values():
        vault_router = getattr(config, "routing_model", None)
        if hasattr(vault_router, "simulate_redemption_with_liquidity"):
            vault_router.simulate_redemption_with_liquidity = (
                simulate_redemption_with_liquidity
            )


def get_bridge_conflict(
    bridge_position: TradingPosition | None,
    vault_spec: VaultSpec,
) -> str | None:
    """Explain why a shared per-chain bridge cannot serve this vault yet.

    A chain has one bridge position, so another vault must not overwrite its
    attempt metadata or consume capital already bridged for the owning vault.
    """

    if bridge_position is None:
        return None

    attempt = bridge_position.other_data.get("vault_test_attempt", {})
    owner_vault_id = attempt.get("vault_id")
    in_transit = next(
        (
            trade
            for trade in bridge_position.trades.values()
            if trade.get_status() == TradeStatus.cctp_in_transit
        ),
        None,
    )
    if in_transit is not None:
        return (
            f"CCTP transfer for {owner_vault_id or 'another vault'} is still in transit"
        )

    phase = attempt.get("phase")
    if (
        owner_vault_id
        and owner_vault_id != vault_spec.as_string_id()
        and phase in {"bridge_out_pending", "bridge_back_pending"}
    ):
        return f"Bridge capital belongs to pending vault {owner_vault_id}"

    return None


@dataclass(slots=True)
class VaultTestBatchRunner:
    """Run explicit vault ids sequentially and persist one row per outcome."""

    runtime: VaultTestRuntime
    client: Any
    vault_universe: Any
    state: State
    store: Any
    vault_specs: list[VaultSpec]
    amount: Decimal
    max_slippage: float
    auto_simulated: bool
    rerun: bool
    settle_async_on_anvil: bool = False
    manual_action: VaultTestAction | None = None

    rows: list[dict] = field(default_factory=list, init=False)
    pending_specs: deque = field(init=False)
    infrastructure_restart_counts: dict[str, int] = field(
        default_factory=lambda: defaultdict(int),
        init=False,
    )
    restart_requested: BaseException | None = field(default=None, init=False)
    current_attempt: VaultAttemptContext | None = field(default=None, init=False)
    infrastructure_failure_rpc_provider_domains: dict[str, dict[str, list[str]]] = field(
        default_factory=dict,
        init=False,
    )
    infrastructure_failure_rpc_proxy_failures: dict[str, list[dict]] = field(
        default_factory=dict,
        init=False,
    )

    def __post_init__(self) -> None:
        """Preserve the caller's vault order in a mutable work queue."""

        self.pending_specs = deque(self.vault_specs)

    @property
    def mode(self) -> str:
        """Human-readable execution mode used in the output table."""

        return "simulated" if self.auto_simulated else "real"

    def run(self) -> list[dict]:
        """Process the requested vaults and return tabulate-compatible rows.

        Infrastructure retries are inserted at the front of the queue so the
        affected vault is retried immediately on the replacement forks.  A
        no-cash result is the only ordinary outcome that stops the batch.
        """

        while self.pending_specs:
            if self.restart_requested is not None:
                self.runtime.replace_simulation(self.restart_requested)
                self.restart_requested = None

            spec = self.pending_specs.popleft()
            vault = self.vault_universe.get_by_vault_spec(
                (spec.chain_id, spec.vault_address)
            )

            # A requested id missing from the latest universe is itself a useful
            # diagnostic and must not abort later ids.
            if vault is None:
                self._record_missing_vault(spec)
                continue

            if self._run_vault(spec, vault):
                break

        return self.rows

    def _run_vault(self, spec: VaultSpec, vault: Any) -> bool:
        """Run one guarded attempt.

        :return:
            ``True`` only when the caller must stop the complete batch because
            no deposit cash remains.  All other failures are recorded and the
            next vault is allowed to run.
        """

        alarm = SimulatedAttemptAlarm()
        fork_snapshots = {}
        infrastructure_failure = None
        pair = None
        previous = get_latest_vault_position(self.state, spec)
        stop_batch = False
        original_trade_ids = {
            trade.trade_id for trade in self.state.portfolio.get_all_trades()
        }
        self.current_attempt = VaultAttemptContext(
            attempt_id=uuid.uuid4().hex,
            original_position_ids={
                position.position_id
                for position in self.state.portfolio.get_all_positions()
            },
            original_trade_ids=original_trade_ids,
            provenance=self.runtime.get_provenance(),
        )

        try:
            if self.auto_simulated:
                alarm.arm()
                fork_snapshots = take_simulated_snapshots(
                    self.runtime.web3config,
                    self.runtime.deployment,
                    spec,
                )

            attempt = self._prepare_attempt(spec, vault, previous)
            pair = attempt.pair
            self.current_attempt.phase = "execute"
            stop_batch = self._process_attempt(attempt, alarm)
        except SimulatedVaultAttemptTimeout as e:
            infrastructure_failure = e
            alarm.disarm()
            self._handle_infrastructure_failure(
                e,
                spec,
                vault,
                pair,
                previous,
                original_trade_ids=original_trade_ids,
                phase=self.current_attempt.phase,
            )
        except ExecutionHaltableIssue as e:
            alarm.disarm()
            if self.auto_simulated and is_simulated_infrastructure_failure(e):
                infrastructure_failure = e
                self._handle_infrastructure_failure(
                    e,
                    spec,
                    vault,
                    pair,
                    previous,
                    original_trade_ids=original_trade_ids,
                    phase=self.current_attempt.phase,
                )
            elif not self._record_in_transit_halt(spec, vault):
                self._record_failure(
                    spec,
                    vault,
                    pair,
                    previous,
                    e,
                    original_trade_ids=original_trade_ids,
                    phase=self.current_attempt.phase,
                    halted=True,
                )
        except OutOfBalance as e:
            alarm.disarm()
            self._record_failure(
                spec,
                vault,
                pair,
                previous,
                e,
                detail=f"Insufficient cash: {e}",
                original_trade_ids=original_trade_ids,
                phase=self.current_attempt.phase,
            )
            stop_batch = True
        except Exception as e:
            alarm.disarm()
            if self.auto_simulated and is_simulated_infrastructure_failure(e):
                infrastructure_failure = e
                self._handle_infrastructure_failure(
                    e,
                    spec,
                    vault,
                    pair,
                    previous,
                    original_trade_ids=original_trade_ids,
                    phase=self.current_attempt.phase,
                )
            else:
                self._record_failure(
                    spec,
                    vault,
                    pair,
                    previous,
                    e,
                    original_trade_ids=original_trade_ids,
                    phase=self.current_attempt.phase,
                )
        finally:
            alarm.close()
            if fork_snapshots and infrastructure_failure is None:
                self._restore_simulated_attempt(spec, fork_snapshots)
                self._clear_infrastructure_rpc_proxy_failures(spec)
            self.current_attempt = None

        return stop_batch

    def _prepare_attempt(
        self,
        spec: VaultSpec,
        vault: Any,
        previous: TradingPosition | None,
    ) -> VaultAttempt:
        """Build and preflight the minimal one-vault trading universe."""

        deployment = self.runtime.deployment
        if (
            spec.chain_id != deployment.primary_chain_id.value
            and ChainId(spec.chain_id) not in deployment.satellite_modules
        ):
            raise RuntimeError(
                f"Vault {spec.as_string_id()} is on a satellite chain without a deployed Lagoon module"
            )

        # Unlike perform-test-trade, this command has no strategy file.  Each
        # selected vault is translated into a fresh executable universe here.
        universe = build_vault_test_universe(
            client=self.client,
            vault_universe=self.vault_universe,
            vault_spec=spec,
            reserve_asset=self.runtime.reserve_asset,
            primary_chain_id=deployment.primary_chain_id,
            execution_context=ExecutionContext(mode=ExecutionMode.preflight_check),
        )
        pair = universe.get_pair_by_smart_contract(spec.vault_address)

        # Perform all connectivity, gas and contract checks before constructing
        # any irreversible CCTP burn or vault transaction.
        check_universe_chains_have_rpc(self.runtime.web3config, universe)
        wallet_address = (
            self.runtime.execution_model.tx_builder.get_gas_wallet_address()
        )
        min_gas = getattr(self.runtime.execution_model, "min_balance_threshold", 0)
        check_universe_chains_have_gas(
            self.runtime.web3config,
            universe,
            wallet_address,
            min_gas,
        )
        check_universe_contracts_resolve(
            self.runtime.web3config,
            universe,
            self.runtime.execution_model,
        )

        routing_model = self.runtime.execution_model.create_default_routing_model(
            universe
        )
        apply_vault_simulation_options(
            routing_model,
            simulate_redemption_with_liquidity=self.auto_simulated,
        )
        pricing_model = GenericPricing(routing_model.pair_configurator)
        valuation_model = GenericValuation(routing_model.pair_configurator)
        routing_state = routing_model.create_routing_state(
            universe,
            self.runtime.execution_model.get_routing_state_details(),
        )

        # Keep discovery metadata for report rows while preflights use the
        # executable route adapter.  The two objects have different APIs and
        # substituting one for the other loses report labels and protocol data.
        executable_vault = vault
        try:
            route = pricing_model.route(pair)
            get_vault = getattr(route, "get_vault", None)
            resolved_vault = get_vault(pair) if get_vault is not None else None
            if resolved_vault is not None:
                executable_vault = resolved_vault
        except (AttributeError, NotImplementedError):
            pass

        open_trade_position = get_vault_trade_position(
            self.state,
            spec,
            open_only=True,
            simulated=False,
        )
        bridge_position = self.state.portfolio.get_bridge_position_for_chain(
            spec.chain_id
        )
        return VaultAttempt(
            spec=spec,
            vault=vault,
            executable_vault=executable_vault,
            universe=universe,
            pair=pair,
            routing_model=routing_model,
            pricing_model=pricing_model,
            valuation_model=valuation_model,
            routing_state=routing_state,
            previous=previous,
            open_trade_position=open_trade_position,
            bridge_position=bridge_position,
        )

    def _process_attempt(
        self,
        attempt: VaultAttempt,
        alarm: SimulatedAttemptAlarm,
    ) -> bool:
        """Choose the next lifecycle action, validate availability and execute it."""

        operation = self._choose_operation(attempt, alarm)
        if operation is None:
            return False

        assert self.current_attempt is not None
        self.current_attempt.operation = operation
        self.current_attempt.operation_original_trade_ids = {
            trade.trade_id for trade in self.state.portfolio.get_all_trades()
        }

        pair = attempt.pair
        spec = attempt.spec
        simulated_success: SimulatedSuccessOutcome | None = None

        adapter_unsupported = get_adapter_unsupported_detail(attempt, operation)
        if adapter_unsupported is not None:
            detail, outcome_data = adapter_unsupported
            self._record_terminal_result(
                attempt,
                alarm,
                result="adapter_unsupported",
                detail=detail,
                outcome_data=outcome_data,
            )
            return False

        # A bridge continuation may already have sent the funds to the satellite.
        previous = getattr(attempt, "previous", None)
        previous_phase = previous.other_data.get("vault_test_attempt", {}).get("phase") if previous else None
        if operation == "deposit" and previous_phase != "bridge_out_pending":
            tvl = self._read_deposit_tvl(attempt)
            if tvl is None or not isfinite(tvl) or tvl < 0:
                logger.info("Vault %s TVL unavailable, continuing with deposit preflight", spec.as_string_id())
            elif tvl < MIN_VAULT_TEST_TVL_USD:
                alarm.disarm()
                self._append_result(
                    attempt.vault,
                    spec,
                    f"Skipped because vault TVL is USD {tvl:,}, below USD {MIN_VAULT_TEST_TVL_USD:,}",
                    deposit_skip=SKIPPED_TVL_TOO_SMALL,
                )
                return False

        # The default async simulation verifies requestDeposit only. The explicit
        # Anvil option invokes eth-defi's supported settlement helper instead.
        if (
            self.auto_simulated
            and has_async_vault_lifecycle(pair, attempt.executable_vault)
            and operation == "redeem"
            and not self.settle_async_on_anvil
        ):
            self._record_terminal_result(
                attempt,
                alarm,
                result="simulation_unsupported_async",
                detail="Simulation never requests async redemption",
                source_position_id=(
                    attempt.open_trade_position.position_id
                    if attempt.open_trade_position
                    else None
                ),
            )
            return False

        # Deposit/redemption window checks are diagnostic outcomes, not command
        # failures, and automatic mode continues with the next explicit id.
        if operation == "deposit":
            try:
                permission_unknown = get_unknown_deposit_permission_detail(attempt)
            except UnsupportedVaultProtocol as error:
                self._record_terminal_result(attempt, alarm, result="unsupported_protocol", detail=str(error))
                return False
            if permission_unknown is not None:
                self._record_terminal_result(
                    attempt,
                    alarm,
                    result="deposit_permission_unknown",
                    detail=permission_unknown,
                )
                return False
            if self.auto_simulated:
                incorrectly_whitelisted = get_incorrect_whitelisting_detail(attempt)
                if incorrectly_whitelisted is not None:
                    detail, outcome_data = incorrectly_whitelisted
                    self._record_terminal_result(
                        attempt,
                        alarm,
                        result="whitelisted-incorrectly",
                        detail=detail,
                        outcome_data=outcome_data,
                    )
                    return False
            whitelisting_detail = get_whitelisting_needed_detail(attempt)
            if whitelisting_detail is not None:
                self._record_terminal_result(
                    attempt,
                    alarm,
                    result="whitelisting-needed",
                    detail=whitelisting_detail,
                )
                return False
            if self.auto_simulated:
                closed_validation = validate_simulated_closed_deposit(
                    attempt,
                    self.runtime,
                    self.amount,
                )
                if closed_validation is not None:
                    detail, outcome_data = closed_validation
                    incorrect_reporting = get_incorrect_deposit_status_reporting(
                        attempt,
                        "closed",
                    )
                    if incorrect_reporting is not None:
                        result = (
                            "success-deposit-closed-"
                            "incorrectly-reported-open"
                        )
                        outcome_data = outcome_data | incorrect_reporting
                    else:
                        result = "success-deposit-closed"
                    self._record_terminal_result(
                        attempt,
                        alarm,
                        result=result,
                        detail=detail,
                        outcome_data=outcome_data,
                    )
                    return False
                incorrect_reporting = get_incorrect_deposit_status_reporting(
                    attempt,
                    "open",
                )
                if incorrect_reporting is not None:
                    simulated_success = SimulatedSuccessOutcome(
                        result=(
                            "simulated-success-deposit-open-"
                            "incorrectly-reported-closed"
                        ),
                        detail=(
                            "Vault JSON reports deposits closed, but simulated "
                            "onchain preflight accepted the deposit"
                        ),
                        outcome_data=incorrect_reporting,
                    )
            else:
                deposit_closed_detail = get_deposit_closed_detail(attempt)
                if deposit_closed_detail is not None:
                    self._record_terminal_result(
                        attempt,
                        alarm,
                        result="deposit_closed",
                        detail=deposit_closed_detail,
                    )
                    return False
        if (
            operation == "deposit"
            and simulated_success is None
            and attempt.pricing_model.can_deposit(native_datetime_utc_now(), pair)
            is False
        ):
            self._record_terminal_result(
                attempt,
                alarm,
                result="deposit_closed",
                detail=get_deposit_closed_detail(attempt) or "Pricing model refuses deposits; no global closure reason was reported",
            )
            return False
        if (
            operation == "redeem"
            and attempt.pricing_model.can_redeem(native_datetime_utc_now(), pair)
            is False
        ):
            alarm.disarm()
            self._append_result(
                attempt.vault, spec, "Redemption is not currently available"
            )
            return False

        if operation == "deposit" and not self._is_resuming_bridge_out(attempt):
            cash = self.state.portfolio.get_default_reserve_position().get_value()
            if cash <= 0:
                alarm.disarm()
                self._append_result(
                    attempt.vault, spec, "No cash remains for another deposit"
                )
                return True

        # A pre-deposit live redemption quote sees zero shares, so the venue gate
        # is used instead.  Resolve it through the adapter capability first: the
        # pair flag alone is a stale data-pipeline snapshot and must not suppress
        # a redemption the adapter actually supports.
        if operation == "deposit":
            redemption_available = resolve_redemption_available(
                pair,
                attempt.executable_vault,
            )
        else:
            redemption_available = attempt.pricing_model.can_redeem(
                native_datetime_utc_now(),
                pair,
            )

        if self.auto_simulated:
            amount = self.amount
            if operation == "deposit":
                route = attempt.pricing_model.route(pair)
                get_owner_address = getattr(route, "get_owner_address", None)
                owner = get_owner_address(pair) if get_owner_address is not None else None
                if owner is not None:
                    resolution = resolve_vault_test_deposit_amount(
                        attempt.executable_vault,
                        attempt.executable_vault.get_deposit_manager(),
                        owner,
                        self.amount,
                    )
                    amount = attempt.executable_vault.denomination_token.convert_to_decimals(
                        resolution.effective_raw,
                    )
                    self.current_attempt.provenance["deposit_amount"] = resolution.as_provenance()
            self._execute_simulated(
                attempt,
                operation,
                redemption_available,
                alarm,
                amount=amount,
                simulated_success=simulated_success,
            )
        else:
            self._execute_real(attempt, operation, redemption_available)

        self._append_result(attempt.vault, spec)
        return False

    def _read_deposit_tvl(self, attempt: VaultAttempt) -> float | Decimal | None:
        """Read pre-deposit USD TVL, or return None if the read is unavailable.

        Use nominal USD for known USDC and USDT contracts. Other denominations
        need published USD TVL available at the tested time, so newer metadata
        cannot classify an older fork.
        """

        try:
            chain_id = attempt.spec.chain_id
            quote_address = getattr(attempt.pair.quote, "address", None)
            usd_tokens = (USDC_NATIVE_TOKEN, BRIDGED_USDC_TOKEN, USDT_NATIVE_TOKEN)
            usd_stablecoin = quote_address in {
                addresses.get(chain_id, "").lower() for addresses in usd_tokens
            }
            fork_block = (
                self.runtime.simulated_runtime.pinned_fork_blocks[ChainId(chain_id)]
                if self.auto_simulated
                else None
            )
            if usd_stablecoin:
                block_identifier = fork_block if fork_block is not None else "latest"
                return attempt.executable_vault.fetch_total_assets(block_identifier=block_identifier)

            metadata = getattr(attempt.vault, "metadata", None)
            observed_at = getattr(metadata, "last_updated_at", None)
            if not isinstance(observed_at, datetime.datetime):
                return None

            decision_at = native_datetime_utc_now()
            if fork_block is not None:
                web3 = self.runtime.web3config.get_connection(ChainId(chain_id))
                timestamp = web3.eth.get_block(fork_block)["timestamp"]
                decision_at = datetime.datetime.fromtimestamp(timestamp, datetime.UTC).replace(tzinfo=None)

            if observed_at.tzinfo is not None:
                observed_at = observed_at.astimezone(datetime.UTC).replace(tzinfo=None)
            if observed_at <= decision_at:
                return metadata.tvl
        except Exception as error:
            # TVL is an optional admission check. Keep provider URLs out of logs.
            logger.debug("Vault TVL read failed (%s)", type(error).__name__)
        return None

    def _choose_operation(
        self,
        attempt: VaultAttempt,
        alarm: SimulatedAttemptAlarm,
    ) -> str | None:
        """Select manual or automatic lifecycle dispatch for a prepared vault.

        Returning ``None`` means the attempt was deliberately skipped and its
        row (or terminal completion) has already been recorded.
        """

        spec = attempt.spec
        bridge_position = attempt.bridge_position
        bridge_conflict = get_bridge_conflict(bridge_position, spec)
        if bridge_conflict:
            return self._skip_attempt(
                attempt,
                alarm,
                bridge_conflict,
            )

        if self.manual_action is not None:
            return self._choose_manual_operation(attempt, alarm)
        return self._choose_automatic_operation(attempt, alarm)

    def _choose_manual_operation(
        self,
        attempt: VaultAttempt,
        alarm: SimulatedAttemptAlarm,
    ) -> str | None:
        """Validate the action explicitly selected in the Textual interface."""

        assert self.manual_action is not None
        operation = self.manual_action.action
        open_position = attempt.open_trade_position

        if operation == "deposit" and open_position is not None:
            return self._skip_attempt(
                attempt,
                alarm,
                "Deposit is already open; select it for redemption",
            )
        if operation == "redeem" and open_position is None:
            return self._skip_attempt(
                attempt,
                alarm,
                "No open deposit is available for redemption",
            )
        if operation == "redeem" and get_vault_test_status(open_position) in {
            "deposit pending",
            "redemption pending",
        }:
            return self._skip_attempt(
                attempt,
                alarm,
                "Pending request must settle before redemption",
            )
        return operation

    def _choose_automatic_operation(
        self,
        attempt: VaultAttempt,
        alarm: SimulatedAttemptAlarm,
    ) -> str | None:
        """Derive the next action from the latest persisted lifecycle phase."""

        spec = attempt.spec
        previous = attempt.previous
        open_position = attempt.open_trade_position
        bridge_position = attempt.bridge_position
        previous_status = get_vault_test_status(previous)
        previous_attempt = (
            previous.other_data.get("vault_test_attempt", {}) if previous else {}
        )

        # Automatic mode never resubmits a pending vault request.  Startup
        # settlement resolution will advance it on a later invocation.
        if open_position is not None and get_vault_test_status(open_position) in {
            "deposit pending",
            "redemption pending",
        }:
            return self._skip_attempt(
                attempt,
                alarm,
                "Pending request is not retried automatically",
            )
        if previous_status in {"deposit pending", "redemption pending"}:
            return self._skip_attempt(
                attempt,
                alarm,
                "Pending request is not retried automatically",
            )

        phase = previous_attempt.get("phase")
        if phase == "bridge_out_pending":
            return "deposit"
        if phase == "bridge_back_pending":
            if bridge_position is not None:
                return "redeem"

            # No bridge position means the already-settled bridge-back completed
            # the lifecycle between command invocations.
            alarm.disarm()
            stamp_position_vault_test_attempt(
                previous,
                spec,
                simulated=False,
                phase="complete",
                result="success",
                attempt_id=self.current_attempt.attempt_id
                if self.current_attempt
                else None,
                operation=self.current_attempt.operation
                if self.current_attempt
                else None,
                provenance=self.current_attempt.provenance
                if self.current_attempt
                else None,
            )
            self.store.sync(self.state)
            self._append_result(attempt.vault, spec)
            return None
        if open_position is not None:
            return "redeem"
        if previous_attempt.get("result") and not self.rerun:
            return self._skip_attempt(
                attempt,
                alarm,
                "Existing terminal result; use --rerun to retest",
            )
        if phase == "redemption_requested" and bridge_position is not None:
            return "redeem"
        if previous is None or self.rerun:
            return "deposit"

        return self._skip_attempt(
            attempt,
            alarm,
            "Existing terminal result; use --rerun to retest",
        )

    def _skip_attempt(
        self,
        attempt: VaultAttempt,
        alarm: SimulatedAttemptAlarm,
        detail: str,
    ) -> None:
        """Disarm simulation timeout and append an explanatory skipped row."""

        alarm.disarm()
        self._append_result(attempt.vault, attempt.spec, detail)
        return None

    def _execute_real(
        self,
        attempt: VaultAttempt,
        operation: str,
        redemption_available: bool,
    ) -> None:
        """Execute and persist one action against the deployed Lagoon executor."""

        revalue_state(
            self.state,
            native_datetime_utc_now(),
            attempt.valuation_model,
        )
        perform_test_trade(
            web3=self.runtime.web3config.get_default(),
            execution_model=self.runtime.execution_model,
            pricing_model=attempt.pricing_model,
            sync_model=self.runtime.sync_model,
            state=self.state,
            universe=attempt.universe,
            routing_model=attempt.routing_model,
            routing_state=attempt.routing_state,
            max_slippage=self.max_slippage,
            amount=self.amount,
            pair=attempt.pair,
            buy_only=should_leave_deposit_open(
                operation=operation,
                is_async=has_async_vault_lifecycle(attempt.pair, attempt.executable_vault),
                redemption_available=redemption_available,
                manual=self.manual_action is not None,
            ),
            close_only=operation == "redeem",
            web3config=self.runtime.web3config,
            test_short=False,
            update_statistics_after_trade=False,
            sync_state_callback=lambda: self.store.sync(self.state),
        )

        assert self.current_attempt is not None
        self.current_attempt.phase = "state_inference"
        target_position = get_vault_trade_position(
            self.state,
            attempt.spec,
            simulated=False,
            trade_ids={
                trade.trade_id
                for trade in self.state.portfolio.get_all_trades()
                if trade.trade_id not in self.current_attempt.original_trade_ids
            },
        )
        if target_position is None:
            raise RuntimeError(
                "Test trade completed without creating a target-vault position or trade"
            )
        self._stamp_real_lifecycle(attempt, operation)
        self.store.sync(self.state)

    def _execute_simulated(
        self,
        attempt: VaultAttempt,
        operation: str,
        redemption_available: bool,
        alarm: SimulatedAttemptAlarm,
        *,
        amount: Decimal,
        simulated_success: SimulatedSuccessOutcome | None = None,
    ) -> None:
        """Execute on a state copy and merge only closed diagnostic positions."""

        original_position_ids = {
            position.position_id
            for position in self.state.portfolio.get_all_positions()
        }
        original_trade_ids = {
            trade.trade_id for trade in self.state.portfolio.get_all_trades()
        }

        # RPC effects are reverted after the attempt.  A deep-copied state keeps
        # simulated balances, valuations and settlement changes equally isolated.
        fork_state = deepcopy(self.state)
        is_async = has_async_vault_lifecycle(
            attempt.pair,
            attempt.executable_vault,
        )
        complete_async_lifecycle = is_async and self.settle_async_on_anvil
        try:
            perform_test_trade(
                web3=self.runtime.web3config.get_default(),
                execution_model=self.runtime.execution_model,
                pricing_model=attempt.pricing_model,
                sync_model=self.runtime.sync_model,
                state=fork_state,
                universe=attempt.universe,
                routing_model=attempt.routing_model,
                routing_state=attempt.routing_state,
                max_slippage=self.max_slippage,
                amount=amount,
                pair=attempt.pair,
                buy_only=should_leave_deposit_open(
                    operation=operation,
                    is_async=is_async and not complete_async_lifecycle,
                    redemption_available=redemption_available,
                    manual=False,
                ),
                close_only=operation == "redeem",
                web3config=self.runtime.web3config,
                trade_flags={TradeFlag.simulated},
                test_short=False,
                force_async_settlement_on_anvil=complete_async_lifecycle,
                update_statistics_after_trade=False,
            )
        except Exception as error:
            # The outer handler records the result on the persistent state. Keep
            # the disposable fork state attached long enough to extract its
            # transaction-level revert trace before the snapshot is restored.
            try:
                error.vault_test_failure_state = fork_state
            except (AttributeError, TypeError):
                # A few third-party exception classes disallow arbitrary
                # attributes. Preserve their original failure rather than
                # replacing it with a diagnostic bookkeeping error.
                pass
            raise

        # From here onwards only in-memory/state-store work remains.  Do not let
        # the external-operation timeout interrupt the persistent JSON write.
        alarm.disarm()
        created_position_ids = {
            position.position_id
            for position in fork_state.portfolio.get_all_positions()
            if position.position_id not in original_position_ids
        }
        created_target_position_ids = {
            position.position_id
            for position in fork_state.portfolio.get_all_positions()
            if position.position_id in created_position_ids
            and position.pair.pool_address.lower() == attempt.spec.vault_address.lower()
        }
        trade_interventions = [
            intervention
            for trade in fork_state.portfolio.get_all_trades()
            if trade.trade_id not in original_trade_ids
            for intervention in (trade.other_data or {}).get("vault_interventions", [])
        ]
        result, detail, outcome_data = resolve_simulated_success_result(
            trade_interventions,
            simulated_success,
            lifecycle_complete=not (
                (is_async and not complete_async_lifecycle)
                or not redemption_available
            ),
        )
        if result is None and is_async and not complete_async_lifecycle:
            result = "async_request_only"
            detail = "Async deposit request completed; full lifecycle was not requested"
        elif result is None and not redemption_available:
            # A refusal must never be reasonless: use the adapter's published reason.
            result = "redemption_unavailable"
            detail = get_redemption_unavailable_detail(attempt.executable_vault)
        interventions = attempt.interventions + trade_interventions
        if interventions:
            outcome_data = dict(outcome_data or {})
            outcome_data["interventions"] = interventions
        close_simulated_positions(
            fork_state,
            vault_spec=attempt.spec,
            position_ids=created_position_ids,
            result=result,
            phase=(
                "complete"
                if not is_async or complete_async_lifecycle
                else "deposit_requested"
            ),
            detail=detail,
            outcome_data=outcome_data,
            attempt_id=self.current_attempt.attempt_id
            if self.current_attempt
            else None,
            operation=operation,
            provenance=self.current_attempt.provenance
            if self.current_attempt
            else None,
        )
        merge_simulated_attempt(
            source_state=fork_state,
            target_state=self.state,
            original_position_ids=original_position_ids,
            original_trade_ids=original_trade_ids,
        )

        # Adapter flows that return without creating a target position still
        # need an authoritative terminal row in the dedicated state.
        if not created_target_position_ids:
            record_attempt_result(
                self.state,
                attempt.pair,
                attempt.spec,
                simulated=True,
                result="state_inference_failed",
                detail=(
                    "Test trade returned without creating a target-vault position or trade"
                ),
                source_position_id=(
                    attempt.previous.position_id if attempt.previous else None
                ),
                attempt_id=self.current_attempt.attempt_id
                if self.current_attempt
                else None,
                operation=operation,
                provenance=self.current_attempt.provenance
                if self.current_attempt
                else None,
            )
        self.store.sync(self.state)

    def _stamp_real_lifecycle(self, attempt: VaultAttempt, operation: str) -> None:
        """Persist the resumable phase reached by a real test trade."""

        target_position = get_vault_trade_position(
            self.state,
            attempt.spec,
            simulated=False,
            trade_ids={
                trade.trade_id
                for trade in self.state.portfolio.get_all_trades()
                if trade.trade_id not in self.current_attempt.original_trade_ids
            },
        )
        bridge_position = self.state.portfolio.get_bridge_position_for_chain(
            attempt.spec.chain_id
        )
        in_transit_trade = self._find_in_transit_trade(bridge_position)

        if in_transit_trade is not None:
            phase = (
                "bridge_back_pending"
                if in_transit_trade.is_sell()
                else "bridge_out_pending"
            )
            stamp_position_vault_test_attempt(
                bridge_position,
                attempt.spec,
                simulated=False,
                phase=phase,
                attempt_id=self.current_attempt.attempt_id
                if self.current_attempt
                else None,
                operation=operation,
                provenance=self.current_attempt.provenance
                if self.current_attempt
                else None,
            )
            if phase == "bridge_back_pending" and target_position is not None:
                stamp_position_vault_test_attempt(
                    target_position,
                    attempt.spec,
                    simulated=False,
                    phase=phase,
                    attempt_id=self.current_attempt.attempt_id
                    if self.current_attempt
                    else None,
                    operation=operation,
                    provenance=self.current_attempt.provenance
                    if self.current_attempt
                    else None,
                )
            return

        if target_position is not None:
            phase = (
                "deposit_requested"
                if operation == "deposit"
                else "redemption_requested"
            )
            stamp_position_vault_test_attempt(
                target_position,
                attempt.spec,
                simulated=False,
                phase=phase,
                attempt_id=self.current_attempt.attempt_id
                if self.current_attempt
                else None,
                operation=operation,
                provenance=self.current_attempt.provenance
                if self.current_attempt
                else None,
            )

    def _record_in_transit_halt(self, spec: VaultSpec, vault: Any) -> bool:
        """Record a resumable CCTP halt instead of treating it as a failure."""

        bridge_position = self.state.portfolio.get_bridge_position_for_chain(
            spec.chain_id
        )
        in_transit_trade = self._find_in_transit_trade(bridge_position)
        if in_transit_trade is None:
            return False

        phase = (
            "bridge_back_pending"
            if in_transit_trade.is_sell()
            else "bridge_out_pending"
        )
        stamp_position_vault_test_attempt(
            bridge_position,
            spec,
            simulated=False,
            phase=phase,
            attempt_id=self.current_attempt.attempt_id
            if self.current_attempt
            else None,
            operation=self.current_attempt.operation if self.current_attempt else None,
            provenance=self.current_attempt.provenance
            if self.current_attempt
            else None,
        )
        if phase == "bridge_back_pending":
            target_position = get_vault_trade_position(
                self.state,
                spec,
                simulated=False,
            )
            if target_position is not None:
                stamp_position_vault_test_attempt(
                    target_position,
                    spec,
                    simulated=False,
                    phase=phase,
                    attempt_id=self.current_attempt.attempt_id
                    if self.current_attempt
                    else None,
                    operation=self.current_attempt.operation
                    if self.current_attempt
                    else None,
                    provenance=self.current_attempt.provenance
                    if self.current_attempt
                    else None,
                )

        self.store.sync(self.state)
        self._append_result(vault, spec, "CCTP transfer is in transit")
        return True

    def _handle_infrastructure_failure(
        self,
        error: BaseException,
        spec: VaultSpec,
        vault: Any,
        pair: TradingPairIdentifier | None,
        previous: TradingPosition | None,
        *,
        original_trade_ids: set[int],
        phase: str,
    ) -> None:
        """Queue one clean rerun or record a repeated Anvil failure."""

        self._remember_infrastructure_rpc_proxy_failures(spec)
        if queue_simulated_infrastructure_retry(
            spec,
            self.pending_specs,
            self.infrastructure_restart_counts,
        ):
            self.restart_requested = error
            logger.warning(
                "Vault simulation infrastructure failed for %s; rerunning with a new Anvil generation: %s",
                spec.as_string_id(),
                error,
            )
            return

        logger.error(
            "Vault simulation infrastructure failed again for %s after Anvil replacement",
            spec.as_string_id(),
        )
        diagnostic_pair = pair or create_vault_test_diagnostic_pair(
            spec,
            self.runtime.reserve_asset,
            vault,
        )
        detail = redact_vault_test_error_text(
            f"Anvil infrastructure failed after replacement: {error}"
        )
        error_data = capture_vault_test_error(
            error,
            state=getattr(error, "vault_test_failure_state", self.state),
            original_trade_ids=original_trade_ids,
            web3config=None,
            phase=phase,
            capture_chain_blocks=False,
            extra_failing_upstream_rpc_providers=self.infrastructure_failure_rpc_provider_domains.pop(
                spec.as_string_id(),
                {},
            ),
            extra_rpc_proxy_failures=self.infrastructure_failure_rpc_proxy_failures.pop(
                spec.as_string_id(),
                [],
            ),
        )
        record_attempt_result(
            self.state,
            diagnostic_pair,
            spec,
            simulated=True,
            result="infrastructure_failed",
            detail=detail,
            error=error_data,
            source_position_id=previous.position_id if previous else None,
            attempt_id=self.current_attempt.attempt_id
            if self.current_attempt
            else None,
            operation=self.current_attempt.operation if self.current_attempt else None,
            provenance=self.current_attempt.provenance
            if self.current_attempt
            else None,
        )
        self.store.sync(self.state)
        self._append_result(vault, spec, detail)

    def _remember_infrastructure_rpc_proxy_failures(self, spec: VaultSpec) -> None:
        """Keep proxy observations before a failed Anvil generation is closed."""

        failed_chain_ids = {str(spec.chain_id)}
        if self.runtime.simulated_runtime is not None:
            failed_chain_ids.add(
                str(self.runtime.simulated_runtime.deployment.primary_chain_id.value)
            )
        domains, failures = capture_rpc_proxy_failures(
            self.runtime.web3config,
            failed_chain_ids=failed_chain_ids,
        )
        if not domains and not failures:
            return

        vault_id = spec.as_string_id()
        remembered_domains = self.infrastructure_failure_rpc_provider_domains.setdefault(
            vault_id,
            {},
        )
        for chain_id, chain_domains in domains.items():
            remembered_chain_domains = remembered_domains.setdefault(chain_id, [])
            for domain in chain_domains:
                if domain not in remembered_chain_domains:
                    remembered_chain_domains.append(domain)

        generation = (
            self.runtime.simulated_runtime.generation
            if self.runtime.simulated_runtime is not None
            else None
        )
        remembered_failures = self.infrastructure_failure_rpc_proxy_failures.setdefault(
            vault_id,
            [],
        )
        for failure in failures:
            entry = {key: value for key, value in failure.items() if key != "providers"}
            if generation is not None:
                entry["simulation_generation"] = generation
            entry["providers"] = [dict(provider) for provider in failure["providers"]]
            remembered_failures.append(entry)

    def _clear_infrastructure_rpc_proxy_failures(self, spec: VaultSpec) -> None:
        """Forget transient provider observations after a successful rerun."""

        vault_id = spec.as_string_id()
        self.infrastructure_failure_rpc_provider_domains.pop(vault_id, None)
        self.infrastructure_failure_rpc_proxy_failures.pop(vault_id, None)

    def _record_failure(
        self,
        spec: VaultSpec,
        vault: Any,
        pair: TradingPairIdentifier | None,
        previous: TradingPosition | None,
        error: Exception,
        *,
        detail: str | None = None,
        original_trade_ids: set[int],
        phase: str,
        halted: bool = False,
    ) -> None:
        """Persist one protocol, adapter or balance failure and its output row."""

        if halted:
            logger.exception("Vault test halted for %s", spec.as_string_id())
        else:
            logger.exception("Vault test failed for %s", spec.as_string_id())

        diagnostic_pair = pair or create_vault_test_diagnostic_pair(
            spec,
            self.runtime.reserve_asset,
            vault,
        )
        detail = redact_vault_test_error_text(detail or error)
        error_state = getattr(error, "vault_test_failure_state", self.state)
        evidence_trade_ids = (
            self.current_attempt.operation_original_trade_ids
            if self.current_attempt
            and self.current_attempt.operation_original_trade_ids is not None
            else original_trade_ids
        )
        failure_operation = get_latest_attempt_vault_operation(
            error_state,
            evidence_trade_ids,
        )
        if failure_operation is not None and self.current_attempt is not None:
            self.current_attempt.operation = failure_operation
        error_data = capture_vault_test_error(
            error,
            state=error_state,
            original_trade_ids=evidence_trade_ids,
            web3config=self.runtime.web3config,
            phase=phase,
        )
        has_reverted_transaction = any(
            transaction.get("status") is False
            for transaction in error_data.get("transactions", [])
        )
        normalised_failure = (
            None if has_reverted_transaction else normalise_vault_flow_failure(error)
        )
        if normalised_failure is None:
            result = classify_vault_test_failure(
                phase=phase,
                error_data=error_data,
            )
            outcome_data = None
        else:
            result, detail, outcome_data = normalised_failure
        source_position_id = self._attach_failure_to_attempt_position(
            spec=spec,
            error_state=error_state,
            result=result,
            detail=detail,
            error_data=error_data,
            outcome_data=outcome_data,
            previous=previous,
        )
        if source_position_id is not None:
            self.store.sync(self.state)
            self._append_result(vault, spec, detail)
            return
        record_attempt_result(
            self.state,
            diagnostic_pair,
            spec,
            simulated=self.auto_simulated,
            result=result,
            detail=detail,
            error=error_data,
            outcome_data=outcome_data,
            source_position_id=previous.position_id if previous else None,
            attempt_id=self.current_attempt.attempt_id
            if self.current_attempt
            else None,
            operation=self.current_attempt.operation if self.current_attempt else None,
            provenance=self.current_attempt.provenance
            if self.current_attempt
            else None,
        )
        self.store.sync(self.state)
        self._append_result(vault, spec, detail)

    def _attach_failure_to_attempt_position(
        self,
        *,
        spec: VaultSpec,
        error_state: State,
        result: str,
        detail: str,
        error_data: dict,
        outcome_data: dict | None,
        previous: TradingPosition | None,
    ) -> int | None:
        """Attach failure evidence to the actual target position when present."""

        assert self.current_attempt is not None
        if self.auto_simulated:
            if error_state is self.state:
                # A simulated preflight failure has no disposable fork position.
                # Never relabel a real or historical simulated position as this
                # attempt; create a fresh diagnostic result instead.
                return None
            position_ids = {
                position.position_id
                for position in error_state.portfolio.get_all_positions()
                if position.position_id
                not in self.current_attempt.original_position_ids
            }
            close_simulated_positions(
                error_state,
                vault_spec=spec,
                position_ids=position_ids,
                result=result,
                phase=self.current_attempt.phase,
                detail=detail,
                outcome_data=outcome_data,
                attempt_id=self.current_attempt.attempt_id,
                operation=self.current_attempt.operation,
                provenance=self.current_attempt.provenance,
            )
            merge_simulated_attempt(
                source_state=error_state,
                target_state=self.state,
                original_position_ids=self.current_attempt.original_position_ids,
                original_trade_ids=self.current_attempt.original_trade_ids,
            )
            target_position = get_vault_trade_position(
                self.state,
                spec,
                simulated=True,
                position_ids=position_ids,
            )
        else:
            target_position = get_vault_trade_position(
                self.state,
                spec,
                simulated=False,
                trade_ids={
                    trade.trade_id
                    for trade in self.state.portfolio.get_all_trades()
                    if trade.trade_id not in self.current_attempt.original_trade_ids
                },
            )

        if target_position is None:
            return None

        stamp_position_vault_test_attempt(
            target_position,
            spec,
            simulated=self.auto_simulated,
            phase=self.current_attempt.phase,
            result=result,
            detail=detail,
            outcome_data=outcome_data,
            attempt_id=self.current_attempt.attempt_id,
            operation=self.current_attempt.operation,
            provenance=self.current_attempt.provenance,
        )
        target_position.other_data["vault_test_attempt"]["error"] = error_data
        if previous is not None:
            target_position.other_data["vault_test_attempt"]["previous_position_id"] = (
                previous.position_id
            )
        return target_position.position_id

    def _record_terminal_result(
        self,
        attempt: VaultAttempt,
        alarm: SimulatedAttemptAlarm,
        *,
        result: str,
        detail: str | None = None,
        outcome_data: dict | None = None,
        source_position_id: int | None = None,
    ) -> None:
        """Persist a non-exception terminal diagnostic for one prepared vault."""

        alarm.disarm()
        record_attempt_result(
            self.state,
            attempt.pair,
            attempt.spec,
            simulated=self.auto_simulated,
            result=result,
            detail=detail,
            outcome_data=outcome_data,
            source_position_id=source_position_id,
            attempt_id=self.current_attempt.attempt_id
            if self.current_attempt
            else None,
            operation=self.current_attempt.operation if self.current_attempt else None,
            provenance=self.current_attempt.provenance
            if self.current_attempt
            else None,
        )
        self.store.sync(self.state)
        self._append_result(attempt.vault, attempt.spec, detail)

    def _record_missing_vault(self, spec: VaultSpec) -> None:
        """Persist a requested vault id absent from the downloaded universe."""

        detail = "Vault not in downloaded universe"
        pair = create_vault_test_diagnostic_pair(spec, self.runtime.reserve_asset)
        record_attempt_result(
            self.state,
            pair,
            spec,
            simulated=self.auto_simulated,
            result="metadata_failed",
            detail=detail,
            attempt_id=uuid.uuid4().hex,
            provenance=self.runtime.get_provenance(),
        )
        self.store.sync(self.state)
        self._append_result(None, spec, detail)

    def _restore_simulated_attempt(
        self,
        spec: VaultSpec,
        fork_snapshots: dict,
    ) -> None:
        """Revert fork mutations and request replacement if restoration fails."""

        try:
            restore_simulated_snapshots(self.runtime.web3config, fork_snapshots)

            # Wallets outlive an attempt, but the revert undid the transactions
            # they counted. Lowering a counter is only safe on a reverted fork.
            web3config = self.runtime.web3config
            for chain_id, hot_wallet in web3config.hot_wallets.items():
                hot_wallet.current_nonce = None
                hot_wallet.sync_nonce(web3config.get_connection(chain_id))
        except BaseException as cleanup_error:
            if self.auto_simulated and is_simulated_infrastructure_failure(
                cleanup_error
            ):
                self.restart_requested = cleanup_error
                logger.warning(
                    "Discarding Anvil generation after snapshot restoration failed for %s: %s",
                    spec.as_string_id(),
                    cleanup_error,
                )
            else:
                raise

    def _is_resuming_bridge_out(self, attempt: VaultAttempt) -> bool:
        """Return true when a settled CCTP bridge should fund the deposit."""

        if attempt.previous is None or attempt.bridge_position is None:
            return False
        phase = attempt.previous.other_data.get("vault_test_attempt", {}).get("phase")
        return (
            phase == "bridge_out_pending"
            and attempt.bridge_position.get_available_bridge_capital() > 0
        )

    @staticmethod
    def _find_in_transit_trade(
        bridge_position: TradingPosition | None,
    ):
        """Return the first unfinished CCTP trade on a bridge position."""

        if bridge_position is None:
            return None
        return next(
            (
                trade
                for trade in bridge_position.trades.values()
                if trade.get_status() == TradeStatus.cctp_in_transit
            ),
            None,
        )

    def _append_result(
        self,
        vault: Any,
        spec: VaultSpec,
        detail: str | None = None,
        *,
        deposit_skip: str | None = None,
    ) -> None:
        """Append a position result or a report-only deposit skip."""

        position = None if deposit_skip else get_latest_vault_position(self.state, spec)
        attempt = position.other_data.get("vault_test_attempt", {}) if position else {}
        detail = detail or attempt.get("detail")
        if detail:
            detail = " ".join(str(detail).split())
            if len(detail) > 160:
                detail = detail[:157] + "..."

        self.rows.append(
            {
                "vault id": spec.as_string_id(),
                "vault": getattr(vault, "name", spec.vault_address),
                "chain": getattr(
                    getattr(vault, "chain_id", None),
                    "get_name",
                    lambda: str(spec.chain_id),
                )(),
                "protocol": getattr(vault, "protocol_name", "unknown"),
                "mode": self.mode,
                "status": "skipped" if deposit_skip else get_vault_test_status(position),
                "operation": "deposit" if deposit_skip else attempt.get("operation"),
                "phase": attempt.get("phase"),
                "result": deposit_skip or attempt.get("result"),
                "attempt": attempt.get("attempt_id"),
                "position": position.position_id if position else None,
                "detail": detail,
            }
        )
