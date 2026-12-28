"""Unified vault closure decisions for strategies, pricing and charts.

``is_vault_closed`` identifies a closed operation, not permanent shutdown.
``can_interact_with_vault`` applies strategy policy to the same assessment. Use ``get_vault_closure``
for the distinction between a known closure, a policy block and unknown state.
Neither a chart nor a strategy should interpret raw ERC-4626 maxima itself.

The historical provider owns as-of selection and original evidence clocks.
Live providers own protocol adapters, account permissions and position lockups.
This module owns historical interpretation and the common decision interface.
See ``docs/vault-closure.md`` for the evidence, limitations and extension contract.

Evidence and earlier fixes:

- https://github.com/tradingstrategy-ai/trade-executor/pull/1622#issuecomment-5236615753
- https://github.com/tradingstrategy-ai/trade-executor/pull/1542
- https://github.com/tradingstrategy-ai/trade-executor/pull/1570
- https://github.com/tradingstrategy-ai/trade-executor/pull/1612
- https://github.com/tradingstrategy-ai/trade-executor/pull/1670
- https://github.com/tradingstrategy-ai/trade-executor/pull/1671
- https://github.com/tradingstrategy-ai/getting-started/pull/40
- https://github.com/tradingstrategy-ai/getting-started/pull/52
- https://github.com/morpho-org/vault-v2#erc-4626-compliance
- https://eips.ethereum.org/EIPS/eip-7540#request-lifecycle
"""

import datetime

from eth_defi.erc_4626.scan import DEPOSIT_PERMISSION_READ_EXCEPTIONS
from eth_defi.vault.exception import UnsupportedVaultProtocol
from collections.abc import Mapping
from dataclasses import dataclass
from decimal import Decimal
from typing import Literal

import pandas as pd
from eth_defi.erc_4626.core import ERC4626Feature
from eth_defi.hyperliquid.vault import classify_hyperliquid_vault_deposit
from eth_defi.vault.deposit_admission import (
    DepositAdmission, GuardAdmissionOutcome, GuardDepositAdmission, GuardEvidenceScope, VenueDepositPreflight,
)
from eth_defi.vault.deposit_redeem import DepositAcceptanceStatus, VaultFlowUnavailable
from tradingstrategy.alternative_data.vault import HYPERCORE_DEPOSIT_STATE_CUTOFF

from tradeexecutor.state.identifier import TradingPairIdentifier
from tradeexecutor.strategy.vault_protocol.hyperliquid import permanent_deposit_closure_reason
from tradeexecutor.strategy.redemption import (
    DepositBlockReason, DepositCheckResult, DepositCheckStage, VaultClosureOutcome,
    RedemptionBlockReason, RedemptionCheckResult, RedemptionCheckStage,
)


BACKTEST_ALWAYS_OPEN_DEPOSIT_FEATURES = {
    ERC4626Feature.lagoon_like, ERC4626Feature.morpho_v2_like,
    ERC4626Feature.yearn_v3_like,
}
BACKTEST_ALWAYS_OPEN_DEPOSIT_PROTOCOLS = {"lagoon-finance", "yearn"}


@dataclass(frozen=True, slots=True)
class VaultClosure:
    """Evidence and the resulting operation decision, kept deliberately separate."""

    #: Whether the requested operation must be refused under the chosen policy.
    blocked: bool
    #: ``unknown`` is not evidence of either open or closed admission.
    status: VaultClosureOutcome
    #: Historical sample, manual override, synthetic schedule, assumption or adapter.
    source: str
    #: Stable explanation, independent of human-readable message text.
    reason: str | None = None
    message: str | None = None
    #: Reported amount; positive caps do not implement amount-aware sizing here.
    max_amount: Decimal | float | None = None

    def __post_init__(self):
        if not isinstance(self.status, VaultClosureOutcome):
            raise TypeError("Vault closure status must be a VaultClosureOutcome")

    def as_deposit_check(self, vault, timestamp=None, stage=DepositCheckStage.unknown) -> DepositCheckResult:
        """Preserve the existing serialisable deposit-check API."""
        codes = {
            **{reason.value: reason for reason in DepositBlockReason},
            "window_closed": DepositBlockReason.deposit_window_closed,
            "explicit_closed": DepositBlockReason.vault_deposits_closed,
            "permanently_closed": DepositBlockReason.vault_deposits_closed,
            "capacity_zero": DepositBlockReason.vault_max_deposit_zero,
            "strategy_capacity": DepositBlockReason.vault_max_deposit_zero,
        }
        return DepositCheckResult(
            timestamp=timestamp, stage=stage, can_deposit=not self.blocked,
            pair_ticker=vault.get_ticker() if vault else None,
            vault_address=vault.pool_address if vault else None,
            max_deposit=float(self.max_amount) if self.max_amount is not None else None,
            reason_code=codes.get(self.reason, DepositBlockReason.unknown) if self.blocked else None,
            message=self.message,
            evidence_status=self.status, evidence_source=self.source, evidence_reason=self.reason,
        )


def _present(value) -> bool:
    return value is not None and not pd.isna(value)


def get_manual_deposit_closure(vault: TradingPairIdentifier) -> VaultClosure | None:
    """Resolve an operator-specified deposit closure before provider assumptions.

    The source remains a manual override even if historical/live fields claim
    open admission. This does not assess redemption permission or remove data.
    """
    reason = permanent_deposit_closure_reason(vault)
    if reason is not None:
        return VaultClosure(True, VaultClosureOutcome.closed, "manual_override",
                            "permanently_closed", reason, max_amount=0)
    return None


def _is_backtesting_always_open_protocol(pair) -> bool:
    """Compatibility helper for the documented missing-admission-history policy."""
    feature_getter = getattr(pair, "get_vault_features", None)
    protocol_getter = getattr(pair, "get_vault_protocol", None)
    features = feature_getter() if callable(feature_getter) else None
    protocol = protocol_getter() if callable(protocol_getter) else None
    return bool(features and features & BACKTEST_ALWAYS_OPEN_DEPOSIT_FEATURES) or protocol in BACKTEST_ALWAYS_OPEN_DEPOSIT_PROTOCOLS


def is_vault_closed(vault: TradingPairIdentifier | VaultClosure, **kwargs) -> bool:
    """Is the requested operation known closed (including an explicit schedule)?

    A policy block or missing evidence does not establish a vault closure.
    Strategies must use :func:`can_interact_with_vault` for execution permission.
    Keyword arguments are the explicit options of :func:`get_vault_closure`;
    unknown arguments fail rather than silently disabling checks. Inspect the
    assessment's source to distinguish assumed schedules from observations.
    """
    if isinstance(vault, VaultClosure):
        if kwargs:
            raise ValueError("A captured assessment cannot be combined with query options")
        return vault.status is VaultClosureOutcome.closed
    return get_vault_closure(vault, **kwargs).status is VaultClosureOutcome.closed


def can_interact_with_vault(vault: TradingPairIdentifier | VaultClosure, **kwargs) -> bool:
    """May the strategy perform a deposit or redemption under its chosen policy?

    This is the strategy-facing counterpart of :func:`is_vault_closed`.
    Both consume the same :class:`VaultClosure` assessment. Interaction can be
    refused because of a leader-share policy, a mandatory account lockup or
    missing fresh HyperCore permission without proving a global closure.

    Use ``operation="deposit"`` or ``operation="redemption"`` and pass the
    decision's ``pricing_model``, ``timestamp`` and redemption ``position``.
    All keyword-only controls are documented by :func:`get_vault_closure`.
    Pass a captured :class:`VaultClosure` as the first argument to reuse it
    without another query. Do not combine a captured assessment with kwargs.
    This checks admission only; amount sizing, approvals, funding, transaction
    simulation and execution-time revalidation remain the execution layer's job.
    """
    if isinstance(vault, VaultClosure):
        if kwargs:
            raise ValueError("A captured assessment cannot be combined with query options")
        return not vault.blocked
    return not get_vault_closure(vault, **kwargs).blocked


def get_vault_closure(
    vault: TradingPairIdentifier,
    *,
    timestamp: datetime.datetime | None = None,
    operation: Literal["deposit", "redemption"] = "deposit",
    pricing_model=None,
    historical_state: Mapping | None = None,
    window_override=None,
    deposit_check: DepositCheckResult | None = None,
    position=None,
    include_strategy_policy: bool = True,
    unknown_is_closed: bool | None = None,
    trust_protocol_state: bool = False,
    apply_hypercore_cutoff: bool = True,
) -> VaultClosure:
    """Interpret one operation using the same rule for execution and reporting.

    :param vault: Engine vault pair identity; never infer protocol from its name.
    :param timestamp: Naive UTC decision time. Providers select evidence at or before it.
    :param operation: Deposit or redemption; these are independent permissions.
    :param pricing_model: Preferred route for strategies/charts. Historical models
        supply fresh state; live models retain owner/position-aware adapters.
    :param historical_state: Already freshness-checked historical observation.
        Direct callers must not pass future, stale or timestamp-refreshed data.
    :param window_override: Explicit synthetic schedule, taking precedence over history.
    :param deposit_check: Reuse an existing live/alpha-model deposit result.
        Accepts policy controls only, not a replacement timestamp, position or
        historical-only control. Recorded enum evidence survives serialisation.
    :param position: Position context for live redemption lockups and liquidity.
    :param include_strategy_policy: Include known policy blocks, such as HyperCore's
        leader-share amount limit, in the returned boolean. Evidence status is retained.
        This cannot waive mandatory live account lockups or owner-specific limits.
    :param unknown_is_closed: Override unknown admission policy; ``None`` preserves
        the existing model defaults. Unknown remains labelled unknown either way.
    :param trust_protocol_state: Opt into an independently verified, protocol-specific
        historical admission field for Lagoon/Morpho V2/Yearn. False by default.
    :param apply_hypercore_cutoff: Retain HyperCore's pre-collection assumed-open
        period and later fail-closed unknowns. Disable only for explicitly scoped
        field-classification compatibility callers, not strategy decisions.
    :return: Decision plus evidence status; no transaction is submitted.
    """
    if operation not in ("deposit", "redemption"):
        raise ValueError(f"Unsupported vault operation: {operation}")
    if timestamp is not None and timestamp.tzinfo is not None:
        raise ValueError("Vault closure checks require naive UTC timestamps")
    routes = sum(x is not None for x in (pricing_model, deposit_check))
    if routes > 1 or (routes and (historical_state is not None or window_override is not None)):
        raise ValueError("Supply exactly one vault closure input route")
    if deposit_check is not None:
        if operation != "deposit":
            raise ValueError("A deposit check cannot classify redemptions")
        if timestamp is not None or position is not None or trust_protocol_state or not apply_hypercore_cutoff:
            raise ValueError("A captured deposit check accepts only policy controls")
    provider_getter = getattr(type(pricing_model), "get_vault_closure", None) if pricing_model is not None else None
    if pricing_model is not None and provider_getter is None and (trust_protocol_state or not apply_hypercore_cutoff):
        raise ValueError("Historical-only controls require a historical pricing provider")
    # Operator-specified permanent closures must beat pre-collection assumptions,
    # synthetic windows, captured open checks and permissive unknown policies.
    if operation == "deposit":
        manual = get_manual_deposit_closure(vault)
        if manual is not None:
            return manual
    if deposit_check is not None:
        return _from_deposit_check(deposit_check, include_strategy_policy, unknown_is_closed)
    if pricing_model is not None:
        # Providers opt into the assessment interface through a class method.
        # Other providers retain the existing structured-check interface.
        if provider_getter is not None:
            return pricing_model.get_vault_closure(
                timestamp, vault, operation=operation, position=position,
                include_strategy_policy=include_strategy_policy,
                unknown_is_closed=unknown_is_closed, trust_protocol_state=trust_protocol_state,
                apply_hypercore_cutoff=apply_hypercore_cutoff,
            )
        # Native live providers retain their actual owner, exchange permission,
        # guard whitelist and lockup checks. Never replace them with maxDeposit.
        if operation == "deposit":
            result = pricing_model.check_deposit(timestamp, vault)
            return _from_deposit_check(result, include_strategy_policy, unknown_is_closed)
        result = pricing_model.check_redemption(timestamp, vault, position=position)
        return _from_redemption_check(result, unknown_is_closed)

    state = historical_state if historical_state is not None else {}
    is_deposit = operation == "deposit"
    # HYPE++ (Arbitrum 0x75288264fdfea8ce68e6d852696ab1ce2f3e5004): on
    # 2026-10-27 isFunding=false, but today's phase must never be backfilled.
    # NB04/NB05 explicitly supply an assumed schedule. PR #1570 requires this
    # override to win, and PR #1612 permits queue parking only for explicit windows.
    if window_override is not None:
        method = window_override.is_deposit_open if is_deposit else window_override.is_redemption_open
        blocked = timestamp is not None and not method(timestamp)
        return VaultClosure(blocked, VaultClosureOutcome.closed if blocked else VaultClosureOutcome.open, "synthetic_schedule",
                            "window_closed" if blocked else None,
                            f"Vault {operation}s closed by backtest window override" if blocked else None)

    native_getter = getattr(vault, "is_hyperliquid_vault", None)
    native = callable(native_getter) and native_getter()
    if is_deposit and native and apply_hypercore_cutoff:
        # PR #1660: the pre-collection period is an explicit assumption. Do not
        # label it observed open. PR #1670 preserves original permission clocks;
        # freshness must have been checked by the provider before arriving here.
        if timestamp is None:
            raise ValueError("Historical HyperCore deposit checks require a timestamp")
        if timestamp < HYPERCORE_DEPOSIT_STATE_CUTOFF:
            return VaultClosure(bool(unknown_is_closed), VaultClosureOutcome.unknown, "pre_collection_assumption",
                                "missing_history", "HyperCore admission assumed before reliable collection")

    if is_deposit and not trust_protocol_state and _is_backtesting_always_open_protocol(vault):
        # PR #1622 audited observations dated 2026-08-05 and corrected three bugs:
        # - Lagoon Syntropia Core (Ethereum 0x1b2cb79a4564206f53ba80b4d780f251b4ae6765)
        #   and Boosted (0x8df3deba711ae4a9af16cbca5e4fbb1402f036d5): ERC-7540
        #   maxDeposit counts settled claims, NOT acceptance of new requests.
        #   Rechecked 2026-10-27: zero maxima, unpaused, permissionless, request allowed.
        # - Morpho V2 Api3 dCOMP (0x36cfe1568461e499391ef0a555300f1ae2da2439)
        #   and Alpha Forex (0x153bd1abe60104bd46aa05a27fa12d1346d64a57): maxima
        #   deliberately always zero; actual gates/transaction decide admission.
        # - Yearn Chimi USDC (Base 0xcb2f26898c0893c0bdd5cf76417cf9b2258af0ed)
        #   and Turbo (0x0c352ab624313ae28ed4073dc5d469eb36e164c6): address(0)
        #   returns zero even while a real receiver has positive capacity.
        # Preserve the existing backtest assumption, but expose UNKNOWN, not OPEN.
        # Live checks below use actual request/access/owner-aware protocol adapters.
        return VaultClosure(bool(unknown_is_closed), VaultClosureOutcome.unknown, "protocol_assumption",
                            "unsupported_admission_history", "Generic historical fields do not establish deposit admission")

    flag_name, cap_name = ("deposits_open", "max_deposit") if is_deposit else ("redemption_open", "max_redeem")
    flag, cap = state.get(flag_name), state.get(cap_name)
    flag_known = _present(flag) and flag != -1
    cap = Decimal(str(cap)) if _present(cap) else None
    if not is_deposit and not trust_protocol_state and _is_backtesting_always_open_protocol(vault):
        # ERC-7540 maxRedeem describes claimable requests; Morpho V2 always
        # returns zero, and Yearn's zero-address maxRedeem has no owned shares.
        # None establishes a vault-wide redemption closure. Retain an explicit
        # redemption permission flag if present, but discard this generic cap.
        # Account lockups and actual payout liquidity remain live adapter checks.
        cap = None
    reason = state.get("deposit_closed_reason" if is_deposit else "redemption_closed_reason")
    reason = reason if isinstance(reason, str) and reason else None
    if is_deposit and native and apply_hypercore_cutoff and not flag_known:
        return VaultClosure(True if unknown_is_closed is None else unknown_is_closed, VaultClosureOutcome.unknown, "historical_state",
                            "missing_history", "HyperCore deposit availability is missing, unknown, or stale in historical data")
    if flag_known and flag == 0:
        return VaultClosure(True, VaultClosureOutcome.closed, "historical_state", "explicit_closed",
                            reason or f"Vault {operation}s closed in historical data", cap)
    if cap == 0:
        # HyperCore BitRocket, HYPErQuantum4 and Cold Process were all OPEN on
        # 2026-10-27, but our <5.5% leader-share safety policy set max_deposit=0.
        # PR #1671 explicitly preserves this amount restriction WITHOUT changing
        # exchange permission. Do not claim the exchange itself closes deposits.
        if is_deposit and native:
            return VaultClosure(include_strategy_policy, VaultClosureOutcome.policy_blocked, "historical_state", "strategy_capacity",
                                reason or "Recorded HyperCore deposit amount restricted by trading policy", cap)
        # Other protocols still honour actual zero capacity. Do not universally
        # ignore zeros: HYPE++, Earn ctUSD and Blackhole can have real restrictions.
        # A zero redemption cap is the historical model's operation restriction;
        # it is not proof of permanent shutdown or a new deposit restriction.
        return VaultClosure(True, VaultClosureOutcome.closed, "historical_state", "capacity_zero",
                            reason or f"Historical vault {operation} capacity was zero", cap)
    if not flag_known and cap is None:
        return VaultClosure(bool(unknown_is_closed), VaultClosureOutcome.unknown, "historical_state", "missing_history")
    return VaultClosure(False, VaultClosureOutcome.open, "historical_state", max_amount=cap)


def _from_deposit_check(result: DepositCheckResult, include_strategy_policy: bool, unknown_is_closed: bool | None) -> VaultClosure:
    """Adapt captured evidence without another API call or duplicate protocol rules."""
    reason = result.reason_code.value if result.reason_code else None
    source = "live_adapter"
    if result.evidence_status is not None:
        # Backtest/structured assessments survive serialisation. A policy cap
        # must not become a venue closure when AlphaModel reuses its check.
        status = result.evidence_status
        source = result.evidence_source
        reason = result.evidence_reason
    elif result.reason_code is DepositBlockReason.unknown:
        status = VaultClosureOutcome.unknown
    elif result.can_deposit:
        # Legacy live adapters sometimes allow a missing owner/cap by default.
        # Keep that execution decision, but do not invent positive evidence.
        status = VaultClosureOutcome.open if result.max_deposit is not None or result.used_vault_info is not None else VaultClosureOutcome.unknown
    elif result.reason_code is DepositBlockReason.vault_max_deposit_zero:
        status = VaultClosureOutcome.account_restricted
        info = result.used_vault_info
        if info is not None:
            # Reuse eth-defi's HLP-parent and leader-share rules, including the
            # conservative threshold; do not maintain another copy here.
            permission = classify_hyperliquid_vault_deposit(
                is_closed=info.is_closed, allow_deposits=info.allow_deposits,
                relationship_type=info.relationship_type or "unknown",
                leader_fraction=info.leader_fraction,
            )
            if permission.deposits_open is True and permission.max_deposit == 0:
                status = VaultClosureOutcome.policy_blocked
    elif result.reason_code is DepositBlockReason.deposit_request_unavailable:
        # An owner-specific request refusal can be a whitelist/account limit.
        # It does not by itself establish a global closed window.
        status = VaultClosureOutcome.account_restricted
    else:
        status = VaultClosureOutcome.closed
    blocked = not result.can_deposit
    if status is VaultClosureOutcome.policy_blocked and not include_strategy_policy:
        blocked = False
    if status is VaultClosureOutcome.unknown and unknown_is_closed is not None:
        blocked = unknown_is_closed
    return VaultClosure(blocked, status, source, reason, result.message, result.max_deposit)


def _from_redemption_check(result: RedemptionCheckResult, unknown_is_closed: bool | None) -> VaultClosure:
    """Retain live account restrictions even when optional trading policy is off."""
    reason = result.reason_code
    if reason in (RedemptionBlockReason.safe_address_unavailable, RedemptionBlockReason.user_equity_fetch_failed):
        status = VaultClosureOutcome.unknown
    elif reason in (RedemptionBlockReason.user_lockup_not_expired, RedemptionBlockReason.vault_max_withdrawable_zero):
        # HyperCore account lockups and maxWithdrawable do not prove the venue
        # closed. PR #1542/#1671 distinguish account liquidity from admission.
        # Neither policy nor unknown-state overrides may waive a real lockup.
        status = VaultClosureOutcome.account_restricted
    elif reason is RedemptionBlockReason.redemption_window_closed:
        status = VaultClosureOutcome.closed
    elif result.can_redeem:
        status = VaultClosureOutcome.open if result.max_redemption is not None else VaultClosureOutcome.unknown
    else:
        # Base live pricing can return zero maxRedeem for an empty owner balance.
        status = VaultClosureOutcome.account_restricted
    blocked = not result.can_redeem
    if status is VaultClosureOutcome.unknown and unknown_is_closed is not None:
        blocked = unknown_is_closed
    return VaultClosure(blocked, status, "live_adapter", reason.value if reason else None, result.message, result.max_redemption)


def is_backtesting_deposit_open(pair, deposits_open, max_deposit):
    """Compatibility wrapper for callers that already selected their historical scope."""
    return can_interact_with_vault(pair, historical_state={"deposits_open": deposits_open, "max_deposit": max_deposit},
                               apply_hypercore_cutoff=False)


def check_backtesting_deposit(*, timestamp, pair, deposits_open, max_deposit, closed_reason, stage):
    """Compatibility wrapper; admission interpretation lives in get_vault_closure."""
    result = get_vault_closure(pair, timestamp=timestamp,
        historical_state={"deposits_open": deposits_open, "max_deposit": max_deposit, "deposit_closed_reason": closed_reason},
        apply_hypercore_cutoff=False)
    return result.as_deposit_check(pair, timestamp, stage)


def get_live_max_deposit(
    vault,
    owner: str | None,
) -> Decimal | None:
    """Read owner-scoped live deposit capacity through the vault adapter."""
    if owner is None:
        return None
    deposit_manager = vault.get_deposit_manager()
    if not deposit_manager.has_synchronous_deposit():
        return None
    raw_amount = deposit_manager.fetch_depositable_raw_assets(owner)
    if raw_amount is None:
        return None
    return vault.denomination_token.convert_to_decimals(raw_amount)


def _fetch_live_deposit_closed_reason(vault, deposit_manager, owner: str) -> str | None:
    """Ask the adapter for a global closure before using the generic vault hook."""
    fetch_global_closure = getattr(deposit_manager, "fetch_global_deposit_closure_reason", None)
    if callable(fetch_global_closure):
        return fetch_global_closure(owner)
    return vault.fetch_deposit_closed_reason()


def check_live_deposit(
    *,
    timestamp: datetime.datetime | None,
    pair: TradingPairIdentifier,
    vault,
    owner: str | None,
    stage: DepositCheckStage,
    require_permissionless: bool = False,
) -> DepositCheckResult:
    """Check live vault admission through its ``DepositManager`` adapter.

    The adapter owns the protocol-specific request gate and owner-scoped limit
    read. This deliberately does not call raw ERC-4626 ``maxDeposit`` because
    several supported protocols use it as a non-capacity signal.
    """
    manual = get_manual_deposit_closure(pair)
    if manual is not None:
        return manual.as_deposit_check(pair, timestamp, stage)
    result = DepositCheckResult(
        timestamp=timestamp,
        stage=stage,
        pair_ticker=pair.get_ticker(),
        vault_address=pair.pool_address,
    )
    # A support exclusion blocks every new deposit, even without a custody owner
    # or an opt-in permissionless check; it is not a temporary deposit closure.
    # VaultMorpho case: https://github.com/tradingstrategy-ai/web3-ethereum-defi/pull/1782
    unsupported_reason = getattr(vault, "unsupported_protocol_reason", None)
    if isinstance(unsupported_reason, str) and unsupported_reason:
        result.can_deposit = False
        result.reason_code = DepositBlockReason.deposit_request_unavailable
        result.evidence_status = VaultClosureOutcome.policy_blocked
        result.evidence_source = UNSUPPORTED_PROTOCOL_SOURCE
        result.message = unsupported_reason
        return result

    if require_permissionless:
        if owner is None:
            result.can_deposit = False
            result.reason_code = DepositBlockReason.unknown
            result.message = "Cannot inspect route permission without custody owner"
            return result
        try:
            allowed = vault.is_permissionless(owner)
        except UnsupportedVaultProtocol as error:
            result.can_deposit = False
            result.reason_code = DepositBlockReason.deposit_request_unavailable
            result.evidence_status = VaultClosureOutcome.policy_blocked
            result.evidence_source = UNSUPPORTED_PROTOCOL_SOURCE
            result.message = str(error)
            return result
        except DEPOSIT_PERMISSION_READ_EXCEPTIONS as error:
            result.can_deposit = False
            result.reason_code = DepositBlockReason.unknown
            result.message = f"Complete-route permission unknown: {error}"
            return result
        if not allowed:
            result.can_deposit = False
            result.reason_code = DepositBlockReason.deposit_request_unavailable
            result.evidence_status = VaultClosureOutcome.account_restricted
            result.evidence_source = "adapter_permission_policy"
            result.evidence_reason = "Required deposit or exit route is permissioned"
            result.message = result.evidence_reason
            return result

    deposit_manager = vault.get_deposit_manager()

    if owner is None:
        if not deposit_manager.has_synchronous_deposit():
            result.can_deposit = False
            # Missing account context is uncertainty, not an observed closed vault.
            result.reason_code = DepositBlockReason.unknown
            result.message = "Cannot resolve owner address for asynchronous vault deposit request check"
        return result

    try:
        can_create_request = deposit_manager.can_create_deposit_request(owner)
    except UnsupportedVaultProtocol as error:
        result.can_deposit = False
        result.reason_code = DepositBlockReason.deposit_request_unavailable
        result.evidence_status = VaultClosureOutcome.policy_blocked
        result.evidence_source = UNSUPPORTED_PROTOCOL_SOURCE
        result.message = str(error)
        return result
    except NotImplementedError:
        can_create_request = None
    except VaultFlowUnavailable as error:
        result.can_deposit = False
        # An unsupported/unavailable adapter flow is not proof of closure.
        result.reason_code = DepositBlockReason.unknown
        result.message = str(error)
        return result

    if can_create_request is False:
        result.can_deposit = False
        result.reason_code = DepositBlockReason.deposit_request_unavailable
        result.message = "Vault deposit manager does not currently accept a deposit request"
        return result

    try:
        closed_reason = _fetch_live_deposit_closed_reason(vault, deposit_manager, owner)
    except UnsupportedVaultProtocol as error:
        result.can_deposit = False
        result.reason_code = DepositBlockReason.deposit_request_unavailable
        result.evidence_status = VaultClosureOutcome.policy_blocked
        result.evidence_source = UNSUPPORTED_PROTOCOL_SOURCE
        result.message = str(error)
        return result
    except VaultFlowUnavailable as error:
        result.can_deposit = False
        # An unsupported/unavailable adapter flow is not proof of closure.
        result.reason_code = DepositBlockReason.unknown
        result.message = str(error)
        return result

    if isinstance(closed_reason, str) and closed_reason:
        result.can_deposit = False
        result.reason_code = DepositBlockReason.vault_deposits_closed
        result.message = closed_reason
        return result

    try:
        max_deposit = get_live_max_deposit(vault, owner)
    except UnsupportedVaultProtocol as error:
        result.can_deposit = False
        result.reason_code = DepositBlockReason.deposit_request_unavailable
        result.evidence_status = VaultClosureOutcome.policy_blocked
        result.evidence_source = UNSUPPORTED_PROTOCOL_SOURCE
        result.message = str(error)
        return result
    except VaultFlowUnavailable as error:
        result.can_deposit = False
        # An unsupported/unavailable adapter flow is not proof of closure.
        result.reason_code = DepositBlockReason.unknown
        result.message = str(error)
        return result

    result.max_deposit = float(max_deposit) if max_deposit is not None else None
    if max_deposit is not None and max_deposit <= 0:
        result.can_deposit = False
        result.reason_code = DepositBlockReason.vault_max_deposit_zero
        result.message = "Vault reports zero maxDeposit capacity for this owner"
    return result


@dataclass(frozen=True, slots=True)
class DepositAdmissionChecks:
    """Live venue and guard verdicts for one candidate deposit.

    Returned by
    :py:meth:`tradeexecutor.ethereum.vault.vault_live_pricing.VaultPricing.check_deposit_admission`
    and combined by
    :py:meth:`tradeexecutor.strategy.pandas_trader.position_manager.PositionManager.check_vault_deposit`.
    """

    #: The vault's own deposit preflight, mapped to the framework result.
    venue: DepositCheckResult

    #: The guard's verdict; ``None`` when custody has no guard, e.g. a hot wallet.
    guard: DepositCheckResult | None

    #: Raw eth-defi evidence for diagnostics; ``None`` when the read itself failed.
    admission: DepositAdmission | None


#: ``evidence_source`` for a refusal or pass from the vault's own deposit preflight.
ADAPTER_PREFLIGHT_SOURCE = "adapter_preflight"

#: ``evidence_source`` for a protocol or deployment the adapter does not support.
UNSUPPORTED_PROTOCOL_SOURCE = "unsupported_protocol"

#: ``evidence_source`` for the Lagoon Safe's ``TradingStrategyModuleV0`` verdict.
LAGOON_GUARD_SOURCE = "lagoon_guard"

#: ``evidence_source`` for a HyperCore vault missing from the Lagoon deployment record.
LAGOON_GUARD_RECORD_SOURCE = "lagoon_guard_record"

#: Deposit manager answers that restrict this account whatever the amount.
_ACCOUNT_RESTRICTED_STATUSES = {
    DepositAcceptanceStatus.whitelisting_required,
    DepositAcceptanceStatus.admission_rejected,
    DepositAcceptanceStatus.request_pending,
}


def deposit_check_from_venue_preflight(
    preflight: VenueDepositPreflight,
    *,
    pair: TradingPairIdentifier,
    timestamp: datetime.datetime | None,
    stage: DepositCheckStage,
    planned_amount: bool,
    denomination_decimals: int,
) -> DepositCheckResult:
    """Turn the vault's own deposit preflight into the framework's deposit check.

    The preflight is the same ``create_deposit_request()`` execution runs, so a
    refusal here is one execution would raise. The decision follows the deposit
    manager's typed :py:class:`~eth_defi.vault.deposit_redeem.DepositAcceptanceStatus`;
    its value is kept in ``evidence_reason``, so a pause stays distinguishable
    from a closure. Adapter-specific strings are never interpreted.

    Without a planned amount the caller probed with a placeholder. An
    amount-dependent refusal or an unexplained adapter refusal from a probe is
    recorded as unknown evidence and does not refuse, because the adapter may
    have previewed an amount the strategy will never send. Zero capacity
    refuses in both cases. A planned amount above a positive capacity refuses
    and reports the capacity in ``max_deposit``: nothing downstream resizes
    the buy, so execution would raise the same refusal.

    ``below_minimum`` never refuses here:
    :py:meth:`tradeexecutor.ethereum.vault.vault_live_pricing.VaultPricing.check_vault_trade_minimum`
    owns minimums after sizing.

    Called by
    :py:meth:`tradeexecutor.ethereum.vault.vault_live_pricing.VaultPricing.check_deposit_admission`.

    :param preflight: eth-defi preflight outcome.
    :param pair: Vault pair checked.
    :param timestamp: Logical decision timestamp.
    :param stage: Decision stage recorded with the result.
    :param planned_amount: Whether the preflight used the strategy's planned amount.
    :param denomination_decimals: Denomination-token decimals, used to report
        capacity in USD for these stablecoin-denominated vaults.
    :return: Deposit check with ``evidence_source`` set to ``adapter_preflight``
        or ``unsupported_protocol``.
    """
    status = preflight.acceptance.status
    result = DepositCheckResult(
        timestamp=timestamp,
        stage=stage,
        pair_ticker=pair.get_ticker(),
        vault_address=pair.pool_address,
        evidence_source=ADAPTER_PREFLIGHT_SOURCE,
        evidence_reason=status.value,
        message=preflight.message,
    )
    if status is DepositAcceptanceStatus.accepted:
        result.evidence_status = VaultClosureOutcome.open
        return result
    if status is DepositAcceptanceStatus.unknown:
        result.can_deposit = False
        result.reason_code = DepositBlockReason.unknown
        result.evidence_status = VaultClosureOutcome.unknown
        return result
    available = preflight.available_raw_amount
    if status is DepositAcceptanceStatus.capacity_limited and available is not None:
        result.max_deposit = float(Decimal(available) / Decimal(10**denomination_decimals))
        if available <= 0:
            result.can_deposit = False
            result.reason_code = DepositBlockReason.vault_max_deposit_zero
            result.evidence_status = VaultClosureOutcome.account_restricted
            return result
    if not planned_amount and (status.amount_dependent or status is DepositAcceptanceStatus.unavailable):
        # A placeholder amount cannot settle an amount-dependent refusal.
        result.evidence_status = VaultClosureOutcome.unknown
        return result
    if status in _ACCOUNT_RESTRICTED_STATUSES:
        result.can_deposit = False
        result.reason_code = DepositBlockReason.deposit_request_unavailable
        result.evidence_status = VaultClosureOutcome.account_restricted
    elif status in (DepositAcceptanceStatus.paused, DepositAcceptanceStatus.closed):
        result.can_deposit = False
        result.reason_code = DepositBlockReason.vault_deposits_closed
        result.evidence_status = VaultClosureOutcome.closed
    elif status is DepositAcceptanceStatus.capacity_limited:
        # The planned amount exceeds the remaining capacity. AlphaModel does not
        # resize a buy to ``max_deposit``, so passing it would only move the
        # refusal to execution. Report the capacity for the next cycle's sizing.
        result.can_deposit = False
        result.reason_code = DepositBlockReason.deposit_request_unavailable
        result.evidence_status = VaultClosureOutcome.account_restricted
    elif status is DepositAcceptanceStatus.below_minimum:
        result.evidence_status = VaultClosureOutcome.unknown
    elif status is DepositAcceptanceStatus.unsupported:
        result.can_deposit = False
        result.reason_code = DepositBlockReason.deposit_request_unavailable
        result.evidence_status = VaultClosureOutcome.policy_blocked
        result.evidence_source = UNSUPPORTED_PROTOCOL_SOURCE
    else:
        result.can_deposit = False
        result.reason_code = DepositBlockReason.unknown
        result.evidence_status = VaultClosureOutcome.unknown
    return result


def deposit_check_from_guard_admission(
    guard: GuardDepositAdmission,
    *,
    pair: TradingPairIdentifier,
    timestamp: datetime.datetime | None,
    stage: DepositCheckStage,
) -> DepositCheckResult:
    """Turn the guard's ``validateCall()`` verdict into the framework's deposit check.

    A denial is an account restriction: the vault may accept deposits, but this
    Safe's module will not send them. Partial evidence, where only the
    approval could be validated, passes with unknown status rather than
    claiming an open route. An unreadable guard refuses.

    Called by
    :py:meth:`tradeexecutor.ethereum.vault.vault_live_pricing.VaultPricing.check_deposit_admission`.

    :param guard: eth-defi guard verdict.
    :param pair: Vault pair checked.
    :param timestamp: Logical decision timestamp.
    :param stage: Decision stage recorded with the result.
    :return: Deposit check with ``evidence_source`` set to ``lagoon_guard``.
    """
    result = DepositCheckResult(
        timestamp=timestamp,
        stage=stage,
        pair_ticker=pair.get_ticker(),
        vault_address=pair.pool_address,
        evidence_source=LAGOON_GUARD_SOURCE,
        evidence_reason=guard.reason,
    )
    if guard.outcome is GuardAdmissionOutcome.denied:
        call = guard.denied_call
        result.can_deposit = False
        result.reason_code = DepositBlockReason.deposit_request_unavailable
        result.evidence_status = VaultClosureOutcome.account_restricted
        result.message = (
            f"Guard {guard.guard_address} refused {guard.reason!r} for call to {call.target} "
            f"selector 0x{bytes(call.selector).hex()}; whitelist the vault on the guard or remove it from selection"
        )
    elif guard.outcome is GuardAdmissionOutcome.unknown:
        result.can_deposit = False
        result.reason_code = DepositBlockReason.unknown
        result.evidence_status = VaultClosureOutcome.unknown
        # Unknown verdicts can carry provider exception text with credentials.
        result.evidence_reason = None
        result.message = f"Guard {guard.guard_address} verdict could not be verified"
    elif guard.scope is GuardEvidenceScope.partial:
        result.evidence_status = VaultClosureOutcome.unknown
        result.message = f"Guard {guard.guard_address} accepts the approval; the deposit request was not built"
    else:
        result.evidence_status = VaultClosureOutcome.open
    return result


def unresolved_guard_deposit_check(
    message: str,
    *,
    pair: TradingPairIdentifier,
    timestamp: datetime.datetime | None,
    stage: DepositCheckStage,
) -> DepositCheckResult:
    """Refuse a deposit whose Lagoon custody or guard could not be determined.

    A Lagoon route without a resolvable guard is a configuration fault, not an
    unguarded account, so it must not pass as one.

    :param message: Why custody or the guard could not be resolved or read.
    :param pair: Vault pair checked.
    :param timestamp: Logical decision timestamp.
    :param stage: Decision stage recorded with the result.
    :return: Refusal with unknown evidence from ``lagoon_guard``.
    """
    return DepositCheckResult(
        timestamp=timestamp,
        stage=stage,
        can_deposit=False,
        reason_code=DepositBlockReason.unknown,
        message=message,
        pair_ticker=pair.get_ticker(),
        vault_address=pair.pool_address,
        evidence_status=VaultClosureOutcome.unknown,
        evidence_source=LAGOON_GUARD_SOURCE,
        evidence_reason="unresolved_custody",
    )
