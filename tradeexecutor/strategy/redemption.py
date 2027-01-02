"""Structured vault trade diagnostics for pricing and alpha-model decisions."""

import datetime
import enum
from collections.abc import Mapping
from dataclasses import dataclass

from dataclasses_json import dataclass_json
from eth_defi.compat import native_datetime_utc_fromtimestamp

from tradeexecutor.state.types import JSONHexAddress, Percent, USDollarAmount


class VaultClosureOutcome(enum.Enum):
    """Meaning of the available evidence, independently of execution policy."""

    open = "open"
    closed = "closed"
    unknown = "unknown"
    policy_blocked = "policy_blocked"
    account_restricted = "account_restricted"


class RedemptionCheckStage(enum.Enum):
    """Where the strategy asked whether a position can be redeemed."""

    unknown = "unknown"
    carry_forward = "carry_forward"
    sell_rebalance = "sell_rebalance"


class RedemptionBlockReason(enum.Enum):
    """Stable reason codes for redemption diagnostics."""

    safe_address_unavailable = "safe_address_unavailable"
    user_equity_fetch_failed = "user_equity_fetch_failed"
    user_lockup_not_expired = "user_lockup_not_expired"
    vault_max_withdrawable_zero = "vault_max_withdrawable_zero"
    redemption_preflight_refused = "redemption_preflight_refused"
    redemption_preflight_unavailable = "redemption_preflight_unavailable"
    redemption_requires_settlement = "redemption_requires_settlement"
    #: Redemptions are shut because the vault's periodic redemption window is closed
    #: (distinct from a zero withdrawable cap), e.g. a backtest window override or an
    #: epoch-gated vault between windows.
    redemption_window_closed = "redemption_window_closed"


class DepositCheckStage(enum.Enum):
    """Where the strategy asked whether a vault accepts a deposit."""

    unknown = "unknown"
    buy_rebalance = "buy_rebalance"


class DepositBlockReason(enum.Enum):
    """Stable reason codes for deposit-availability diagnostics."""

    vault_deposits_closed = "vault_deposits_closed"
    vault_max_deposit_zero = "vault_max_deposit_zero"
    deposit_request_unavailable = "deposit_request_unavailable"
    deposit_window_closed = "deposit_window_closed"
    unknown = "unknown"


class VaultTradeMinimumReason(enum.Enum):
    """Stable codes for a vault minimum check outcome."""

    #: The requested amount in raw denomination-token or share units is below
    #: the venue's verified minimum.
    below_minimum = "below_minimum"

    #: A redemption minimum read failed, or a known minimum could not be
    #: checked in raw units. This blocks the current order.
    minimum_unavailable = "minimum_unavailable"

    #: The venue did not provide a deposit minimum. Record the observation
    #: and use a zero floor for the amount check.
    minimum_deposit_unknown = "minimum_deposit_unknown"


@dataclass(frozen=True, slots=True)
class VaultTradeMinimumCheckResult:
    """Separate the minimum check outcome from its operator-facing message."""

    #: Stable code used for routing decisions and persisted diagnostics.
    reason_code: VaultTradeMinimumReason

    #: Operator-facing explanation with any relevant amounts in raw token units.
    message: str

    @property
    def is_refusal(self) -> bool:
        """Whether the outcome blocks the order at the amount check.

        A deposit whose minimum is unknown can proceed with a zero floor.
        """
        return self.reason_code is not VaultTradeMinimumReason.minimum_deposit_unknown


@dataclass_json
@dataclass(slots=True)
class VaultUserEquitySnapshot:
    """Compact vault user equity payload used in diagnostics."""

    #: Vault address used in the user equity lookup.
    vault_address: JSONHexAddress | None = None
    #: Current equity reported by Hyperliquid for this user and vault.
    equity: USDollarAmount | None = None
    #: Naive UTC timestamp when the user lockup expires.
    locked_until: datetime.datetime | None = None
    #: Whether Hyperliquid reports the user lockup as already expired.
    is_lockup_expired: bool | None = None


@dataclass_json
@dataclass(slots=True)
class VaultInfoSnapshot:
    """Compact vault info payload used in diagnostics."""

    #: Human-readable vault name from ``vaultDetails``.
    name: str | None = None
    #: Vault address returned by the Hyperliquid API.
    vault_address: JSONHexAddress | None = None
    #: Maximum currently withdrawable amount reported by the vault.
    max_withdrawable: USDollarAmount | None = None
    #: Maximum currently distributable amount reported by the vault.
    max_distributable: USDollarAmount | None = None
    #: Whether the vault is permanently closed.
    is_closed: bool | None = None
    #: Whether the leader currently allows deposits.
    allow_deposits: bool | None = None
    #: Relationship type reported by Hyperliquid for the vault.
    relationship_type: str | None = None
    #: Leader share of the vault capital as a float ratio.
    leader_fraction: Percent | None = None
    #: Number of followers returned in the API payload.
    follower_count: int | None = None
    #: The checked account's own balance in the vault, from the same reply as
    #: :py:attr:`max_withdrawable` and rounded down to the same six decimals.
    #: The two can therefore be compared without allowing for price moves.
    #: ``None`` if the reply does not list the account, or no account was
    #: asked for.
    follower_equity: USDollarAmount | None = None
    #: Optional parent vault address for parent-child vault layouts.
    parent: JSONHexAddress | None = None


@dataclass_json
@dataclass(slots=True)
class VaultMetadataSnapshot:
    """Vault pair and position metadata used in redemption checks."""

    #: Protocol slug stored on the trading pair metadata.
    vault_protocol: str | None = None
    #: Human-readable vault name stored on the trading pair metadata.
    vault_name: str | None = None
    #: Human-readable reason why deposits are closed, if known.
    deposit_closed_reason: str | None = None
    #: Human-readable reason why redemptions are closed, if known.
    redemption_closed_reason: str | None = None
    #: Next known redemption-open timestamp from the pair metadata.
    redemption_next_open: datetime.datetime | None = None
    #: Whether this pair targets the Hyperliquid testnet API.
    exchange_is_testnet: bool | None = None
    #: Lockup expiry recorded earlier on the open position state.
    position_recorded_lockup_expires_at: datetime.datetime | None = None


@dataclass_json
@dataclass(slots=True)
class RedemptionApiSnapshot:
    """Decision-relevant vault API payloads."""

    #: Compact snapshot of ``vaultDetails``.
    vault_info: VaultInfoSnapshot | None = None
    #: Compact snapshot of ``fetch_user_vault_equity()``.
    user_equity: VaultUserEquitySnapshot | None = None


@dataclass_json
@dataclass(slots=True)
class RedemptionCheckResult:
    """Serialisable result of a redemption check."""

    #: Strategy-cycle timestamp when the check ran.
    timestamp: datetime.datetime | None = None
    #: Where in the alpha-model flow the check was requested.
    stage: RedemptionCheckStage = RedemptionCheckStage.unknown
    #: Final boolean decision used by the caller.
    can_redeem: bool = True
    #: Stable reason code for the decision, when available.
    reason_code: RedemptionBlockReason | None = None
    #: Human-readable explanation of the decision.
    message: str | None = None
    #: Pair ticker shown in logs and diagnostics.
    pair_ticker: str | None = None
    #: Vault address for the checked position.
    vault_address: JSONHexAddress | None = None
    #: Safe address used for the lookup, when available.
    safe_address: JSONHexAddress | None = None
    #: Configured redeem delay in seconds, if known.
    configured_redeem_delay_seconds: int | None = None
    #: Origin of the configured redeem delay field, if known.
    configured_redeem_delay_source: str | None = None
    #: Lockup expiry recorded earlier on the position state.
    position_recorded_lockup_expires_at: datetime.datetime | None = None
    #: Latest lockup expiry returned by the live user equity lookup.
    user_lockup_expires_at: datetime.datetime | None = None
    #: Raw vault-side max withdrawable amount used in the decision.
    max_withdrawable: USDollarAmount | None = None
    #: Final redeemable amount in the route's units. ERC-4626 reports shares and
    #: HyperCore reports USD.
    max_redemption: float | None = None
    #: Compact raw API payloads used for the decision.
    raw_api_data: RedemptionApiSnapshot | None = None
    #: Pair and position metadata used for the decision.
    used_vault_metadata: VaultMetadataSnapshot | None = None


@dataclass_json
@dataclass(slots=True)
class DepositCheckResult:
    """Explain why a proposed vault deposit is allowed or blocked.

    Pricing models return this to strategy selection and AlphaModel. The
    result is saved with the signal and can be included in recorder
    observations. ``can_deposit`` decides permission; ``max_deposit`` adds an
    amount limit when known. HyperCore checks include selected API fields in
    ``used_vault_info`` so the recorded reason can be checked against its inputs.
    """

    #: Logical strategy-cycle timestamp; this is not the API read's wall-clock time.
    timestamp: datetime.datetime | None = None
    #: Where in the alpha-model flow the check was requested.
    stage: DepositCheckStage = DepositCheckStage.unknown
    #: Final boolean decision used by the caller.
    can_deposit: bool = True
    #: Stable reason code for a blocked deposit, when available.
    reason_code: DepositBlockReason | None = None
    #: Human-readable explanation of the decision.
    message: str | None = None
    #: Pair ticker shown in logs and diagnostics.
    pair_ticker: str | None = None
    #: Vault address for the checked pair.
    vault_address: JSONHexAddress | None = None
    #: Maximum new deposit in USD, including any trading-policy limit.
    #: ``None`` means no limit is known; consult ``can_deposit`` for permission.
    max_deposit: USDollarAmount | None = None
    #: Compact source fields actually used for a HyperCore deposit decision.
    used_vault_info: VaultInfoSnapshot | None = None
    #: Optional shared assessment, retained through AlphaModel and JSON round trips.
    #: Older/live adapters may omit these fields; the shared rule adapts their reasons.
    evidence_status: VaultClosureOutcome | None = None
    evidence_source: str | None = None
    evidence_reason: str | None = None

    #: Live sizing must enforce max_deposit, including when evidence is unavailable.
    requires_deposit_limit: bool = False


@dataclass_json
@dataclass(slots=True)
class BlockedRedemptionSummary:
    """Compact blocked-redemption entry persisted in cycle calculations."""

    #: Pair ticker for the blocked position.
    pair_ticker: str | None
    #: Vault address for the blocked position.
    vault_address: JSONHexAddress | None
    #: Stage where the block happened.
    stage: RedemptionCheckStage
    #: Stable reason code for the block.
    reason_code: RedemptionBlockReason | None
    #: Human-readable explanation of the block.
    message: str | None
    #: Safe address used for the live lookup, if available.
    safe_address: JSONHexAddress | None
    #: Lockup expiry previously recorded on the position state.
    position_recorded_lockup_expires_at: datetime.datetime | None
    #: Lockup expiry returned by the latest user equity lookup.
    user_lockup_expires_at: datetime.datetime | None
    #: Vault max withdrawable amount stored as an approximate USD float.
    max_withdrawable: USDollarAmount | None
    #: Final max redemption amount stored as an approximate USD float.
    max_redemption: USDollarAmount | None


@dataclass_json
@dataclass(slots=True)
class RedemptionCycleDiagnostics:
    """Compact per-cycle blocked-redemption diagnostics."""

    #: Strategy cycle number that produced these diagnostics.
    cycle: int
    #: Capital that the allocator considered redeemable this cycle.
    redeemable_capital: USDollarAmount
    #: Capital pinned because blocked positions had to be carried forward.
    locked_capital_carried_forward: USDollarAmount
    #: Count of distinct signals blocked by redemption checks.
    blocked_signal_count: int
    #: Grouped blocked reason counts keyed by reason code value.
    reason_counts: dict[str, int]
    #: Compact blocked-redemption entries for this cycle.
    blocked_redemptions: list[BlockedRedemptionSummary]


def collect_blocked_redemption_results(
    signals: Mapping[object, object],
) -> list[RedemptionCheckResult]:
    """Collect the latest blocked redemption check for each signal."""
    results = []
    for signal in signals.values():
        latest_blocked_result = None
        for result in signal.redemption_check_results:
            if not result.can_redeem:
                latest_blocked_result = result
        if latest_blocked_result is not None:
            results.append(latest_blocked_result)
    return results


def format_redemption_amount(value: object) -> USDollarAmount | None:
    """Convert diagnostic money values to approximate USD floats."""
    if value is None:
        return None
    return float(value)


def make_blocked_redemption_summary(
    result: RedemptionCheckResult,
) -> BlockedRedemptionSummary:
    """Convert one rich redemption result to a compact persisted summary."""
    return BlockedRedemptionSummary(
        pair_ticker=result.pair_ticker,
        vault_address=result.vault_address,
        stage=result.stage,
        reason_code=result.reason_code,
        message=result.message,
        safe_address=result.safe_address,
        position_recorded_lockup_expires_at=result.position_recorded_lockup_expires_at,
        user_lockup_expires_at=result.user_lockup_expires_at,
        max_withdrawable=format_redemption_amount(result.max_withdrawable),
        max_redemption=format_redemption_amount(result.max_redemption),
    )


def group_blocked_redemption_reasons(
    blocked_results: list[RedemptionCheckResult],
) -> dict[str, int]:
    """Group blocked redemption diagnostics by stable reason code per signal."""
    counts: dict[str, int] = {}
    for result in blocked_results:
        reason_code = result.reason_code.value if result.reason_code else "unknown"
        counts[reason_code] = counts.get(reason_code, 0) + 1
    return counts


def count_blocked_redemption_signals(
    blocked_results: list[RedemptionCheckResult],
) -> int:
    """Count distinct blocked signals in a blocked-result list."""
    return len({
        (result.pair_ticker, result.vault_address)
        for result in blocked_results
    })


def create_redemption_cycle_diagnostics(
    cycle: int,
    redeemable_capital: float,
    locked_capital_carried_forward: float,
    blocked_results: list[RedemptionCheckResult],
) -> RedemptionCycleDiagnostics:
    """Create compact per-cycle blocked-redemption diagnostics."""
    return RedemptionCycleDiagnostics(
        cycle=cycle,
        redeemable_capital=redeemable_capital,
        locked_capital_carried_forward=locked_capital_carried_forward,
        blocked_signal_count=count_blocked_redemption_signals(blocked_results),
        reason_counts=group_blocked_redemption_reasons(blocked_results),
        blocked_redemptions=[
            make_blocked_redemption_summary(result)
            for result in blocked_results
        ],
    )


def parse_recorded_lockup_expires_at(value: object) -> datetime.datetime | None:
    """Parse a stored ISO timestamp from ``position.other_data`` if present."""
    if value is None:
        return None

    if isinstance(value, datetime.datetime):
        return value

    if isinstance(value, str):
        return datetime.datetime.fromisoformat(value)

    if isinstance(value, (int, float)):
        return native_datetime_utc_fromtimestamp(value)

    raise TypeError(f"Unsupported lockup expiry value: {value!r}")
