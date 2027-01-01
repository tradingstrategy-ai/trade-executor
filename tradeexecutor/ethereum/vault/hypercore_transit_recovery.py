"""Recover stranded HyperCore spot/perp USDC back to HyperEVM reserves.

This module only handles Safe-level HyperCore transit balances. It never
withdraws live vault equity. Untracked vault dust remains the responsibility of
``hypercore_dust_claim``.
"""

import datetime
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from decimal import Decimal

from eth_defi.erc_4626.vault_protocol.lagoon.vault import AutomatedSafe
from eth_defi.hotwallet import HotWallet
from eth_defi.hyperliquid.api import (
    HyperliquidSession,
    fetch_perp_clearinghouse_state,
    fetch_spot_clearinghouse_state,
)
from eth_defi.hyperliquid.constants import HYPERCORE_BRIDGE_FEE_MARGIN
from eth_defi.hyperliquid.core_writer import (
    build_hypercore_send_asset_to_evm_call,
    build_hypercore_transfer_usd_class_call,
    compute_spot_to_evm_withdrawal_amount,
)
from eth_defi.hyperliquid.session import HYPERLIQUID_API_URL
from eth_defi.provider.broken_provider import get_almost_latest_block_number
from eth_defi.token import TokenDetails
from eth_defi.trace import assert_transaction_success_with_explanation
import requests
from web3 import Web3
from web3.contract.contract import ContractFunction


logger = logging.getLogger(__name__)

BALANCE_TOLERANCE = Decimal("0.02")
CLEANUP_WAIT_RELATIVE_TOLERANCE = Decimal("0.001")
HYPERCORE_TRANSIT_RECOVERY_DUST_USDC = Decimal("0.50")
POLL_INTERVAL = 2.0
BALANCE_TIMEOUT = 60.0
SAFE_GAS_LIMIT = 650_000
HYPERLIQUID_INFO_PAGE_ROWS = 500


@dataclass(slots=True)
class HypercoreTransitBalanceSnapshot:
    """Live Safe balances observed from HyperEVM and HyperCore."""

    safe_address: str
    evm_usdc_balance: Decimal
    spot_total_usdc: Decimal
    spot_free_usdc: Decimal
    perp_withdrawable: Decimal
    perp_account_value: Decimal
    perp_position_count: int


@dataclass(slots=True)
class HypercoreTransitRecoveryAction:
    """One Safe-side HyperCore transit-balance recovery action."""

    action_kind: str
    amount: Decimal
    reason: str


def fetch_hypercore_ledger_since(safe_address: str, since: datetime.datetime, api_url: str = HYPERLIQUID_API_URL) -> list[dict] | None:
    """Read complete Safe ledger rows or return None when pagination is inconclusive."""
    start_ms = int((since - datetime.datetime(1970, 1, 1)).total_seconds() * 1000)
    ledger = []
    seen = set()
    # Time-range info responses are capped at 500 rows. Page forward from the
    # last returned timestamp inclusively, as Hyperliquid documents, and drop
    # rows already seen, so rows sharing a page's final millisecond are kept.
    while True:
        response = requests.post(f"{api_url}/info", json={
            "type": "userNonFundingLedgerUpdates", "user": safe_address, "startTime": start_ms,
        }, timeout=15)
        response.raise_for_status()
        rows = response.json()
        for row in rows:
            key = (row["time"], row.get("hash"), repr(row["delta"]))
            if key in seen:
                continue
            seen.add(key)
            ledger.append(row)
        if len(rows) < HYPERLIQUID_INFO_PAGE_ROWS:
            return ledger
        if rows[-1]["time"] <= start_ms:
            # A full page within one millisecond cannot be paged further.
            return None
        start_ms = rows[-1]["time"]


def get_spot_usdc_balances(spot_state) -> tuple[Decimal, Decimal]:
    """Extract total and free spot USDC from HyperCore state."""
    for balance in spot_state.balances:
        if balance.coin == "USDC":
            return balance.total, balance.total - balance.hold
    return Decimal(0), Decimal(0)


def fetch_hypercore_transit_balances(
    *,
    session: HyperliquidSession,
    safe_address: str,
    reserve_token: TokenDetails,
) -> HypercoreTransitBalanceSnapshot:
    """Read live Safe transit balances from HyperEVM and HyperCore."""
    spot_state = fetch_spot_clearinghouse_state(session, user=safe_address)
    perp_state = fetch_perp_clearinghouse_state(session, user=safe_address)
    spot_total_usdc, spot_free_usdc = get_spot_usdc_balances(spot_state)
    return HypercoreTransitBalanceSnapshot(
        safe_address=safe_address,
        evm_usdc_balance=reserve_token.fetch_balance_of(safe_address),
        spot_total_usdc=spot_total_usdc,
        spot_free_usdc=spot_free_usdc,
        perp_withdrawable=perp_state.withdrawable,
        perp_account_value=perp_state.margin_summary.account_value,
        perp_position_count=len(perp_state.asset_positions),
    )


def _positive_recovery_amount(amount: Decimal) -> Decimal:
    """Clamp negative recovery amounts to zero."""
    if amount <= BALANCE_TOLERANCE:
        return Decimal(0)
    return amount


def plan_hypercore_transit_recovery_actions(
    snapshot: HypercoreTransitBalanceSnapshot,
    *,
    leave_dust: Decimal = HYPERCORE_TRANSIT_RECOVERY_DUST_USDC,
    principal: Decimal | None = None,
) -> list[HypercoreTransitRecoveryAction]:
    """Plan recovery actions for Safe-level HyperCore spot/perp USDC.

    By default, leaves ``leave_dust`` in the source perp balance, then returns
    the recovered amount which just arrived in spot to HyperEVM. This is the
    default recovery path for every eligible HyperCore vault strategy, not an
    opt-in incident tool. It preserves any pre-existing spot balance instead
    of accidentally leaving part of a newly stranded deposit behind as spot
    dust. When that balance is below HyperCore's 0.01 USDC bridge-fee margin,
    the plan retains only the missing margin from the recovered amount. If the
    original spot balance also exceeds ``leave_dust``, it is planned as a
    separate later spot-to-EVM action.

    For a rejected deposit, the caller supplies its verified USDC principal.
    Both legs are limited to that amount and the fee margin comes from it.

    The default sweep exists for HyperAI trade #1486 (Citadel, 2026-07-30;
    PR #1593). Its state snapshot predated the failed CoreWriter request, but
    the live account showed 48.884068 USDC newly present in perp. The default
    plan therefore uses authoritative live balances, not an incident marker or
    an operator-supplied amount. The caller must not run it for a Safe with an
    open perp position, because free perp USDC cannot then be interpreted as
    recoverable transit capital.
    """
    if snapshot.perp_position_count > 0:
        raise RuntimeError(
            f"Refusing HyperCore transit recovery because Safe {snapshot.safe_address} "
            f"has {snapshot.perp_position_count} active HyperCore perp position(s). "
            "Manual review is required before stranded USDC can be interpreted safely."
        )

    actions: list[HypercoreTransitRecoveryAction] = []

    perp_recovery_amount = _positive_recovery_amount(
        snapshot.perp_withdrawable - leave_dust
    )
    if principal is not None:
        # This trade owns only its deposit principal. Keep any other perp or
        # spot money in place and fund the bridge fee from that principal.
        if not 0 < principal <= snapshot.perp_withdrawable:
            return []
        perp_recovery_amount = principal
    if perp_recovery_amount > 0:
        # HyperAI #1486 proved that a successful CoreWriter receipt can leave
        # the exact deposit amount in perp.  Bridge that same amount after the
        # perp->spot leg.  Calculating ``projected_spot - leave_dust`` here
        # would preserve a synthetic 0.50 USDC spot dust balance and return
        # less than the stranded amount whenever spot had pre-existing dust.
        # HyperCore requires 0.01 USDC fee headroom for spot->EVM. When the
        # old spot balance cannot provide it, reserve only the missing margin
        # from this recovered amount. This makes the plan match execution,
        # avoids silently consuming pre-existing spot USDC, and makes the
        # unavoidable residual visible to correct-accounts dry runs.
        bridge_fee_shortfall = max(
            Decimal(0),
            HYPERCORE_BRIDGE_FEE_MARGIN - snapshot.spot_free_usdc,
        )
        if principal is not None:
            bridge_fee_shortfall = HYPERCORE_BRIDGE_FEE_MARGIN
        perp_to_evm_amount = perp_recovery_amount - bridge_fee_shortfall
        if perp_to_evm_amount > BALANCE_TOLERANCE:
            actions.extend(
                [
                    HypercoreTransitRecoveryAction(
                        action_kind="perp_to_spot",
                        amount=perp_recovery_amount,
                        reason=(
                            "Move the rejected deposit principal to HyperCore spot"
                            if principal is not None else
                            f"Recover HyperCore perp USDC back to HyperCore spot, leaving {leave_dust} USDC perp dust"
                        ),
                    ),
                    HypercoreTransitRecoveryAction(
                        action_kind="spot_to_evm",
                        amount=perp_to_evm_amount,
                        reason=(
                            "Return USDC just recovered from HyperCore perp to the Safe on "
                            "HyperEVM, retaining only any missing HyperCore bridge-fee margin"
                        ),
                    ),
                ]
            )
        # Do not move dust from perp to spot unless the paired bridge action
        # can execute and be balance-verified. Otherwise correct-accounts
        # would strand a first leg and fail before accounting correction, e.g.
        # 0.521 USDC perp with no spot headroom becomes a 0.011 USDC bridge
        # after the required 0.01 margin.

    if principal is not None:
        return actions

    spot_recovery_amount = _positive_recovery_amount(
        snapshot.spot_free_usdc - leave_dust
    )
    if spot_recovery_amount > 0:
        actions.append(
            HypercoreTransitRecoveryAction(
                action_kind="spot_to_evm",
                amount=spot_recovery_amount,
                reason=(
                    f"Recover HyperCore spot USDC back to the Safe on HyperEVM, "
                    f"leaving {leave_dust} USDC spot dust"
                ),
            )
        )

    return actions


def get_wait_threshold(
    baseline_balance: Decimal,
    expected_increase: Decimal,
) -> tuple[Decimal, Decimal]:
    """Calculate the minimum balance increase that recovery waits should accept."""
    accepted_tolerance = max(
        BALANCE_TOLERANCE,
        expected_increase * CLEANUP_WAIT_RELATIVE_TOLERANCE,
    )
    return baseline_balance + expected_increase - accepted_tolerance, accepted_tolerance


def wait_for_spot_free_balance(
    session: HyperliquidSession,
    user: str,
    baseline_balance: Decimal,
    expected_increase: Decimal,
    timeout: float = BALANCE_TIMEOUT,
    poll_interval: float = POLL_INTERVAL,
) -> Decimal:
    """Wait until free spot USDC reaches the expected threshold."""
    expected_balance, accepted_tolerance = get_wait_threshold(
        baseline_balance=baseline_balance,
        expected_increase=expected_increase,
    )
    deadline = time.time() + timeout
    while True:
        spot_state = fetch_spot_clearinghouse_state(session, user=user)
        _spot_total, spot_free = get_spot_usdc_balances(spot_state)
        if spot_free >= expected_balance:
            return spot_free
        if time.time() >= deadline:
            raise AssertionError(
                f"Timed out waiting for HyperCore free spot USDC threshold {expected_balance} "
                f"for {user} (expected increase {expected_increase}, tolerance {accepted_tolerance}), "
                f"last observed balance was {spot_free}"
            )
        time.sleep(poll_interval)


def wait_for_evm_usdc_balance(
    token: TokenDetails,
    address: str,
    baseline_balance: Decimal,
    expected_increase: Decimal,
    timeout: float = BALANCE_TIMEOUT,
    poll_interval: float = POLL_INTERVAL,
) -> Decimal:
    """Wait until EVM USDC reaches the expected threshold.

    The balance is read at :py:func:`get_almost_latest_block_number`, the block
    that ``correct-accounts`` and the Hyperliquid cleanup use for their account
    scans after a sweep. Reading at ``latest`` returned as soon as the tip had
    the credit, and on 30 November 2026 the next ``correct-accounts`` scan read
    a block four blocks behind it and proposed booking the 825.56 USDC just
    swept as missing. This follows
    :py:func:`tradeexecutor.ethereum.vault.settlement_retry._wait_for_settlement_tx_receipt`,
    which waits until new cash is inside the next lagged snapshot.

    Known limit: if a fallback provider falls more than the tip latency behind
    straight after the sweep, the scan can still predate the credit.
    ``correct-accounts`` then refuses to save in its final check; the
    non-interactive cleanup can save the reserve understated by the swept
    amount, which the next ``correct-accounts`` books back.
    """
    expected_balance, accepted_tolerance = get_wait_threshold(
        baseline_balance=baseline_balance,
        expected_increase=expected_increase,
    )
    deadline = time.time() + timeout
    while True:
        block_number = get_almost_latest_block_number(token.contract.w3)
        balance = token.fetch_balance_of(address, block_identifier=block_number)
        if balance >= expected_balance:
            return balance
        if time.time() >= deadline:
            raise AssertionError(
                f"Timed out waiting for HyperEVM USDC threshold {expected_balance} "
                f"for {address} (expected increase {expected_increase}, tolerance {accepted_tolerance}), "
                f"last observed balance was {balance} at block {block_number}"
            )
        time.sleep(poll_interval)


def broadcast_bound_call(
    web3: Web3,
    hot_wallet: HotWallet,
    bound_func,
    gas_limit: int = SAFE_GAS_LIMIT,
) -> str:
    """Broadcast a single Safe/module transaction and assert success."""
    tx_hash = hot_wallet.transact_and_broadcast_with_contract(
        bound_func, gas_limit=gas_limit
    )
    assert_transaction_success_with_explanation(web3, tx_hash)
    return tx_hash.hex()


def build_hypercore_transit_recovery_call(
    lagoon_vault: AutomatedSafe,
    reserve_token: TokenDetails,
    action_kind: str,
    amount: Decimal,
) -> ContractFunction:
    """Build the unsigned Safe call for one recovery action.

    The ``correct-accounts`` dry run builds the same calls as the live run, so a
    Safe on a chain without HyperCore fails in the preview as well.
    """
    raw_amount = reserve_token.convert_to_raw(amount)
    if action_kind == "perp_to_spot":
        return build_hypercore_transfer_usd_class_call(
            lagoon_vault,
            hypercore_usdc_amount=raw_amount,
            to_perp=False,
        )
    if action_kind == "spot_to_evm":
        return build_hypercore_send_asset_to_evm_call(lagoon_vault, evm_usdc_amount=raw_amount)
    raise NotImplementedError(f"Unsupported HyperCore transit recovery action: {action_kind}")


def execute_perp_to_spot(
    *,
    web3: Web3,
    hot_wallet: HotWallet,
    lagoon_vault,
    session: HyperliquidSession,
    reserve_token: TokenDetails,
    amount: Decimal,
    broadcast: Callable[[str, object], str] | None = None,
) -> str:
    """Recover stranded USDC from HyperCore perp back to spot."""
    safe_address = lagoon_vault.safe_address
    live_snapshot = fetch_hypercore_transit_balances(
        session=session,
        safe_address=safe_address,
        reserve_token=reserve_token,
    )
    assert live_snapshot.perp_withdrawable + BALANCE_TOLERANCE >= amount, (
        f"Before transferUsdClass(perp->spot), Safe {safe_address} perp withdrawable balance is "
        f"{live_snapshot.perp_withdrawable}, expected at least {amount}"
    )

    baseline_spot_free = live_snapshot.spot_free_usdc
    fn = build_hypercore_transit_recovery_call(lagoon_vault, reserve_token, "perp_to_spot", amount)
    tx_hash = broadcast("perp_to_spot", fn) if broadcast else broadcast_bound_call(web3, hot_wallet, fn)
    wait_for_spot_free_balance(
        session,
        safe_address,
        baseline_balance=baseline_spot_free,
        expected_increase=amount,
    )
    return tx_hash


def execute_spot_to_evm(
    *,
    web3: Web3,
    hot_wallet: HotWallet,
    lagoon_vault,
    session: HyperliquidSession,
    reserve_token: TokenDetails,
    amount: Decimal,
    broadcast: Callable[[str, object], str] | None = None,
) -> str:
    """Recover stranded USDC from HyperCore spot back to HyperEVM."""
    safe_address = lagoon_vault.safe_address
    live_snapshot = fetch_hypercore_transit_balances(
        session=session,
        safe_address=safe_address,
        reserve_token=reserve_token,
    )
    assert live_snapshot.spot_free_usdc + BALANCE_TOLERANCE >= amount, (
        f"Before spotSend(spot->EVM), Safe {safe_address} free spot USDC balance is "
        f"{live_snapshot.spot_free_usdc}, expected at least {amount}"
    )

    withdraw_amount = compute_spot_to_evm_withdrawal_amount(
        spot_balance=live_snapshot.spot_free_usdc,
        desired_amount=amount,
    )
    if withdraw_amount < BALANCE_TOLERANCE:
        raise RuntimeError(
            f"Spot balance {live_snapshot.spot_free_usdc} for Safe {safe_address} "
            f"is too small to cover the HyperCore bridge fee margin "
            f"({HYPERCORE_BRIDGE_FEE_MARGIN} USDC); cannot withdraw to EVM"
        )

    baseline_evm_balance = live_snapshot.evm_usdc_balance
    fn = build_hypercore_transit_recovery_call(lagoon_vault, reserve_token, "spot_to_evm", withdraw_amount)
    tx_hash = broadcast("spot_to_evm", fn) if broadcast else broadcast_bound_call(web3, hot_wallet, fn)
    wait_for_evm_usdc_balance(
        reserve_token,
        safe_address,
        baseline_balance=baseline_evm_balance,
        expected_increase=withdraw_amount,
    )
    return tx_hash


def execute_hypercore_transit_recovery_actions(
    *,
    web3: Web3,
    hot_wallet: HotWallet,
    lagoon_vault,
    session: HyperliquidSession,
    reserve_token: TokenDetails,
    actions: list[HypercoreTransitRecoveryAction],
    on_completed: Callable[[str, str], None] | None = None,
    broadcast: Callable[[str, object], str] | None = None,
) -> list[str]:
    """Execute Safe-side HyperCore transit recovery actions in order."""
    executed: list[str] = []
    for action in actions:
        if action.action_kind == "perp_to_spot":
            tx_hash = execute_perp_to_spot(
                web3=web3,
                hot_wallet=hot_wallet,
                lagoon_vault=lagoon_vault,
                session=session,
                reserve_token=reserve_token,
                amount=action.amount,
                broadcast=broadcast,
            )
        elif action.action_kind == "spot_to_evm":
            tx_hash = execute_spot_to_evm(
                web3=web3,
                hot_wallet=hot_wallet,
                lagoon_vault=lagoon_vault,
                session=session,
                reserve_token=reserve_token,
                amount=action.amount,
                broadcast=broadcast,
            )
        else:
            raise NotImplementedError(
                f"Unsupported HyperCore transit recovery action: {action.action_kind}"
            )
        if on_completed is not None:
            on_completed(action.action_kind, tx_hash)
        executed.append(action.action_kind)
    return executed
