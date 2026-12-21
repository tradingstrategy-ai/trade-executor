"""Route trades for Hypercore native vaults on HyperEVM.

Hypercore vault deposits/withdrawals use a multi-phase flow:

**Deposit (buy)**:

0. Activation (if needed): performed synchronously via
   :py:func:`~eth_defi.hyperliquid.evm_escrow.activate_account` in ``setup_trades()``
1. Phase 1: separate ``approve`` and ``CDW.deposit`` Safe calls — bridge USDC to HyperCore spot
2. Escrow wait: poll ``spotClearinghouseState`` until USDC clears
3. Phase 2: ``transferUsdClass`` — move USDC from spot to perp and verify it
4. Phase 3: ``vaultTransfer`` — deposit the verified perp USDC into the vault

After the phase-3 EVM receipt succeeds, observe vault equity for at most
60 seconds. On the first attempt, an inconclusive equity observation triggers
a check for a HyperCore rejection. A retry needs a matching vault deposit in
the Core ledger before the executor can book the principal.

If the Safe is already activated, step 0 is skipped.

**Withdrawal (sell)**:

1. Phase 1: ``vaultTransfer`` — withdraw from vault to HyperCore perp
2. Perp wait: poll ``clearinghouseState`` until withdrawable USDC appears
3. Optional full-close residual: one more verified ``vaultTransfer``
4. Phase 2: ``transferUsdClass`` — move the combined proceeds from perp to spot
5. Spot wait: poll ``spotClearinghouseState`` until free USDC appears
6. Phase 3: ``sendAsset`` — bridge USDC from HyperCore spot back to HyperEVM

**Performance fee on withdrawal**:

HyperCore vault leaders charge a performance fee on depositor profit. The fee
is *per vault*, not a platform constant: user-created leader vaults charge the
~10% profit share, while protocol vaults (HLP and its sub-vaults) charge
nothing. It can be deducted before withdrawal (already reflected in vault
equity) or on withdrawal, so the *net* USDC arriving in perp during the phase-1
perp wait can be materially smaller than the *gross* requested reserve — by far
more than ordinary slippage. Phase-1 verification therefore widens its accepted
shortfall tolerance to the worst-case performance fee
(``performance_fee_rate * gross_request``). The rate is resolved per vault by
:py:meth:`HypercoreVaultRouting._resolve_vault_performance_fee`: first from the
trading pair metadata (``other_data["vault_performance_fee"]``, populated from
:py:class:`~tradingstrategy.alternative_data.vault.VaultMetadata`), then from a
live ``leaderCommission`` read
(:py:attr:`eth_defi.hyperliquid.vault.VaultInfo.commission_rate`), and only as a
last resort :py:data:`HYPERCORE_DEFAULT_PERFORMANCE_FEE`. This stops a
successful but fee-reduced redemption from being mistaken for a silent
``vaultTransfer`` no-op. See ``.claude/docs/hypercore-vault.md``.

The build functions from :py:mod:`eth_defi.hyperliquid.core_writer` return
either ``TradingStrategyModuleV0.performCall()`` or ``multicall()`` functions
that are already wrapped for the Safe. Using
:py:class:`~tradeexecutor.ethereum.lagoon.tx.LagoonTransactionBuilder`
would double-wrap them, so we sign directly via :py:class:`~eth_defi.hotwallet.HotWallet`.

For the upstream guard-side and operator-side background on these Hypercore
deposit/withdrawal legs, see also:

- ``deps/web3-ethereum-defi/eth_defi/hyperliquid/core_writer.py``
- ``deps/web3-ethereum-defi/docs/README-Hypercore-guard.md``
- ``deps/web3-ethereum-defi/docs/source/tutorials/lagoon-hyperliquid.rst``
"""

from __future__ import annotations

import datetime
import logging
import time
from decimal import Decimal
from typing import Dict, TYPE_CHECKING, cast

from hexbytes import HexBytes
from requests.exceptions import RequestException
from web3 import Web3
from web3.logs import DISCARD
from web3.contract.contract import ContractFunction
from web3.exceptions import Web3Exception

from eth_defi.confirmation import wait_and_broadcast_multiple_nodes
from eth_defi.gas import GasPriceMethod, GasPriceSuggestion, apply_gas
from eth_defi.hotwallet import HotWallet, SignedTransactionWithNonce
from eth_defi.provider.fallback import get_fallback_provider
from eth_defi.provider.named import get_provider_name
from eth_defi.revert_reason import fetch_transaction_revert_reason
from eth_defi.hyperliquid.api import (
    UserVaultEquity,
    fetch_perp_clearinghouse_state,
    fetch_spot_clearinghouse_state,
    fetch_user_abstraction_mode,
    fetch_user_vault_equity,
    fetch_user_vault_equities,
    wait_for_vault_deposit_confirmation,
)
from eth_defi.hyperliquid.core_writer import (
    CORE_DEPOSIT_WALLET,
    CORE_WRITER_ADDRESS,
    MINIMUM_VAULT_DEPOSIT,
    USDC_SYSTEM_ADDRESS,
    encode_vault_deposit,
    get_core_writer_contract,
    build_hypercore_approve_deposit_wallet_call,
    build_hypercore_deposit_multicall,
    build_hypercore_deposit_to_spot_call,
    build_hypercore_deposit_to_vault_call,
    compute_spot_to_evm_withdrawal_amount,
    build_hypercore_withdraw_from_vault_call,
    build_hypercore_send_asset_to_evm_call,
    build_hypercore_transfer_usd_class_call,
)
from eth_defi.hyperliquid.evm_escrow import (
    DEFAULT_ACTIVATION_AMOUNT,
    activate_account,
    is_account_activated,
    wait_for_evm_escrow_clear,
)
from eth_defi.hyperliquid.session import (
    HYPERLIQUID_API_URL,
    HYPERLIQUID_TESTNET_API_URL,
    HyperliquidSession,
    create_hyperliquid_session,
)
from eth_defi.hyperliquid.vault import HyperliquidVault, classify_hyperliquid_vault_deposit, estimate_max_withdrawal_commission
from eth_defi.hyperliquid.constants import (
    HYPERCORE_BRIDGE_FEE_MARGIN,
    HYPERLIQUID_VAULT_PERFORMANCE_FEE,
)

from tradeexecutor.ethereum.swap import report_failure
from tradeexecutor.ethereum.vault import hypercore_transit_recovery as transit
from tradeexecutor.ethereum.vault.hypercore_vault import get_hypercore_deposit_limit
from tradeexecutor.state.blockhain_transaction import (
    BlockchainTransaction,
    BlockchainTransactionType,
    JSONAssetDelta,
)
from tradeexecutor.state.pickle_over_json import encode_pickle_over_json
from tradeexecutor.state.repair import RepairAborted, preflight_rejected_hypercore_deposit_repair, repair_rejected_hypercore_deposit
from tradeexecutor.state.state import State
from tradeexecutor.state.trade import (
    HYPERCORE_ACCOUNTING_RECONCILIATION_REQUIRED_KEY,
    HYPERCORE_DEPOSIT_CAPITAL_AT_RISK_KEY,
    HYPERCORE_STRANDED_USDC_KEY,
    TradeExecution,
    TradeFlag,
)
from tradeexecutor.state.types import JSONHexAddress
from tradeexecutor.strategy.routing import RoutingState, RoutingModel
from tradeexecutor.strategy.vault_closure import get_manual_deposit_closure
from tradeexecutor.strategy.trading_strategy_universe import TradingStrategyUniverse
from tradeexecutor.strategy.universe_model import StrategyExecutionUniverse
from tradeexecutor.utils.blockchain import get_block_timestamp
from tradeexecutor.utils.hex import hexbytes_to_hex_str
from tradeexecutor.utils.timestamp import convert_and_validate_timestamp_as_int
from eth_defi.compat import native_datetime_utc_now

from tradeexecutor.ethereum.tx import TransactionBuilder
from tradeexecutor.state.identifier import TradingPairIdentifier, AssetIdentifier
from tradeexecutor.strategy.dust import (
    HYPERCORE_ACCEPTED_RESIDUAL_USD,
    HYPERCORE_CLOSE_RESIDUAL_STATUS_ACCEPTED,
    HYPERCORE_CLOSE_RESIDUAL_STATUS_PENDING_RETRY,
    HYPERCORE_FULL_CLOSE_MIN_REMAINDER_USD,
    HYPERCORE_WITHDRAWAL_SAFETY_MARGIN_FLOOR,
    HYPERCORE_SMALL_POSITION_CLEANUP_CLOSE_EPSILON,
    HYPERCORE_SMALL_POSITION_CLEANUP_PENDING_REDEEM,
    get_hypercore_withdrawal_safety_margin,
)
from tradingstrategy.pair import PandasPairUniverse

if TYPE_CHECKING:
    from eth_defi.erc_4626.vault_protocol.lagoon.vault import LagoonSatelliteVault, LagoonVault

logger = logging.getLogger(__name__)

#: Gas limit for Hypercore TradingStrategyModuleV0 transactions.
#:
#: The batched Hypercore deposit on a HyperEVM Anvil fork currently needs a bit
#: over 520k gas once routed through TradingStrategyModuleV0. Keep a modest
#: buffer here so the live split tests do not fail due to an avoidable gas cap.
HYPERCORE_MULTICALL_GAS = 650_000

#: USDC uses 6 decimals on HyperEVM.
USDC_DECIMALS = 6

#: When closing a Hypercore vault position, the planned withdrawal amount
#: (from trade creation) and the live vault equity (at execution time) must
#: agree within this tolerance.  If live equity is below this fraction of
#: the planned amount, something is seriously wrong (wrong vault, corrupted
#: state, major vault event), so emit a prominent warning while continuing
#: with authoritative live equity to avoid freezing a legitimate close.
HYPERCORE_LIKELY_CLOSE_TOLERANCE = 0.975

#: Fixed safety-margin floor in raw 6-decimal USDC.
#:
#: HyperCore's ``vaultTransfer`` silently rejects withdrawals that exceed
#: actual equity — the EVM tx succeeds but zero USDC moves.  Between the
#: API read (``userVaultEquities``) and HyperCore processing the queued
#: action, the vault NAV can fluctuate (fees, PnL, mark-to-market).  The
#: API may also round the equity string upward vs. the on-chain value.
#:
#: The effective margin is ``max(0.5% of the available amount, $1.50)``. The
#: percentage scales protection for larger volatile-vault withdrawals, while
#: this floor retains the proven headroom for small withdrawals.
#:
#: This deliberately leaves the calculated headroom in the vault. Verified
#: full-close settlement records the residual while closing the original
#: position. A later account reconciliation recreates a residual above its
#: dust threshold as a tracked small position for cleanup; a materially short
#: withdrawal remains open immediately.
HYPERCORE_WITHDRAWAL_SAFETY_MARGIN_FLOOR_RAW = int(
    HYPERCORE_WITHDRAWAL_SAFETY_MARGIN_FLOOR * 10**USDC_DECIMALS
)

#: Deprecated compatibility alias used by existing floor-focused tests and
#: external tooling. New withdrawal code calculates the effective margin.
HYPERCORE_WITHDRAWAL_SAFETY_MARGIN_RAW = (
    HYPERCORE_WITHDRAWAL_SAFETY_MARGIN_FLOOR_RAW
)

#: Smallest equity a normal full close leaves in the vault, in raw USDC.
#:
#: See :py:data:`tradeexecutor.strategy.dust.HYPERCORE_FULL_CLOSE_MIN_REMAINDER_USD`
#: for the October 2026 ``Vault deposits must be at least $5.`` rejections.
#: ``correct-accounts`` small-position cleanup keeps its own 0.10 USDC margin
#: and has not been validated against that rejection.
HYPERCORE_FULL_CLOSE_MIN_REMAINDER_RAW = int(
    HYPERCORE_FULL_CLOSE_MIN_REMAINDER_USD * 10**USDC_DECIMALS
)

#: Floor for acceptable planning-to-preflight cap drift in raw USDC.
#:
#: This controls whether execution may resize a stale planned request; it is
#: deliberately a separate concept from the headroom left below the fresh cap.
#: Normal withdrawals scale this tolerance with the requested amount, while
#: specialised 3–5 USDC cleanup trades retain this 1.50 USDC tolerance even
#: though their execution headroom starts at only 0.10 USDC. Drift above the
#: configured tolerance still fails loudly to protect same-cycle cash planning.
HYPERCORE_WITHDRAWAL_PREFLIGHT_CAP_TOLERANCE_FLOOR_RAW = (
    HYPERCORE_WITHDRAWAL_SAFETY_MARGIN_FLOOR_RAW
)

#: Initial full-close margin used only by ``correct-accounts`` small-position
#: cleanup. Withholding the normal relative/floor margin from a 3–5 USDC
#: position would strand a material share of the capital. Cleanup starts with
#: 0.10 USDC and falls back to its larger silent-no-op retry ladder if live NAV
#: moves by more than this before HyperCore processes the action.
HYPERCORE_SMALL_POSITION_CLEANUP_INITIAL_SAFETY_MARGIN_RAW = 100_000

#: A HyperCore small-position cleanup retries a silent phase-1 no-op with
#: increasingly conservative safety margins.  This is deliberately scoped to
#: the correct-accounts clean-up marker: normal strategy rebalances retain
#: their single relative/floor retry margin and fail loudly after a repeat
#: no-op.
HYPERCORE_SMALL_POSITION_CLEANUP_RETRY_SAFETY_MARGINS_RAW = (
    250_000,
    500_000,
    1_000_000,
)

#: Number of phase-1 retry attempts after HyperCore silently no-ops a
#: ``vaultTransfer`` withdrawal.
#:
#: Incident reference:
#:
#: - HyperAI crashed on 2026-04-15 during trade #376, DOEZOE.
#: - The EVM wrapper transaction succeeded, but perp withdrawable stayed flat.
#: - The fresh vault-equity snapshot was 11.725107 USDC while settlement was
#:   waiting for 11.737146 USDC to appear in perp.
#: - That means the queued ``vaultTransfer`` was very likely above live equity
#:   by 0.012039 USDC by the time HyperCore processed it, so HyperCore accepted
#:   the EVM tx but silently did nothing.
#:
#: Keep this deliberately low. If the retry also no-ops, we want operator
#: intervention instead of repeatedly spending gas on a moving vault.
HYPERCORE_WITHDRAWAL_PHASE1_RETRY_ATTEMPTS = 1

# Temporary stop-gap for follow-up withdrawal verification phases.
# Proper fix: carry the actually observed amount from one phase to the next.
# Remove this extra slack once settlement becomes amount-adaptive across phases.
HYPERCORE_FOLLOW_UP_PHASE_TOLERANCE_RAW = 200_000

#: Cleanup withdrawals must remain large enough for every balance verifier to
#: require observable movement. The initial 0.10 USDC NAV margin is withheld
#: before the 0.20 USDC follow-up phase tolerance is applied.
HYPERCORE_SMALL_POSITION_CLEANUP_MIN_REDEMPTION_RAW = (
    HYPERCORE_SMALL_POSITION_CLEANUP_INITIAL_SAFETY_MARGIN_RAW
    + HYPERCORE_FOLLOW_UP_PHASE_TOLERANCE_RAW
)

# Relative tolerance for live HyperCore balance waits.
#
# Existing vault equity and withdrawable balances can drift during the
# confirmation window, so larger amounts need more than a fixed-cent
# tolerance to avoid false failures.
HYPERCORE_RELATIVE_BALANCE_TOLERANCE = Decimal("0.01")

#: Persisted trade metadata keys for a deposit that may already have consumed
#: Safe USDC. The at-risk marker is written before phase 1 is broadcast, so a
#: process crash, RPC timeout, or node failover cannot fall through to generic
#: failed-buy reserve recovery. Re-crediting a Safe after the deposit was in
#: fact accepted would make the same USDC both spendable in portfolio state and
#: present on HyperCore: the accounting half of the #1486 incident.
RETAIN_RESERVE_ALLOCATION_ON_FAILURE_KEY = "retain_reserve_allocation_on_failure"

#: Hyperliquid mainnet explorer API. Its ``userDetails`` response is the only
#: public source of a HyperCore action's execution error; the Info API ledger
#: records only actions that moved funds.
HYPERLIQUID_EXPLORER_URL = "https://rpc.hyperliquid.xyz/explorer"

#: Last-resort HyperCore vault leader performance fee, as a fraction.
#:
#: The fee differs per vault (leader vaults ~10%, protocol/HLP vaults 0%), so it
#: is resolved per vault by
#: :py:meth:`HypercoreVaultRouting._resolve_vault_performance_fee`; this default
#: applies only when neither the pair metadata nor a live ``leaderCommission``
#: read is available. The value mirrors eth_defi's
#: :py:data:`eth_defi.hyperliquid.constants.HYPERLIQUID_VAULT_PERFORMANCE_FEE`
#: (the source of truth), kept as ``Decimal`` for exact USDC arithmetic.
#:
#: Background and the 2026-06-13 IKAGI #1022 incident: ``.claude/docs/hypercore-vault.md``.
HYPERCORE_DEFAULT_PERFORMANCE_FEE = Decimal(str(HYPERLIQUID_VAULT_PERFORMANCE_FEE))

#: Minimum ``maxFeePerGas`` for HyperEVM transactions (in wei).
#:
#: Keep the historical 4 gwei value as a floor for quiet periods. It must not
#: be used as a ceiling: during the 2026-08-23 HyperAI incident the observed
#: base fee was already 81.88 gwei, so a transaction capped at 4 gwei could
#: not enter a block and was no longer visible through any configured RPC node
#: at timeout.
HYPERCORE_MIN_MAX_FEE_PER_GAS = 4_000_000_000  # 4 gwei

#: Multiplier applied to HyperEVM's next-small-block base fee.
#:
#: HyperEVM's ``eth_gasPrice`` reports the base fee for the next small block.
#: A module transaction can spend several seconds being persisted and handed
#: to the execution model before broadcast. Four times the observed base fee
#: absorbs eleven consecutive maximum base-fee increases when HyperEVM follows
#: the standard EIP-1559 12.5% per-block limit. The unused part of
#: ``maxFeePerGas`` is not paid.
HYPERCORE_MAX_FEE_BASE_FEE_MULTIPLIER = 4

#: ``maxPriorityFeePerGas`` for HyperEVM transactions (in wei).
#:
#: HyperEVM currently reports zero for ``eth_maxPriorityFeePerGas`` and burns
#: priority fees. Follow the chain's zero-tip recommendation instead of using
#: a hard-coded tip.
#: https://hyperliquid.gitbook.io/hyperliquid-docs/for-developers/hyperevm/json-rpc
HYPERCORE_MAX_PRIORITY_FEE_PER_GAS = 0

#: Sanity ceiling for attributing a spot HYPE balance change to one bridge.
#:
#: The protocol fee is 200k HyperEVM gas. At that gas amount, this ceiling
#: corresponds to a 250 gwei base fee. A larger change is more likely unrelated
#: account activity and is left unknown. USDC fees use this economic ceiling
#: converted at the observed HYPE/USD price.
HYPERCORE_MAX_PLAUSIBLE_BRIDGE_FEE_HYPE = Decimal("0.05")


def calculate_hypercore_gas_price_suggestion(
    next_block_base_fee: int,
) -> GasPriceSuggestion:
    """Calculate buffered EIP-1559 pricing for a HyperEVM transaction.

    ``eth_gasPrice`` on HyperEVM returns the next small block's base fee. The
    max fee is deliberately buffered because signing and broadcasting are not
    adjacent operations in the multi-phase vault execution flow.
    """
    assert type(next_block_base_fee) is int, (
        f"Expected integer base fee, got {type(next_block_base_fee)}"
    )
    assert next_block_base_fee >= 0, (
        f"Base fee cannot be negative: {next_block_base_fee}"
    )

    max_fee_per_gas = max(
        HYPERCORE_MIN_MAX_FEE_PER_GAS,
        next_block_base_fee * HYPERCORE_MAX_FEE_BASE_FEE_MULTIPLIER,
    )
    return GasPriceSuggestion(
        method=GasPriceMethod.london,
        base_fee=next_block_base_fee,
        max_priority_fee_per_gas=HYPERCORE_MAX_PRIORITY_FEE_PER_GAS,
        max_fee_per_gas=max_fee_per_gas,
    )


def usdc_to_raw(amount: Decimal) -> int:
    """Convert a human-readable USDC amount to raw 6-decimal integer."""
    return int(amount * 10**USDC_DECIMALS)


def raw_to_usdc(raw: int) -> Decimal:
    """Convert a raw 6-decimal USDC integer to human-readable Decimal."""
    return Decimal(raw) / Decimal(10**USDC_DECIMALS)


def vault_kept_requested_funds(
    equity_before: Decimal,
    equity_after: Decimal,
    requested_raw: int,
) -> bool:
    """Decide whether a phase-1 ``vaultTransfer`` left the vault equity intact.

    HyperCore can reject a withdrawal after the EVM wrapper succeeds, for
    example with ``Vault deposits must be at least $5.`` On 2026-10-28 the
    executor then recorded the untouched amount as stranded in perp. Live
    routing keeps writing that fail-closed marker; ``repair`` uses this check,
    together with HyperCore ledger evidence, before clearing it. The equity
    must match the pre-phase-1 snapshot within the normal NAV-drift margin,
    and the request must be large enough that a payout could not hide inside
    that margin. Only use this for phase-1 failures; a later phase can fail
    after a verified payout.

    :param equity_before: Vault equity read just before phase 1.
    :param equity_after: Vault equity read after the perp wait timed out.
    :param requested_raw: Phase-1 request in raw USDC.
    :return: ``True`` when nothing material left the vault.
    """
    tolerance_raw = usdc_to_raw(get_hypercore_withdrawal_safety_margin(equity_before))
    if requested_raw <= 2 * tolerance_raw:
        return False
    return abs(usdc_to_raw(equity_before) - usdc_to_raw(equity_after)) <= tolerance_raw


def calculate_hypercore_bridge_fee(
    spot_before: dict[str, Decimal],
    spot_after: dict[str, Decimal],
    usdc_principal: Decimal,
    hype_usd_price: float | None,
) -> tuple[Decimal, str] | None:
    """Calculate a plausible observed HyperCore-to-HyperEVM bridge fee.

    Prefer an observed HYPE debit. If HYPE is unchanged, attribute the USDC
    debit beyond the bridge principal instead. A USDC fee has the same economic
    value as the HYPE-denominated gas charge, so its plausibility ceiling must
    scale with HYPE/USD. The fixed 0.01 USDC operational headroom is not a fee
    ceiling: trade #1598 paid 0.01731 USDC when the next HyperEVM block base fee
    rose to 1.196 gwei.

    Balance changes outside protocol-sized bounds are ambiguous and remain
    unknown. If HYPE/USD telemetry is unavailable, retain the legacy 0.01 USDC
    ceiling so ordinary fees are still captured conservatively.
    """
    hype_decrease = (
        spot_before.get("HYPE", Decimal(0))
        - spot_after.get("HYPE", Decimal(0))
    )
    if Decimal(0) < hype_decrease <= HYPERCORE_MAX_PLAUSIBLE_BRIDGE_FEE_HYPE:
        return hype_decrease, "HYPE"
    if hype_decrease != 0:
        return None

    usdc_fee = (
        spot_before.get("USDC", Decimal(0))
        - spot_after.get("USDC", Decimal(0))
        - usdc_principal
    )
    max_plausible_usdc_fee = HYPERCORE_BRIDGE_FEE_MARGIN
    if hype_usd_price is not None:
        max_plausible_usdc_fee = max(
            max_plausible_usdc_fee,
            HYPERCORE_MAX_PLAUSIBLE_BRIDGE_FEE_HYPE
            * Decimal(str(hype_usd_price)),
        )
    if Decimal(0) <= usdc_fee <= max_plausible_usdc_fee:
        return usdc_fee, "USDC"
    return None


class HypercoreWithdrawalVerificationError(Exception):
    """Raised when a Hypercore vault withdrawal cannot be verified on EVM.

    The withdrawal multicall succeeded on HyperEVM but the expected USDC
    did not arrive in the Safe's EVM balance within the timeout period.
    This can happen when any of the three CoreWriter actions
    (``vaultTransfer``, ``transferUsdClass``, ``spotSend``) fail silently
    on HyperCore, or when the HyperCore-to-EVM bridge is delayed or dry.
    """


class HypercoreWithdrawalPreflightError(Exception):
    """Raised when a live Hypercore withdrawal is blocked before broadcast."""


class SettlementBroadcastError(Exception):
    """Raised when a settlement transaction fails to price, sign, broadcast or confirm.

    Carries the :py:class:`~tradeexecutor.state.blockhain_transaction.BlockchainTransaction`
    so callers can always append it to the trade for diagnostics. The
    transaction may be unsigned when preparation failed before broadcast.
    """

    def __init__(self, tx: "BlockchainTransaction", cause: Exception):
        super().__init__(str(cause))
        #: The partial or signed transaction with error information already set.
        self.tx = tx


class HypercoreVaultRoutingState(RoutingState):
    """Routing state for Hypercore vault trades.

    Captures the transaction builder and strategy universe
    needed during a single strategy cycle.
    """

    def __init__(
        self,
        tx_builder: TransactionBuilder,
        strategy_universe: TradingStrategyUniverse,
    ):
        self.tx_builder = tx_builder
        self.strategy_universe = strategy_universe

    def get_reserve_asset(self) -> AssetIdentifier:
        return self.strategy_universe.get_reserve_asset()


class HypercoreVaultRouting(RoutingModel):
    """Route Hypercore vault deposit/withdrawal trades.

    Creates :py:class:`~tradeexecutor.state.blockhain_transaction.BlockchainTransaction`
    objects for Hypercore native vault operations via the Lagoon vault's
    ``TradingStrategyModuleV0`` interface.

    The build functions from :py:mod:`eth_defi.hyperliquid.core_writer` return
    ready-to-sign ``ContractFunction`` objects already wrapped for the Safe.
    These are signed directly with the deployer
    :py:class:`~eth_defi.hotwallet.HotWallet` rather than going through
    ``LagoonTransactionBuilder.sign_transaction()`` which would double-wrap them.
    """

    def __init__(
        self,
        web3: Web3,
        lagoon_vault: LagoonVault | LagoonSatelliteVault,
        deployer: HotWallet,
        reserve_token_address: str,
        simulate: bool = False,
    ):
        """
        :param web3:
            HyperEVM Web3 connection.

        :param lagoon_vault:
            Lagoon vault or HyperEVM satellite Safe with
            ``trading_strategy_module_address`` configured.

        :param deployer:
            Hot wallet for the asset manager / deployer EOA.

        :param reserve_token_address:
            USDC token address (lowercase).

        :param simulate:
            If True, use batched multicall (all 4 steps in one tx) instead of
            two-phase deposit with escrow wait. For Anvil fork testing with
            mock Hypercore Writer contracts.
        """
        super().__init__(
            allowed_intermediary_pairs={},
            reserve_token_address=reserve_token_address,
        )
        self.web3 = web3
        self.lagoon_vault = lagoon_vault
        self.deployer = deployer
        self.chain_id = web3.eth.chain_id
        self.is_testnet = self.chain_id == 998
        self.simulate = simulate
        self._session: HyperliquidSession | None = None

        # Verify deployer is not in big blocks mode.  If left enabled
        # from a previous deployment, all transactions would go to the
        # large block mempool (~1 min confirmation instead of ~1s).
        if not simulate:
            try:
                from eth_defi.hyperliquid.block import fetch_using_big_blocks
                if fetch_using_big_blocks(web3, deployer.address):
                    raise AssertionError(
                        f"Deployer {deployer.address} has big blocks enabled on HyperEVM. "
                        f"This causes ~1 minute confirmation times instead of ~1 second. "
                        f"Disable big blocks before running the strategy."
                    )
            except Exception as e:
                if isinstance(e, AssertionError):
                    raise
                # RPC method may not be available on Anvil forks or
                # non-HyperEVM chains — log and continue.
                logger.debug("Could not check big blocks mode: %s", e)

    @property
    def safe_address(self) -> str:
        return self.lagoon_vault.safe_address

    def _get_session(self) -> HyperliquidSession:
        """Lazily create a Hyperliquid API session."""
        if self._session is None:
            api_url = HYPERLIQUID_TESTNET_API_URL if self.is_testnet else HYPERLIQUID_API_URL
            self._session = create_hyperliquid_session(api_url=api_url)
        return self._session

    def _log_account_mode(self, context: str) -> str | None:
        """Log the Safe's Hyperliquid account mode for diagnostics."""
        session = self._get_session()
        try:
            mode = fetch_user_abstraction_mode(session, user=self.safe_address)
        except Exception as e:
            logger.warning(
                "Could not read Hyperliquid account mode for Safe %s during %s: %s",
                self.safe_address,
                context,
                e,
            )
            return None

        logger.info(
            "Safe %s Hyperliquid account mode during %s: %s",
            self.safe_address,
            context,
            mode,
        )
        return mode

    def create_routing_state(
        self,
        universe: StrategyExecutionUniverse,
        execution_details: dict,
    ) -> HypercoreVaultRoutingState:
        return HypercoreVaultRoutingState(
            tx_builder=execution_details["tx_builder"],
            strategy_universe=cast(TradingStrategyUniverse, universe),
        )

    def perform_preflight_checks_and_logging(
        self,
        pair_universe: PandasPairUniverse,
    ):
        logger.info("Hypercore vault routing details")
        self.reserve_asset_logging(pair_universe)

    def needs_sequential_trade_execution(
        self,
        trades: list[TradeExecution],
    ) -> bool:
        """Hypercore trades must settle before the next trade is prepared.

        Hypercore deposits and withdrawals can:

        - release spendable capital only during settlement, not at phase 1 receipt
        - append extra follow-up transactions during settlement

        Because of this, batching multiple Hypercore trades before settling the
        earlier ones can mis-sequence capital reuse and nonce allocation.
        """
        return len(trades) > 0

    def get_sequential_trade_execution_reason(
        self,
        trades: list[TradeExecution],
    ) -> str | None:
        if not trades:
            return None
        return (
            "Hypercore vault trades release spendable capital only after settlement "
            "and may create follow-up settlement transactions"
        )

    def check_trade_before_execution(self, trade: TradeExecution, *, funded_deposit_raw: int | None = None) -> str | None:
        """Recheck a HyperCore buy before starting its first transaction.

        Sequential execution calls this through ``GenericRouting`` before
        reserving the trade's cash or activating the Safe. Fetching new
        ``vaultDetails`` catches a permission or leader-share change since
        sizing. Normal leader vaults must still have capacity for the amount
        after leaving 5% of the deposit limit unused. A refusal expires a
        planned buy, or stops the retry of an already funded deposit.

        A manual permanent deposit closure is checked first, including for a
        simulated buy or a trade constructed without consulting pricing.

        A full close is expired when the live equity cannot fund a verifiable
        withdrawal above :py:data:`HYPERCORE_FULL_CLOSE_MIN_REMAINDER_RAW`.
        Such a position stays open and valued instead of halting the executor
        in :py:meth:`_get_live_withdrawal_amount_for_close`. Other sells and
        simulate mode avoid the API read. The executor skips this check
        when rebroadcasting an already-started trade.

        :param trade: Planned trade, or a funded deposit being checked before a retry.
        :param funded_deposit_raw: Actual USDC principal already in perp, in raw units.
        :return: No-trade reason for a blocked or unknown trade, else ``None``.
        """
        if trade.is_buy():
            manual = get_manual_deposit_closure(trade.pair)
            if manual is not None:
                return manual.message
        if self.simulate:
            return None
        if not trade.is_buy():
            return self._check_full_close_before_execution(trade)
        vault = HyperliquidVault(session=self._get_session(), vault_address=self._get_vault_address(trade))
        try:
            info = vault.fetch_metadata()
            received_at = time.time()
            status = classify_hyperliquid_vault_deposit(
                info.is_closed,
                info.allow_deposits,
                info.relationship_type,
                info.leader_fraction,
            )
        except (RequestException, ValueError, TimeoutError, KeyError, TypeError, AttributeError) as exc:
            return f"Hyperliquid vaultDetails unavailable before deposit: {type(exc).__name__}"
        if status.deposits_open is False:
            return status.closed_reason
        if status.deposits_open is None:
            return "Hyperliquid vault deposit permission flags unavailable before execution"
        if status.max_deposit == 0:
            return status.capacity_warning
        amount_raw = self._get_raw_usdc_amount(trade) if funded_deposit_raw is None else funded_deposit_raw
        if info.relationship_type == "normal":
            limit = get_hypercore_deposit_limit(info, vault.vault_address, received_at)
            if limit is None:
                return "Current HyperCore deposit limit is unavailable"
            if amount_raw > usdc_to_raw(limit):
                return f"HyperCore deposit {raw_to_usdc(amount_raw)} USDC exceeds the current buffered limit of {limit} USDC"
        if funded_deposit_raw is None:
            if amount_raw < MINIMUM_VAULT_DEPOSIT:
                return f"HyperCore deposit is below the {raw_to_usdc(MINIMUM_VAULT_DEPOSIT)} USDC minimum"
            activation_minimum = MINIMUM_VAULT_DEPOSIT + DEFAULT_ACTIVATION_AMOUNT
            if amount_raw < activation_minimum:
                try:
                    activated = is_account_activated(self.web3, self.safe_address)
                except (RequestException, TimeoutError, ValueError, Web3Exception) as exc:
                    return f"HyperCore Safe activation status is unavailable: {type(exc).__name__}"
                if not activated:
                    return f"HyperCore deposit is below the minimum with Safe activation ({raw_to_usdc(activation_minimum)} USDC)"
        return None

    def _check_full_close_before_execution(self, trade: TradeExecution) -> str | None:
        """Expire a full close whose live equity cannot be withdrawn verifiably.

        A close that would leave the 6.50 USDC remainder must also withdraw at
        least the 1.50 USDC drift floor. Smaller requests can lose their whole
        movement to the 0.20 USDC follow-up tolerance and the bridge fee
        margin, then fail sale settlement. That limit equals the 8 USDC
        accepted residual, so an expired close only ever keeps a position that
        a verified close would have written off anyway.

        :param trade: Still-planned HyperCore vault sell.
        :return: No-trade reason, or ``None`` for partial sells, cleanup and fundable closes.
        """
        if not trade.is_sell() or TradeFlag.close not in trade.flags or trade.other_data.get("hypercore_small_position_cleanup"):
            return None
        vault_address = self._get_vault_address(trade)
        equity = fetch_user_vault_equity(
            self._get_session(),
            user=self.safe_address,
            vault_address=vault_address,
            bypass_cache=True,
        )
        if equity is None:
            return "Hyperliquid vault equity lookup returned no position before full close"
        # Setup can resize the request down to the vault's live liquidity cap,
        # so the smaller of the two decides whether a close is verifiable.
        max_withdrawable = HyperliquidVault(session=self._get_session(), vault_address=vault_address).fetch_info(
            user=self.safe_address,
        ).max_withdrawable
        withdrawable = min(equity.equity, max_withdrawable)
        if withdrawable <= HYPERCORE_ACCEPTED_RESIDUAL_USD:
            return (
                f"Hyperliquid vault equity {equity.equity} USDC, withdrawable {max_withdrawable} USDC, "
                f"cannot fund a verifiable withdrawal above the "
                f"{raw_to_usdc(HYPERCORE_FULL_CLOSE_MIN_REMAINDER_RAW)} USDC minimum remainder"
            )
        return None

    # ------------------------------------------------------------------
    # Transaction building helpers
    # ------------------------------------------------------------------

    def _sign_module_call(
        self,
        fn: ContractFunction,
        gas_limit: int = HYPERCORE_MULTICALL_GAS,
        notes: str = "",
        logical_function_name: str | None = None,
    ) -> BlockchainTransaction:
        """Sign a TradingStrategyModuleV0 call and create a BlockchainTransaction.

        The build functions from ``eth_defi.hyperliquid.core_writer`` return
        ``module.functions.performCall(...)`` or ``module.functions.multicall(...)``
        objects already addressed to the module contract. We sign them directly
        with the deployer hot wallet.

        Uses dynamically buffered gas pricing to avoid underpricing during
        multi-phase settlement. See
        :py:func:`calculate_hypercore_gas_price_suggestion`.

        :param fn:
            Bound ``ContractFunction`` already wrapped through the trading strategy module.

        :param gas_limit:
            Gas limit for the transaction.

        :param notes:
            Human-readable notes for diagnostics.

        :return:
            Signed :py:class:`BlockchainTransaction`.
        """
        function_name = logical_function_name or fn.fn_name
        tx_params = {
            "chainId": self.chain_id,
            "from": self.deployer.address,
            "gas": gas_limit,
        }

        blockchain_tx = BlockchainTransaction(
            type=BlockchainTransactionType.lagoon_vault,
            chain_id=self.chain_id,
            from_address=self.deployer.address,
            contract_address=fn.address,
            function_selector=fn.fn_name,
            details={**tx_params, "function": function_name},
            asset_deltas=[],
            notes=notes,
        )

        # HyperEVM defines eth_gasPrice as the next small block's base fee.
        # Do not fall back to a stale fixed value if this RPC call fails: signing
        # without a trustworthy current price recreates the dropped transaction
        # failure this pricing path is meant to prevent.
        try:
            next_block_base_fee = self.web3.eth.gas_price
            gas_price_suggestion = calculate_hypercore_gas_price_suggestion(
                next_block_base_fee,
            )
            tx_data = fn.build_transaction(tx_params)
            # HyperEVM was historically configured with Web3's legacy gas-price
            # strategy, which may add gasPrice while filling defaults. Apply our
            # London fields last so the signer never receives mixed fee styles.
            apply_gas(tx_data, gas_price_suggestion)
            blockchain_tx.details = {**tx_data, "function": function_name}
            signed_tx = self.deployer.sign_transaction_with_new_nonce(tx_data)
        except Exception as e:
            # Preserve gas-pricing and signing failures as trade diagnostics so
            # settlement callers can mark any already-moved USDC as stranded.
            blockchain_tx.revert_reason = f"Transaction preparation failed: {e}"
            blockchain_tx.status = False
            raise SettlementBroadcastError(blockchain_tx, e) from e

        logger.info(
            "HyperEVM gas for %s: next-block baseFee=%d (%.2f gwei), "
            "maxFeePerGas=%d (%.2f gwei), maxPriorityFeePerGas=%d (%.2f gwei)",
            notes or fn.fn_name,
            next_block_base_fee,
            next_block_base_fee / 1e9,
            gas_price_suggestion.max_fee_per_gas,
            gas_price_suggestion.max_fee_per_gas / 1e9,
            gas_price_suggestion.max_priority_fee_per_gas,
            gas_price_suggestion.max_priority_fee_per_gas / 1e9,
        )

        blockchain_tx.signed_bytes = hexbytes_to_hex_str(signed_tx.rawTransaction)
        blockchain_tx.signed_tx_object = encode_pickle_over_json(signed_tx)
        blockchain_tx.tx_hash = hexbytes_to_hex_str(signed_tx.hash)
        blockchain_tx.nonce = signed_tx.nonce
        return blockchain_tx

    def _get_vault_address(self, trade: TradeExecution) -> str:
        """Extract the Hypercore vault address from the trade pair."""
        vault_addr = trade.pair.pool_address
        assert vault_addr, f"No pool_address set for Hypercore vault pair: {trade.pair}"
        return vault_addr

    def _broadcast_and_confirm_settlement_tx(
        self,
        tx: BlockchainTransaction,
        timeout: float = 120,
    ) -> dict:
        """Broadcast a settlement phase tx through all RPC nodes and wait for receipt.

        Settlement phase transactions (phase 2/3 of deposits and withdrawals) were
        previously sent through a single RPC node via ``send_raw_transaction`` +
        ``wait_for_transaction_receipt``.  If that single node dropped the tx or
        HyperEVM was momentarily congested, the transaction was never picked up by
        other nodes and the 120 s timeout expired, stranding USDC.

        This method uses :py:func:`~eth_defi.confirmation.wait_and_broadcast_multiple_nodes`
        to broadcast through all configured :py:class:`~eth_defi.provider.fallback.FallbackProvider`
        nodes, matching the reliability of phase 1 broadcasts.

        On success, sets confirmation information on the ``BlockchainTransaction``.
        On failure, sets error information (``revert_reason``) on the transaction
        so that :py:meth:`~tradeexecutor.state.trade.TradeExecution.get_revert_reason`
        returns a meaningful message.

        :param tx:
            Signed :py:class:`BlockchainTransaction` to broadcast.
        :param timeout:
            Maximum seconds to wait for confirmation.
        :return:
            Transaction receipt dict.
        :raises Exception:
            On broadcast or confirmation failure.  The ``tx`` object will have
            error information set before the exception propagates.
        """
        signed_tx = SignedTransactionWithNonce(
            rawTransaction=HexBytes(tx.signed_bytes),
            hash=HexBytes(tx.tx_hash),
            r=0,
            s=0,
            v=0,
            address=tx.from_address,
            nonce=tx.nonce,
            source=tx.details,
        )

        # Detect multi-node availability.  get_fallback_provider() unwraps
        # MEVBlockerProvider → FallbackProvider, so we cover both direct and
        # wrapped setups.  Fall back to single-node only when no fallback
        # provider exists at all (e.g. plain Anvil in tests).
        has_fallback = True
        try:
            get_fallback_provider(self.web3)
        except AssertionError:
            has_fallback = False

        try:
            if has_fallback:
                receipts = wait_and_broadcast_multiple_nodes(
                    self.web3,
                    [signed_tx],
                    max_timeout=datetime.timedelta(seconds=timeout),
                    confirmation_block_count=0,
                    node_switch_timeout=datetime.timedelta(minutes=1),
                    check_nonce_validity=False,
                )
                receipt = receipts[HexBytes(tx.tx_hash)]
            else:
                # Single-provider fallback (e.g. Anvil tests)
                self.web3.eth.send_raw_transaction(HexBytes(tx.signed_bytes))
                receipt = self.web3.eth.wait_for_transaction_receipt(
                    HexBytes(tx.tx_hash), timeout=timeout,
                )
        except Exception as e:
            # Set error info on the tx so get_revert_reason() works
            tx.revert_reason = f"Settlement tx broadcast/confirmation failed: {e}"
            tx.status = False
            raise

        ts = native_datetime_utc_now()

        revert_reason = None
        if receipt["status"] != 1:
            try:
                revert_reason = fetch_transaction_revert_reason(
                    self.web3, HexBytes(tx.tx_hash),
                )
            except Exception:
                revert_reason = "Transaction reverted (revert reason unavailable)"

        tx.set_confirmation_information(
            ts=ts,
            block_number=receipt["blockNumber"],
            block_hash=receipt["blockHash"].hex(),
            realised_gas_price=receipt.get("effectiveGasPrice", 0),
            realised_gas_units_consumed=receipt["gasUsed"],
            status=receipt["status"] == 1,
            revert_reason=revert_reason,
        )

        return receipt

    def _get_raw_usdc_amount(self, trade: TradeExecution) -> int:
        """Get the raw USDC amount (6 decimals) for the trade."""
        planned_reserve = trade.get_planned_reserve()
        return usdc_to_raw(planned_reserve)

    def _get_live_withdrawal_amount_for_close(
        self,
        trade: TradeExecution,
        planned_raw: int,
        vault_address: str,
    ) -> int:
        """Query live vault equity and return the authoritative withdrawal amount.

        Hyperliquid has no "withdraw all" API — ``vaultTransfer`` requires an
        exact USD amount.  If we pass a value that exceeds the vault's current
        equity (even by a fraction), HyperCore silently rejects the withdrawal:
        the EVM precompile tx succeeds but zero USDC moves.

        For full position closes (``TradeFlag.close``), the planned reserve set
        at trade-creation time can drift from actual vault equity due to fees,
        PnL, or NAV changes.  This method fetches the **live** equity from the
        ``userVaultEquities`` API and uses it directly as the withdrawal amount.
        The planned value serves only as a stale reference — if the two
        disagree by more than :py:data:`HYPERCORE_LIKELY_CLOSE_TOLERANCE`, we
        log a loud warning but still trust the live equity because aborting
        here can freeze a legitimate close on ordinary NAV drift alone.

        The live amount is stored in ``trade.other_data`` so that settlement
        phases 2-3 use the same value that phase 1's ``vaultTransfer`` was
        built with.

        :param trade:
            The closing trade.  Must have ``TradeFlag.close`` in its flags.
        :param planned_raw:
            Raw USDC amount (6 decimals) from ``trade.get_planned_reserve()``.
        :param vault_address:
            Hypercore vault address to query equity for.
        :return:
            Raw USDC amount to withdraw (the live vault equity).
        :raises AssertionError:
            If the vault has no position.
        """
        session = self._get_session()

        # 1. Fetch the live vault equity — bypass cache to get a fresh read
        #    right before we build the withdrawal tx.
        equity = fetch_user_vault_equity(
            session,
            user=self.safe_address,
            vault_address=vault_address,
            bypass_cache=True,
        )

        # 2. A close trade must have an existing vault position.
        #    If the API returns None the position has already been withdrawn
        #    or was never opened — something is very wrong.
        assert equity is not None, (
            f"Cannot close vault position: fetch_user_vault_equity returned None "
            f"for Safe {self.safe_address} in vault {vault_address}. "
            f"The position may already be withdrawn."
        )

        live_raw = usdc_to_raw(equity.equity)

        # 3. WARNING: Do not abort a live close just because planned_reserve
        #    drifted too far from current vault equity.
        #    Planned reserve is created earlier in the cycle and can become
        #    stale on real HyperCore vaults.  The live API read is the
        #    authoritative amount for phase 1.  We keep the ratio check only
        #    as a loud operator signal in logs so unexpected drift is visible.
        if planned_raw > 0 and live_raw < planned_raw * HYPERCORE_LIKELY_CLOSE_TOLERANCE:
            logger.warning(
                "Full close planned/live drift is large for Safe %s in vault %s: "
                "planned %s USDC (%d raw), live %s USDC (%d raw), ratio %.4f, "
                "warning threshold %.4f. Continuing with live equity because "
                "aborting here can freeze a legitimate close on NAV drift alone.",
                self.safe_address,
                vault_address,
                raw_to_usdc(planned_raw),
                planned_raw,
                equity.equity,
                live_raw,
                live_raw / planned_raw,
                HYPERCORE_LIKELY_CLOSE_TOLERANCE,
            )

        # 4. Subtract a safety margin from the live equity to account for
        #    NAV drift between the API read and HyperCore action execution.
        #    HyperCore silently rejects vaultTransfer withdrawals that exceed
        #    actual equity — even by 1 raw USDC.  The vault NAV fluctuates
        #    due to fees, PnL, and mark-to-market during the ~2-5 s between
        #    reading the API and HyperCore processing the queued action.
        #    Small-position cleanup uses a smaller adaptive margin so the
        #    normal relative/floor margin does not strand a material share of
        #    a 3–5 USDC position. Its settlement path has larger automatic
        #    retries if the first attempt silently no-ops.
        safety_margin_raw = self._get_full_close_safety_margin_raw(trade, live_raw)
        safe_raw = live_raw - safety_margin_raw
        conservative_first_stage = trade.other_data.get(
            "hypercore_first_stage_conservative_reserve_usd"
        )
        if conservative_first_stage is not None:
            conservative_first_stage_raw = usdc_to_raw(
                Decimal(str(conservative_first_stage))
            )
            safe_raw = min(safe_raw, conservative_first_stage_raw)
            trade.other_data["hypercore_first_stage_conservative_raw"] = (
                conservative_first_stage_raw
            )
        assert safe_raw > 0, (
            f"Live vault equity {live_raw} raw ({equity.equity} USDC) is too small to "
            f"withdraw after subtracting safety margin {safety_margin_raw} raw"
        )

        logger.info(
            "Full close: live vault equity %s USDC (%d raw), "
            "safety margin %d raw, withdrawal amount %d raw (%s USDC), "
            "planned %s USDC (%d raw) for Safe %s, vault %s",
            equity.equity, live_raw,
            safety_margin_raw, safe_raw, raw_to_usdc(safe_raw),
            raw_to_usdc(planned_raw), planned_raw,
            self.safe_address, vault_address,
        )

        # 5. Store the safe amount in trade.other_data so settlement can read
        #    it back.  Phases 2-3 (transferUsdClass, sendAsset) must use the
        #    same amount that phase 1's vaultTransfer was built with.
        trade.other_data["hypercore_capped_withdrawal_raw"] = safe_raw
        trade.other_data["hypercore_first_stage_requested_raw"] = safe_raw

        return safe_raw

    def _get_full_close_safety_margin_raw(
        self,
        trade: TradeExecution,
        available_raw: int,
    ) -> int:
        """Return the equity a full-close redemption leaves in the vault.

        Normal strategy withdrawals leave max(0.5% of the available amount,
        1.50 USDC) for NAV drift, and never less than
        :py:data:`HYPERCORE_FULL_CLOSE_MIN_REMAINDER_RAW`, because HyperCore
        rejects a withdrawal whose remainder falls under its 5 USDC minimum.
        ``correct-accounts`` cleanup uses a fixed 0.10 USDC margin and rejects
        amounts that cannot produce verifiable movement in every later phase.
        """
        if trade.other_data.get("hypercore_small_position_cleanup"):
            if available_raw <= HYPERCORE_SMALL_POSITION_CLEANUP_MIN_REDEMPTION_RAW:
                raise HypercoreWithdrawalPreflightError(
                    f"HyperCore cleanup has only {raw_to_usdc(available_raw)} USDC available; "
                    f"more than {raw_to_usdc(HYPERCORE_SMALL_POSITION_CLEANUP_MIN_REDEMPTION_RAW)} "
                    "USDC is required to verify every withdrawal phase"
                )
            return HYPERCORE_SMALL_POSITION_CLEANUP_INITIAL_SAFETY_MARGIN_RAW
        return max(
            usdc_to_raw(get_hypercore_withdrawal_safety_margin(raw_to_usdc(available_raw))),
            HYPERCORE_FULL_CLOSE_MIN_REMAINDER_RAW,
        )

    def _get_withdrawal_cap_drift_tolerance_raw(
        self,
        trade: TradeExecution,
        requested_raw: int,
    ) -> int:
        """Return allowed drift between planned and fresh withdrawal caps.

        The cap-drift tolerance decides whether resizing a stale request is
        acceptable; it does not decide how much headroom to leave below the
        fresh cap. Normal withdrawals use the same 0.5%/1.50 USDC equation so
        the pmalt 2.494979 USDC movement is recoverable, but cleanup retains a
        fixed 1.50 USDC tolerance independently of its 0.10 USDC headroom.
        """
        if trade.other_data.get("hypercore_small_position_cleanup"):
            return HYPERCORE_WITHDRAWAL_PREFLIGHT_CAP_TOLERANCE_FLOOR_RAW
        return usdc_to_raw(
            get_hypercore_withdrawal_safety_margin(raw_to_usdc(requested_raw))
        )

    def _check_live_withdrawal_preconditions(
        self,
        trade: TradeExecution,
        requested_raw: int,
        vault_address: str,
    ) -> int:
        """Check live Hypercore withdrawal eligibility before broadcasting.

        HyperCore withdrawals can be blocked by per-user lock-up periods and
        per-vault liquidity constraints. The strategy model already checks
        these when planning trades, but the state can change before the live
        execution phase, so re-check right before building phase 1.

        :return:
            Raw USDC amount to use for the withdrawal. This is normally the
            requested amount, but can be capped to the live max-withdrawable
            when the over-request is within the configured NAV-drift tolerance.
        """
        session = self._get_session()
        vault = HyperliquidVault(session=session, vault_address=vault_address)
        vault_info = vault.fetch_info(user=self.safe_address)
        max_withdrawable_raw = usdc_to_raw(vault_info.max_withdrawable)

        if vault_info.max_withdrawable <= 0:
            raise HypercoreWithdrawalPreflightError(
                f"Hypercore withdrawal blocked for Safe {self.safe_address} in vault {vault_address}: "
                "vault reports zero max_withdrawable liquidity."
            )

        user_equity = fetch_user_vault_equity(
            session,
            user=self.safe_address,
            vault_address=vault_address,
            bypass_cache=True,
        )
        if user_equity is None:
            raise HypercoreWithdrawalPreflightError(
                f"Hypercore withdrawal blocked for Safe {self.safe_address} in vault {vault_address}: "
                "user equity lookup returned no position data."
            )

        if not user_equity.is_lockup_expired:
            raise HypercoreWithdrawalPreflightError(
                f"Hypercore withdrawal blocked for Safe {self.safe_address} in vault {vault_address}: "
                f"user lock-up remains active until {user_equity.locked_until} "
                f"({user_equity.lockup_remaining} remaining)."
            )

        # 2026-04-16 HyperAI incident:
        # Keep this pre-phase-1 vault equity snapshot. Do not replace this with
        # a settlement-time API read, because fast ``vaultTransfer`` settlement
        # can already have reduced vault equity before receipt handling starts.
        if not hasattr(trade, "other_data") or trade.other_data is None:
            trade.other_data = {}
        trade.other_data["hypercore_phase1_vault_equity_usdc"] = str(user_equity.equity)

        # Start with the strategy-planned amount. In the common path the live
        # preflight is only a check and this value is returned unchanged.
        effective_requested_raw = requested_raw
        if requested_raw > max_withdrawable_raw:
            # HyperCore reports the live withdrawal cap in USDC decimals.
            # Between trade planning and setup_trades() this can move because
            # vault equity and max_withdrawable are live HyperCore values,
            # while the trade was planned from state/pricing snapshots taken
            # slightly earlier.
            overshoot_raw = requested_raw - max_withdrawable_raw
            cap_drift_tolerance_raw = self._get_withdrawal_cap_drift_tolerance_raw(
                trade,
                requested_raw,
            )
            if overshoot_raw <= cap_drift_tolerance_raw:
                # A strict abort here is worse than a normal live-NAV cap
                # because sequential execution stops at the first exception.
                # Do not request the exact fresh cap: it may move again before
                # HyperCore processes the queued vaultTransfer and then silently
                # no-op. Headroom is calculated separately from the fresh cap;
                # cleanup trades therefore keep their specialised 0.10 USDC
                # execution margin without narrowing cap-drift tolerance.
                safety_margin_raw = self._get_full_close_safety_margin_raw(
                    trade,
                    max_withdrawable_raw,
                )
                safe_max_withdrawable_raw = max_withdrawable_raw - safety_margin_raw
                if safe_max_withdrawable_raw <= 0:
                    raise HypercoreWithdrawalPreflightError(
                        f"Hypercore withdrawal blocked for Safe {self.safe_address} in vault {vault_address}: "
                        f"current max_withdrawable {vault_info.max_withdrawable} USDC is too small after "
                        f"the {raw_to_usdc(safety_margin_raw)} USDC safety margin."
                    )
                logger.warning(
                    "Hypercore withdrawal request for Safe %s in vault %s is %d raw USDC "
                    "(%s USDC) above current max_withdrawable %s USDC; capping withdrawal "
                    "from %d raw (%s USDC) to %d raw (%s USDC), leaving %d raw (%s USDC) safety margin",
                    self.safe_address,
                    vault_address,
                    overshoot_raw,
                    raw_to_usdc(overshoot_raw),
                    vault_info.max_withdrawable,
                    requested_raw,
                    raw_to_usdc(requested_raw),
                    safe_max_withdrawable_raw,
                    raw_to_usdc(safe_max_withdrawable_raw),
                    safety_margin_raw,
                    raw_to_usdc(safety_margin_raw),
                )
                effective_requested_raw = safe_max_withdrawable_raw
                # Settlement phases 2-3 must use exactly the same amount that
                # phase 1 was built with. Reuse the existing key used by
                # full-close live-equity caps so downstream code remains on a
                # single path.
                trade.other_data["hypercore_capped_withdrawal_raw"] = effective_requested_raw
                trade.other_data["hypercore_first_stage_requested_raw"] = effective_requested_raw
            else:
                # A larger gap is not the 2026-04-15 dust-drift incident.
                # Preserve the original fail-fast behaviour for material
                # liquidity shortages, wrong vault/state issues, or genuinely
                # stale strategy decisions.
                raise HypercoreWithdrawalPreflightError(
                    f"Hypercore withdrawal blocked for Safe {self.safe_address} in vault {vault_address}: "
                    f"requested {raw_to_usdc(requested_raw)} USDC exceeds current max_withdrawable "
                    f"{vault_info.max_withdrawable} USDC."
                )

        # A normal request below the 1.50 USDC drift floor can lose its whole
        # movement to the follow-up tolerance and bridge fee margin, then fail
        # sale settlement after USDC has left the vault. The execution preflight
        # expires such closes; this catches a cap that moved between the reads.
        minimum_raw = 1 if trade.other_data.get("hypercore_small_position_cleanup") else HYPERCORE_WITHDRAWAL_SAFETY_MARGIN_FLOOR_RAW
        if effective_requested_raw < minimum_raw:
            raise HypercoreWithdrawalPreflightError(
                f"Hypercore withdrawal blocked for Safe {self.safe_address} in vault {vault_address}: "
                f"effective withdrawal after live cap is {raw_to_usdc(effective_requested_raw)} USDC."
            )

        logger.info(
            "Hypercore withdrawal preflight ok for Safe %s in vault %s: "
            "requested %s USDC, max_withdrawable %s USDC, lock-up expired at %s",
            self.safe_address,
            vault_address,
            raw_to_usdc(effective_requested_raw),
            vault_info.max_withdrawable,
            user_equity.locked_until,
        )
        return effective_requested_raw

    def _fetch_safe_evm_usdc_balance(self) -> int:
        """Read the Safe's EVM USDC balance (raw, 6 decimals).

        :return:
            Raw USDC balance in the Safe on HyperEVM.
        """
        from eth_defi.abi import get_deployed_contract
        usdc_contract = get_deployed_contract(
            self.web3,
            "centre/ERC20.json",
            Web3.to_checksum_address(self.reserve_token_address),
        )
        return usdc_contract.functions.balanceOf(
            Web3.to_checksum_address(self.safe_address)
        ).call()

    def _fetch_safe_spot_free_usdc_balance(self) -> Decimal:
        """Read the Safe's free HyperCore spot USDC balance."""
        return self._fetch_safe_spot_free_balances().get("USDC", Decimal(0))

    def _fetch_safe_spot_free_balances(self) -> dict[str, Decimal]:
        """Read the Safe's free HyperCore spot balances."""
        state = fetch_spot_clearinghouse_state(
            self._get_session(),
            user=self.safe_address,
        )
        return {
            balance.coin: balance.total - balance.hold
            for balance in state.balances
        }

    def _fetch_hype_usd_price(self) -> float | None:
        """Fetch the current HYPE/USD mid price for cost accounting.

        Settlement must not fail merely because the price telemetry endpoint is
        unavailable, so callers record the native gas amount regardless.
        """
        try:
            response = self._get_session().post_info({"type": "allMids"})
            price = response.json().get("HYPE")
            return float(price) if price is not None else None
        except Exception as e:
            logger.warning("Could not fetch HYPE/USD price for cost accounting: %s", e)
            return None

    def _get_trade_gas_cost(self, trade: TradeExecution) -> Decimal | None:
        """Sum confirmed HyperEVM transaction gas for a fully observed trade."""
        if not trade.blockchain_transactions:
            return None

        total_wei = 0
        for tx in trade.blockchain_transactions:
            if (
                type(tx.realised_gas_units_consumed) is not int
                or type(tx.realised_gas_price) is not int
                or tx.realised_gas_price <= 0
            ):
                return None
            total_wei += tx.realised_gas_units_consumed * tx.realised_gas_price

        return Decimal(total_wei) / Decimal(10**18)

    def _fetch_safe_perp_withdrawable_balance(self) -> Decimal:
        """Read the Safe's HyperCore perp withdrawable USDC balance."""
        state = fetch_perp_clearinghouse_state(
            self._get_session(),
            user=self.safe_address,
        )
        return state.withdrawable

    def _wait_for_usdc_arrival(
        self,
        baseline_balance_raw: int,
        expected_increase_raw: int,
        timeout: float = 30.0,
        poll_interval: float = 2.0,
    ) -> int:
        """Poll the Safe's EVM USDC balance until withdrawn USDC arrives.

        The HyperCore-to-EVM bridge (``spotSend``) has async latency of
        typically 2-10 seconds.  This method polls until the Safe's USDC
        balance has increased by at least *expected_increase_raw*.

        :param baseline_balance_raw:
            Safe's EVM USDC balance (raw) captured before the withdrawal.
        :param expected_increase_raw:
            Expected USDC increase in raw units (6 decimals).
        :param timeout:
            Maximum seconds to wait.
        :param poll_interval:
            Seconds between balance polls.
        :return:
            Actual USDC increase in raw units.
        :raises HypercoreWithdrawalVerificationError:
            If USDC does not arrive within the timeout.
        """
        # Temporary stop-gap: accept a slightly smaller bridged amount here.
        # This covers minor drift between the requested phase 3 bridge amount
        # and the final EVM arrival, while still logging both numbers so we can
        # see whether the gap looks like ordinary fee/rounding behaviour or a
        # genuine settlement failure.
        #
        # Cross-reference in upstream eth_defi package:
        # - `eth_defi.hyperliquid.core_writer.compute_spot_to_evm_withdrawal_amount()`
        # - `eth_defi.hyperliquid.core_writer.build_hypercore_send_asset_to_evm_call()`
        # - `deps/web3-ethereum-defi/docs/README-Hypercore-guard.md`
        expected_increase_threshold_raw = max(
            expected_increase_raw - HYPERCORE_FOLLOW_UP_PHASE_TOLERANCE_RAW,
            0,
        )
        deadline = time.time() + timeout
        attempt = 0

        logger.info(
            "Waiting for Hypercore phase 3 USDC arrival in Safe %s: "
            "baseline %d raw, expected %d raw, threshold %d raw, tolerance slack %d raw",
            self.safe_address,
            baseline_balance_raw,
            expected_increase_raw,
            expected_increase_threshold_raw,
            expected_increase_raw - expected_increase_threshold_raw,
        )

        # Initial delay: give the bridge time to process
        time.sleep(poll_interval)

        while True:
            attempt += 1
            current_balance_raw = self._fetch_safe_evm_usdc_balance()
            increase = current_balance_raw - baseline_balance_raw

            if increase >= expected_increase_threshold_raw:
                logger.info(
                    "USDC arrived in Safe %s after %d poll(s): "
                    "+%d raw (expected at least %d raw, planned %d raw)",
                    self.safe_address, attempt,
                    increase, expected_increase_threshold_raw, expected_increase_raw,
                )
                return increase

            remaining = deadline - time.time()
            if remaining <= 0:
                raise HypercoreWithdrawalVerificationError(
                    f"USDC did not arrive in Safe {self.safe_address} within {timeout}s. "
                    f"Expected increase at threshold: {expected_increase_threshold_raw} raw "
                    f"(planned {expected_increase_raw} raw), "
                    f"actual increase: {increase} raw, "
                    f"baseline: {baseline_balance_raw} raw, "
                    f"current: {current_balance_raw} raw, "
                    f"after {attempt} poll(s). "
                    f"The HyperCore-to-EVM bridge may be dry or one of the "
                    f"CoreWriter actions (vaultTransfer/transferUsdClass/spotSend) "
                    f"failed silently on HyperCore."
                )

            logger.info(
                "Waiting for USDC in Safe %s: baseline %d raw, current %d raw, "
                "increase %d/%d raw (planned %d raw, %.0fs remaining, poll #%d)",
                self.safe_address,
                baseline_balance_raw,
                current_balance_raw,
                increase,
                expected_increase_threshold_raw,
                expected_increase_raw,
                remaining,
                attempt,
            )
            time.sleep(min(poll_interval, remaining))

    def _wait_for_deposit_spot_to_perp_transfer(
        self,
        spot_baseline: Decimal,
        perp_baseline: Decimal,
        expected_increase_raw: int,
        timeout: float = 60.0,
        poll_interval: float = 2.0,
    ) -> tuple[Decimal, Decimal]:
        """Prove the deposit ``spot -> perp`` transfer before the vault action.

        This is the safety boundary introduced after HyperAI trade #1486
        (Citadel, 2026-07-30). Its EVM phase-2 receipt was successful, but
        HyperCore applied only ``transferUsdClass(spot->perp)`` and silently
        skipped the following ``vaultTransfer(perp->vault)``. A receipt is
        consequently evidence only that the CoreWriter request reached EVM;
        it is not evidence that either, or both, HyperCore balance changes
        happened.

        The caller has already waited for the EVM escrow to clear, then captures
        fresh spot and perp baselines immediately before sending the transfer.
        We require both of the following from the Info API before the next
        irreversible action is permitted:

        1. Free HyperCore spot USDC decreased by the expected deposit amount.
        2. HyperCore perp withdrawable USDC increased by the same amount.

        USDC is represented to six decimals, matching the raw transfer amount,
        so this proof uses no monetary tolerance.  Vault NAV, trade slippage,
        and leader-performance-fee tolerances do not apply to this internal
        class transfer.  Requiring the full coherent movement on both sides
        prevents a vault action from being sent with insufficient perp USDC.
        """
        expected_increase = raw_to_usdc(expected_increase_raw)
        deadline = time.time() + timeout
        attempt = 0

        while True:
            attempt += 1
            current_spot = self._fetch_safe_spot_free_usdc_balance()
            current_perp = self._fetch_safe_perp_withdrawable_balance()
            spot_decrease = spot_baseline - current_spot
            perp_increase = current_perp - perp_baseline

            if spot_decrease >= expected_increase and perp_increase >= expected_increase:
                logger.info(
                    "HyperCore deposit spot->perp transfer verified for Safe %s after %d poll(s): "
                    "spot decrease %s USDC, perp increase %s USDC (expected %s USDC)",
                    self.safe_address,
                    attempt,
                    spot_decrease,
                    perp_increase,
                    expected_increase,
                )
                return current_spot, current_perp

            remaining = deadline - time.time()
            if remaining <= 0:
                raise HypercoreWithdrawalVerificationError(
                    f"HyperCore deposit spot->perp transfer could not be verified for Safe "
                f"{self.safe_address} within {timeout}s. Expected "
                    f"{expected_increase} USDC movement, observed spot decrease "
                    f"{spot_decrease} USDC and perp increase {perp_increase} USDC. "
                    f"Baseline spot/perp: {spot_baseline}/{perp_baseline}; current "
                    f"spot/perp: {current_spot}/{current_perp}; after {attempt} poll(s)."
                )

            logger.info(
                "Waiting for HyperCore deposit spot->perp transfer for Safe %s: "
                "spot decrease %s/%s USDC, perp increase %s/%s USDC "
                "(%.0fs remaining, poll #%d)",
                self.safe_address,
                spot_decrease,
                expected_increase,
                perp_increase,
                expected_increase,
                remaining,
                attempt,
            )
            time.sleep(min(poll_interval, remaining))

    def _wait_for_perp_withdrawable_balance(
        self,
        baseline_balance: Decimal,
        expected_increase_raw: int,
        relative_tolerance: Decimal | None = None,
        performance_fee_tolerance: Decimal | None = None,
        timeout: float = 30.0,
        poll_interval: float = 2.0,
    ) -> Decimal:
        """Poll HyperCore perp withdrawable USDC until the withdrawal reaches perp.

        :param performance_fee_tolerance:
            Worst-case HyperCore leader performance fee (in USDC) for this
            withdrawal. HyperCore deducts the leader performance fee from the
            redeemed profit, so the net amount arriving in perp can be smaller
            than the gross requested amount by up to this fee. When provided
            and larger than the relative tolerance, it becomes the maximum
            accepted phase-1 shortfall. See
            :py:data:`HYPERCORE_DEFAULT_PERFORMANCE_FEE`.
        """
        expected_increase = raw_to_usdc(expected_increase_raw)
        if relative_tolerance is None:
            relative_tolerance = HYPERCORE_RELATIVE_BALANCE_TOLERANCE
        # A HyperCore vault redemption can be reduced by the leader performance
        # fee (deducted on or before withdrawal). Allow the worst-case fee as
        # the maximum acceptable phase-1 shortfall so a successful but
        # fee-reduced withdrawal is not mistaken for a silent no-op.
        accepted_tolerance = max(
            Decimal("0.10"),
            expected_increase * relative_tolerance,
            performance_fee_tolerance or Decimal(0),
        )
        gross_expected_balance = baseline_balance + expected_increase
        expected_balance = gross_expected_balance - accepted_tolerance
        deadline = time.time() + timeout
        attempt = 0

        while True:
            attempt += 1
            current_balance = self._fetch_safe_perp_withdrawable_balance()

            if current_balance >= expected_balance:
                observed_shortfall = gross_expected_balance - current_balance
                if observed_shortfall > expected_increase * relative_tolerance:
                    # The withdrawal succeeded but arrived short of the gross
                    # request beyond ordinary drift. This is the HyperCore
                    # leader performance fee being deducted from redeemed
                    # profit; log it so it is visible in operator diagnostics.
                    logger.info(
                        "HyperCore performance fee deduction observed for Safe %s: "
                        "perp arrival %s USDC is %s USDC below the gross requested %s USDC "
                        "(within the %s USDC performance-fee tolerance).",
                        self.safe_address,
                        current_balance,
                        observed_shortfall,
                        gross_expected_balance,
                        accepted_tolerance,
                    )
                logger.info(
                    "Perp withdrawable balance is ready for Safe %s after %d poll(s): "
                    "%s USDC (expected at least %s USDC, tolerance %s USDC)",
                    self.safe_address,
                    attempt,
                    current_balance,
                    expected_balance,
                    accepted_tolerance,
                )
                return current_balance

            remaining = deadline - time.time()
            if remaining <= 0:
                raise HypercoreWithdrawalVerificationError(
                    f"Perp withdrawable USDC did not reach {expected_balance} for Safe {self.safe_address} "
                    f"within {timeout}s. Current balance: {current_balance}, tolerance: {accepted_tolerance} "
                    f"after {attempt} poll(s). "
                    f"The vaultTransfer action may have failed silently on HyperCore."
                )

            logger.info(
                "Waiting for perp withdrawable USDC in Safe %s: %s/%s USDC "
                "(tolerance %s USDC, %.0fs remaining, poll #%d)",
                self.safe_address,
                current_balance,
                expected_balance,
                accepted_tolerance,
                remaining,
                attempt,
            )
            time.sleep(min(poll_interval, remaining))

    def _is_withdrawal_already_reflected_in_vault_equity(
        self,
        position_quantity_before: Decimal,
        current_vault_equity: Decimal,
        expected_increase_raw: int,
        relative_tolerance: Decimal | None = None,
        performance_fee_tolerance: Decimal | None = None,
    ) -> bool:
        """Check whether a withdrawal already appears as reduced vault equity.

        HyperCore phase 1 (``vaultTransfer(vault->perp)``) can settle quickly
        enough that by the time we start polling, the vault equity has already
        dropped and the perp withdrawable balance baseline is effectively
        post-withdrawal. In that case, waiting for another increase in perp
        withdrawable would be a false failure.

        :param relative_tolerance:
            Relative drift tolerance, mirroring the primary phase-1 perp wait
            (the trade slippage tolerance, at least
            :py:data:`HYPERCORE_RELATIVE_BALANCE_TOLERANCE`). Kept consistent so
            this fallback never rejects a shortfall the perp wait would accept.
        :param performance_fee_tolerance:
            Worst-case HyperCore leader performance fee (in USDC) for this
            withdrawal. The observed vault equity decrease can be smaller than
            the gross request by up to this fee, because the leader performance
            fee is taken from the redeemed profit. When provided and larger than
            the relative tolerance, it becomes the maximum accepted gap between
            the requested amount and the observed equity decrease. See
            :py:data:`HYPERCORE_DEFAULT_PERFORMANCE_FEE`.
        """
        if relative_tolerance is None:
            relative_tolerance = HYPERCORE_RELATIVE_BALANCE_TOLERANCE
        expected_increase = raw_to_usdc(expected_increase_raw)
        accepted_tolerance = max(
            Decimal("0.10"),
            expected_increase * relative_tolerance,
            performance_fee_tolerance or Decimal(0),
        )
        inferred_decrease = max(
            position_quantity_before - current_vault_equity,
            Decimal(0),
        )
        return inferred_decrease >= expected_increase - accepted_tolerance

    def _resolve_vault_performance_fee(self, trade: TradeExecution, vault_address: str) -> Decimal:
        """Resolve the HyperCore vault leader performance fee, as a fraction.

        The fee is per-vault, not a platform constant: user-created leader
        vaults charge the ~10% profit share, while protocol vaults (HLP and its
        sub-vaults) charge nothing. Using a single default would over-tolerate
        withdrawals from zero-fee vaults and mis-size others, so we resolve it
        from the most authoritative source available, in order:

        1. The per-vault fee carried on the trading pair
           (``other_data["vault_performance_fee"]``), populated from
           :py:class:`~tradingstrategy.alternative_data.vault.VaultMetadata` by
           the trading-strategy data pipeline (and by
           :py:func:`~tradeexecutor.ethereum.vault.hypercore_vault.create_hypercore_vault_pair`).
           This is the correct per-vault rate and needs no network call.
        2. A live ``vaultDetails`` read of the leader commission
           (:py:attr:`eth_defi.hyperliquid.vault.VaultInfo.commission_rate`).
        3. :py:data:`HYPERCORE_DEFAULT_PERFORMANCE_FEE`, only as a last resort
           when neither source is available, so phase-1 verification stays
           robust rather than halting on a fee-reduced withdrawal.

        An explicit zero from sources 1 or 2 is trusted as a genuine no-fee
        vault and keeps strict phase-1 verification.

        :param trade:
            The withdrawal trade, whose ``pair.other_data`` carries the
            pipeline-populated per-vault fee.
        :param vault_address:
            HyperCore native vault address (for the live fallback read).
        :return:
            Performance fee as a fraction (e.g. ``Decimal("0.10")`` for 10%).
        """
        # 1. Per-vault fee from trading-strategy pair metadata (authoritative, no network).
        pair_fee = (trade.pair.other_data or {}).get("vault_performance_fee")
        if pair_fee is not None:
            rate = max(Decimal(str(pair_fee)), Decimal(0))
            logger.info(
                "HyperCore vault %s performance fee from pair metadata: %s.",
                vault_address, rate,
            )
            return rate

        # 2. Live vaultDetails leader commission. Use fetch_metadata() (no user
        #    required) — fetch_info() asserts on a missing user address.
        commission_rate = None
        try:
            vault_info = HyperliquidVault(session=self._get_session(), vault_address=vault_address).fetch_metadata()
            commission_rate = vault_info.commission_rate
        except Exception as e:
            logger.warning(
                "Could not fetch HyperCore vault performance fee for %s: %s.",
                vault_address, e,
            )
        if commission_rate is not None:
            rate = max(Decimal(str(commission_rate)), Decimal(0))
            logger.info(
                "HyperCore vault %s performance fee from live vaultDetails: %s.",
                vault_address, rate,
            )
            return rate

        # 3. Last resort. The per-vault fee should be populated on the pair; warn loudly.
        logger.warning(
            "No per-vault performance fee for HyperCore vault %s in pair metadata or live API; "
            "assuming default %s. Populate VaultMetadata.performance_fee for correct verification.",
            vault_address, HYPERCORE_DEFAULT_PERFORMANCE_FEE,
        )
        return HYPERCORE_DEFAULT_PERFORMANCE_FEE

    def _get_phase1_noop_retry_raw(
        self,
        current_vault_equity: Decimal,
        previous_raw: int,
        safety_margin_raw: int,
        minimum_raw: int = HYPERCORE_FOLLOW_UP_PHASE_TOLERANCE_RAW + 1,
    ) -> int | None:
        """Return a smaller phase-1 retry amount after a suspected silent no-op.

        HyperCore ``vaultTransfer(vault->perp)`` has no "withdraw all" mode.
        If we ask for even slightly more than the user's current vault equity,
        the EVM wrapper transaction can still succeed while HyperCore moves no
        funds. This helper turns the fresh post-timeout equity read into one
        conservative retry amount.

        :return:
            Raw USDC retry amount, or ``None`` if retrying would be unsafe or
            pointless.
        """
        current_raw = usdc_to_raw(current_vault_equity)

        # 2026-04-15 DOEZOE incident:
        #
        # - Previous phase-1 amount was 11.737146 USDC.
        # - Post-timeout live vault equity was 11.725107 USDC.
        # - Retrying at the same amount would just repeat the silent no-op.
        #
        # Subtract the normal full-close safety margin from the fresh equity so
        # the second queued action has room for another small NAV move before
        # HyperCore processes it.
        retry_raw = current_raw - safety_margin_raw

        # MINIMUM_VAULT_DEPOSIT is deliberately not checked here. The deposit
        # encoder enforces it, while encode_vault_withdraw() has no equivalent
        # check. A retry becomes invalid when its expected movement is no
        # longer larger than the follow-up phase verification tolerance.
        #
        # Normal closes pass the 1.50 USDC drift floor as ``minimum_raw``: a
        # smaller retry can lose its whole movement to the follow-up tolerance
        # and the bridge fee margin, then fail sale settlement after paying.
        if retry_raw <= HYPERCORE_FOLLOW_UP_PHASE_TOLERANCE_RAW or retry_raw < minimum_raw:
            return None

        # Only retry when the fresh-equity-based amount is actually smaller
        # than the amount that failed to appear in perp.  If the fresh equity is
        # still above the previous request, the timeout is not explained by the
        # DOEZOE over-equity no-op pattern and retrying with a larger amount
        # would make the situation more ambiguous.
        if retry_raw >= previous_raw:
            return None

        return retry_raw

    def _get_phase1_noop_retry_safety_margins(
        self,
        trade: TradeExecution,
        available_raw: int,
    ) -> tuple[int, ...]:
        """Get phase-1 retry margins for a normal or cleanup withdrawal."""

        if trade.other_data.get("hypercore_small_position_cleanup"):
            return HYPERCORE_SMALL_POSITION_CLEANUP_RETRY_SAFETY_MARGINS_RAW
        margin_raw = self._get_full_close_safety_margin_raw(trade, available_raw)
        return (margin_raw,) * HYPERCORE_WITHDRAWAL_PHASE1_RETRY_ATTEMPTS

    def _wait_for_spot_free_usdc_balance(
        self,
        baseline_balance: Decimal,
        expected_increase_raw: int,
        timeout: float = 30.0,
        poll_interval: float = 2.0,
    ) -> Decimal:
        """Poll HyperCore spot free USDC until the perp-to-spot move is visible."""
        # Accept a slightly smaller spot balance to cover minor drift between
        # the requested amount and what HyperCore actually delivers.
        expected_increase_threshold_raw = max(
            expected_increase_raw - HYPERCORE_FOLLOW_UP_PHASE_TOLERANCE_RAW,
            0,
        )
        expected_balance = baseline_balance + raw_to_usdc(expected_increase_threshold_raw)
        deadline = time.time() + timeout
        attempt = 0

        while True:
            attempt += 1
            current_balance = self._fetch_safe_spot_free_usdc_balance()

            if current_balance >= expected_balance:
                logger.info(
                    "Spot free USDC is ready for Safe %s after %d poll(s): "
                    "%s USDC (expected at least %s USDC)",
                    self.safe_address,
                    attempt,
                    current_balance,
                    expected_balance,
                )
                return current_balance

            remaining = deadline - time.time()
            if remaining <= 0:
                raise HypercoreWithdrawalVerificationError(
                    f"Spot free USDC did not reach {expected_balance} for Safe {self.safe_address} "
                    f"within {timeout}s. Current balance: {current_balance} after {attempt} poll(s). "
                    f"The transferUsdClass(perp->spot) action may have failed silently on HyperCore."
                )

            logger.info(
                "Waiting for spot free USDC in Safe %s: %s/%s USDC "
                "(%.0fs remaining, poll #%d)",
                self.safe_address,
                current_balance,
                expected_balance,
                remaining,
                attempt,
            )
            time.sleep(min(poll_interval, remaining))

    def _mark_deposit_capital_at_risk(
        self,
        trade: TradeExecution,
        raw_amount: int,
    ):
        """Persist a fail-closed checkpoint before phase 1 can consume Safe USDC.

        The marker is deliberately written *before* signing and broadcasting
        ``CoreDepositWallet.deposit``. A node can accept the signed transaction
        and the process can then die before receipt handling records whether
        USDC reached EVM escrow or HyperCore spot. Without this checkpoint,
        startup repair would see only a failed buy and restore its allocation
        to reserves, duplicating funds that may already be outside the Safe.

        This is not a claim that the deposit definitely settled. It records an
        uncertainty boundary: generic accounting must retain the allocation
        until a confirmed phase-1 revert or an operator's live reconciliation
        resolves the location. Keeping cash unavailable is conservative; making
        unverified cash spendable is unsafe.
        """
        if not hasattr(trade, "other_data") or trade.other_data is None:
            trade.other_data = {}

        existing = trade.other_data.get(HYPERCORE_DEPOSIT_CAPITAL_AT_RISK_KEY)
        if existing is not None:
            return

        human_amount = raw_to_usdc(raw_amount)
        trade.other_data[HYPERCORE_DEPOSIT_CAPITAL_AT_RISK_KEY] = {
            "amount_raw": raw_amount,
            "amount_human": str(human_amount),
            "safe_address": self.safe_address,
            "phase": "phase1_broadcast_pending",
        }
        trade.other_data[RETAIN_RESERVE_ALLOCATION_ON_FAILURE_KEY] = True
        trade.add_note(
            f"HyperCore deposit capital at risk ({human_amount} USDC) until phase 1 is reconciled"
        )

    def _clear_deposit_capital_at_risk(self, trade: TradeExecution):
        """Allow normal failed-buy accounting only after phase-1 non-consumption is proven.

        Call this only for a definite phase-1 receipt revert or a local signing
        failure before any transaction could reach a node. Do not clear it for
        RPC errors, missing receipts, or settlement timeouts: all of those can
        coexist with a transaction that HyperCore processes later.
        """
        if not getattr(trade, "other_data", None):
            return

        trade.other_data.pop(HYPERCORE_DEPOSIT_CAPITAL_AT_RISK_KEY, None)
        if HYPERCORE_STRANDED_USDC_KEY not in trade.other_data:
            trade.other_data.pop(RETAIN_RESERVE_ALLOCATION_ON_FAILURE_KEY, None)

    def _get_stranded_usdc_recovery_message(
        self,
        human_amount: Decimal,
        location: str,
    ) -> str:
        """Build recovery guidance that cannot suggest an unsafe repeated transfer.

        ``hypercore_perp_or_vault`` is intentional after a vault-confirmation
        timeout. Trade #1486 happened to show the full amount in perp during its
        diagnostic snapshot, but an asynchronous vault action may also settle
        after the timeout. Recovery text must therefore require a fresh balance
        inspection rather than tell an operator to submit another vault transfer
        and potentially deposit the same USDC twice.
        """
        prefix = (
            f"USDC ({human_amount}) is stranded or pending in {location} for Safe "
            f"{self.safe_address}. Use check-hypercore-user.py to inspect live "
            "spot, perp and vault balances first. "
        )
        if location == "hypercore_spot":
            return prefix + "After confirming spot holds the amount, either complete spot->perp->vault or bridge spot->EVM."
        if location == "hypercore_perp":
            return prefix + "After confirming perp holds the amount, either complete perp->vault or move perp->spot before bridging to EVM."
        return prefix + "The final location is ambiguous; do not repeat a transfer until the live balance check resolves it."

    def _mark_stranded_usdc(
        self,
        trade: TradeExecution,
        raw_amount: int,
        location: str,
    ):
        """Record potentially stranded USDC and preserve its allocation.

        HyperCore can acknowledge an EVM transaction while moving no USDC, or
        while moving only the first action from a requested sequence. Once phase
        1 may have left the Safe, a generic failed-buy refund is no longer valid:
        it would overstate cash and make the already-bridged amount available to
        later strategy trades. This method ties the operational diagnosis and
        accounting invariant together by persisting the location *and* the
        reserve-retention marker in the same durable trade metadata.

        Locations use ``*_or_*`` whenever the evidence cannot distinguish a
        pending action from a completed one. Ambiguity is intentionally exposed
        to the operator rather than hidden behind a tempting but unsafe retry.

        :param trade:
            The failed trade.
        :param raw_amount:
            Stranded USDC amount in raw units (6 decimals).
        :param location:
            Where the USDC is stranded (e.g. ``"hypercore_spot"``).
        """
        human_amount = raw_to_usdc(raw_amount)
        stranded_info = {
            "amount_raw": raw_amount,
            "amount_human": str(human_amount),
            "location": location,
            "safe_address": self.safe_address,
            "recovery": self._get_stranded_usdc_recovery_message(human_amount, location),
        }
        if not hasattr(trade, "other_data") or trade.other_data is None:
            trade.other_data = {}
        # The phase-1 bridge has already removed this USDC from the Safe. Do
        # not let the generic failed-buy handler add it back to reserve
        # accounting: it is a recoverable HyperCore balance, not Safe cash.
        trade.other_data[RETAIN_RESERVE_ALLOCATION_ON_FAILURE_KEY] = True
        trade.other_data[HYPERCORE_STRANDED_USDC_KEY] = stranded_info
        at_risk = trade.other_data.get(HYPERCORE_DEPOSIT_CAPITAL_AT_RISK_KEY)
        if at_risk is not None:
            at_risk["phase"] = "stranded"
            at_risk["location"] = location
        trade.add_note(
            f"USDC stranded on HyperCore ({human_amount} USDC in {location})"
        )
        logger.error(
            "STRANDED USDC: %s USDC in %s for Safe %s (trade %s). "
            "Use check-hypercore-user.py to verify and recover.",
            human_amount, location, self.safe_address, trade.trade_id,
        )

    def _mark_accounting_reconciliation_required(
        self,
        trade: TradeExecution,
        phase: str,
        reason: str,
        observed_safe_proceeds: Decimal,
    ) -> None:
        """Protect a failed withdrawal whose proceeds already reached the Safe."""
        trade.other_data[HYPERCORE_ACCOUNTING_RECONCILIATION_REQUIRED_KEY] = {
            "phase": phase,
            "reason": reason,
            "safe_address": self.safe_address,
            "observed_safe_proceeds_usd": str(observed_safe_proceeds),
        }
        trade.add_note(
            "HyperCore withdrawal needs live accounting reconciliation after "
            f"{observed_safe_proceeds} USDC reached the Safe"
        )
        self.checkpoint_state()

    def _find_deposit_execution(
        self,
        vault_address: str,
        deposit_raw: int,
        receipt_at: datetime.datetime,
        receipt: dict,
        previous_execution: dict | None,
    ) -> dict | None:
        """Match the signed vault action to the Safe's queue and execution.

        In Hyper-AI trades #1931 and #1936, the successful HyperEVM receipt
        identified the queued request. HyperCore reported the rejection under
        a separate hash and block. The incident traces in
        `PR #1740 <https://github.com/tradingstrategy-ai/trade-executor/pull/1740>`_
        show both identifiers for each deposit.

        Each retry uses the same Safe, vault and raw USDC amount, so those
        fields alone would also match the previous rejection. Match this
        receipt's CoreWriter event to the queue entry in its block second,
        then require a later execution distinct from the preceding attempt.
        An ambiguous match cannot authorise another transfer.
        """
        if self.is_testnet:
            return None

        receipt_ms = convert_and_validate_timestamp_as_int(receipt_at) * 1000
        try:
            response = self._get_session().post(
                HYPERLIQUID_EXPLORER_URL,
                json={"type": "userDetails", "user": self.safe_address},
                timeout=15,
            )
            response.raise_for_status()
            same_action = [
                tx for tx in response.json()["txs"]
                if tx["user"].lower() == self.safe_address.lower()
                and tx["action"]["type"] == "vaultTransfer"
                and tx["action"]["vaultAddress"].lower() == vault_address.lower()
                and tx["action"]["isDeposit"] is True
                and int(tx["action"]["usd"]) == deposit_raw
            ]
        except Exception:
            logger.warning("Cannot read HyperCore deposit execution from %s", HYPERLIQUID_EXPLORER_URL)
            return None

        # A retry is submitted only after the preceding Core execution was
        # observed. This excludes older same-amount actions even in a shared
        # explorer window. The queue entry is in the receipt's EVM second.
        window = sorted(
            (
                tx for tx in same_action
                if receipt_ms <= tx["time"] <= receipt_ms + 120_000
                and (previous_execution is None or tx["block"] > previous_execution["block"])
            ),
            key=lambda tx: (tx["block"], tx["time"]),
        )
        # On the first submission an unconfirmed equity read is advisory.
        # Only candidate rejections need attribution. After resubmission
        # even acceptance needs its own execution and matching ledger credit.
        if not window or (previous_execution is None and not any(tx.get("error") for tx in window)):
            return None
        if len(window) != 2:
            raise ValueError("HyperCore deposit queue or execution is ambiguous")
        queued, executed = window
        if (
            queued.get("error")
            or queued["time"] >= receipt_ms + 1_000
            or executed["block"] <= queued["block"]
            or executed["hash"] == queued["hash"]
            or (previous_execution is not None and executed["hash"] == previous_execution["hash"])
        ):
            raise ValueError("HyperCore deposit queue and execution do not match the receipt")
        events = get_core_writer_contract(self.web3).events.RawAction().process_receipt(receipt, errors=DISCARD)
        if len(events) != 1 or (
            events[0]["address"].lower() != CORE_WRITER_ADDRESS.lower()
            or events[0]["args"]["sender"].lower() != self.safe_address.lower()
            or events[0]["args"]["data"] != encode_vault_deposit(vault_address, deposit_raw)
        ):
            raise ValueError("HyperEVM receipt has no unique matching CoreWriter deposit")
        return executed

    def _deposit_retry_funding(self, since: datetime.datetime, principal: Decimal, perp_baseline: Decimal) -> bool:
        """Require one matching funding transfer and the corresponding perp balance.

        Other ledger activity since the phase-2 receipt prevents attributing
        the available USDC to this trade.
        """
        ledger = transit.fetch_hypercore_ledger_since(self.safe_address, since)
        if ledger is None:
            return False
        # This operation owns the account until settlement. Unexpected
        # activity can invalidate attribution even if cash totals still agree.
        deltas = [row["delta"] for row in ledger]
        return (
            len(deltas) == 1
            and deltas[0].get("type") == "accountClassTransfer"
            and deltas[0].get("toPerp") is True
            and Decimal(deltas[0]["usdc"]) == principal
            and self._fetch_safe_perp_withdrawable_balance() >= perp_baseline + principal
        )

    def recover_failed_trade(
        self,
        state: State,
        trade: TradeExecution,
    ) -> None:
        """Return the rejected trade's principal and book the verified Safe credit.

        Hyper-AI trade #1936 left 186.392818 USDC in perp while position #569
        still held its earlier vault shares. A full-position sale would dispose
        of those shares. Refunding the trade in state while the cash was still
        in perp would let a later buy spend reserves the Safe did not hold.

        The sequential executor has already saved the failed trade and frozen
        its position. Use the existing transit helpers to return this deposit's
        principal through spot. Once the ledger, Safe balance and native USDC
        transfer agree, :py:func:`tradeexecutor.state.repair.repair_rejected_hypercore_deposit`
        records the linked counter-trade. A saved but incomplete return needs
        reconciliation before either leg can be sent again. See the custody
        evidence in `PR #1740 <https://github.com/tradingstrategy-ai/trade-executor/pull/1740>`_.
        """
        exhausted = trade.other_data.get("hypercore_rejected_deposit_exhausted")
        if exhausted is None or "hypercore_rejected_deposit_return" in trade.other_data:
            return
        try:
            preflight_rejected_hypercore_deposit_repair(state, trade, consume_slot=False)
        except AssertionError as error:
            raise RepairAborted(str(error)) from error

        principal = raw_to_usdc(exhausted["amount_raw"])
        if not self._deposit_retry_funding(
            datetime.datetime.fromisoformat(exhausted["funded_since"]),
            principal, Decimal(exhausted["perp_baseline"]),
        ):
            raise RepairAborted("Rejected deposit funding changed before return")
        # USDC has six decimals. The sub-unit remainder of a higher-precision
        # reserve allocation never left the Safe and can be released with the
        # verified receipt. A larger difference needs its own explanation.
        reserved = trade.reserve_currency_allocated
        rounding = reserved - principal
        if not 0 <= rounding < Decimal("0.000001"):
            raise RepairAborted("Rejected deposit allocation does not match the funded principal")
        session = self._get_session()
        reserve_token = self.lagoon_vault.underlying_token
        snapshot = transit.fetch_hypercore_transit_balances(
            session=session, safe_address=self.safe_address, reserve_token=reserve_token,
        )
        actions = transit.plan_hypercore_transit_recovery_actions(snapshot, principal=principal)
        if len(actions) != 2:
            raise RepairAborted("Rejected deposit principal is unavailable for a bounded return")

        started_at = native_datetime_utc_now()
        self.deployer.sync_nonce(self.web3)
        audit = {
            "started_at": started_at.isoformat(),
            "safe_before": str(snapshot.evm_usdc_balance),
            "spot_before": str(snapshot.spot_free_usdc),
            "perp_before": str(snapshot.perp_withdrawable),
            "expected_return": str(actions[-1].amount),
            "submitted": {},
            "completed": {},
        }
        trade.other_data["hypercore_rejected_deposit_return"] = audit
        self.checkpoint_state()

        return_blocks = {}

        def broadcast_return(kind: str, fn: ContractFunction) -> str:
            tx = self._sign_module_call(fn, notes=f"Return rejected HyperCore deposit: {kind}")
            trade.blockchain_transactions.append(tx)
            # A node may accept the signed transaction before the process sees
            # its receipt. Keeping its hash and nonce on disk lets an operator
            # resolve that exact leg after a crash without signing a duplicate.
            audit["submitted"][kind] = tx.tx_hash
            self.checkpoint_state()
            receipt = self._broadcast_and_confirm_settlement_tx(tx)
            if receipt["status"] != 1:
                raise RepairAborted(f"Rejected deposit return leg {kind} reverted")
            return_blocks[kind] = receipt["blockNumber"]
            logger.info("HyperCore deposit return trade #%s leg %s tx %s block %s", trade.trade_id, kind, tx.tx_hash, receipt["blockNumber"])
            return tx.tx_hash

        def record_action(kind: str, tx_hash: str) -> None:
            if kind == "perp_to_spot":
                # The shared balance wait has a tolerance and cannot tell
                # this transfer apart from a concurrent spot credit.
                ledger = transit.fetch_hypercore_ledger_since(self.safe_address, started_at)
                if ledger is None or len(ledger) != 1:
                    raise RepairAborted("Cannot identify the rejected deposit's perp-to-spot transfer")
                delta = ledger[0]["delta"]
                receipt_at = get_block_timestamp(self.web3, return_blocks[kind])
                receipt_ms = convert_and_validate_timestamp_as_int(receipt_at) * 1000
                if (
                    delta.get("type") != "accountClassTransfer"
                    or delta.get("toPerp") is not False
                    or Decimal(delta["usdc"]) != principal
                    or ledger[0]["time"] < receipt_ms
                ):
                    raise RepairAborted("Perp-to-spot transfer does not match the rejected deposit principal")
            audit["completed"][kind] = tx_hash
            self.checkpoint_state()

        completed = transit.execute_hypercore_transit_recovery_actions(
            web3=self.web3, hot_wallet=self.deployer, lagoon_vault=self.lagoon_vault,
            session=session, reserve_token=reserve_token, actions=actions,
            on_completed=record_action, broadcast=broadcast_return,
        )
        if completed != ["perp_to_spot", "spot_to_evm"]:
            raise RepairAborted("Rejected deposit return is incomplete")
        after = transit.fetch_hypercore_transit_balances(
            session=session, safe_address=self.safe_address, reserve_token=reserve_token,
        )
        net_return = after.evm_usdc_balance - snapshot.evm_usdc_balance
        # Balance deltas alone cannot attribute an unrelated Safe inflow.
        ledger = transit.fetch_hypercore_ledger_since(self.safe_address, started_at)
        if ledger is None or len(ledger) != 2:
            raise RepairAborted("Rejected deposit return ledger is incomplete or has other activity")
        perp_to_spot, spot_to_evm = (row["delta"] for row in ledger)
        fee_token = spot_to_evm.get("feeToken")
        fee = Decimal(spot_to_evm.get("fee", "0")) if fee_token == "USDC" else Decimal(0)
        residual = principal - net_return - fee
        if (
            perp_to_spot.get("type") != "accountClassTransfer"
            or perp_to_spot.get("toPerp") is not False
            or Decimal(perp_to_spot["usdc"]) != principal
            or spot_to_evm.get("type") != "send"
            or spot_to_evm.get("destination", "").lower() != USDC_SYSTEM_ADDRESS.lower()
            or spot_to_evm.get("token") != "USDC"
            or fee_token not in ("USDC", "HYPE", "", None)
            or Decimal(spot_to_evm["amount"]) != net_return
            or net_return != actions[-1].amount
            or fee < 0
            or residual < 0
            or after.spot_free_usdc - snapshot.spot_free_usdc != residual
            or snapshot.perp_withdrawable - after.perp_withdrawable != principal
        ):
            raise RepairAborted("Rejected deposit return could not be attributed to Safe USDC")
        # Core debits spot before the EVM bridge delivers USDC. The native
        # USDC credit is emitted from the CoreDepositWallet, as in trade
        # #1940. Prove the actual transfer as well as the balance increase.
        credits = reserve_token.contract.events.Transfer().get_logs(
            from_block=return_blocks["spot_to_evm"],
            to_block="latest",
            argument_filters={
                "from": CORE_DEPOSIT_WALLET[self.chain_id],
                "to": Web3.to_checksum_address(self.safe_address),
            },
        )
        if len(credits) != 1 or credits[0]["args"]["value"] != reserve_token.convert_to_raw(net_return):
            raise RepairAborted("Rejected deposit return lacks a unique HyperEVM system credit")
        audit.update(
            net_return=str(net_return), fee=str(fee), spot_residual=str(residual),
            safe_credit_tx=Web3.to_hex(credits[0]["transactionHash"]),
        )
        repair_rejected_hypercore_deposit(
            state, trade,
            f"Returned {net_return} USDC to the Safe after four rejected attempts. "
            f"Safe credit transaction {audit['safe_credit_tx']}. "
            f"Bridge fee {fee} USDC, spot residual {residual} USDC.",
            net_return=net_return + rounding,
            consume_slot=False,
        )
        self.checkpoint_state()
        logger.info("HyperCore deposit trade #%s rejected and repaired after returning %s USDC to Safe %s", trade.trade_id, net_return, self.safe_address)

    def diagnose_hyperliquid_vault_redemption_failure(
        self,
        trade: TradeExecution,
        vault_address: str,
        failed_phase: str,
        original_error: str = "",
    ) -> str:
        """Collect HyperCore state for diagnosing a vault redemption failure.

        Called when a withdrawal or deposit settlement fails on HyperCore
        (typically a silent no-op where the EVM tx succeeds but HyperCore
        does not move funds).  Queries every relevant API endpoint and
        assembles a structured diagnostic string.

        The result is:

        - logged at ``ERROR`` level,
        - stored in ``trade.notes``, and
        - set as ``revert_reason`` on the last blockchain transaction so
          it appears in the ``ExecutionHaltableIssue`` message.

        Each API call is wrapped in its own try/except so one failing
        endpoint does not prevent the rest of the diagnostics from being
        collected.

        :param trade:
            The trade that failed settlement.
        :param vault_address:
            Hypercore vault address involved in the trade.
        :param failed_phase:
            Human-readable label for which settlement phase failed
            (e.g. ``"phase1_perp_wait"``, ``"phase2_spot_wait"``).
        :param original_error:
            String representation of the original exception/error.
        :return:
            Multi-line diagnostic string.
        """
        session = self._get_session()
        lines: list[str] = []
        lines.append(f"=== Hypercore vault redemption failure diagnosis ===")
        lines.append(f"Trade: #{trade.trade_id} {trade.pair.get_ticker()}")
        lines.append(f"Failed phase: {failed_phase}")
        lines.append(f"Safe: {self.safe_address}")
        lines.append(f"Vault: {vault_address}")
        if original_error:
            lines.append(f"Original error: {original_error}")
        lines.append("")

        # 1. Vault info (name, max_withdrawable, is_closed, allow_deposits)
        lines.append("--- Vault info ---")
        try:
            vault_obj = HyperliquidVault(session=session, vault_address=vault_address)
            vault_info = vault_obj.fetch_info(user=self.safe_address)
            lines.append(f"  Name: {vault_info.name}")
            lines.append(f"  Is closed: {vault_info.is_closed}")
            lines.append(f"  Allow deposits: {vault_info.allow_deposits}")
            lines.append(f"  Max withdrawable: {vault_info.max_withdrawable} USDC")
            lines.append(f"  Max distributable: {vault_info.max_distributable} USDC")
            lines.append(f"  Relationship type: {vault_info.relationship_type}")
            if vault_info.commission_rate is not None:
                lines.append(
                    f"  Leader performance fee (commission): {vault_info.commission_rate} "
                    f"(deducted from redeemed profit on/before withdrawal)"
                )
            else:
                lines.append(
                    f"  Leader performance fee (commission): not reported, "
                    f"assuming default {HYPERCORE_DEFAULT_PERFORMANCE_FEE}"
                )
            if vault_info.leader_fraction is not None:
                lines.append(f"  Leader fraction: {vault_info.leader_fraction}")
            # Find our follower entry for lockup info
            for follower in vault_info.followers:
                if follower.user.lower() == self.safe_address.lower():
                    lines.append(f"  Our equity (from followers): {follower.vault_equity} USDC")
                    lines.append(f"  Our PnL: {follower.pnl} USDC")
                    lines.append(f"  Days following: {follower.days_following}")
                    if follower.lockup_until is not None:
                        lockup_dt = datetime.datetime.utcfromtimestamp(follower.lockup_until / 1000)
                        lines.append(f"  Lockup until: {lockup_dt} (raw ms: {follower.lockup_until})")
                    break
            else:
                lines.append(f"  Safe not found in vault followers list")
        except Exception as e:
            lines.append(f"  ERROR fetching vault info: {e}")
        lines.append("")

        # 2. User vault equity (current, from dedicated endpoint)
        lines.append("--- User vault equity ---")
        try:
            user_equity = fetch_user_vault_equity(
                session,
                user=self.safe_address,
                vault_address=vault_address,
                bypass_cache=True,
            )
            if user_equity is not None:
                lines.append(f"  Equity: {user_equity.equity} USDC")
                lines.append(f"  Locked until: {user_equity.locked_until}")
                lines.append(f"  Lockup expired: {user_equity.is_lockup_expired}")
                lines.append(f"  Lockup remaining: {user_equity.lockup_remaining}")
            else:
                lines.append(f"  No vault position found (returned None)")
        except Exception as e:
            lines.append(f"  ERROR fetching user vault equity: {e}")
        lines.append("")

        # 3. All user vault equities (to spot other positions)
        lines.append("--- All user vault positions ---")
        try:
            all_equities = fetch_user_vault_equities(
                session,
                user=self.safe_address,
            )
            lines.append(f"  Total vault positions: {len(all_equities)}")
            total_equity = sum(eq.equity for eq in all_equities)
            lines.append(f"  Total equity across all vaults: {total_equity} USDC")
        except Exception as e:
            lines.append(f"  ERROR fetching all vault equities: {e}")
        lines.append("")

        # 4. Perp clearinghouse state
        lines.append("--- HyperCore perp account ---")
        try:
            perp_state = fetch_perp_clearinghouse_state(
                session,
                user=self.safe_address,
            )
            lines.append(f"  Account value: {perp_state.margin_summary.account_value} USDC")
            lines.append(f"  Withdrawable: {perp_state.withdrawable} USDC")
            lines.append(f"  Total notional pos: {perp_state.margin_summary.total_ntl_pos}")
            lines.append(f"  Total raw USD: {perp_state.margin_summary.total_raw_usd}")
            lines.append(f"  Total margin used: {perp_state.margin_summary.total_margin_used}")
            if perp_state.asset_positions:
                lines.append(f"  Open perp positions: {len(perp_state.asset_positions)}")
                for pos in perp_state.asset_positions[:5]:
                    lines.append(f"    {pos.coin}: size={pos.size}, value={pos.position_value}, upnl={pos.unrealised_pnl}")
            else:
                lines.append(f"  No open perp positions")
        except Exception as e:
            lines.append(f"  ERROR fetching perp state: {e}")
        lines.append("")

        # 5. Spot clearinghouse state
        lines.append("--- HyperCore spot account ---")
        try:
            spot_state = fetch_spot_clearinghouse_state(
                session,
                user=self.safe_address,
            )
            if spot_state.balances:
                for bal in spot_state.balances:
                    lines.append(f"  {bal.coin}: total={bal.total}, hold={bal.hold}, free={bal.total - bal.hold}")
            else:
                lines.append(f"  No spot balances")
            if spot_state.evm_escrows:
                for esc in spot_state.evm_escrows:
                    lines.append(f"  EVM escrow {esc.coin}: {esc.total}")
            else:
                lines.append(f"  No EVM escrows")
        except Exception as e:
            lines.append(f"  ERROR fetching spot state: {e}")
        lines.append("")

        # 6. Safe EVM USDC balance
        lines.append("--- Safe EVM balance ---")
        try:
            evm_balance_raw = self._fetch_safe_evm_usdc_balance()
            lines.append(f"  USDC: {raw_to_usdc(evm_balance_raw)} ({evm_balance_raw} raw)")
        except Exception as e:
            lines.append(f"  ERROR fetching EVM balance: {e}")
        lines.append("")

        # 7. Trade context from other_data
        lines.append("--- Trade context ---")
        lines.append(f"  Direction: {'buy' if trade.is_buy() else 'sell'}")
        lines.append(f"  Planned reserve: {trade.get_planned_reserve()} USDC")
        lines.append(f"  Flags: {trade.flags}")
        if trade.other_data:
            for key in sorted(trade.other_data.keys()):
                if key.startswith("hypercore_"):
                    lines.append(f"  {key}: {trade.other_data[key]}")
        lines.append(f"  Blockchain txs: {len(trade.blockchain_transactions)}")
        for i, tx in enumerate(trade.blockchain_transactions):
            lines.append(f"    tx[{i}]: hash={tx.tx_hash}, nonce={tx.nonce}, status={tx.status}, notes={tx.notes}")

        diagnosis = "\n".join(lines)

        # Log at error level
        logger.error(
            "Vault redemption failure diagnosis for trade %s:\n%s",
            trade.trade_id,
            diagnosis,
        )

        # Store on trade notes
        trade.add_note(diagnosis)

        # Store as a logical failure reason in other_data so
        # get_revert_reason() can surface it without mutating the
        # EVM receipt status (which should remain True for txs that
        # actually succeeded on-chain).
        if not hasattr(trade, "other_data") or trade.other_data is None:
            trade.other_data = {}
        trade.other_data["hypercore_failure_diagnosis"] = f"HyperCore {failed_phase}: {diagnosis}"

        return diagnosis

    def _create_deposit_or_withdraw_txs(
        self,
        trade: TradeExecution,
        activation_cost_raw: int = 0,
    ) -> list[BlockchainTransaction]:
        """Create blockchain transactions for a vault deposit or withdrawal.

        - **Buy (deposit)**: creates phase 1 approve + deposit txs.
          Phase 2 is handled in :py:meth:`_settle_deposit`.
        - **Sell (withdrawal)**: creates phase 1 only (vault -> perp).

        Activation (if needed) is handled synchronously in
        :py:meth:`setup_trades` before this method is called.

        :param activation_cost_raw:
            Raw USDC consumed by activation (deducted from deposit amount).
        """
        vault_address = self._get_vault_address(trade)
        raw_amount = self._get_raw_usdc_amount(trade)

        if trade.is_buy() and activation_cost_raw > 0:
            raw_amount -= activation_cost_raw
            assert raw_amount > 0, \
                f"Deposit amount {self._get_raw_usdc_amount(trade)} raw USDC is less than " \
                f"activation cost {activation_cost_raw} raw USDC"
            logger.info(
                "Reduced deposit by %d raw USDC activation cost → %d raw USDC",
                activation_cost_raw,
                raw_amount,
            )

        # --- Live deposit balance preflight check ---
        # In sequential execution, preceding withdrawals have already settled
        # and returned USDC to the Safe.  Read the actual EVM USDC balance
        # and cap the deposit if the Safe has less than planned.
        #
        # Cumulative shortfalls arise from withdrawal bridge fees, PnL drift
        # between valuation and execution, and HyperCore withdrawal safety
        # margins.  Without this cap the ERC-4626 deposit reverts with
        # "ERC20: transfer amount exceeds balance" and crashes the batch.
        if trade.is_buy() and not self.simulate:
            available_balance_raw = self._fetch_safe_evm_usdc_balance()
            if raw_amount > available_balance_raw:
                shortfall_raw = raw_amount - available_balance_raw
                logger.warning(
                    "Hypercore deposit preflight: Safe %s has %d raw USDC (%s USDC) "
                    "but deposit needs %d raw USDC (%s USDC); capping deposit "
                    "from %d to %d raw USDC (shortfall %d raw, %s USDC)",
                    self.safe_address,
                    available_balance_raw,
                    raw_to_usdc(available_balance_raw),
                    raw_amount,
                    raw_to_usdc(raw_amount),
                    raw_amount,
                    available_balance_raw,
                    shortfall_raw,
                    raw_to_usdc(shortfall_raw),
                )
                # Only cap if the result stays above MINIMUM_VAULT_DEPOSIT.
                # If below, skip the cap and let the original amount go
                # through — the on-chain deposit will revert, triggering the
                # normal report_failure() → mark_trade_failed() path which
                # correctly unrolls allocated capital.  Asserting here would
                # bypass that failure handling and leave capital locked.
                if available_balance_raw >= MINIMUM_VAULT_DEPOSIT:
                    raw_amount = available_balance_raw
                    if not hasattr(trade, "other_data") or trade.other_data is None:
                        trade.other_data = {}
                    trade.other_data["hypercore_capped_deposit_raw"] = raw_amount
                else:
                    logger.error(
                        "Hypercore deposit preflight: Safe %s available balance %d raw USDC "
                        "(%s USDC) is below MINIMUM_VAULT_DEPOSIT after capping; "
                        "proceeding with original amount %d raw to let on-chain revert "
                        "trigger normal failure handling for trade %s",
                        self.safe_address,
                        available_balance_raw,
                        raw_to_usdc(available_balance_raw),
                        raw_amount,
                        trade.trade_id,
                    )

        # Enforce the deposit encoder's 5 USDC minimum
        # (MINIMUM_VAULT_DEPOSIT = 5_000_000 raw, 6 decimals). The withdrawal
        # encoder has no equivalent check. See eth_defi.hyperliquid.core_writer.
        if trade.is_buy():
            activation_hint = (
                f" Note: {activation_cost_raw / 1e6:.0f} USDC was deducted for "
                f"HyperCore account activation on first deposit — "
                f"minimum initial deposit is "
                f"{(MINIMUM_VAULT_DEPOSIT + activation_cost_raw) / 1e6:.0f} USDC."
                if activation_cost_raw > 0 else ""
            )
            assert raw_amount >= MINIMUM_VAULT_DEPOSIT, (
                f"Vault deposit amount {raw_amount / 1e6:.2f} USDC "
                f"({raw_amount} raw) is below the Hyperliquid minimum "
                f"of {MINIMUM_VAULT_DEPOSIT / 1e6:.0f} USDC. "
                f"Hyperliquid silently rejects deposits below this threshold."
                f"{activation_hint}"
            )

        if trade.is_buy():
            if self.simulate:
                logger.info(
                    "Building Hypercore vault deposit (simulate, batched): %d raw USDC to vault %s",
                    raw_amount,
                    vault_address,
                )
                fn = build_hypercore_deposit_multicall(
                    lagoon_vault=self.lagoon_vault,
                    evm_usdc_amount=raw_amount,
                    hypercore_usdc_amount=raw_amount,
                    vault_address=vault_address,
                    check_activation=False,
                    chain_id=self.web3.eth.chain_id,
                    asset_address=self.reserve_token_address,
                )
                tx = self._sign_module_call(fn, notes=f"Hypercore deposit (simulate): {raw_amount} raw USDC")
                return [tx]
            else:
                logger.info(
                    "Building Hypercore vault deposit phase 1 as separate approve + deposit calls: %d raw USDC to vault %s",
                    raw_amount,
                    vault_address,
                )
                # Persist this before signing/broadcasting the irreversible
                # Safe->HyperCore leg. If the process dies after a node accepts
                # the deposit, generic failed-buy repair must not re-credit
                # capital until live HyperCore reconciliation proves it safe.
                self._mark_deposit_capital_at_risk(trade, raw_amount)
                try:
                    approve_fn = build_hypercore_approve_deposit_wallet_call(
                        self.lagoon_vault,
                        evm_usdc_amount=raw_amount,
                    )
                    deposit_fn = build_hypercore_deposit_to_spot_call(
                        self.lagoon_vault,
                        evm_usdc_amount=raw_amount,
                    )
                    approve_tx = self._sign_module_call(
                        approve_fn,
                        notes=f"Hypercore deposit phase 1 approval: {raw_amount} raw USDC",
                        logical_function_name="approve",
                    )
                    deposit_tx = self._sign_module_call(
                        deposit_fn,
                        notes=f"Hypercore deposit phase 1 deposit: {raw_amount} raw USDC",
                        logical_function_name="deposit",
                    )
                except Exception:
                    # Signing failed before a transaction could reach a node.
                    # This is the one pre-broadcast path where normal failed
                    # buy accounting may safely refund the allocation.
                    self._clear_deposit_capital_at_risk(trade)
                    raise
                return [approve_tx, deposit_tx]

        else:
            # For full position close, query live vault equity and use that as
            # the withdrawal amount.  HyperCore's vaultTransfer precompile
            # silently rejects withdrawals that exceed actual equity — the EVM
            # tx succeeds but zero USDC moves.  The live equity is the
            # authoritative amount; planned_reserve is only a sanity reference.
            if TradeFlag.close in trade.flags and not self.simulate:
                raw_amount = self._get_live_withdrawal_amount_for_close(
                    trade, raw_amount, vault_address,
                )
            if not self.simulate:
                raw_amount = self._check_live_withdrawal_preconditions(
                    trade=trade,
                    requested_raw=raw_amount,
                    vault_address=vault_address,
                )

            logger.info(
                "Building Hypercore vault withdrawal phase 1: %d raw USDC from vault %s",
                raw_amount,
                vault_address,
            )
            logger.info(
                "Queueing Hypercore withdrawal steps for Safe %s: "
                "1) vaultTransfer(vault->perp), "
                "2) transferUsdClass(perp->spot), "
                "3) spotSend(spot->EVM Safe) "
                "for %d raw USDC",
                self.safe_address,
                raw_amount,
            )
            fn = build_hypercore_withdraw_from_vault_call(
                self.lagoon_vault,
                vault_address=vault_address,
                hypercore_usdc_amount=raw_amount,
            )
            tx = self._sign_module_call(
                fn,
                notes=f"Hypercore withdrawal phase 1: {raw_amount} raw USDC from vault {vault_address}",
                logical_function_name="sendRawAction",
            )
            return [tx]

    # ------------------------------------------------------------------
    # setup_trades
    # ------------------------------------------------------------------

    def setup_trades(
        self,
        state: State,
        routing_state: HypercoreVaultRoutingState,
        trades: list[TradeExecution],
        check_balances=False,
        rebroadcast=False,
    ):
        """Create blockchain transactions for Hypercore vault trades.

        If the Safe is not yet activated on HyperCore, activation is performed
        synchronously via :py:func:`~eth_defi.hyperliquid.evm_escrow.activate_account`
        before building the deposit transaction.  After activation, phase 1
        is created here and phase 2 is deferred to :py:meth:`settle_trade`.
        """
        logger.info(
            "Preparing %d trades for Hypercore vault execution (simulate=%s)",
            len(trades),
            self.simulate,
        )

        # Activation cost is tracked per-trade in trade.other_data, not
        # on the instance, so there is no stale state to reset between cycles.

        # In multichain setups, GenericRouting creates a satellite wallet
        # with the correct nonce for this chain and wraps it in a
        # LagoonTransactionBuilder with the satellite vault.  Use these
        # instead of the originals (which target the primary chain).
        #
        # Note: the primary-chain gas check does NOT cover satellite chains.
        # If the deployer runs out of HYPE on HyperEVM, multicall transactions
        # fail with out-of-gas.  Consider adding a HYPE balance check here
        # if gas management becomes a recurring issue.
        if hasattr(routing_state, 'tx_builder') and hasattr(routing_state.tx_builder, 'hot_wallet'):
            self.deployer = routing_state.tx_builder.hot_wallet
        if hasattr(routing_state, 'tx_builder') and hasattr(routing_state.tx_builder, 'vault'):
            self.lagoon_vault = routing_state.tx_builder.vault

        # Hypercore transactions are signed directly with the deployer hot wallet
        # instead of the generic transaction builder.  Refresh the nonce here so
        # earlier Lagoon setup calls done by fixtures or previous phases do not
        # leave us signing a stale nonce and getting a misleading revert.
        self.deployer.sync_nonce(self.web3)

        activation_cost_raw = 0
        activation_fee_usd: float | None = None

        if self.simulate:
            # The simulation uses mock contracts on a fork. HyperCore will
            # not create an account in response to a simulated depositFor.
            logger.info("Simulate mode — skipping activation check")
        else:
            activated = is_account_activated(self.web3, self.safe_address)

            if activated:
                logger.info("Safe %s is activated on HyperCore", self.safe_address)
            else:
                logger.info("Safe %s is NOT activated on HyperCore — will activate first", self.safe_address)

            has_buys = any(t.is_buy() for t in trades)

            if not activated and has_buys:
                logger.info("Activating Safe %s on HyperCore before deposit...", self.safe_address)
                session = self._get_session()
                activation_spot_before: Decimal | None = None
                try:
                    activation_spot_before = self._fetch_safe_spot_free_usdc_balance()
                except Exception as e:
                    logger.warning("Could not snapshot HyperCore USDC before activation: %s", e)
                # On 4 December 2026 the DeFi Ecosystem Vault's first buy
                # into Bunny stopped here on v1487 after USDC reached its
                # HyperEVM satellite Safe. The helper used to look for a
                # Lagoon vault contract on that Safe and raised before any
                # activation or Bunny transaction was sent. The library now
                # resolves the satellite's native USDC from its own chain.
                activate_account(
                    web3=self.web3,
                    lagoon_vault=self.lagoon_vault,
                    deployer=self.deployer,
                    session=session,
                )
                # The helper has sent the approval and depositFor. Refresh
                # the signer before preparing the first vault deposit.
                self.deployer.sync_nonce(self.web3)
                activated = True
                # Deduct the full activation spend from the first deposit.
                # The spot balance change below determines the net fee.
                activation_cost_raw = DEFAULT_ACTIVATION_AMOUNT
                try:
                    activation_spot_after = self._fetch_safe_spot_free_usdc_balance()
                    if activation_spot_before is not None:
                        activation_spot_increase = activation_spot_after - activation_spot_before
                        activation_amount = raw_to_usdc(DEFAULT_ACTIVATION_AMOUNT)
                        if Decimal(0) < activation_spot_increase <= activation_amount:
                            activation_fee_usd = float(activation_amount - activation_spot_increase)
                except Exception as e:
                    logger.warning("Could not snapshot HyperCore USDC after activation: %s", e)
                logger.info(
                    "Safe %s activated on HyperCore (provision %d raw USDC from Safe, measured fee %s USD)",
                    self.safe_address,
                    activation_cost_raw,
                    activation_fee_usd,
                )

            if activated:
                self._log_account_mode("setup_trades")

        # Only the first buy trade in the cycle bears the activation cost.
        activation_cost_applied = False

        for trade in trades:
            assert trade.is_vault(), f"Not a vault trade: {trade}"

            if trade.is_buy() and not self.simulate:
                if not hasattr(trade, "other_data") or trade.other_data is None:
                    trade.other_data = {}

                # WARNING: Capture the Safe's HyperCore spot balance before
                # phase 1 is even broadcast. The escrow settlement can finish
                # quickly enough that taking this snapshot later, during
                # receipt handling, would already be post-deposit and make the
                # observed spot increase look like zero.
                trade.other_data["hypercore_phase1_spot_baseline_usdc"] = str(
                    self._fetch_safe_spot_free_usdc_balance()
                )

            if not trade.is_buy() and not self.simulate:
                if not hasattr(trade, "other_data") or trade.other_data is None:
                    trade.other_data = {}

                # 2026-04-16 HyperAI incident:
                # Capture this before phase 1 is broadcast. HyperCore can apply
                # ``vaultTransfer`` before receipt settlement starts, so a later
                # "baseline" may already include the withdrawn USDC. If we take
                # the baseline after receipt handling starts, the verifier waits
                # for a second perp-balance increase that will never arrive.
                trade.other_data["hypercore_phase1_perp_baseline_usdc"] = str(
                    self._fetch_safe_perp_withdrawable_balance()
                )

            if not self.simulate and not trade.is_buy() and not activated:
                raise AssertionError(
                    f"Cannot withdraw from Hypercore vault: Safe {self.safe_address} "
                    f"is not activated on HyperCore."
                )

            cost_for_this_trade = activation_cost_raw if (trade.is_buy() and not activation_cost_applied) else 0

            trade.blockchain_transactions = self._create_deposit_or_withdraw_txs(
                trade,
                activation_cost_raw=cost_for_this_trade,
            )

            # Persist per-trade activation cost for settlement to read.
            if trade.is_buy() and cost_for_this_trade > 0:
                activation_cost_applied = True
                trade.add_note(f"Activation cost: {cost_for_this_trade} raw USDC")
                if not hasattr(trade, "other_data") or trade.other_data is None:
                    trade.other_data = {}
                trade.other_data["hypercore_activation_cost_raw"] = cost_for_this_trade
                # The activation provision is not automatically its fee: the
                # portion observed in HyperCore spot remains strategy capital.
                trade.account_activation_fee_usd = activation_fee_usd

    # ------------------------------------------------------------------
    # Settlement helpers
    # ------------------------------------------------------------------

    def _broadcast_deposit_spot_to_perp(
        self,
        trade: TradeExecution,
        raw_amount: int,
    ) -> tuple[BlockchainTransaction, dict]:
        """Build, sign, and broadcast the deposit spot-to-perp leg.

        :return:
            Tuple of (BlockchainTransaction, receipt dict).
        :raises SettlementBroadcastError:
            If transaction preparation, broadcast or confirmation fails. The
            exception carries the diagnostic ``BlockchainTransaction``.
        """
        fn = build_hypercore_transfer_usd_class_call(
            self.lagoon_vault,
            hypercore_usdc_amount=raw_amount,
            to_perp=True,
        )
        tx = self._sign_module_call(
            fn,
            notes=f"Hypercore deposit phase 2: {raw_amount} raw USDC spot->perp",
            logical_function_name="sendRawAction",
        )

        try:
            receipt = self._broadcast_and_confirm_settlement_tx(tx)
        except Exception as e:
            raise SettlementBroadcastError(tx, e) from e
        return tx, receipt

    def _broadcast_deposit_perp_to_vault(
        self,
        trade: TradeExecution,
        vault_address: str,
        raw_amount: int,
    ) -> tuple[BlockchainTransaction, dict]:
        """Build, sign, and broadcast the verified deposit perp-to-vault leg."""
        fn = build_hypercore_deposit_to_vault_call(
            self.lagoon_vault,
            vault_address=vault_address,
            hypercore_usdc_amount=raw_amount,
        )
        tx = self._sign_module_call(
            fn,
            notes=f"Hypercore deposit phase 3: {raw_amount} raw USDC to vault {vault_address}",
            logical_function_name="sendRawAction",
        )

        trade.blockchain_transactions.append(tx)
        self.checkpoint_state()
        try:
            receipt = self._broadcast_and_confirm_settlement_tx(tx)
        except Exception as e:
            raise SettlementBroadcastError(tx, e) from e
        return tx, receipt

    def _broadcast_withdrawal_phase2(
        self,
        raw_amount: int,
    ) -> tuple[BlockchainTransaction, dict]:
        """Build, sign, and broadcast withdrawal phase 2 (perp -> spot).

        :raises SettlementBroadcastError:
            If transaction preparation, broadcast or confirmation fails.
        """
        fn = build_hypercore_transfer_usd_class_call(
            self.lagoon_vault,
            hypercore_usdc_amount=raw_amount,
            to_perp=False,
        )
        tx = self._sign_module_call(
            fn,
            notes=f"Hypercore withdrawal phase 2: {raw_amount} raw USDC perp->spot",
            logical_function_name="sendRawAction",
        )

        try:
            receipt = self._broadcast_and_confirm_settlement_tx(tx)
        except Exception as e:
            raise SettlementBroadcastError(tx, e) from e
        return tx, receipt

    def _broadcast_withdrawal_phase1_retry(
        self,
        vault_address: str,
        raw_amount: int,
    ) -> tuple[BlockchainTransaction, dict]:
        """Build, sign, and broadcast a retry of withdrawal phase 1.

        :raises SettlementBroadcastError:
            If transaction preparation, broadcast or confirmation fails.
        """
        tx = self._prepare_withdrawal_vault_to_perp_transaction(
            vault_address=vault_address,
            raw_amount=raw_amount,
            notes=f"Hypercore withdrawal phase 1 retry: {raw_amount} raw USDC from vault {vault_address}",
        )

        try:
            receipt = self._broadcast_and_confirm_settlement_tx(tx)
        except Exception as e:
            raise SettlementBroadcastError(tx, e) from e
        return tx, receipt

    def _prepare_withdrawal_vault_to_perp_transaction(
        self,
        vault_address: str,
        raw_amount: int,
        notes: str,
    ) -> BlockchainTransaction:
        """Build and sign one vault-to-perp withdrawal transaction."""
        fn = build_hypercore_withdraw_from_vault_call(
            self.lagoon_vault,
            vault_address=vault_address,
            hypercore_usdc_amount=raw_amount,
        )
        return self._sign_module_call(
            fn,
            notes=notes,
            logical_function_name="sendRawAction",
        )

    def _plan_same_cycle_residual_withdrawal(
        self,
        trade: TradeExecution,
        vault_address: str,
    ) -> tuple[Decimal | None, int | None]:
        """Read the first-stage residual; optional follow-up withdrawals are disabled.

        :return:
            The fresh post-first-stage equity and no second-stage request.
            First-stage proceeds continue through the normal downstream sweep.
        """
        try:
            user_equity = fetch_user_vault_equity(
                self._get_session(),
                user=self.safe_address,
                vault_address=vault_address,
                bypass_cache=True,
            )
        except Exception as e:
            trade.other_data["hypercore_second_stage_status"] = "skipped_equity_unavailable"
            trade.other_data["hypercore_second_stage_error"] = str(e)
            logger.warning(
                "Could not read same-cycle HyperCore close residual for trade %s: %s",
                trade.trade_id,
                e,
            )
            return None, None

        if user_equity is None:
            trade.other_data["hypercore_second_stage_status"] = "skipped_no_position_data"
            return None, None

        residual = user_equity.equity
        trade.other_data["hypercore_first_stage_residual_usd"] = str(residual)
        if residual <= HYPERCORE_ACCEPTED_RESIDUAL_USD:
            trade.other_data["hypercore_second_stage_status"] = "skipped_residual_accepted"
            return residual, None

        # The optional retry failed on HyperCore despite a successful EVM
        # receipt. Its minimum-value semantics are unverified: settle the
        # proven first leg and retain the remaining shares instead of retrying.
        trade.other_data["hypercore_second_stage_status"] = "skipped_pending_protocol_validation"
        return residual, None

    def _execute_second_stage_withdrawal(
        self,
        web3: Web3,
        trade: TradeExecution,
        session: HyperliquidSession,
        vault_address: str,
        request_raw: int,
        baseline_perp: Decimal,
        equity_before: Decimal | None,
        withdrawal_relative_tolerance: Decimal,
        performance_fee_rate: Decimal,
    ) -> tuple[Decimal, Decimal] | None:
        """Broadcast and verify one optional full-close residual withdrawal.

        A preparation failure or reverted receipt is a definite no-op and
        returns ``None``. Any outcome that may still arrive on HyperCore raises
        :class:`HypercoreWithdrawalVerificationError` so the caller can freeze
        the trade before sweeping the shared perp balance.
        """
        try:
            self.deployer.sync_nonce(web3)
            tx = self._prepare_withdrawal_vault_to_perp_transaction(
                vault_address=vault_address,
                raw_amount=request_raw,
                notes=(
                    "Hypercore full-close residual withdrawal: "
                    f"{request_raw} raw USDC from vault {vault_address}"
                ),
            )
        except Exception as e:
            trade.other_data["hypercore_second_stage_status"] = "skipped_preparation_failed"
            trade.other_data["hypercore_second_stage_error"] = str(e)
            logger.warning(
                "Could not prepare optional HyperCore residual withdrawal for trade %s: %s",
                trade.trade_id,
                e,
            )
            return None

        trade.blockchain_transactions.append(tx)
        trade.other_data["hypercore_second_stage_status"] = "broadcast_pending"
        trade.other_data["hypercore_second_stage_tx_hash"] = str(tx.tx_hash)
        self.checkpoint_state()

        try:
            receipt = self._broadcast_and_confirm_settlement_tx(tx)
        except Exception as e:
            trade.other_data["hypercore_second_stage_status"] = "broadcast_ambiguous"
            trade.other_data["hypercore_second_stage_error"] = str(e)
            trade.other_data["hypercore_second_stage_failure_phase"] = "second_stage_broadcast"
            self.checkpoint_state()
            raise HypercoreWithdrawalVerificationError(
                f"Second-stage broadcast outcome is ambiguous: {e}"
            ) from e

        receipt_status = receipt.get("status")
        if receipt_status == 0:
            trade.other_data["hypercore_second_stage_status"] = "reverted"
            self.checkpoint_state()
            return None
        if receipt_status != 1:
            trade.other_data["hypercore_second_stage_status"] = "broadcast_ambiguous"
            trade.other_data["hypercore_second_stage_error"] = (
                f"Receipt has invalid status: {receipt_status!r}"
            )
            trade.other_data["hypercore_second_stage_failure_phase"] = "second_stage_broadcast"
            self.checkpoint_state()
            raise HypercoreWithdrawalVerificationError(
                f"Second-stage receipt has invalid status: {receipt_status!r}"
            )

        trade.other_data["hypercore_second_stage_status"] = "receipt_confirmed"
        self.checkpoint_state()
        requested_reserve = raw_to_usdc(request_raw)
        fee_tolerance = estimate_max_withdrawal_commission(
            requested_reserve,
            performance_fee_rate,
        )

        try:
            perp_after = self._wait_for_perp_withdrawable_balance(
                baseline_balance=baseline_perp,
                expected_increase_raw=request_raw,
                relative_tolerance=withdrawal_relative_tolerance,
                performance_fee_tolerance=fee_tolerance,
                timeout=30.0,
                poll_interval=2.0,
            )
            equity = fetch_user_vault_equity(
                session,
                user=self.safe_address,
                vault_address=vault_address,
                bypass_cache=True,
            )
            equity_after = equity.equity if equity is not None else None
            if (
                equity_before is None
                or equity_after is None
                or equity_after >= equity_before
            ):
                raise HypercoreWithdrawalVerificationError(
                    "Second-stage perp increase did not have a matching vault-equity decrease"
                )
        except Exception as e:
            trade.other_data["hypercore_second_stage_status"] = "verification_ambiguous"
            trade.other_data["hypercore_second_stage_error"] = str(e)
            trade.other_data["hypercore_second_stage_failure_phase"] = "second_stage_verification"
            self.checkpoint_state()
            if isinstance(e, HypercoreWithdrawalVerificationError):
                raise
            raise HypercoreWithdrawalVerificationError(
                f"Second-stage verification is ambiguous: {e}"
            ) from e

        trade.other_data["hypercore_second_stage_status"] = "verified"
        trade.other_data["hypercore_second_stage_residual_usd"] = str(equity_after)
        self.checkpoint_state()
        return perp_after, equity_after

    @staticmethod
    def _calculate_partial_close_quantity(
        position_quantity: Decimal,
        equity_snapshots: list[tuple[Decimal, Decimal]],
    ) -> Decimal:
        """Compose per-leg equity reductions into an executed share quantity."""
        assert position_quantity > 0, f"Position quantity must be positive: {position_quantity}"
        assert equity_snapshots, "At least one verified equity reduction is required"

        retained_fraction = Decimal(1)
        for equity_before, equity_after in equity_snapshots:
            if equity_before <= 0:
                raise HypercoreWithdrawalVerificationError(
                    f"Withdrawal leg has non-positive starting equity: {equity_before}"
                )
            reduction_fraction = (equity_before - equity_after) / equity_before
            if reduction_fraction < 0 or reduction_fraction > 1:
                raise HypercoreWithdrawalVerificationError(
                    "Withdrawal leg equity reduction fraction is outside [0, 1]: "
                    f"before {equity_before}, after {equity_after}, fraction {reduction_fraction}"
                )
            retained_fraction *= Decimal(1) - reduction_fraction

        return position_quantity * (Decimal(1) - retained_fraction)

    def _broadcast_withdrawal_phase3(
        self,
        raw_amount: int,
    ) -> tuple[BlockchainTransaction, dict]:
        """Build, sign, and broadcast withdrawal phase 3 (spot -> EVM).

        :raises SettlementBroadcastError:
            If transaction preparation, broadcast or confirmation fails.
        """
        fn = build_hypercore_send_asset_to_evm_call(
            self.lagoon_vault,
            evm_usdc_amount=raw_amount,
        )
        tx = self._sign_module_call(
            fn,
            notes=f"Hypercore withdrawal phase 3: {raw_amount} raw USDC spot->EVM",
            logical_function_name="sendRawAction",
        )

        try:
            receipt = self._broadcast_and_confirm_settlement_tx(tx)
        except Exception as e:
            raise SettlementBroadcastError(tx, e) from e
        return tx, receipt

    def _settle_deposit_simulate(
        self,
        web3: Web3,
        state: State,
        trade: TradeExecution,
        receipts: Dict[str, dict],
        stop_on_execution_failure: bool,
    ):
        """Settle a Hypercore vault deposit in simulate mode.

        The batched multicall already executed all 4 steps in a single tx.
        No escrow wait or phase 2 needed — just verify receipt and mark success.

        :param web3:
            HyperEVM Web3 connection (Anvil fork).

        :param state:
            Strategy state to update.

        :param trade:
            The vault deposit trade to settle.

        :param receipts:
            Transaction receipts from the broadcast step, keyed by tx hash.

        :param stop_on_execution_failure:
            If ``True``, raise on revert instead of marking trade as failed.
        """
        broadcast_tx = trade.blockchain_transactions[-1]
        try:
            receipt = receipts[HexBytes(broadcast_tx.tx_hash)]
        except KeyError as e:
            raise KeyError(
                f"Could not find tx hash {broadcast_tx.tx_hash} in receipts: "
                f"{list(receipts.keys())}"
            ) from e

        ts = get_block_timestamp(web3, receipt["blockNumber"])

        if receipt["status"] != 1:
            logger.error(
                "Hypercore vault deposit (simulate) tx %s reverted (trade %s)",
                broadcast_tx.tx_hash,
                trade.trade_id,
            )
            report_failure(ts, state, trade, stop_on_execution_failure)
            return

        planned_reserve = trade.get_planned_reserve()
        executed_reserve = planned_reserve
        executed_amount = planned_reserve  # In simulate mode, 1:1 USDC deposit

        state.mark_trade_success(
            ts,
            trade,
            executed_price=1.0,
            executed_amount=executed_amount,
            executed_reserve=executed_reserve,
            lp_fees=0,
            native_token_price=0,
        )
        # Vault equity now proves that this deposit completed.  Remove the
        # phase-1 uncertainty checkpoint so successful positions are never
        # misreported as stranded capital by later account checks.
        self._clear_deposit_capital_at_risk(trade)

        logger.info(
            "Hypercore vault deposit (simulate) settled: %s USDC deposited",
            executed_reserve,
        )

    def _attempt_vault_deposit(
        self,
        web3: Web3,
        trade: TradeExecution,
        vault_address: str,
        deposit_raw: int,
        existing_equity: Decimal | None,
        attempt: int,
        started_at: datetime.datetime,
        previous_execution: dict | None,
    ) -> tuple[datetime.datetime, BlockchainTransaction, UserVaultEquity | None, str | None, dict | None, tuple[str, str] | None]:
        """Submit the already-funded perp-to-vault transfer once.

        Return its receipt time, signed transaction, equity observation or
        observation error, matching Core execution and any settlement failure.
        After a rejection, a fill requires the new execution's ledger credit.
        """
        receipt = None
        execution = None
        equity = None
        observation_error = None
        ts = started_at
        failure = None
        try:
            self.deployer.sync_nonce(web3)
            tx, receipt = self._broadcast_deposit_perp_to_vault(trade, vault_address, deposit_raw)
        except SettlementBroadcastError as error:
            tx = error.tx
            failure = ("deposit_perp_to_vault_broadcast", type(error.__cause__).__name__)
        else:
            ts = get_block_timestamp(web3, receipt["blockNumber"])
            if receipt["status"] != 1:
                failure = ("deposit_perp_to_vault_reverted", f"tx {tx.tx_hash} reverted")
            else:
                try:
                    equity = wait_for_vault_deposit_confirmation(
                        self._get_session(),
                        user=self.safe_address, vault_address=vault_address,
                        expected_deposit=raw_to_usdc(deposit_raw), existing_equity=existing_equity,
                        timeout=60.0, poll_interval=2.0,
                    )
                except Exception as error:
                    observation_error = type(error).__name__
                if equity is None or previous_execution is not None:
                    try:
                        execution = self._find_deposit_execution(vault_address, deposit_raw, ts, receipt, previous_execution)
                        if execution and execution.get("error"):
                            failure = (
                                "deposit_perp_to_vault_rejected",
                                f"HyperCore rejected vaultTransfer execution {execution['hash']}: {execution['error']}, "
                                f"although phase-3 tx {tx.tx_hash} succeeded. "
                                "See docs/runbooks/hypercore-rejected-deposit-recovery.md.",
                            )
                        elif previous_execution is not None:
                            # Market gains on the shares already held can hide a
                            # second rejection. Only a vaultDeposit for this
                            # execution proves that the retry bought more shares.
                            ledger = transit.fetch_hypercore_ledger_since(self.safe_address, ts)
                            if execution is None or ledger is None or not any(
                                row["hash"] == execution["hash"] and row["delta"].get("type") == "vaultDeposit"
                                and row["delta"]["vault"].lower() == vault_address.lower()
                                and Decimal(row["delta"]["usdc"]) == raw_to_usdc(deposit_raw)
                                for row in ledger
                            ):
                                raise ValueError("Retried vault deposit has no matching ledger credit")
                    except Exception:
                        failure = ("deposit_perp_to_vault_unresolved", "Cannot reconcile the HyperCore queue, execution and ledger")

        try:
            provider = get_fallback_provider(web3).get_active_provider()
        except AssertionError:
            provider = web3.provider
        if isinstance(getattr(provider, "endpoint_uri", None), str):
            rpc_name = get_provider_name(provider)
        else:
            rpc_name = type(provider).__name__
        logger.log(
            logging.WARNING if failure else logging.INFO,
            "HyperCore vault deposit trade #%s attempt %s/4 Safe %s vault %s amount_raw %s "
            "evm_tx %s evm_block %s evm_rpc %s core_tx %s core_block %s explorer %s outcome %s",
            trade.trade_id, attempt, self.safe_address, vault_address, deposit_raw,
            tx.tx_hash, receipt["blockNumber"] if receipt else None, rpc_name,
            execution["hash"] if execution else None, execution["block"] if execution else None,
            HYPERLIQUID_EXPLORER_URL, failure or ("verified" if equity is not None or execution else "unverified"),
        )
        return ts, tx, equity, observation_error, execution, failure

    def _settle_deposit(
        self,
        web3: Web3,
        state: State,
        trade: TradeExecution,
        receipts: Dict[str, dict],
        stop_on_execution_failure: bool,
    ):
        """Settle a Hypercore vault deposit (buy).

        Phase 1 approve + deposit txs were broadcast by the execution model.
        The remaining legs are intentionally not bundled, despite sharing the
        same Safe and CoreWriter precompile. HyperAI trade #1486 demonstrated
        that a successful wrapper receipt is not an atomic HyperCore settlement:
        spot->perp settled, perp->vault did not, and old generic failure
        accounting briefly treated the still-stranded USDC as Safe cash.

        Verify the phase-1 receipt and escrow release, then confirm the spot
        debit and perp credit before submitting the vault transfer. Equity
        can mask a successful top-up, as in Hyper-AI trade #1765. An
        inconclusive first observation therefore triggers an explorer check.
        If no rejected execution is observable, the existing advisory policy books
        the submission and saves an unverified note.

        A confirmed rejection can authorise up to three attempts to resend
        the funded transfer. Each retry requires its own attributed outcome.
        An unresolved retry retains the allocation. Four confirmed rejections
        can be repaired by :py:meth:`recover_failed_trade` after the executor
        has saved the failure and frozen the position.

        Activation (if needed) was already handled in :py:meth:`setup_trades`.
        """
        broadcast_tx = trade.blockchain_transactions[-1]
        try:
            receipt = receipts[HexBytes(broadcast_tx.tx_hash)]
        except KeyError as e:
            raise KeyError(
                f"Could not find tx hash {broadcast_tx.tx_hash} in receipts: "
                f"{list(receipts.keys())}"
            ) from e

        ts = get_block_timestamp(web3, receipt["blockNumber"])

        if receipt["status"] != 1:
            logger.error(
                "Hypercore vault deposit tx %s reverted (trade %s)",
                broadcast_tx.tx_hash,
                trade.trade_id,
            )
            # The phase-1 deposit definitively reverted, so no USDC left the
            # Safe and normal failed-buy reserve recovery is correct.
            self._clear_deposit_capital_at_risk(trade)
            report_failure(ts, state, trade, stop_on_execution_failure)
            return

        if trade.other_data.get(HYPERCORE_DEPOSIT_CAPITAL_AT_RISK_KEY):
            # Receipt success only proves inclusion. Keep the allocation locked
            # until bridge and internal-transfer proofs permit the final vault
            # action. Its later equity check cannot undo the bridge movement.
            trade.other_data[HYPERCORE_DEPOSIT_CAPITAL_AT_RISK_KEY]["phase"] = "phase1_confirmed"

        vault_address = self._get_vault_address(trade)
        # Read per-trade activation cost (only set on the first buy).
        activation_cost = 0
        if hasattr(trade, "other_data") and trade.other_data:
            activation_cost = trade.other_data.get("hypercore_activation_cost_raw", 0)

        # If the deposit was capped during preflight (Safe had less USDC
        # than planned), use the capped amount.  Phase 1's approve + deposit
        # was built with this amount, so escrow wait and phase 2 must use
        # exactly the same value.
        if hasattr(trade, "other_data") and trade.other_data and "hypercore_capped_deposit_raw" in trade.other_data:
            deposit_raw = trade.other_data["hypercore_capped_deposit_raw"]
            logger.info(
                "Using capped deposit amount for settlement: %d raw USDC (%s USDC) "
                "(planned was %d raw USDC, activation cost was %d raw)",
                deposit_raw, raw_to_usdc(deposit_raw),
                self._get_raw_usdc_amount(trade), activation_cost,
            )
        else:
            deposit_raw = self._get_raw_usdc_amount(trade) - activation_cost

        session = self._get_session()
        planned_reserve = trade.get_planned_reserve()
        baseline_spot_usdc: Decimal | None = None
        if hasattr(trade, "other_data") and trade.other_data:
            baseline_spot_usdc_str = trade.other_data.get(
                "hypercore_phase1_spot_baseline_usdc"
            )
            if baseline_spot_usdc_str is not None:
                baseline_spot_usdc = Decimal(baseline_spot_usdc_str)

        logger.info(
            "Hypercore deposit phase 1 succeeded (tx %s). Waiting for escrow to clear...",
            broadcast_tx.tx_hash,
        )

        # --- Escrow wait ---
        # Pass expected USDC so the escrow wait also verifies that USDC
        # appeared in the HyperCore spot balance, not just that escrows cleared.
        # WARNING: Prefer the pre-phase-1 spot baseline captured during
        # setup_trades() when it exists. Capturing a fresh baseline here can
        # already be too late on fast HyperCore settlements.
        expected_usdc_human = raw_to_usdc(deposit_raw)
        try:
            wait_for_evm_escrow_clear(
                session,
                user=self.safe_address,
                timeout=60.0,
                poll_interval=2.0,
                expected_usdc=expected_usdc_human,
                baseline_usdc=baseline_spot_usdc,
            )
        except TimeoutError as e:
            logger.error("EVM escrow did not clear: %s", e)
            self._mark_stranded_usdc(
                trade,
                deposit_raw,
                "hypercore_evm_escrow_or_spot",
            )
            self.diagnose_hyperliquid_vault_redemption_failure(
                trade, vault_address, "deposit_escrow_timeout",
                str(e),
            )
            report_failure(ts, state, trade, stop_on_execution_failure)
            return

        deposit_bridge_output: Decimal | None = None
        if baseline_spot_usdc is not None:
            current_spot_usdc = self._fetch_safe_spot_free_usdc_balance()
            observed_spot_increase = current_spot_usdc - baseline_spot_usdc
            if Decimal(0) <= observed_spot_increase <= expected_usdc_human:
                deposit_bridge_output = observed_spot_increase
            else:
                logger.warning(
                    "Cannot reliably measure HyperEVM-to-HyperCore bridge output for trade %s: "
                    "baseline %s USDC, current %s USDC, expected input %s USDC",
                    trade.trade_id,
                    baseline_spot_usdc,
                    current_spot_usdc,
                    expected_usdc_human,
                )

        logger.info("Escrow cleared. Building and broadcasting deposit settlement legs...")

        # The later advisory observation needs a baseline to measure change
        # rather than treating the whole existing holding as the top-up.
        # A failed read here precedes the internal transfer, so retain the
        # existing stop-and-record policy with funds still in HyperCore spot.
        # Only the final observation after a vault-transfer receipt is advisory.
        existing_equity: Decimal | None = None
        try:
            eq_before = fetch_user_vault_equity(
                session,
                user=self.safe_address,
                vault_address=vault_address,
                bypass_cache=True,
            )
            if eq_before is not None:
                existing_equity = eq_before.equity
                logger.info("Existing vault equity before phase 2: %s", existing_equity)
        except Exception as e:
            logger.error(
                "Cannot snapshot vault equity before phase 2: %s. "
                "Aborting deposit to prevent false verification.",
                e,
            )
            self._mark_stranded_usdc(trade, deposit_raw, "hypercore_spot")
            self.diagnose_hyperliquid_vault_redemption_failure(
                trade, vault_address, "deposit_equity_snapshot_failed",
                str(e),
            )
            report_failure(ts, state, trade, stop_on_execution_failure)
            return

        # --- Phase 2: spot -> perp ---
        # Do not collapse this with phase 3. In #1486, a bundled CoreWriter
        # request received EVM status=1 while HyperCore performed exactly this
        # first leg and silently omitted the vault transfer. These fresh
        # baselines make the following proof about this action only, not an
        # earlier bridge arrival or pre-existing perp float.
        try:
            spot_baseline = self._fetch_safe_spot_free_usdc_balance()
            perp_baseline = self._fetch_safe_perp_withdrawable_balance()
        except Exception as e:
            logger.error("Cannot snapshot deposit settlement balances: %s", e)
            self._mark_stranded_usdc(trade, deposit_raw, "hypercore_spot")
            self.diagnose_hyperliquid_vault_redemption_failure(
                trade, vault_address, "deposit_settlement_balance_snapshot_failed", str(e),
            )
            report_failure(ts, state, trade, stop_on_execution_failure)
            return
        self.deployer.sync_nonce(web3)

        try:
            phase2_tx, phase2_receipt = self._broadcast_deposit_spot_to_perp(trade, deposit_raw)
        except SettlementBroadcastError as e:
            logger.error("Deposit spot-to-perp broadcast failed: %s", e.__cause__)
            trade.blockchain_transactions.append(e.tx)
            # A timeout or RPC error does not prove the signed action was not
            # accepted. The only safe statement is "spot or perp"; telling an
            # operator to repeat it blindly can double-transfer the deposit.
            self._mark_stranded_usdc(trade, deposit_raw, "hypercore_spot_or_perp")
            self.diagnose_hyperliquid_vault_redemption_failure(
                trade, vault_address, "deposit_spot_to_perp_broadcast",
                str(e.__cause__),
            )
            report_failure(ts, state, trade, stop_on_execution_failure)
            return

        trade.blockchain_transactions.append(phase2_tx)

        if phase2_receipt["status"] != 1:
            logger.error("Hypercore deposit spot-to-perp reverted: tx %s", phase2_tx.tx_hash)
            self._mark_stranded_usdc(trade, deposit_raw, "hypercore_spot")
            self.diagnose_hyperliquid_vault_redemption_failure(
                trade, vault_address, "deposit_spot_to_perp_reverted",
                f"tx {phase2_tx.tx_hash} reverted",
            )
            report_failure(ts, state, trade, stop_on_execution_failure)
            return

        ts = get_block_timestamp(web3, phase2_receipt["blockNumber"])
        try:
            self._wait_for_deposit_spot_to_perp_transfer(
                spot_baseline,
                perp_baseline,
                deposit_raw,
                timeout=60.0,
            )
        except HypercoreWithdrawalVerificationError as e:
            logger.error("Hypercore deposit spot-to-perp verification failed: %s", e)
            self._mark_stranded_usdc(trade, deposit_raw, "hypercore_spot_or_perp")
            self.diagnose_hyperliquid_vault_redemption_failure(
                trade, vault_address, "deposit_spot_to_perp_verification", str(e),
            )
            report_failure(ts, state, trade, stop_on_execution_failure)
            return

        # In #1936 the full top-up had reached perp before the vault rejected
        # it. Repeating the bridge or the spot-to-perp transfer would fund the
        # same buy twice. All four possible submissions therefore share the
        # original TradeExecution, its funding receipt and its reserve allocation.
        funded_since = ts
        rejected_attempts = []
        actual_deposit_human = raw_to_usdc(deposit_raw)
        for attempt in range(1, 5):
            ts, phase3_tx, observed_eq, verification_error, execution, failure = self._attempt_vault_deposit(
                web3, trade, vault_address, deposit_raw, existing_equity, attempt, ts,
                rejected_attempts[-1] if rejected_attempts else None,
            )
            if failure is None:
                if observed_eq is None and execution is None:
                    warning = (
                        f"UNVERIFIED HyperCore deposit: trade #{trade.trade_id}, "
                        f"Safe {self.safe_address}, vault {vault_address}, tx {phase3_tx.tx_hash}; "
                        f"accepting submitted {actual_deposit_human} USDC without HyperCore equity confirmation. "
                        f"Baseline equity: {existing_equity}; verification details: {verification_error}"
                    )
                    logger.warning("%s", warning)
                    trade.add_note(warning)
                break

            phase, description = failure
            location = "hypercore_perp_or_vault"
            if phase == "deposit_perp_to_vault_reverted":
                location = "hypercore_perp"
            if phase == "deposit_perp_to_vault_rejected":
                location = "hypercore_perp"
                rejected_attempts.append(execution)
                trade.other_data["hypercore_deposit_rejections"] = rejected_attempts
                self.checkpoint_state()
                # HyperCore did not identify the failed validation in either
                # incident. A repeat is allowed only while this principal is
                # still attributable to the trade and the vault accepts buys.
                if execution["error"] == "Unexpected action error":
                    try:
                        funded = self._deposit_retry_funding(funded_since, actual_deposit_human, perp_baseline)
                        if funded and attempt < 4:
                            refusal = self.check_trade_before_execution(trade, funded_deposit_raw=deposit_raw)
                            if refusal is None:
                                continue
                            logger.warning("Skipping HyperCore deposit retry for trade #%s: %s", trade.trade_id, refusal)
                        elif funded:
                            trade.other_data["hypercore_rejected_deposit_exhausted"] = {
                                "amount_raw": deposit_raw,
                                "funded_since": funded_since.isoformat(),
                                "perp_baseline": str(perp_baseline),
                            }
                    except Exception:
                        logger.warning("Cannot verify retry or return prerequisites for trade #%s", trade.trade_id)

            self._mark_stranded_usdc(trade, deposit_raw, location)
            self.diagnose_hyperliquid_vault_redemption_failure(trade, vault_address, phase, description)
            report_failure(ts, state, trade, stop_on_execution_failure)
            return

        executed_amount = actual_deposit_human
        executed_reserve = (
            raw_to_usdc(deposit_raw + activation_cost)
            if "hypercore_capped_deposit_raw" in trade.other_data
            else planned_reserve
        )

        price = float(executed_reserve / executed_amount) if executed_amount else 1.0

        # HyperEVM-to-HyperCore deposits have no protocol bridge fee. Keep the
        # observed spot increase as telemetry, but do not interpret a short
        # tolerant poll as a fee.
        trade.bridge_input_amount = actual_deposit_human
        trade.bridge_output_amount = deposit_bridge_output
        trade.bridge_fee_amount = Decimal(0)
        trade.bridge_fee_asset = "USDC"
        trade.bridge_fee_usd = 0.0

        gas_cost = self._get_trade_gas_cost(trade)
        # Once the advisory read has failed, optional price telemetry must not
        # replace it with another long Info API retry window. Gas units remain
        # recorded; leaving the USD conversion unknown is preferable to making
        # the warning-and-continue path wait again before success is persisted.
        hype_usd_price = self._fetch_hype_usd_price() if observed_eq is not None else None
        trade.hypercore_cost_data_complete = (
            gas_cost is not None
            and hype_usd_price is not None
            and trade.bridge_fee_usd is not None
            and activation_cost == 0
        )

        state.mark_trade_success(
            ts,
            trade,
            executed_price=price,
            executed_amount=executed_amount,
            executed_reserve=executed_reserve,
            lp_fees=0,
            native_token_price=hype_usd_price,
            cost_of_gas=gas_cost,
        )

        # The final vault-transfer receipt ends the phase-1 allocation policy,
        # including when its equity observation was accepted with a warning.
        # Remove the retained-allocation marker before later account checks so
        # a normal, successfully settled deposit is never treated as transit
        # capital from the #1486 failure class.
        self._clear_deposit_capital_at_risk(trade)

        # Refund the unused portion of planned reserve back to the same
        # source that funded the trade.  start_execution() allocates the full
        # planned_reserve from either reserves or a CCTP bridge position;
        # mark_trade_success() zeroes reserve_currency_allocated but does NOT
        # return any unused portion.
        if executed_reserve < planned_reserve:
            refund_amount = planned_reserve - executed_reserve
            # Bridge-funded trades: return capital to the bridge position,
            # not to home-chain reserves.
            bridge_position = state.portfolio.get_bridge_position_for_chain(trade.pair.chain_id)
            if bridge_position is not None:
                bridge_position.adjust_bridge_capital_allocated(-refund_amount)
                logger.info(
                    "Refunded %s USDC to bridge position (planned %s, executed %s) for trade %s",
                    refund_amount, planned_reserve, executed_reserve, trade.trade_id,
                )
            else:
                state.portfolio.adjust_reserves(
                    trade.reserve_currency,
                    refund_amount,
                    f"Vault partial deposit refund: trade #{trade.trade_id}",
                )
                logger.info(
                    "Refunded %s USDC to reserves (planned %s, executed %s) for trade %s",
                    refund_amount, planned_reserve, executed_reserve, trade.trade_id,
                )

        logger.info(
            "Hypercore vault deposit settled: %s USDC spent, submitted vault principal %s USDC",
            executed_reserve,
            executed_amount,
        )

    def _settle_withdrawal(
        self,
        web3: Web3,
        state: State,
        trade: TradeExecution,
        receipts: Dict[str, dict],
        stop_on_execution_failure: bool,
    ):
        """Settle a Hypercore vault withdrawal (sell).

        After the phase 1 vault-withdraw tx lands on HyperEVM:

        1. Verifies the phase 1 EVM receipt.
        2. Waits for the withdrawn USDC to appear in HyperCore perp.
        3. Optionally withdraws one protected full-close residual to perp.
        4. Broadcasts phase 2 (``transferUsdClass(perp->spot)``).
        5. Waits for the USDC to appear in HyperCore spot.
        6. Broadcasts phase 3 (``sendAsset`` / spot -> EVM).
        7. Polls the Safe's EVM USDC balance until the bridged USDC arrives.
        8. Compares actual received USDC and final vault equity against the plan.
        9. Marks the trade as success or failure.

        In simulate mode, the balance verification is skipped because
        the mock CoreWriter does not actually bridge USDC.

        **Known failure mode — untracked withdrawals:**

        If the executor fails to complete this 3-phase settlement (e.g.
        timeout, restart, or network error between phases), the withdrawal
        may have already completed on Hyperliquid (the ``vaultTransfer``
        in phase 1 is irreversible once confirmed on HyperEVM) but this
        method never reaches the ``mark_trade_success()`` call with the
        actual amounts.  The trade ends up with ``executed_quantity=0``
        and no ``blockchain_transactions``.

        The ``repair`` command then creates a counter-trade (also with
        ``executed_quantity=0``), effectively nullifying the planned trade
        without realising the withdrawal actually went through on
        Hyperliquid.  This leaves a "phantom position" in the state:
        positive quantity in the executor but zero equity on-chain.

        ``correct-accounts`` detects this mismatch (Hyperliquid API
        reports zero equity for a position with positive state quantity)
        and creates a zero-proceeds repair sell trade to close the
        phantom position.  Any USDC that returned to the Safe is
        reconciled separately by the generic reserve balance correction.
        """
        # Capture baseline USDC balance before processing receipt.
        # The withdrawal multicall has already been mined but spotSend's
        # bridge delivery takes 2-10 seconds, so USDC hasn't arrived yet.
        # Capture baseline EVM USDC balance and vault equity before the
        # bridge delivers the withdrawal.  These are used for dual-chain
        # verification after the USDC arrives on EVM.
        expected_raw = self._get_raw_usdc_amount(trade)
        position_quantity_before: Decimal | None = None
        if not self.simulate:
            baseline_balance_raw = self._fetch_safe_evm_usdc_balance()
            try:
                candidate_position_quantity = state.portfolio.get_position_by_id(
                    trade.position_id
                ).get_quantity()
                if isinstance(candidate_position_quantity, Decimal):
                    position_quantity_before = candidate_position_quantity
                else:
                    logger.warning(
                        "Could not use state position quantity for withdrawal verification: "
                        "position %s returned non-Decimal value %r",
                        trade.position_id,
                        candidate_position_quantity,
                    )
            except Exception as e:
                logger.warning(
                    "Could not read state position quantity for withdrawal verification: %s",
                    e,
                )

            # If the withdrawal amount was adjusted during phase 1 build
            # (full close trades that use live vault equity), use that amount
            # for all settlement phases.  Phase 1's vaultTransfer was built
            # with this amount, so phases 2-3 must transfer exactly the same
            # amount through the pipeline: perp → spot → EVM.
            if "hypercore_capped_withdrawal_raw" in trade.other_data:
                capped_raw = trade.other_data["hypercore_capped_withdrawal_raw"]
                logger.info(
                    "Using live equity withdrawal amount for settlement: %d raw USDC (%s USDC) "
                    "(planned was %d raw USDC)",
                    capped_raw, raw_to_usdc(capped_raw),
                    expected_raw,
                )
                expected_raw = capped_raw

            logger.info(
                "Withdrawal settlement: Safe %s baseline EVM USDC = %d raw, "
                "expected increase = %d raw",
                self.safe_address, baseline_balance_raw, expected_raw,
            )
            vault_equity_before_phase1_snapshot: Decimal | None = None
            has_pre_phase1_vault_equity_snapshot = False
            vault_address = self._get_vault_address(trade)
            session = self._get_session()
            stored_perp_baseline = trade.other_data.get("hypercore_phase1_perp_baseline_usdc")
            if stored_perp_baseline is not None:
                # Prefer the setup-time baseline. A settlement-time baseline is
                # unsafe for fast HyperCore withdrawals because it can already
                # include the phase-1 ``vaultTransfer`` amount.
                baseline_perp_withdrawable = Decimal(str(stored_perp_baseline))
                logger.info(
                    "Using pre-phase-1 HyperCore perp baseline for Safe %s: %s USDC",
                    self.safe_address,
                    baseline_perp_withdrawable,
                )
            else:
                baseline_perp_withdrawable = self._fetch_safe_perp_withdrawable_balance()
                logger.warning(
                    "Missing pre-phase-1 HyperCore perp baseline for trade %s; "
                    "using settlement-time perp balance %s USDC",
                    trade.trade_id,
                    baseline_perp_withdrawable,
                )
            baseline_spot_free = self._fetch_safe_spot_free_usdc_balance()
            logger.info(
                "Withdrawal settlement: Safe %s baseline HyperCore perp withdrawable = %s USDC, "
                "baseline spot free USDC = %s",
                self.safe_address,
                baseline_perp_withdrawable,
                baseline_spot_free,
            )
            stored_vault_equity = trade.other_data.get("hypercore_phase1_vault_equity_usdc")
            if stored_vault_equity is not None:
                # Prefer the preflight equity snapshot. It is the closest live
                # "before" value for phase 1 and avoids comparing post-phase-1
                # vault equity against stale state position quantity.
                vault_equity_before_phase1_snapshot = Decimal(str(stored_vault_equity))
                has_pre_phase1_vault_equity_snapshot = True
                logger.info(
                    "Using pre-phase-1 vault equity snapshot for Safe %s in vault %s: %s USDC",
                    self.safe_address,
                    vault_address,
                    vault_equity_before_phase1_snapshot,
                )
            else:
                try:
                    eq_before = fetch_user_vault_equity(
                        session,
                        user=self.safe_address,
                        vault_address=vault_address,
                        bypass_cache=True,
                    )
                    if eq_before is not None:
                        vault_equity_before_phase1_snapshot = eq_before.equity
                        logger.warning(
                            "Missing pre-phase-1 vault equity snapshot for trade %s; "
                            "using settlement-time vault equity %s USDC",
                            trade.trade_id,
                            vault_equity_before_phase1_snapshot,
                        )
                except Exception as e:
                    logger.warning(
                        "Could not snapshot vault equity after phase 1 tx: %s", e,
                    )

        withdraw_tx = trade.blockchain_transactions[-1]
        try:
            receipt = receipts[HexBytes(withdraw_tx.tx_hash)]
        except KeyError as e:
            raise KeyError(
                f"Could not find tx hash {withdraw_tx.tx_hash} in receipts: "
                f"{list(receipts.keys())}"
            ) from e

        ts = get_block_timestamp(web3, receipt["blockNumber"])

        if receipt["status"] != 1:
            logger.error(
                "Hypercore vault withdrawal tx %s reverted (trade %s)",
                withdraw_tx.tx_hash,
                trade.trade_id,
            )
            report_failure(ts, state, trade, stop_on_execution_failure)
            return

        logger.info(
            "Hypercore vault withdrawal phase 1 EVM tx succeeded (%s)",
            withdraw_tx.tx_hash,
        )

        planned_reserve = trade.get_planned_reserve()
        withdrawal_relative_tolerance = max(
            HYPERCORE_RELATIVE_BALANCE_TOLERANCE,
            Decimal(str(trade.slippage_tolerance or 0)),
        )
        phase1_requested_reserve = raw_to_usdc(expected_raw)
        total_requested_reserve = phase1_requested_reserve
        remaining_equity_after_withdrawal: Decimal | None = None
        verified_leg_equity_snapshots: list[tuple[Decimal, Decimal]] = []
        is_explicit_full_close = (
            TradeFlag.close in trade.flags
            and not trade.other_data.get("hypercore_small_position_cleanup")
        )

        if self.simulate:
            # Simulate mode: mock CoreWriter does not bridge USDC,
            # so skip EVM balance verification and trust planned values.
            executed_reserve = planned_reserve
            effective_reserve = planned_reserve
            gross_vault_redeemed_reserve = planned_reserve
        else:
            # HyperCore deducts the vault leader performance fee from redeemed
            # profit, on or before withdrawal, so the net USDC arriving in perp
            # can fall short of the gross requested amount by up to this fee.
            # Use the worst-case fee as the maximum acceptable phase-1 shortfall
            # so a successful but fee-reduced withdrawal is not mistaken for a
            # silent vaultTransfer no-op (2026-06-13 IKAGI #1022 incident).
            performance_fee_rate = self._resolve_vault_performance_fee(trade, vault_address)
            phase1_performance_fee_tolerance = estimate_max_withdrawal_commission(
                phase1_requested_reserve,
                performance_fee_rate,
            )
            logger.info(
                "HyperCore phase-1 withdrawal for trade %s requests %s USDC gross; "
                "performance fee rate %s gives a worst-case fee of %s USDC, used as the "
                "maximum acceptable phase-1 perp arrival shortfall.",
                trade.trade_id,
                phase1_requested_reserve,
                performance_fee_rate,
                phase1_performance_fee_tolerance,
            )
            try:
                perp_balance = self._wait_for_perp_withdrawable_balance(
                    baseline_balance=baseline_perp_withdrawable,
                    expected_increase_raw=expected_raw,
                    relative_tolerance=withdrawal_relative_tolerance,
                    performance_fee_tolerance=phase1_performance_fee_tolerance,
                    timeout=30.0,
                    poll_interval=2.0,
                )
            except HypercoreWithdrawalVerificationError as e:
                current_vault_equity: Decimal | None = None
                try:
                    eq_after_phase1 = fetch_user_vault_equity(
                        session,
                        user=self.safe_address,
                        vault_address=vault_address,
                        bypass_cache=True,
                    )
                    current_vault_equity = (
                        eq_after_phase1.equity if eq_after_phase1 is not None else Decimal(0)
                    )
                except Exception as snapshot_error:
                    logger.warning(
                        "Could not refresh vault equity after phase 1 timeout: %s",
                        snapshot_error,
                    )

                phase1_equity_baseline = (
                    vault_equity_before_phase1_snapshot
                    if has_pre_phase1_vault_equity_snapshot
                    else position_quantity_before
                )
                if phase1_equity_baseline is not None and current_vault_equity is not None and self._is_withdrawal_already_reflected_in_vault_equity(
                    position_quantity_before=phase1_equity_baseline,
                    current_vault_equity=current_vault_equity,
                    expected_increase_raw=expected_raw,
                    relative_tolerance=withdrawal_relative_tolerance,
                    performance_fee_tolerance=phase1_performance_fee_tolerance,
                ):
                    perp_balance = self._fetch_safe_perp_withdrawable_balance()
                    logger.info(
                        "Withdrawal phase 1 already reflected in vault equity for trade %s: "
                        "phase-1 equity baseline %s USDC, current vault equity %s USDC, "
                        "current perp withdrawable %s USDC. Continuing with phase 2.",
                        trade.trade_id,
                        phase1_equity_baseline,
                        current_vault_equity,
                        perp_balance,
                    )
                else:
                    if current_vault_equity is None:
                        retry_margins = ()
                    else:
                        retry_margins = self._get_phase1_noop_retry_safety_margins(
                            trade,
                            usdc_to_raw(current_vault_equity),
                        )
                    retry_succeeded = False
                    last_retry_wait_error: HypercoreWithdrawalVerificationError | None = None
                    for retry_number, retry_safety_margin_raw in enumerate(retry_margins, start=1):
                        retry_raw = self._get_phase1_noop_retry_raw(
                            current_vault_equity=current_vault_equity,
                            previous_raw=expected_raw,
                            safety_margin_raw=retry_safety_margin_raw,
                            minimum_raw=(
                                HYPERCORE_FOLLOW_UP_PHASE_TOLERANCE_RAW + 1
                                if trade.other_data.get("hypercore_small_position_cleanup")
                                else HYPERCORE_WITHDRAWAL_SAFETY_MARGIN_FLOOR_RAW
                            ),
                        )
                        if retry_raw is None:
                            break

                        logger.warning(
                            "Withdrawal phase 1 for trade %s appears to have silently no-opped: %s. "
                            "Fresh vault equity is %s USDC, previous phase-1 amount was %d raw "
                            "(%s USDC). Retrying phase 1 (%d/%d) with %d raw (%s USDC), "
                            "using a %s raw safety margin.",
                            trade.trade_id,
                            e,
                            current_vault_equity,
                            expected_raw,
                            raw_to_usdc(expected_raw),
                            retry_number,
                            len(retry_margins),
                            retry_raw,
                            raw_to_usdc(retry_raw),
                            retry_safety_margin_raw,
                        )

                        self.deployer.sync_nonce(web3)
                        try:
                            retry_tx, retry_receipt = self._broadcast_withdrawal_phase1_retry(
                                vault_address=vault_address,
                                raw_amount=retry_raw,
                            )
                        except SettlementBroadcastError as retry_error:
                            logger.error(
                                "Withdrawal phase 1 retry broadcast failed for trade %s: %s",
                                trade.trade_id,
                                retry_error.__cause__,
                            )
                            trade.blockchain_transactions.append(retry_error.tx)
                            self.diagnose_hyperliquid_vault_redemption_failure(
                                trade, vault_address, "phase1_retry_broadcast",
                                str(retry_error.__cause__),
                            )
                            report_failure(ts, state, trade, stop_on_execution_failure)
                            return

                        trade.blockchain_transactions.append(retry_tx)

                        if retry_receipt["status"] != 1:
                            logger.error(
                                "Withdrawal phase 1 retry tx %s reverted for trade %s",
                                retry_tx.tx_hash,
                                trade.trade_id,
                            )
                            report_failure(ts, state, trade, stop_on_execution_failure)
                            return

                        expected_raw = retry_raw
                        phase1_requested_reserve = raw_to_usdc(expected_raw)
                        total_requested_reserve = phase1_requested_reserve
                        phase1_performance_fee_tolerance = estimate_max_withdrawal_commission(
                            phase1_requested_reserve,
                            performance_fee_rate,
                        )
                        trade.other_data["hypercore_capped_withdrawal_raw"] = retry_raw
                        trade.other_data["hypercore_first_stage_requested_raw"] = retry_raw
                        trade.other_data["hypercore_phase1_retry_safety_margin_raw"] = retry_safety_margin_raw
                        vault_equity_before_phase1_snapshot = current_vault_equity
                        has_pre_phase1_vault_equity_snapshot = True

                        try:
                            perp_balance = self._wait_for_perp_withdrawable_balance(
                                baseline_balance=baseline_perp_withdrawable,
                                expected_increase_raw=expected_raw,
                                relative_tolerance=withdrawal_relative_tolerance,
                                performance_fee_tolerance=phase1_performance_fee_tolerance,
                                timeout=30.0,
                                poll_interval=2.0,
                            )
                            retry_succeeded = True
                            break
                        except HypercoreWithdrawalVerificationError as retry_error:
                            last_retry_wait_error = retry_error
                            logger.warning(
                                "Withdrawal phase 1 retry %d/%d verification failed for trade %s: %s",
                                retry_number,
                                len(retry_margins),
                                trade.trade_id,
                                retry_error,
                            )
                            try:
                                refreshed_equity = fetch_user_vault_equity(
                                    session,
                                    user=self.safe_address,
                                    vault_address=vault_address,
                                    bypass_cache=True,
                                )
                                current_vault_equity = (
                                    refreshed_equity.equity
                                    if refreshed_equity is not None
                                    else None
                                )
                            except Exception as refresh_error:
                                logger.warning(
                                    "Could not refresh vault equity before retrying trade %s: %s",
                                    trade.trade_id,
                                    refresh_error,
                                )
                                current_vault_equity = None

                    if not retry_succeeded:
                        if (
                            not trade.other_data.get("hypercore_small_position_cleanup")
                            and last_retry_wait_error is not None
                        ):
                            self._mark_stranded_usdc(trade, expected_raw, "hypercore_perp")
                            self.diagnose_hyperliquid_vault_redemption_failure(
                                trade,
                                vault_address,
                                "phase1_retry_perp_wait",
                                str(last_retry_wait_error),
                            )
                            report_failure(ts, state, trade, stop_on_execution_failure)
                            return

                        logger.error(
                            "Withdrawal phase 1 verification failed for trade %s: %s",
                            trade.trade_id, e,
                        )

                        if current_vault_equity is not None and usdc_to_raw(current_vault_equity) < expected_raw:
                            logger.error(
                                "Not marking %s raw USDC as stranded in perp for trade %s because "
                                "fresh vault equity %s USDC is below the requested phase-1 amount "
                                "%s USDC. This matches a silent vaultTransfer no-op, not stranded perp USDC.",
                                expected_raw,
                                trade.trade_id,
                                current_vault_equity,
                                raw_to_usdc(expected_raw),
                            )
                            trade.add_note(
                                f"HyperCore vaultTransfer likely no-opped: fresh vault equity "
                                f"{current_vault_equity} USDC was below requested {raw_to_usdc(expected_raw)} USDC"
                            )
                        else:
                            self._mark_stranded_usdc(trade, expected_raw, "hypercore_perp")
                        self.diagnose_hyperliquid_vault_redemption_failure(
                            trade,
                            vault_address,
                            "phase1_retry_perp_wait" if last_retry_wait_error else "phase1_perp_wait",
                            str(last_retry_wait_error or e),
                        )
                        report_failure(ts, state, trade, stop_on_execution_failure)
                        return

            logger.info(
                "Before transferUsdClass(perp->spot), Safe %s perp withdrawable balance is %s USDC",
                self.safe_address,
                perp_balance,
            )

            if is_explicit_full_close:
                # A silent-no-op retry has already consumed the second and
                # final vault transaction allowed for this close cycle.
                if "hypercore_phase1_retry_safety_margin_raw" in trade.other_data:
                    trade.other_data["hypercore_second_stage_status"] = "skipped_phase1_retry_budget_used"
                    first_stage_equity_after = None
                    second_stage_raw = None
                elif not has_pre_phase1_vault_equity_snapshot:
                    trade.other_data["hypercore_second_stage_status"] = "skipped_missing_phase1_equity_snapshot"
                    first_stage_equity_after = None
                    second_stage_raw = None
                else:
                    first_stage_equity_after, second_stage_raw = self._plan_same_cycle_residual_withdrawal(
                        trade,
                        vault_address,
                    )
                    if (
                        vault_equity_before_phase1_snapshot is not None
                        and first_stage_equity_after is not None
                        and first_stage_equity_after < vault_equity_before_phase1_snapshot
                    ):
                        verified_leg_equity_snapshots.append(
                            (
                                vault_equity_before_phase1_snapshot,
                                first_stage_equity_after,
                            )
                        )
                    elif first_stage_equity_after is not None:
                        trade.other_data["hypercore_second_stage_status"] = "skipped_first_stage_equity_decrease_unverified"
                        trade.other_data.pop("hypercore_second_stage_requested_raw", None)
                        trade.other_data.pop("hypercore_second_stage_requested_usd", None)
                        trade.other_data.pop("hypercore_second_stage_expected_residual_usd", None)
                        second_stage_raw = None

                if second_stage_raw is not None:
                    try:
                        second_stage_result = self._execute_second_stage_withdrawal(
                            web3=web3,
                            trade=trade,
                            session=session,
                            vault_address=vault_address,
                            request_raw=second_stage_raw,
                            baseline_perp=perp_balance,
                            equity_before=first_stage_equity_after,
                            withdrawal_relative_tolerance=withdrawal_relative_tolerance,
                            performance_fee_rate=performance_fee_rate,
                        )
                    except HypercoreWithdrawalVerificationError as e:
                        self._mark_stranded_usdc(
                            trade,
                            usdc_to_raw(perp_balance - baseline_perp_withdrawable) + second_stage_raw,
                            "hypercore_perp_or_vault",
                        )
                        self.diagnose_hyperliquid_vault_redemption_failure(
                            trade,
                            vault_address,
                            trade.other_data.get(
                                "hypercore_second_stage_failure_phase",
                                "second_stage_verification",
                            ),
                            str(e),
                        )
                        report_failure(ts, state, trade, stop_on_execution_failure)
                        return

                    if second_stage_result is not None:
                        second_stage_perp, final_second_stage_equity = second_stage_result
                        assert first_stage_equity_after is not None
                        verified_leg_equity_snapshots.append(
                            (first_stage_equity_after, final_second_stage_equity)
                        )
                        perp_balance = second_stage_perp
                        expected_raw += second_stage_raw
                        total_requested_reserve += raw_to_usdc(second_stage_raw)
                        trade.other_data["hypercore_total_requested_gross_usd"] = str(
                            total_requested_reserve
                        )
                        self.checkpoint_state()

            # Propagate the observed perp balance into the phase 2 amount.
            # Phase 1 may have delivered slightly less USDC than expected
            # (HyperCore fees/rounding).  If we request more than what the
            # perp account holds, HyperCore silently rejects the
            # transferUsdClass action (EVM tx status=1 but nothing moves).
            actual_perp_increase_raw = usdc_to_raw(perp_balance - baseline_perp_withdrawable)
            trade.other_data["hypercore_total_observed_perp_increase_usd"] = str(
                raw_to_usdc(actual_perp_increase_raw)
            )
            if actual_perp_increase_raw > 0 and actual_perp_increase_raw < expected_raw:
                logger.info(
                    "Capping phase 2 amount to observed perp increase for trade %s: "
                    "%d raw (%s USDC) vs planned %d raw (%s USDC)",
                    trade.trade_id,
                    actual_perp_increase_raw, raw_to_usdc(actual_perp_increase_raw),
                    expected_raw, raw_to_usdc(expected_raw),
                )
                expected_raw = actual_perp_increase_raw

            self.deployer.sync_nonce(web3)

            try:
                phase2_tx, phase2_receipt = self._broadcast_withdrawal_phase2(expected_raw)
            except SettlementBroadcastError as e:
                logger.error("Withdrawal phase 2 broadcast failed: %s", e.__cause__)
                trade.blockchain_transactions.append(e.tx)
                self._mark_stranded_usdc(trade, expected_raw, "hypercore_perp")
                self.diagnose_hyperliquid_vault_redemption_failure(
                    trade, vault_address, "phase2_broadcast",
                    str(e.__cause__),
                )
                report_failure(ts, state, trade, stop_on_execution_failure)
                return

            trade.blockchain_transactions.append(phase2_tx)

            if phase2_receipt["status"] != 1:
                logger.error("Hypercore withdrawal phase 2 reverted: tx %s", phase2_tx.tx_hash)
                self._mark_stranded_usdc(trade, expected_raw, "hypercore_perp")
                self.diagnose_hyperliquid_vault_redemption_failure(
                    trade, vault_address, "phase2_reverted",
                    f"tx {phase2_tx.tx_hash} reverted",
                )
                report_failure(ts, state, trade, stop_on_execution_failure)
                return

            ts = get_block_timestamp(web3, phase2_receipt["blockNumber"])

            try:
                spot_balance = self._wait_for_spot_free_usdc_balance(
                    baseline_balance=baseline_spot_free,
                    expected_increase_raw=expected_raw,
                    timeout=30.0,
                    poll_interval=2.0,
                )
            except HypercoreWithdrawalVerificationError as e:
                logger.error(
                    "Withdrawal phase 2 verification failed for trade %s: %s",
                    trade.trade_id, e,
                )
                # Determine where the USDC actually is: if perp balance is
                # still elevated above the pre-phase-1 baseline, the
                # transferUsdClass silently no-opped and USDC is in perp.
                current_perp = self._fetch_safe_perp_withdrawable_balance()
                perp_increase = current_perp - baseline_perp_withdrawable
                if usdc_to_raw(perp_increase) > expected_raw // 2:
                    stranded_location = "hypercore_perp"
                else:
                    stranded_location = "hypercore_spot"
                self._mark_stranded_usdc(trade, expected_raw, stranded_location)
                self.diagnose_hyperliquid_vault_redemption_failure(
                    trade, vault_address, "phase2_spot_wait",
                    str(e),
                )
                report_failure(ts, state, trade, stop_on_execution_failure)
                return

            logger.info(
                "Before sendAsset(spot->EVM), Safe %s spot free USDC balance is %s USDC",
                self.safe_address,
                spot_balance,
            )

            # `spotSend` pays the HyperCore -> HyperEVM bridge fee out of the
            # Safe's spot balance before the linked USDC lands on HyperEVM. If
            # we try to bridge the entire visible spot balance, the phase 3 call
            # can succeed on HyperEVM while silently doing nothing on HyperCore.
            #
            # Cross-reference in upstream eth_defi package:
            # - `eth_defi.hyperliquid.core_writer.build_hypercore_send_asset_to_evm_call()`
            # - `eth_defi.hyperliquid.core_writer.compute_spot_to_evm_withdrawal_amount()`
            # - `eth_defi.hyperliquid.core_writer.build_hypercore_withdraw_multicall()`
            # - `deps/web3-ethereum-defi/docs/README-Hypercore-guard.md`
            # - `deps/web3-ethereum-defi/docs/source/tutorials/lagoon-hyperliquid.rst`
            phase3_withdraw_amount = compute_spot_to_evm_withdrawal_amount(
                spot_balance=spot_balance,
                desired_amount=raw_to_usdc(expected_raw),
            )
            phase3_raw = usdc_to_raw(phase3_withdraw_amount)
            reserved_fee_headroom_raw = max(expected_raw - phase3_raw, 0)

            logger.info(
                "Hypercore withdrawal phase 3 planning for trade %s: "
                "requested %d raw (%s USDC), observed spot free %s USDC, "
                "bridging %d raw (%s USDC), reserved headroom %d raw (%s USDC)",
                trade.trade_id,
                expected_raw,
                raw_to_usdc(expected_raw),
                spot_balance,
                phase3_raw,
                phase3_withdraw_amount,
                reserved_fee_headroom_raw,
                raw_to_usdc(reserved_fee_headroom_raw),
            )

            if phase3_raw <= 0:
                logger.error(
                    "Hypercore withdrawal phase 3 cannot bridge any USDC for trade %s: "
                    "spot free balance %s USDC is too small after reserving bridge-fee headroom. "
                    "Requested %d raw (%s USDC), reserved headroom %d raw (%s USDC)",
                    trade.trade_id,
                    spot_balance,
                    expected_raw,
                    raw_to_usdc(expected_raw),
                    reserved_fee_headroom_raw,
                    raw_to_usdc(reserved_fee_headroom_raw),
                )
                self._mark_stranded_usdc(trade, expected_raw, "hypercore_spot")
                self.diagnose_hyperliquid_vault_redemption_failure(
                    trade, vault_address, "phase3_zero_bridge_amount",
                    f"spot free {spot_balance} USDC too small after bridge-fee headroom",
                )
                report_failure(ts, state, trade, stop_on_execution_failure)
                return

            if phase3_raw != expected_raw:
                logger.info(
                    "Adjusting Hypercore withdrawal phase 3 amount for bridge fee headroom: "
                    "spot free %s USDC, requested %d raw (%s USDC), bridging %d raw (%s USDC)",
                    spot_balance,
                    expected_raw,
                    raw_to_usdc(expected_raw),
                    phase3_raw,
                    phase3_withdraw_amount,
                )

            bridge_spot_before: dict[str, Decimal] | None = None
            try:
                bridge_spot_before = self._fetch_safe_spot_free_balances()
            except Exception as e:
                logger.warning("Could not snapshot HyperCore spot balances before bridge: %s", e)

            self.deployer.sync_nonce(web3)

            try:
                phase3_tx, phase3_receipt = self._broadcast_withdrawal_phase3(phase3_raw)
            except SettlementBroadcastError as e:
                logger.error(
                    "Withdrawal phase 3 broadcast failed for trade %s: %s. "
                    "Requested %d raw, attempted %d raw after bridge-fee headroom",
                    trade.trade_id,
                    e.__cause__,
                    expected_raw,
                    phase3_raw,
                )
                trade.blockchain_transactions.append(e.tx)
                self._mark_stranded_usdc(trade, expected_raw, "hypercore_spot")
                self.diagnose_hyperliquid_vault_redemption_failure(
                    trade, vault_address, "phase3_broadcast",
                    str(e.__cause__),
                )
                report_failure(ts, state, trade, stop_on_execution_failure)
                return

            trade.blockchain_transactions.append(phase3_tx)

            if phase3_receipt["status"] != 1:
                logger.error(
                    "Hypercore withdrawal phase 3 reverted for trade %s: tx %s, "
                    "attempted bridge amount %d raw (%s USDC)",
                    trade.trade_id,
                    phase3_tx.tx_hash,
                    phase3_raw,
                    phase3_withdraw_amount,
                )
                self._mark_stranded_usdc(trade, expected_raw, "hypercore_spot")
                self.diagnose_hyperliquid_vault_redemption_failure(
                    trade, vault_address, "phase3_reverted",
                    f"tx {phase3_tx.tx_hash} reverted",
                )
                report_failure(ts, state, trade, stop_on_execution_failure)
                return

            ts = get_block_timestamp(web3, phase3_receipt["blockNumber"])

            logger.info(
                "Hypercore withdrawal phase 3 tx succeeded for trade %s: tx %s, "
                "bridge amount %d raw (%s USDC)",
                trade.trade_id,
                phase3_tx.tx_hash,
                phase3_raw,
                phase3_withdraw_amount,
            )

            # Poll for USDC arrival on EVM
            try:
                actual_increase_raw = self._wait_for_usdc_arrival(
                    baseline_balance_raw=baseline_balance_raw,
                    expected_increase_raw=phase3_raw,
                    timeout=30.0,
                    poll_interval=2.0,
                )
            except HypercoreWithdrawalVerificationError as e:
                logger.error(
                    "Withdrawal verification failed for trade %s after phase 3 tx %s: %s. "
                    "Requested %d raw, phase 3 attempted %d raw, baseline EVM balance %d raw",
                    trade.trade_id,
                    phase3_tx.tx_hash,
                    e,
                    expected_raw,
                    phase3_raw,
                    baseline_balance_raw,
                )
                self._mark_stranded_usdc(trade, expected_raw, "hypercore_spot")
                self.diagnose_hyperliquid_vault_redemption_failure(
                    trade, vault_address, "phase3_evm_arrival",
                    str(e),
                )
                report_failure(ts, state, trade, stop_on_execution_failure)
                return

            executed_reserve = raw_to_usdc(actual_increase_raw)
            bridge_spot_after: dict[str, Decimal] | None = None
            try:
                bridge_spot_after = self._fetch_safe_spot_free_balances()
            except Exception as e:
                logger.warning("Could not snapshot HyperCore spot balances after bridge: %s", e)
            # Compare against the effective withdrawal target (live equity if
            # capped, else planned) to avoid spurious "partial" warnings on
            # normal capped-close trades where live equity < planned_reserve.
            effective_reserve = raw_to_usdc(phase3_raw)
            gross_vault_redeemed_reserve = total_requested_reserve
            if executed_reserve < effective_reserve:
                logger.warning(
                    "Withdrawal partial: received %s USDC but expected %s USDC (trade %s)",
                    executed_reserve, effective_reserve, trade.trade_id,
                )

            # Dual-chain check: verify vault equity decreased on HyperCore
            # to match the USDC that arrived on EVM.  Non-fatal — EVM
            # verification already passed; this is an extra consistency check.
            remaining_equity: Decimal | None = None
            try:
                eq_after = fetch_user_vault_equity(
                    session,
                    user=self.safe_address,
                    vault_address=vault_address,
                    bypass_cache=True,
                )
                remaining_equity = eq_after.equity if eq_after else Decimal(0)
                remaining_equity_after_withdrawal = remaining_equity

                if vault_equity_before_phase1_snapshot is not None:
                    equity_decrease = (
                        vault_equity_before_phase1_snapshot - remaining_equity
                    )
                    if equity_decrease > 0:
                        # EVM arrival verifies net proceeds, while HyperCore's observed gross debit
                        # determines the quantity settled when a withdrawal under-redeems.
                        gross_vault_redeemed_reserve = equity_decrease
                        if (
                            is_explicit_full_close
                            and not verified_leg_equity_snapshots
                            and has_pre_phase1_vault_equity_snapshot
                        ):
                            # The optional between-leg equity read may have
                            # failed. The durable pre-phase-1 snapshot and the
                            # final uncached read still prove the total debit.
                            verified_leg_equity_snapshots.append(
                                (
                                    vault_equity_before_phase1_snapshot,
                                    remaining_equity,
                                )
                            )
                    expected_decrease = executed_reserve
                    tolerance = expected_decrease * Decimal("0.01")
                    if equity_decrease < expected_decrease - tolerance:
                        logger.warning(
                            "Withdrawal dual-chain mismatch: EVM USDC arrived (+%s), "
                            "but HyperCore equity decreased by only %s (expected ~%s). "
                            "Before: %s, after: %s",
                            executed_reserve, equity_decrease, expected_decrease,
                            vault_equity_before_phase1_snapshot, remaining_equity,
                        )
                    else:
                        logger.info(
                            "Withdrawal dual-chain verified: EVM USDC arrived (+%s), "
                            "HyperCore equity decreased by %s. Before: %s, after: %s",
                            executed_reserve, equity_decrease,
                            vault_equity_before_phase1_snapshot, remaining_equity,
                        )
                else:
                    logger.info(
                        "Withdrawal dual-chain check (no baseline): "
                        "EVM USDC arrived (+%s), HyperCore equity remaining: %s",
                        executed_reserve, remaining_equity,
                    )
            except Exception as e:
                logger.warning(
                    "Could not verify vault equity after withdrawal: %s", e,
                )

        position = state.portfolio.find_position_for_trade(trade, pending=True)
        position_quantity = position.get_quantity() if position else None
        close_epsilon = position.get_close_epsilon() if position else None
        closes_position_quantity = (
            isinstance(position_quantity, Decimal)
            and position is not None
            and isinstance(close_epsilon, Decimal)
            and abs(position_quantity + trade.planned_quantity) <= close_epsilon
        )

        planned_price = Decimal(str(trade.planned_price))
        assert planned_price > 0, f"Planned Hypercore vault sell price must be positive, got {planned_price}"
        planned_gross_reserve = abs(trade.planned_quantity) * planned_price
        expected_gross_redeemed_reserve = min(
            total_requested_reserve,
            planned_gross_reserve,
        )
        close_shortfall = effective_reserve - executed_reserve
        gross_close_shortfall = expected_gross_redeemed_reserve - min(
            gross_vault_redeemed_reserve,
            expected_gross_redeemed_reserve,
        )
        close_materially_short = (
            close_shortfall > raw_to_usdc(HYPERCORE_FOLLOW_UP_PHASE_TOLERANCE_RAW)
            or gross_close_shortfall > raw_to_usdc(HYPERCORE_FOLLOW_UP_PHASE_TOLERANCE_RAW)
        )
        should_close_full_quantity = (
            (trade.closing or TradeFlag.close in trade.flags or closes_position_quantity)
            and not close_materially_short
        )

        is_closing_trade = (
            trade.closing
            or TradeFlag.close in trade.flags
            or closes_position_quantity
        )
        if (
            is_explicit_full_close
            and not self.simulate
            and remaining_equity_after_withdrawal is None
        ):
            reason = "Final vault equity was unavailable after an explicit full close"
            self._mark_accounting_reconciliation_required(
                trade,
                "final_residual_verification",
                reason,
                executed_reserve,
            )
            self.diagnose_hyperliquid_vault_redemption_failure(
                trade,
                self._get_vault_address(trade),
                "final_residual_verification",
                reason,
            )
            report_failure(ts, state, trade, stop_on_execution_failure)
            return

        if (
            is_closing_trade
            and position is not None
            and remaining_equity_after_withdrawal is not None
            and not trade.other_data.get("hypercore_small_position_cleanup")
        ):
            if close_materially_short or remaining_equity_after_withdrawal > HYPERCORE_ACCEPTED_RESIDUAL_USD:
                position.other_data["hypercore_close_residual_status"] = HYPERCORE_CLOSE_RESIDUAL_STATUS_PENDING_RETRY
                position.other_data["hypercore_close_residual_value_usd"] = str(
                    remaining_equity_after_withdrawal
                )
                position.other_data["hypercore_close_residual_observed_at"] = ts.isoformat()
                position.other_data.setdefault(
                    "hypercore_close_residual_first_seen_at",
                    ts.isoformat(),
                )
                retry_count = position.other_data.get("hypercore_close_residual_retry_count", 0)
                if not isinstance(retry_count, int):
                    retry_count = 0
                retry_count += 1
                position.other_data["hypercore_close_residual_retry_count"] = retry_count
                position.other_data.pop(
                    HYPERCORE_SMALL_POSITION_CLEANUP_PENDING_REDEEM,
                    None,
                )
                should_close_full_quantity = False
                if retry_count >= 3:
                    logger.error(
                        "HyperCore close remains incomplete after %d attempts: "
                        "position %d has %s USD remaining",
                        retry_count,
                        position.position_id,
                        remaining_equity_after_withdrawal,
                    )
            else:
                position.other_data["hypercore_close_residual_status"] = HYPERCORE_CLOSE_RESIDUAL_STATUS_ACCEPTED
                position.other_data["hypercore_close_residual_value_usd"] = str(
                    remaining_equity_after_withdrawal
                )
                position.other_data["hypercore_close_residual_observed_at"] = ts.isoformat()
                position.other_data["hypercore_accepted_residual_writeoff_usd"] = str(
                    remaining_equity_after_withdrawal
                )
                position.other_data["hypercore_accepted_residual_writeoff_at"] = ts.isoformat()
                position.other_data["hypercore_accepted_residual_writeoff_reason"] = (
                    "verified_hypercore_close"
                )
                position.other_data.pop(
                    HYPERCORE_SMALL_POSITION_CLEANUP_PENDING_REDEEM,
                    None,
                )
                # The normal shortfall guard above has already succeeded.
                should_close_full_quantity = True
                trade.other_data["hypercore_accepted_residual_writeoff_usd"] = str(
                    remaining_equity_after_withdrawal
                )

        if trade.other_data.get("hypercore_small_position_cleanup") and position is not None:
            retain_cleanup_residual = (
                remaining_equity_after_withdrawal is None
                or remaining_equity_after_withdrawal
                > HYPERCORE_SMALL_POSITION_CLEANUP_CLOSE_EPSILON
            )
            if retain_cleanup_residual:
                position.other_data[
                    HYPERCORE_SMALL_POSITION_CLEANUP_PENDING_REDEEM
                ] = True
                should_close_full_quantity = False
            else:
                position.other_data.pop(
                    HYPERCORE_SMALL_POSITION_CLEANUP_PENDING_REDEEM,
                    None,
                )

        if should_close_full_quantity:
            executed_amount = trade.planned_quantity
        else:
            if is_explicit_full_close:
                if not isinstance(position_quantity_before, Decimal):
                    reason = "Position quantity was unavailable for partial full-close settlement"
                    self._mark_accounting_reconciliation_required(
                        trade,
                        "partial_quantity_verification",
                        reason,
                        executed_reserve,
                    )
                    self.diagnose_hyperliquid_vault_redemption_failure(
                        trade,
                        self._get_vault_address(trade),
                        "partial_quantity_verification",
                        reason,
                    )
                    report_failure(ts, state, trade, stop_on_execution_failure)
                    return
                try:
                    partial_close_quantity = self._calculate_partial_close_quantity(
                        position_quantity_before,
                        verified_leg_equity_snapshots,
                    )
                except (AssertionError, HypercoreWithdrawalVerificationError) as e:
                    self._mark_accounting_reconciliation_required(
                        trade,
                        "partial_quantity_verification",
                        str(e),
                        executed_reserve,
                    )
                    self.diagnose_hyperliquid_vault_redemption_failure(
                        trade,
                        self._get_vault_address(trade),
                        "partial_quantity_verification",
                        str(e),
                    )
                    report_failure(ts, state, trade, stop_on_execution_failure)
                    return
                executed_amount = -partial_close_quantity
            else:
                gross_vault_redeemed_reserve = min(
                    gross_vault_redeemed_reserve,
                    planned_gross_reserve,
                )
                executed_amount = -(gross_vault_redeemed_reserve / planned_price)

        if abs(executed_amount) > abs(trade.planned_quantity):
            error = (
                f"Executed HyperCore quantity {executed_amount} exceeds "
                f"planned quantity {trade.planned_quantity}"
            )
            self._mark_accounting_reconciliation_required(
                trade,
                "executed_quantity_verification",
                error,
                executed_reserve,
            )
            self.diagnose_hyperliquid_vault_redemption_failure(
                trade,
                self._get_vault_address(trade),
                "executed_quantity_verification",
                error,
            )
            report_failure(ts, state, trade, stop_on_execution_failure)
            return

        executed_price = float(executed_reserve / abs(executed_amount)) if executed_amount else 1.0

        if not self.simulate:
            gas_cost = self._get_trade_gas_cost(trade)
            hype_usd_price = self._fetch_hype_usd_price()

            # Measure the phase-3 fee from the spot balance delta instead of
            # treating the reserved safety headroom as a fee. Prefer a HYPE
            # debit; when HYPE is unchanged, use the USDC debit beyond the
            # requested bridge principal.
            trade.bridge_input_amount = phase3_withdraw_amount
            trade.bridge_output_amount = executed_reserve
            trade.bridge_fee_amount = None
            trade.bridge_fee_asset = None
            trade.bridge_fee_usd = None
            if bridge_spot_before is not None and bridge_spot_after is not None:
                observed_bridge_fee = calculate_hypercore_bridge_fee(
                    bridge_spot_before,
                    bridge_spot_after,
                    phase3_withdraw_amount,
                    hype_usd_price,
                )
                if observed_bridge_fee is not None:
                    trade.bridge_fee_amount, trade.bridge_fee_asset = observed_bridge_fee
                    if trade.bridge_fee_asset == "USDC":
                        trade.bridge_fee_usd = float(trade.bridge_fee_amount)

            if trade.bridge_fee_asset == "HYPE" and hype_usd_price is not None:
                trade.bridge_fee_usd = float(trade.bridge_fee_amount * Decimal(str(hype_usd_price)))

            if (
                is_closing_trade
                and vault_equity_before_phase1_snapshot is not None
                and remaining_equity is not None
            ):
                # expected_raw was re-anchored to the actual perp arrival before
                # phase 2. Principal plus reserved headroom therefore reconstructs
                # the vault withdrawal independently of the phase-3 bridge fee.
                close_value_loss = (
                    vault_equity_before_phase1_snapshot
                    - remaining_equity
                    - executed_reserve
                    - raw_to_usdc(reserved_fee_headroom_raw)
                )
                trade.hypercore_close_value_loss_usd = float(close_value_loss)
                trade.hypercore_close_residual_value_usd = float(remaining_equity)
                # The bridge fee is measured from the separate spot balance
                # delta. The close-loss formula already removes reserved USDC
                # headroom, so it does not contain either USDC or HYPE bridge
                # fees. Keep the full loss as the report's other-loss component.
                trade.hypercore_close_other_loss_usd = float(close_value_loss)

            trade.hypercore_cost_data_complete = (
                gas_cost is not None
                and hype_usd_price is not None
                and trade.bridge_fee_usd is not None
                and (
                    not is_closing_trade
                    or trade.hypercore_close_other_loss_usd is not None
                )
            )
        else:
            gas_cost = None
            hype_usd_price = None

        state.mark_trade_success(
            ts,
            trade,
            executed_price=executed_price,
            executed_amount=executed_amount,
            executed_reserve=executed_reserve,
            lp_fees=0,
            native_token_price=hype_usd_price,
            cost_of_gas=gas_cost,
        )

        logger.info(
            "Hypercore vault withdrawal settled: %s USDC withdrawn (planned %s)",
            executed_reserve, planned_reserve,
        )

    # ------------------------------------------------------------------
    # settle_trade (dispatcher)
    # ------------------------------------------------------------------

    def settle_trade(
        self,
        web3: Web3,
        state: State,
        trade: TradeExecution,
        receipts: Dict[str, dict],
        stop_on_execution_failure=False,
    ):
        """Settle a Hypercore vault trade.

        Dispatches to :py:meth:`_settle_deposit` or :py:meth:`_settle_withdrawal`
        based on the trade direction.
        """
        if trade.is_buy():
            if self.simulate:
                self._settle_deposit_simulate(web3, state, trade, receipts, stop_on_execution_failure)
            else:
                self._settle_deposit(web3, state, trade, receipts, stop_on_execution_failure)
        else:
            self._settle_withdrawal(web3, state, trade, receipts, stop_on_execution_failure)
