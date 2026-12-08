"""Lagoon vault integration."""

import datetime
import logging
import time
from dataclasses import dataclass
from decimal import Decimal
from pprint import pformat
from types import NoneType
from typing import Callable, Iterable, Optional

from eth_abi import decode
from web3 import Web3
from web3.contract.contract import ContractFunction
from web3.exceptions import ContractLogicError

from eth_defi.abi import get_abi_by_filename
from eth_defi.compat import native_datetime_utc_fromtimestamp, native_datetime_utc_now
from eth_defi.confirmation import wait_and_broadcast_multiple_nodes_mev_blocker
from eth_defi.erc_4626.vault_protocol.lagoon.analysis import \
    analyse_vault_flow_in_settlement
from eth_defi.erc_4626.vault_protocol.lagoon.settlement import \
    fetch_lagoon_settlements
from eth_defi.erc_4626.vault_protocol.lagoon.vault import (
    DEFAULT_LAGOON_POST_VALUATION_GAS, DEFAULT_LAGOON_SETTLE_GAS, LagoonVault)
from eth_defi.hotwallet import HotWallet, SignedTransactionWithNonce
from eth_defi.provider.anvil import is_anvil
from eth_defi.provider.broken_provider import get_almost_latest_block_number, get_block_tip_latency
from eth_defi.provider.named import get_provider_name
from eth_defi.provider.receipt import wait_for_transaction_receipt_robust
from eth_defi.revert_reason import extract_revert_data
from eth_defi.token import fetch_erc20_details
from eth_defi.trace import assert_transaction_success_with_explanation
from eth_typing import BlockIdentifier, HexAddress
from hexbytes import HexBytes
from tradingstrategy.chain import ChainId

from tradeexecutor.ethereum.address_sync_model import AddressSyncModel
from tradeexecutor.ethereum.lagoon.tx import LagoonTransactionBuilder
from tradeexecutor.ethereum.lighter.idle_collateral import refresh_lighter_idle_collateral
from tradeexecutor.exchange_account.lighter import create_executor_lighter_session
from tradeexecutor.ethereum.vault.settlement_policy import get_vault_settlement_confirmations
from tradeexecutor.state.balance_update import (BalanceUpdate,
                                                BalanceUpdateCause,
                                                BalanceUpdatePositionType)
from tradeexecutor.state.identifier import AssetIdentifier, TradingPairIdentifier
from tradeexecutor.state.state import State
from tradeexecutor.state.trade import TradeType
from tradeexecutor.state.sync import BalanceEventRef
from tradeexecutor.state.types import (BlockNumber, JSONHexAddress, Percent,
                                       USDollarPrice)
from tradeexecutor.strategy.interest import sync_interests
from tradeexecutor.strategy.pricing_model import PricingModel
from tradeexecutor.strategy.sync_model import OnChainBalance, UnconfirmedTreasurySync
from tradeexecutor.strategy.trading_strategy_universe import \
    TradingStrategyUniverse

logger = logging.getLogger(__name__)


class LagoonUnconfirmedSettlement(UnconfirmedTreasurySync):
    """Lagoon settlement state cannot be synchronised safely."""


def is_fast_chain(chain_id: int) -> bool:
    """Use a deeper Lagoon accounting block buffer outside Ethereum mainnet."""
    return chain_id != ChainId.ethereum.value


def _normalise_tx_hash(tx_hash: str | HexBytes) -> str:
    """Return a stable lower-case transaction hash for state deduplication."""
    return HexBytes(tx_hash).hex().lower()


def _load_lagoon_guard_v0_error_selectors() -> dict[str, bytes]:
    """Load GuardV0 custom-error selectors from the packaged Lagoon ABI.

    Keep the error parameter definitions in ``eth_defi/abi/guard/LagoonLib``:
    they are part of the deployed GuardV0 contract, not trade-executor's local
    protocol definition.
    """
    guard_abi = get_abi_by_filename("guard/LagoonLib.json")["abi"]
    return {
        entry["name"]: Web3.keccak(
            text=f'{entry["name"]}({",".join(input_["type"] for input_ in entry["inputs"])})'
        )[:4]
        for entry in guard_abi
        if entry["type"] == "error"
    }


# GuardV0 custom-error selectors derived from the packaged LagoonLib ABI.
LAGOON_GUARD_V0_ERROR_SELECTORS = _load_lagoon_guard_v0_error_selectors()

# Selector for a queue whose GuardV0 gross settlement flow exceeds the remaining
# fixed-window budget.
# Older eth-defi releases package the equivalent error as
# ``LagoonSettlementLimitExceeded(uint256,uint256)``.  Keep the executor
# importable with either ABI; the Hyperliquid vault notebooks do not exercise
# Lagoon settlement, but they import the backtest runner transitively.
LAGOON_SETTLEMENT_WINDOW_LIMIT_EXCEEDED_SELECTOR = LAGOON_GUARD_V0_ERROR_SELECTORS.get(
    "LagoonSettlementWindowLimitExceeded",
    Web3.keccak(text="LagoonSettlementWindowLimitExceeded(uint256,uint256)")[:4],
)

# GuardV0 v0.5 selectors are retained for Safe vaults deployed before eth-defi
# PR #1574. They are not in the v0.6 ABI because the contract no longer emits
# them, but an existing v0.5 Safe must retain its original settlement policy.
LAGOON_LEGACY_SETTLEMENT_LIMIT_EXCEEDED_SELECTOR = Web3.keccak(
    text="LagoonSettlementLimitExceeded(uint256,uint256)",
)[:4]
LAGOON_LEGACY_SETTLEMENT_COOLDOWN_ACTIVE_SELECTOR = Web3.keccak(
    text="LagoonSettlementCooldownActive(uint256,uint256)",
)[:4]

# Lagoon vault errors from settleDeposit() when a node's state predates the NAV
# post the receipt wait has just confirmed. Receipt visibility does not prove that
# a load-balanced provider serves state from the same block. A node with no pending
# NAV returns the first error and one with an older pending NAV returns the second.
# Both can be genuine, so a retry that never passes still fails the settlement.
LAGOON_STALE_NAV_SELECTORS = frozenset({
    Web3.keccak(text="NewTotalAssetsMissing()")[:4],
    Web3.keccak(text="WrongNewTotalAssets()")[:4],
})

# Seconds a lagging node gets to see the posted NAV after the first failed
# simulation. The hyper-ai stop on 2026-11-03 came from one failed simulation 30
# blocks after its NAV post. A revert is not an HTTP failure, so LoggingRetry cannot
# drive this, but the schedule matches the executor's Lighter session: 0, 1, 2, 4,
# 8, 16, 32, 64, 120, 120, 120 and a final 113 seconds.
LAGOON_STALE_NAV_RETRY_DURATION = 600.0
# Exponential backoff factor for LAGOON_STALE_NAV_RETRY_DURATION, in seconds.
LAGOON_STALE_NAV_BACKOFF_FACTOR = 0.5
# Longest single sleep for LAGOON_STALE_NAV_RETRY_DURATION, in seconds.
LAGOON_STALE_NAV_BACKOFF_MAX = 120.0

# Paste this into Gnosis Safe Transaction Builder for a direct v0.5 Lagoon
# settlement. The Safe must call the vault directly, rather than the guarded
# TradingStrategyModuleV0.
LAGOON_SETTLE_DEPOSIT_SAFE_TRANSACTION_BUILDER_ABI = (
    '[{"inputs":[{"internalType":"uint256","name":"_newTotalAssets","type":"uint256"}],'
    '"name":"settleDeposit","outputs":[],"stateMutability":"nonpayable","type":"function"}]'
)

# TradingStrategyModuleV0 releases predating the GuardV0 safety configuration getter.
LAGOON_UNLIMITED_LEGACY_MODULE_VERSIONS = frozenset({
    "v0.1.0",
    "v0.1.1",
    "v0.2",
    "v0.3",
    "v0.4",
})


class LagoonSettlementSafetyError(Exception):
    """Base class for executor-side GuardV0 settlement-safety failures."""


class LagoonUnsupportedTradingStrategyModuleVersion(LagoonSettlementSafetyError):
    """Raised when a module version has no explicit GuardV0 compatibility path."""


class LagoonSettlementSafetyConfigurationError(LagoonSettlementSafetyError):
    """Raised when an enabled GuardV0 policy cannot safely be validated."""


class LagoonSettlementPreflightError(LagoonSettlementSafetyError):
    """Raised when settlement simulation cannot obtain a valid on-chain input."""


class LagoonFrozenPositionSettlementError(LagoonSettlementSafetyError):
    """Raised when frozen strategy positions make a Lagoon NAV unsafe to post."""


@dataclass(frozen=True)
class LagoonSettlementPreflight:
    """Preflight result used to decide whether to broadcast settlement.

    ``should_settle`` permits the asset-manager transaction. A window-budget
    breach is represented by ``manual_settlement_required`` with Guard-reported
    raw amounts. The raw queue balances are retained for diagnostics and state
    accounting when no settlement is sent.
    """

    # True only when the asset manager may broadcast settlement automatically.
    should_settle: bool

    # True for a queue exceeding the remaining window budget.
    manual_settlement_required: bool = False

    # GuardV0-reported gross settlement amount that would be added to the budget.
    actual_amount_raw: int | None = None

    # GuardV0-reported amount already consumed in the active settlement window.
    already_used_raw: int | None = None

    # GuardV0-reported inclusive maximum gross amount for the settlement window.
    max_amount_raw: int | None = None

    # Retry timestamp for the legacy v0.5 cooldown policy.
    next_settlement_timestamp: int | None = None

    # Current pending underlying deposit balance in the Lagoon Silo, in raw units.
    pending_deposit_raw: int = 0

    # Current pending redemption share balance in the Lagoon Silo, in raw units.
    pending_redemption_shares_raw: int = 0

    @property
    def waits_for_window_reset(self) -> bool:
        """The queue fits a fresh window, so a later cycle settles it without Safe governance."""
        return self.manual_settlement_required and self.actual_amount_raw <= self.max_amount_raw


def fetch_lagoon_guard_v0_settlement_metadata(
    vault: LagoonVault,
) -> dict[str, bool | int | Decimal | None] | None:
    """Read the live GuardV0 automatic-settlement policy for frontend metadata.

    GuardV0 limits cumulative gross underlying-token movement in a fixed
    settlement window. It is *not* a net deposit-minus-redemption limit: see
    GuardV0's gross-flow calculation in
    ``.claude/docs/lagoon-treasury-settlement.md``.

    ``None`` means that this vault has no module, or has an older or unsupported
    module and therefore no GuardV0 policy to display. An enabled policy whose
    vault topology does not match the Lagoon vault is deliberately also omitted:
    displaying a limit for a different vault would mislead the frontend.

    :return:
        Policy fields for ``on_chain_data.smart_contracts`` (serialised by the
        metadata JSON encoder), or ``None`` when GuardV0 is unavailable.
    """
    if vault.trading_strategy_module_address is None:
        # A Lagoon vault can be used without executor-managed Safe automation.
        return None

    module = vault.trading_strategy_module
    try:
        module_version = module.functions.getTradingStrategyModuleVersion().call()
    except (ContractLogicError, ValueError):
        # GuardV0 was introduced after these releases, which do not expose the
        # version getter or the settlement-safety configuration getter.
        return None

    # GuardV0 settlement metadata has the same explicit compatibility boundary
    # as LagoonVaultSyncModel._has_lagoon_settlement_safety(). Do not infer
    # support for a future GuardV0/module release from a similarly shaped ABI.
    if module_version != "v0.6":
        return None

    try:
        (
            allowed,
            limit_enabled,
            asset,
            pending_silo,
            max_settlement_amount_raw,
            settlement_window_seconds,
            settled_amount_in_window_raw,
            settlement_window_end_timestamp,
        ) = module.functions.getLagoonSettlementSafetyConfig(vault.address).call()
    except (ContractLogicError, ValueError) as e:
        logger.warning(
            "Could not read GuardV0 settlement metadata for Lagoon vault %s from module %s: %s",
            vault.address,
            vault.trading_strategy_module_address,
            e,
        )
        return None

    # GuardV0 configures a module globally but enables it per Lagoon vault.
    # Refuse to publish a plausible-looking cap if the getter resolves another
    # asset or Silo; the executor takes the same fail-closed approach before
    # it submits an automated settlement.
    if asset.lower() != vault.underlying_token.address.lower() or pending_silo.lower() != vault.silo_address.lower():
        logger.warning(
            "Not exposing GuardV0 settlement metadata for Lagoon vault %s: "
            "the policy targets asset %s and Silo %s",
            vault.address,
            asset,
            pending_silo,
        )
        return None

    limit_enabled = bool(allowed and limit_enabled)
    remaining_budget_raw = max(max_settlement_amount_raw - settled_amount_in_window_raw, 0)
    return {
        # GuardV0 lets the frontend identify the policy which produced these values.
        "guard_version": "GuardV0",
        # GuardV0 applies a cap only after both its vault permission and limit are enabled.
        "automatic_settlement_window_limit_enabled": limit_enabled,
        # The cap is meaningful only while GuardV0 actively applies its policy.
        "automatic_settlement_window_limit": (
            vault.underlying_token.convert_to_decimals(max_settlement_amount_raw)
            if limit_enabled
            else None
        ),
        # Raw units avoid any loss of precision in frontend integrations.
        "automatic_settlement_window_limit_raw": max_settlement_amount_raw if limit_enabled else None,
        "settlement_window_seconds": settlement_window_seconds,
        "settled_amount_in_window": (
            vault.underlying_token.convert_to_decimals(settled_amount_in_window_raw)
            if limit_enabled
            else None
        ),
        "settled_amount_in_window_raw": settled_amount_in_window_raw if limit_enabled else None,
        "remaining_automatic_settlement_budget": (
            vault.underlying_token.convert_to_decimals(remaining_budget_raw)
            if limit_enabled
            else None
        ),
        "remaining_automatic_settlement_budget_raw": remaining_budget_raw if limit_enabled else None,
        # Unix timestamp. A zero value means no non-empty settlement has opened a window.
        "settlement_window_end_timestamp": settlement_window_end_timestamp,
    }


def _get_position_vault_log_suffix(position) -> str:
    """Get optional vault name suffix for position freshness logs."""
    vault_name = position.pair.get_vault_name()
    if not vault_name:
        metadata = position.pair.get_token_metadata()
        if isinstance(metadata, dict):
            vault_name = metadata.get("vault_name")
        else:
            vault_name = getattr(metadata, "vault_name", None)

    if vault_name:
        return f", vault={vault_name}"

    return ""


def _sign_lagoon_treasury_call(
    web3: Web3,
    hot_wallet: HotWallet,
    func: ContractFunction,
    *,
    gas_limit: int | None = None,
) -> SignedTransactionWithNonce:
    """Sign a Lagoon treasury call with an explicit or estimated gas limit.

    :py:meth:`LagoonVaultSyncModel.sync_treasury` estimates immediately before
    each live signature. Arbitrum includes the cost of posting data to Ethereum
    in its gas estimate. During ECO's December 2026 run that charge alone
    exceeded the old 500,000 gas limit and both RPCs rejected the transaction.

    :param web3:
        Connection used by the hot wallet to price gas.
    :param hot_wallet:
        Asset manager that sends the transaction and supplies the estimate's
        sender address.
    :param func:
        Bound NAV publication or wrapped investor settlement call.
    :param gas_limit:
        Explicit limit in gas units. The Anvil path supplies its existing limit.
        With no limit, use the bound call's RPC estimate plus 100,000 gas.
    :raise RuntimeError:
        The RPC could not estimate the call. The signer has not allocated a nonce.
    """
    if gas_limit is None:
        try:
            estimate = func.estimate_gas({"from": hot_wallet.address})
        except Exception as exc:
            raise RuntimeError(f"Could not estimate gas for Lagoon {func.fn_name} at {func.address}") from exc

        # Leave gas unset on the estimate request so the node can account for
        # the full posting cost. Add room for a price change before inclusion.
        gas_limit = estimate + 100_000
        logger.info(
            "Lagoon %s at %s gas estimate %d, signing with limit %d",
            func.fn_name,
            func.address,
            estimate,
            gas_limit,
        )

    return hot_wallet.sign_bound_call_with_new_nonce(
        func,
        tx_params={"gas": gas_limit},
        web3=web3,
        fill_gas_price=True,
    )


def _transact_anvil_sequentially(
    web3,
    hot_wallet: HotWallet,
    txs: list[tuple[ContractFunction, int]],
    *,
    timeout: int = 120,
) -> list:
    """Broadcast a small ordered tx batch directly on Anvil.

    Anvil forks are prone to returning transient ``nonce too low`` errors when
    we feed already-signed sequential transactions through the multi-node retry
    broadcast helper that is designed for real RPC infrastructure. In unit
    tests we only have a single local Anvil node, so we re-sync the wallet
    nonce once against the local chain and then sign, submit and confirm the
    transactions one by one against the active provider.
    """
    provider = getattr(web3, "provider", None)
    active_provider = getattr(provider, "get_active_provider", lambda: provider)()
    direct_web3 = Web3(active_provider) if active_provider is not None else web3
    hot_wallet.sync_nonce(direct_web3)

    tx_hashes = []
    for bound_func, gas_limit in txs:
        signed_tx = _sign_lagoon_treasury_call(
            direct_web3,
            hot_wallet,
            bound_func,
            gas_limit=gas_limit,
        )
        tx_hash = direct_web3.eth.send_raw_transaction(signed_tx.rawTransaction)
        receipt = direct_web3.eth.wait_for_transaction_receipt(tx_hash, timeout=timeout)
        if receipt["status"] != 1:
            assert_transaction_success_with_explanation(direct_web3, tx_hash)
        tx_hashes.append(tx_hash)

    return tx_hashes


def _simulate_settlement_after_nav_post(
    web3: Web3,
    transaction: dict,
    retry_stale_nav: bool,
) -> None:
    """Simulate settlement, giving a lagging node time to see the posted NAV.

    Only :py:data:`LAGOON_STALE_NAV_SELECTORS` are retried, with exponential
    backoff until :py:data:`LAGOON_STALE_NAV_RETRY_DURATION` has passed since the
    first failure. Sleeps are shortened so the final attempt starts when that
    budget runs out. Any other outcome returns to the caller at once, including a
    GuardV0 limit reported once the node has caught up, so the caller's existing
    classification still applies. A genuinely consumed or replaced NAV gives the
    same selectors, so a failure after the budget is raised rather than ignored.
    The single scheduler worker waits meanwhile.

    :param web3:
        Connection used for the simulation.

    :param transaction:
        The wrapped asset-manager settlement call.

    :param retry_stale_nav:
        Retry the stale NAV selectors. Modules without settlement safety treat
        a failed simulation as a logged deferral, so they do not need this.

    :raise Exception:
        The last simulation failure, unchanged.
    """
    retries = 0
    retry_started_at = None
    while True:
        try:
            web3.eth.call(transaction)
            return
        except Exception as e:
            revert_data = extract_revert_data(e)
            selector = revert_data[:4] if revert_data is not None else None
            if not retry_stale_nav or selector not in LAGOON_STALE_NAV_SELECTORS:
                raise

            now = time.monotonic()
            retry_started_at = now if retry_started_at is None else retry_started_at
            remaining = LAGOON_STALE_NAV_RETRY_DURATION - (now - retry_started_at)
            if remaining <= 0:
                raise

            backoff = LAGOON_STALE_NAV_BACKOFF_FACTOR * 2**retries if retries else 0.0
            sleep_seconds = min(backoff, LAGOON_STALE_NAV_BACKOFF_MAX, remaining)
            retries += 1
            # eth_call goes to the read provider, not any transaction endpoint.
            get_call_provider = getattr(web3, "get_active_call_provider", lambda: web3.provider)
            logger.warning(
                "Lagoon settlement simulation may be reading state from before the NAV post, "
                "selector=%s, provider=%s, retry %d in %.0f seconds, %.0f seconds left",
                selector.hex(),
                get_provider_name(get_call_provider()),
                retries,
                sleep_seconds,
                remaining,
            )
            time.sleep(sleep_seconds)


class LagoonVaultSyncModel(AddressSyncModel):
    """Update Lagoon vault balances.

    - We do specific NAV update and settlement cycle to update
    """

    def __init__(
        self,
        vault: LagoonVault,
        hot_wallet: HotWallet | None,
        extra_gnosis_gas: int = 500_000,
        valuation_data_freshness=datetime.timedelta(hours=4),
        min_nav_change_update: Percent=0.005,
        unit_testing=False,
        calculate_valuation_func: Callable[..., USDollarPrice] | None = None,
        defer_redemption_without_reserve_liquidity: bool = False,
        abort_lagoon_settlement_on_frozen_positions: bool = False,
        disable_broadcast: bool = False,
        hypersync_api_key: str | None = None,
    ):
        """
        :param extra_gnosis_gas:
            How much extra gas we need for transactions going through Gnosis machinery.

            Because of estimation problems.

        :param valuation_data_freshness:
            Crash is valuation data is older than this.

            Abort posting new valuations to onchain the valuation is too old.

        :param unit_testing:
            Don't use minor regorg safe latest block protection.

            Needed for tenderly.

        :param disable_broadcast:
            Unit-testing switch that suppresses every Lagoon treasury
            transaction. The sync still reads and values the treasury, but
            does not post NAV or settle the investor queue.

        :param min_nav_change_update:
            Minimum change relative to the vault's settled onchain NAV before
            an empty-queue cycle posts and settles a new valuation. Investor
            queues always trigger a NAV post and settlement attempt.

        :param calculate_valuation_func:
            Optional strategy-specific NAV calculation function.

            When set, :py:meth:`calculate_valuation` delegates to this
            callable instead of using the default
            ``portfolio.get_net_asset_value()``.

            This is needed for strategies where external systems (e.g.
            FreqTrade managing GMX positions) move funds in and out of
            the Safe without the trade engine knowing, making the
            portfolio's reserve balance stale.

            See :py:func:`tradeexecutor.exchange_account.gmx.create_gmx_vault_valuation_func`
            for the GMX-specific implementation.

        :param defer_redemption_without_reserve_liquidity:
            When enabled, do not post NAV or settle a redemption queue if the
            Safe and pending Silo deposits do not cover the redemption amount.
            External-account cash management can then create a withdrawal
            trade first.

        :param abort_lagoon_settlement_on_frozen_positions:
            Safety feature for live trading.

            When enabled, abort Lagoon settlement before NAV calculation if the
            strategy has frozen positions. This forces operators to resolve the
            frozen positions manually first and avoids miscounting or double
            counting capital in the posted NAV.
        :param hypersync_api_key:
            Explicit HyperSync credential; disabled or absent credentials use RPC in executor callers.
        """
        assert isinstance(vault, LagoonVault), f"Got {type(vault)} instead of LagoonVault"
        if hot_wallet is not None:
            # We can do initial setup without hot wallet
            assert isinstance(hot_wallet, HotWallet), f"Got {type(hot_wallet)} instead of HotWallet"
        self.hypersync_api_key = hypersync_api_key
        self.vault = vault
        self.hot_wallet = hot_wallet
        self.extra_gnosis_gas = extra_gnosis_gas
        self.valuation_data_freshness = valuation_data_freshness
        self.min_nav_change_update = min_nav_change_update
        self.anvil = is_anvil(self.web3)  # Running test mode
        self.unit_testing = unit_testing  #
        self.disable_broadcast = disable_broadcast
        self.calculate_valuation_func = calculate_valuation_func
        self.lighter_pool_account: tuple[int, str] | None = None
        self.lighter_pool_session = None
        self.lighter_pool_bridge_pair: TradingPairIdentifier | None = None
        self.defer_redemption_without_reserve_liquidity = defer_redemption_without_reserve_liquidity
        self.abort_lagoon_settlement_on_frozen_positions = abort_lagoon_settlement_on_frozen_positions
        assert vault.trading_strategy_module, "LagoonVault.trading_strategy_module initialisation param not set - needed to run the sync model properly"
        # assert isinstance(self.web3.provider, MEVBlockerProvider), f"This sync model needs MEVBlockerProvider, got {type(self.web3.provider)}"

    def __repr__(self):
        return f"<LagoonVaultSyncModel for vault {self.vault.name} ({self.vault_address})>"

    @property
    def web3(self):
        return self.vault.web3

    @property
    def portfolio_address(self) -> HexAddress:
        return self.vault.spec.vault_address

    @property
    def vault_address(self) -> HexAddress:
        return self.vault.address

    @property
    def chain_id(self) -> ChainId:
        return ChainId(self.vault.spec.chain_id)

    def has_async_deposits(self):
        return True

    def _check_frozen_positions_for_settlement(
        self,
        state: State,
        *,
        post_valuation: bool,
    ) -> None:
        """Abort Lagoon settlement before NAV calculation if frozen positions exist."""
        if not post_valuation:
            return

        if not self.abort_lagoon_settlement_on_frozen_positions:
            return

        frozen_count = len(state.portfolio.frozen_positions)
        if frozen_count == 0:
            return

        raise LagoonFrozenPositionSettlementError(
            "Lagoon settlement safety feature aborted settlement because the strategy has "
            f"{frozen_count} frozen position(s). Resolve frozen positions manually before "
            "calculating NAV to avoid miscounting or double counting capital."
        )

    def get_hot_wallet(self) -> Optional[HotWallet]:
        return self.hot_wallet

    def get_key_address(self) -> Optional[str]:
        return self.vault.vault_address

    def get_main_address(self) -> Optional[JSONHexAddress]:
        return self.vault.vault_address

    def get_token_storage_address(self) -> Optional[str]:
        return self.vault.safe_address

    def get_safe_latest_block(self) -> int:
        if self.anvil or self.unit_testing:
            # On Anvil tests, we need to always follow the latest block
            # Set self.unit_testing when using Tenderly
            return self.web3.eth.block_number

        if is_fast_chain(self.web3.eth.chain_id):
            # Fast chains can advance several blocks between reads from different
            # RPC backends. Keep Lagoon settlement and Safe balance reads at least
            # 16 blocks behind the tip without reducing a larger provider buffer.
            block_delay = get_vault_settlement_confirmations(self.web3.eth.chain_id, get_block_tip_latency(self.web3))
            return max(1, self.web3.eth.block_number - block_delay)

        return get_almost_latest_block_number(self.web3)

    def create_transaction_builder(self) -> LagoonTransactionBuilder:
        return LagoonTransactionBuilder(self.vault, self.hot_wallet, self.extra_gnosis_gas)

    def sync_initial(
        self,
        state: State,
        reserve_asset: AssetIdentifier | None = None,
        reserve_token_price: USDollarPrice | None = None,
        **kwargs,
    ):
        """Set ups sync starting point"""
        super().sync_initial(
            state=state,
            reserve_asset=reserve_asset,
            reserve_token_price=reserve_token_price,
        )

        start_block = kwargs.get("start_block")
        if start_block is not None:
            state.sync.deployment.block_number = start_block

        deployment = state.sync.deployment
        deployment.vault_token_name = self.vault.name
        deployment.vault_token_symbol = self.vault.symbol

    def sync_interests(
        self,
        timestamp: datetime.datetime,
        state: State,
        universe: TradingStrategyUniverse,
        pricing_model: PricingModel,
    ) -> list[BalanceUpdate]:
        """Sync interests events.

        - Read interest gained onchain

        - Apply it to your state

        :return:
            The list of applied interest change events
        """

        return sync_interests(
            web3=self.web3,
            wallet_address=self.get_token_storage_address(),
            timestamp=timestamp,
            state=state,
            universe=universe,
            pricing_model=pricing_model,
        )

    def fetch_onchain_balances(
        self,
        assets: list[AssetIdentifier],
        filter_zero=True,
        block_identifier: BlockIdentifier = None,
    ) -> Iterable[OnChainBalance]:
        # Use parent's multichain-aware implementation which routes
        # assets to the correct chain's web3 connection (e.g. CCTP bridge
        # positions hold destination-chain USDC that must be queried on
        # that chain, not the vault's home chain).
        if block_identifier is None:
            block_identifier = self.get_safe_latest_block()

        return super().fetch_onchain_balances(
            sorted(assets, key=lambda a: a.address),
            filter_zero=filter_zero,
            block_identifier=block_identifier,
        )

    def is_valuation_fresh(self, valued_at: datetime.datetime, *, now: datetime.datetime) -> bool:
        """Check the mark age against the treasury's share-price freshness limit."""
        return now - valued_at < self.valuation_data_freshness

    def calculate_valuation(self, state: State, *, block_number: int | None = None) -> USDollarPrice:
        """Calculate NAV of the vault.

        - Calculate the equity of all assets in the vault
        - Check that we do not use stale data
        - If a strategy-specific ``calculate_valuation_func`` was provided
          (e.g. for GMX), delegate to it; otherwise use the default
          ``portfolio.get_net_asset_value()``

        The freshness check always runs regardless of which valuation
        path is used.

        :param state:
            Current strategy state.
        :param block_number:
            Block number at which to read on-chain state.
            Forwarded to ``calculate_valuation_func`` when set.
        """

        if self.lighter_pool_account is not None:
            if self.calculate_valuation_func is not None:
                raise RuntimeError("Custom NAV callbacks cannot be combined with Lighter pool collateral")
            if self.lighter_pool_session is None:
                self.lighter_pool_session = create_executor_lighter_session()
            account_index, safe_address = self.lighter_pool_account
            refresh_lighter_idle_collateral(state, self.lighter_pool_session, account_index, safe_address)
            if self.lighter_pool_bridge_pair is not None and not any(
                p.pair.is_cctp_bridge() and p.pair.get_destination_chain_id() == 1
                for p in state.portfolio.get_all_positions()
            ):
                # Coordinated activation can leave an unused fee allowance in
                # the satellite Safe. Import it once into the existing bridge
                # cash ledger; later balances must reconcile through trades.
                pair = self.lighter_pool_bridge_pair
                ethereum = self.web3config.get_connection(ChainId.ethereum)
                token = fetch_erc20_details(ethereum, pair.base.address)
                amount = token.fetch_balance_of(safe_address)
                if amount:
                    # As in existing missing-position accounting correction,
                    # book an observed custody balance, not a new CCTP transfer
                    # or investor subscription. No reserve cash is debited.
                    now = native_datetime_utc_now()
                    bridge, correction, _ = state.create_trade(
                        now, pair, amount, None, 1.0, TradeType.accounting_correction,
                        pair.quote, 1.0,
                        notes="Verified satellite cash left by coordinated Lighter activation",
                    )
                    correction.mark_success(now, 1.0, amount, amount, 0, None, force=True)
        elif state.portfolio.lighter_idle_collateral:
            raise RuntimeError("Lighter collateral exists but its deployment account is not configured")

        now = native_datetime_utc_now()
        all_positions = list(state.portfolio.get_open_and_frozen_positions())
        logger.info(
            "calculate_valuation() freshness check: %d open/frozen positions, now=%s, threshold=%s",
            len(all_positions),
            now,
            self.valuation_data_freshness,
        )
        for p in all_positions:
            if p.get_quantity() != 0:
                # Frozen positions may have quantity of 0 (failed open trades) and cannot have value
                valued_at = p.get_last_valued_at()
                updated_ago = now - valued_at
                last_event = p.valuation_updates[-1] if p.valuation_updates else None

                logger.info(
                    "Freshness check position #%d %s: valued_at=%s, ago=%s, valuation_updates=%d, last_pricing_at=%s, kind=%s, qty=%s%s",
                    p.position_id,
                    p.pair.base.token_symbol,
                    valued_at,
                    updated_ago,
                    len(p.valuation_updates),
                    p.last_pricing_at,
                    p.pair.kind.value,
                    p.get_quantity(),
                    _get_position_vault_log_suffix(p),
                )

                # Try to dump as much as possible information for diagnostics
                assert self.is_valuation_fresh(valued_at, now=now), f"The last valuation of this position is too old for us to comfortably update the onchain share price. Position {p}. Now: {now}, updated at: {valued_at}, diff: {updated_ago}, threshold: {self.valuation_data_freshness}, last valuation event: {last_event}"
            else:
                logger.info(
                    "Freshness check position #%d %s: skipped (quantity=0)%s",
                    p.position_id,
                    p.pair.base.token_symbol,
                    _get_position_vault_log_suffix(p),
                )

        if self.calculate_valuation_func is not None:
            valuation = self.calculate_valuation_func(state, block_number=block_number)
            pending_value = state.portfolio.get_vault_settlement_pending_value()
            total_valuation = valuation + pending_value
            if total_valuation < 0:
                raise ValueError("Lagoon NAV cannot be negative")
            return total_valuation
        else:
            return state.portfolio.get_net_asset_value(include_interest=True)

    def _fetch_lagoon_queue_amounts(
        self,
        block_number: int,
    ) -> tuple[Decimal, Decimal]:
        """Read aggregate investor queue amounts at one explicit block."""
        flow_manager = self.vault.get_flow_manager()
        return (
            flow_manager.fetch_pending_deposit(block_number),
            flow_manager.calculate_underlying_needed_for_redemptions(block_number),
        )

    def _get_recorded_lagoon_settlement_hashes(self, reserve_position) -> set[str]:
        """Return settlement transaction hashes already represented in state."""
        hashes = set()
        for event in reserve_position.get_balance_update_events():
            if event.cause != BalanceUpdateCause.deposit_and_redemption:
                continue
            if event.tx_hash is None:
                raise RuntimeError(
                    "Cannot initialise Lagoon settlement recovery because reserve "
                    f"balance update #{event.balance_update_id} at block "
                    f"{event.block_number} has no transaction hash"
                )
            hashes.add(_normalise_tx_hash(event.tx_hash))
        return hashes

    def _fetch_lagoon_settlements(
        self,
        start_block: int,
        end_block: int,
        use_hypersync: bool = True,
    ) -> list:
        """Prefer indexed settlements, retrying incomplete/failed reads with RPC."""
        if use_hypersync and self.hypersync_api_key and not self.anvil:
            try:
                return fetch_lagoon_settlements(
                    vault=self.vault,
                    start_block=start_block,
                    end_block=end_block,
                    use_hypersync=True,
                    hypersync_api_key=self.hypersync_api_key,
                    hypersync_timeout=90.0,
                )
            except Exception as exc:
                logger.warning("Lagoon HyperSync settlement read failed (%s); retrying with RPC", type(exc).__name__)
        return fetch_lagoon_settlements(
            vault=self.vault,
            start_block=start_block,
            end_block=end_block,
            use_hypersync=False,
        )

    def _probe_unconfirmed_lagoon_settlements(
        self,
        *,
        safe_sync_block: int,
        recorded_hashes: set[str],
    ) -> None:
        """Defer a cycle when a newer external Lagoon settlement exists."""
        tip = self.web3.eth.block_number
        if tip < safe_sync_block:
            raise LagoonUnconfirmedSettlement(
                f"Lagoon RPC tip {tip:,} is behind safe sync block {safe_sync_block:,}"
            )
        if tip == safe_sync_block:
            return

        try:
            unsettled = self._fetch_lagoon_settlements(safe_sync_block + 1, tip, use_hypersync=False)
        except Exception as e:
            raise LagoonUnconfirmedSettlement(
                "Cannot prove Lagoon's unconfirmed block range has no settlement"
            ) from e

        unknown_hashes = {
            _normalise_tx_hash(row.tx_hash)
            for row in unsettled
            if _normalise_tx_hash(row.tx_hash) not in recorded_hashes
        }
        if unknown_hashes:
            raise LagoonUnconfirmedSettlement(
                "Lagoon settlement(s) are inside the confirmation buffer: "
                + ", ".join(sorted(unknown_hashes))
            )

    def _discover_lagoon_settlements(
        self,
        *,
        state: State,
        reserve_position,
        safe_sync_block: int,
    ) -> list:
        """Reject stale treasury snapshots and analyse unrecorded settlements.

        Recorded external-vault claims must fit inside the same buffered block
        as the Safe balance. Otherwise reconciliation would erase their newly
        credited cash before NAV publication. Use existing transaction receipts
        and the normal deferred-sync error, including after a process restart.

        :param state: Existing portfolio, trades and treasury cursors.
        :param reserve_position: Home-chain reserve whose Safe balance will be read.
        :param safe_sync_block: Buffered block, including any caller's upper bound.
        :return: Confirmed Lagoon settlement analyses not yet recorded in state.
        :raises LagoonUnconfirmedSettlement: A known flow is newer than the snapshot.
        """
        treasury = state.sync.treasury
        deployment_block = state.sync.deployment.block_number
        assert deployment_block is not None, "Lagoon deployment block missing; run trade-executor init"

        # A claim can be mined ahead of our buffered snapshot. Keep its credited
        # cash until that snapshot includes it, also across process restarts.
        latest_vault_settlement = 0
        for position in state.portfolio.get_all_positions(pending=True):
            if position.simulated:
                continue
            for trade in position.trades.values():
                if not trade.is_vault() or trade.pair.chain_id != reserve_position.asset.chain_id:
                    continue
                for tx in trade.blockchain_transactions:
                    if (tx.other or {}).get("vault_settlement_action") not in {"claim", "reclaim", "direct payout"}:
                        continue
                    if trade.is_vault_settlement_in_flight():
                        raise LagoonUnconfirmedSettlement(
                            f"Vault trade #{trade.trade_id} has an unreconciled payout transaction {tx.tx_hash}; "
                            "defer treasury sync and inspect the saved transaction if recovery keeps failing"
                        )
                    if tx.block_number is not None:
                        latest_vault_settlement = max(latest_vault_settlement, tx.block_number)
        if latest_vault_settlement > safe_sync_block:
            raise LagoonUnconfirmedSettlement(
                f"Vault settlement block {latest_vault_settlement:,} is ahead of "
                f"Lagoon safe sync block {safe_sync_block:,}; defer treasury sync"
            )

        recorded_hashes = self._get_recorded_lagoon_settlement_hashes(reserve_position)
        previous_cursor = treasury.last_lagoon_settlement_block_scanned
        if previous_cursor is not None and safe_sync_block < previous_cursor:
            raise LagoonUnconfirmedSettlement(
                f"Lagoon safe sync block {safe_sync_block:,} is behind settlement cursor {previous_cursor:,}"
            )

        self._probe_unconfirmed_lagoon_settlements(
            safe_sync_block=safe_sync_block,
            recorded_hashes=recorded_hashes,
        )

        start_block = deployment_block if previous_cursor is None else previous_cursor + 1
        if start_block > safe_sync_block:
            return []

        rows = self._fetch_lagoon_settlements(start_block, safe_sync_block)
        tx_hashes = {
            _normalise_tx_hash(row.tx_hash)
            for row in rows
            if _normalise_tx_hash(row.tx_hash) not in recorded_hashes
        }
        tx_receipts = [
            (tx_hash, self.web3.eth.get_transaction_receipt(HexBytes(tx_hash)))
            for tx_hash in tx_hashes
        ]
        tx_receipts.sort(
            key=lambda item: (item[1]["blockNumber"], item[1]["transactionIndex"])
        )
        return [
            analyse_vault_flow_in_settlement(self.vault, HexBytes(tx_hash))
            for tx_hash, _receipt in tx_receipts
        ]

    def _create_lagoon_settlement_event(
        self,
        *,
        event_id: int,
        reserve_position,
        reserve_asset: AssetIdentifier,
        analysis,
        old_balance: Decimal,
        origin: str,
    ) -> BalanceUpdate:
        """Build one persistent reserve event from a verified Lagoon receipt."""
        delta = analysis.get_underlying_diff()
        other_data = analysis.get_serialiable_diagnostics_data()
        other_data["settlement_origin"] = origin

        return BalanceUpdate(
            balance_update_id=event_id,
            position_type=BalanceUpdatePositionType.reserve,
            cause=BalanceUpdateCause.deposit_and_redemption,
            asset=reserve_position.asset,
            block_mined_at=analysis.timestamp,
            strategy_cycle_included_at=analysis.timestamp,
            chain_id=reserve_asset.chain_id,
            old_balance=old_balance,
            quantity=delta,
            owner_address=None,
            tx_hash=_normalise_tx_hash(analysis.tx_hash),
            log_index=None,
            position_id=None,
            usd_value=float(delta),
            notes=f"Lagoon reserve update at tx {analysis.tx_hash.hex()}, block {analysis.block_number:,}",
            block_number=analysis.block_number,
            other_data=other_data,
        )

    def _commit_confirmed_lagoon_settlements(
        self,
        *,
        state: State,
        reserve_position,
        reserve_asset: AssetIdentifier,
        analyses: list,
        safe_sync_block: int,
        reserve_balance: Decimal,
        pending_deposits: Decimal,
        pending_redemptions: Decimal,
        share_count: Decimal,
        strategy_cycle_ts: datetime.datetime,
    ) -> list[BalanceUpdate]:
        """Apply analysed settlement flows and one Safe/queue snapshot."""
        treasury = state.sync.treasury
        next_event_id = state.portfolio.next_balance_update_id
        old_balance = reserve_position.quantity
        events = []
        for analysis in analyses:
            event = self._create_lagoon_settlement_event(
                event_id=next_event_id,
                reserve_position=reserve_position,
                reserve_asset=reserve_asset,
                analysis=analysis,
                old_balance=old_balance,
                origin="discovered_by_scan",
            )
            events.append(event)
            next_event_id += 1
            old_balance += event.quantity

        for event in events:
            reserve_position.add_balance_update_event(event)
            treasury.balance_update_refs.append(BalanceEventRef.from_balance_update_event(event))
        state.portfolio.next_balance_update_id = next_event_id
        reserve_position.quantity = reserve_balance
        reserve_position.reserve_token_price = 1.0
        reserve_position.last_pricing_at = native_datetime_utc_now()
        reserve_position.last_sync_at = native_datetime_utc_now()
        treasury.last_lagoon_settlement_block_scanned = safe_sync_block
        treasury.last_block_scanned = safe_sync_block
        treasury.last_updated_at = native_datetime_utc_now()
        treasury.last_cycle_at = strategy_cycle_ts
        treasury.pending_deposits = float(pending_deposits)
        treasury.pending_redemptions = float(pending_redemptions)
        treasury.share_count = share_count
        treasury.balance_update_refs.sort(
            key=lambda ref: (ref.strategy_cycle_included_at or datetime.datetime.min, ref.balance_event_id)
        )
        return events

    def _mark_treasury_sync_completed(
        self,
        treasury_sync,
        strategy_cycle_ts: datetime.datetime,
        block_number: int,
        pending_deposits: Decimal | None = None,
        pending_redemptions: Decimal | None = None,
        share_count: Decimal | None = None,
    ) -> None:
        """Mark one consistent Lagoon treasury/queue snapshot as complete."""
        treasury_sync.last_updated_at = native_datetime_utc_now()
        treasury_sync.last_cycle_at = strategy_cycle_ts
        treasury_sync.last_block_scanned = block_number
        if pending_deposits is not None:
            treasury_sync.pending_deposits = float(pending_deposits)
        if pending_redemptions is not None:
            treasury_sync.pending_redemptions = float(pending_redemptions)
        if share_count is not None:
            treasury_sync.share_count = share_count

    def _has_lagoon_settlement_safety(self) -> bool:
        """Check whether the supported module enables GuardV0 settlement safety."""
        module = self.vault.trading_strategy_module
        try:
            module_version = module.functions.getTradingStrategyModuleVersion().call()
        except (ContractLogicError, ValueError):
            # This is the existing pre-version-getter module behaviour.
            module_version = "v0.1.0"

        # Older modules have no GuardV0 getter, so retain their unlimited
        # settlement behaviour instead of probing an ABI they do not expose.
        if module_version in LAGOON_UNLIMITED_LEGACY_MODULE_VERSIONS:
            return False

        # A new contract release must opt in here explicitly. Guessing support
        # from a version shape or a failed feature probe could bypass GuardV0.
        if module_version not in {"v0.5", "v0.6"}:
            raise LagoonUnsupportedTradingStrategyModuleVersion(
                f"Unsupported Lagoon TradingStrategyModuleV0 version {module_version!r}. "
                "Add an explicit settlement-safety implementation before using this version."
            )

        try:
            (
                allowed,
                limit_enabled,
                asset,
                pending_silo,
                _max_settlement_amount_raw,
                _settlement_window,
                _settled_amount_in_window,
                _window_end_timestamp,
            ) = module.functions.getLagoonSettlementSafetyConfig(
                self.vault.address,
            ).call()
        except Exception as e:
            raise LagoonSettlementSafetyConfigurationError(
                f"Could not read Lagoon settlement safety configuration from supported "
                f"TradingStrategyModuleV0 {self.vault.trading_strategy_module_address}"
            ) from e

        # GuardV0 may be deployed but disabled for this vault: this is the
        # explicit unlimited-policy scenario, not a configuration failure.
        if not limit_enabled:
            return False

        # An enabled GuardV0 policy must apply to this exact Lagoon vault,
        # underlying asset and pending Silo. Fail closed on any mismatch.
        if not allowed:
            raise LagoonSettlementSafetyConfigurationError(
                f"Lagoon settlement safety policy is not enabled for vault {self.vault.address}"
            )

        if asset.lower() != self.vault.underlying_token.address.lower():
            raise LagoonSettlementSafetyConfigurationError(
                f"Lagoon settlement safety asset mismatch: GuardV0 measures {asset}, "
                f"but vault underlying is {self.vault.underlying_token.address}"
            )

        if pending_silo.lower() != self.vault.silo_address.lower():
            raise LagoonSettlementSafetyConfigurationError(
                f"Lagoon settlement safety Silo mismatch: GuardV0 measures {pending_silo}, "
                f"but vault Silo is {self.vault.silo_address}"
            )

        return True

    def _preflight_lagoon_settlement(
        self,
        settle_func: ContractFunction,
    ) -> LagoonSettlementPreflight:
        """Simulate guarded settlements and empty-queue NAV settlements before spending gas."""
        flow_manager = self.vault.get_flow_manager()
        call_web3 = self.web3

        if self.anvil or self.unit_testing:
            # Consecutive reads on an Anvil fork must use the same provider as
            # the transaction broadcast. A fallback provider can briefly lag
            # locally mined NAV updates.
            provider = getattr(self.web3, "provider", None)
            active_provider = getattr(provider, "get_active_provider", lambda: provider)()
            call_web3 = Web3(active_provider) if active_provider is not None else self.web3

            def fetch_raw_balance(token) -> int:
                data = token.contract.functions.balanceOf(self.vault.silo_address)._encode_transaction_data()
                result = call_web3.eth.call({"to": token.address, "data": data}, block_identifier="latest")
                if len(result) != 32:
                    raise LagoonSettlementPreflightError(
                        f"Invalid ERC-20 balanceOf response from {token.address}: {result.hex()}"
                    )
                return int.from_bytes(result, byteorder="big")

            pending_deposit_raw = fetch_raw_balance(self.vault.underlying_token)
            pending_redemption_shares_raw = fetch_raw_balance(self.vault.share_token)
        else:
            # In production use the normal Lagoon flow manager so reads retain
            # the configured multi-provider retry and failover behaviour.
            pending_deposit_raw = self.vault.underlying_token.convert_to_raw(
                flow_manager.fetch_pending_deposit("latest"),
            )
            pending_redemption_shares_raw = self.vault.share_token.convert_to_raw(
                flow_manager.fetch_pending_redemption("latest"),
            )

        empty_queue = pending_deposit_raw == 0 and pending_redemption_shares_raw == 0
        guarded = self._has_lagoon_settlement_safety()

        # Preserve the existing unlimited path for queued flows. Empty queues
        # still need settleDeposit() to accept the posted NAV, so simulate them
        # even on older modules before spending gas.
        if not guarded and not empty_queue:
            return LagoonSettlementPreflight(
                should_settle=True,
                pending_deposit_raw=pending_deposit_raw,
                pending_redemption_shares_raw=pending_redemption_shares_raw,
            )

        assert self.hot_wallet is not None
        try:
            # Simulate the exact wrapped asset-manager call after NAV posting.
            # On Anvil, call_web3 is pinned to the provider that observed the
            # locally mined NAV transaction. Production uses the normal
            # multi-provider connection and retains its failover behaviour.
            # A revert is a valid RPC response and does not trigger failover,
            # so a lagging node is handled by the retry in this helper.
            # Keep the simulation uncapped so the Guard can run even when
            # Ethereum data posting costs exceed the former fixed gas limit.
            _simulate_settlement_after_nav_post(
                call_web3,
                {
                    "from": self.hot_wallet.address,
                    "to": settle_func.address,
                    "data": settle_func._encode_transaction_data(),
                },
                retry_stale_nav=guarded,
            )
        except Exception as e:
            # Provider envelopes are not uniform. Recover the raw custom-error
            # payload before classifying expected GuardV0 and legacy deferrals.
            revert_data = extract_revert_data(e)
            # A transport failure is not evidence that the module rejects an
            # empty settlement. Keep that failure visible to the caller.
            if revert_data is None and not isinstance(e, ContractLogicError):
                raise

            selector = revert_data[:4] if revert_data is not None else None
            if selector == LAGOON_SETTLEMENT_WINDOW_LIMIT_EXCEEDED_SELECTOR:
                # GuardV0 measures gross movement, not net cash movement. A
                # direct Safe settlement can recover immediately; otherwise
                # the queue must wait for the fixed window to reset.
                already_used_raw, actual_amount_raw, max_amount_raw = decode(
                    ["uint256", "uint256", "uint256"],
                    revert_data[4:],
                )
                return LagoonSettlementPreflight(
                    should_settle=False,
                    manual_settlement_required=True,
                    actual_amount_raw=actual_amount_raw,
                    already_used_raw=already_used_raw,
                    max_amount_raw=max_amount_raw,
                    pending_deposit_raw=pending_deposit_raw,
                    pending_redemption_shares_raw=pending_redemption_shares_raw,
                )
            if selector == LAGOON_LEGACY_SETTLEMENT_LIMIT_EXCEEDED_SELECTOR:
                actual_amount_raw, max_amount_raw = decode(
                    ["uint256", "uint256"],
                    revert_data[4:],
                )
                return LagoonSettlementPreflight(
                    should_settle=False,
                    manual_settlement_required=True,
                    actual_amount_raw=actual_amount_raw,
                    already_used_raw=0,
                    max_amount_raw=max_amount_raw,
                    pending_deposit_raw=pending_deposit_raw,
                    pending_redemption_shares_raw=pending_redemption_shares_raw,
                )
            if selector == LAGOON_LEGACY_SETTLEMENT_COOLDOWN_ACTIVE_SELECTOR:
                _current_timestamp, next_settlement_timestamp = decode(
                    ["uint256", "uint256"],
                    revert_data[4:],
                )
                return LagoonSettlementPreflight(
                    should_settle=False,
                    next_settlement_timestamp=next_settlement_timestamp,
                    pending_deposit_raw=pending_deposit_raw,
                    pending_redemption_shares_raw=pending_redemption_shares_raw,
                )
            if empty_queue and not guarded:
                logger.warning(
                    "Lagoon empty-queue settlement simulation failed for module %s; "
                    "posted NAV has not reached totalAssets()",
                    self.vault.trading_strategy_module_address,
                    exc_info=True,
                )
                return LagoonSettlementPreflight(
                    should_settle=False,
                    pending_deposit_raw=pending_deposit_raw,
                    pending_redemption_shares_raw=pending_redemption_shares_raw,
                )
            # Liquidity, access-control and unexpected guarded module reverts
            # are not deferrals; retain fail-fast behaviour for those faults.
            raise

        # A successful guarded or empty-queue simulation may spend gas on the
        # real asset-manager settlement transaction.
        return LagoonSettlementPreflight(
            should_settle=True,
            pending_deposit_raw=pending_deposit_raw,
            pending_redemption_shares_raw=pending_redemption_shares_raw,
        )

    def _log_lagoon_settlement_window_wait(
        self,
        preflight: LagoonSettlementPreflight,
    ) -> None:
        """Report a queue that only has to wait for the GuardV0 window to reset.

        This is the normal outcome of a large deposit, so it is a trade log
        line, rather than an alert asking the operator to do something.

        The NAV update has already been sent when this runs. The window end is
        only shown to the operator, so an RPC failure while reading it falls
        back to a generic description instead of failing the treasury sync.
        """
        underlying_token = self.vault.underlying_token
        try:
            metadata = fetch_lagoon_guard_v0_settlement_metadata(self.vault)
        except Exception as e:
            logger.warning("Could not read the GuardV0 settlement window end for the wait message: %s", e)
            metadata = None
        window_end = (
            f"{native_datetime_utc_fromtimestamp(metadata['settlement_window_end_timestamp'])} UTC"
            if metadata
            else "the window end"
        )
        logger.trade(
            "Lagoon settlement waiting for the GuardV0 window: %s %s queued, %s %s left of the %s %s budget. "
            "Settles automatically on the first cycle after %s.",
            underlying_token.convert_to_decimals(preflight.actual_amount_raw),
            underlying_token.symbol,
            underlying_token.convert_to_decimals(preflight.max_amount_raw - preflight.already_used_raw),
            underlying_token.symbol,
            underlying_token.convert_to_decimals(preflight.max_amount_raw),
            underlying_token.symbol,
            window_end,
        )

    def _log_manual_lagoon_settlement_required(
        self,
        preflight: LagoonSettlementPreflight,
        new_total_assets_raw: int,
    ) -> None:
        """Tell the operator to settle an oversized GuardV0 queue through Safe governance."""
        assert preflight.actual_amount_raw is not None
        assert preflight.already_used_raw is not None
        assert preflight.max_amount_raw is not None
        underlying_token = self.vault.underlying_token
        logger.error(
            "Lagoon automated settlement skipped: queue exceeds the whole "
            "GuardV0 settlement-window budget. "
            "chain=%d vault=%s safe_address=%s module=%s pending_deposit=%s %s "
            "pending_redemption_shares_raw=%d gross_flow=%s %s (%d raw) already_used=%s %s (%d raw) cap=%s %s (%d raw). "
            "NAV update succeeded and both queues remain pending. A window reset "
            "cannot help: use direct Safe governance. Gnosis Safe Transaction Builder: "
            "Safe=%s, to=%s, value=0, operation=0, ABI=%s, _newTotalAssets=%d.",
            self.chain_id.value,
            self.vault.address,
            self.vault.safe_address,
            self.vault.trading_strategy_module_address,
            underlying_token.convert_to_decimals(preflight.pending_deposit_raw),
            underlying_token.symbol,
            preflight.pending_redemption_shares_raw,
            underlying_token.convert_to_decimals(preflight.actual_amount_raw),
            underlying_token.symbol,
            preflight.actual_amount_raw,
            underlying_token.convert_to_decimals(preflight.already_used_raw),
            underlying_token.symbol,
            preflight.already_used_raw,
            underlying_token.convert_to_decimals(preflight.max_amount_raw),
            underlying_token.symbol,
            preflight.max_amount_raw,
            self.vault.safe_address,
            self.vault.address,
            LAGOON_SETTLE_DEPOSIT_SAFE_TRANSACTION_BUILDER_ABI,
            new_total_assets_raw,
        )

    def sync_treasury(
        self,
        strategy_cycle_ts: datetime.datetime,
        state: State,
        supported_reserves: Optional[list[AssetIdentifier]] = None,
        end_block: BlockNumber | NoneType = None,
        post_valuation=False,
        force_valuation: bool = False,
    ) -> list[BalanceUpdate]:
        """Sync Lagoon treasury.

        - Calculate NAV
        - Post and settle it onchain if `post_valuation` is true and either the
          investor queue is nonempty or NAV exceeds the configured tolerance
        - Raise if a broadcast valuation or settlement transaction fails

        :param post_valuation:
            Broadcast NAV and settlement when the investor queue is nonempty
            or NAV exceeds the empty-queue tolerance. Treasury reconciliation
            still runs when this is false.

        :param force_valuation:
            Refresh even a small NAV change before a final withdrawal.
            Does not bypass Guard settlement limits or cooldowns.
        """

        web3 = self.web3
        sync = state.sync

        vault = self.vault
        treasury_sync = sync.treasury
        portfolio = state.portfolio

        assert sync.is_initialised(), f"Vault sync not initialised: {sync}\nPlease run trade-executor init command"

        match len(portfolio.reserves):
            case 1:
                # We have already run sync once
                logger.info("Reserve previously synced at %s", treasury_sync.last_updated_at)
                reserve_position = portfolio.get_default_reserve_position()
                reserve_asset = reserve_position.asset
            case 0:
                # Tabula rasa sync, need to create initial reserve position
                logger.info("Creating initial reserve")
                assert supported_reserves is not None
                reserve_asset = supported_reserves[0]
                state.portfolio.initialise_reserves(reserve_asset, reserve_token_price=1.0)
                reserve_position = portfolio.get_default_reserve_position()
            case _:
                raise NotImplementedError("Multireserve not supported")

        assert reserve_asset.is_stablecoin()

        reserve_token = fetch_erc20_details(
            web3,
            reserve_asset.address,
            cache=self.vault.token_cache,
            chain_id=reserve_asset.chain_id,
        )

        # Freeze all accounting reads at one reorganisation-buffered block.
        # Discover investor flows before Safe-balance reconciliation so a direct
        # Safe settlement cannot be silently treated as strategy PnL.
        safe_sync_block = self.get_safe_latest_block()
        if end_block is not None:
            safe_sync_block = min(safe_sync_block, end_block)

        analyses = self._discover_lagoon_settlements(
            state=state,
            reserve_position=reserve_position,
            safe_sync_block=safe_sync_block,
        )
        pending_deposits, pending_redemptions = self._fetch_lagoon_queue_amounts(safe_sync_block)
        share_count = vault.fetch_total_supply(safe_sync_block)
        onchain_balance = reserve_token.fetch_balance_of(
            self.get_token_storage_address(),
            block_identifier=safe_sync_block,
        )
        recovered_events = self._commit_confirmed_lagoon_settlements(
            state=state,
            reserve_position=reserve_position,
            reserve_asset=reserve_asset,
            analyses=analyses,
            safe_sync_block=safe_sync_block,
            reserve_balance=onchain_balance,
            pending_deposits=pending_deposits,
            pending_redemptions=pending_redemptions,
            share_count=share_count,
            strategy_cycle_ts=strategy_cycle_ts,
        )
        if analyses:
            logger.info(
                "Recovered %d Lagoon settlement transaction(s) through block %d",
                len(analyses),
                safe_sync_block,
            )

        if (
            post_valuation
            and self.defer_redemption_without_reserve_liquidity
            and pending_redemptions > onchain_balance + pending_deposits
        ):
            shortfall = pending_redemptions - onchain_balance - pending_deposits
            logger.warning(
                "Deferring Lagoon NAV and redemption settlement until the external "
                "exchange account can return enough USDC; check free collateral and "
                "use account-correction commands for recovery: required=%s, Safe=%s, "
                "pending Silo deposits=%s, shortfall=%s",
                pending_redemptions,
                onchain_balance,
                pending_deposits,
                shortfall,
            )
            self._mark_treasury_sync_completed(
                treasury_sync=treasury_sync,
                strategy_cycle_ts=strategy_cycle_ts,
                block_number=safe_sync_block,
                pending_deposits=pending_deposits,
                pending_redemptions=pending_redemptions,
                share_count=share_count,
            )
            return recovered_events

        self._check_frozen_positions_for_settlement(
            state,
            post_valuation=post_valuation,
        )

        if any(t.pair.is_lighter_pool() and t.is_vault_settlement_in_flight() for t in state.portfolio.get_all_trades()):
            logger.info("Deferring Lagoon NAV and settlement while a Lighter pool operation is pending")
            self._mark_treasury_sync_completed(
                treasury_sync=treasury_sync,
                strategy_cycle_ts=strategy_cycle_ts,
                block_number=safe_sync_block,
                pending_deposits=pending_deposits,
                pending_redemptions=pending_redemptions,
                share_count=share_count,
            )
            return recovered_events

        valuation = self.calculate_valuation(state, block_number=safe_sync_block)

        if self.lighter_pool_account is not None and share_count > 0:
            queued_shares = vault.get_flow_manager().fetch_pending_redemption(safe_sync_block)
            # The old on-chain price can still omit the activation collateral.
            # Size the queue against the complete NAV we are about to publish.
            needed = Decimal(str(valuation)) * queued_shares / share_count
            token = vault.underlying_token
            if token.convert_to_raw(needed) > token.convert_to_raw(onchain_balance + pending_deposits):
                logger.info("Deferring investor redemption until enough satellite and vault capital returns to the hub Safe")
                self._mark_treasury_sync_completed(
                    treasury_sync=treasury_sync,
                    strategy_cycle_ts=strategy_cycle_ts,
                    block_number=safe_sync_block,
                    pending_deposits=pending_deposits,
                    pending_redemptions=needed,
                    share_count=share_count,
                )
                return recovered_events

        if not post_valuation:
            logger.warning("LagoonVaultSyncModel.sync_treasury() called with post_valuation=False")
            return recovered_events

        if self.disable_broadcast:
            # GuardV0 requires a current NAV before settlement. Consequently,
            # DISABLE_BROADCAST must skip both transaction types: posting NAV
            # alone would still spend gas and violates the caller's explicit
            # dry-run/unit-test contract.
            logger.info(
                "Lagoon treasury broadcasting disabled: not posting NAV or settling the investor queue"
            )
            return recovered_events

        valuation_decimal = Decimal(valuation)

        # An empty queue needs a new onchain valuation only when NAV has moved
        # enough from the last settled totalAssets(). Queued investor flows
        # always require a fresh NAV regardless of this threshold.
        pending_redemption_shares = vault.get_flow_manager().fetch_pending_redemption(
            safe_sync_block
        )
        queue_is_empty = pending_deposits == 0 and pending_redemption_shares == 0
        if queue_is_empty:
            flow_manager = vault.get_flow_manager()
            queue_is_empty = (
                flow_manager.fetch_pending_deposit("latest") == 0
                and flow_manager.fetch_pending_redemption("latest") == 0
            )
        if queue_is_empty and not force_valuation:
            settled_nav = vault.fetch_total_assets(safe_sync_block)
            nav_change = abs(valuation_decimal - settled_nav)
            below_tolerance = nav_change == 0 or (
                settled_nav > 0
                and nav_change < settled_nav * Decimal(str(self.min_nav_change_update))
            )
            if below_tolerance:
                logger.info(
                    "Skipping Lagoon NAV post: calculated=%s, settled=%s, queue empty, tolerance=%.4f%%",
                    valuation_decimal,
                    settled_nav,
                    self.min_nav_change_update * 100,
                )
                return recovered_events

        assert self.hot_wallet, "asset_manager HotWallet needed to post Lagoon NAV"
        old_balance = reserve_position.quantity
        logger.info("Posting new Lagoon valuation: %f USD", valuation)
        valuation_func = vault.post_new_valuation(valuation_decimal)

        if self.anvil or self.unit_testing:
            logger.info("Broadcasting Lagoon valuation on Anvil")
            nav_tx_hash = _transact_anvil_sequentially(
                web3,
                self.hot_wallet,
                [(valuation_func, DEFAULT_LAGOON_POST_VALUATION_GAS)],
            )[0]
        else:
            signed_nav_tx = _sign_lagoon_treasury_call(web3, self.hot_wallet, valuation_func)
            wait_and_broadcast_multiple_nodes_mev_blocker(
                web3.provider,
                [signed_nav_tx],
            )
            nav_tx_hash = signed_nav_tx.hash

        nav_receipt = wait_for_transaction_receipt_robust(
            web3,
            nav_tx_hash,
            confirmation_block_count=2,
            extra_sleep=2.0,
            allow_partial_visibility_after_timeout=True,
        )
        if nav_receipt["status"] != 1:
            assert_transaction_success_with_explanation(web3, nav_tx_hash, func=valuation_func)

        # Do not pre-sign settlement: GuardV0 is evaluated against the state
        # after this confirmed NAV transaction.
        nav_block_number = nav_receipt["blockNumber"]

        logger.info("Confirmed Lagoon NAV transaction %s at block %d. Preparing settlement.", nav_tx_hash.hex(), nav_block_number)

        settle_func = vault.settle_via_trading_strategy_module(valuation_decimal)
        preflight = self._preflight_lagoon_settlement(settle_func)

        # Every settlement that is not broadcast still updates sync metadata. In
        # particular, pending redemptions must remain reserved so yield logic
        # cannot allocate cash needed for a deferred or manual settlement.
        if not preflight.should_settle:
            metadata_block_number = web3.eth.block_number
            flow_manager = vault.get_flow_manager()
            pending_redemptions = flow_manager.calculate_underlying_needed_for_redemptions(metadata_block_number)
            share_count = vault.fetch_total_supply(metadata_block_number)

            if preflight.waits_for_window_reset:
                self._log_lagoon_settlement_window_wait(preflight)
            elif preflight.manual_settlement_required:
                # Gross flow is above the GuardV0 cap. The Safe, rather than
                # the guarded asset manager, must deliberately settle it.
                self._log_manual_lagoon_settlement_required(
                    preflight,
                    reserve_token.convert_to_raw(valuation_decimal),
                )
            elif preflight.next_settlement_timestamp is not None:
                next_eligible_at = native_datetime_utc_fromtimestamp(preflight.next_settlement_timestamp)
                logger.info(
                    "Lagoon automated settlement deferred by legacy GuardV0 cooldown until %s. "
                    "The queue will be retried automatically. Pending deposit raw=%d, "
                    "pending redemption shares raw=%d.",
                    next_eligible_at,
                    preflight.pending_deposit_raw,
                    preflight.pending_redemption_shares_raw,
                )
            self._mark_treasury_sync_completed(
                treasury_sync=treasury_sync,
                strategy_cycle_ts=strategy_cycle_ts,
                block_number=nav_block_number,
                pending_deposits=flow_manager.fetch_pending_deposit(metadata_block_number),
                pending_redemptions=pending_redemptions,
                share_count=share_count,
            )
            return recovered_events

        # Only successful guarded, unlimited or empty-queue preflight reaches
        # this point; settlement-window budget reverts spend no gas.
        if self.anvil or self.unit_testing:
            logger.info("Broadcasting Lagoon settlement on Anvil after preflight")
            settle_tx_hash = _transact_anvil_sequentially(
                web3,
                self.hot_wallet,
                [(settle_func, DEFAULT_LAGOON_SETTLE_GAS)],
            )[0]
        else:
            signed_settle_tx = _sign_lagoon_treasury_call(web3, self.hot_wallet, settle_func)
            wait_and_broadcast_multiple_nodes_mev_blocker(
                web3.provider,
                [signed_settle_tx],
            )
            settle_tx_hash = signed_settle_tx.hash

        # Let all read RPCs see the settlement receipt and state propagate before
        # analysis. The preceding broadcast helper already confirmed the transaction,
        # so a permanently unhealthy secondary reader may fall back after the timeout.
        settle_receipt = wait_for_transaction_receipt_robust(
            web3,
            settle_tx_hash,
            confirmation_block_count=2,
            extra_sleep=2.0,
            allow_partial_visibility_after_timeout=True,
        )
        if settle_receipt["status"] != 1:
            assert_transaction_success_with_explanation(web3, settle_tx_hash, func=settle_func)

        analysis = analyse_vault_flow_in_settlement(
            vault,
            settle_tx_hash,
        )

        logger.info(
            "Lagoon settled. Settle result is:\n%s",
            pformat(analysis.get_serialiable_diagnostics_data())
        )

        # Post-settlement check: warn if redemptions were pending but not processed
        if analysis.pending_redemptions_shares > 0 and analysis.redeem_events == 0:
            logger.warning(
                "⚠️  REDEMPTIONS WERE NOT PROCESSED ⚠️\n"
                "Pending redemptions remain: %s shares (%s USDC)\n"
                "This typically indicates insufficient liquid USDC in the Safe.\n"
                "Redemption requests will remain pending until the next settlement cycle.",
                analysis.pending_redemptions_shares,
                analysis.pending_redemptions_underlying,
            )

        delta = analysis.get_underlying_diff()
        valuation_after_flows = valuation + float(delta)
        share_count = vault.fetch_total_supply(analysis.block_number)
        pending_deposits, pending_redemptions = self._fetch_lagoon_queue_amounts(
            analysis.block_number
        )
        evt = None
        if analysis.deposit_events or analysis.redeem_events:
            evt = self._create_lagoon_settlement_event(
                event_id=portfolio.next_balance_update_id,
                reserve_position=reserve_position,
                reserve_asset=reserve_asset,
                analysis=analysis,
                old_balance=old_balance,
                origin="executor_broadcast",
            )
            portfolio.next_balance_update_id += 1
            assert evt.other_data is not None
            evt.other_data["valuation"] = valuation
            # Keep the stored key for compatibility; the value includes redemptions too.
            evt.other_data["valuation_with_deposits"] = valuation_after_flows
            evt.other_data["share_count"] = share_count

        # Update reserve position mutable value
        reserve_position.reserve_token_price = 1.0
        reserve_position.last_pricing_at = analysis.timestamp
        reserve_position.last_sync_at = analysis.timestamp
        reserve_position.quantity = analysis.underlying_balance
        if evt is not None:
            reserve_position.add_balance_update_event(evt)
            treasury_sync.balance_update_refs.append(
                BalanceEventRef.from_balance_update_event(evt)
            )
            treasury_sync.balance_update_refs.sort(
                key=lambda item: (
                    item.strategy_cycle_included_at or datetime.datetime.min,
                    item.balance_event_id,
                )
            )

        self._mark_treasury_sync_completed(
            treasury_sync=treasury_sync,
            strategy_cycle_ts=strategy_cycle_ts,
            block_number=analysis.block_number,
            pending_deposits=pending_deposits,
            pending_redemptions=pending_redemptions,
            share_count=share_count,
        )
        treasury_sync.last_lagoon_settlement_block_scanned = max(
            treasury_sync.last_lagoon_settlement_block_scanned or analysis.block_number,
            analysis.block_number,
        )

        logger.info(
            f"Lagoon settlements done, the last block is now {treasury_sync.last_block_scanned:,}\n"
            f"Safe address: {vault.safe_address}, vault address: {vault.vault_address}, silo address: {vault.silo_address}\n"
            f"Settled {delta} USD\n"
            f"NAV before investor flows is {valuation:,.2f} USD, after flows is {valuation_after_flows:,.2f} USD\n"
            f"Pending deposits {pending_deposits} USD\n"
            f"Pending redemptions {pending_redemptions} USD\n"
            f"Share count {share_count} {vault.share_token.symbol}"
        )
        return recovered_events + ([evt] if evt is not None else [])
