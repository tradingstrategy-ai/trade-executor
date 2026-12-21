"""Hypercore native vault support for Lagoon-on-HyperEVM positions.

Provides pair creation and account value function
for Hypercore vault deposits managed through a Lagoon vault on HyperEVM.

Hypercore vault equity is queried via the Hyperliquid info API
(:py:func:`~eth_defi.hyperliquid.api.fetch_user_vault_equity`)
rather than on-chain contracts.

The pair uses ``TradingPairKind.vault`` with
``other_data["vault_protocol"] = "hypercore"`` to distinguish from
ERC-4626 vault positions.

Vault deposits and withdrawals are routed through
:py:class:`~tradeexecutor.ethereum.vault.hypercore_routing.HypercoreVaultRouting`.
"""

import logging
from decimal import Decimal, ROUND_DOWN
import datetime
from typing import Callable, TypedDict

from eth_defi.hyperliquid.api import fetch_user_vault_equity
from eth_defi.hyperliquid.core_writer import CORE_WRITER_ADDRESS
from eth_defi.hyperliquid.session import (
    HYPERLIQUID_API_URL,
    HYPERLIQUID_TESTNET_API_URL,
    create_hyperliquid_session,
)
from eth_defi.hyperliquid.vault import VaultInfo
from eth_typing import HexAddress
from tradingstrategy.chain import ChainId

from tradeexecutor.state.identifier import (
    AssetIdentifier,
    TradingPairIdentifier,
    TradingPairKind,
)

logger = logging.getLogger(__name__)

#: Minimum leader share enforced by HyperCore on follower deposits.
HYPERCORE_MIN_LEADER_SHARE = Decimal("0.05")

#: Fraction of the calculated deposit limit we can use after reserving 5%.
HYPERCORE_DEPOSIT_LIMIT_FRACTION = Decimal("0.95")

#: The vaultDetails adapter can fail on HTTP requests (OSError), malformed
#: decimal balances or out-of-range timestamps before returning VaultInfo.
VAULT_DETAILS_ERRORS = (OSError, ArithmeticError, ValueError, KeyError, TypeError, AttributeError)


def get_hypercore_deposit_limit(
    info: VaultInfo,
    vault_address: str,
    received_at: float,
) -> Decimal | None:
    """Estimate how much a follower can deposit while keeping the leader above 5%.

    Pricing uses the limit to size a buy. Routing repeats the calculation
    with a fresh observation before moving USDC or retrying a funded deposit.
    Both callers apply the existing permission checks first.

    :param info: One vaultDetails response containing the leader fraction and total equity.
    :param vault_address: Expected vault address for this response.
    :param received_at: Wall-clock receipt time in epoch seconds.
    :return: Buffered limit in USDC, or ``None`` when the evidence is unusable.
    """
    try:
        day = info.portfolio.get("day")
        if info.vault_address.lower() != vault_address.lower() or not day or not day.account_value_history:
            return None
        observed_at, equity = day.account_value_history[-1]
        # The pinned adapter parses epoch milliseconds as naive local time.
        # Convert back on the same host to compare against the receipt clock.
        if not -5 <= received_at - observed_at.timestamp() <= 60:
            return None
        fraction = Decimal(str(info.leader_fraction))
        if not equity.is_finite() or equity <= 0 or not fraction.is_finite() or not 0 < fraction <= 1:
            return None
        headroom = max(Decimal(0), equity * (fraction / HYPERCORE_MIN_LEADER_SHARE - 1))
        return (headroom * HYPERCORE_DEPOSIT_LIMIT_FRACTION).quantize(Decimal("0.000001"), rounding=ROUND_DOWN)
    except VAULT_DETAILS_ERRORS:
        return None


class HypercoreVaultOtherData(TypedDict, total=False):
    """Describes Hypercore vault-specific fields stored in
    :py:attr:`TradingPairIdentifier.other_data`.

    These fields are populated from
    :py:class:`~tradingstrategy.vault.VaultMetadata` during
    :py:func:`~tradeexecutor.strategy.dex_data_translation.translate_trading_pair`
    when the pair is a Hypercore vault.  All fields are optional because:

    - Programmatically created pairs
      (:py:func:`create_hypercore_vault_pair`) do not carry VaultMetadata.
    - Older serialised states will not have these keys.
    - Some VaultMetadata fields may themselves be ``None``.

    Datetime fields from VaultMetadata are stored as naive UTC
    ``datetime.datetime`` objects.
    """

    #: Vault protocol slug, e.g. ``"hypercore"``
    vault_protocol: str
    #: Human-readable vault name
    vault_name: str
    #: Feature flags supported by the vault
    vault_features: list
    #: Performance fee as a fraction (e.g. 0.10 = 10%)
    vault_performance_fee: float | None
    #: Management fee as a fraction
    vault_management_fee: float | None

    #: Human-readable reason why deposits are closed, or ``None`` if open
    deposit_closed_reason: str | None
    #: Human-readable reason why redemptions are closed, or ``None`` if open
    redemption_closed_reason: str | None
    #: When deposits next open, or ``None``
    deposit_next_open: datetime.datetime | None
    #: When redemptions next open, or ``None``
    redemption_next_open: datetime.datetime | None

    #: Risk classification (e.g. ``"low"``, ``"medium"``, ``"high"``, ``"blacklisted"``)
    risk_level: str | None
    #: Warning/status flags for the vault
    flags: list | None

    #: Current TVL in USD
    tvl: float | None
    #: Peak TVL ever in USD
    tvl_peak: float | None
    #: Vault age in years
    age_years: float | None
    #: 3-month annualised volatility
    volatility: float | None
    #: 3-month Sharpe ratio
    sharpe: float | None
    #: Maximum drawdown
    max_drawdown: float | None
    #: External link to the vault's official page
    link: str | None
    #: Fee structure classification
    fee_mode: str | None
    #: Most recent share price snapshot from the data pipeline
    last_share_price: float | None

    #: Whether this targets a testnet deployment
    exchange_is_testnet: bool


#: Default Hypercore vault addresses per network (HLP vault).
#:
#: HLP is the Hyperliquid Liquidity Provider vault — the main protocol vault.
#:
#: - Testnet: ``0xa15099a30bbf2e68942d6f4c43d70d04faeab0a0``
#: - Mainnet: ``0xdfc24b077bc1425ad1dea75bcb6f8158e10df303``
HLP_VAULT_ADDRESS: dict[str, HexAddress] = {
    "mainnet": HexAddress("0xdfc24b077bc1425ad1dea75bcb6f8158e10df303"),
    "testnet": HexAddress("0xa15099a30bbf2e68942d6f4c43d70d04faeab0a0"),
}


def create_hypercore_vault_pair(
    quote: AssetIdentifier,
    vault_address: HexAddress | str,
    is_testnet: bool = False,
    internal_id: int = 1,
    performance_fee: float | None = None,
) -> TradingPairIdentifier:
    """Create a TradingPairIdentifier for a Hypercore vault deposit.

    Builds the pair with ``kind=vault`` and
    ``other_data["vault_protocol"] = "hypercore"``.

    The base asset is a synthetic ``HYPERCORE-VAULT`` token whose address
    is the CoreWriter system contract. ``pool_address`` points to the
    actual Hypercore vault address so pair identity, quarantine checks,
    analytics, and links refer to the real vault. ``exchange_address``
    continues to point to CoreWriter because execution is routed through
    the Hypercore writer contract.

    Example::

        from tradeexecutor.ethereum.vault.hypercore_vault import (
            create_hypercore_vault_pair, HLP_VAULT_ADDRESS,
        )

        pair = create_hypercore_vault_pair(
            quote=usdc,
            vault_address=HLP_VAULT_ADDRESS["mainnet"],
        )

    :param quote:
        Reserve / quote asset (e.g. ``USDC``).

    :param vault_address:
        Hypercore native vault address to deposit into.

    :param is_testnet:
        Whether this targets the HyperEVM testnet (chain 998).

    :param internal_id:
        Internal pair ID. Increment if multiple Hypercore vaults in same universe.

    :param performance_fee:
        Vault leader performance fee as a fraction (e.g. ``0.10`` for 10%).
        Stored in ``other_data["vault_performance_fee"]`` so withdrawal
        settlement can size the phase-1 fee tolerance per vault without a live
        API read. The fee differs per vault: user-created leader vaults charge
        ~10%, while protocol vaults (HLP and its sub-vaults) charge ``0.0``.
        Leave ``None`` if unknown; settlement then falls back to a live read and
        finally :py:data:`~tradeexecutor.ethereum.vault.hypercore_routing.HYPERCORE_DEFAULT_PERFORMANCE_FEE`.

    :return:
        Fully configured vault pair for Hypercore vault.
    """
    # Always use the synthetic Hypercore chain ID (9999) for vault pairs,
    # not the HyperEVM chain ID (999) that the quote token lives on.
    # Hypercore vaults are native Hyperliquid constructs, not EVM contracts.
    # is_hyperliquid_vault() relies on chain_id == 9999 for detection.
    hypercore_chain = ChainId.hypercore.value
    base = AssetIdentifier(
        chain_id=hypercore_chain,
        address=CORE_WRITER_ADDRESS,
        token_symbol="HYPERCORE-VAULT",
        decimals=6,
    )

    # Re-home the quote token to the Hypercore chain so the pair's
    # cross-chain assertion passes. The USDC contract address is the same
    # on both HyperEVM (999) and Hypercore (9999).
    if quote.chain_id != hypercore_chain:
        quote = AssetIdentifier(
            chain_id=hypercore_chain,
            address=quote.address,
            token_symbol=quote.token_symbol,
            decimals=quote.decimals,
        )

    vault_addr = vault_address.lower() if isinstance(vault_address, str) else vault_address

    return TradingPairIdentifier(
        base=base,
        quote=quote,
        pool_address=vault_addr,
        exchange_address=CORE_WRITER_ADDRESS,
        internal_id=internal_id,
        internal_exchange_id=internal_id,
        fee=0.0,
        kind=TradingPairKind.vault,
        exchange_name="Hypercore",
        other_data={
            "vault_protocol": "hypercore",
            "exchange_is_testnet": is_testnet,
            "vault_performance_fee": performance_fee,
        },
    )


def create_hypercore_vault_value_func(
    execution_model=None,
    *,
    session=None,
    safe_address: str | None = None,
    is_testnet: bool = False,
    bypass_cache: bool = False,
) -> Callable[[TradingPairIdentifier], Decimal]:
    """Create Hypercore vault account value function.

    The returned function queries the Hyperliquid info API for the
    user's vault equity position using
    :py:func:`~eth_defi.hyperliquid.api.fetch_user_vault_equity`,
    returning the USDC equity for the specific vault address stored
    in ``pair.pool_address``.

    Can be called with either an *execution_model* (used by the runner)
    or explicit *session* + *safe_address* (used by CLI commands).

    :param execution_model:
        The execution model (e.g. ``LagoonExecution``) that provides
        Web3 and the transaction builder with the Safe address.

    :param session:
        Explicit Hyperliquid API session.

    :param safe_address:
        Explicit Safe address (used when no execution model available).

    :param is_testnet:
        Whether to use testnet API URL (only used when creating session lazily).

    :param bypass_cache:
        Force fresh Hyperliquid equity lookups instead of the default session cache.
        Used in live trading so that rebalance calculations see up-to-date vault equity.

    :return:
        Function that takes a TradingPairIdentifier and returns
        vault equity in USD.
    """
    if execution_model is None:
        assert session is not None and safe_address is not None, \
            "Either execution_model or both session and safe_address must be provided"
        _session = session
        _safe_address = safe_address
    else:
        _session = None
        _safe_address = None

    def get_hypercore_vault_value(pair: TradingPairIdentifier) -> Decimal:
        """Get Hypercore vault equity for the given pair.

        Uses the Hyperliquid ``userVaultEquities`` info endpoint under the hood.
        This endpoint only returns vaults where the user has **positive equity**;
        vaults where the user's equity has been drawn down to zero (e.g. from
        trading losses distributed to followers) are omitted from the response
        entirely, causing :py:func:`~eth_defi.hyperliquid.api.fetch_user_vault_equity`
        to return ``None``.

        :param pair:
            Vault trading pair with Hypercore metadata in other_data.

        :return:
            Vault equity in USD, or ``Decimal(0)`` if the user has no position
            or zero equity in the vault (the API omits zero-equity entries).
        """
        assert pair.is_hyperliquid_vault(), f"Not a Hypercore vault pair: {pair}"

        vault_address = pair.pool_address
        assert vault_address, f"No pool_address set for Hypercore vault pair: {pair}"

        if _session is not None:
            session = _session
            safe_address = _safe_address
        else:
            safe_address = execution_model.tx_builder.get_token_delivery_address()
            api_url = HYPERLIQUID_TESTNET_API_URL if is_testnet else HYPERLIQUID_API_URL
            session = create_hyperliquid_session(api_url=api_url)

        try:
            eq = fetch_user_vault_equity(
                session,
                user=safe_address,
                vault_address=vault_address,
                bypass_cache=bypass_cache,
            )

            if eq is not None:
                logger.debug(
                    "Hypercore vault %s equity for %s: $%s",
                    vault_address, safe_address, eq.equity,
                )
                return eq.equity

            # userVaultEquities omits vaults where the user's equity is zero,
            # so None means either:
            # 1. The deposit was fully lost to vault trading losses.
            # 2. An untracked withdrawal zeroed the on-chain equity (the
            #    executor failed to confirm a 3-phase withdrawal, repair
            #    zeroed the trade, but the withdrawal completed on HL).
            # 3. The user never deposited into this vault.
            # Return 0 so the valuator prices the position at $0.
            logger.debug(
                "No Hypercore vault position found for %s in vault %s "
                "(user equity is zero or no deposit exists)",
                safe_address, vault_address,
            )
            return Decimal(0)

        except Exception as e:
            logger.error(
                "Failed to get Hypercore vault value for %s (vault %s): %s",
                safe_address, vault_address, e,
            )
            raise

    return get_hypercore_vault_value


def create_hypercore_vault_lockup_func(
    execution_model=None,
    *,
    session=None,
    safe_address: str | None = None,
    is_testnet: bool = False,
    bypass_cache: bool = False,
) -> Callable[[TradingPairIdentifier], datetime.datetime | None]:
    """Create a function that returns the vault lockup expiry as a UTC timestamp.

    The UI can compute remaining hours client-side from this stable timestamp,
    rather than relying on a decaying "hours remaining" value.

    Uses the cached :py:func:`~eth_defi.hyperliquid.api.fetch_user_vault_equity`
    so no extra API calls are made when used alongside
    :py:func:`create_hypercore_vault_value_func`.

    :param execution_model:
        The execution model that provides the Safe address.

    :param session:
        Explicit Hyperliquid API session.

    :param safe_address:
        Explicit Safe address (used when no execution model available).

    :param is_testnet:
        Whether to use testnet API URL.

    :param bypass_cache:
        If ``True``, skip the cache and always fetch fresh data from the API.

    :return:
        Function that takes a TradingPairIdentifier and returns
        the naive UTC datetime when the lockup expires, or ``None``
        if no position found.
    """
    if execution_model is None:
        assert session is not None and safe_address is not None, \
            "Either execution_model or both session and safe_address must be provided"
        _session = session
        _safe_address = safe_address
    else:
        _session = None
        _safe_address = None

    def get_hypercore_vault_lockup_expires_at(pair: TradingPairIdentifier) -> datetime.datetime | None:
        """Get the UTC timestamp when the vault lockup expires.

        :return:
            Naive UTC datetime of lockup expiry, or ``None`` if no position.
        """
        vault_address = pair.pool_address
        assert vault_address, f"No pool_address set for Hypercore vault pair: {pair}"

        if _session is not None:
            session = _session
            safe_address = _safe_address
        else:
            safe_address = execution_model.tx_builder.get_token_delivery_address()
            api_url = HYPERLIQUID_TESTNET_API_URL if is_testnet else HYPERLIQUID_API_URL
            session = create_hyperliquid_session(api_url=api_url)

        eq = fetch_user_vault_equity(
            session,
            user=safe_address,
            vault_address=vault_address,
            bypass_cache=bypass_cache,
        )

        if eq is None:
            return None

        logger.debug(
            "Hypercore vault %s lockup for %s expires at %s",
            vault_address, safe_address, eq.locked_until,
        )
        return eq.locked_until

    return get_hypercore_vault_lockup_expires_at
