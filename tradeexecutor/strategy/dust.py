"""Dust amounts and epsilon rounding.

Because of very small and very accurate token units,
a lot of trades may end up having rounding artifacts.
We need to deal with these rounding artifacts by checking for "dust".

"""
from decimal import Decimal, ROUND_CEILING

from eth_defi.hyperliquid.core_writer import MINIMUM_VAULT_DEPOSIT

from tradeexecutor.state.identifier import TradingPairIdentifier, AssetIdentifier
from tradeexecutor.state.types import Percent, USDollarPrice
from tradeexecutor.utils.accuracy import COLLATERAL_EPSILON

#: The absolute number of tokens we consider the value to be zero
#:
#:
#: Because of funny %s of values divided near zero,
#: we cannot use relative comparison near zero values.
#:
#:
DEFAULT_DUST_EPSILON = Decimal(10 ** -10)


#: The default % we allow the balance to drift before we consider it a mismatch.
#:
#: Set to 5 BPS
#:
DEFAULT_RELATIVE_EPSILON = 5 * 10 ** -4


#: When to close 1delta positions
ONE_DELTA_CLOSE_EPSILON = 1 * 10**-4


#: If position value is less than 10c consider it to be zero
DEFAULT_USD_LOW_VALUE_THRESHOLD = 0.10

#: Set by maxRedeem() issue on Spark USDC on Morpho
DEFAULT_VAULT_EPSILON = Decimal(10 ** -6)

#: Hypercore vault withdrawal leaves dust due to the safety margin subtracted
#: from live equity.
#:
#: Incident reference:
#:
#: - HyperAI trade #326, Super Moon, on 2026-04-15 withdrew successfully.
#: - Routing used the live full-close safety-margin floor of 1.5 USDC.
#: - The position then remained open with 1.500000 quantity because this close
#:   epsilon was still 0.20 USDC from an older safety-margin setting.
#:
#: Keep this above the fixed 1.50 USDC withdrawal-margin floor so
#: can_be_closed() recognises small intentional residuals as dust and the
#: runner can auto-close them before account checks. Percentage-derived
#: headroom above this threshold is handled by verified full-close settlement,
#: not by widening this bookkeeping-only dust threshold.
#:
#: .. warning::
#:
#:     This threshold is denominated in **US dollars**, not in vault share units.
#:     Callers comparing it against a position quantity must convert it first with
#:     :py:func:`convert_usd_close_epsilon_to_quantity`. For vaults whose share price is
#:     near 1 USD the two happen to coincide, which is why the distinction went unnoticed;
#:     for a share priced at 12.78 USD, treating "2.00" as share units makes the dust
#:     threshold 25.56 USD instead of 2.00 USD.
HYPERLIQUID_VAULT_CLOSE_EPSILON = Decimal("2.00")

#: Minimum NAV-drift headroom left when withdrawing from a HyperCore vault.
HYPERCORE_WITHDRAWAL_SAFETY_MARGIN_FLOOR = Decimal("1.50")

#: Smallest vault equity a normal full close deliberately leaves behind.
#:
#: HyperCore rejected two Tortoise Fund withdrawals on 2026-10-26 and
#: 2026-10-28 with ``Vault deposits must be at least $5.`` Both would have
#: left only the 1.50 USDC safety margin in the vault, so the withdrawal
#: action appears to apply the minimum deposit to the equity that stays
#: behind. Leave that minimum plus the NAV-drift floor, so a small downward
#: move before HyperCore processes the queued action cannot take the remainder
#: under the minimum.
HYPERCORE_FULL_CLOSE_MIN_REMAINDER_USD = Decimal(MINIMUM_VAULT_DEPOSIT).scaleb(-6) + HYPERCORE_WITHDRAWAL_SAFETY_MARGIN_FLOOR

#: Maximum verified HyperCore equity we deliberately leave on-chain after a
#: withdrawal close. This is larger than the transaction dust threshold above:
#: positions in the interval are locally closed only after routing records a
#: verified accepted residual. It must exceed the deliberate remainder, with
#: room for an upward NAV move, or a verified close would retry forever
#: against a remainder it can never withdraw.
HYPERCORE_ACCEPTED_RESIDUAL_USD = HYPERCORE_FULL_CLOSE_MIN_REMAINDER_USD + HYPERCORE_WITHDRAWAL_SAFETY_MARGIN_FLOOR

#: Persisted status values for a HyperCore close residual observation.
HYPERCORE_CLOSE_RESIDUAL_STATUS_PENDING_RETRY = "pending_retry"
HYPERCORE_CLOSE_RESIDUAL_STATUS_ACCEPTED = "accepted"

#: A HyperCore small-position cleanup residual above this amount can still
#: produce verifiable movement through every withdrawal phase.
HYPERCORE_SMALL_POSITION_CLEANUP_CLOSE_EPSILON = Decimal("0.30")

#: Position marker that keeps a verifiable cleanup residual open despite the
#: normal 2 USDC HyperCore close epsilon.
HYPERCORE_SMALL_POSITION_CLEANUP_PENDING_REDEEM = (
    "hypercore_small_position_cleanup_pending_redeem"
)

assert HYPERLIQUID_VAULT_CLOSE_EPSILON < HYPERCORE_FULL_CLOSE_MIN_REMAINDER_USD < HYPERCORE_ACCEPTED_RESIDUAL_USD

#: Relative NAV-drift headroom left when withdrawing from a HyperCore vault.
#:
#: HyperCore processes ``vaultTransfer`` asynchronously after the equity read,
#: so larger withdrawals need more headroom than the fixed floor provides.
HYPERCORE_WITHDRAWAL_SAFETY_MARGIN_PCT = Decimal("0.005")

#: HyperCore USDC precision used when rounding a safety margin upwards.
HYPERCORE_USDC_QUANTUM = Decimal("0.000001")


def get_hypercore_withdrawal_safety_margin(amount: Decimal) -> Decimal:
    """Calculate HyperCore withdrawal headroom as ``max(0.5% × amount, 1.50 USDC)``.

    The relative term was introduced after the 2026-08-22 Hyper AI incident.
    Rebalance trade #1605 planned a 6,389.537474 USDC pmalt redemption using a
    live ``max_withdrawable`` snapshot. Roughly 15 seconds later, immediately
    before transaction construction, HyperCore reported only 6,387.042495
    USDC withdrawable. The 2.494979 USDC movement exceeded the old fixed 1.50
    USDC tolerance, so preflight aborted before broadcasting anything.

    The 1.50 USDC floor is retained from earlier 2026-04-15 Hyper AI
    incidents: trade #336 established that a tiny fixed preflight tolerance
    was insufficient, while trade #326 showed that the intentional residual
    must remain within the default close epsilon for small withdrawals.

    Because the seven-trade rebalance had already been persisted, trade #1605
    remained started without transactions and trades #1599–#1604 remained
    planned. On the next start, the planned-only Octavious opening trade #1602
    had zero executed quantity. Automatic dust cleanup mistook that unfinished
    position for a redeemed residual and crashed while asserting that its
    opening trade had succeeded. Dust cleanup now independently guards against
    unfinished positions; this margin prevents the original stale-cap failure.

    A fixed margin does not scale with a vault position: 1.50 USDC is generous
    for a small withdrawal but only 0.023% of the failed pmalt request. The
    0.5% term gives larger, actively traded vaults proportionate protection
    against fees, PnL and mark-to-market changes between the API read and
    asynchronous ``vaultTransfer`` processing. The fixed floor retains the
    proven minimum protection for withdrawals below 300 USDC, where 0.5%
    would otherwise be less than 1.50 USDC.

    The result is rounded upwards to the next raw USDC unit. Rounding down
    would make the actual headroom smaller than the configured equation and
    could reintroduce a one-unit over-withdrawal no-op at the boundary.

    :param amount:
        Withdrawal amount or live withdrawable cap in human-readable USDC.
    :return:
        Safety margin in human-readable USDC with six-decimal precision.
    """
    assert isinstance(amount, Decimal), (
        f"HyperCore withdrawal amount must be Decimal, got {type(amount)}"
    )
    assert amount >= 0, f"HyperCore withdrawal amount cannot be negative: {amount}"

    # Relative side of the equation: the failed pmalt withdrawal would reserve
    # 31.947688 USDC instead of the old, insufficient 1.50 USDC fixed amount.
    relative_margin = amount * HYPERCORE_WITHDRAWAL_SAFETY_MARGIN_PCT

    # Fixed-floor side of the equation: for amounts below 300 USDC, 0.5% is
    # smaller than 1.50 USDC, so retain the safety level proven by earlier
    # small-withdrawal incidents.
    safety_margin = max(
        relative_margin,
        HYPERCORE_WITHDRAWAL_SAFETY_MARGIN_FLOOR,
    )

    # HyperCore USDC has six decimals. Always round the chosen margin upwards
    # so integer conversion cannot weaken the threshold by one raw unit.
    return safety_margin.quantize(HYPERCORE_USDC_QUANTUM, rounding=ROUND_CEILING)


def get_hypercore_full_close_remainder(equity: Decimal) -> Decimal:
    """Calculate the equity a normal HyperCore full close leaves in the vault.

    Routing sizes the withdrawal with this, and the CCTP planner subtracts the
    same amount when it forecasts the sale's payout.

    :param equity:
        Live withdrawable equity, or its planned value, in USDC.
    :return:
        ``max(0.5% × equity, 1.50, 6.50)`` USDC, which can exceed a small equity.
    """
    return max(get_hypercore_withdrawal_safety_margin(equity), HYPERCORE_FULL_CLOSE_MIN_REMAINDER_USD)


#: Hypercore vault equities fluctuate every block due to active trading
#: inside the vault, and live cycles can spend a long time in sequential
#: settlement before the final accounting read happens.
#:
#: This is problematic because even small absolute NAV moves on tiny vault
#: positions can become multi-percent relative drift by the time we compare the
#: fresh API equity against our state mark. We now refresh Hypercore marks right
#: before post-trade checks, but still keep a wider 2% tolerance here because
#: the live API and the state read are not truly atomic.
#:
#: This must stay a compromise, not the main fix: widening the tolerance too
#: much would hide genuine settlement failures and stale-state bugs.
HYPERLIQUID_VAULT_RELATIVE_EPSILON = 0.02


def get_dust_epsilon_for_pair(pair: TradingPairIdentifier) -> Decimal:
    """Get the dust threshold for a trading pair.

    See also :py:func:`get_close_epsilon_for_pair`.

    :param pair:
        Trading pair identifier.

    :return:
        Maximum amount of units we consider "zero".

    """

    if pair.is_cctp_bridge():
        return DEFAULT_DUST_EPSILON
    elif pair.is_vault():
        return DEFAULT_VAULT_EPSILON

    return get_dust_epsilon_for_asset(pair.base)


def convert_usd_close_epsilon_to_quantity(
    epsilon_usd: Decimal,
    price: USDollarPrice | None,
) -> Decimal:
    """Convert a USD-denominated close epsilon into base token units.

    :py:meth:`TradingPosition.can_be_closed` compares the close epsilon against a position
    *quantity*, so a USD threshold has to be divided by the share price first. Skipping the
    conversion silently scales the threshold by the share price: at a 12.78 USD share price
    a 750 USD threshold becomes 750 *shares* worth 9,585 USD, and any position below that
    is written off as dust the moment it is opened.

    :param epsilon_usd:
        Dust threshold in US dollars.

    :param price:
        Current mark price of one base token, in US dollars.

    :return:
        Dust threshold in base token units.

        When the price is unknown or non-positive the conversion is impossible, and this
        falls back to :py:data:`DEFAULT_VAULT_EPSILON` rather than to the unconverted USD
        figure. Leaving a dust position open is recoverable on a later cycle; closing a
        funded position is not.
    """
    if not price or price <= 0:
        return DEFAULT_VAULT_EPSILON
    return epsilon_usd / Decimal(str(price))


def get_close_epsilon_for_pair(
    pair: TradingPairIdentifier,
    hyperliquid_vault_close_epsilon: Decimal | None = None,
) -> Decimal:
    """Get the close threshold for a trading pair.

    - Currently same as dust epsilon

    See also :py:func:`get_dust_epsilon_for_pair`.

    :param pair:
        Trading pair identifier.

    :return:
        Maximum amount of units we consider "zero".

    """

    # Credit positions we have larger tolerance
    # │ 10 │          │ aBasUSDC-USDC │ 2025-03-18 12:00 │          │ -0.0012        │ Initial supply
    # Relea                      │            │          │                  │
    # │ 10 │ T, B     │ ‎ ‎ ‎ ‎ ‎ ┗        │ 2025-03-18 12:00 │          │ 20,282.0378    │ Initial supply       │ 40         │ 1.000000 │ 2025-03-18 12:09 │
    # │ 10 │ T, S     │ ‎ ‎ ‎ ‎ ‎ ┗        │ 2025-03-18 16:00 │          │ -20,282.3650   │ Releasing all funds  │ 42         │ 1.000000 │ 2025-03-18 16:09 │
    # │ 11 │          │ aBasUSDC-USDC │ 2025-03-18 16:00 │          │ 20,172.9335    │ Redepositing remaini │            │          │                  │
    # │ 11 │ T, B     │ ‎ ‎ ‎ ‎ ‎ ┗        │ 2025-03-18 16:00 │          │ 20,172.9335    │ Redepositing remaini │ 43         │ 1.000000 │ 2025-03-18 16:09 │
    # ╰────┴──────────┴───────────────┴──────────────────┴──────────┴────────────────┴──────────────────────┴────────────┴──────────┴──────────────────╯
    #
    # Frozen positions
    if pair.is_credit_supply():
        return COLLATERAL_EPSILON
    elif pair.is_hyperliquid_vault():
        return hyperliquid_vault_close_epsilon or HYPERLIQUID_VAULT_CLOSE_EPSILON
    elif pair.is_vault():
        return DEFAULT_VAULT_EPSILON

    return get_dust_epsilon_for_asset(pair.base)


def get_dust_epsilon_for_asset(asset: AssetIdentifier) -> Decimal:
    """Get the dust threshold for a trading pair.

    :param pair:
        Trading pair identifier.

    :return:
        Maximum amount of units we consider "zero".

    """

    # Hardcoded rules for now.
    # Some practical problems we have run across in backtesting.
    # We have wrapped and non-wrapped token symbols as we are backtesting both on DEX and CEX data
    if asset.token_symbol in ("WBTC", "BTC"):
        return Decimal(10 ** -7)
    elif asset.token_symbol in ("ETH", "WETH"):
        return Decimal(10 ** -7)
    elif asset.token_symbol in ("USDC", "USDC.e"):
        return Decimal(0.1)
    elif asset.token_symbol in ("aPolUSDC", "aEthUSDC"):
        return Decimal(0.1)
    elif "variableDebt" in asset.token_symbol:
        # 1delta closing epsilon higher than default
        return ONE_DELTA_CLOSE_EPSILON
    else:
        return DEFAULT_DUST_EPSILON


def get_relative_epsilon_for_asset(asset: AssetIdentifier) -> Percent:
    """Get the relative threshold for a trading pair.

    :param pair:
        Trading pair identifier.

    :return:
        Maximum amount of units we consider "zero".

    """
    if asset.token_symbol in ("aPolUSDC", "USDC"):
        # Temp allow 0.5% tolerance
        return 0.005
    
    # 5 BPS
    return DEFAULT_RELATIVE_EPSILON


def get_relative_epsilon_for_pair(pair: TradingPairIdentifier) -> Percent:
    if pair.is_hyperliquid_vault():
        return HYPERLIQUID_VAULT_RELATIVE_EPSILON
    return get_relative_epsilon_for_asset(pair.base)
