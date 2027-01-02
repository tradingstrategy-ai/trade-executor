"""Valuation and pricing models for Hypercore native vault positions.

Hypercore vault equity is queried via the Hyperliquid info API,
not from on-chain contracts.

Position model:

- **quantity** tracks cumulative USDC deposited minus withdrawn.
- **price** = equity / quantity (the return multiplier per deposited USDC).
- **value** = quantity × price = equity (by construction).

Trade pricing is always 1:1 USDC — equity growth is captured solely
by the valuation model, not the pricing model.

In simulate mode (Anvil forks), the Hyperliquid API has no data for the
forked Safe address, so the API is skipped and a 1:1 USDC price is assumed.
"""

import datetime
import logging
import time
from decimal import Decimal, ROUND_DOWN
from typing import TYPE_CHECKING, Callable

import pandas as pd

if TYPE_CHECKING:
    from tradingstrategy.candle import GroupedCandleUniverse
from eth_defi.compat import native_datetime_utc_now
from eth_defi.hyperliquid.api import fetch_user_vault_equity
from eth_defi.hyperliquid.core_writer import MINIMUM_VAULT_DEPOSIT
from eth_defi.hyperliquid.session import (
    HYPERLIQUID_API_URL,
    HYPERLIQUID_TESTNET_API_URL,
    HyperliquidSession,
    create_hyperliquid_session,
)
from eth_defi.hyperliquid.vault import HyperliquidVault, VaultInfo, classify_hyperliquid_vault_deposit

from tradeexecutor.ethereum.vault.hypercore_routing import raw_to_usdc
from tradeexecutor.ethereum.vault.hypercore_vault import VAULT_DETAILS_ERRORS, get_hypercore_deposit_limit
from tradeexecutor.state.identifier import TradingPairIdentifier
from tradeexecutor.state.position import TradingPosition
from tradeexecutor.state.valuation import ValuationUpdate
from tradeexecutor.strategy.dust import HYPERCORE_USDC_QUANTUM
from tradeexecutor.strategy.pricing_model import PricingModel
from tradeexecutor.strategy.redemption import (
    DepositBlockReason,
    DepositCheckResult,
    DepositCheckStage,
    RedemptionApiSnapshot,
    RedemptionBlockReason,
    RedemptionCheckResult,
    RedemptionCheckStage,
    VaultInfoSnapshot,
    VaultMetadataSnapshot,
    VaultTradeMinimumCheckResult,
    VaultTradeMinimumReason,
    VaultUserEquitySnapshot,
    parse_recorded_lockup_expires_at,
)
from tradeexecutor.strategy.trade_pricing import TradePricing
from tradeexecutor.strategy.vault_closure import get_manual_deposit_closure
from tradeexecutor.strategy.valuation import ValuationModel
from tradeexecutor.testing.hypercore_replay import (
    HypercoreReplaySnapshot,
    HypercoreVaultMarketDataSource,
)

logger = logging.getLogger(__name__)


class HypercoreVaultPricing(PricingModel):
    """Pricing model for Hypercore vault deposit/withdrawal trades.

    .. warning::

        This pricing model contains several deliberate hacks because
        Hyperliquid has no on-chain concept of vault share price, unlike
        ERC-4626 vaults where share price is computable from on-chain
        contract state.

    Design compromises and hacks
    ----------------------------

    **1:1 USDC execution pricing (hack)**

    :meth:`get_buy_price` and :meth:`get_sell_price` always return 1.0 USDC
    per unit. This is because Hypercore vault deposits and withdrawals
    exchange USDC at face value — there is no slippage or price impact on
    the deposit/withdrawal itself. Equity growth (profit/loss from the
    vault's trading activity) is tracked entirely by the valuation model
    (:class:`HypercoreVaultValuator`), not by trade pricing. This means
    the pricing model deliberately lies about the asset's market value to
    make the deposit/withdrawal accounting work correctly.

    **Approximate share prices from data pipeline (hack)**

    :meth:`get_mid_price` returns an *approximate* share price read from
    the Trading Strategy data pipeline's cleaned vault price bundle
    (``~/.tradingstrategy/vaults/cleaned-vault-prices-1h.parquet``).
    These are **not** real-time on-chain prices — they are periodic
    snapshots collected by the data pipeline and may lag by hours or
    days depending on the refresh frequency. They are suitable for
    display purposes (TUI, dashboards) but must not be used for trade
    execution decisions. When no candle data is available, falls back
    to 1.0.

    **Post-deposit valuation via Hypercore API**

    After a deposit, the position's actual value is determined by
    querying the Hyperliquid info API through :class:`HypercoreVaultValuator`,
    which computes ``price = equity / quantity``. This is the only
    source of truth for position value in live trading.

    :param value_func:
        Callable that fetches current vault equity for a pair via
        the Hyperliquid API. Used in live trading only.

    :param safe_address_resolver:
        Resolves the Safe address that holds vault deposits for a pair.

    :param session_factory:
        Creates Hyperliquid API sessions for vault info queries.

    :param simulate:
        When ``True``, skip the Hyperliquid API and use 1.0 USDC per unit.
        Used in Anvil fork mode where the API has no data for the forked Safe.

    :param market_data_source:
        Replay data source for backtesting and tests. Provides vault
        snapshots (TVL, gating flags, equity) without API calls.

    :param candle_universe:
        Historical vault share prices from the Trading Strategy data
        pipeline, used by :meth:`get_mid_price` for display purposes
        only (TUI pair tables, dashboards). These are approximations
        derived from periodic vault snapshots — not live prices.
        The data may lag by hours or days. When ``None``,
        :meth:`get_mid_price` falls back to 1.0.
    """

    def __init__(
        self,
        value_func: Callable[[TradingPairIdentifier], Decimal] | None,
        safe_address_resolver: Callable[[TradingPairIdentifier], str | None] | None = None,
        session_factory: Callable[[TradingPairIdentifier], HyperliquidSession] | None = None,
        simulate: bool = False,
        market_data_source: HypercoreVaultMarketDataSource | None = None,
        candle_universe: "GroupedCandleUniverse | None" = None,
    ):
        self.value_func = value_func
        self.safe_address_resolver = safe_address_resolver
        self.session_factory = session_factory
        self.simulate = simulate
        self.market_data_source = market_data_source
        self.candle_universe = candle_universe
        self._session_cache: dict[str, HyperliquidSession] = {}

    def _make_pricing(self, pair: TradingPairIdentifier, token_in: Decimal | None = None, token_out: Decimal | None = None) -> TradePricing:
        """Build a :class:`TradePricing` for vault deposits/withdrawals.

        Vault deposits and withdrawals are 1:1 USDC, so the trade price
        is always 1.0.  The vault equity growth is reflected in the
        valuation model (per-unit price = equity / quantity), not here.
        """
        price = 1.0
        return TradePricing(
            price=price,
            mid_price=price,
            lp_fee=[0.0],
            pair_fee=[0.0],
            side=False,
            path=[pair],
            read_at=native_datetime_utc_now(),
            block_number=None,
            token_in=token_in,
            token_out=token_out,
        )

    def get_sell_price(self, ts, pair, quantity) -> TradePricing:
        return self._make_pricing(pair, token_in=quantity)

    def get_buy_price(self, ts, pair, reserve) -> TradePricing:
        return self._make_pricing(pair, token_in=reserve)

    def _get_share_price_from_candles(self, ts: datetime.datetime, pair: TradingPairIdentifier) -> float | None:
        """Look up the vault share price from candle data at a given timestamp.

        Returns the approximate share price from the Trading Strategy
        data pipeline, or ``None`` if no candle data is available.
        These are periodic snapshots, not real-time prices.

        Logs a warning when the nearest available candle is more than 24
        hours old, indicating that the vault price pipeline data may be
        stale.

        :param ts:
            Timestamp to look up the price at. Uses a 7-day tolerance
            to find the nearest candle.
        """
        if self.candle_universe is None:
            return None
        try:
            # Always use naive UTC timestamps
            when = pd.Timestamp(ts)
            if when.tzinfo is not None:
                when = when.tz_localize(None)
            price, delay = self.candle_universe.get_price_with_tolerance(
                pair.internal_id,
                when=when,
                tolerance=pd.Timedelta("7D"),
            )
            if delay is not None and delay > pd.Timedelta(hours=24):
                logger.warning(
                    "Vault share price candle is stale: pair=%s, requested=%s, delay=%s, price=%.6f",
                    pair.get_ticker(),
                    when,
                    delay,
                    price,
                )
            return float(price)
        except Exception:
            return None

    def get_mid_price(self, ts, pair) -> float:
        # Return approximate share price from candle data if available.
        # This is a data-pipeline approximation, not a live price.
        # Falls back to 1.0 (the deposit/withdrawal face value).
        candle_price = self._get_share_price_from_candles(ts, pair)
        if candle_price is not None:
            return candle_price
        return 1.0

    def get_pair_fee(self, ts, pair):
        return 0.0

    def get_pair_for_id(self, internal_id):
        raise NotImplementedError("Hypercore vault pricing does not support pair lookup by ID")

    def _get_safe_address(self, pair: TradingPairIdentifier) -> str | None:
        if self.safe_address_resolver is None:
            return None
        return self.safe_address_resolver(pair)

    def _get_session(self, pair: TradingPairIdentifier) -> HyperliquidSession:
        if self.session_factory is not None:
            return self.session_factory(pair)

        api_url = HYPERLIQUID_TESTNET_API_URL if pair.other_data.get("exchange_is_testnet", False) else HYPERLIQUID_API_URL
        session = self._session_cache.get(api_url)
        if session is None:
            session = create_hyperliquid_session(api_url=api_url)
            self._session_cache[api_url] = session
        return session

    def _get_vault_info(self, pair: TradingPairIdentifier, user: str | None = None) -> VaultInfo:
        vault_address = pair.pool_address
        assert vault_address, f"No pool_address set for Hypercore vault pair: {pair}"
        session = self._get_session(pair)
        vault = HyperliquidVault(session=session, vault_address=vault_address)
        if user is not None:
            return vault.fetch_info(user=user)
        return vault.fetch_metadata()

    def _get_market_snapshot(
        self,
        ts: datetime.datetime | None,
        pair: TradingPairIdentifier,
        *,
        net_deposited_usdc: Decimal | None = None,
        current_equity_usd: Decimal | None = None,
    ) -> HypercoreReplaySnapshot:
        assert self.market_data_source is not None
        safe_address = self._get_safe_address(pair)
        return self.market_data_source.get_snapshot(
            ts or native_datetime_utc_now(),
            pair,
            safe_address=safe_address,
            net_deposited_usdc=net_deposited_usdc,
            current_equity_usd=current_equity_usd,
        )

    def get_usd_tvl(
        self,
        timestamp: datetime.datetime | None,
        pair: TradingPairIdentifier,
    ) -> float:
        if self.market_data_source is not None:
            snapshot = self._get_market_snapshot(timestamp, pair)
            return float(snapshot.tvl_usd)

        # Live trading: fetch TVL from the Hyperliquid vaultDetails API.
        # TVL is the sum of all followers' equity in the vault.
        info = self._get_vault_info(pair)
        return float(sum(f.vault_equity for f in info.followers))

    def get_max_deposit(
        self,
        ts: datetime.datetime | None,
        pair: TradingPairIdentifier,
    ) -> Decimal | None:
        """Return the amount limit reported by :meth:`check_deposit`.

        Strategies use this for sizing, but must also check deposit permission.
        Unknown permission has no known amount limit and therefore returns
        ``None`` even though :meth:`check_deposit` blocks the buy.

        :param ts: Logical strategy timestamp.
        :param pair: HyperCore vault pair.
        :return:
            The buffered live limit when observed, zero for confirmed closure
            or low share, and ``None`` when no limit is known.
        """
        result = self.check_deposit(ts, pair)
        return Decimal(str(result.max_deposit)) if result.max_deposit is not None else None

    def check_vault_trade_minimum(
        self,
        pair: TradingPairIdentifier,
        amount: Decimal,
        *,
        is_buy: bool,
    ) -> VaultTradeMinimumCheckResult | None:
        """Check the encoder minimum during live buy sizing and preflight."""
        if not is_buy or self.simulate or self.market_data_source is not None:
            return None
        # A synthetic quote can have 18 decimals. The encoder always uses USDC.
        minimum = raw_to_usdc(MINIMUM_VAULT_DEPOSIT)
        if amount < minimum:
            return VaultTradeMinimumCheckResult(
                VaultTradeMinimumReason.below_minimum,
                f"HyperCore deposit {amount} USDC is below the {minimum} USDC minimum",
            )
        return None

    def _build_metadata_snapshot(
        self,
        pair: TradingPairIdentifier,
        position: TradingPosition | None = None,
    ) -> VaultMetadataSnapshot:
        """Capture the pair and position metadata used for diagnostics."""
        pair_other_data = pair.other_data or {}
        position_lockup_expires_at = None
        if position is not None:
            position_lockup_expires_at = parse_recorded_lockup_expires_at(
                position.other_data.get("vault_lockup_expires_at"),
            )

        return VaultMetadataSnapshot(
            vault_protocol=pair_other_data.get("vault_protocol"),
            vault_name=pair_other_data.get("vault_name"),
            deposit_closed_reason=pair_other_data.get("deposit_closed_reason"),
            redemption_closed_reason=pair_other_data.get("redemption_closed_reason"),
            redemption_next_open=pair_other_data.get("redemption_next_open"),
            exchange_is_testnet=pair_other_data.get("exchange_is_testnet"),
            position_recorded_lockup_expires_at=position_lockup_expires_at,
        )

    @staticmethod
    def _build_vault_info_snapshot(info: VaultInfo, user: str | None = None) -> VaultInfoSnapshot:
        """Capture the decision-relevant subset of ``vaultDetails``.

        :param info:
            Parsed reply.
        :param user:
            Safe whose own balance is picked from the follower list. Pass the
            address the reply was requested for: the list normally stops at 100
            entries and can otherwise leave the Safe out. Deposit checks do not
            concern an account and omit this.

        In observed replies the withdrawable amount has six decimals and the
        balance has more. Round the balance down here, while it is still an
        exact ``Decimal``, so that the two amounts can be compared directly.
        """
        follower_equity = None
        if user is not None:
            follower_equity = next(
                (f.vault_equity for f in info.followers if f.user.lower() == user.lower()),
                None,
            )
        return VaultInfoSnapshot(
            name=info.name,
            vault_address=info.vault_address,
            max_withdrawable=float(info.max_withdrawable) if info.max_withdrawable is not None else None,
            max_distributable=float(info.max_distributable) if info.max_distributable is not None else None,
            is_closed=info.is_closed,
            allow_deposits=info.allow_deposits,
            relationship_type=info.relationship_type,
            leader_fraction=float(info.leader_fraction) if info.leader_fraction is not None else None,
            follower_count=len(info.followers),
            follower_equity=float(follower_equity.quantize(HYPERCORE_USDC_QUANTUM, rounding=ROUND_DOWN)) if follower_equity is not None else None,
            parent=info.parent,
        )

    @staticmethod
    def _build_user_equity_snapshot(eq) -> VaultUserEquitySnapshot:
        """Capture the decision-relevant subset of ``fetch_user_vault_equity()``."""
        return VaultUserEquitySnapshot(
            vault_address=eq.vault_address,
            equity=float(eq.equity) if eq.equity is not None else None,
            locked_until=eq.locked_until,
            is_lockup_expired=eq.is_lockup_expired,
        )

    def check_redemption(
        self,
        ts: datetime.datetime | None,
        pair: TradingPairIdentifier,
        *,
        stage: RedemptionCheckStage = RedemptionCheckStage.unknown,
        position: TradingPosition | None = None,
    ) -> RedemptionCheckResult:
        metadata_snapshot = self._build_metadata_snapshot(pair, position)
        result = RedemptionCheckResult(
            timestamp=ts,
            stage=stage,
            can_redeem=True,
            pair_ticker=pair.get_ticker(),
            vault_address=pair.pool_address,
            configured_redeem_delay_seconds=None,
            configured_redeem_delay_source=None,
            position_recorded_lockup_expires_at=metadata_snapshot.position_recorded_lockup_expires_at,
            used_vault_metadata=metadata_snapshot,
        )

        if self.market_data_source is not None:
            current_equity_usd = None
            if self.value_func is not None and not self.simulate:
                current_equity_usd = self.value_func(pair)

            snapshot = self._get_market_snapshot(
                ts,
                pair,
                current_equity_usd=current_equity_usd,
            )
            result.max_withdrawable = float(snapshot.max_withdrawable_usd) if snapshot.max_withdrawable_usd is not None else None

            if not snapshot.lockup_expired:
                result.can_redeem = False
                result.reason_code = RedemptionBlockReason.user_lockup_not_expired
                result.max_redemption = 0.0
                result.message = "Replay snapshot reports that the user lockup has not expired yet"
                return result

            if snapshot.max_withdrawable_usd is None:
                result.max_redemption = None
                result.message = "Replay snapshot allows redemption but does not expose a hard cap"
                return result

            if snapshot.max_withdrawable_usd <= 0:
                result.can_redeem = False
                result.reason_code = RedemptionBlockReason.vault_max_withdrawable_zero
                result.max_redemption = 0.0
                result.message = "Replay snapshot reports zero max_withdrawable liquidity"
                return result

            result.max_redemption = float(snapshot.max_withdrawable_usd)
            result.message = "Replay snapshot allows redemption and caps it by max_withdrawable"
            return result

        if self.simulate:
            result.max_redemption = None
            result.message = "Simulate mode assumes redemption is available"
            return result

        safe_address = self._get_safe_address(pair)
        result.safe_address = safe_address
        if safe_address is None:
            logger.warning("Cannot resolve safe address for Hypercore redemption check: %s", pair)
            result.reason_code = RedemptionBlockReason.safe_address_unavailable
            result.max_redemption = None
            result.message = "Cannot resolve safe address for Hypercore redemption check"
            return result

        info = self._get_vault_info(pair, user=safe_address)
        result.max_withdrawable = float(info.max_withdrawable)
        result.raw_api_data = RedemptionApiSnapshot(
            vault_info=self._build_vault_info_snapshot(info, safe_address),
        )

        if info.max_withdrawable <= 0:
            result.can_redeem = False
            result.reason_code = RedemptionBlockReason.vault_max_withdrawable_zero
            result.max_redemption = 0.0
            result.message = "Hypercore vault reports zero max_withdrawable liquidity"
            return result

        vault_address = pair.pool_address
        assert vault_address, f"No pool_address set for Hypercore vault pair: {pair}"
        eq = fetch_user_vault_equity(
            self._get_session(pair),
            user=safe_address,
            vault_address=vault_address,
            bypass_cache=True,
        )
        if eq is None:
            result.can_redeem = False
            result.reason_code = RedemptionBlockReason.user_equity_fetch_failed
            result.max_redemption = 0.0
            result.message = "Hypercore user equity lookup returned no position data"
            return result

        result.raw_api_data.user_equity = self._build_user_equity_snapshot(eq)
        result.user_lockup_expires_at = eq.locked_until

        if not eq.is_lockup_expired:
            result.can_redeem = False
            result.reason_code = RedemptionBlockReason.user_lockup_not_expired
            result.max_redemption = 0.0
            result.message = "Hypercore user lockup has not expired yet"
            return result

        result.max_redemption = float(min(eq.equity, info.max_withdrawable))
        result.message = "Redemption allowed and capped by Hypercore max_withdrawable"
        return result

    def get_max_redemption(
        self,
        ts: datetime.datetime | None,
        pair: TradingPairIdentifier,
    ) -> Decimal | None:
        return self.check_redemption(ts, pair).max_redemption

    def can_deposit(
        self,
        ts: datetime.datetime | None,
        pair: TradingPairIdentifier,
    ) -> bool:
        return self.check_deposit(ts, pair).can_deposit

    def check_deposit(
        self,
        ts: datetime.datetime | None,
        pair: TradingPairIdentifier,
        *,
        stage: DepositCheckStage = DepositCheckStage.unknown,
    ) -> DepositCheckResult:
        """Check whether a HyperCore vault can receive new capital.

        Strategy selection and AlphaModel call this to accept or reject buys.
        Live mode fetches ``vaultDetails``; replay mode reads the supplied
        snapshot; simulate mode permits deposits without an API call. The
        result distinguishes explicit closure, missing permission flags, and
        the 5.5% leader-share policy. ``used_vault_info`` preserves the source
        fields so the recorder can explain the decision later.

        For an open normal vault, report the buffered limit separately from
        permission. AlphaModel requires that limit when sizing a live buy.
        A failed metadata read skips the affected buy during rebalancing.
        Direct queries still raise so that CLI callers can distinguish an
        unavailable API from a closed vault.

        :param ts: Logical decision timestamp.
        :param pair: HyperCore vault pair.
        :param stage: Decision stage for persisted diagnostics.
        :return: Permission result, any amount limit, reason, and source fields.
        """
        manual = get_manual_deposit_closure(pair)
        if manual is not None:
            return manual.as_deposit_check(pair, ts, stage)
        result = DepositCheckResult(
            timestamp=ts,
            stage=stage,
            pair_ticker=pair.get_ticker(),
            vault_address=pair.pool_address,
        )
        if self.market_data_source is not None:
            snapshot = self._get_market_snapshot(ts, pair)
            status = classify_hyperliquid_vault_deposit(
                is_closed=snapshot.is_closed,
                allow_deposits=snapshot.allow_deposits,
                relationship_type=snapshot.relationship_type,
                leader_fraction=snapshot.leader_fraction,
            )
            result.used_vault_info = VaultInfoSnapshot(
                vault_address=pair.pool_address,
                is_closed=snapshot.is_closed,
                allow_deposits=snapshot.allow_deposits,
                relationship_type=snapshot.relationship_type,
                leader_fraction=snapshot.leader_fraction,
            )
        elif self.simulate:
            return result
        else:
            try:
                info = self._get_vault_info(pair)
                received_at = time.time()
                status = classify_hyperliquid_vault_deposit(
                    is_closed=info.is_closed,
                    allow_deposits=info.allow_deposits,
                    relationship_type=info.relationship_type,
                    leader_fraction=info.leader_fraction,
                )
            except VAULT_DETAILS_ERRORS as exc:
                if stage != DepositCheckStage.buy_rebalance:
                    raise
                result.can_deposit = False
                result.reason_code = DepositBlockReason.unknown
                result.message = f"Hyperliquid vaultDetails unavailable before deposit: {type(exc).__name__}"
                logger.warning("Skipping deposit into %s: %s", pair.pool_address, result.message)
                return result
            result.used_vault_info = self._build_vault_info_snapshot(info)
            if status.deposits_open is True and status.max_deposit is None and info.relationship_type == "normal":
                limit = get_hypercore_deposit_limit(info, pair.pool_address, received_at)
                result.requires_deposit_limit = True
                result.max_deposit = float(limit) if limit is not None else None

        if status.deposits_open is False:
            result.can_deposit = False
            result.reason_code = DepositBlockReason.vault_deposits_closed
            result.message = status.closed_reason
            result.max_deposit = 0.0
        elif status.deposits_open is None:
            result.can_deposit = False
            result.reason_code = DepositBlockReason.unknown
            result.message = "Hyperliquid vault deposit permission flags are unavailable"
        elif status.max_deposit == 0:
            result.can_deposit = False
            result.reason_code = DepositBlockReason.vault_max_deposit_zero
            result.message = status.capacity_warning
            result.max_deposit = 0.0

        return result


class HypercoreVaultValuator(ValuationModel):
    """Re-value Hypercore vault positions using the Hyperliquid info API.

    Queries the vault equity for the Safe address and computes
    a per-unit price so that ``value = quantity × price = equity``.

    - **quantity** = cumulative USDC deposited minus withdrawn
    - **price** = equity / quantity (return multiplier per deposited USDC)

    The underlying ``userVaultEquities`` API endpoint only returns vaults
    where the user has positive equity. When a vault's trading losses wipe
    out a follower's deposit entirely, the endpoint omits that vault and
    the value function returns ``Decimal(0)``, producing ``price = 0.0``.
    This is a legitimate state, not a data error.

    :param simulate:
        When ``True``, skip the Hyperliquid API and use 1.0 USDC per unit.
        Used in Anvil fork mode where the API has no data for the forked Safe.
    """

    def __init__(
        self,
        value_func: Callable[[TradingPairIdentifier], Decimal] | None,
        simulate: bool = False,
        market_data_source: HypercoreVaultMarketDataSource | None = None,
        lockup_func: Callable[[TradingPairIdentifier], datetime.datetime | None] | None = None,
    ):
        self.value_func = value_func
        self.simulate = simulate
        self.market_data_source = market_data_source
        self.lockup_func = lockup_func

    def __call__(
        self,
        ts: datetime.datetime,
        position: TradingPosition,
    ) -> ValuationUpdate:
        assert position.is_vault(), f"Not a vault position: {position}"

        # Use wall clock time for valued_at, not the strategy cycle timestamp.
        # The tick passes strategy_cycle_timestamp as ts, which can be days
        # in the past (e.g. when a daily cycle fires late). The Lagoon
        # freshness check in calculate_valuation() compares valued_at against
        # native_datetime_utc_now(), so we must record when the data was
        # actually fetched.  This follows the same pattern used by
        # ExchangeAccountValuator.
        if self.market_data_source is not None:
            # Backtesting / replay: use the strategy timestamp
            valued_at = ts
        else:
            # Live trading: use wall clock time
            valued_at = native_datetime_utc_now()

        position.last_pricing_at = valued_at

        if self.market_data_source is not None:
            snapshot = self.market_data_source.get_snapshot(
                ts,
                position.pair,
                net_deposited_usdc=position.get_quantity(),
            )
            equity = snapshot.equity_usd
            assert equity is not None, f"Replay snapshot did not produce equity for {position}"
        elif self.simulate:
            # Anvil fork: Hyperliquid API has no data for forked Safe
            equity = position.get_quantity()
            logger.info(
                "Hypercore vault position %s: simulate mode, using quantity %s as equity",
                position, equity,
            )
        else:
            assert self.value_func is not None, "value_func missing for live Hypercore valuation"
            try:
                equity = self.value_func(position.pair)
            except Exception as e:
                # Intentionally crash the tick cycle: if the API is down we
                # cannot value the position and must halt rather than use
                # stale data.
                logger.error(
                    "Failed to get Hypercore vault equity for position %s: %s",
                    position, e,
                )
                raise

        old_price = position.last_token_price
        old_value = position.get_value()

        # Compute per-unit price so that value = quantity * price = equity.
        # Position quantity tracks cumulative USDC deposited/withdrawn;
        # the price reflects the return on each deposited USDC.
        quantity = position.get_quantity()

        # The userVaultEquities endpoint omits vaults where the follower's
        # equity has been drawn down to zero.  This can happen from:
        # 1. Trading losses wiping out the deposit entirely.
        # 2. An untracked withdrawal: the executor failed to confirm a
        #    3-phase withdrawal (see _settle_withdrawal known failure mode),
        #    the repair command zeroed out the trade, but the withdrawal
        #    actually completed on Hyperliquid.
        # In both cases equity=0 and price=0 is correct here.
        # correct-accounts handles closing the phantom position.
        if float(equity) == 0 and float(quantity) > 0:
            logger.warning(
                "Hyperliquid API returned zero equity for position %s "
                "which has quantity %s deposited. "
                "The position will be valued at $0. "
                "This may be an untracked withdrawal or a total vault trading loss. "
                "Run correct-accounts to close the phantom position.",
                position, quantity,
            )

        if float(quantity) > 0:
            new_price = float(equity) / float(quantity)
        else:
            new_price = 1.0

        new_value = position.revalue_base_asset(valued_at, new_price)

        evt = ValuationUpdate(
            created_at=valued_at,
            position_id=position.position_id,
            valued_at=valued_at,
            old_value=old_value,
            new_value=new_value,
            old_price=old_price,
            new_price=new_price,
            quantity=position.get_quantity(),
        )

        position.last_token_price = new_price
        position.valuation_updates.append(evt)

        # Populate vault lockup expiry UTC timestamp from the Hyperliquid API.
        # The UI computes remaining hours client-side from this stable timestamp.
        # Uses the same cached API response as the value_func, so no extra call.
        if self.lockup_func is not None:
            try:
                expires_at = self.lockup_func(position.pair)
                position.other_data["vault_lockup_expires_at"] = expires_at.isoformat() if expires_at is not None else None
                position.other_data["vault_lockup_estimated"] = False
            except Exception as e:
                logger.warning(
                    "Failed to fetch lockup status for position %s: %s",
                    position, e,
                )

        logger.info(
            "Hypercore vault position %s, valuation updated: equity=$%.2f, old=$%.2f, new=$%.2f",
            position, equity, old_value, new_value,
        )

        return evt
