"""Vault share price estimator."""
import logging
import datetime
from dataclasses import replace
from decimal import Decimal
from typing import Callable

from eth_defi.compat import native_datetime_utc_now
from eth_defi.erc_4626.vault import ERC4626Vault
from eth_defi.provider.fallback import ExtraValueError
from eth_defi.vault.deposit_admission import fetch_deposit_admission
from eth_defi.vault.deposit_redeem import DepositAcceptanceStatus, VaultFlowUnavailable
from requests.exceptions import RequestException
from web3 import Web3
from web3.exceptions import Web3Exception

from tradeexecutor.ethereum.lagoon.custody import LagoonGuardContext, UnresolvedLagoonCustody
from tradeexecutor.ethereum.vault.vault_routing import (
    VAULT_REDEMPTION_SHARE_EPSILON, get_vault_for_pair, reconcile_vault_redemption_amount,
)
from tradeexecutor.state.identifier import TradingPairIdentifier
from tradeexecutor.state.types import USDollarAmount
from tradeexecutor.strategy.vault_protocol import has_advisory_redemption_max
from tradeexecutor.strategy.vault_closure import (
    ADAPTER_PREFLIGHT_SOURCE,
    DepositAdmissionChecks,
    check_live_deposit,
    deposit_check_from_guard_admission,
    deposit_check_from_venue_preflight,
    get_live_max_deposit,
    unresolved_guard_deposit_check,
)
from tradeexecutor.strategy.pricing_model import PricingModel
from tradeexecutor.strategy.redemption import (
    DepositCheckResult,
    DepositCheckStage,
    RedemptionBlockReason,
    RedemptionCheckResult,
    RedemptionCheckStage,
    VaultTradeMinimumCheckResult,
    VaultTradeMinimumReason,
)
from tradeexecutor.strategy.trade_pricing import TradePricing

logger = logging.getLogger(__name__)


class VaultPricing(PricingModel):
    """Always pull the latest live share price of a vault.

    Deposit and redeem estimations go through the protocol-specific
    :py:class:`~eth_defi.vault.base.VaultDepositManager`, so both synchronous
    ERC-4626 vaults (``previewDeposit()``/``previewRedeem()``) and asynchronous
    ERC-7540 vaults such as Lagoon (``convertToShares()``/``convertToAssets()``,
    as previews are disabled on-chain) are supported.

    .. note::

        Only supports stablecoin-nominated vaults
    """

    def __init__(
        self,
        web3: Web3,
        web3config=None,
        owner_address_resolver: Callable[[TradingPairIdentifier], str | None] | None = None,
        guard_resolver: Callable[[TradingPairIdentifier], LagoonGuardContext | None] | None = None,
    ):
        """
        :param owner_address_resolver:
            Custody account that owns vault shares for a pair.
        :param guard_resolver:
            Lagoon guard module that validates the pair's deposit calls.
            Returns ``None`` for unguarded custody and raises
            :py:class:`~tradeexecutor.ethereum.lagoon.custody.UnresolvedLagoonCustody`
            for a Lagoon chain without a configured satellite. Used by
            :py:meth:`check_deposit_admission`.
        """
        self.web3 = web3
        self.web3config = web3config
        self.owner_address_resolver = owner_address_resolver
        self.guard_resolver = guard_resolver

    def get_web3_for_pair(self, pair: TradingPairIdentifier) -> Web3:
        """Resolve the correct web3 connection for a pair.

        For cross-chain vaults (e.g. a vault on Base when the home chain
        is Arbitrum), use the satellite chain's web3 from web3config.
        """
        if self.web3config is not None and pair.base.chain_id != self.web3.eth.chain_id:
            from tradingstrategy.chain import ChainId
            return self.web3config.get_connection(ChainId(pair.base.chain_id))
        return self.web3

    def get_vault(self, target_pair: TradingPairIdentifier) -> ERC4626Vault:
        """Helper function to speed up vault deployment resolution."""
        web3 = self.get_web3_for_pair(target_pair)
        return get_vault_for_pair(web3, target_pair)

    def get_owner_address(self, pair: TradingPairIdentifier) -> str | None:
        """Resolve the live owner address for owner-scoped vault checks."""
        if self.owner_address_resolver is None:
            return None
        return self.owner_address_resolver(pair)

    def get_sell_price(
        self,
        ts: datetime.datetime,
        pair: TradingPairIdentifier,
        quantity: Decimal | None,
    ) -> TradePricing:
        """Get live price on vault for dumping our shares."""

        assert pair.is_vault()

        if quantity is None:
            quantity = Decimal(self.very_small_amount)

        assert isinstance(quantity, Decimal)

        web3 = self.get_web3_for_pair(pair)
        block_number = web3.eth.block_number
        vault = self.get_vault(pair)

        deposit_manager = vault.get_deposit_manager()
        estimated_usd = deposit_manager.estimate_redeem(
            owner=self.get_owner_address(pair),
            shares=quantity,
            block_identifier=block_number,
        )

        price = float(estimated_usd / quantity)
        mid_price = price

        return TradePricing(
            price=price,
            mid_price=mid_price,
            lp_fee=[0.0],
            pair_fee=[0.0],
            side=False,
            path=[pair],
            read_at=native_datetime_utc_now(),
            block_number=block_number,
            token_in=quantity,
            token_out=estimated_usd,
        )

    def get_buy_price(
        self,
        ts: datetime.datetime,
        pair: TradingPairIdentifier,
        reserve: Decimal | None,
    ) -> TradePricing:
        """Get live price on vault for dumping our shares."""

        assert pair.is_vault()
        assert isinstance(reserve, Decimal)

        web3 = self.get_web3_for_pair(pair)
        block_number = web3.eth.block_number
        vault = self.get_vault(pair)

        deposit_manager = vault.get_deposit_manager()
        estimated_shares = deposit_manager.estimate_deposit(
            owner=self.get_owner_address(pair),
            amount=reserve,
            block_identifier=block_number,
        )

        if estimated_shares <= 0:
            raise VaultFlowUnavailable(
                f"Vault {vault.address} deposit quote returned no shares",
                vault_address=vault.address,
                direction="deposit",
                phase="preflight",
                preflight_result="deposit_zero_shares",
            )
        price = float(reserve / estimated_shares)
        mid_price = price

        return TradePricing(
            price=price,
            mid_price=mid_price,
            lp_fee=[0.0],
            pair_fee=[0.0],
            side=False,
            path=[pair],
            read_at=native_datetime_utc_now(),
            block_number=block_number,
            token_in=reserve,
            token_out=estimated_shares,
        )

    def get_mid_price(
        self,
        ts: datetime.datetime,
        pair: TradingPairIdentifier
    ) -> USDollarAmount:
        estimate = self.get_buy_price(ts, pair, Decimal(1))
        return estimate.mid_price

    def get_pair_fee(
        self,
        ts: datetime.datetime,
        pair: TradingPairIdentifier,
    ) -> float | None:
        return 0.0

    def get_usd_tvl(
        self,
        timestamp: datetime.datetime | None,
        pair: TradingPairIdentifier
    ) -> USDollarAmount:
        """Get the TVL of a vault pair."""
        assert pair.quote.is_stablecoin(), f"Only stablecoin vaults are supported for TVL, got: {pair}"
        web3 = self.get_web3_for_pair(pair)
        block_number = web3.eth.block_number
        vault = self.get_vault(pair)
        tvl_tokens = vault.fetch_total_assets(block_identifier=block_number)
        assert tvl_tokens is not None, f"Failed to fetch TVL for vault {pair} at block {block_number}"
        return float(tvl_tokens)

    def get_quote_token_tvl(
        self,
        timestamp: datetime.datetime | None,
        pair: TradingPairIdentifier
    ) -> USDollarAmount:
        return self.get_usd_tvl(timestamp, pair)

    def get_max_deposit(
        self,
        ts: datetime.datetime | None,
        pair: TradingPairIdentifier,
    ) -> Decimal | None:
        owner = self.get_owner_address(pair)
        if owner is None:
            logger.warning("Cannot resolve owner address for vault max deposit check: %s", pair)
            return None
        return get_live_max_deposit(self.get_vault(pair), owner)

    def get_max_redemption(
        self,
        ts: datetime.datetime | None,
        pair: TradingPairIdentifier,
    ) -> Decimal | None:
        owner = self.get_owner_address(pair)
        if owner is None:
            logger.warning("Cannot resolve owner address for vault max redemption check: %s", pair)
            return None

        vault = self.get_vault(pair)

        if not vault.get_deposit_manager().has_synchronous_redemption():
            # On asynchronous vaults (ERC-7540) maxRedeem() returns the claimable
            # amount of settled redemption requests, not how many shares can be
            # requested for redemption.
            return None

        if has_advisory_redemption_max(vault):
            return None

        web3 = self.get_web3_for_pair(pair)
        block_number = web3.eth.block_number
        raw_amount = vault.vault_contract.functions.maxRedeem(owner).call(block_identifier=block_number)
        return vault.share_token.convert_to_decimals(raw_amount)

    def check_vault_redemption_amount(
        self,
        ts: datetime.datetime | None,
        pair: TradingPairIdentifier,
        shares: Decimal,
    ) -> RedemptionCheckResult | None:
        """Ask the adapter for an exact immediate exit when capacity is unpublished.

        The alpha model calls this before including sale proceeds in its buy
        budget. Routing still builds and checks any final request independently.
        """
        vault = self.get_vault(pair)
        if not has_advisory_redemption_max(vault):
            return None
        owner = self.get_owner_address(pair)
        result = RedemptionCheckResult(
            timestamp=ts, stage=RedemptionCheckStage.sell_rebalance,
            pair_ticker=pair.get_ticker(), vault_address=pair.pool_address, safe_address=owner,
        )
        if owner is None:
            return replace(
                result, can_redeem=False, reason_code=RedemptionBlockReason.safe_address_unavailable,
                message="Cannot resolve share owner for the exact redemption preflight",
            )

        try:
            balance = vault.share_token.fetch_balance_of(owner)
            checked_shares = reconcile_vault_redemption_amount(shares, balance, epsilon=VAULT_REDEMPTION_SHARE_EPSILON)
            request = vault.get_deposit_manager().create_redemption_request(owner=owner, shares=checked_shares)
        except (VaultFlowUnavailable, AssertionError) as error:
            return replace(
                result, can_redeem=False, reason_code=RedemptionBlockReason.redemption_preflight_refused,
                message=str(error),
            )
        except (Web3Exception, RequestException, OSError, ValueError) as error:
            return replace(
                result, can_redeem=False, reason_code=RedemptionBlockReason.redemption_preflight_unavailable,
                message=f"Exact redemption preflight unavailable ({type(error).__name__})",
            )
        if request.requires_settlement:
            return replace(
                result, can_redeem=False, reason_code=RedemptionBlockReason.redemption_requires_settlement,
                message="Immediate proceeds unavailable. This request requires staged recovery.",
            )
        if checked_shares < shares:
            return replace(result, max_redemption=float(checked_shares))
        return result

    def _check_redemption_request_availability(
        self,
        pair: TradingPairIdentifier,
        ts: datetime.datetime | None,
        stage: RedemptionCheckStage,
    ) -> RedemptionCheckResult | None:
        """Check protocol-specific redemption request availability."""
        vault = self.get_vault(pair)
        deposit_manager = vault.get_deposit_manager()

        owner = self.get_owner_address(pair)
        if owner is None:
            if not deposit_manager.has_synchronous_redemption():
                return RedemptionCheckResult(
                    timestamp=ts,
                    stage=stage,
                    can_redeem=False,
                    reason_code=RedemptionBlockReason.safe_address_unavailable,
                    message="Cannot resolve owner address for async vault redemption request check",
                    pair_ticker=pair.get_ticker(),
                    vault_address=pair.pool_address,
                    max_redemption=0.0,
                )
            return None

        try:
            can_create_request = deposit_manager.can_create_redemption_request(owner)
        except NotImplementedError:
            return None

        if can_create_request is False:
            return RedemptionCheckResult(
                timestamp=ts,
                stage=stage,
                can_redeem=False,
                reason_code=RedemptionBlockReason.redemption_window_closed,
                message="Vault deposit manager reports redemption requests are closed",
                pair_ticker=pair.get_ticker(),
                vault_address=pair.pool_address,
                max_redemption=0.0,
            )

        return None

    def can_deposit(
        self,
        ts: datetime.datetime | None,
        pair: TradingPairIdentifier,
    ) -> bool:
        return self.check_deposit(ts, pair).can_deposit

    def check_permissionless_deposit(self, ts: datetime.datetime | None, pair: TradingPairIdentifier, *, stage: DepositCheckStage = DepositCheckStage.unknown) -> DepositCheckResult:
        """Require adapter-proven permissionless entry and exit before availability checks.

        :param ts: Decision timestamp.
        :param pair: Candidate vault.
        :param stage: Recorded decision stage.
        :return: Policy and ordinary deposit availability result.
        """
        return check_live_deposit(timestamp=ts, pair=pair, vault=self.get_vault(pair),
                                  owner=self.get_owner_address(pair), stage=stage,
                                  require_permissionless=True)

    def check_deposit(
        self,
        ts: datetime.datetime | None,
        pair: TradingPairIdentifier,
        *,
        stage: DepositCheckStage = DepositCheckStage.unknown,
    ) -> DepositCheckResult:
        """Explain whether a vault currently accepts a deposit request."""
        return check_live_deposit(
            timestamp=ts,
            pair=pair,
            vault=self.get_vault(pair),
            owner=self.get_owner_address(pair),
            stage=stage,
        )

    def check_deposit_admission(
        self,
        ts: datetime.datetime | None,
        pair: TradingPairIdentifier,
        *,
        amount: Decimal | None = None,
        stage: DepositCheckStage = DepositCheckStage.unknown,
    ) -> DepositAdmissionChecks | None:
        """Ask the vault and the custody guard whether a deposit would be accepted.

        Runs the vault's own deposit preflight and, for a Lagoon Safe, the
        module's ``validateCall()`` for every call execution would send,
        through :py:func:`eth_defi.vault.deposit_admission.fetch_deposit_admission`.
        Nothing is signed or sent.

        :py:meth:`tradeexecutor.strategy.pandas_trader.position_manager.PositionManager.check_vault_deposit`
        calls this for live decisions; :py:meth:`check_deposit` keeps its
        existing meaning.

        A failed read refuses rather than raises: an unexpected adapter error
        must not stop the whole decision cycle, and an unverified deposit must
        not receive capital.

        :param ts: Logical decision timestamp.
        :param pair: Vault pair receiving the deposit.
        :param amount: Planned deposit in denomination-token units. Without it a
            one-token probe is used and amount-dependent refusals are not final.
        :param stage: Decision stage recorded with the results.
        :return: Venue and guard results, or ``None`` when no custody owner is
            configured; :py:func:`check_live_deposit` already reports that case.
            A guarded route uses the Safe resolved with its module as the owner.
        """
        guard_context = None
        unresolved = None
        if self.guard_resolver is not None:
            try:
                guard_context = self.guard_resolver(pair)
            except UnresolvedLagoonCustody as error:
                unresolved = str(error)
        # A guarded route's Safe comes from the same custody rule as its module,
        # so the venue preflight and the guard see the account execution uses.
        owner = guard_context.owner if guard_context is not None else self.get_owner_address(pair)
        if owner is None:
            return None
        planned = amount is not None
        probe_amount = amount if planned else Decimal(1)

        try:
            vault = self.get_vault(pair)
            admission = fetch_deposit_admission(
                vault,
                owner,
                probe_amount,
                guard=guard_context.guard if guard_context else None,
                sender=guard_context.sender if guard_context else None,
            )
        except Exception as error:  # noqa: BLE001 - fail closed for this vault, keep the cycle running
            logger.exception("Deposit admission check failed for %s", pair.get_ticker())
            message = f"Deposit admission read failed: {type(error).__name__}"
            # A failed read is not an unresolved custody route; label it as unknown.
            # Known limitations: both results are patched from one helper, so a
            # venue or get_vault() failure is also reported as an unknown guard;
            # and this branch, the unresolved-custody branch and the probe path
            # have no test on the real method. To be tackled in the future if necessary.
            failed = replace(unresolved_guard_deposit_check(message, pair=pair, timestamp=ts, stage=stage), evidence_reason=DepositAcceptanceStatus.unknown.value)
            return DepositAdmissionChecks(
                venue=replace(failed, evidence_source=ADAPTER_PREFLIGHT_SOURCE),
                guard=failed if (guard_context is not None or unresolved) else None,
                admission=None,
            )

        venue = deposit_check_from_venue_preflight(
            admission.venue,
            pair=pair,
            timestamp=ts,
            stage=stage,
            planned_amount=planned,
            denomination_decimals=vault.denomination_token.decimals,
        )
        if unresolved is not None:
            guard = unresolved_guard_deposit_check(unresolved, pair=pair, timestamp=ts, stage=stage)
        elif admission.guard is not None:
            guard = deposit_check_from_guard_admission(admission.guard, pair=pair, timestamp=ts, stage=stage)
        else:
            guard = None
        return DepositAdmissionChecks(venue=venue, guard=guard, admission=admission)

    def check_vault_trade_minimum(
        self,
        pair: TradingPairIdentifier,
        amount: Decimal,
        *,
        is_buy: bool,
    ) -> VaultTradeMinimumCheckResult | None:
        """Compare the exact raw asset or share amounts the adapter will use.

        :py:meth:`~tradeexecutor.strategy.alpha_model.AlphaModel.generate_rebalance_trades_and_triggers`
        checks the sized adjustment before planning trades or relying on a sale
        for funding.
        :py:meth:`~tradeexecutor.strategy.generic.generic_router.GenericRouting.check_trade_before_execution`
        reads the current terms again because they can change between legs.
        For exits, check the owner's available shares too because routing can
        round a planned redemption down to the actual custody balance.

        An unknown deposit floor defaults to zero. An RPC error reading
        the redemption floor or comparing against a known floor refuses
        the order.

        :param pair: Vault whose adapter determines the minimum.
        :param amount: Deposit in denomination tokens or redemption in shares.
        :param is_buy: Whether the order is a deposit.
        :return: A refusal or an advisory for an unknown deposit minimum.
            ``None`` means the order can proceed without a diagnostic.
        """
        operation = "deposit" if is_buy else "redemption"
        minimum = None
        try:
            vault = self.get_vault(pair)
            if is_buy:
                minimum = vault.fetch_minimum_deposit()
            else:
                minimum = vault.fetch_minimum_redemption()
            if is_buy and minimum is None:
                return VaultTradeMinimumCheckResult(
                    reason_code=VaultTradeMinimumReason.minimum_deposit_unknown,
                    message="Deposit minimum unknown. Using a zero minimum.",
                )
            if minimum is None or minimum == 0:
                return None

            token = vault.denomination_token if is_buy else vault.share_token
            raw_amount = token.convert_to_raw(amount)
            raw_minimum = token.convert_to_raw(minimum)
            if not is_buy and raw_amount >= raw_minimum:
                owner = self.get_owner_address(pair)
                if owner is not None:
                    raw_amount = min(raw_amount, token.fetch_raw_balance_of(owner))
        except (Web3Exception, ExtraValueError, RequestException, TimeoutError) as exc:
            # Keep credential-bearing provider responses out of logs and state.
            error_name = type(exc).__name__
            if is_buy and minimum is None:
                return VaultTradeMinimumCheckResult(
                    reason_code=VaultTradeMinimumReason.minimum_deposit_unknown,
                    message=f"Deposit minimum unknown ({error_name}). Using a zero minimum.",
                )
            return VaultTradeMinimumCheckResult(
                reason_code=VaultTradeMinimumReason.minimum_unavailable,
                message=f"{operation.capitalize()} minimum unavailable ({error_name})",
            )

        if raw_amount < raw_minimum:
            return VaultTradeMinimumCheckResult(
                reason_code=VaultTradeMinimumReason.below_minimum,
                message=f"{operation.capitalize()} amount {raw_amount} below minimum {raw_minimum} in raw {token.symbol} units",
            )
        return None

    def check_redemption(
        self,
        ts: datetime.datetime | None,
        pair: TradingPairIdentifier | None,
        *,
        stage: RedemptionCheckStage = RedemptionCheckStage.unknown,
        position=None,
    ) -> RedemptionCheckResult:
        if pair is not None:
            request_check = self._check_redemption_request_availability(pair, ts, stage)
            if request_check is not None:
                return request_check
        return super().check_redemption(ts, pair, stage=stage, position=position)
