"""Route trades for ERC-4626 and similar vaults.

Async requests become persisted tickets, then settlement_retry completes the
same trade. See .claude/docs/vault-deposit-redeem.md before adding a vault flow.
One redemption request belongs to one trade. Strategies must wait for its
completion before another exit from the same custody account/vault; external
requests and aggregate payout allocation are outside the supported model.

The selected eth-defi deposit manager supplies protocol calls and analysis.
"""

import logging
from dataclasses import dataclass
from decimal import Decimal
from typing import cast

from eth_typing import HexAddress
from hexbytes import HexBytes

from eth_defi.token import USDC_NATIVE_TOKEN

from eth_defi.erc_4626.analysis import analyse_4626_flow_transaction
from eth_defi.erc_4626.classification import create_vault_instance, create_vault_instance_autodetect
from eth_defi.erc_4626.deposit_redeem import ERC4626DepositManager
from eth_defi.erc_4626.vault import ERC4626Vault
from eth_defi.provider.anvil import is_anvil
from eth_defi.token import fetch_erc20_details, TokenDiskCache
from eth_defi.trade import TradeSuccess
from eth_defi.vault.deposit_admission import assemble_deposit_calls
from eth_defi.vault.deposit_redeem import (
    DepositRedeemEventAnalysis,
    DepositRedeemEventFailure,
    UnsupportedVaultSimulation,
    VaultFlowUnavailable,
)

from tradeexecutor.ethereum.swap import get_swap_transactions, report_failure
from tradeexecutor.ethereum.token_cache import get_default_token_cache
from tradeexecutor.ethereum.vault.gas_preflight import (
    PlannedVaultCall,
    VaultGasPlan,
    VaultGasPreflightRefused,
    plan_vault_transaction_gas,
)
from tradeexecutor.ethereum.vault.settlement_estimate import refresh_vault_settlement_estimate
from tradeexecutor.ethereum.vault.settlement_policy import validate_single_redemption_ticket
from tradeexecutor.ethereum.vault.vault_utils import is_explicit_generic_erc4626_pair
from tradeexecutor.state.blockhain_transaction import BlockchainTransaction
from tradeexecutor.state.portfolio import Portfolio
from tradeexecutor.state.state import State
from tradeexecutor.state.trade import TradeExecution
from tradeexecutor.state.types import JSONHexAddress
from tradeexecutor.strategy.routing import RoutingState, RoutingModel
from tradeexecutor.strategy.trading_strategy_universe import TradingStrategyUniverse
from tradeexecutor.utils.blockchain import get_block_timestamp
from web3 import Web3

from tradeexecutor.ethereum.tx import TransactionBuilder
from tradeexecutor.strategy.vault_protocol import redemption_recovery_fee_limit
from tradeexecutor.state.identifier import TradingPairIdentifier, AssetIdentifier
from tradingstrategy.pair import PandasPairUniverse

from tradeexecutor.strategy.universe_model import StrategyExecutionUniverse


logger = logging.getLogger(__name__)


class VaultReceiptAnalysisError(RuntimeError):
    """A mined vault transaction could not be decoded into executed amounts."""


class IncompatibleDepositAsset(Exception):
    """The vault denomination does not match the funded reserve.

    Direct vault execution deposits and receives the same denomination token.
    Optional alternative inputs are a vault-side conversion convenience and
    are not selected by this router.
    """

    def __init__(
        self,
        reason: str,
        *,
        selected_asset: str | None = None,
        accepted_assets: list[tuple[str, str]] | None = None,
    ):
        super().__init__(reason)
        #: Funded reserve token, when known.
        self.selected_asset = selected_asset
        #: Required denomination as ``(symbol, address)``; retained report field name.
        self.accepted_assets = accepted_assets or []


def reconcile_vault_redemption_amount(
    planned_amount: Decimal,
    onchain_balance: Decimal,
    *,
    epsilon: float,
) -> Decimal:
    """Cap a redemption to a tolerably smaller on-chain share balance."""

    assert planned_amount > 0, f"Planned redemption must be positive, got {planned_amount}"
    assert onchain_balance >= 0, f"On-chain share balance cannot be negative, got {onchain_balance}"

    if onchain_balance >= planned_amount:
        return planned_amount

    relative_shortfall = (planned_amount - onchain_balance) / planned_amount
    if relative_shortfall > Decimal(str(epsilon)):
        raise AssertionError(
            f"Vault share token balance has a large relative shortfall: "
            f"planned {planned_amount}, on-chain {onchain_balance}, "
            f"relative shortfall {relative_shortfall}, epsilon {epsilon}"
        )

    return onchain_balance


def convert_vault_flow_analysis(
    analysis: DepositRedeemEventAnalysis,
    *,
    direction: str,
) -> tuple[Decimal, Decimal, Decimal]:
    """Convert manager-validated receipt amounts to executor trade quantities.

    Managers own token-flow evidence. A validated redemption may realise a
    total loss; deposits still require positive assets. Final state accounting
    separately requires the explicit asynchronous-vault zero-proceeds opt-in.

    :param analysis: Successful receipt analysis from the deposit manager.
    :param direction: ``deposit`` or ``redeem``.
    :return: Executed reserve, signed shares and denomination price per share.
    """

    executed_reserve = analysis.denomination_amount
    if direction == "deposit":
        executed_amount = analysis.share_count
    else:
        executed_amount = -analysis.share_count
    assert analysis.share_count > 0
    price = executed_reserve / analysis.share_count
    assert executed_reserve > 0 or (direction == "redeem" and executed_reserve == 0)
    assert executed_amount != 0
    return executed_reserve, executed_amount, price


def _mark_vault_transaction(
    transaction: BlockchainTransaction,
    *,
    role: str,
    request_ordinal: int | None = None,
) -> None:
    """Persist the role of one transaction in a manager-owned vault flow.

    Function selectors are protocol implementation details: an asynchronous
    request may be called ``requestRedeem``, ``redeemShares`` or something not
    yet known to the executor.  The role is therefore the durable settlement
    identity, while a transaction hash remains execution evidence only.
    """

    if transaction.other is None:
        transaction.other = {}
    transaction.other["vault_transaction_role"] = role
    if request_ordinal is not None:
        transaction.other["vault_request_ordinal"] = request_ordinal


def _get_contract_for_vault_function(
    vault: ERC4626Vault,
    function,
):
    """Get the contract object matching a manager-returned bound function.

    Lagoon transaction construction validates that the supplied contract and
    function target agree.  Managers are allowed to return calls directed at a
    protocol helper rather than the vault itself, so retain known token/vault
    contract objects and construct a minimal address wrapper for other targets.
    """

    address = function.address
    if address.lower() == vault.vault_contract.address.lower():
        return vault.vault_contract
    if address.lower() == vault.denomination_token.contract.address.lower():
        return vault.denomination_token.contract
    if vault.share_token and address.lower() == vault.share_token.contract.address.lower():
        return vault.share_token.contract
    return vault.web3.eth.contract(address=address, abi=[])


def get_async_vault_request_transactions(
    trade: TradeExecution,
    *,
    request_function_count: int,
) -> list[BlockchainTransaction]:
    """Select ordered manager request transactions without selector matching.

    New trades carry a role and ordinal on every signed transaction.  A legacy
    pending trade has neither, so use the rebuilt manager request's function
    count to select its final request calls, then upgrade the state in place.
    """

    request_transactions = [
        tx
        for tx in trade.blockchain_transactions
        if (tx.other or {}).get("vault_transaction_role") == "vault_request"
    ]
    if request_transactions:
        request_transactions.sort(
            key=lambda tx: (tx.other or {}).get("vault_request_ordinal", 0)
        )
        return request_transactions

    assert request_function_count > 0, "Manager request must contain at least one call"
    assert len(trade.blockchain_transactions) >= request_function_count, (
        f"Vault trade #{trade.trade_id} has fewer signed transactions than its "
        f"rebuilt manager request: {len(trade.blockchain_transactions)} < {request_function_count}"
    )
    request_transactions = trade.blockchain_transactions[-request_function_count:]
    for ordinal, transaction in enumerate(request_transactions):
        _mark_vault_transaction(
            transaction,
            role="vault_request",
            request_ordinal=ordinal,
        )
    trade.other_data["vault_request_transaction_indices"] = [
        len(trade.blockchain_transactions) - request_function_count + offset
        for offset in range(request_function_count)
    ]
    trade.other_data["vault_request_tx_count"] = request_function_count
    trade.other_data.setdefault("vault_initial_tx_count", len(trade.blockchain_transactions))
    return request_transactions


def _get_planned_vault_amount(trade: TradeExecution) -> Decimal:
    """Return the trade amount a prepared flow's calldata was built from.

    ``start_execution()`` can snap a buy's planned reserve down by less than
    one raw unit to match the cash actually available, after the flow was
    prepared. Comparing this amount detects that change.
    """
    if trade.is_buy():
        return trade.get_planned_reserve()
    return trade.planned_quantity


@dataclass(slots=True)
class PreparedVaultFlow:
    """Unsigned calls of one vault trade with their verified gas plan.

    :py:meth:`VaultRouting.prepare_vault_flow` creates this before the trade
    starts, and :py:meth:`VaultRouting.deposit_or_redeem` signs it.
    """

    #: ``deposit`` or ``redeem``.
    direction: str

    #: Whether the request needs settlement before the trade completes.
    is_async: bool

    #: Custody address that owns the deposit or the shares.
    owner: HexAddress

    #: Decimal deposit amount or share count actually requested.
    amount: Decimal

    #: Manager request, which supplies raw amounts and the number of request calls.
    request: object

    #: Manager that created the request.
    deposit_manager: object

    #: Vault the trade targets.
    target_vault: ERC4626Vault

    #: Calls in the order they are signed and sent.
    calls: list[PlannedVaultCall]

    #: Gas limits and fee caps checked against the gas wallet.
    gas_plan: VaultGasPlan

    #: Trade amount the calls were built from, see :py:func:`_get_planned_vault_amount`.
    planned_amount: Decimal

    def is_current(self, trade: TradeExecution, tx_builder: TransactionBuilder) -> bool:
        """Whether the calls and gas plan still match the trade and the signer.

        :param trade: Trade about to be signed.
        :param tx_builder: Builder that will sign it.
        :return: ``False`` if the amount, chain or gas wallet changed since preparation.
        """
        return (
            self.planned_amount == _get_planned_vault_amount(trade)
            and self.gas_plan.chain_id == tx_builder.chain_id
            and self.gas_plan.gas_wallet.lower() == tx_builder.get_gas_wallet_address().lower()
        )


class VaultRoutingState(RoutingState):
    """Capture trade executor state what we need for one strategy cycle of ERC-4626 deposits and redeems.

    - Not much to do here - Enso swaps are stateless (no approves needed)
    """

    def __init__(
        self,
        tx_builder: TransactionBuilder,
        strategy_universe: TradingStrategyUniverse,
        token_cache: TokenDiskCache | None = None,
    ):
        self.tx_builder = tx_builder
        self.strategy_universe = strategy_universe
        self.token_cache = token_cache

    def get_reserve_asset(self) -> AssetIdentifier:
        return self.strategy_universe.get_reserve_asset()


class VaultRouting(RoutingModel):
    """Execute vault trades through existing managers and trade state.

    Managers supply protocol calls and synchronous/queued capabilities.
    This router signs those calls and records them on the existing trade; the
    settlement resolver later completes queued flows.
    """

    def __init__(
        self,
        reserve_token_address: JSONHexAddress,
        epsilon=Decimal(1e-6),
        redeem_epsilon=0.025,
        simulate_redemption_with_liquidity: bool = False,
    ):
        super().__init__(
            allowed_intermediary_pairs={},
            reserve_token_address=reserve_token_address,
        )
        self.epsilon = epsilon

        # Research-only Anvil mode may ask a protocol adapter to provision a
        # proven redemption-liquidity shortfall. The adapter must disclose the
        # intervention and the unchanged redemption still has to succeed and
        # pass normal receipt analysis.
        self.simulate_redemption_with_liquidity = simulate_redemption_with_liquidity

        # Vault redemptions can be very gas heavy when the vault pulls liquidity
        # back from its underlying markets on withdraw. Measured worst case so
        # far: IPOR Autopilot USDC Morpho on Base spends 10,489,529 gas on
        # redeem() while its PlasmaVault requests liquidity from Morpho market
        # fuses. At the previous 10,000,000 limit that redemption ran out of gas
        # and surfaced as OpenZeppelin FailedInnerCall() (0x1425ea42), which
        # looks like a vault liquidity failure but is purely our own cap.
        # Base enforces a per-transaction gas cap of 16,777,216, so stay below
        # it while leaving headroom above the measured worst case.
        #
        # This is only the fallback limit for a manager call. Where ordered
        # simulation is available, measured limits replace it, because the
        # node requires the wallet to hold this limit times the fee cap:
        # see :py:mod:`tradeexecutor.ethereum.vault.gas_preflight`.
        self.vault_interaction_gas_limit = 15_000_000

        # 2.5% is the maximum relative difference for redeeming vault shares,
        # when checking onchain balance vs our internal accounting
        self.redeem_epsilon = redeem_epsilon
        self.token_cache: TokenDiskCache | None = None

        #: Flows prepared and gas-checked before their trades started, by trade id.
        #:
        #: Filled by :py:meth:`prepare_trade_before_execution` and consumed by
        #: :py:meth:`deposit_or_redeem` within the same execution cycle.
        self.prepared_flows: dict[int, PreparedVaultFlow] = {}

    def create_routing_state(
        self,
        universe: StrategyExecutionUniverse,
        execution_details: dict
    ) -> VaultRoutingState:
        self.token_cache = execution_details.get("token_cache")
        # A flow prepared in an earlier cycle has stale gas prices and balances.
        self.prepared_flows.clear()
        return VaultRoutingState(
            tx_builder=execution_details["tx_builder"],
            strategy_universe=cast(TradingStrategyUniverse, universe),
            token_cache=self.token_cache,
        )

    def perform_preflight_checks_and_logging(self,
        pair_universe: PandasPairUniverse):
        """"Checks the integrity of the routing.

        - Called from check-wallet to see our routing and balances are good
        """
        logger.info("Routing details")
        self.reserve_asset_logging(pair_universe)

    def prepare_trade_before_execution(
        self,
        state: State,
        routing_state: VaultRoutingState,
        trade: TradeExecution,
    ) -> str | None:
        """Prepare and gas-check a vault trade before it reserves capital.

        Execution calls this before the trade starts. A trade the gas wallet
        cannot pay for is refused here, so it is expired with no signed
        transaction rather than left started or half-broadcast.
        The prepared flow is kept for :py:meth:`deposit_or_redeem`.

        :param state: Authoritative executor portfolio state.
        :param routing_state: Transaction builder for the trade's chain.
        :param trade: Planned vault trade about to start.
        :return: Refusal reason, or ``None`` to proceed.
        """
        try:
            prepared = self.prepare_vault_flow(state, routing_state, trade)
        except VaultGasPreflightRefused as refusal:
            trade.other_data["vault_gas_preflight"] = refusal.plan.as_dict()
            logger.warning("Vault trade #%s refused before execution: %s", trade.trade_id, refusal)
            return str(refusal)
        self.prepared_flows[trade.trade_id] = prepared
        return None

    def deposit_or_redeem(
        self,
        state: State,
        routing_state: VaultRoutingState,
        trade: TradeExecution,
    ) -> list[BlockchainTransaction]:
        """Sign a manager-owned deposit or redemption on the existing trade.

        Use the flow prepared before the trade started, unless the trade amount
        or signer changed since then, otherwise prepare it now.

        :param state: Authoritative executor portfolio state.
        :param routing_state: Chain-aware transaction builder and universe.
        :param trade: Existing trade receiving signed calls and ticket metadata.
        :return: Signed transactions for this manager request.
        :raises IncompatibleDepositAsset: If input or payout needs conversion.
        :raises VaultGasPreflightRefused: If the gas wallet cannot pay for the
            calls. Nothing has been signed.
        """
        prepared = self.prepared_flows.pop(trade.trade_id, None)
        if prepared is not None and not prepared.is_current(trade, routing_state.tx_builder):
            logger.info(
                "Preparing vault trade #%s again: its amount, chain or gas wallet changed after the preflight",
                trade.trade_id,
            )
            prepared = None
        if prepared is None:
            prepared = self.prepare_vault_flow(state, routing_state, trade)
        return self._sign_vault_flow(routing_state.tx_builder, trade, prepared)

    def prepare_vault_flow(
        self,
        state: State,
        routing_state: VaultRoutingState,
        trade: TradeExecution,
    ) -> PreparedVaultFlow:
        """Build a deposit or redemption's calls and choose their gas limits, without signing.

        Resolve the execution adapter and use its request and approval
        interfaces. The funded input and native payout must match the reserve
        unless a verified conversion is implemented. The calls are then sized
        by ordered simulation, see :py:mod:`tradeexecutor.ethereum.vault.gas_preflight`.

        :param state: Authoritative executor portfolio state.
        :param routing_state: Chain-aware transaction builder and universe.
        :param trade: Trade receiving preflight metadata.
        :return: Unsigned calls with a gas plan the gas wallet can pay for.
        :raises IncompatibleDepositAsset: If input or payout needs conversion.
        :raises VaultGasPreflightRefused: If the gas wallet cannot pay for the calls.
        """

        assert isinstance(state, State)
        assert isinstance(routing_state, VaultRoutingState)

        assert trade.is_vault(), "Vault only supports vault trades"
        assert trade.slippage_tolerance, "TradeExecution.slippage_tolerance must be set"

        reserve_asset = routing_state.strategy_universe.get_reserve_asset()

        # Cross-chain vault trades use the satellite chain's reserve token
        # (e.g. Base USDC) which differs from the home chain reserve (Arb USDC).
        # The on-chain deposit uses the vault's own denomination_token regardless.
        if trade.pair.quote.chain_id == reserve_asset.chain_id:
            assert trade.pair.quote.address in self.allowed_intermediary_pairs or trade.pair.quote.address == self.reserve_token_address, f"Unsupported quote token: {trade.pair}: {trade.pair.quote.address}, our reserve is {self.reserve_token_address}"

        tx_builder = routing_state.tx_builder
        web3 = tx_builder.web3
        address = HexAddress(tx_builder.get_token_delivery_address())

        target_vault = get_vault_for_pair(
            web3,
            trade.pair,
            token_cache=routing_state.token_cache,
        )

        funding_asset = reserve_asset.address if target_vault.chain_id == reserve_asset.chain_id else USDC_NATIVE_TOKEN.get(target_vault.chain_id)
        if funding_asset is None or target_vault.denomination_token.address_lower != funding_asset.lower():
            raise IncompatibleDepositAsset(
                f"Vault withdrawal asset differs from the funded reserve: payout {target_vault.denomination_token.symbol} "
                f"({target_vault.denomination_token.address}), funded token {funding_asset or '<missing>'}; "
                "verify an existing spot conversion route before trading this vault",
                selected_asset=funding_asset,
                accepted_assets=[(target_vault.denomination_token.symbol, target_vault.denomination_token.address)],
            )

        if trade.is_buy():
            token_in = reserve_asset
            token_out = trade.pair.base
            swap_amount = trade.get_planned_reserve()
        else:
            token_in = trade.pair.base
            token_out = reserve_asset
            # Sells have a negative planned quantity, but redemption requests
            # take a positive share amount.
            swap_amount = -trade.planned_quantity

            onchain_share_token = target_vault.share_token
            onchain_balance = onchain_share_token.fetch_balance_of(address)

            portfolio: Portfolio = state.portfolio
            position = portfolio.get_position_by_id(trade.position_id)
            share_token = trade.pair.base

            logger.info(
                "Vault redeem. Position quantity %s, trade quantity %s, onchain balance %s, position planned quantity %s",
                position.get_quantity(),
                trade.planned_quantity,
                onchain_balance,
                position.get_quantity(planned=True),
            )
            redemption_preflight = {
                "position_quantity": str(position.get_quantity()),
                "position_planned_quantity": str(position.get_quantity(planned=True)),
                "planned_share_amount": str(swap_amount),
                "planned_raw_shares": str(
                    onchain_share_token.convert_to_raw(swap_amount)
                ),
                "custody_address": address,
                "share_token_address": target_vault.share_token.address,
                "custody_share_balance": str(onchain_balance),
                "custody_raw_share_balance": str(
                    onchain_share_token.convert_to_raw(onchain_balance)
                ),
                "reconciliation_epsilon": self.redeem_epsilon,
            }
            try:
                reconciled_amount = reconcile_vault_redemption_amount(
                    swap_amount,
                    onchain_balance,
                    epsilon=self.redeem_epsilon,
                )
            except Exception as error:
                redemption_preflight["reconciliation_error_type"] = (
                    f"{error.__class__.__module__}.{error.__class__.__qualname__}"
                )
                redemption_preflight["reconciliation_error"] = str(error)
                trade.other_data["vault_redemption_preflight"] = redemption_preflight
                raise
            redemption_preflight["reconciled_share_amount"] = str(reconciled_amount)
            redemption_preflight["reconciled_raw_shares"] = str(
                onchain_share_token.convert_to_raw(reconciled_amount)
            )
            trade.other_data["vault_redemption_preflight"] = redemption_preflight
            if reconciled_amount < swap_amount:
                relative_shortfall = (swap_amount - onchain_balance) / swap_amount
                logger.warning(
                    "Vault trade %s, position %s, share token %s, has a small relative difference in onchain balance: %f, planned quantity: %s, onchain balance: %s, automatically rounding, epsilon is %f",
                    trade.trade_id,
                    position,
                    share_token,
                    relative_shortfall,
                    trade.planned_quantity,
                    onchain_balance,
                    self.redeem_epsilon,
                )
                swap_amount = reconciled_amount
            else:
                logger.info(
                    "Onchain balance covers the planned shares to redeem: planned %s, onchain %s",
                    swap_amount,
                    onchain_balance,
                )

        logger.info(
            "Preparing vault flow %s -> %s, amount %s (%s), slippage tolerance %f",
            token_in.token_symbol,
            token_out.token_symbol,
            swap_amount,
            token_in.convert_to_decimal(swap_amount),
            trade.slippage_tolerance,
        )

        deposit_manager = target_vault.get_deposit_manager()

        # The manager owns protocol-specific amount checks and request calls for
        # both synchronous and asynchronous flows.  In particular, this keeps
        # cSigma's owner-specific immediate-redemption capacity check intact.
        if trade.is_buy():
            request = deposit_manager.create_deposit_request(
                owner=address,
                amount=swap_amount,
                check_enough_token=False,
            )
            is_async = not deposit_manager.has_synchronous_deposit()
            direction = "deposit"
        else:
            # We assume a redemption is filled in full. Some protocols are
            # partial-fill: cSigma pays out whatever its reserve covers now and
            # queues the remainder as an off-chain FIFO "pending position" that
            # keeps earning yield (see cSigma's withdraw-flow design doc). We do
            # not model that split, so a partially fillable redemption is either
            # refused by the adapter preflight or reverts on chain.
            # TODO: model partial fills for cSigma-style reserve-limited pools —
            # redeem the reserve-covered portion and track the queued remainder
            # instead of treating the redemption as all-or-nothing.
            try:
                request = deposit_manager.create_redemption_request(
                    owner=address,
                    shares=swap_amount,
                )
            except VaultFlowUnavailable as error:
                if not self.simulate_redemption_with_liquidity or not is_anvil(target_vault.web3):
                    raise
                raw_shares = target_vault.share_token.convert_to_raw(swap_amount)
                try:
                    intervention = deposit_manager.force_redemption_liquidity(
                        address,
                        raw_shares,
                        error,
                    )
                except UnsupportedVaultSimulation:
                    raise error
                request = deposit_manager.create_redemption_request(
                    owner=address,
                    raw_shares=raw_shares,
                )
                trade.other_data.setdefault("vault_interventions", []).append(
                    intervention.as_dict()
                )
            redemption_preflight = trade.other_data.get("vault_redemption_preflight")
            if redemption_preflight is not None:
                redemption_preflight["manager_request_raw_shares"] = str(
                    request.raw_shares
                )
            is_async = request.requires_settlement or not deposit_manager.has_synchronous_redemption()
            if request.requires_settlement:
                # Request-level staging is already publicly finishable. The EVM
                # execution model sweeps it after parsing, before account checks.
                trade.other_data["vault_settlement_immediate"] = True
            direction = "redeem"

        calls: list[PlannedVaultCall] = []

        if direction == "redeem":
            trade.other_data["vault_redemption_preflight"].update(request.get_preflight_data())

        if trade.is_buy():
            # eth-defi owns the approval-insertion rule so that the decision-time
            # guard check (fetch_deposit_admission) validates exactly these calls.
            # A manager-supplied approval keeps its request ordinal.
            for deposit_call in assemble_deposit_calls(target_vault, deposit_manager, request, swap_amount):
                if deposit_call.is_input_approval:
                    calls.append(PlannedVaultCall(
                        contract=target_vault.denomination_token.contract,
                        function=deposit_call.function,
                        role="vault_approval",
                        request_ordinal=None,
                        fallback_gas_limit=500_000,
                    ))
                else:
                    calls.append(PlannedVaultCall(
                        contract=_get_contract_for_vault_function(target_vault, deposit_call.function),
                        function=deposit_call.function,
                        role="vault_request",
                        request_ordinal=deposit_call.request_ordinal,
                        fallback_gas_limit=self.vault_interaction_gas_limit,
                    ))
        else:
            for ordinal, function in enumerate(request.funcs):
                calls.append(PlannedVaultCall(
                    contract=_get_contract_for_vault_function(target_vault, function),
                    function=function,
                    role="vault_request",
                    request_ordinal=ordinal,
                    fallback_gas_limit=self.vault_interaction_gas_limit,
                ))

        # Size every call by simulating them in order, because a request can
        # depend on the approval before it, and refuse before signing if the
        # gas wallet cannot pay the upfront cost the node checks.
        # Batch execution prepares every trade before signing any, so earlier
        # unsigned trades of the same gas wallet compete for its balance.
        gas_wallet = tx_builder.get_gas_wallet_address().lower()
        committed_wei = sum(
            flow.gas_plan.required_wei
            for flow in self.prepared_flows.values()
            if flow.gas_plan.chain_id == tx_builder.chain_id and flow.gas_plan.gas_wallet.lower() == gas_wallet
        )
        gas_plan = plan_vault_transaction_gas(tx_builder, calls, committed_wei=committed_wei)
        trade.other_data["vault_gas_preflight"] = gas_plan.as_dict()

        return PreparedVaultFlow(
            planned_amount=_get_planned_vault_amount(trade),
            direction=direction,
            is_async=is_async,
            owner=address,
            amount=swap_amount,
            request=request,
            deposit_manager=deposit_manager,
            target_vault=target_vault,
            calls=calls,
            gas_plan=gas_plan,
        )

    def _sign_vault_flow(
        self,
        tx_builder: TransactionBuilder,
        trade: TradeExecution,
        prepared: PreparedVaultFlow,
    ) -> list[BlockchainTransaction]:
        """Sign the prepared calls with their planned limits and fee caps, and persist request identity.

        Every call is signed with the fee caps the gas plan checked against
        the gas wallet balance.

        :param tx_builder: Builder for the trade's chain, as used during setup.
        :param trade: Trade receiving the signed transactions and ticket metadata.
        :param prepared: Unsigned calls and their gas plan.
        :return: Signed transactions in sending order.
        """
        gas_plan = prepared.gas_plan
        request = prepared.request
        direction = prepared.direction

        txs: list[BlockchainTransaction] = []
        for call, gas_limit in zip(prepared.calls, gas_plan.gas_limits):
            if gas_plan.verified:
                gas_kwargs = {"total_gas_limit": gas_limit}
            else:
                # The builder adds its own wrapper overhead to a fixed limit.
                gas_kwargs = {"gas_limit": call.fallback_gas_limit}
            tx = tx_builder.sign_transaction(
                contract=call.contract,
                args_bound_func=call.function,
                gas_price_suggestion=gas_plan.gas_price_suggestion,
                asset_deltas=[],
                notes=trade.notes,
                **gas_kwargs,
            )
            _mark_vault_transaction(
                tx,
                role=call.role,
                request_ordinal=call.request_ordinal,
            )
            txs.append(tx)

        if not prepared.is_async:
            return txs

        # Persist request identity and reconstruction inputs.  The transaction
        # indices and roles survive a re-sign; the hashes do not define identity.
        address = prepared.owner
        trade.other_data["vault_async_flow"] = True
        trade.other_data["vault_direction"] = direction
        trade.other_data["vault_owner_address"] = address
        trade.other_data["vault_request_tx_count"] = len(request.funcs)
        trade.other_data["vault_initial_tx_count"] = len(txs)
        trade.other_data["vault_request_transaction_indices"] = list(
            range(len(txs) - len(request.funcs), len(txs))
        )
        if direction == "deposit":
            trade.other_data["vault_raw_amount"] = str(request.raw_amount)
            trade.other_data["vault_deposit_amount"] = str(prepared.amount)
            try:
                settles_at = prepared.deposit_manager.get_deposit_delay_over(address)
            except Exception as error:
                logger.warning(
                    "Could not estimate vault deposit settlement time for %s: %s",
                    prepared.target_vault.vault_address,
                    error,
                )
                settles_at = None
            trade.other_data["vault_settlement_estimated_at"] = (
                settles_at.isoformat() if settles_at else None
            )
        else:
            trade.other_data["vault_raw_amount"] = str(request.raw_shares)

        return txs

    def setup_trades(
        self,
        state: State,
        routing_state: VaultRoutingState,
        trades: list[TradeExecution],
        check_balances=False,
        rebroadcast=False,
    ):
        """
        See test_velvet_e2e for tests.

        Error codes:

        - Revert reason: execution reverted: custom error 0xe2f23246

        - 2Po: Enso slippage error, or out of funds
        """

        logger.info(
            "Preparing %d trades for ERC-4626 execution",
            len(trades),
        )

        for trade in trades:
            assert trade.is_vault(), f"Not a vault trade: {trade}"
            trade.blockchain_transactions = self.deposit_or_redeem(state, routing_state, trade)

    def settle_trade(
        self,
        web3: Web3,
        state: State,
        trade: TradeExecution,
        receipts: dict[HexBytes, dict],
        stop_on_execution_failure: bool = False,
    ) -> None:

        """Record mined vault evidence before making the resulting assets available.

        :py:meth:`~tradeexecutor.ethereum.execution.EthereumExecution.resolve_trades`
        delegates each confirmed trade here. Direct operations account from their
        receipts; queued or staged requests instead persist a ticket for the normal
        settlement resolver. A paid recovery must be recorded before its finish.

        :param web3: Connection for the chain on which these transactions were mined.
        :param state: Portfolio state to update with the receipt or pending ticket.
        :param trade: Deposit or redemption whose signed transaction records identify the calls.
        :param receipts: Mined receipts keyed by binary transaction hash.
        :param stop_on_execution_failure: Raise on a failed transaction instead of only recording it.
        :return: None; mutate the trade and portfolio through their existing state lifecycle.
        """
        vault = get_vault_for_pair(
            web3,
            trade.pair,
            token_cache=self.token_cache,
        )
        logger.info(f"Settling vault trade: #{trade.trade_id} for {vault}")

        # Async vault flow — parse request event and mark as pending settlement
        if trade.other_data.get("vault_async_flow"):
            deposit_manager = vault.get_deposit_manager()
            direction = trade.other_data.get("vault_direction", "deposit" if trade.is_buy() else "redeem")
            owner_address = HexAddress(trade.other_data["vault_owner_address"])

            if direction == "deposit":
                # Mined deposits have already changed owner balances and admission.
                # Managers with request-sensitive preflights override this hook.
                deposit_request = deposit_manager.create_deposit_request_for_analysis(
                    owner=owner_address,
                    raw_amount=int(trade.other_data["vault_raw_amount"]),
                )
                request_transactions = get_async_vault_request_transactions(
                    trade,
                    request_function_count=len(deposit_request.funcs),
                )
                parse_request = deposit_request.parse_deposit_transaction
            else:
                # Parsing mined requests must not repeat admission against
                # post-request state (shares may already be escrowed).
                redemption_request = deposit_manager.create_redemption_request_for_analysis(
                    owner=owner_address,
                    raw_shares=int(trade.other_data["vault_raw_amount"]),
                )
                request_transactions = get_async_vault_request_transactions(
                    trade,
                    request_function_count=len(redemption_request.funcs),
                )
                redemption_request.restore_preflight_data(trade.other_data.get("vault_redemption_preflight", {}))
                parse_request = redemption_request.parse_redeem_transaction

            request_receipts: list[dict] = []
            for request_transaction in request_transactions:
                try:
                    request_receipt = receipts[HexBytes(request_transaction.tx_hash)]
                except KeyError as e:
                    raise KeyError(
                        f"Could not find request hash: {request_transaction.tx_hash} in {receipts}"
                    ) from e
                request_receipts.append(request_receipt)
                if request_receipt["status"] == 0:
                    ts = get_block_timestamp(web3, request_receipt["blockNumber"])
                    report_failure(ts, state, trade, stop_on_execution_failure)
                    return

            # The final manager request call is the lifecycle timestamp. Do not
            # include a preceding token approval or infer the request by name.
            receipt = request_receipts[-1]
            ts = get_block_timestamp(web3, receipt["blockNumber"])
            tx_hashes = [HexBytes(tx.tx_hash) for tx in request_transactions]
            ticket = parse_request(tx_hashes)
            if direction == "deposit":
                ticket_data = deposit_manager.serialize_deposit_ticket(ticket)
            else:
                ticket_data = deposit_manager.serialize_redemption_ticket(ticket)
            refresh_vault_settlement_estimate(
                trade,
                deposit_manager,
                ticket,
                direction,
            )

            state.mark_vault_settlement_pending(ts, trade, ticket_data)
            # Retain mined evidence before halting on an unsupported request.
            if direction == "redeem":
                validate_single_redemption_ticket(ticket_data)
            logger.info(
                "Vault trade #%d marked as settlement pending (direction=%s, ticket=%s)",
                trade.trade_id, direction, ticket_data,
            )
            return

        # New manager-owned requests have an explicit role even for a
        # synchronous flow.  This allows a specialised manager to use a
        # non-standard function name without teaching the global swap selector
        # list about its protocol.  Keep selector discovery for legacy trades.
        request_transactions = [
            tx
            for tx in trade.blockchain_transactions
            if (tx.other or {}).get("vault_transaction_role") == "vault_request"
        ]
        swap_tx = request_transactions[-1] if request_transactions else get_swap_transactions(trade)

        try:
            receipt = receipts[HexBytes(swap_tx.tx_hash)]
        except KeyError as e:
            raise KeyError(f"Could not find hash: {swap_tx.tx_hash} in {receipts}") from e

        ts = get_block_timestamp(web3, receipt["blockNumber"])

        # Synchronous vault flow — analyse the deposit/redeem result
        direction = "deposit" if trade.is_buy() else "redeem"

        if receipt["status"] == 0:
            report_failure(ts, state, trade, stop_on_execution_failure)
            return

        deposit_manager = vault.get_deposit_manager()
        manager_analyser = (
            type(deposit_manager).analyse_deposit
            if direction == "deposit"
            else type(deposit_manager).analyse_redemption
        )
        generic_analyser = (
            ERC4626DepositManager.analyse_deposit
            if direction == "deposit"
            else ERC4626DepositManager.analyse_redemption
        )
        if manager_analyser is generic_analyser:
            # The generic manager requires a ticket to identify a GuardV0
            # wrapper. Synchronous executor trades do not persist one yet.
            # Keep its existing guarded-wrapper analyser until eth-defi exposes
            # ticket-free support for this specific compatibility path.
            try:
                result = analyse_4626_flow_transaction(
                    vault=vault,
                    tx_hash=swap_tx.tx_hash,
                    tx_receipt=receipt,
                    direction=direction,
                    hot_wallet=False,
                )
            except Exception as e:
                raise VaultReceiptAnalysisError(
                    f"Failed to analyse vault tx {swap_tx.tx_hash} ({direction})"
                ) from e
        else:
            try:
                if direction == "deposit":
                    result = deposit_manager.analyse_deposit(swap_tx.tx_hash, None)
                else:
                    result = deposit_manager.analyse_redemption(swap_tx.tx_hash, None)
            except Exception as e:
                raise VaultReceiptAnalysisError(
                    f"Failed to analyse vault tx {swap_tx.tx_hash} ({direction})"
                ) from e

        if isinstance(result, TradeSuccess):

            base_token_details = fetch_erc20_details(
                web3,
                trade.pair.base.checksum_address,
                cache=self.token_cache,
                chain_id=trade.pair.base.chain_id,
            )
            reserve = trade.reserve_currency

            path = result.path

            # For cross-chain vault trades the on-chain path uses the
            # satellite chain's quote token (e.g. Base USDC) whereas
            # reserve_currency is the home chain token (Arb USDC).
            expected_quote_addr = trade.pair.quote.address.lower()

            if trade.is_buy():
                assert path[0] == expected_quote_addr, f"Was expecting the route path to start with quote token {trade.pair.quote}, got path {result.path}"

                executed_reserve = result.amount_in / Decimal(10 ** reserve.decimals)
                executed_amount = result.amount_out / Decimal(10 ** base_token_details.decimals)

                price = executed_reserve / executed_amount

            else:
                assert path[0] == base_token_details.address.lower(), f"Path is {path}, base token is {base_token_details}"
                assert path[-1] == expected_quote_addr, f"Path is {path}, expected quote token {trade.pair.quote}"
                executed_amount = -result.amount_in / Decimal(10 ** base_token_details.decimals)
                executed_reserve = result.amount_out / Decimal(10 ** reserve.decimals)
                price = -executed_reserve / executed_amount

                if executed_reserve == 0:
                    raise VaultFlowUnavailable(
                        f"Vault redemption transaction {swap_tx.tx_hash} mined successfully but returned zero {reserve.token_symbol}",
                        protocol=vault.get_protocol_name(),
                        vault_address=vault.address,
                        direction="redeem",
                        phase="receipt",
                        preflight_result="redemption_zero_payout",
                        requested_raw_amount=result.amount_in,
                        available_raw_amount=0,
                    )

            assert (executed_reserve > 0) and (executed_amount != 0) and (price > 0), f"Executed amount {executed_amount}, executed_reserve: {executed_reserve}, price: {price}"

            logger.info("Executed amount: %s, executed reserve: %s, price: %s", executed_amount, executed_reserve, price)

            state.mark_trade_success(
                ts,
                trade,
                executed_price=float(price),
                executed_amount=executed_amount,
                executed_reserve=executed_reserve,
                lp_fees=0,
                native_token_price=0,  # won't fix
                cost_of_gas=float(result.get_cost_of_gas()),
            )

            slippage = trade.get_slippage()
            logger.info(f"Executed: {executed_amount} {trade.pair.base.token_symbol}, {executed_reserve} {trade.pair.quote.token_symbol}, price: {trade.executed_price}, expected reserve: {trade.planned_reserve} {trade.pair.quote.token_symbol}, slippage {slippage:.2%}")

        elif isinstance(result, DepositRedeemEventAnalysis):
            executed_reserve, executed_amount, price = convert_vault_flow_analysis(
                result,
                direction=direction,
            )
            gas_used = receipt.get("gasUsed", 0)
            gas_price = receipt.get("effectiveGasPrice", 0)

            state.mark_trade_success(
                ts,
                trade,
                executed_price=float(price),
                executed_amount=executed_amount,
                executed_reserve=executed_reserve,
                lp_fees=0,
                native_token_price=0,
                cost_of_gas=float(Decimal(gas_used) * Decimal(gas_price) / Decimal(10**18)),
            )
        elif isinstance(result, DepositRedeemEventFailure):
            raise VaultReceiptAnalysisError(
                f"Vault manager could not analyse successful {direction} {swap_tx.tx_hash}: "
                f"{result.revert_reason}"
            )
        else:
            # Trade failed
            report_failure(ts, state, trade, stop_on_execution_failure)


def get_vault_for_pair(
    web3: Web3,
    target_pair: TradingPairIdentifier,
    token_cache: "TokenDiskCache | None" = None,
) -> ERC4626Vault:
    """Get a cached Vault instance based on a trading pair.

    - Instance has a web3 connection object

    :py:meth:`VaultRouting.deposit_or_redeem` obtains current execution
    authorisation here even when an older position reuses a cached adapter.

    :param web3: Connection for the vault's execution chain.
    :param target_pair: Vault pair supplying its address and supported features.
    :param token_cache:
        Token cache for caching ERC-20 token metadata.
        If not provided, uses default cache.
    :return: Cached or newly constructed adapter with the current reviewed cap refreshed.
    """

    assert target_pair.is_vault()

    vault_address = target_pair.pool_address
    features = target_pair.get_vault_features()

    cache_key = (vault_address, id(web3))
    vault = _vault_cache.get(cache_key)
    if vault is None:
        if token_cache is None:
            token_cache = get_default_token_cache()
        if features or is_explicit_generic_erc4626_pair(target_pair):
            vault = create_vault_instance(
                web3,
                vault_address,
                features or set(),
                token_cache=token_cache,
            )
        else:
            # Autodetect features, much slower.
            vault = create_vault_instance_autodetect(
                web3,
                vault_address,
                token_cache=token_cache,
            )
        _vault_cache[cache_key] = vault

    # Refresh execution authorisation for both new and cached instances. This
    # covers old position snapshots and revocation without changing historical
    # fee/queue terms or retaining a cached cap after its rule is removed.
    vault.redemption_recovery_max_fee_bps = redemption_recovery_fee_limit(target_pair.chain_id, vault_address)
    return vault


#: In-process cache of constructed vault objects
_vault_cache = {}
