"""Execute Lighter public-pool deposits and withdrawals through the Ethereum satellite Safe.

A pool trade is one :py:class:`~tradeexecutor.state.trade.TradeExecution`
advanced through persisted phases stored in ``trade.other_data["lighter_pool"]``:

Buy
    Safe ``approve`` + ZkLighter ``deposit`` on Ethereum, wait for the Lighter
    collateral credit, sign and submit a pool mint, confirm the share holding.

Sell
    Sign and submit a pool burn, confirm the share holding, wait for released
    collateral, sign and submit a secure withdrawal, identify its exact
    withdrawal-history id, wait until it is claimable, then claim it into the
    Safe with ZkLighter ``withdrawPendingBalance``.

The upstream :py:class:`eth_defi.lighter.execution.LighterPoolExecutor`
signs, persists, submits once and reconciles every API operation. Its
``LighterOperation`` records are saved on the trade as JSON strings through
the executor's pre-broadcast state callback before submission. EVM
transactions are signed by the satellite transaction builder, saved on the
trade before broadcast and broadcast idempotently. A restart resumes from the
saved phase and reconciles the saved operation; it never signs a replacement.

The trade is marked ``vault_settlement_pending`` at its first checkpoint,
before any money moves, so a crash in any later phase and a bounded wait
that times out both leave a pending trade that the shared settlement sweep
resumes, see
:py:func:`tradeexecutor.ethereum.vault.settlement_retry.check_and_resolve_vault_settlements`.
A crash before that checkpoint leaves a ``started`` trade with nothing moved,
which ``repair`` handles like any other unbroadcast trade. Rejected burns and
withdrawals, identity mismatches, ambiguous withdrawal history and a second
trade while one is unresolved raise
:py:class:`~eth_defi.vault.deposit_redeem.VaultRequestInvariantViolation`,
which the sweep propagates instead of retrying.

A mint that Lighter refuses for lack of collateral, or that can no longer be
made once the deposit is credited, does not halt. After a check of the
account, :py:func:`resolve_refused_lighter_pool_mint` marks the trade repaired
and its USDC stays on Lighter as idle collateral for a later buy.

The Safe-owned Lighter master account is dedicated to this executor: one
writer per account and API key. A buy's budget is its total investment,
using accounted idle collateral before depositing the shortfall from the Safe;
a sell withdraws all available collateral, separating idle cash from pool PnL. See
``docs/plans/arbitrum-multi-vault-live-plan.md`` and
``deps/web3-ethereum-defi/docs/README-lighter-core-execution.md``.
"""

import datetime
import enum
import json
import logging
import time
from dataclasses import dataclass
from decimal import ROUND_DOWN, Decimal
from typing import Callable

import requests
from eth_defi.abi import get_deployed_contract
from eth_defi.compat import native_datetime_utc_now
from eth_defi.lighter.api import LIGHTER_COLLATERAL_TOLERANCE
from eth_defi.lighter.constants import LIGHTER_L1_CONTRACT, LIGHTER_POOL_LOCKUP, LIGHTER_USDC_ETHEREUM
from eth_defi.lighter.execution import (
    LighterOperation,
    LighterOperationStage,
    LighterPoolExecutor,
    LighterPoolState,
    fetch_execution_account,
    fetch_pool_state,
    fetch_withdrawals,
    prepare_pool_amount,
    prepare_pool_redemption,
    prepare_secure_withdrawal,
    wait_for_claimable_withdrawal,
    wait_for_pool_shares,
)
from eth_defi.lighter.lagoon import fetch_lighter_withdrawal_baseline, is_lighter_withdrawal_paid
from eth_defi.lighter.session import LighterSession
from eth_defi.provider.receipt import wait_for_transaction_receipt_robust
from eth_defi.token import TokenDetails, fetch_erc20_details
from eth_defi.vault.deposit_redeem import VaultRequestInvariantViolation
from hexbytes import HexBytes
from web3 import Web3
from web3.contract import Contract
from web3.exceptions import TransactionNotFound

from tradeexecutor.ethereum.lighter.lighter_pool import (
    create_lighter_pool_identity,
    create_lighter_pool_session,
    create_lighter_pool_signer,
)
from tradeexecutor.ethereum.lighter.lighter_pool_valuation import check_lighter_pool_deposit, get_lighter_pool_mint_capacity
from tradeexecutor.ethereum.lighter.idle_collateral import refresh_lighter_idle_collateral
from tradeexecutor.ethereum.lighter.lighter_routing import (
    DEFAULT_LIGHTER_DEPOSIT_TIMEOUT_SECONDS,
    LIGHTER_APPROVAL_GAS_LIMIT,
    LIGHTER_DEPOSIT_GAS_LIMIT,
    LIGHTER_WITHDRAWAL_CLAIM_GAS_LIMIT,
    LighterKeyManagement,
    estimate_lighter_gas_limit,
)
from tradeexecutor.ethereum.tx import TransactionBuilder
from tradeexecutor.exchange_account.lighter_operator import LighterOperatorRecord
from tradeexecutor.state.blockhain_transaction import BlockchainTransaction
from tradeexecutor.state.identifier import AssetIdentifier
from tradeexecutor.state.repair import RepairAborted, repair_rejected_lighter_pool_mint
from tradeexecutor.state.state import State
from tradeexecutor.state.trade import TradeExecution, TradeStatus
from tradeexecutor.strategy.routing import RoutingModel, RoutingState
from tradeexecutor.strategy.trading_strategy_universe import TradingStrategyUniverse


logger = logging.getLogger(__name__)

#: ``trade.other_data`` key holding the pool lifecycle evidence.
LIGHTER_POOL_TRADE_DATA = "lighter_pool"

#: Default bound for one API operation to execute on the sequencer.
DEFAULT_LIGHTER_POOL_OPERATION_TIMEOUT_SECONDS = 5 * 60

#: Default bound for collateral released by a burn to become available.
DEFAULT_LIGHTER_POOL_COLLATERAL_TIMEOUT_SECONDS = 5 * 60

#: Polling interval for Lighter reads.
DEFAULT_LIGHTER_POOL_POLL_SECONDS = 5.0

#: Wait after a pool buy before its shares can be burned: Lighter's public-pool
#: lockup plus a margin for clock skew. Measured from the executor's own
#: execution time of the buy, so a resumed sell needs no Lighter read to wait.
LIGHTER_POOL_EXIT_LOCKUP = LIGHTER_POOL_LOCKUP + datetime.timedelta(seconds=30)

#: Fraction of a pool purchase budget left unspent when sizing the mint.
#:
#: A mint signs a number of shares, not a USDC amount, so a rise in the pool's
#: share value before the sequencer executes it makes the mint cost more. On
#: 2026-12-29 trade #119 of the DeFi Ecosystem vault left 0.0035% spare, and
#: Lighter refused it with "not enough collateral".
#:
#: Judge the value from live trades: ``share_value_drift`` in the saved
#: ``mint_result`` is how far the share value moved between sizing and
#: execution. See ``docs/lagoon-lighter-deployment.md``.
DEFAULT_LIGHTER_POOL_DEPOSIT_TOLERANCE = Decimal("0.005")

#: Highest accepted tolerance, to catch a percentage passed as a fraction.
MAX_LIGHTER_POOL_DEPOSIT_TOLERANCE = Decimal("0.05")

#: Lighter response codes that prove a mint was refused without executing.
#:
#: Upstream marks every unsuccessful response as rejected, including an
#: invalid nonce, so add a code only after it has been observed and understood.
#: 21301 is "not enough collateral".
LIGHTER_SKIPPABLE_MINT_REJECTION_CODES = frozenset({21301})


class LighterMintNotPossible(Exception):
    """The pool cannot take a funded purchase; nothing was signed."""


class LighterPoolPhase(enum.StrEnum):
    """Last durably established step of a pool trade."""

    #: Trade started, no external action yet.
    started = "started"
    #: Buy: Safe approve and deposit are signed and saved.
    deposit_signed = "deposit_signed"
    #: Buy: the deposit is mined on Ethereum.
    deposit_mined = "deposit_mined"
    #: Buy: Lighter credited the collateral; mint next.
    collateral_credited = "collateral_credited"
    #: Buy: the mint was refused; the USDC stays on Lighter and the trade is repaired.
    mint_rejected = "mint_rejected"
    #: Sell: burn next, or reconcile the saved burn.
    burn = "burn"
    #: Sell: shares burned; wait for collateral to become available.
    burned = "burned"
    #: Sell: secure withdrawal next, or reconcile the saved one.
    withdraw = "withdraw"
    #: Sell: exact withdrawal identified; wait until claimable.
    withdraw_submitted = "withdraw_submitted"
    #: Sell: Safe claim next, or confirm the saved claim.
    claim = "claim"
    #: All evidence recorded; accounting can complete.
    complete = "complete"


@dataclass(slots=True)
class LighterPoolContext:
    """Per-call execution dependencies on the Ethereum custody chain."""

    #: Ethereum connection.
    web3: Web3
    #: Satellite Safe transaction builder.
    tx_builder: TransactionBuilder
    #: Ethereum Safe owning the Lighter account.
    safe_address: str
    #: Native Ethereum USDC.
    usdc: TokenDetails
    #: ZkLighter L1 contract.
    zk: Contract
    #: Lighter API session.
    session: LighterSession
    #: Owner-only master account signer record.
    operator: LighterOperatorRecord


class LighterPoolRoutingState(RoutingState):
    """Per-cycle objects for Lighter pool routing.

    :param universe:
        Trading universe.
    :param execution_details:
        Transaction builder, swapped to the Ethereum satellite builder by
        :py:class:`~tradeexecutor.strategy.generic.generic_router.GenericRouting`
        while ``setup_trades()`` runs.
    """

    def __init__(self, universe: TradingStrategyUniverse, execution_details: dict):
        super().__init__(universe)
        self.tx_builder = execution_details["tx_builder"]
        self.token_cache = execution_details.get("token_cache")


def get_lighter_pool_trade_data(trade: TradeExecution) -> dict | None:
    """Return a pool trade's saved lifecycle evidence, if it has started.

    :param trade:
        Lighter pool trade.
    :return:
        Mutable evidence dict, or ``None``.
    """
    return trade.other_data.get(LIGHTER_POOL_TRADE_DATA)


class LighterPoolRouting(RoutingModel):
    """Run Lighter pool trades through the Ethereum satellite Safe and the Lighter API.

    :param reserve_token_address:
        Ethereum native USDC.
    :param key_management:
        CLI-parsed Lighter API keys and wait settings.
    :param session:
        Lighter API session shared with pricing.
    :param lighter_contract:
        ZkLighter L1 contract on Ethereum.
    :param deposit_timeout:
        Bound for a mined deposit to be credited on Lighter.
    :param operation_timeout:
        Bound for one API operation to execute.
    :param collateral_timeout:
        Bound for burned collateral to become available.
    :param poll_interval:
        Lighter polling interval.
    :param deposit_tolerance:
        Fraction of each purchase budget left unspent when sizing the mint,
        see :py:data:`DEFAULT_LIGHTER_POOL_DEPOSIT_TOLERANCE`.
    """

    def __init__(
        self,
        reserve_token_address: str = LIGHTER_USDC_ETHEREUM,
        *,
        key_management: LighterKeyManagement | None = None,
        session: LighterSession | None = None,
        lighter_contract: str = LIGHTER_L1_CONTRACT,
        deposit_timeout: float = DEFAULT_LIGHTER_DEPOSIT_TIMEOUT_SECONDS,
        operation_timeout: float = DEFAULT_LIGHTER_POOL_OPERATION_TIMEOUT_SECONDS,
        collateral_timeout: float = DEFAULT_LIGHTER_POOL_COLLATERAL_TIMEOUT_SECONDS,
        poll_interval: float = DEFAULT_LIGHTER_POOL_POLL_SECONDS,
        hypersync_api_key: str | None = None,
        deposit_tolerance: Decimal = DEFAULT_LIGHTER_POOL_DEPOSIT_TOLERANCE,
    ):
        super().__init__({}, reserve_token_address.lower())
        assert deposit_tolerance.is_finite() and 0 <= deposit_tolerance <= MAX_LIGHTER_POOL_DEPOSIT_TOLERANCE, f"Lighter pool deposit tolerance must be a fraction from 0 to {MAX_LIGHTER_POOL_DEPOSIT_TOLERANCE}, got {deposit_tolerance}"
        self.deposit_tolerance = deposit_tolerance
        self.key_management = key_management or LighterKeyManagement()
        self.session = session
        self.hypersync_api_key = hypersync_api_key
        self.lighter_contract = Web3.to_checksum_address(lighter_contract)
        self.deposit_timeout = deposit_timeout
        self.operation_timeout = operation_timeout
        self.collateral_timeout = collateral_timeout
        self.poll_interval = poll_interval

    # ----- Routing model interface -----

    def create_routing_state(self, universe: TradingStrategyUniverse, execution_details: object) -> LighterPoolRoutingState:
        assert isinstance(execution_details, dict)
        return LighterPoolRoutingState(universe, execution_details)

    def needs_sequential_trade_execution(self, trades: list[TradeExecution]) -> bool:
        """Pool trades share one Lighter account and API-key nonce."""
        return True

    def get_sequential_trade_execution_reason(self, trades: list[TradeExecution]) -> str:
        return "Lighter pool trades share one Safe-owned account and API-key nonce"

    def check_trade_before_execution(self, trade: TradeExecution) -> str | None:
        """Expire a pool buy before cash is reserved if the pool cannot take it.

        :param trade:
            Planned trade.
        :return:
            Reason the buy cannot execute, or ``None``.
        """
        if not trade.is_buy():
            return None
        pool = fetch_pool_state(self.get_session(), trade.pair.get_lighter_pool_index())
        return check_lighter_pool_mint(pool, trade.planned_reserve, trade.reserve_currency, self.deposit_tolerance)

    def setup_trades(
        self,
        state: State,
        routing_state: LighterPoolRoutingState,
        trades: list[TradeExecution],
        check_balances: bool = False,
        rebroadcast: bool = False,
    ) -> None:
        """Advance each pool trade as far as its bounded waits allow.

        :param check_balances:
            Unused; the Lighter account and Safe balances are verified by phase.
        :param rebroadcast:
            Unused; saved transactions are always rebroadcast idempotently.
        """
        for trade in trades:
            assert trade.pair.is_lighter_pool(), f"Not a Lighter pool trade: {trade}"
            self.advance_trade(state, trade, routing_state.tx_builder)

    def settle_trade(
        self,
        web3: Web3,
        state: State,
        trade: TradeExecution,
        receipts: dict,
        stop_on_execution_failure: bool = False,
    ) -> None:
        """Complete accounting from saved evidence, or leave the trade pending.

        Called directly by sequential execution after ``setup_trades()``,
        because pool phases broadcast their own transactions.

        :param web3:
            Unused; evidence was verified on the custody chain.
        :param receipts:
            Unused; see above.
        :param stop_on_execution_failure:
            Unused; failures halt with an exception.
        """
        self.finalise_trade(state, trade)

    # ----- Lifecycle -----

    def get_session(self) -> LighterSession:
        """Return the Lighter API session."""
        if self.session is None:
            self.session = create_lighter_pool_session()
        return self.session

    def create_context(self, tx_builder: TransactionBuilder) -> LighterPoolContext:
        """Bind the Ethereum satellite builder and operator record.

        :param tx_builder:
            Builder signing for the Ethereum Safe that owns the Lighter account.
        :return:
            Execution dependencies.
        """
        operator = self.key_management.operator_record
        if operator is None:
            raise RuntimeError("Lighter pool execution requires the operator record passed with --lighter-operator-record-file")
        web3 = tx_builder.web3
        assert web3.eth.chain_id == 1, f"Lighter pool custody is on Ethereum, got chain {web3.eth.chain_id}"
        safe_address = Web3.to_checksum_address(tx_builder.get_token_delivery_address())
        if safe_address.lower() != operator.safe_address.lower():
            raise VaultRequestInvariantViolation(f"Lighter operator record belongs to Safe {operator.safe_address}, but the Ethereum satellite Safe is {safe_address}")
        return LighterPoolContext(
            web3=web3,
            tx_builder=tx_builder,
            safe_address=safe_address,
            usdc=fetch_erc20_details(web3, LIGHTER_USDC_ETHEREUM),
            zk=get_deployed_contract(web3, "lighter/ZkLighter.json", self.lighter_contract),
            session=self.get_session(),
            operator=operator,
        )

    def advance_trade(self, state: State, trade: TradeExecution, tx_builder: TransactionBuilder) -> bool:
        """Run the remaining phases of one pool trade.

        :param state:
            Strategy state owning the trade.
        :param trade:
            Started, broadcasted or pending pool trade.
        :param tx_builder:
            Ethereum satellite transaction builder.
        :return:
            ``True`` when no phase remains, ``False`` when a bounded wait timed out.
        """
        ctx = self.create_context(tx_builder)
        data = trade.other_data.get(LIGHTER_POOL_TRADE_DATA)
        if data is None:
            data = {
                "direction": "buy" if trade.is_buy() else "sell",
                "phase": LighterPoolPhase.started.value,
                "pool_index": trade.pair.get_lighter_pool_index(),
                "account_index": ctx.operator.account_index,
                "safe_address": ctx.safe_address,
                "operations": {},
            }
            trade.other_data[LIGHTER_POOL_TRADE_DATA] = data
        else:
            assert data["account_index"] == ctx.operator.account_index and data["safe_address"].lower() == ctx.safe_address.lower(), (
                f"Lighter pool trade #{trade.trade_id} belongs to account {data['account_index']} and Safe {data['safe_address']}; "
                "the configured operator record differs. Halt and inspect custody."
            )
        if data["phase"] == LighterPoolPhase.started:
            competing = [
                other.trade_id
                for position in state.portfolio.get_all_positions()
                for other in position.trades.values()
                if other.trade_id != trade.trade_id
                and other.pair.is_lighter_pool()
                and other.get_status() not in {TradeStatus.failed, TradeStatus.repaired}
                and (other_data := get_lighter_pool_trade_data(other)) is not None
                and other_data["phase"] != LighterPoolPhase.complete
            ]
            if competing:
                # One writer per account: the nonce and collateral of an
                # unresolved operation must not be touched by another trade.
                raise VaultRequestInvariantViolation(f"Lighter pool trade #{trade.trade_id} cannot start while trades {competing} on account {ctx.operator.account_index} are unresolved")
        signer = create_lighter_pool_signer(ctx.operator)
        for observation in state.portfolio.lighter_idle_collateral.values():
            observation.valid = False
        try:
            if trade.is_buy():
                self._advance_buy(state, trade, ctx, data, signer)
            else:
                self._advance_sell(state, trade, ctx, data, signer)
        except TimeoutError as error:
            # A bounded wait is not a failure: the shared sweep resumes it.
            logger.warning("Lighter pool trade #%d waits in phase %s: %s", trade.trade_id, data["phase"], error)
            self.checkpoint_state()
            return False
        finally:
            signer.close()
        self.checkpoint_state()
        return data["phase"] in {LighterPoolPhase.complete, LighterPoolPhase.mint_rejected}

    def finalise_trade(self, state: State, trade: TradeExecution) -> None:
        """Mark a completed pool trade successful, a refused mint repaired, or the trade pending.

        :param state:
            Strategy state.
        :param trade:
            Pool trade after :py:meth:`advance_trade`.
        """
        data = get_lighter_pool_trade_data(trade)
        assert data is not None, f"Lighter pool trade #{trade.trade_id} has no lifecycle evidence"
        now = native_datetime_utc_now()
        if data["phase"] == LighterPoolPhase.mint_rejected:
            try:
                resolve_refused_lighter_pool_mint(state, trade, self.get_session(), data["account_index"], data["safe_address"], self.checkpoint_state)
            except (TimeoutError, requests.RequestException) as error:
                # Nothing was changed: the shared sweep tries again.
                logger.warning("Lighter pool trade #%d waits for an account read before its refused mint is repaired: %s", trade.trade_id, type(error).__name__)
            return
        if data["phase"] != LighterPoolPhase.complete:
            self._mark_pending(state, trade, data)
            logger.info("Lighter pool trade #%d remains pending in phase %s", trade.trade_id, data["phase"])
            return

        if trade.get_status() == TradeStatus.started:
            state.mark_broadcasted(now, trade)
        trade.vault_settlement_pending_at = None
        if trade.is_buy():
            executed_quantity = Decimal(data["executed_shares"])
            executed_reserve = Decimal(data.get("invested_usdc", str(trade.planned_reserve)))
        else:
            executed_quantity = -Decimal(data["burned_shares"])
            executed_reserve = Decimal(data["claimed_usdc"]) - Decimal(data.get("idle_swept", "0"))
        assert executed_quantity != 0 and executed_reserve > 0
        state.mark_trade_success(
            now,
            trade,
            executed_price=float(executed_reserve / abs(executed_quantity)),
            executed_amount=executed_quantity,
            executed_reserve=executed_reserve,
            lp_fees=0,
            native_token_price=0,
        )
        idle_swept = Decimal(data.get("idle_swept", "0"))
        if trade.is_sell() and idle_swept:
            bridge = state.portfolio.get_bridge_position_for_chain(1)
            if bridge is not None:
                bridge.adjust_bridge_capital_allocated(-idle_swept)
            else:
                state.portfolio.adjust_reserves(trade.reserve_currency, idle_swept, "Returned Lighter idle collateral")
        # Completion and cash reclassification share the normal state checkpoint.
        refresh_lighter_idle_collateral(state, self.get_session(), data["account_index"], data["safe_address"])
        self.checkpoint_state()
        logger.info(
            "Lighter pool trade #%d complete: %s shares for %s USDC",
            trade.trade_id,
            executed_quantity,
            executed_reserve,
        )

    def _mark_pending(self, state: State, trade: TradeExecution, data: dict) -> None:
        """Record the trade as pending so a crash or timeout is resumed by the sweep.

        Called at the first checkpoint, before any money moves, and again
        on every later checkpoint to refresh the saved phase.

        :param state:
            Strategy state.
        :param trade:
            Pool trade.
        :param data:
            Its lifecycle evidence.
        """
        if trade.get_status() == TradeStatus.started:
            state.mark_broadcasted(native_datetime_utc_now(), trade)
        if trade.get_status() != TradeStatus.vault_settlement_pending:
            state.mark_vault_settlement_pending(
                native_datetime_utc_now(),
                trade,
                {"vault_address": trade.pair.pool_address, "vault_owner": data["safe_address"], "vault_chain_id": 1},
            )
        trade.other_data["lighter_pool_phase"] = data["phase"]
        self.checkpoint_state()

    # ----- Buy -----

    def _advance_buy(self, state: State, trade: TradeExecution, ctx: LighterPoolContext, data: dict, signer) -> None:
        pool_index = data["pool_index"]
        if data["phase"] == LighterPoolPhase.started:
            account, equity = fetch_execution_account(ctx.session, ctx.operator.account_index)
            idle_allocated = Decimal(trade.other_data.get("lighter_idle_allocated", "0"))
            if equity.available_balance < idle_allocated:
                raise VaultRequestInvariantViolation("Lighter collateral changed after buy funding was allocated")
            data["collateral_before"] = str(equity.collateral)
            data["shares_before"] = str(_get_held_shares(account, pool_index))
            funding = state.portfolio.get_lighter_buy_funding(trade)
            amount_raw = ctx.usdc.convert_to_raw(funding)
            if amount_raw:
                asset_index = ctx.zk.functions.USDC_ASSET_INDEX().call()
                approve_call = ctx.usdc.contract.functions.approve(self.lighter_contract, amount_raw)
                approve = ctx.tx_builder.sign_transaction(
                    ctx.usdc.contract,
                    approve_call,
                    total_gas_limit=estimate_lighter_gas_limit(ctx.tx_builder, approve_call, LIGHTER_APPROVAL_GAS_LIMIT),
                    asset_deltas=[],
                    notes=trade.notes,
                )
                deposit = ctx.tx_builder.sign_transaction(
                    ctx.zk,
                    ctx.zk.functions.deposit(ctx.safe_address, asset_index, 0, amount_raw),
                    total_gas_limit=LIGHTER_DEPOSIT_GAS_LIMIT,
                    asset_deltas=[],
                    notes=trade.notes,
                )
                trade.set_blockchain_transactions([approve, deposit])
            data["deposit_usdc"] = str(ctx.usdc.convert_to_decimals(amount_raw))
            data["phase"] = LighterPoolPhase.deposit_signed.value
            # The first checkpoint marks the trade pending and saves the
            # signed transactions before any broadcast.
            self._mark_pending(state, trade, data)

        if data["phase"] == LighterPoolPhase.deposit_signed:
            # Deposited USDC has left the Safe: a later failure must not refund it.
            trade.other_data["retain_reserve_allocation_on_failure"] = True
            self._mark_pending(state, trade, data)
            for tx in trade.blockchain_transactions:
                _broadcast_and_confirm(ctx.web3, tx)
            data["phase"] = LighterPoolPhase.deposit_mined.value
            self.checkpoint_state()

        if data["phase"] == LighterPoolPhase.deposit_mined:
            required = Decimal(data["collateral_before"]) + Decimal(data["deposit_usdc"]) - LIGHTER_COLLATERAL_TOLERANCE
            collateral = self._wait_for_collateral(ctx, required, self.deposit_timeout)
            data["collateral_credited"] = str(collateral)
            data["phase"] = LighterPoolPhase.collateral_credited.value
            self.checkpoint_state()

        if data["phase"] == LighterPoolPhase.collateral_credited:

            def prepare(executor: LighterPoolExecutor) -> LighterOperation:
                # Check, size and sign from one observation of the pool, which may
                # have filled up or closed while the deposit was credited.
                _, equity = fetch_execution_account(ctx.session, ctx.operator.account_index)
                pool = fetch_pool_state(ctx.session, pool_index)
                budget = min(trade.planned_reserve, equity.available_balance)
                refusal = check_lighter_pool_mint(pool, budget, trade.reserve_currency, self.deposit_tolerance)
                if refusal is not None:
                    raise LighterMintNotPossible(refusal)
                sized = calculate_lighter_pool_mint_budget(budget, trade.reserve_currency, self.deposit_tolerance)
                shares = prepare_pool_amount(pool, sized, available_collateral=equity.available_balance)
                operation = executor.prepare("mint_shares", shares, pool_index)
                # Saved by the checkpoint submit() makes before posting.
                data["mint_sizing"] = {
                    "observed_at": native_datetime_utc_now().isoformat(),
                    "tolerance": str(self.deposit_tolerance),
                    "budget_usdc": str(budget),
                    "sized_usdc": str(sized),
                    "available_balance": str(equity.available_balance),
                    "shares": str(shares),
                    "sizing_share_value": str(pool.share_value),
                    "affordable_share_value": str(equity.available_balance / shares),
                    "pool_equity_usdc": str(pool.equity),
                    "pool_total_shares": str(pool.total_shares),
                }
                logger.info("Lighter pool trade #%d mint sizing for pool %d: %s", trade.trade_id, pool_index, data["mint_sizing"])
                return operation

            try:
                operation = self._run_operation(ctx, data, "mint", signer, prepare)
            except LighterMintNotPossible as error:
                # An earlier prepared mint was never sent; drop it so that it
                # cannot be mistaken for the reason of the refusal.
                data["operations"].pop("mint", None)
                self._save_mint_rejection(trade, ctx, data, str(error))
                return
            except VaultRequestInvariantViolation:
                if not is_refused_lighter_pool_mint(trade):
                    raise
                self._save_mint_rejection(trade, ctx, data)
                return
            expected = int(data["shares_before"]) + operation.amount
            wait_for_pool_shares(ctx.session, ctx.operator.account_index, pool_index, expected, timeout=self.operation_timeout)
            data["executed_shares"] = str(operation.amount)
            _, equity = fetch_execution_account(ctx.session, ctx.operator.account_index)
            data["invested_usdc"] = str(Decimal(data["collateral_before"]) + Decimal(data["deposit_usdc"]) - equity.collateral)
            self._record_mint_result(trade, ctx, data, equity.collateral)
            data["phase"] = LighterPoolPhase.complete.value

    def _record_mint_result(self, trade: TradeExecution, ctx: LighterPoolContext, data: dict, collateral: Decimal) -> None:
        """Save and log what the mint cost, to judge the deposit tolerance later.

        Diagnostic only. A mint prepared by a release without sizing records
        gets no drift: the sizing price cannot be recovered afterwards.
        """
        invested = Decimal(data["invested_usdc"])
        result = {
            "paid_share_value": str(invested / Decimal(data["executed_shares"])),
            "collateral_after_usdc": str(collateral),
            "pool_share_value_after": _fetch_share_value_for_diagnostics(ctx.session, data["pool_index"]),
        }
        sizing = data.get("mint_sizing")
        if sizing is not None:
            result["share_value_drift"] = str(Decimal(result["paid_share_value"]) / Decimal(sizing["sizing_share_value"]) - 1)
            result["budget_unspent_usdc"] = str(Decimal(sizing["budget_usdc"]) - invested)
        data["mint_result"] = result
        logger.info("Lighter pool trade #%d mint result for pool %d: %s", trade.trade_id, data["pool_index"], result)

    def _save_mint_rejection(self, trade: TradeExecution, ctx: LighterPoolContext, data: dict, reason: str | None = None) -> None:
        """Save the refusal and its evidence in one checkpoint, so a restart can resolve it."""
        data["mint_rejection"] = _create_mint_rejection(trade, ctx.session, reason)
        data["phase"] = LighterPoolPhase.mint_rejected.value
        self.checkpoint_state()

    # ----- Sell -----

    def _advance_sell(self, state: State, trade: TradeExecution, ctx: LighterPoolContext, data: dict, signer) -> None:
        pool_index = data["pool_index"]
        if data["phase"] == LighterPoolPhase.started:
            account, _ = fetch_execution_account(ctx.session, ctx.operator.account_index)
            held = _get_held_shares(account, pool_index)
            position = state.portfolio.get_position_by_id(trade.position_id)
            closing = abs(Decimal(trade.planned_quantity)) >= position.get_quantity()
            assert held > 0, f"Lighter account {ctx.operator.account_index} holds no shares of pool {pool_index}"
            data["shares_before"] = str(held)
            data["full_exit"] = closing
            data["phase"] = LighterPoolPhase.burn.value
            self._mark_pending(state, trade, data)

        if data["phase"] == LighterPoolPhase.burn:
            self._mark_pending(state, trade, data)
            if "burn" not in data["operations"]:
                self._wait_for_pool_lockup(state, trade)
                _, equity = fetch_execution_account(ctx.session, ctx.operator.account_index)
                data["collateral_before_burn"] = str(equity.available_balance)
                data["idle_swept"] = str(equity.collateral)

            def prepare(executor: LighterPoolExecutor) -> LighterOperation:
                if data["full_exit"]:
                    return prepare_pool_redemption(executor, pool_index, None)
                pool = fetch_pool_state(ctx.session, pool_index)
                return prepare_pool_redemption(executor, pool_index, abs(Decimal(trade.planned_quantity)) * pool.share_value)

            operation = self._run_operation(ctx, data, "burn", signer, prepare)
            expected = int(data["shares_before"]) - operation.amount
            wait_for_pool_shares(ctx.session, ctx.operator.account_index, pool_index, expected, timeout=self.operation_timeout)
            data["burned_shares"] = str(operation.amount)
            data["phase"] = LighterPoolPhase.burned.value
            self.checkpoint_state()

        if data["phase"] == LighterPoolPhase.burned:
            # Any released collateral; the secure withdrawal enforces its own 1 USDC minimum.
            minimum = Decimal(data["collateral_before_burn"]) + LIGHTER_COLLATERAL_TOLERANCE
            available = self._wait_for_available(ctx, minimum, self.collateral_timeout)
            data["available_after_burn"] = str(available)
            data["phase"] = LighterPoolPhase.withdraw.value
            self.checkpoint_state()

        if data["phase"] == LighterPoolPhase.withdraw:
            if "withdraw" not in data["operations"]:
                # The history schema has no transaction hash: record every
                # existing id so exactly one new row identifies this request.
                data["withdrawal_baseline_ids"] = [str(row["id"]) for row in fetch_withdrawals(ctx.session, ctx.operator.account_index, signer.create_auth_token())]
                from_block, pending_before = fetch_lighter_withdrawal_baseline(ctx.web3, owner=ctx.safe_address, usdc=ctx.usdc)
                data["withdrawal_from_block"] = from_block
                data["withdrawal_pending_before"] = str(pending_before)
                self.checkpoint_state()

            def prepare(executor: LighterPoolExecutor) -> LighterOperation:
                _, equity = fetch_execution_account(ctx.session, ctx.operator.account_index)
                amount = equity.available_balance.quantize(Decimal(1) / Decimal(10**ctx.usdc.decimals), rounding=ROUND_DOWN)
                data["withdrawal_usdc"] = str(amount)
                return prepare_secure_withdrawal(executor, ctx.usdc, amount)

            self._run_operation(ctx, data, "withdraw", signer, prepare)
            data["withdrawal_id"] = self._identify_withdrawal(ctx, data, signer)
            data["phase"] = LighterPoolPhase.withdraw_submitted.value
            self.checkpoint_state()

        if data["phase"] == LighterPoolPhase.withdraw_submitted:
            row = wait_for_claimable_withdrawal(
                ctx.session,
                ctx.operator.account_index,
                data["withdrawal_id"],
                signer.create_auth_token,
                timeout=self.key_management.withdrawal_timeout,
                poll_interval=max(self.poll_interval, 1.0),
            )
            data["claimable_usdc"] = str(Decimal(str(row["amount"])))
            data["phase"] = LighterPoolPhase.claim.value
            self.checkpoint_state()

        if data["phase"] == LighterPoolPhase.claim:
            claimable = Decimal(data["claimable_usdc"])
            if "claim_tx_hash" not in data and self._is_withdrawal_paid(ctx, data, claimable):
                logger.info("Lighter's relayer paid the pool withdrawal of %s USDC", claimable)
                data["paid_by_relayer"] = True
            else:
                self._claim_withdrawal(ctx, trade, data, claimable)
            data["claimed_usdc"] = str(claimable)
            data["phase"] = LighterPoolPhase.complete.value

    def _is_withdrawal_paid(self, ctx: LighterPoolContext, data: dict, claimable: Decimal) -> bool:
        """Check whether Lighter's relayer has claimed a pool withdrawal for us.

        :param ctx:
            Pool execution context.
        :param data:
            Saved pool operation. Older operations have no baseline, so their
            claim runs as before and a revert halts for reconciliation.
        :param claimable:
            Withdrawal amount.
        :return:
            ``True`` if a claim of our own would revert.
        """
        if "withdrawal_from_block" not in data:
            return False
        return is_lighter_withdrawal_paid(
            ctx.web3,
            owner=ctx.safe_address,
            usdc=ctx.usdc,
            amount=claimable,
            pending_before=Decimal(data["withdrawal_pending_before"]),
            from_block=int(data["withdrawal_from_block"]),
            hypersync_api_key=self.hypersync_api_key,
        )

    def _claim_withdrawal(self, ctx: LighterPoolContext, trade: TradeExecution, data: dict, claimable: Decimal) -> None:
        """Send the saved Safe claim, and accept a loss of the race with Lighter's relayer.

        :param ctx:
            Pool execution context.
        :param trade:
            Pool redemption trade.
        :param data:
            Saved pool operation.
        :param claimable:
            Withdrawal amount.
        """
        if "claim_tx_hash" not in data:
            data["safe_balance_before_claim"] = str(ctx.usdc.fetch_balance_of(ctx.safe_address))
            claim_call = ctx.zk.functions.withdrawPendingBalance(ctx.safe_address, ctx.zk.functions.USDC_ASSET_INDEX().call(), ctx.usdc.convert_to_raw(claimable))
            claim = ctx.tx_builder.sign_transaction(
                ctx.zk,
                claim_call,
                total_gas_limit=estimate_lighter_gas_limit(ctx.tx_builder, claim_call, LIGHTER_WITHDRAWAL_CLAIM_GAS_LIMIT),
                asset_deltas=[],
                notes=trade.notes,
            )
            trade.blockchain_transactions.append(claim)
            data["claim_tx_hash"] = claim.tx_hash
            self.checkpoint_state()
        claim = next(tx for tx in trade.blockchain_transactions if tx.tx_hash == data["claim_tx_hash"])
        try:
            _broadcast_and_confirm(ctx.web3, claim)
        except VaultRequestInvariantViolation:
            if not self._is_withdrawal_paid(ctx, data, claimable):
                raise
            logger.info("Our pool withdrawal claim reverted because Lighter's relayer claimed first")
            data["paid_by_relayer"] = True
            return
        balance = ctx.usdc.fetch_balance_of(ctx.safe_address)
        received = balance - Decimal(data["safe_balance_before_claim"])
        assert received >= claimable - LIGHTER_COLLATERAL_TOLERANCE, f"Safe {ctx.safe_address} received {received} USDC from claiming {claimable}; halt and reconcile custody"

    # ----- Helpers -----

    def _run_operation(
        self,
        ctx: LighterPoolContext,
        data: dict,
        kind: str,
        signer,
        prepare: Callable[[LighterPoolExecutor], LighterOperation],
    ) -> LighterOperation:
        """Prepare and submit once, or reconcile the saved operation after a restart.

        :param kind:
            ``mint``, ``burn`` or ``withdraw``: the evidence slot.
        :param prepare:
            Signs and persists a new operation through the executor.
        :return:
            Confirmed operation.
        """

        def persist(operation: LighterOperation) -> None:
            data["operations"][kind] = json.dumps(operation.as_dict())
            self.checkpoint_state()

        executor = LighterPoolExecutor(ctx.session, create_lighter_pool_identity(ctx.operator), signer, persist)
        saved = data["operations"].get(kind)
        operation = LighterOperation.from_dict(json.loads(saved)) if saved else None
        if operation is not None:
            if operation.stage == LighterOperationStage.confirmed:
                return operation
            if operation.stage == LighterOperationStage.rejected:
                raise VaultRequestInvariantViolation(f"Saved Lighter {kind} operation {operation.tx_hash} was rejected; inspect the trade before retrying")
            if operation.stage == LighterOperationStage.prepared:
                # Upstream marks an operation unknown before posting it, so a
                # saved prepared operation was never sent and its nonce is
                # unused: sign a fresh one rather than resubmit the old payload.
                operation = None
        try:
            if operation is None:
                operation = prepare(executor)
                executor.submit(operation)
            return executor.reconcile(operation, timeout=self.operation_timeout, poll_interval=self.poll_interval)
        except ValueError as error:
            # Upstream raises ValueError both for a sequencer rejection, saved
            # as such before raising, and for an undecodable response that
            # leaves the outcome unknown. Only the recorded rejection is an
            # invariant failure; the uncertain outcome stays retryable.
            if operation is not None and operation.stage == LighterOperationStage.rejected:
                raise VaultRequestInvariantViolation(f"Lighter {kind} operation {operation.tx_hash} was rejected; inspect the trade before retrying") from error
            raise

    def _wait_for_pool_lockup(self, state: State, trade: TradeExecution) -> None:
        """Wait until the position's latest pool buy is past Lighter's lockup.

        Lighter rejects a burn of shares minted within the pool lockup
        (five minutes). A test or strategy that exits right after entering
        would otherwise have its burn rejected, which halts the trade.

        :param state:
            Strategy state.
        :param trade:
            Sell trade about to burn.
        """
        position = state.portfolio.get_position_by_id(trade.position_id)
        bought_at = max((t.executed_at for t in position.trades.values() if t.is_buy() and t.is_success() and not t.is_repaired()), default=None)
        if bought_at is None:
            return
        unlock_at = bought_at + LIGHTER_POOL_EXIT_LOCKUP
        while (remaining := (unlock_at - native_datetime_utc_now()).total_seconds()) > 0:
            logger.info("Waiting %.0f s for the Lighter pool lockup of trade #%d's shares to end at %s", remaining, trade.trade_id, unlock_at)
            time.sleep(min(remaining, 30.0))

    def _wait_for_collateral(self, ctx: LighterPoolContext, minimum: Decimal, timeout: float) -> Decimal:
        """Wait for total collateral to reach a minimum, such as a credited deposit."""
        deadline = time.monotonic() + timeout
        while True:
            _, equity = fetch_execution_account(ctx.session, ctx.operator.account_index)
            if equity.collateral >= minimum:
                return equity.collateral
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Lighter collateral is {equity.collateral}, waiting for {minimum}")
            logger.info("Waiting for Lighter collateral %s, need %s", equity.collateral, minimum)
            time.sleep(self.poll_interval)

    def _wait_for_available(self, ctx: LighterPoolContext, minimum: Decimal, timeout: float) -> Decimal:
        """Wait for available collateral released by a burn."""
        deadline = time.monotonic() + timeout
        while True:
            _, equity = fetch_execution_account(ctx.session, ctx.operator.account_index)
            if equity.available_balance >= minimum:
                return equity.available_balance
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Lighter available collateral is {equity.available_balance}, waiting for {minimum}")
            logger.info("Waiting for released Lighter collateral %s, need %s", equity.available_balance, minimum)
            time.sleep(self.poll_interval)

    def _identify_withdrawal(self, ctx: LighterPoolContext, data: dict, signer) -> str:
        """Find the single new withdrawal-history row created by the confirmed request.

        Matching by amount or time is not used. Several new rows violate the
        one-writer assumption and halt; no new row yet is indexer lag.

        :return:
            Exact withdrawal-history id.
        """
        baseline = set(data["withdrawal_baseline_ids"])
        deadline = time.monotonic() + self.operation_timeout
        while True:
            new = [str(row["id"]) for row in fetch_withdrawals(ctx.session, ctx.operator.account_index, signer.create_auth_token()) if str(row["id"]) not in baseline]
            if len(new) == 1:
                return new[0]
            if len(new) > 1:
                raise VaultRequestInvariantViolation(f"Lighter account {ctx.operator.account_index} has {len(new)} new withdrawals {new}; another writer used the account. Halt and reconcile.")
            if time.monotonic() >= deadline:
                raise TimeoutError("The confirmed secure withdrawal is not yet visible in withdrawal history")
            time.sleep(self.poll_interval)

    def resume_pending_trade(self, state: State, trade: TradeExecution, tx_builder: TransactionBuilder) -> bool:
        """Resume a pending pool trade from the shared settlement sweep.

        :param state:
            Strategy state.
        :param trade:
            ``vault_settlement_pending`` pool trade.
        :param tx_builder:
            Ethereum satellite transaction builder.
        :return:
            ``True`` if the trade completed now, or its refused mint was repaired.
        """
        self.advance_trade(state, trade, tx_builder)
        self.finalise_trade(state, trade)
        return trade.get_status() in {TradeStatus.success, TradeStatus.repaired}


def calculate_lighter_pool_mint_budget(budget: Decimal, reserve: AssetIdentifier, tolerance: Decimal = DEFAULT_LIGHTER_POOL_DEPOSIT_TOLERANCE) -> Decimal:
    """Reduce a purchase budget so the mint stays affordable if the share value rises.

    :param budget:
        USDC available for the purchase.
    :param reserve:
        Reserve currency, for its token units.
    :param tolerance:
        Fraction to leave unspent.
    :return:
        USDC to size the mint with, rounded down to whole token units.
    """
    return reserve.convert_to_decimal(reserve.convert_to_raw_amount(budget * (1 - tolerance)))


def check_lighter_pool_mint(pool: LighterPoolState, budget: Decimal, reserve: AssetIdentifier, tolerance: Decimal = DEFAULT_LIGHTER_POOL_DEPOSIT_TOLERANCE) -> str | None:
    """Check whether a pool can take a purchase of a given budget.

    Upstream asserts the same conditions when it prepares the mint, which is
    after the deposit has moved USDC to Lighter.

    :param pool:
        Current pool observation.
    :param budget:
        USDC budget before the tolerance.
    :param reserve:
        Reserve currency.
    :param tolerance:
        See :py:func:`calculate_lighter_pool_mint_budget`.
    :return:
        Why the mint cannot be made, or ``None``.
    """
    _reason, message = check_lighter_pool_deposit(pool)
    if message is not None:
        return message
    if pool.share_value <= 0:
        return f"Lighter pool {pool.pool_index} has no positive share value"
    sized = calculate_lighter_pool_mint_budget(budget, reserve, tolerance)
    shares = int(sized / pool.share_value)
    if shares == 0:
        return f"Budget of {budget} USDC, {sized} after the deposit tolerance, buys no whole share of Lighter pool {pool.pool_index} at {pool.share_value} USDC"
    capacity = get_lighter_pool_mint_capacity(pool)
    if shares > capacity:
        return f"Buying {shares} shares of Lighter pool {pool.pool_index} exceeds its remaining capacity of {capacity} shares"
    return None


def get_saved_lighter_mint(data: dict) -> LighterOperation | None:
    """Return the mint operation saved in a pool trade's evidence, if any."""
    saved = data["operations"].get("mint")
    return LighterOperation.from_dict(json.loads(saved)) if saved else None


def is_refused_lighter_pool_mint(trade: TradeExecution) -> bool:
    """Classify a pool buy as refused from its saved evidence.

    This reads no live data: :py:func:`resolve_refused_lighter_pool_mint`
    checks the account before it changes anything.

    :param trade:
        Any trade.
    :return:
        ``True`` if the buy is unresolved and Lighter refused its mint, or the
        router found that it could not be made.
    """
    data = get_lighter_pool_trade_data(trade)
    if data is None or not trade.is_buy() or trade.get_status() in {TradeStatus.success, TradeStatus.repaired, TradeStatus.expired}:
        return False
    mint = get_saved_lighter_mint(data)
    if mint is None:
        return data["phase"] == LighterPoolPhase.mint_rejected and "mint_rejection" in data
    return mint.stage == LighterOperationStage.rejected and (mint.receipt or {}).get("code") in LIGHTER_SKIPPABLE_MINT_REJECTION_CODES


def find_refused_lighter_pool_mints(state: State) -> list[TradeExecution]:
    """Find pool buys :py:func:`recover_refused_lighter_pool_mints` can resolve."""
    return [trade for trade in state.portfolio.get_all_trades() if trade.pair.is_lighter_pool() and is_refused_lighter_pool_mint(trade)]


def resolve_refused_lighter_pool_mint(
    state: State,
    trade: TradeExecution,
    session: LighterSession,
    account_index: int,
    safe_address: str,
    save: Callable[[], None],
) -> None:
    """Repair a pool buy whose mint was refused, and count its USDC as idle collateral.

    Shared by live execution, the settlement sweep, ``repair`` and
    ``correct-accounts``.

    The new collateral balance is read before the trade is repaired, because a
    repair without it would leave the USDC out of the net asset value. A failed
    read leaves the trade pending for the next attempt.

    :param state:
        State owning the trade.
    :param trade:
        Refused pool buy.
    :param session:
        Public Lighter API session.
    :param account_index:
        The configured pool account.
    :param safe_address:
        The Ethereum Safe owning the account.
    :param save:
        Persists the state.
    :raise VaultRequestInvariantViolation:
        The account does not prove that the mint left it unchanged. The trade
        stays unresolved and the collateral observation invalid.
    """
    _verify_refused_mint_custody(state, trade, session, account_index, safe_address)
    data = get_lighter_pool_trade_data(trade)
    rejection = data.get("mint_rejection") or _create_mint_rejection(trade, session)
    note = f"Lighter mint skipped: {rejection['message']}. The USDC stays on Lighter as idle collateral."

    refresh_lighter_idle_collateral(state, session, account_index, safe_address, resolving=trade)
    (observation,) = state.portfolio.lighter_idle_collateral.values()
    # Until the trade is repaired, its USDC would count twice.
    observation.valid = False
    if abs(observation.amount - Decimal(data["collateral_credited"])) > LIGHTER_COLLATERAL_TOLERANCE:
        # The account changed after the custody check above.
        raise VaultRequestInvariantViolation(f"Refused Lighter pool buy #{trade.trade_id} cannot be repaired: collateral changed to {observation.amount} USDC during the repair")

    data["mint_rejection"] = rejection
    # The deposited USDC and the consumed idle cash are both on Lighter.
    repair_rejected_lighter_pool_mint(state, trade, note)
    observation.valid = True
    logger.warning("Lighter pool trade #%d skipped, its USDC stays on Lighter. Sizing: %s, rejection: %s", trade.trade_id, data.get("mint_sizing"), rejection)
    save()


def recover_refused_lighter_pool_mints(
    state: State,
    account: tuple[int, str] | None,
    *,
    interactive: bool,
    save: Callable[[], None],
) -> list[TradeExecution]:
    """Resolve saved refused mints from ``repair`` and ``correct-accounts``.

    Needs only public account data, no Lighter API key.

    :param state:
        State to repair.
    :param account:
        Lighter account index and its Safe, from the deployment metadata.
    :param interactive:
        Ask before each repair.
    :param save:
        Persists the state.
    :return:
        Resolved trades.
    :raise RepairAborted:
        The operator declined.
    :raise VaultRequestInvariantViolation:
        The account does not match the saved evidence.
    """
    trades = find_refused_lighter_pool_mints(state)
    if not trades:
        return []
    if account is None:
        raise RuntimeError("Missing public Lighter pool account metadata; cannot check the refused pool buy")
    account_index, safe_address = account
    session = create_lighter_pool_session()
    for trade in trades:
        data = get_lighter_pool_trade_data(trade)
        mint = get_saved_lighter_mint(data)
        reason = mint.receipt if mint is not None else data["mint_rejection"]["message"]
        print(
            f"Lighter refused the mint of pool buy #{trade.trade_id}, {trade.pair.get_ticker()}: {reason}\n"
            f"Pool {data['pool_index']}, account {data['account_index']}, {data['shares_before']} shares held before, {data['collateral_credited']} USDC of collateral"
        )
        if interactive and input("Mark the buy as repaired and keep its USDC on Lighter as idle collateral [y/n]? ").lower() != "y":
            raise RepairAborted()
    for trade in trades:
        resolve_refused_lighter_pool_mint(state, trade, session, account_index, safe_address, save)
    return trades


def _verify_refused_mint_custody(state: State, trade: TradeExecution, session: LighterSession, account_index: int, safe_address: str) -> None:
    """Prove from the live account that a refused mint moved nothing.

    The saved evidence names no API key independently of the signed operation,
    so the key itself is not checked.

    :raise VaultRequestInvariantViolation:
        On the first check that fails.
    """

    def require(condition: bool, message: str) -> None:
        if not condition:
            raise VaultRequestInvariantViolation(f"Refused Lighter pool buy #{trade.trade_id} cannot be repaired: {message}")

    require(is_refused_lighter_pool_mint(trade), "its saved evidence does not show a refused mint")
    data = get_lighter_pool_trade_data(trade)
    pool_index = data["pool_index"]
    require(data["account_index"] == account_index and data["safe_address"].lower() == safe_address.lower(), f"it belongs to account {data['account_index']} and Safe {data['safe_address']}, configured are {account_index} and {safe_address}")
    require(pool_index == trade.pair.get_lighter_pool_index(), "its saved pool is not the traded pool")
    mint = get_saved_lighter_mint(data)
    if mint is not None:
        require(mint.kind == "mint_shares" and mint.pool_index == pool_index and mint.identity.account_index == account_index, "its saved operation is not a mint of this pool and account")

    unresolved = [
        other.trade_id for other in state.portfolio.get_all_trades()
        if other is not trade and other.pair.is_lighter_pool() and other.is_vault_settlement_in_flight()
    ]
    require(not unresolved, f"pool trades {unresolved} on the same account are unresolved")

    # A refunded allocation would count the same USDC twice.
    allocated = trade.bridge_currency_allocated if trade.bridge_currency_allocated is not None else trade.reserve_currency_allocated
    deposited = Decimal(data["deposit_usdc"])
    idle = Decimal(trade.other_data.get("lighter_idle_allocated", "0"))
    require(bool(trade.other_data.get("retain_reserve_allocation_on_failure")), "its funding is not marked as retained")
    require(allocated is not None and allocated == deposited and allocated + idle == trade.planned_reserve, f"its funding does not add up: allocated {allocated}, deposited {deposited}, idle {idle}, planned {trade.planned_reserve}")

    credited = Decimal(data["collateral_credited"])
    expected = Decimal(data["collateral_before"]) + deposited
    require(abs(credited - expected) <= LIGHTER_COLLATERAL_TOLERANCE, f"{credited} USDC was credited, expected {expected}")
    account, equity = fetch_execution_account(session, account_index)
    require(str(account.get("l1_address", "")).lower() == safe_address.lower(), "the Lighter account does not belong to the Safe")
    held = _get_held_shares(account, pool_index)
    require(held == int(data["shares_before"]), f"the account holds {held} shares, {data['shares_before']} before the mint")
    require(abs(equity.collateral - credited) <= LIGHTER_COLLATERAL_TOLERANCE, f"collateral is {equity.collateral} USDC, {credited} before the mint")


def _create_mint_rejection(trade: TradeExecution, session: LighterSession, reason: str | None = None) -> dict:
    """Describe a refused mint for later diagnosis.

    The funding figures are copied because the repair zeroes the trade's own.

    :param trade:
        Refused pool buy.
    :param session:
        Lighter API session.
    :param reason:
        The router's own finding, or ``None`` when Lighter rejected the
        operation saved on the trade.
    :return:
        JSON-serialisable record.
    """
    data = get_lighter_pool_trade_data(trade)
    rejection = {
        "observed_at": native_datetime_utc_now().isoformat(),
        "code": None,
        "message": reason,
        "planned_reserve": str(trade.planned_reserve),
        "deposit_usdc": data["deposit_usdc"],
        "idle_allocated": trade.other_data.get("lighter_idle_allocated", "0"),
        "collateral_credited": data["collateral_credited"],
        "shares_before": data["shares_before"],
    }
    if reason is None:
        mint = get_saved_lighter_mint(data)
        share_value = _fetch_share_value_for_diagnostics(session, data["pool_index"])
        rejection |= {
            "code": mint.receipt["code"],
            "message": mint.receipt.get("message", "no message"),
            "shares": str(mint.amount),
            # Read after the refusal, not the value Lighter executed against.
            "pool_share_value_after": share_value,
            "required_usdc": str(mint.amount * Decimal(share_value)) if share_value is not None else None,
        }
    return rejection


def _fetch_share_value_for_diagnostics(session: LighterSession, pool_index: int) -> str | None:
    """Read a pool's share value for a saved record, or ``None`` if the read fails."""
    try:
        return str(fetch_pool_state(session, pool_index).share_value)
    except Exception as error:
        # The record is diagnostic: a failed read must not stop the trade.
        # Provider errors can contain URLs, so log only the type.
        logger.warning("Could not read the share value of Lighter pool %d: %s", pool_index, type(error).__name__)
        return None


def _get_held_shares(account: dict, pool_index: int) -> int:
    """Return raw shares held in one pool from a strict account record."""
    rows = [row for row in account["shares"] if int(row["public_pool_index"]) == pool_index]
    assert len(rows) <= 1, f"Duplicate Lighter pool holding for pool {pool_index}"
    return int(rows[0]["shares_amount"]) if rows else 0


def _broadcast_and_confirm(web3: Web3, tx: BlockchainTransaction) -> None:
    """Broadcast a saved transaction unless it is mined, and record its confirmation.

    Rebroadcasting the same signed bytes is idempotent: a mined hash returns
    its receipt and a known transaction is only awaited.

    :param web3:
        Ethereum connection.
    :param tx:
        Signed, saved transaction.
    :raise VaultRequestInvariantViolation:
        If the transaction reverted.
    """
    tx_hash = HexBytes(tx.tx_hash)
    try:
        receipt = web3.eth.get_transaction_receipt(tx_hash)
    except TransactionNotFound:
        receipt = None
    if receipt is None:
        try:
            web3.eth.send_raw_transaction(HexBytes(tx.signed_bytes))
        except ValueError as error:
            # Already in the mempool from an interrupted attempt: wait for it.
            logger.warning("Rebroadcast of %s was refused (%s); waiting for its receipt", tx.tx_hash, error)
        tx.broadcasted_at = tx.broadcasted_at or native_datetime_utc_now()
        receipt = wait_for_transaction_receipt_robust(web3, tx_hash)
    block = web3.eth.get_block(receipt["blockNumber"])
    tx.set_confirmation_information(
        ts=datetime.datetime.fromtimestamp(block["timestamp"], datetime.UTC).replace(tzinfo=None),
        block_number=receipt["blockNumber"],
        block_hash=receipt["blockHash"].hex(),
        realised_gas_units_consumed=receipt["gasUsed"],
        realised_gas_price=receipt.get("effectiveGasPrice", 0),
        status=receipt["status"] == 1,
    )
    if receipt["status"] != 1:
        raise VaultRequestInvariantViolation(f"Lighter pool transaction {tx.tx_hash} reverted; halt and inspect custody")
