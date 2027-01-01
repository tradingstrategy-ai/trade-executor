"""Broadcast and settle EVM trades through protocol-specific routing."""

import logging
import datetime
import warnings
from collections import Counter
from decimal import Decimal
from itertools import chain
from typing import List, Dict, Set, Tuple

from eth_account.datastructures import SignedTransaction

from eth_defi.compat import native_datetime_utc_now
from eth_defi.provider.broken_provider import get_almost_latest_block_number
from eth_typing import HexAddress, HexStr
from hexbytes import HexBytes
from web3 import Web3

from eth_defi.abi import get_deployed_contract
from eth_defi.deploy import get_or_create_contract_registry
from eth_defi.gas import GasPriceSuggestion, apply_gas, estimate_gas_fees
from eth_defi.hotwallet import HotWallet, SignedTransactionWithNonce
from eth_defi.provider.fallback import FallbackProvider
from eth_defi.provider.mev_blocker import MEVBlockerProvider, get_mev_blocker_provider
from eth_defi.token import fetch_erc20_details, TokenDetails
from eth_defi.confirmation import wait_transactions_to_complete, \
    broadcast_and_wait_transactions_to_complete, broadcast_transactions, wait_and_broadcast_multiple_nodes, wait_and_broadcast_multiple_nodes_mev_blocker, OutOfGasFunds
from eth_defi.trace import trace_evm_transaction, print_symbolic_trace
from eth_defi.uniswap_v2.deployment import UniswapV2Deployment, FOREVER_DEADLINE
from eth_defi.revert_reason import fetch_transaction_revert_reason


from tradingstrategy.chain import ChainId
from tradeexecutor.ethereum.cctp.planner import reduce_bridge_back_to_settled_cash
from tradeexecutor.ethereum.tx import TransactionBuilder
from tradeexecutor.ethereum.swap import report_failure
from tradeexecutor.state.state import State
from tradeexecutor.state.portfolio import NotEnoughMoney
from tradeexecutor.state.repair import RepairAborted
from tradeexecutor.state.trade import TradeExecution, TradeStatus, has_unresolved_hypercore_accounting
from tradeexecutor.state.blockhain_transaction import BlockchainTransaction
from tradeexecutor.state.freeze import freeze_position_on_failed_trade
from tradeexecutor.state.identifier import AssetIdentifier
from tradeexecutor.ethereum.uniswap_v2.uniswap_v2_routing import UniswapV2Routing, UniswapV2RoutingState
from tradeexecutor.ethereum.uniswap_v3.uniswap_v3_routing import UniswapV3Routing, UniswapV3RoutingState
from tradeexecutor.state.types import BlockNumber
from tradeexecutor.strategy.execution_model import ExecutionModel, RoutingStateDetails, ExecutionHaltableIssue
from tradeexecutor.utils.hex import hexbytes_to_hex_str
from tradeexecutor.strategy.generic.generic_router import GenericRouting
from tradeexecutor.strategy.redemption import VaultTradeMinimumCheckResult
from tradeexecutor.strategy.routing import RoutingModel, RoutingState
from tradeexecutor.strategy.trading_strategy_universe import TradingStrategyUniverse
from tradeexecutor.ethereum.ethereum_protocol_adapters import EthereumPairConfigurator


logger = logging.getLogger(__name__)


def _expire_planned_trades(state: State, trades: list[TradeExecution]) -> None:
    """Expire unfunded work and archive empty positions without losing trade history.

    :param state:
        Authoritative executor state, saved by the caller after expiry.
    :param trades:
        Remaining trades in the batch; started or settled trades are preserved.
    """
    for trade in trades:
        if trade.get_status() != TradeStatus.planned:
            continue
        trade.mark_expired(native_datetime_utc_now())
        position = state.portfolio.open_positions.get(trade.position_id)
        if position is not None and position.get_quantity() == 0 and all(
            t.get_status() == TradeStatus.expired for t in position.trades.values()
        ):
            state.portfolio.expired_positions[position.position_id] = position
            del state.portfolio.open_positions[position.position_id]


def _expire_refused_trade(
    state: State,
    trade: TradeExecution,
    later_trades: list[TradeExecution],
    reason: str,
    expire_dependents: bool,
) -> list[TradeExecution]:
    """Expire a trade refused before execution, and any later trades it may fund.

    A refused redemption may have funded an unsent buy or bridge transfer in
    the original plan. Other exits are kept, and the next decision sizes fresh
    funding from the actual balances.

    :param state: Authoritative executor state, saved by the caller after expiry.
    :param trade: The refused, still-planned trade.
    :param later_trades: Trades after it in the same batch.
    :param reason: Refusal reason, persisted on the trade.
    :param expire_dependents: Whether a refused sale also expires later buys and bridge transfers.
    :return: The trades that were expired.
    """
    trade.other_data["execution_preflight_reason"] = reason
    expiry = [trade]
    if trade.is_sell() and expire_dependents:
        for dependent in later_trades:
            if (
                dependent.get_status() == TradeStatus.planned
                and not dependent.blockchain_transactions
                and (dependent.is_buy() or dependent.pair.is_cctp_bridge())
            ):
                dependent.other_data["execution_preflight_reason"] = (
                    f"Funding may depend on refused vault redemption #{trade.trade_id}"
                )
                expiry.append(dependent)
    _expire_planned_trades(state, expiry)
    logger.warning(
        "Skipping trade_id=%s before execution: %s",
        trade.trade_id,
        reason,
    )
    return expiry


# TODO check with tradeexuctor.strategy.execution ExecutionModel
class EthereumExecution(ExecutionModel):
    """Execute EVM trades through the configured custody and protocol routers."""

    def __init__(
        self,
        tx_builder: TransactionBuilder,
        min_balance_threshold=Decimal("0.5"),
        confirmation_block_count=6,
        confirmation_timeout=datetime.timedelta(minutes=5),
        max_slippage: float = 0.01,
        stop_on_execution_failure=True,
        swap_gas_fee_limit=2_000_000,
        mainnet_fork=False,
        force_sequential_broadcast=False,
        disable_broadcast=False,
        hypersync_api_key: str | None = None,
    ):
        """
        :param tx_builder:
            Hot wallet instance used for this execution

        :param min_balance_threshold:
            Abort execution if our hot wallet gas fee balance drops below this

        :param confirmation_block_count:
            How many blocks to wait for the receipt confirmations to mitigate unstable chain tip issues.

            Must be above zero on a real chain id, unless ``mainnet_fork`` is
            set. See :py:meth:`validate_confirmation_configuration`.

        :param confirmation_timeout:
            How long we wait transactions to clear

        :param stop_on_execution_failure:
            Raise an exception if any of the trades fail top execute

        :param max_slippage:

            TODO: No longer used. Set in `TradeExecution` object.

            Max slippage tolerance per trade. 0.01 is 1%.

        :param disable_broadcast:
            Used in unit testing, skip transaction broadcast.

        :param mainnet_fork:
            The chain is an Anvil fork that has a real chain id.

            Allows ``confirmation_block_count=0`` and mines a block on each
            confirmation poll, because Anvil mines nothing after the block
            holding the transaction. Also makes CCTP routing skip attestation,
            so ``receiveMessage`` is never signed. See "Blocks and
            confirmations on Anvil" in ``docs/testing.md``.

        :param hypersync_api_key:
            Explicit HyperSync credential; disabled or absent credentials use RPC in executor callers.
        """
        assert isinstance(tx_builder, TransactionBuilder), f"Got {tx_builder} {tx_builder.__class__}"
        assert isinstance(confirmation_timeout, datetime.timedelta), f"Got {confirmation_timeout} {confirmation_timeout.__class__}"
        self.tx_builder = tx_builder
        self.stop_on_execution_failure = stop_on_execution_failure
        self.min_balance_threshold = min_balance_threshold
        self.confirmation_block_count = confirmation_block_count
        self.confirmation_timeout = confirmation_timeout
        self.swap_gas_fee_limit = swap_gas_fee_limit
        self.max_slippage = max_slippage
        self.mainnet_fork = mainnet_fork
        self.force_sequential_broadcast = force_sequential_broadcast
        self.disable_broadcast =disable_broadcast
        self.account_value_func = None
        self.web3config = None  # Set by CLI bootstrap for multichain support
        self.hypersync_api_key = hypersync_api_key
        self.token_cache = None
        logger.info(
            "Execution model %s created.\n confirmation_block_count: %s, confirmation_timeout: %s, mainnet_fork: %s, force_sequential_broadcast: %s",
            self.__class__.__name__,
            self.confirmation_block_count,
            self.confirmation_timeout,
            self.mainnet_fork,
            self.force_sequential_broadcast,
        )

    @property
    def web3(self):
        return self.tx_builder.web3

    @property
    def chain_id(self) -> int:
        """Which chain the live execution is connected to."""
        return self.web3.eth.chain_id

    def get_balance_address(self) -> str:
        return self.tx_builder.get_erc_20_balance_address()

    def get_safe_latest_block(self) -> BlockNumber:
        web3 = self.web3
        return get_almost_latest_block_number(web3)

    @staticmethod
    def pre_execute_assertions(
        ts: datetime.datetime, 
        routing_model: UniswapV2Routing | UniswapV3Routing,
        routing_state: UniswapV2RoutingState | UniswapV3RoutingState
    ):
        assert isinstance(ts, datetime.datetime)

        if isinstance(routing_model, UniswapV2Routing):
            assert isinstance(routing_state, UniswapV2RoutingState), "Incorrect routing_state specified"
        elif isinstance(routing_model, UniswapV3Routing):
            assert isinstance(routing_state, UniswapV3RoutingState), "Incorrect routing_state specified"
        else:
            raise ValueError("Incorrect routing model specified")

    def repair_unconfirmed_trades(self, state: State) -> List[TradeExecution]:
        """Repair unconfirmed trades.

        Repair trades that failed to properly broadcast or confirm due to
        blockchain node issues.
        """

        repaired = []

        logger.info("Repairing trades, using execution model %s", self)

        assert self.confirmation_timeout > datetime.timedelta(0), \
                "Make sure you have a good tx confirmation timeout setting before attempting a repair"

        # Check if we are on a live chain, not Ethereum Tester
        if self.web3.eth.chain_id != 61:
            assert self.confirmation_block_count > 0, \
                    "Make sure you have a good confirmation_block_count setting before attempting a repair"

        trades_to_be_repaired = []

        total_trades = 0

        logger.info("Strategy has %d frozen positions", len(list(state.portfolio.frozen_positions)))

        for p in chain(state.portfolio.open_positions.values(), state.portfolio.frozen_positions.values()):
            t: TradeExecution
            for t in p.trades.values():
                if t.is_unfinished() or t.is_failed():
                    logger.info("Found a trade: %s", t)
                    trades_to_be_repaired.append(t)
                total_trades += 1

        assert total_trades > 0, "No executed trades found on the strategy"

        logger.info("Strategy has total %d trades", total_trades)

        if not trades_to_be_repaired:
            return []

        at_risk_hypercore_trades = [
            trade
            for trade in trades_to_be_repaired
            if has_unresolved_hypercore_accounting(trade)
        ]
        if at_risk_hypercore_trades:
            trade_ids = ", ".join(str(trade.trade_id) for trade in at_risk_hypercore_trades)
            # Do not use this generic receipt-repair loop when HyperCore asset
            # location or withdrawal accounting still needs live evidence.
            raise RuntimeError(
                f"Cannot automatically repair HyperCore trade(s) {trade_ids}: "
                "reconcile the Safe, escrow, spot, perp and vault balances before "
                "changing their accounting."
            )

        print("Found %d trades to be repaired", len(trades_to_be_repaired))
        confirmation = input("Attempt to repair [y/n]").lower()

        if confirmation != "y":
            return []

        for t in trades_to_be_repaired:
            assert t.get_status() == TradeStatus.broadcasted

            receipt_data = wait_trades_to_complete(
                self.web3,
                [t],
                max_timeout=self.confirmation_timeout,
                confirmation_block_count=self.confirmation_block_count,
            )

            assert len(receipt_data) > 0, f"Got bad receipts: {receipt_data}"

            tx_data = {tx.tx_hash: (t, tx) for tx in t.blockchain_transactions}

            self.resolve_trades(
                native_datetime_utc_now(),
                state,
                tx_data,
                receipt_data,
                stop_on_execution_failure=True)

            t.repaired_at = native_datetime_utc_now()
            t.add_note(f"Failed broadcast repaired at {t.repaired_at}")

            repaired.append(t)

        return repaired

    def is_live_trading(self) -> bool:
        return True

    def is_stop_loss_supported(self) -> bool:
        # TODO: fix this when we want to use stop loss in real strategy
        return False

    def preflight_check(self):
        """Check that we can connect to the web3 node"""

        # Check JSON-RPC works
        assert self.web3.eth.block_number > 1

        # Check we have money for gas fees
        if self.min_balance_threshold > 0:
            balance = self.tx_builder.get_gas_wallet_balance()
            assert balance > self.min_balance_threshold, f"At least {self.min_balance_threshold} native currency need, our wallet {self.tx_builder.get_gas_wallet_address()} has {balance:.8f}\n" \
                                                         f"If you think believe this balance is enough consider setting MIN_GAS_BALANCE environment variable."

    def initialize(self):
        """Set up the wallet"""
        logger.info("Initialising %s execution model", self.__class__.__name__)
        self.tx_builder.init()
        logger.info("Hot wallet %s has balance %s", self.tx_builder.get_gas_wallet_address(), self.tx_builder.get_gas_wallet_balance())

    def broadcast_and_resolve_old(
        self,
        state: State,
        trades: List[TradeExecution],
        routing_model: RoutingModel,
        confirmation_timeout: datetime.timedelta = datetime.timedelta(minutes=1),
        confirmation_block_count: int=0,
        stop_on_execution_failure=False,
    ):
        """Do the live trade execution.

        - Push trades to a live blockchain

        - Wait transactions to be mined

        - Based on the transaction result, update the state of the trade if it was success or not

        :param confirmation_block_count:
            How many blocks to wait until marking transaction as confirmed

        :confirmation_timeout:
            Max time to wait for a confirmation.

            We can use zero or negative values to simulate unconfirmed trades.
            See `test_broadcast_failed_and_repair_state`.

        :param stop_on_execution_failure:
            If any of the transactions fail, then raise an exception.
            Set for unit test.
        """

        web3 = self.web3

        logger.info("Using legacy broadcast")
        
        assert isinstance(confirmation_timeout, datetime.timedelta)

        broadcasted = broadcast(web3, native_datetime_utc_now(), trades)

        # if confirmation_timeout > datetime.timedelta(0):
        receipts = wait_trades_to_complete(
            web3,
            trades,
            max_timeout=confirmation_timeout,
            confirmation_block_count=confirmation_block_count,
        )

        self.resolve_trades(
            native_datetime_utc_now(),
            routing_model,
            state,
            broadcasted,
            receipts,
            stop_on_execution_failure=stop_on_execution_failure)

    def _raise_if_insufficient_buy_treasury(
        self,
        t: TradeExecution,
        onchain_treasury_balance,
        needed_usd,
        completed_trades: list,
        total_trade_count: int,
    ) -> None:
        """Abort the batch if a spot buy cannot be funded from the on-chain treasury.

        The next transaction would not go through even if we try, so better to abort here
        and inspect why this is happening.

        Cross-chain (satellite) trades are skipped: their reserve has been bridged to another
        chain via CCTP, so the home-chain treasury balance read via ``self.web3`` is
        legitimately empty and the comparison would always falsely trip.

        :raise ExecutionHaltableIssue:
            If a same-chain spot buy is underfunded. This is a special type of exception that
            causes ``store.sync()`` to save state in the ``start.py`` main loop exit.
        """

        is_cross_chain = t.pair.chain_id != self.chain_id
        if not t.is_spot() or not t.is_buy() or is_cross_chain:
            return

        if onchain_treasury_balance > needed_usd:
            return

        trades_done = len(completed_trades)
        total_sales = sum(c.get_executed_value() for c in completed_trades if c.is_sell())
        expected_sales = sum(c.planned_reserve for c in completed_trades if c.is_sell())
        total_sales = float(total_sales)
        expected_sales = float(expected_sales)
        total_sell_trades = len([c for c in completed_trades if c.is_sell()])
        total_sell_trades_failed = len([c for c in completed_trades if c.is_sell() and c.is_failed()])
        total_buy_trades = len([c for c in completed_trades if c.is_buy()])
        if expected_sales != 0:
            diff = (total_sales - expected_sales) / expected_sales
        else:
            diff = 0

        failed_trade = None
        failed_tx = None
        for c in completed_trades:
            failed_tx = c.get_failed_transaction()
            if failed_tx:
                tx_hash = failed_tx.tx_hash
                failed_trade = c
            else:
                tx_hash = None

            logger.error(
                "Completed trade: %s, expected reserve: %s, executed reserve: %s, price: %s, hash %s\nPrice structure: %s",
                c,
                c.planned_reserve,
                c.executed_reserve,
                c.executed_price,
                tx_hash,
                c.price_structure,
            )

        raise ExecutionHaltableIssue(
            f"Not enough treasury to buy token  in the middle of rebalance run, should not happen.\n" \
            f"Trades done: {trades_done}, total trades: {total_trade_count}, total sell trades: {total_sell_trades}, total sell trades failed: {total_sell_trades_failed}, total buy trades: {total_buy_trades}\n" \
            f"Balance: {onchain_treasury_balance:.2f}, USD needed: {needed_usd:.2f}\n" \
            f"Total sales: {total_sales:.2f} USD, expected sales: {expected_sales:.2f} USD, diff {diff:.2%}\n" \
            f"Failed trade: {failed_trade}, with failed tx {failed_tx}"
        )

    def broadcast_and_resolve_mev_blocker(
        self,
        routing_model: RoutingModel,
        state: State,
        trades: List[TradeExecution],
        confirmation_timeout: datetime.timedelta = datetime.timedelta(minutes=10),
        stop_on_execution_failure=False,
    ):
        """Sequential broadcast of txs.

        - Cannot broadcast another tx until previous is confirmed

        - For each trade, broadcast each transaction one by one

        - After all transactions of the trade are complete, resolve the trade
        """

        web3 = self.web3

        mev_blocker = get_mev_blocker_provider(web3)
        # assert mev_blocker or self.force_sequential_broadcast

        # Special path needed on Ethereum mainnet and MEV Blocker
        logger.info(
            "MEV blocker/sequential tx enabled broadcast, mev blocker: %s, sequential: %s, timeout %s",
            mev_blocker,
            self.force_sequential_broadcast,
            confirmation_timeout,
        )

        if not mev_blocker:
            # Anvil test path
            mev_blocker = web3.provider

        # Cache the (web3, broadcast provider) per chain so cross-chain (satellite) txs are
        # broadcast through their own chain's provider instead of the home-chain one. The MEV
        # blocker only exists on the home chain; satellite chains broadcast through their own
        # provider. Mirrors the per-chain selection in broadcast_and_resolve_multiple_nodes().
        chain_providers: dict[int, tuple] = {self.chain_id: (web3, mev_blocker)}

        asset, _ = state.portfolio.get_default_reserve_asset()
        treasury_token = fetch_erc20_details(
            self.web3,
            asset.address,
            cache=self.token_cache,
            chain_id=asset.chain_id,
        )
        balance_address = self.tx_builder.get_erc_20_balance_address()

        completed_trades = []

        # Broadcast and resolve one by one
        for t in trades:

            current_trade_tx_map = {}
            current_trade_receipts = {}

            needed_usd = t.get_value()

            onchain_treasury_balance = treasury_token.fetch_balance_of(balance_address)
            logger.info(
                "Onchain balance %f, before executing %s with value %s",
                onchain_treasury_balance,
                t,
                needed_usd,
            )

            # Trip wire if we have somehow miscalculated USD allocation for buy trades.
            self._raise_if_insufficient_buy_treasury(
                t,
                onchain_treasury_balance,
                needed_usd,
                completed_trades,
                len(trades),
            )

            for tx in t.blockchain_transactions:

                # Resolve which chain this tx belongs to, so cross-chain (satellite) txs are
                # broadcast through their own provider instead of the home-chain one.
                tx_chain_id = tx.chain_id or self.chain_id
                if tx_chain_id not in chain_providers:
                    assert self.web3config, f"web3config required to broadcast satellite-chain tx on chain {tx_chain_id}"
                    satellite_web3 = self.web3config.get_connection(ChainId(tx_chain_id))
                    satellite_provider = get_mev_blocker_provider(satellite_web3) or satellite_web3.provider
                    chain_providers[tx_chain_id] = (satellite_web3, satellite_provider)
                    logger.info("Sequential broadcast for tx on satellite chain %d", tx_chain_id)
                tx_web3, tx_provider = chain_providers[tx_chain_id]

                logger.info(
                    "MEV blocker resolve, tx: %s, nonce %d, trade: #%d, timeout %s",
                    tx.tx_hash,
                    tx.nonce,
                    t.trade_id,
                    confirmation_timeout,
                )

                signed_tx = SignedTransactionWithNonce(
                    rawTransaction=HexBytes(tx.signed_bytes),
                    hash=HexBytes(tx.tx_hash),
                    r=0,  # Not needed in this stage
                    s=0,  # Not needed in this stage
                    v=0,  # Not needed in this stage
                    address=tx.from_address,
                    nonce=tx.nonce,
                    source=tx.details,
                )

                # Fail if we have many txs and looks like we are low on gas.
                # This is additional check for perform_gas_level_check() that is only a warning
                gas_balance = tx_web3.eth.get_balance(tx.from_address)
                if gas_balance < self.min_balance_threshold * 10**18:
                    raise OutOfGasFunds(f"Out of gas - do not attempt to broadcast transactions. {tx.from_address} gas balance is {gas_balance/10**18}, needed {self.min_balance_threshold}")

                try:
                    receipts = wait_and_broadcast_multiple_nodes_mev_blocker(
                        tx_provider,
                        [signed_tx],
                        max_timeout=confirmation_timeout,
                    )
                except Exception as e:
                    logger.error("MEV blocker failed to broadcast: %s", e)
                    report_failure(native_datetime_utc_now(), state, t, stop_on_execution_failure)
                    break

                current_trade_tx_map[hexbytes_to_hex_str(signed_tx.hash)] = (t, tx)
                current_trade_receipts.update(receipts)

            else:
                # No problem with broadcasting, we got receipts
                t.mark_broadcasted(native_datetime_utc_now(), rebroadcast=False)

                self.resolve_trades(
                    native_datetime_utc_now(),
                    routing_model,
                    state,
                    current_trade_tx_map,
                    current_trade_receipts,
                    stop_on_execution_failure=stop_on_execution_failure
            )

            completed_trades.append(t)

    def _collect_signed_txs_by_chain(
        self,
        trades: List[TradeExecution],
        rebroadcast: bool,
        log_label: str,
    ) -> tuple[Dict[int, list[SignedTransactionWithNonce]], Dict[HexStr, tuple]]:
        """Collect signed transactions from trades for broadcasting."""
        txs_by_chain: Dict[int, list[SignedTransactionWithNonce]] = {}
        tx_map: Dict[HexStr, tuple] = dict()

        for t in trades:
            assert len(t.blockchain_transactions) > 0, f"Trade {t} does not have any blockchain transactions prepared"
            for tx in t.blockchain_transactions:
                assert tx.signed_bytes, f"Unsigned transaction: {tx}"
                assert tx.tx_hash is not None
                signed_tx = SignedTransactionWithNonce(
                    rawTransaction=HexBytes(tx.signed_bytes),
                    hash=HexBytes(tx.tx_hash),
                    r=0,  # Not needed in this stage
                    s=0,  # Not needed in this stage
                    v=0,  # Not needed in this stage
                    address=tx.from_address,
                    nonce=tx.nonce,
                    source=tx.details,
                )
                chain_id = tx.chain_id or self.chain_id
                txs_by_chain.setdefault(chain_id, []).append(signed_tx)
                logger.info("%s transaction %s, nonce %s, for trade\n:%s", log_label, signed_tx.hash.hex(), signed_tx.nonce, t)
                tx_map[hexbytes_to_hex_str(signed_tx.hash)] = (t, tx)

            t.mark_broadcasted(native_datetime_utc_now(), rebroadcast=rebroadcast)

        return txs_by_chain, tx_map

    def broadcast_and_resolve_multiple_nodes(
        self,
        routing_model: RoutingModel,
        state: State,
        trades: List[TradeExecution],
        confirmation_timeout: datetime.timedelta = datetime.timedelta(minutes=1),
        confirmation_block_count: int = 0,
        stop_on_execution_failure=False,
        rebroadcast=False,
    ):
        """Do the live trade execution using multiple nodes.

        See :py:func:`eth_defi.confirmation.wait_and_broadcast_multiple_nodes`

        :param state:
            The current state of the strategy

        :param trades:
            List of trades we need to execute on-chain

        :param confirmation_block_count:
            How many blocks to wait until marking transaction as confirmed

        :param confirmation_timeout:
            Max time to wait for a confirmation.

            We can use zero or negative values to simulate unconfirmed trades.
            See `test_broadcast_failed_and_repair_state`.

        :param stop_on_execution_failure:
            If any of the transactions fail, then raise an exception.
            Set for unit test.
        """
        assert isinstance(confirmation_timeout, datetime.timedelta)
        assert isinstance(routing_model, RoutingModel)

        web3 = self.web3
        logger.info(
            "Using multi-node broadcast for %s, mainnet fork flag is %s",
            web3.provider,
            self.mainnet_fork,
        )

        # Uncofirmed trade test, never confirm anything
        if confirmation_timeout == datetime.timedelta(0):
            logger.info("Unit test path of no confirmation")
            return

        txs_by_chain, tx_map = self._collect_signed_txs_by_chain(trades, rebroadcast, "Broadcasting")

        all_receipts = {}
        for chain_id, chain_txs in txs_by_chain.items():
            if chain_id != self.chain_id and self.web3config:
                chain_web3 = self.web3config.get_connection(ChainId(chain_id))
                logger.info("Broadcasting %d txs on satellite chain %d", len(chain_txs), chain_id)
            else:
                chain_web3 = web3
                logger.info("Normal tx broadcast for %d txs on default chain", len(chain_txs))

            receipts = wait_and_broadcast_multiple_nodes(
                chain_web3,
                chain_txs,
                max_timeout=confirmation_timeout,
                confirmation_block_count=confirmation_block_count,
                node_switch_timeout=datetime.timedelta(minutes=1),  # Rebroadcast every 1 minute
                check_nonce_validity=not rebroadcast,
                mine_blocks=self.mainnet_fork,
            )
            all_receipts.update(receipts)

        self.resolve_trades(
            native_datetime_utc_now(),
            routing_model,
            state,
            tx_map,
            all_receipts,
            stop_on_execution_failure=stop_on_execution_failure
        )

    def _execute_trade_batch(
        self,
        routing_model: RoutingModel,
        state: State,
        trades: List[TradeExecution],
        rebroadcast: bool,
    ) -> None:
        """Broadcast and settle one prepared trade batch."""
        force_sequential_broadcast = self.force_sequential_broadcast

        if isinstance(self.web3.provider, MEVBlockerProvider) or force_sequential_broadcast:
            self.broadcast_and_resolve_mev_blocker(
                routing_model,
                state,
                trades,
                # Explicitly set to False here to keep execution going
                stop_on_execution_failure=False,
            )
        elif isinstance(self.web3.provider, (FallbackProvider)):
            self.broadcast_and_resolve_multiple_nodes(
                routing_model,
                state,
                trades,
                confirmation_timeout=self.confirmation_timeout,
                confirmation_block_count=self.confirmation_block_count,
                rebroadcast=rebroadcast,
            )
        else:
            self.broadcast_and_resolve_old(
                state,
                trades,
                routing_model,
                confirmation_timeout=self.confirmation_timeout,
                confirmation_block_count=self.confirmation_block_count,
            )

    @staticmethod
    def _log_trade_outcome(trade: TradeExecution) -> None:
        """Log the final trade status after settlement and freeze handling."""
        status = trade.get_status().value
        route = trade.route or "-"
        revert_reason = trade.get_revert_reason()
        logger.info(
            "Trade outcome resolved: trade_id=%s status=%s route=%s tx_count=%d failed=%s revert_reason=%s",
            trade.trade_id,
            status,
            route,
            len(trade.blockchain_transactions),
            trade.is_failed(),
            revert_reason,
        )

    def _execute_trades_sequentially(
        self,
        ts: datetime.datetime,
        state: State,
        trades: List[TradeExecution],
        routing_model: RoutingModel,
        routing_state: RoutingState,
        check_balances: bool,
        rebroadcast: bool,
        triggered: bool,
    ) -> None:
        """Prepare and settle sorted trades individually before spending their proceeds.

        :param ts:
            Naive UTC strategy decision time used for failure handling.
        :param state:
            Authoritative portfolio and trade state.
        :param trades:
            Trades already ordered by execution priority.
        :param routing_model:
            Protocol dispatcher for preflight, signing and settlement.
        :param routing_state:
            Per-cycle router state.
        :param check_balances:
            Enable optional router balance checks. Cross-chain source-capital
            checks still apply when this is false.
        :param rebroadcast:
            Reuse prepared transactions without allocating capital again.
        :param triggered:
            Whether the batch contains triggered orders.
        :raises ExecutionHaltableIssue:
            A trade fails, a CCTP receive remains pending, or recorded settled
            source capital is insufficient. Completed trades remain recorded.
        """
        reason = routing_model.get_sequential_trade_execution_reason(trades)
        logger.warning(
            "Sequential trade execution enabled for %d trade(s)%s",
            len(trades),
            f": {reason}" if reason else "",
        )

        has_bridge_trades = any(t.pair.is_cctp_bridge() for t in trades)
        for idx, trade in enumerate(trades, start=1):
            if trade.get_status() == TradeStatus.expired:
                continue
            logger.info(
                "Sequential trade execution %d/%d: preparing trade_id=%s planned_value=%.6f pair=%s",
                idx,
                len(trades),
                trade.trade_id,
                trade.get_planned_value(),
                trade.pair.get_ticker(),
            )

            if not rebroadcast:
                # A venue can disable deposits after the strategy sizes a buy.
                # Expire it before start_execution() reserves any cash.
                preflight_refusal = routing_model.check_trade_before_execution(trade)
                # A sale refused by its minimum or by transaction preparation
                # may fund later buys or bridge transfers. A plain venue
                # refusal keeps them.
                expire_dependents = isinstance(preflight_refusal, VaultTradeMinimumCheckResult)
                if preflight_refusal is None:
                    # Build the trade's transactions without signing them.
                    # A vault trade whose verified gas limits the gas wallet
                    # cannot pay for is refused here, before any transaction
                    # is signed or any cash is reserved.
                    preflight_refusal = routing_model.prepare_trade_before_execution(
                        state,
                        routing_state,
                        trade,
                    )
                    expire_dependents = True
                if preflight_refusal is not None:
                    if isinstance(preflight_refusal, VaultTradeMinimumCheckResult):
                        preflight_reason = preflight_refusal.message
                        trade.other_data["execution_preflight_reason_code"] = preflight_refusal.reason_code.value
                    else:
                        preflight_reason = preflight_refusal
                    _expire_refused_trade(state, trade, trades[idx:], preflight_reason, expire_dependents)
                    self.sync_state_before_broadcast()
                    continue

            if not rebroadcast:
                is_bridge = trade.pair.is_cctp_bridge()
                needs_source_check = is_bridge or (
                    trade.is_buy() and not trade.is_internal_account_transfer() and (
                        has_bridge_trades
                        or state.portfolio.get_bridge_position_for_chain(trade.pair.get_funding_chain_id()) is not None
                    )
                )
                try:
                    if is_bridge and trade.is_sell():
                        # State allocates no capital for bridge-backs, so check them here.
                        bridge = state.portfolio.get_bridge_position_for_chain(trade.pair.get_destination_chain_id())
                        available = bridge.get_available_bridge_capital() if bridge else Decimal(0)
                        if not reduce_bridge_back_to_settled_cash(trades, idx - 1, available):
                            _expire_refused_trade(state, trade, [], "The sale left no cash to bridge back", expire_dependents=False)
                            self.sync_state_before_broadcast()
                            continue
                        if abs(trade.planned_quantity) > available:
                            raise NotEnoughMoney(f"Bridge-back needs {abs(trade.planned_quantity)}, available {available}")
                    # Reuse State's funding source, idle collateral and raw-unit dust rules.
                    state.start_execution(
                        native_datetime_utc_now(),
                        trade,
                        underflow_check=check_balances or needs_source_check,
                        triggered=triggered,
                    )
                except NotEnoughMoney as exc:
                    if not needs_source_check:
                        raise
                    _expire_planned_trades(state, trades[idx - 1:])
                    self.sync_state_before_broadcast()
                    raise ExecutionHaltableIssue(
                        f"Unsettled or insufficient source cash for trade #{trade.trade_id}: "
                        f"{exc}; remaining planned trades expired"
                    ) from exc
                if self.max_slippage is not None:
                    trade.planned_max_slippage = self.max_slippage

            routing_model.setup_trades(
                state=state,
                routing_state=routing_state,
                trades=[trade],
                check_balances=check_balances,
                rebroadcast=rebroadcast,
            )

            # setup_trades() may create a fail-closed checkpoint together with
            # signed transactions.  Persist both before any RPC broadcast: a
            # process crash after node acceptance must restart with the same
            # uncertainty marker, not refund possibly moved Safe capital.
            self.sync_state_before_broadcast()

            if trade.is_internal_account_transfer() or trade.pair.is_lighter_pool() or trade.is_paid_without_transaction():
                # A transfer between exchange accounts is executed off-chain by
                # setup_trades() and has no Ethereum transaction to broadcast or
                # receipt to read. A Lighter pool trade broadcasts its own saved
                # Safe transactions between API phases in setup_trades(). A
                # withdrawal Lighter's relayer has already paid needs no claim.
                # Settle all of them directly from the saved evidence.
                routing_model.settle_trade(self.web3, state, trade, receipts={})
            else:
                self._execute_trade_batch(
                    routing_model,
                    state,
                    [trade],
                    rebroadcast=rebroadcast,
                )

            freeze_position_on_failed_trade(ts, state, [trade])
            # Reporting can refuse an incomplete external-account valuation.
            # Keep every already-mined outcome durable before reporting or
            # proceeding to another trade in this sequential batch.
            self.sync_state_before_broadcast()
            self._log_trade_outcome(trade)

            if trade.is_failed():
                remaining_trade_ids = [remaining.trade_id for remaining in trades[idx:]]
                halt = ExecutionHaltableIssue(
                    "Sequential trade execution stopped after trade failure. "
                    f"Failed trade_id={trade.trade_id}, route={trade.route or '-'}, "
                    f"pair={trade.pair.get_ticker()}, revert_reason={trade.get_revert_reason()}, "
                    f"remaining_trade_ids={remaining_trade_ids}"
                )
                # After Hyper-AI trade #1936, three planned trades were still unsent. The
                # protocol router can prove where the failed trade's cash went.
                # Only its saved accounting repair makes it safe to continue
                # this batch with the portfolio's updated spendable balance.
                try:
                    routing_model.recover_failed_trade(state, trade)
                except Exception as recovery_error:
                    # Our custody checks have operator-facing messages. Provider
                    # errors can contain authenticated URLs or signed payloads.
                    detail = str(recovery_error) if isinstance(recovery_error, RepairAborted) else type(recovery_error).__name__
                    logger.error("Automatic recovery of failed trade #%s stopped: %s", trade.trade_id, detail)
                    raise ExecutionHaltableIssue(f"{halt}. Automatic recovery stopped: {detail}") from None
                else:
                    if trade.is_repaired():
                        continue
                raise halt

            if trade.pair.is_lighter_pool() and trade.is_vault_settlement_in_flight():
                # One operation owns the dedicated account until it settles.
                # Other venues may continue, but later pool trades must be
                # reconsidered by the next decision cycle without funding them.
                _expire_planned_trades(state, [
                    remaining for remaining in trades[idx:] if remaining.pair.is_lighter_pool()
                ])
                self.sync_state_before_broadcast()

            if trade.get_status() == TradeStatus.cctp_in_transit:
                _expire_planned_trades(state, trades[idx:])

                remaining_ids = [t.trade_id for t in trades[idx:]]
                raise ExecutionHaltableIssue(
                    f"CCTP bridge in transit — halting batch. "
                    f"In-transit trade_id={trade.trade_id}, "
                    f"remaining_trade_ids={remaining_ids}"
                )

    def _prepare_batch_before_execution(
        self,
        state: State,
        trades: list[TradeExecution],
        routing_model: RoutingModel,
        routing_state: RoutingState,
    ) -> list[TradeExecution]:
        """Let routers build and refuse batch trades before any of them starts.

        Batch execution reserves cash for every trade and then signs them all
        before broadcasting. A refusal raised while signing would leave the
        whole batch started. Ask each router first, in batch order, so a
        refused trade and the buys or bridge transfers it may fund expire
        before anything is reserved or signed. See
        :py:meth:`tradeexecutor.strategy.routing.RoutingModel.prepare_trade_before_execution`.

        :param state: Authoritative executor state.
        :param trades: Planned batch, in execution order.
        :param routing_model: Router for the batch.
        :param routing_state: Router state for this cycle.
        :return: Trades that remain to execute, in their original order.
        """
        expired_ids: set[int] = set()
        for idx, trade in enumerate(trades, start=1):
            if trade.trade_id in expired_ids:
                continue
            refusal = routing_model.prepare_trade_before_execution(state, routing_state, trade)
            if refusal is not None:
                expired = _expire_refused_trade(state, trade, trades[idx:], refusal, expire_dependents=True)
                expired_ids.update(t.trade_id for t in expired)
        if not expired_ids:
            return trades
        self.sync_state_before_broadcast()
        return [trade for trade in trades if trade.trade_id not in expired_ids]

    def execute_trades(
        self,
        ts: datetime.datetime,
        state: State,
        trades: List[TradeExecution],
        routing_model: RoutingModel,
        routing_state: RoutingState,
        check_balances=False,
        rebroadcast=False,
        triggered=False,
    ):
        if not trades:
            return

        routing_model.set_pre_broadcast_state_sync_callback(
            self.sync_state_before_broadcast,
        )

        for t in trades:
            if t.pair.is_exchange_account():
                assert t.is_exchange_account_transfer(), \
                    f"Unsupported unflagged exchange account trade: {t}"

        if self.disable_broadcast:
            return

        self.validate_confirmation_configuration()

        if routing_model.needs_sequential_trade_execution(trades) and not rebroadcast:
            self._execute_trades_sequentially(
                ts=ts,
                state=state,
                trades=trades,
                routing_model=routing_model,
                routing_state=routing_state,
                check_balances=check_balances,
                rebroadcast=rebroadcast,
                triggered=triggered,
            )
            return

        if not rebroadcast:
            trades = self._prepare_batch_before_execution(state, trades, routing_model, routing_state)
            if not trades:
                return
            state.start_execution_all(
                native_datetime_utc_now(),
                trades,
                max_slippage=self.max_slippage,
                rebroadcast=rebroadcast,
            )

        routing_model.setup_trades(
            state=state,
            routing_state=routing_state,
            trades=trades,
            check_balances=check_balances,
            rebroadcast=rebroadcast,
        )

        # See the sequential path above.  This deliberately occurs after
        # setup, because transaction hashes and route-specific safety metadata
        # do not exist at the runner's earlier pre-execution checkpoint.
        self.sync_state_before_broadcast()

        self._execute_trade_batch(
            routing_model,
            state,
            trades,
            rebroadcast=rebroadcast,
        )

        # Clean up failed trades
        freeze_position_on_failed_trade(ts, state, trades)
        for trade in trades:
            self._log_trade_outcome(trade)

    def validate_confirmation_configuration(self) -> None:
        """Check that live transaction confirmation can run before broadcasting.

        Zero confirmations would let the next trade read state from a node that
        has not applied the previous one. Only development chain ids and
        ``mainnet_fork`` are exempt: a plain Anvil given a real chain id needs
        ``confirmation_block_count=1``.

        :raise AssertionError:
            If ``confirmation_block_count`` is zero on a real chain id.
        """

        is_development_chain = self.web3.eth.chain_id in (
            ChainId.ethereum_tester.value,
            ChainId.anvil.value,
        )
        if not is_development_chain and not self.mainnet_fork:
            assert self.confirmation_block_count > 0, (
                f"confirmation_block_count set to {self.confirmation_block_count}"
            )

    def get_routing_state_details(self) -> RoutingStateDetails:
        return {
            "tx_builder": self.tx_builder,
            "token_cache": self.token_cache,
        }

    def update_confirmation_status(
        self,
        ts: datetime.datetime,
        tx_map: Dict[HexBytes, Tuple[TradeExecution, BlockchainTransaction]],
        receipts: Dict[HexBytes, dict]
    ) -> set[TradeExecution]:
        """First update the state of all transactions, as we now have receipt for them. Update the transaction confirmation status"""
        return update_confirmation_status(self.web3, ts, tx_map, receipts, web3config=self.web3config)
    
    def resolve_trades(
        self,
        ts: datetime.datetime,
        routing_model: RoutingModel,
        state: State,
        tx_map: Dict[HexStr, Tuple[TradeExecution, BlockchainTransaction]],
        receipts: Dict[HexBytes, dict],
        stop_on_execution_failure: bool = True
    ) -> None:
        """Apply confirmed trade outcomes before the runner reconciles its accounts.

        :py:meth:`broadcast_and_resolve_multiple_nodes` and the other broadcast
        paths share this boundary so routing-specific receipt analysis cannot be
        skipped. A staged vault recovery checkpoints its paid ticket here, then
        uses the existing pending-settlement sweep to attempt the finishing call.

        :param ts: Naive UTC time recorded for these execution outcomes.
        :param routing_model: Route-specific receipt interpreter, including vault routing.
        :param state: Portfolio state mutated by receipt analysis and settlement.
        :param tx_map: Transaction hash to original trade and signed transaction record.
        :param receipts: Mined receipts indexed by binary transaction hash.
        :param stop_on_execution_failure: Raise when receipt analysis reports a failed trade.
        :return: None; update existing trades and pending tickets in place.
        """

        assert isinstance(state, State)
        assert isinstance(routing_model, RoutingModel)

        web3 = self.web3

        trades = self.update_confirmation_status(ts, tx_map, receipts)

        # Then resolve trade status by analysis the tx receipt
        # if the blockchain transaction was successsful.
        # Also get the actual executed token counts.
        for trade in trades:
            routing_model.settle_trade(
                web3,
                state,
                trade,
                receipts,
                stop_on_execution_failure=stop_on_execution_failure,
            )

        if any(trade.other_data.get("vault_settlement_immediate") and trade.vault_settlement_pending_at is not None for trade in trades):
            # Use the ordinary persisted resolver now, rather than leave freed
            # public-vault assets idle until the next strategy cycle. A failed
            # finish stays pending with its exact signed transaction and ticket.
            self.sync_state_before_broadcast()
            self.resolve_pending_vault_settlements(state=state, ts=ts)

    def create_default_routing_model(
        self,
        strategy_universe: TradingStrategyUniverse,
    ) -> RoutingModel:
        """Get the default routing model for this executor.

        :return:

        """
        web3 = self.web3
        configurator = EthereumPairConfigurator(
            web3,
            strategy_universe,
            execution_model=self,
        )
        return GenericRouting(configurator)


# Only usage outside this module is UniswapV2ExecutionModelV0
def update_confirmation_status(
        web3: Web3,
        ts: datetime.datetime,
        tx_map: Dict[HexBytes, Tuple[TradeExecution, BlockchainTransaction]],
        receipts: Dict[HexBytes, dict],
        web3config=None,
    ) -> set[TradeExecution]:
        """First update the state of all transactions, as we now have receipt for them. Update the transaction confirmation status"""

        trades: set[TradeExecution] = set()

        # First update the state of all transactions,
        # as we now have receipt for them
        for tx_hash, receipt in receipts.items():
            try:
                trade, tx = tx_map[hexbytes_to_hex_str(tx_hash)]
            except KeyError as e:
                raise KeyError(f"{hexbytes_to_hex_str(tx_hash)} not in map keys: {list(tx_map.keys())}") from e
            # Update the transaction confirmation status
            status = receipt["status"] == 1
            block_number = receipt["blockNumber"]
            logger.info(
                "Resolved tx receipt as %s tx nonce: %d, hash: %s, function: %s(), contract %s, gas limit %s, block %s for trade %s; final trade outcome pending settlement",
                "success" if status else "reverted",
                tx.nonce,
                tx_hash.hex(),
                tx.function_selector,
                tx.contract_address,
                tx.get_gas_limit(),
                f"{block_number:,}",
                trade,
            )

            reason = None
            stack_trace = None

            # Resolve the correct web3 for this transaction's chain
            tx_web3 = web3
            if web3config and tx.chain_id and tx.chain_id != web3.eth.chain_id:
                tx_web3 = web3config.get_connection(ChainId(tx.chain_id))

            # Transaction failed,
            # try to get as much as information possible
            if status == 0:
                reason = fetch_transaction_revert_reason(tx_web3, tx_hash)

                if tx_web3.eth.chain_id == ChainId.anvil.value:
                    trace_data = trace_evm_transaction(tx_web3, tx_hash)
                    stack_trace = print_symbolic_trace(get_or_create_contract_registry(tx_web3), trace_data)

            tx.set_confirmation_information(
                ts=ts,
                block_number=receipt["blockNumber"],
                block_hash=receipt["blockHash"].hex(),
                realised_gas_units_consumed=receipt["gasUsed"],
                realised_gas_price=receipt.get("effectiveGasPrice", 0),
                status=status,
                revert_reason=reason,
                stack_trace=stack_trace,
            )
            trades.add(trade)
        
        return trades                


# Only usage outside this module is UniswapV2ExecutionModelV0


def translate_to_naive_swap(
        web3: Web3,
        deployment: UniswapV2Deployment,
        hot_wallet: HotWallet,
        t: TradeExecution,
        gas_fees: GasPriceSuggestion,
        base_token_details: TokenDetails,
        quote_token_details: TokenDetails,
    ):
    """Creates an AMM swap tranasction out of buy/sell.

    If buy tries to do the best execution for given `planned_reserve`.

    If sell tries to do the best execution for given `planned_quantity`.

    Route only between two pools - stablecoin reserve and target buy/sell.

    Any gas price is set by `web3` instance gas price strategy.

    :param t:
    :return: Unsigned transaction
    """

    if t.is_buy():
        amount0_in = int(t.planned_reserve * 10**quote_token_details.decimals)
        path = [quote_token_details.address, base_token_details.address]
        t.reserve_currency_allocated = t.planned_reserve
    else:
        # Reverse swap
        amount0_in = int(-t.planned_quantity * 10**base_token_details.decimals)
        path = [base_token_details.address, quote_token_details.address]
        t.reserve_currency_allocated = 0

    args = [
        amount0_in,
        0,
        path,
        hot_wallet.address,
        FOREVER_DEADLINE,
    ]

    # https://docs.uniswap.org/protocol/V2/reference/smart-contracts/router-02#swapexacttokensfortokens
    # https://web3py.readthedocs.io/en/stable/web3.eth.account.html#sign-a-contract-transaction
    tx = deployment.router.functions.swapExactTokensForTokens(
        *args,
    ).build_transaction({
        'chainId': web3.eth.chain_id,
        'gas': 350_000,  # Estimate max 350k gas per swap
        'from': hot_wallet.address,
    })

    apply_gas(tx, gas_fees)

    signed = hot_wallet.sign_transaction_with_new_nonce(tx)
    selector = deployment.router.functions.swapExactTokensForTokens

    # Create record of this transaction
    tx_info = t.tx_info = BlockchainTransaction()
    tx_info.set_target_information(
        web3.eth.chain_id,
        deployment.router.address,
        selector.fn_name,
        args,
        tx,
    )

    tx_info.set_broadcast_information(tx["nonce"], hexbytes_to_hex_str(signed.hash), hexbytes_to_hex_str(signed.rawTransaction))


def prepare_swaps(
        web3: Web3,
        hot_wallet: HotWallet,
        uniswap: UniswapV2Deployment,
        ts: datetime.datetime,
        state: State,
        instructions: List[TradeExecution],
        underflow_check=True) -> Dict[HexAddress, int]:
    """Prepare multiple swaps to be breoadcasted parallel from the hot wallet.

    :param underflow_check: Do we check we have enough cash in hand before trying to prepare trades.
        Note that because when executing sell orders first, we will have more cash in hand to make buys.

    :return: Token approvals we need to execute the trades
    """

    # Get our starting nonce
    gas_fees = estimate_gas_fees(web3)

    for idx, t in enumerate(instructions):

        base_token_details = fetch_erc20_details(web3, t.pair.base.checksum_address)
        quote_token_details = fetch_erc20_details(web3, t.pair.quote.checksum_address)

        assert base_token_details.decimals is not None, f"Bad token at {t.pair.base.address}"
        assert quote_token_details.decimals is not None, f"Bad token at {t.pair.quote.address}"

        state.portfolio.check_for_nonce_reuse(hot_wallet.current_nonce)

        translate_to_naive_swap(
            web3,
            uniswap,
            hot_wallet,
            t,
            gas_fees,
            base_token_details,
            quote_token_details,
        )

        if t.is_buy():
            state.portfolio.move_capital_from_reserves_to_spot_trade(t, underflow_check=underflow_check)

        t.started_at = native_datetime_utc_now()


def approve_tokens(
        web3: Web3,
        deployment: UniswapV2Deployment,
        hot_wallet: HotWallet,
        instructions: List[TradeExecution],
    ) -> List[SignedTransaction]:
    """Approve multiple ERC-20 token allowances for the trades needed.

    Each token is approved only once. E.g. if you have 4 trades using USDC,
    you will get 1 USDC approval.
    """

    signed = []

    approvals = Counter()

    for t in instructions:
        base_token_details = fetch_erc20_details(web3, t.pair.base.checksum_address)
        quote_token_details = fetch_erc20_details(web3, t.pair.quote.checksum_address)

        # Update approval counters for the whole batch
        if t.is_buy():
            approvals[quote_token_details.address] += int(t.planned_reserve * 10**quote_token_details.decimals)
        else:
            approvals[base_token_details.address] += int(-t.planned_quantity * 10**base_token_details.decimals)

    for tpl in approvals.items():
        token_address, amount = tpl

        assert amount > 0, f"Got a non-positive approval {token_address}: {amount}"

        token = get_deployed_contract(web3, "IERC20.json", token_address)

        logger.info("approve() ERC20: %s, amount: %s, to router: %s", token_address, deployment.router.address, amount)

        tx = token.functions.approve(
            deployment.router.address,
            amount,
        ).build_transaction({
            'chainId': web3.eth.chain_id,
            'gas': 100_000,  # Estimate max 100k per approval
            'from': hot_wallet.address,
        })
        signed.append(hot_wallet.sign_transaction_with_new_nonce(tx))

    return signed


def approve_infinity(
        web3: Web3,
        deployment: UniswapV2Deployment,
        hot_wallet: HotWallet,
        instructions: List[TradeExecution],
    ) -> List[SignedTransaction]:
    """Approve multiple ERC-20 token allowances for the trades needed.

    Each token is approved only once. E.g. if you have 4 trades using USDC,
    you will get 1 USDC approval.
    """

    signed = []

    approvals = Counter()

    for t in instructions:
        base_token_details = fetch_erc20_details(web3, t.pair.base.checksum_address)
        quote_token_details = fetch_erc20_details(web3, t.pair.quote.checksum_address)

        # Update approval counters for the whole batch
        if t.is_buy():
            approvals[quote_token_details.address] += int(t.planned_reserve * 10**quote_token_details.decimals)
        else:
            approvals[base_token_details.address] += int(-t.planned_quantity * 10**base_token_details.decimals)

    for tpl in approvals.items():
        token_address, amount = tpl

        assert amount > 0, f"Got a non-positive approval {token_address}: {amount}"

        token = get_deployed_contract(web3, "IERC20.json", token_address)

        logger.info("approve() infinity, ERC20: %s, to router: %s", token.address, deployment.router.address)
        tx = token.functions.approve(
            deployment.router.address,
            amount,
        ).build_transaction({
            'chainId': web3.eth.chain_id,
            'gas': 100_000,  # Estimate max 100k per approval
            'from': hot_wallet.address,
        })
        signed.append(hot_wallet.sign_transaction_with_new_nonce(tx))

    return signed


def confirm_approvals(
        web3: Web3,
        txs: List[SignedTransaction],
        confirmation_block_count=0,
        max_timeout=datetime.timedelta(minutes=5),
    ):
    """Wait until all transactions are confirmed.

    :param confirmation_block_count: How many blocks to wait for the transaction to settle

    :raise: If any of the transactions fail
    """
    logger.info("Confirming %d approvals, confirmation_block_count is %d", len(txs), confirmation_block_count)
    receipts = broadcast_and_wait_transactions_to_complete(
        web3,
        txs,
        confirmation_block_count=confirmation_block_count,
        max_timeout=max_timeout,
    )
    return receipts


def broadcast(
        web3: Web3,
        ts: datetime.datetime,
        instructions: List[TradeExecution],
        confirmation_block_count: int=0,
        ganache_sleep=0.5,
) -> Dict[HexBytes, Tuple[TradeExecution, BlockchainTransaction]]:
    """Broadcast multiple transactions and manage the trade executor state for them.

    .. note ::

        The node provider may or may not support broadcasting multiple transactions without confirming existing ones.
        For example, LlamaNode will give nonce too low error. We will try to deal with this in the middleware.

    :return: Map of transaction hashes to watch
    """

    warnings.warn('This function is deprecated. Use multi-node broadcasting instead', DeprecationWarning, stacklevel=2)

    logger.info("Broadcasting %d trades", len(instructions))

    res = {}
    # Another nonce guard
    nonces: Set[int] = set()

    broadcast_batch: List[SignedTransactionWithNonce] = []

    for t in instructions:
        assert len(t.blockchain_transactions) > 0, f"Trade {t} does not have any blockchain transactions prepared"
        for tx in t.blockchain_transactions:
            assert isinstance(tx.signed_bytes, str), f"Got signed transaction: {t.tx_info.signed_bytes}"
            assert tx.nonce not in nonces, "Nonce already used"
            nonces.add(tx.nonce)
            tx.broadcasted_at = ts
            res[tx.tx_hash] = (t, tx)
            # Only SignedTransaction.rawTransaction attribute is intresting in this point
            signed_tx = tx.get_tx_object()
            broadcast_batch.append(signed_tx)
            gas_limit = tx.get_gas_limit()
            logger.info("Broadcasting transaction %s for trade %s, gas limit is %s", t, tx, gas_limit)
        t.mark_broadcasted(native_datetime_utc_now())

    try:
        hashes = broadcast_transactions(web3, broadcast_batch, confirmation_block_count=confirmation_block_count)
    except Exception as e:
        # Node error:
        # This happens when Polygon chain is busy.
        # We want to add more error information here
        # ValueError: {'code': -32000, 'message': 'tx fee (6.23 ether) exceeds the configured cap (1.00 ether)'}
        for t in instructions:
            logger.error("Could not transactions for broadcast trade: %s", t)
            for tx in t.blockchain_transactions:
                logger.error("Transaction: %s, planned gas price: %s, gas limit: %s", tx, tx.get_planned_gas_price(), tx.get_gas_limit())
        raise e

    assert len(hashes) >= len(instructions), f"We got {len(hashes)} hashes for {len(instructions)} trades"
    return res


def wait_trades_to_complete(
        web3: Web3,
        trades: List[TradeExecution],
        confirmation_block_count=0,
        max_timeout=datetime.timedelta(minutes=5),
        poll_delay=datetime.timedelta(seconds=1)) -> Dict[HexBytes, dict]:
    """Watch multiple transactions executed at parallel.

    :return: Map of transaction hashes -> receipt
    """
    logger.info("Waiting %d trades to confirm, confirm block count %d, timeout %s", len(trades), confirmation_block_count, max_timeout)
    assert isinstance(confirmation_block_count, int)
    tx_hashes = []
    for t in trades:
        tx_hashes.extend(tx.tx_hash for tx in t.blockchain_transactions)
    receipts = wait_transactions_to_complete(web3, tx_hashes, confirmation_block_count, max_timeout, poll_delay)
    return receipts


def get_held_assets(web3: Web3, address: HexAddress, assets: List[AssetIdentifier]) -> Dict[str, Decimal]:
    """Get list of assets hold by the a wallet  ."""

    result = {}
    for asset in assets:
        token_details = fetch_erc20_details(web3, asset.checksum_address)
        balance = token_details.contract.functions.balanceOf(address).call()
        result[token_details.address.lower()] = Decimal(balance) / Decimal(10 ** token_details.decimals)
    return result
