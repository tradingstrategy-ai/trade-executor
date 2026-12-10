"""Map trades to different routing backends based on their type.

See :py:mod:`tradeexecutor.ethereum.routing_data` for per-chain and per-protocol configuration data.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Dict, TypeAlias, List, Tuple
import logging

from tradingstrategy.chain import ChainId
from web3 import Web3

from tradeexecutor.state.identifier import TradingPairIdentifier, normalise_custody_chain_id
from tradeexecutor.state.state import State
from tradeexecutor.state.trade import TradeExecution
from tradeexecutor.strategy.generic.pair_configurator import PairConfigurator
from tradeexecutor.strategy.redemption import VaultTradeMinimumCheckResult
from tradeexecutor.strategy.routing import RoutingModel, RoutingState
from tradeexecutor.strategy.trading_strategy_universe import TradingStrategyUniverse


logger = logging.getLogger(__name__)

#: Router name to router implementation mapping
#:
#: Router name is like "aave-3", "uniswap-v2" and so on
#:
#:
RoutingMap: TypeAlias = Dict[str, RoutingModel]


class GenericRoutingState(RoutingState):
    """Store one state per router.

    Strategy universe is part of the state, as it will change between
    trading strategy cycles (pairs are added and removed).
    """

    def __init__(
        self,
        strategy_universe: TradingStrategyUniverse,
        state_map: Dict[str, RoutingState]
    ):

        assert isinstance(strategy_universe, TradingStrategyUniverse)
        assert strategy_universe.data_universe.exchange_universe is not None,  "pair_universe is not initialised with exchange data"

        self.strategy_universe = strategy_universe
        self.state_map = state_map


class GenericRouting(RoutingModel):
    """Routes trade to a different routing backend depending on the trade type.

    Based on the pair and exchange data (contained within pairs),
    make choices which router should take the trade.

    Usually there is very direct map exchange -> router,
    as long as the router has the correct smart contract address
    information available for various contracts needed
    to perform the trade.
    """

    def __init__(
        self,
        pair_configurator: PairConfigurator | None,
        three_leg_resolution=True,
    ):
        self.pair_configurator = pair_configurator
        logger.info("Initialised %s", self)

        # Legacy support for old unit tests
        self.three_leg_resolution = three_leg_resolution

    def is_initialised(self) -> bool:
        return self.pair_configurator is not None

    def initialise(self, pair_configurator: PairConfigurator):
        """On a live trading loop GenericRouting gets instiated early, but does not yet have trading universe available.

        This methods allows us to initialise after we have loaded the universe data for the first time.
        """
        self.pair_configurator = pair_configurator

    def create_routing_state(
        self,
        universe: TradingStrategyUniverse,
        execution_details: object
    ) -> RoutingState:
        """Create a new routing state for this cycle.

        :param execution_details:
            A dict of whatever connects live execution to routing.
        """
        assert isinstance(universe, TradingStrategyUniverse)
        substates = {}
        for routing_id in self.pair_configurator.get_supported_routers():
            router = self.pair_configurator.get_config(routing_id, three_leg_resolution=self.three_leg_resolution).routing_model
            if router is None:
                # Protocols like hypercore_vault don't use routing —
                # positions are created via spoofed trades, not real swaps
                continue
            substates[routing_id.router_name] = router.create_routing_state(universe, execution_details)

        return GenericRoutingState(universe, substates)

    def get_router(self, pair: TradingPairIdentifier) -> RoutingModel:
        routing_id = self.pair_configurator.match_router(pair)
        protocol_config = self.pair_configurator.get_config(routing_id)
        router = protocol_config.routing_model
        return router, protocol_config

    def setup_trades(
        self,
        state: State,
        routing_state: GenericRoutingState,
        trades: List[TradeExecution],
        check_balances=False,
        rebroadcast=False,
    ):
        """Route trades.

        - The trade order must be preserved (sells must come before buys,
          so that we have cash)

        - Fills in Blockchain transaction details for each trade
          by using the corresponding router
        """

        assert isinstance(state, State)
        assert isinstance(routing_state, GenericRoutingState)

        for t in trades:
            if t.pair.is_exchange_account():
                assert t.is_exchange_account_transfer(), \
                    f"Unsupported unflagged exchange account trade: {t}"
            router, protocol_config = self.get_router(t.pair)
            # Set the router, so we know
            # in the post-trade analysis which route this trade took
            t.route = protocol_config.routing_id.router_name

            # Set the router state
            router_state = routing_state.state_map.get(protocol_config.routing_id.router_name)
            assert router_state, f"No router state for: {protocol_config.routing_id.router_name}, we have {list(routing_state.state_map.keys())}"

            router.set_pre_broadcast_state_sync_callback(
                getattr(self, "_pre_broadcast_state_sync_callback", None),
            )

            with self._use_trade_chain(router_state, t):
                router.setup_trades(
                    state=state,
                    routing_state=router_state,
                    trades=[t],
                    check_balances=check_balances,
                    rebroadcast=rebroadcast,
                )

    @contextmanager
    def _use_trade_chain(self, router_state: RoutingState | None, t: TradeExecution) -> Iterator[None]:
        """Temporarily point a router state at the chain the trade executes on.

        Multichain: if the trade targets a satellite chain, swap the
        ``tx_builder`` and ``web3`` so transactions are signed for, and
        contract calls hit, the correct chain. Both :py:meth:`setup_trades`
        and :py:meth:`prepare_trade_before_execution` use this, so a
        transaction prepared before a trade starts is built on the same chain
        it is signed on. The originals are restored on exit.

        :param router_state: The protocol router's state, or ``None`` if it has none.
        :param t: Trade about to be prepared or signed.
        """
        original_tx_builder = None
        original_web3 = None
        web3config = getattr(self.pair_configurator, 'web3config', None)
        if (web3config
            and hasattr(router_state, 'tx_builder')
            and router_state.tx_builder is not None):
            # For CCTP bridge buys, execution (depositForBurn) happens on
            # the source chain, not the pair's chain_id (which is the
            # destination chain where bridged value resides).
            if t.pair.is_cctp_bridge() and t.is_buy():
                trade_chain_id = t.pair.get_source_chain_id()
            else:
                trade_chain_id = t.pair.chain_id

            # Native-vault pairs carry synthetic dataset chain ids: 9999 for
            # Hypercore vaults and 9998 for Lighter public pools. Their EVM
            # transactions run on the custody chain, HyperEVM (999) and
            # Ethereum (1), where the satellite Safe, web3 connection and
            # deployer nonce live. satellite_vaults and web3config only know
            # real EVM chains. See normalise_custody_chain_id().
            trade_chain_id = normalise_custody_chain_id(trade_chain_id)

            if trade_chain_id != router_state.tx_builder.chain_id:
                from eth_defi.hotwallet import HotWallet as EthHotWallet
                from tradeexecutor.ethereum.tx import HotWalletTransactionBuilder
                satellite_web3 = web3config.get_connection(ChainId(trade_chain_id))
                original_tx_builder = router_state.tx_builder

                # Create a separate HotWallet with its own nonce counter
                # so the original wallet's nonce isn't corrupted
                satellite_wallet = EthHotWallet(original_tx_builder.hot_wallet.account)
                satellite_wallet.sync_nonce(satellite_web3)

                # For Lagoon vaults, wrap satellite chain transactions through
                # the satellite's TradingStrategyModuleV0 guard
                from tradeexecutor.ethereum.lagoon.tx import LagoonTransactionBuilder
                if isinstance(original_tx_builder, LagoonTransactionBuilder):
                    # Share the chain-to-Safe rule with the decision-time guard
                    # check, so both use the same TradingStrategyModuleV0.
                    from tradeexecutor.ethereum.lagoon.custody import UnresolvedLagoonCustody, resolve_lagoon_custody
                    satellite_vaults = getattr(self.pair_configurator, 'satellite_vaults', None) or {}
                    try:
                        satellite_vault = resolve_lagoon_custody(original_tx_builder, satellite_vaults, trade_chain_id)
                    except UnresolvedLagoonCustody as error:
                        raise AssertionError(str(error)) from error
                    router_state.tx_builder = LagoonTransactionBuilder(
                        satellite_vault, satellite_wallet, original_tx_builder.extra_gnosis_gas,
                    )
                else:
                    router_state.tx_builder = HotWalletTransactionBuilder(
                        satellite_web3, satellite_wallet,
                    )

                # Also swap the routing state's web3 for contract calls
                if hasattr(router_state, 'web3'):
                    original_web3 = router_state.web3
                    router_state.web3 = satellite_web3
        try:
            yield
        finally:
            # Restore originals after signing
            if original_tx_builder is not None:
                router_state.tx_builder = original_tx_builder
            if original_web3 is not None:
                router_state.web3 = original_web3

    def prepare_trade_before_execution(
        self,
        state: State,
        routing_state: GenericRoutingState,
        trade: TradeExecution,
    ) -> str | None:
        """Let the trade's protocol router prepare it on the chain it executes on.

        :param state: Authoritative executor state.
        :param routing_state: Per-router states for this cycle.
        :param trade: Still-planned trade about to start.
        :return: The protocol router's refusal reason, or ``None``.
        """
        router, protocol_config = self.get_router(trade.pair)
        if isinstance(router, RoutingModel) and type(router).prepare_trade_before_execution is RoutingModel.prepare_trade_before_execution:
            # Most routers prepare nothing. Skip the satellite builder swap,
            # which syncs a nonce over RPC, for every trade of a batch.
            return None
        router_state = routing_state.state_map.get(protocol_config.routing_id.router_name)
        with self._use_trade_chain(router_state, trade):
            return router.prepare_trade_before_execution(state, router_state, trade)

    def needs_sequential_trade_execution(
        self,
        trades: List[TradeExecution],
    ) -> bool:
        """Return ``True`` if any underlying router needs per-trade settlement."""
        for trade in trades:
            router, _ = self.get_router(trade.pair)
            if router.needs_sequential_trade_execution([trade]):
                return True
        return False

    def get_sequential_trade_execution_reason(
        self,
        trades: List[TradeExecution],
    ) -> str | None:
        """Return the first underlying router reason, if any."""
        for trade in trades:
            router, _ = self.get_router(trade.pair)
            reason = router.get_sequential_trade_execution_reason([trade])
            if reason:
                return reason
        return None

    def check_trade_before_execution(self, trade: TradeExecution) -> str | VaultTradeMinimumCheckResult | None:
        """Run amount and protocol checks before reserving any capital.

        :param trade: Planned trade about to start. An unknown deposit floor
            is recorded on the trade and permits the amount check to pass.
        :return: Venue refusal text, a structured vault minimum refusal, or ``None``.
        """
        pair = trade.pair
        router, config = self.get_router(pair)
        reason = router.check_trade_before_execution(trade)
        if reason is not None or not pair.is_vault():
            return reason

        # Preserve a venue-specific refusal without asking for an amount
        # minimum. For an admitted vault, refresh the terms after any earlier
        # trade legs since they may differ from the terms used to size it.
        is_buy = trade.is_buy()
        amount = trade.get_planned_reserve() if is_buy else -trade.planned_quantity
        check = config.pricing_model.check_vault_trade_minimum(pair, amount, is_buy=is_buy)
        if check is None or check.is_refusal:
            return check

        # Preserve the unknown-floor observation without expiring the deposit.
        trade.other_data["vault_trade_minimum_reason_code"] = check.reason_code.value
        trade.other_data["vault_trade_minimum_reason"] = check.message
        return None

    def recover_failed_trade(
        self,
        state: State,
        trade: TradeExecution,
    ) -> None:
        """Delegate recovery to the same route that settled the trade."""
        router = self.pair_configurator.get_routing(trade.pair)
        router.recover_failed_trade(state, trade)

    def settle_trade(
        self,
        web3: Web3,
        state: State,
        trade: TradeExecution,
        receipts: Dict[str, dict],
        stop_on_execution_failure=False,
    ):
        assert isinstance(state, State)
        assert isinstance(trade, TradeExecution)
        assert type(receipts) == dict
        assert trade.route is not None, f"TradeExecution lacks TradeExecution.route, it was not executed with GenericRouter?\n{trade}"

        router = self.pair_configurator.get_routing(trade.pair)

        # Multichain: use the satellite chain's web3 if the trade
        # was executed on a different chain than the default.
        web3config = getattr(self.pair_configurator, 'web3config', None)
        # For CCTP bridge buys, execution (depositForBurn) happens on
        # the source chain, not the pair's chain_id (destination).
        if trade.pair.is_cctp_bridge() and trade.is_buy():
            trade_chain_id = trade.pair.get_source_chain_id()
        else:
            trade_chain_id = normalise_custody_chain_id(trade.pair.chain_id)
        if web3config and trade_chain_id != web3.eth.chain_id:
            web3 = web3config.get_connection(ChainId(trade_chain_id))

        return router.settle_trade(
            web3,
            state,
            trade,
            receipts,
            stop_on_execution_failure,
        )
