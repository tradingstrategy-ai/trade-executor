"""Perform a test trade on a universe."""
import datetime
import calendar
import logging
from decimal import Decimal
from typing import Callable

from web3 import Web3

from eth_defi.compat import native_datetime_utc_now
from eth_defi.erc_4626.vault_protocol.gains.testing import force_ostium_v15_settlement
from eth_defi.erc_4626.vault_protocol.gains.vault import OstiumVault, OstiumVersion
from eth_defi.provider.anvil import fund_erc20_on_anvil, is_anvil, mine
from eth_defi.token import USDC_NATIVE_TOKEN, fetch_erc20_details
from eth_defi.vault.deposit_redeem import (
    AsyncVaultRequestStatus,
    UnsupportedVaultSimulation,
    VaultDepositManager,
    VaultForcedSettlementResult,
)
from tradeexecutor.state.identifier import TradingPairIdentifier
from tradingstrategy.chain import ChainId
from tradingstrategy.lending import LendingReserveDescription
from tradingstrategy.universe import Universe
from tradingstrategy.pair import HumanReadableTradingPairDescription
from tradingstrategy.exchange import ExchangeUniverse

from tradeexecutor.ethereum.cctp.planner import _find_bridge_pair
from tradeexecutor.cli.vault_test_trade import check_vault_test_capacity, check_vault_test_closed, get_test_position, is_synchronous_deposit_vault_test
from tradeexecutor.ethereum.enzyme.vault import EnzymeVaultSyncModel
from tradeexecutor.ethereum.vault.settlement_retry import check_and_resolve_vault_settlements
from tradeexecutor.ethereum.vault.vault_routing import get_vault_for_pair
from tradeexecutor.ethereum.vault.vault_live_pricing import VaultPricing
from tradeexecutor.ethereum.web3config import TEST_CHAIN_IDS, Web3Config
from tradeexecutor.exchange_account.lighter import LIGHTER_MASTER_ACCOUNT_ID, find_lighter_account_pair, get_lighter_account_id, is_lighter_exchange_account_pair
from tradeexecutor.state.trade import TradeExecution, TradeFlag, TradeStatus
from tradeexecutor.state.types import Percent
from tradeexecutor.statistics.core import update_statistics
from tradeexecutor.statistics.statistics_table import serialise_long_short_stats_as_json_table
from tradeexecutor.strategy.execution_context import ExecutionMode
from tradeexecutor.strategy.sync_model import SyncModel
from tradeexecutor.strategy.vault_protocol import get_vault_test_trade_time_skip_seconds, resolve_vault_protocol_rules
from tradeexecutor.utils.accuracy import sum_decimal
from tradeexecutor.state.state import State
from tradeexecutor.strategy.execution_model import ExecutionModel
from tradeexecutor.strategy.generic.generic_pricing_model import GenericPricing
from tradeexecutor.strategy.pandas_trader.position_manager import PositionManager
from tradeexecutor.strategy.pricing_model import PricingModel
from tradeexecutor.strategy.routing import RoutingModel, RoutingState
from tradeexecutor.strategy.trading_strategy_universe import TradingStrategyUniverse, translate_trading_pair

logger = logging.getLogger(__name__)


def _advance_test_trade_time(web3: Web3, pricing_model: PricingModel, pair: TradingPairIdentifier, seconds: int) -> None:
    """Respect deposit locks when advancing an Anvil test chain's clock.

    Vault metadata identifies deposit manager adapters that report a deposit lock
    for the account holding the shares. Query that account's unlock time and
    extend a positive wait if needed. Other adapters report when withdrawals settle; those
    times cannot tell us when a new withdrawal may be requested. Protocol overlays
    set this distinction when vault data is converted to trading pairs.

    A zero wait skips the lock adjustment so immediate-withdrawal tests still
    exercise the refusal. A connection to a live chain is rejected.

    :param web3: Anvil connection to the chain holding the asset.
    :param pricing_model: Pricing route used to find the vault and share owner.
    :param pair: Selected vault or other traded asset.
    :param seconds: Requested simulated wait, in seconds, before any lock adjustment.
    """
    assert is_anvil(web3), "Test-trade time advancement requires Anvil"
    target = web3.eth.get_block("latest")["timestamp"] + seconds
    rules = (pair.get_vault_protocol_rules() or resolve_vault_protocol_rules(pair)) if pair.is_vault() else None
    if seconds > 0 and rules is not None and rules.redemption_delay_is_deposit_lock:
        pricing = pricing_model.route(pair) if isinstance(pricing_model, GenericPricing) else pricing_model
        if isinstance(pricing, VaultPricing):
            owner = pricing.get_owner_address(pair)
            if owner is not None:
                unlock = pricing.get_vault(pair).get_deposit_manager().get_redemption_delay_over(owner)
                if unlock is not None:
                    target = max(target, calendar.timegm(unlock.utctimetuple()) + 1)
    logger.info("Advancing test-trade fork to %s, including any known vault deposit lock", target)
    mine(web3, timestamp=target)


def resolve_test_pair(
    universe: TradingStrategyUniverse,
    pair: TradingPairIdentifier | HumanReadableTradingPairDescription,
) -> TradingPairIdentifier:
    """Resolve an explicit chain/address without an address-only dataset lookup."""
    if isinstance(pair, TradingPairIdentifier):
        return pair
    if len(pair) == 2:
        matches = [p for p in universe.iterate_pairs() if p.chain_id == int(pair[0]) and p.pool_address.lower() == pair[1].lower()]
        if len(matches) != 1:
            raise ValueError(f"Expected one pair for chain/address {pair}, found {len(matches)}")
        return matches[0]
    data_universe = universe.data_universe
    exchanges = ExchangeUniverse.from_collection(data_universe.exchanges) if data_universe.exchanges else data_universe.exchange_universe
    if exchanges is None:
        raise RuntimeError("You need to provide the exchange_universe when creating the universe")
    return translate_trading_pair(data_universe.pairs.get_pair(*pair, exchange_universe=exchanges))


class BridgeProceedsUnavailable(RuntimeError):
    """A satellite vault redemption cannot safely fund the CCTP return burn."""


def _update_test_trade_statistics(state: State, *, enabled: bool) -> None:
    """Refresh statistics when a normal test trade needs persisted analytics."""

    if not enabled:
        return

    long_short_metrics_latest = serialise_long_short_stats_as_json_table(state, None)
    update_statistics(
        native_datetime_utc_now(),
        state.stats,
        state.portfolio,
        ExecutionMode.real_trading,
        long_short_metrics_latest=long_short_metrics_latest,
    )


def _serialise_forced_vault_settlement(
    deposit_manager: VaultDepositManager,
    direction: str,
    settlement: VaultForcedSettlementResult,
) -> dict:
    """Convert manager-owned Anvil settlement evidence to JSON-safe values."""

    def serialise_status(status: AsyncVaultRequestStatus | None) -> str | None:
        return status.value if status is not None else None

    def serialise_hash(tx_hash) -> str:
        value = tx_hash.hex()
        return value if value.startswith("0x") else f"0x{value}"

    # A fork "claimable" is not solvency: an Anvil driver may top the Safe up
    # with synthetic liquidity to prove the settlement mechanism.  eth-defi
    # discloses that through synthetic_assets_injected_raw; persist it so a
    # green settlement is never mistaken for a live-solvent vault.
    synthetic_assets_injected_raw = getattr(
        settlement, "synthetic_assets_injected_raw", 0
    )
    return {
        "manager": deposit_manager.__class__.__name__,
        "direction": direction,
        "settlement_required": settlement.settlement_required,
        "status_before": serialise_status(settlement.status_before),
        "status_after": serialise_status(settlement.status_after),
        "synthetic_assets_injected_raw": str(synthetic_assets_injected_raw),
        "synthetic_liquidity_injected": bool(synthetic_assets_injected_raw),
        "transaction_hashes": [
            serialise_hash(tx_hash) for tx_hash in settlement.transaction_hashes
        ],
    }


def _materialise_bridge_on_anvil(
    web3config,
    routing_model: RoutingModel,
    bridge_pair: TradingPairIdentifier,
    dest_chain_id: int,
    fallback_recipient: str,
    bridge_trade,
):
    """Mint USDC on destination Anvil fork to simulate bridge completion.

    On Anvil forks, CctpBridgeRouting uses skip_attestation=True which marks
    the bridge trade as success after burn confirmation, but USDC does not
    physically arrive on the destination chain. This helper materialises
    the tokens by minting directly on the destination Anvil fork.

    The mint recipient is resolved from the CCTP routing model's
    custody_address_resolver, matching what CctpBridgeRouting.setup_trades()
    uses for the real depositForBurn call. For Lagoon/Safe multichain setups
    this is the per-chain Safe address, not the hot wallet.
    """
    # Resolve mint recipient from CCTP routing config
    pair_config = routing_model.pair_configurator.get_config(
        routing_model.pair_configurator.match_router(bridge_pair)
    )
    cctp_routing = pair_config.routing_model
    if hasattr(cctp_routing, 'custody_address_resolver') and cctp_routing.custody_address_resolver:
        recipient = cctp_routing.custody_address_resolver(dest_chain_id)
    else:
        recipient = fallback_recipient

    dest_web3 = web3config.get_connection(ChainId(dest_chain_id))
    usdc_address = USDC_NATIVE_TOKEN[dest_chain_id]

    # Derive raw amount from executed trade using token decimals.
    # fund_erc20_on_anvil uses anvil_setStorageAt which OVERWRITES the balance,
    # so we must read the existing balance first and add to it.
    dest_usdc = fetch_erc20_details(dest_web3, usdc_address)
    if bridge_trade.is_buy():
        bridged_amount = abs(bridge_trade.executed_quantity)
    else:
        bridged_amount = bridge_trade.executed_reserve
    bridge_amount_raw = dest_usdc.convert_to_raw(bridged_amount)
    existing_balance_raw = dest_usdc.contract.functions.balanceOf(
        Web3.to_checksum_address(recipient)
    ).call()
    total_raw = existing_balance_raw + bridge_amount_raw

    logger.info(
        "Anvil fork: materialising %s USDC on chain %s for %s (existing balance: %s)",
        bridged_amount, ChainId(dest_chain_id).get_name(), recipient,
        dest_usdc.convert_to_decimals(existing_balance_raw),
    )
    fund_erc20_on_anvil(dest_web3, usdc_address, recipient, total_raw)


def _is_cctp_received(bridge_trade) -> bool:
    """Did a confirmed ``receiveMessage`` deliver this bridge transfer on its destination?

    Anvil runs without forged attestations skip the receive and need USDC
    materialised; a run with a real receive must not be credited twice.

    :param bridge_trade:
        Successful CCTP bridge trade.
    :return:
        ``True`` when a successful receive transaction is recorded.
    """
    return any(
        tx.function_selector == "receiveMessage" and tx.status
        for tx in bridge_trade.blockchain_transactions
    )


def _get_cctp_custody_address(
    routing_model: RoutingModel,
    bridge_pair: TradingPairIdentifier,
    chain_id: int,
    fallback_address: str,
) -> str:
    """Resolve the address which actually holds bridged USDC on one chain."""

    pair_config = routing_model.pair_configurator.get_config(
        routing_model.pair_configurator.match_router(bridge_pair)
    )
    cctp_routing = pair_config.routing_model
    if (
        hasattr(cctp_routing, "custody_address_resolver")
        and cctp_routing.custody_address_resolver
    ):
        return cctp_routing.custody_address_resolver(chain_id)
    return fallback_address


def _refuse_skipped_purchase(trade: TradeExecution) -> None:
    """Stop a test trade whose purchase the venue refused.

    ``is_success()`` accepts a repaired trade, but it bought nothing to close.
    """
    if trade.is_repaired():
        raise RuntimeError(f"The purchase of {trade.pair.get_ticker()} was refused by the venue and skipped. {trade.notes}")


def _record_satellite_redemption_balance(
    *,
    web3config,
    routing_model: RoutingModel,
    bridge_pair: TradingPairIdentifier,
    bridge_position,
    pair: TradingPairIdentifier,
    fallback_address: str,
) -> None:
    """Persist the pre-redemption satellite USDC balance for bridge-back sizing.

    The caller synchronises the state before broadcasting the redemption in
    real mode.  A later balance must never be repurposed as this baseline.
    """

    chain_id = pair.get_funding_chain_id()
    custody_address = _get_cctp_custody_address(
        routing_model,
        bridge_pair,
        chain_id,
        fallback_address,
    )
    token = fetch_erc20_details(
        web3config.get_connection(ChainId(chain_id)),
        pair.quote.address,
        chain_id=chain_id,
    )
    balance = token.fetch_balance_of(custody_address)
    bridge_position.other_data["vault_test_satellite_redemption"] = {
        "schema_version": 1,
        "vault_id": f"{pair.chain_id}-{pair.pool_address}",
        "chain_id": chain_id,
        "token_address": pair.quote.address,
        "custody_address": custody_address,
        "balance_before": str(balance),
    }


def _get_satellite_bridge_back_amount(
    *,
    web3config,
    routing_model: RoutingModel,
    bridge_pair: TradingPairIdentifier,
    bridge_position,
    pair: TradingPairIdentifier,
    redemption_trade,
    fallback_address: str,
) -> Decimal:
    """Reconcile CCTP burn size to the completed vault redemption proceeds.

    The bridge accounting ledger can contain a planned amount which is larger
    than a lossy redemption's token balance.  Use the smaller of independently
    observed wallet proceeds and the vault receipt analysis, retaining the
    measured custody balance and any difference in diagnostic metadata.
    """

    expected_vault_id = f"{pair.chain_id}-{pair.pool_address}"
    chain_id = pair.get_funding_chain_id()
    metadata = bridge_position.other_data.get("vault_test_satellite_redemption", {})
    custody_address = metadata.get("custody_address") or _get_cctp_custody_address(
        routing_model,
        bridge_pair,
        chain_id,
        fallback_address,
    )
    token = fetch_erc20_details(
        web3config.get_connection(ChainId(chain_id)),
        pair.quote.address,
        chain_id=chain_id,
    )
    analysed_proceeds = redemption_trade.executed_reserve
    if analysed_proceeds is None or analysed_proceeds <= 0:
        raise BridgeProceedsUnavailable(
            "bridge_proceeds_unavailable: vault redemption has no executed USDC proceeds"
        )
    if pair.is_lighter_pool():
        # The exact same claim also returns idle collateral. It is custody
        # cash (not pool profit), but must come home before investor redemption.
        analysed_proceeds += Decimal(redemption_trade.other_data.get("lighter_pool", {}).get("idle_swept", "0"))

    balance_after = token.fetch_balance_of(custody_address)
    if (
        metadata.get("vault_id") != expected_vault_id
        or metadata.get("balance_before") is None
    ):
        # A state written before baseline persistence can still be resumed when
        # the settled manager analysis has already established the exact
        # proceeds.  Never replace this branch with a fresh balance baseline:
        # it would turn pre-existing USDC into redemption proceeds.
        bridge_amount = min(balance_after, analysed_proceeds)
        if bridge_amount <= 0:
            raise BridgeProceedsUnavailable(
                "bridge_proceeds_unavailable: legacy redemption has no USDC available "
                f"for {expected_vault_id}"
            )
        bridge_position.other_data["vault_test_satellite_redemption"] = {
            "schema_version": 1,
            "vault_id": expected_vault_id,
            "chain_id": chain_id,
            "token_address": pair.quote.address,
            "custody_address": custody_address,
            "balance_before": None,
            "balance_after": str(balance_after),
            "wallet_proceeds": None,
            "analysed_proceeds": str(analysed_proceeds),
            "bridge_back_amount": str(bridge_amount),
            "residual": str(balance_after - bridge_amount),
            "redemption_trade_id": redemption_trade.trade_id,
            "recovered_from_manager_analysis": True,
        }
        return bridge_amount

    balance_before = Decimal(metadata["balance_before"])
    wallet_proceeds = max(balance_after - balance_before, Decimal(0))

    bridge_amount = min(wallet_proceeds, analysed_proceeds)
    if bridge_amount <= 0:
        raise BridgeProceedsUnavailable(
            "bridge_proceeds_unavailable: no newly available satellite USDC after redemption"
        )

    metadata.update(
        {
            "balance_after": str(balance_after),
            "wallet_proceeds": str(wallet_proceeds),
            "analysed_proceeds": str(analysed_proceeds),
            "bridge_back_amount": str(bridge_amount),
            "residual": str(balance_after - bridge_amount),
            "redemption_trade_id": redemption_trade.trade_id,
        }
    )
    bridge_position.other_data["vault_test_satellite_redemption"] = metadata
    return bridge_amount


def _record_planned_bridge_back(
    bridge_position,
    bridge_back_trade,
) -> None:
    """Persist the planned burn identity before it can be broadcast."""

    metadata = bridge_position.other_data.setdefault(
        "vault_test_satellite_redemption",
        {},
    )
    metadata["bridge_back_trade_id"] = bridge_back_trade.trade_id


def _get_completed_satellite_redemption_trade(position):
    """Return the latest successful vault sell used to fund bridge-back."""

    trade = max(
        (
            candidate
            for candidate in position.trades.values()
            if candidate.is_sell() and candidate.is_success()
        ),
        key=lambda candidate: candidate.trade_id,
        default=None,
    )
    assert trade is not None, f"No completed satellite redemption on {position}"
    return trade


def _get_pending_bridge_back_trade(bridge_position):
    """Return an already-started CCTP burn so a resume cannot duplicate it."""

    return max(
        (
            trade
            for trade in bridge_position.trades.values()
            if trade.is_sell()
            and trade.get_status() in {
                TradeStatus.started,
                TradeStatus.broadcasted,
                TradeStatus.cctp_in_transit,
            }
        ),
        key=lambda trade: trade.trade_id,
        default=None,
    )


def _make_cross_chain_test_trade(
    web3: "Web3",
    web3config,
    execution_model: ExecutionModel,
    pricing_model: "PricingModel",
    sync_model: "SyncModel",
    state: State,
    universe: TradingStrategyUniverse,
    routing_model: RoutingModel,
    routing_state: RoutingState,
    position_manager: PositionManager,
    pair: TradingPairIdentifier,
    bridge_pair: TradingPairIdentifier,
    amount: Decimal,
    max_slippage: float,
    buy_only: bool,
    close_only: bool,
    gas_at_start,
    hot_wallet,
    reserve_currency: str,
    reserve_currency_at_start: float,
    trade_flags: set[TradeFlag] | None = None,
    force_async_settlement_on_anvil: bool = True,
    anvil_time_skip_seconds: int = 24 * 3600,
    update_statistics_after_trade: bool = True,
    sync_state_callback: Callable[[], None] | None = None,
):
    """Cross-chain test trade: bridge in, open position, close position, bridge out.

    Handles satellite-chain pairs by automatically injecting CCTP bridge
    trades before opening and after closing positions.

    On real mainnet, CctpBridgeRouting.settle_trade() handles attestation
    and receiveMessage automatically. On Anvil forks, USDC is materialised
    via fund_erc20_on_anvil() after bridge trades succeed.
    """
    if trade_flags is None:
        trade_flags = {TradeFlag.test_trade}

    assert isinstance(pricing_model, GenericPricing), \
        f"Cross-chain test trades require GenericPricing, got {type(pricing_model)}"
    assert hasattr(routing_model, 'pair_configurator'), \
        f"Cross-chain test trades require GenericRouting with pair_configurator, got {type(routing_model)}"

    # Verify both pairs are routable
    try:
        pricing_model.route(bridge_pair)
        pricing_model.route(pair)
    except Exception as e:
        raise RuntimeError(
            f"Pricing model cannot route cross-chain pairs. "
            f"Bridge pair: {bridge_pair.get_ticker()}, satellite pair: {pair.get_ticker()}"
        ) from e

    assert web3config is not None, "Cross-chain test trades require web3config"

    ts = native_datetime_utc_now()
    chain_name = ChainId(pair.chain_id).get_name()
    notes = "A test trade created with perform-test-trade command line command"
    # Judged from the home connection. We assume a home-chain Anvil fork implies
    # the satellite chain is also a fork (the cross-chain test harness forks both;
    # production forks neither), so this also governs satellite force-settlement.
    on_anvil = is_anvil(web3)
    # The custody chain: a Lighter pool (dataset chain 9998) uses the Ethereum Safe.
    dest_chain_id = pair.get_funding_chain_id()

    def _settle_satellite_async_trade(trade) -> bool:
        return _resolve_satellite_async_settlement(
            trade=trade,
            on_anvil=on_anvil,
            web3config=web3config,
            dest_chain_id=dest_chain_id,
            chain_name=chain_name,
            state=state,
            execution_model=execution_model,
            force_on_anvil=force_async_settlement_on_anvil,
        )

    if close_only:
        # Close-only: find existing positions and close them
        satellite_position = state.portfolio.get_position_by_trading_pair(pair)
        # A resumed async redemption has already moved its position to closed.
        # Select the newest matching position: earlier test attempts can remain
        # in the same state file and must not supply their redemption proceeds.
        closed_satellite_position = max(
            (
                position
                for position in state.portfolio.closed_positions.values()
                if position.pair == pair and all(t.is_test() for t in position.trades.values())
            ),
            key=lambda position: position.position_id,
            default=None,
        )
        if satellite_position is None and closed_satellite_position is None:
            raise RuntimeError(
                f"Close-only mode but no position for {pair.get_ticker()} on {chain_name}."
            )

        bridge_position = state.portfolio.get_bridge_position_for_chain(dest_chain_id)
        if bridge_position is None or not bridge_position.is_open():
            raise RuntimeError(
                f"Close-only mode but no open bridge position for chain {chain_name}."
            )

        # A pending exit from an earlier run is resumed, never requested again.
        if satellite_position is not None and satellite_position.has_pending_vault_settlement():
            pending_exit = next(t for t in satellite_position.trades.values() if t.get_status() == TradeStatus.vault_settlement_pending)
            logger.info("Cross-chain close resumes pending trade #%d on %s", pending_exit.trade_id, chain_name)
            execution_model.resolve_pending_vault_settlements(state=state, ts=native_datetime_utc_now())
            if sync_state_callback is not None:
                sync_state_callback()
            if pending_exit.get_status() == TradeStatus.vault_settlement_pending:
                logger.info("Satellite trade #%d remains pending; rerun close-only later. No new request was created.", pending_exit.trade_id)
                return
            _refuse_skipped_purchase(pending_exit)
            assert pending_exit.is_success(), f"Resumed satellite trade failed: {pending_exit.get_revert_reason()}"
            if pending_exit.is_buy():
                logger.info("Pending satellite deposit #%d completed; rerun close-only to exit.", pending_exit.trade_id)
                return
            satellite_position = None
            closed_satellite_position = state.portfolio.get_position_by_id(pending_exit.position_id)

        # Step 1: Close satellite position, unless an earlier async redemption
        # has now settled and only its bridge-back leg remains.
        if satellite_position is not None:
            logger.info("Cross-chain close step 1: closing %s on %s", pair.get_ticker(), chain_name)
            if on_anvil:
                # The vault lock-up is enforced on the satellite chain, not on
                # the home-chain connection passed to make_test_trade().
                logger.info("Skipping satellite time forward by %d seconds", anvil_time_skip_seconds)
                dest_web3 = web3config.get_connection(ChainId(dest_chain_id))
                _advance_test_trade_time(dest_web3, pricing_model, pair, anvil_time_skip_seconds)
            _record_satellite_redemption_balance(
                web3config=web3config,
                routing_model=routing_model,
                bridge_pair=bridge_pair,
                bridge_position=bridge_position,
                pair=pair,
                fallback_address=hot_wallet.address,
            )
            # Persist the observed balance before the close can move USDC.
            if sync_state_callback is not None:
                sync_state_callback()
            ts = native_datetime_utc_now()
            position_manager = PositionManager(
                ts, universe, state, pricing_model,
                default_slippage_tolerance=max_slippage,
            )
            trades = position_manager.close_position(
                satellite_position, notes=notes, flags=trade_flags,
            )
            execution_model.execute_trades(ts, state, trades, routing_model, routing_state)
            if _settle_satellite_async_trade(trades[0]):
                return
            assert trades[0].is_success(), f"Satellite close failed: {trades[0].get_revert_reason()}"
        else:
            logger.info("Cross-chain close step 1 already settled; continuing with bridge back")

        # Step 2: Bridge back only the USDC made available by redemption.
        logger.info("Cross-chain close step 2: bridging back from %s", chain_name)
        pending_bridge_back = _get_pending_bridge_back_trade(bridge_position)
        if pending_bridge_back is not None:
            logger.info(
                "Cross-chain close step 2 already has bridge-back trade #%d in %s; not creating a duplicate burn",
                pending_bridge_back.trade_id,
                pending_bridge_back.get_status(),
            )
            return
        redemption_position = satellite_position or closed_satellite_position
        redemption_trade = _get_completed_satellite_redemption_trade(redemption_position)
        bridge_back_amount = _get_satellite_bridge_back_amount(
            web3config=web3config,
            routing_model=routing_model,
            bridge_pair=bridge_pair,
            bridge_position=bridge_position,
            pair=pair,
            redemption_trade=redemption_trade,
            fallback_address=hot_wallet.address,
        )
        ts = native_datetime_utc_now()
        position_manager = PositionManager(
            ts, universe, state, pricing_model,
            default_slippage_tolerance=max_slippage,
        )
        bridge_back_trades = position_manager.close_cctp_bridge_position(
            bridge_position,
            quantity=bridge_back_amount,
            notes=notes,
            flags=trade_flags,
        )
        # A crash after CCTP broadcast must retain this trade identity so a
        # later invocation does not create another burn.
        _record_planned_bridge_back(bridge_position, bridge_back_trades[0])
        if sync_state_callback is not None:
            sync_state_callback()
        # TODO: A process crash after broadcast and before this call returns
        # leaves only the planned trade state.  Deferred: resume must inspect
        # the persisted burn transaction before it can safely avoid a reburn.
        execution_model.execute_trades(ts, state, bridge_back_trades, routing_model, routing_state)
        # Store the signed/broadcast transaction evidence for retry handling.
        if sync_state_callback is not None:
            sync_state_callback()
        if bridge_back_trades[0].get_status() == TradeStatus.cctp_in_transit:
            return
        assert bridge_back_trades[0].is_success(), \
            f"Bridge back failed: {bridge_back_trades[0].get_revert_reason()}"

        if on_anvil and not _is_cctp_received(bridge_back_trades[0]):
            home_chain_id = web3config.default_chain_id.value
            _materialise_bridge_on_anvil(
                web3config, routing_model, bridge_pair,
                home_chain_id, hot_wallet.address, bridge_back_trades[0],
            )
        if on_anvil:
            sync_model.sync_treasury(
                native_datetime_utc_now(), state, list(universe.reserve_assets),
            )

    else:
        # Buy flow: bridge in, then open satellite position

        expected_vault_id = f"{pair.chain_id}-{pair.pool_address}"
        bridge_position = state.portfolio.get_bridge_position_for_chain(dest_chain_id)
        idle_pool_cash = Decimal(0)
        bridge_amount = amount
        if pair.is_lighter_pool():
            state.portfolio.get_lighter_idle_collateral_value()  # Require valid observations.
            idle_pool_cash = min(amount, sum((o.amount for o in state.portfolio.lighter_idle_collateral.values()), Decimal(0)))
            available = bridge_position.get_available_bridge_capital() if bridge_position else Decimal(0)
            bridge_amount = max(Decimal(0), amount - idle_pool_cash - available)
        bridge_attempt = bridge_position.other_data.get("vault_test_attempt", {}) if bridge_position else {}
        resume_bridge_out = (
            bridge_position is not None
            and bridge_attempt.get("vault_id") == expected_vault_id
            and bridge_attempt.get("phase") == "bridge_out_pending"
            and bridge_position.get_available_bridge_capital() > 0
        )

        if resume_bridge_out:
            logger.info("Cross-chain step 1 already settled; continuing with satellite deposit")
            bridge_buy_trade = max(
                (trade for trade in bridge_position.trades.values() if trade.is_buy() and trade.is_success()),
                key=lambda trade: trade.trade_id,
                default=None,
            )
        elif bridge_amount > 0:
            # Step 1: Bridge USDC to satellite chain
            logger.info("Cross-chain step 1: bridge %s USDC to %s via CCTP", bridge_amount, chain_name)
            bridge_trades = position_manager.open_cctp_bridge_position(
                bridge_pair, float(bridge_amount), notes=notes, flags=trade_flags,
            )
            execution_model.execute_trades(ts, state, bridge_trades, routing_model, routing_state)
            bridge_buy_trade = bridge_trades[0]
            if bridge_buy_trade.get_status() == TradeStatus.cctp_in_transit:
                return
            assert bridge_buy_trade.is_success(), \
                f"Bridge in failed: {bridge_buy_trade.get_revert_reason()}"

            # Materialise USDC on Anvil fork, unless a real receiveMessage delivered it
            if on_anvil and not _is_cctp_received(bridge_buy_trade):
                _materialise_bridge_on_anvil(
                    web3config, routing_model, bridge_pair,
                    dest_chain_id, hot_wallet.address, bridge_buy_trade,
                )
        else:
            bridge_buy_trade = None
            if bridge_position is None:
                state.portfolio.open_new_position(ts, bridge_pair, 1.0, state.portfolio.get_default_reserve_asset()[0], 1.0)

        # Step 2: Open position on satellite chain
        logger.info("Cross-chain step 2: open %s on %s", pair.get_ticker(), chain_name)
        ts = native_datetime_utc_now()
        position_manager = PositionManager(
            ts, universe, state, pricing_model,
            default_slippage_tolerance=max_slippage,
        )
        bridge_position = state.portfolio.get_bridge_position_for_chain(dest_chain_id)
        assert bridge_position is not None, f"No bridge position available for {chain_name} after bridge settlement"
        available_bridge_capital = bridge_position.get_available_bridge_capital()
        if pair.is_lighter_pool():
            deposited_amount = min(amount, available_bridge_capital + idle_pool_cash)
        elif bridge_buy_trade is not None and bridge_buy_trade.executed_quantity:
            deposited_amount = min(abs(bridge_buy_trade.executed_quantity), available_bridge_capital)
        else:
            deposited_amount = available_bridge_capital
        assert deposited_amount > 0, f"No bridge capital available for {chain_name} satellite deposit"
        satellite_trades = position_manager.open_spot(
            pair, float(deposited_amount), notes=notes, flags=trade_flags,
        )
        execution_model.execute_trades(ts, state, satellite_trades, routing_model, routing_state)
        satellite_buy_trade = satellite_trades[0]
        if resume_bridge_out and satellite_buy_trade.get_status() in {
            TradeStatus.success,
            TradeStatus.vault_settlement_pending,
        }:
            # The bridge leg is no longer the action to resume.  Keeping its
            # stale marker would make a later invocation request the same
            # satellite deposit for a second time.
            bridge_attempt["phase"] = "deposit_requested"
        # Async ERC-7540 (Lagoon) / Ostium V1.5 deposits settle off-chain in a
        # second stage; the request tx succeeds but the trade stays pending.
        if _settle_satellite_async_trade(satellite_buy_trade):
            return
        _refuse_skipped_purchase(satellite_buy_trade)
        assert satellite_buy_trade.is_success(), \
            f"Satellite open failed: {satellite_buy_trade.get_revert_reason()}"

        satellite_position = state.portfolio.get_position_by_id(satellite_buy_trade.position_id)
        bridge_position = state.portfolio.get_bridge_position_for_chain(dest_chain_id)
        assert bridge_position is not None

        _update_test_trade_statistics(
            state,
            enabled=update_statistics_after_trade,
        )

        if not buy_only:
            # Sell flow: close satellite, then bridge back

            if on_anvil:
                logger.info("Skipping time forward by %d seconds", anvil_time_skip_seconds)
                dest_web3 = web3config.get_connection(ChainId(dest_chain_id))
                _advance_test_trade_time(dest_web3, pricing_model, pair, anvil_time_skip_seconds)

            # Step 3: Close satellite position
            logger.info("Cross-chain step 3: close %s on %s", pair.get_ticker(), chain_name)
            _record_satellite_redemption_balance(
                web3config=web3config,
                routing_model=routing_model,
                bridge_pair=bridge_pair,
                bridge_position=bridge_position,
                pair=pair,
                fallback_address=hot_wallet.address,
            )
            # Persist the observed balance before the close can move USDC.
            if sync_state_callback is not None:
                sync_state_callback()
            ts = native_datetime_utc_now()
            position_manager = PositionManager(
                ts, universe, state, pricing_model,
                default_slippage_tolerance=max_slippage,
            )
            close_trades = position_manager.close_position(
                satellite_position, notes=notes, flags=trade_flags,
            )
            execution_model.execute_trades(ts, state, close_trades, routing_model, routing_state)
            if _settle_satellite_async_trade(close_trades[0]):
                return
            assert close_trades[0].is_success(), \
                f"Satellite close failed: {close_trades[0].get_revert_reason()}"

            # Step 4: Bridge back only the USDC made available by redemption.
            logger.info("Cross-chain step 4: bridge back from %s", chain_name)
            pending_bridge_back = _get_pending_bridge_back_trade(bridge_position)
            if pending_bridge_back is not None:
                logger.info(
                    "Cross-chain step 4 already has bridge-back trade #%d in %s; not creating a duplicate burn",
                    pending_bridge_back.trade_id,
                    pending_bridge_back.get_status(),
                )
                return
            bridge_back_amount = _get_satellite_bridge_back_amount(
                web3config=web3config,
                routing_model=routing_model,
                bridge_pair=bridge_pair,
                bridge_position=bridge_position,
                pair=pair,
                redemption_trade=close_trades[0],
                fallback_address=hot_wallet.address,
            )
            ts = native_datetime_utc_now()
            position_manager = PositionManager(
                ts, universe, state, pricing_model,
                default_slippage_tolerance=max_slippage,
            )
            bridge_back_trades = position_manager.close_cctp_bridge_position(
                bridge_position,
                quantity=bridge_back_amount,
                notes=notes,
                flags=trade_flags,
            )
            # A crash after CCTP broadcast must retain this trade identity so a
            # later invocation does not create another burn.
            _record_planned_bridge_back(bridge_position, bridge_back_trades[0])
            if sync_state_callback is not None:
                sync_state_callback()
            # TODO: A process crash after broadcast and before this call
            # returns needs transaction-aware CCTP resume handling to avoid a
            # duplicate burn.  Deferred from this vault-test PR.
            execution_model.execute_trades(
                ts, state, bridge_back_trades, routing_model, routing_state,
            )
            # Store the signed/broadcast transaction evidence for retry handling.
            if sync_state_callback is not None:
                sync_state_callback()
            if bridge_back_trades[0].get_status() == TradeStatus.cctp_in_transit:
                return
            assert bridge_back_trades[0].is_success(), \
                f"Bridge back failed: {bridge_back_trades[0].get_revert_reason()}"

            if on_anvil and not _is_cctp_received(bridge_back_trades[0]):
                home_chain_id = web3config.default_chain_id.value
                _materialise_bridge_on_anvil(
                    web3config, routing_model, bridge_pair,
                    home_chain_id, hot_wallet.address, bridge_back_trades[0],
                )
            sync_model.sync_treasury(
                    native_datetime_utc_now(), state, list(universe.reserve_assets),
                )

            _update_test_trade_statistics(
                state,
                enabled=update_statistics_after_trade,
            )

    # Final report
    gas_at_end = hot_wallet.get_native_currency_balance(web3)
    reserve_currency_at_end = state.portfolio.get_default_reserve_position().get_value()

    logger.info("Cross-chain test trade report")
    logger.info("  Chain: %s", chain_name)
    logger.info("  Gas spent: %s", gas_at_start - gas_at_end)
    logger.info("  Trades done: %d", len(list(state.portfolio.get_all_trades())))
    logger.info("  Reserves: %s %s (was %s)", reserve_currency_at_end, reserve_currency, reserve_currency_at_start)


def _force_vault_settlement_and_resolve(web3: Web3, state: State, trade: TradeExecution, execution_model: ExecutionModel, web3config: Web3Config | None = None) -> None:
    """Force settlement on Anvil for an async vault test trade and resolve it.

    Uses the selected eth-defi manager's ticket-aware settlement driver. Ostium
    V1.5 retains its earlier permissionless compatibility path until its manager
    exposes the same capability.

    :py:func:`_resolve_home_chain_async_settlement` uses this only after public
    settlement cannot finish on a disposable fork. The satellite counterpart
    supplies the destination connection so impersonation cannot target the hub.

    :param web3:
        Web3 connection for the chain the vault lives on. For cross-chain
        satellite vaults this must be the destination (satellite) chain
        connection, not the home chain — otherwise the operator-impersonation
        force-settle is sent to the wrong chain.
    :param state: Existing portfolio state holding the pending request ticket.
    :param trade: Pending deposit or redemption to settle on the disposable fork.
    :param execution_model: Existing signing, broadcast and settlement implementation.
    :param web3config:
        Multichain web3 config. When given it is forwarded to the settlement
        resolver so the claim transaction is signed and broadcast on the
        vault's own chain (chain-aware claiming for satellite vaults). Without
        it the resolver falls back to the execution model's default connection,
        which is only correct for home-chain vaults.
    :return: None; update the same trade through normal receipt analysis after the intervention.
    """
    # This function impersonates the vault operator and only makes sense against
    # an Anvil fork — on a real chain nobody can force a settlement. Enforce the
    # test-only invariant here rather than relying on every caller's is_anvil()
    # guard, so the dev-account gas payer below can never reach a real chain.
    assert is_anvil(web3), "_force_vault_settlement_and_resolve() is Anvil-only (forces operator settlement)"

    # close-position also enters here directly. Publicly claimable staged
    # requests must finish before any Anvil-only operator intervention.
    execution_model.resolve_pending_vault_settlements(state=state, ts=native_datetime_utc_now())
    if trade.get_status() != TradeStatus.vault_settlement_pending:
        return

    vault = get_vault_for_pair(web3, trade.pair)
    deposit_manager = vault.get_deposit_manager()
    direction = trade.other_data.get(
        "vault_direction",
        "deposit" if trade.is_buy() else "redeem",
    )
    if direction not in {"deposit", "redeem"}:
        raise UnsupportedVaultSimulation(
            f"Unknown vault settlement direction {direction!r} for {vault.address}"
        )

    get_capability = getattr(vault, "get_deposit_manager_capability", None)
    capability = get_capability() if get_capability is not None else None
    supports_manager_settlement = (
        getattr(capability, "supports_anvil_settlement", None) is True
    )

    if supports_manager_settlement:
        if direction == "deposit":
            ticket = deposit_manager.reconstruct_deposit_ticket(trade.other_data)
        else:
            ticket = deposit_manager.reconstruct_redemption_ticket(trade.other_data)

        settlement = deposit_manager.force_settle(ticket)
        trade.other_data["vault_forced_settlement"] = (
            _serialise_forced_vault_settlement(
                deposit_manager,
                direction,
                settlement,
            )
        )
    elif isinstance(vault, OstiumVault) and vault.version == OstiumVersion.v1_5:
        # Ostium's tryNewSettlement() is permissionless and uses node-side
        # signing, so pay gas from an Anvil-unlocked account rather than the
        # executor hot wallet whose local signer is unknown to the node.
        dev_accounts = web3.eth.accounts
        if not dev_accounts:
            raise UnsupportedVaultSimulation(
                "Ostium V1.5 settlement requires an Anvil-unlocked gas payer"
            )
        settlement_caller = dev_accounts[0]

        # May need multiple settlements for withdrawal
        settlements_needed = 1
        if direction == "redeem":
            withdraw_target = vault.vault_contract.functions.targetSettlementId(False).call()
            last_id = vault.vault_contract.functions.lastSettlementId().call()
            settlements_needed = max(withdraw_target - last_id, 1)
        for _ in range(settlements_needed):
            force_ostium_v15_settlement(vault, settlement_caller)
    else:
        capability_data = (
            capability.as_dict()
            if capability is not None and hasattr(capability, "as_dict")
            else None
        )
        # eth-defi publishes the concrete false-capability reason alongside
        # supports_anvil_settlement=False. Carry it through as structured
        # context so the report says *why* this lifecycle cannot be simulated
        # rather than only that the capability was absent.
        unsupported_reason = getattr(
            capability, "anvil_settlement_unsupported_reason", None
        )
        raise UnsupportedVaultSimulation(
            f"{deposit_manager.__class__.__name__} does not advertise Anvil "
            f"settlement for vault {vault.address}, direction={direction}"
            + (f": {unsupported_reason}" if unsupported_reason else "")
            + f", capability={capability_data}",
            unsupported_reason=unsupported_reason,
            protocol=vault.get_protocol_name()
            if hasattr(vault, "get_protocol_name")
            else None,
            vault_address=vault.address,
            direction=direction,
        )

    # Now run the generic settlement retry. Pass web3config so the claim is
    # broadcast on the vault's own chain for cross-chain satellite vaults.
    resolved = check_and_resolve_vault_settlements(
        state=state,
        execution_model=execution_model,
        web3config=web3config,
    )
    if resolved:
        logger.info("Test trade vault settlement resolved: %d trade(s)", len(resolved))
    else:
        logger.warning("Test trade vault settlement NOT resolved after forcing — may need manual intervention")


def _resolve_satellite_async_settlement(
    *,
    trade: TradeExecution,
    on_anvil: bool,
    web3config: Web3Config,
    dest_chain_id: int,
    chain_name: str,
    state: State,
    execution_model: ExecutionModel,
    force_on_anvil: bool = True,
) -> bool:
    """Resolve an async satellite vault trade left in ``vault_settlement_pending``.

    Satellite-chain vaults can be asynchronous (ERC-7540 Lagoon, Ostium V1.5):
    the request transaction (``requestDeposit`` / ``requestRedeem``) confirms,
    but the trade stays in ``vault_settlement_pending`` until the vault operator
    settles the queue off-chain. The cross-chain test-trade flow must not treat
    that as a hard failure — doing so is the production crash this guards against
    (``AssertionError: Satellite open failed: None``, where the revert reason is
    ``None`` precisely because nothing reverted).

    This mirrors the single-chain handling in :func:`make_test_trade`:

    - **On Anvil** we play the vault operator and force-settle on the
      *destination* chain (``web3config.get_connection(dest_chain_id)``), then
      resolve the claim, so the test trade completes its whole cycle in one run.
      Forcing the settlement on the home-chain connection would send the
      operator transaction to the wrong chain.
    - **On a real chain** nobody can make an off-chain operator settle on
      demand, so we report that settlement is in flight and tell the caller to
      stop. The ``start`` daemon or a re-run of ``perform-test-trade`` claims it
      once the operator has settled.

    :param trade:
        The satellite vault trade just executed (deposit or redeem).
    :param on_anvil:
        Whether the home chain connection is an Anvil fork (test context).
    :param web3config: Chain connections used to sign and claim on the satellite.
    :param dest_chain_id:
        Chain id of the satellite vault — the chain the settlement happens on.
    :param chain_name: Human-readable chain name included in pending-settlement diagnostics.
    :param state: Portfolio state holding the original request and any paid ticket.
    :param execution_model: Runtime that first tries ordinary settlement before any fork intervention.
    :param force_on_anvil: Permit an explicitly disclosed operator simulation if normal settlement stays pending.
    :return:
        True when the caller must stop because the request remains pending,
        including when fork intervention is disabled. False when normal
        success/failure checks should continue: the request is no longer pending
        or an ordinary public claim or permitted fork intervention finished it.
        False alone does not establish trade success.
    """
    if trade.get_status() != TradeStatus.vault_settlement_pending:
        return False

    execution_model.resolve_pending_vault_settlements(state=state, ts=native_datetime_utc_now())
    if trade.get_status() != TradeStatus.vault_settlement_pending:
        return False

    if trade.pair.is_lighter_pool():
        # The shared sweep above already tried this phase once. It waits on
        # Lighter, so there is no vault operator to impersonate.
        logger.info("Lighter pool trade #%d still waits in phase %s; rerun perform-test-trade to resume it.", trade.trade_id, trade.other_data.get("lighter_pool_phase"))
        return True

    if on_anvil and force_on_anvil:
        logger.info(
            "Satellite trade #%d is vault_settlement_pending on Anvil, forcing settlement on chain %s...",
            trade.trade_id, dest_chain_id,
        )
        dest_web3 = web3config.get_connection(ChainId(dest_chain_id))
        _force_vault_settlement_and_resolve(
            dest_web3, state, trade, execution_model, web3config=web3config,
        )
        # If forcing did not resolve the queue, the async redemption lifecycle
        # cannot be reproduced on this fork even though the manager advertised
        # Anvil settlement.  Report it as an unsupported async simulation rather
        # than falling through to a generic execution failure.
        if trade.get_status() == TradeStatus.vault_settlement_pending:
            raise UnsupportedVaultSimulation(
                f"Forced settlement on Anvil did not resolve satellite trade #{trade.trade_id} "
                f"on chain {dest_chain_id}; it is still vault_settlement_pending. The test "
                f"vault operator/asset manager settlement could not be reproduced on the fork "
                f"(vault_owner_address)."
            )
        return False

    logger.info(
        "Satellite trade #%d is vault_settlement_pending — async (ERC-7540/Ostium) "
        "settlement happens off-chain on %s. Re-run perform-test-trade after settlement "
        "to complete the cycle.",
        trade.trade_id, chain_name,
    )
    return True


def _resolve_home_chain_async_settlement(
    *,
    trade: TradeExecution,
    web3: Web3,
    state: State,
    execution_model: ExecutionModel,
    force_on_anvil: bool = True,
) -> bool:
    """Resolve a home-chain async vault trade left in ``vault_settlement_pending``.

    Home-chain vaults can be asynchronous (Ostium V1.5, ERC-7540 Lagoon): the
    request transaction (``requestDeposit`` / ``requestWithdraw``) confirms, but
    the trade stays in ``vault_settlement_pending`` until the vault operator
    settles the queue off-chain. ``make_test_trade()`` must not treat that as a
    hard failure — both the buy (open) and sell (close) paths run through this
    helper before their ``is_success()`` assertions.

    Skipping it on the close path was the production crash this guards against:
    ``trade-ui`` / ``perform-test-trade`` closing an Ostium position raised
    ``AssertionError: Test sell failed`` even though the ``requestWithdraw``
    request had confirmed and nothing reverted (``get_revert_reason()`` is
    ``None`` precisely because the redeem request succeeded). The buy path had
    this handling inline; the close path did not, and the two diverged.
    Centralising both paths here keeps them symmetric.

    This is the single-chain sibling of
    :func:`_resolve_satellite_async_settlement`:

    - **On Anvil** we play the vault operator, force-settle and resolve the
      claim in the same run, so the test trade completes its whole cycle.
    - **On a real chain** nobody can make an off-chain operator settle on
      demand, so we report that settlement is in flight and tell the caller to
      stop. The ``start`` daemon or a re-run of ``perform-test-trade`` claims it
      once the operator has settled.

    :param trade:
        The vault trade just executed (deposit or redeem).
    :param web3:
        Web3 connection for the vault's (home) chain.
    :param state: Portfolio state holding the original request and any paid ticket.
    :param execution_model: Runtime that first tries ordinary settlement before any fork intervention.
    :param force_on_anvil: Permit an explicitly disclosed operator simulation if normal settlement stays pending.
    :return:
        True when the caller must stop because the request remains pending,
        including when fork intervention is disabled. False when normal
        success/failure checks should continue: the request is no longer pending
        or an ordinary public claim or permitted fork intervention finished it.
        False alone does not establish trade success.
    """
    if trade.get_status() != TradeStatus.vault_settlement_pending:
        return False

    # A staged public recovery already has everything needed to finish. Try
    # normal settlement on live chains and forks before any operator simulation.
    execution_model.resolve_pending_vault_settlements(state=state, ts=native_datetime_utc_now())
    if trade.get_status() != TradeStatus.vault_settlement_pending:
        return False

    if is_anvil(web3) and force_on_anvil:
        logger.info(
            "Test trade #%d is vault_settlement_pending on Anvil, forcing settlement...",
            trade.trade_id,
        )
        _force_vault_settlement_and_resolve(web3, state, trade, execution_model)
        # If forcing did not resolve the queue, the async redemption lifecycle
        # cannot be reproduced on this fork even though the manager advertised
        # Anvil settlement.  Report it as an unsupported async simulation rather
        # than falling through to a generic execution/"Test sell failed" error.
        if trade.get_status() == TradeStatus.vault_settlement_pending:
            raise UnsupportedVaultSimulation(
                f"Forced settlement on Anvil did not resolve test trade #{trade.trade_id}; "
                f"it is still vault_settlement_pending. The test vault operator/keeper "
                f"settlement could not be reproduced on the fork (vault_owner_address)."
            )
        return False

    logger.info(
        "Test trade #%d is vault_settlement_pending — async (ERC-7540/Ostium) "
        "settlement happens off-chain. Re-run perform-test-trade after settlement "
        "to complete the cycle.",
        trade.trade_id,
    )
    return True


def _execute_custody_test_trade(
    execution_model: ExecutionModel,
    state: State,
    routing_model: RoutingModel,
    routing_state: RoutingState,
    ts: datetime.datetime,
    trade: TradeExecution,
) -> None:
    """Execute one Lighter custody trade on its own and stop the test unless it succeeded.

    Each movement runs alone, so a later one sees the balances the earlier
    one left, as in a ``start`` cycle.
    """
    execution_model.execute_trades(ts, state, [trade], routing_model, routing_state)
    if not trade.is_success():
        raise RuntimeError(f"Lighter test trade #{trade.trade_id} did not succeed: {trade.get_status().value}")
    logger.info("Lighter test trade #%d succeeded: %s", trade.trade_id, trade.notes)


def _make_exchange_account_test_trade(
    execution_model: ExecutionModel,
    state: State,
    universe: TradingStrategyUniverse,
    routing_model: RoutingModel,
    routing_state: RoutingState,
    pricing_model: PricingModel,
    ts: datetime.datetime,
    pair: TradingPairIdentifier,
    amount: Decimal,
    buy_only: bool,
    close_only: bool,
) -> None:
    """Move ``amount`` USDC from the Safe to a Lighter account and back.

    Each movement is the custody trade ``start`` makes, executed one at a
    time through the normal pipeline. A sub-account is funded through the
    master, so the master's free collateral must also cover Lighter's
    transfer fee, which is zero between accounts of one owner.

    :param pair:
        The Lighter master or sub-account pair to test.
    :param amount:
        USDC to move; Lighter's minimum is 1 USDC.
    :param buy_only:
        Move the funds in and leave them there.
    :param close_only:
        Only withdraw ``amount`` from the account back to the Safe.
    """
    if not is_lighter_exchange_account_pair(pair):
        raise NotImplementedError(f"Test trades are not supported for {pair.get_exchange_account_protocol()} exchange accounts")
    account = get_lighter_account_id(pair)
    notes = f"perform-test-trade: {amount} USDC through Lighter account {account}"
    position_manager = PositionManager(ts, universe, state, pricing_model)

    def execute(trade: TradeExecution) -> None:
        _execute_custody_test_trade(execution_model, state, routing_model, routing_state, ts, trade)

    if not close_only:
        execute(position_manager.deposit_to_lighter(amount, notes=notes))
        if account != LIGHTER_MASTER_ACCOUNT_ID:
            execute(position_manager.transfer_lighter_funds(LIGHTER_MASTER_ACCOUNT_ID, account, amount, notes=notes))
    if not buy_only:
        execute(position_manager.withdraw_from_lighter(account, amount, notes=notes))


def parse_lighter_transfer(value: str) -> tuple[str, str]:
    """Parse a ``SOURCE:DESTINATION`` Lighter account pair given on the command line.

    :param value:
        For example ``trend:arb`` or ``master:trend``.
    :return:
        Source and destination account ids.
    :raise ValueError:
        If the value is not two different, non-empty ids separated by one colon.
    """
    parts = [part.strip() for part in value.split(":")]
    if len(parts) != 2 or not all(parts):
        raise ValueError(f"Expected SOURCE:DESTINATION Lighter account ids, got {value!r}")
    source, destination = parts
    if source == destination:
        raise ValueError(f"Lighter transfer source and destination must differ, got {value!r}")
    return source, destination


def get_lighter_transfer_signer_accounts(
    universe: TradingStrategyUniverse,
    source: str,
    destination: str,
    buy_only: bool,
) -> dict[str, int]:
    """Return the Lighter accounts that must sign a transfer test trade.

    The outward leg is signed by the source, and the return leg, run
    without ``buy_only``, by the destination. The caller checks every
    signer before the first leg, because the routing layer checks only the
    sender of each individual transfer: a missing destination key would
    otherwise be found after the outward leg had moved the funds.

    :param universe:
        Strategy universe holding one pair per Lighter account.
    :param source:
        ``master`` or a sub-account id.
    :param destination:
        ``master`` or a sub-account id.
    :param buy_only:
        Leave the funds on the destination, so only the source signs.
    :return:
        Signing account id to its Lighter account index.
    :raise ValueError:
        If an id is not a Lighter account of the strategy.
    """
    pairs = list(universe.iterate_pairs())
    signers = [source] if buy_only else [source, destination]
    # Resolve both ids even when only the source signs, so a typo fails before any movement.
    indices = {account: int(find_lighter_account_pair(pairs, account).get_exchange_account_id()) for account in (source, destination)}
    return {account: indices[account] for account in signers}


def make_lighter_transfer_test_trade(
    execution_model: ExecutionModel,
    state: State,
    universe: TradingStrategyUniverse,
    routing_model: RoutingModel,
    routing_state: RoutingState,
    pricing_model: PricingModel,
    source: str,
    destination: str,
    amount: Decimal,
    buy_only: bool,
) -> None:
    """Move ``amount`` USDC from one Lighter account to another and, unless ``buy_only``, back.

    Each leg is the transfer ``start`` makes with
    :py:meth:`~tradeexecutor.strategy.pandas_trader.position_manager.PositionManager.transfer_lighter_funds`:
    one trade on the destination position, with the amount and Lighter's
    fee booked on the source position. The caller must have checked that
    the executor holds every signer the legs need, see
    :py:func:`get_lighter_transfer_signer_accounts`.

    :param source:
        ``master`` or a sub-account id paying for the outward leg.
    :param destination:
        ``master`` or a sub-account id receiving it.
    :param amount:
        USDC credited to the destination; Lighter's minimum is 1 USDC.
    :param buy_only:
        Leave the funds on the destination. Otherwise the destination
        returns ``amount`` plus Lighter's fee, if any, so it must already
        hold the fee.
    """
    ts = native_datetime_utc_now()
    position_manager = PositionManager(ts, universe, state, pricing_model)
    legs = [(source, destination)] if buy_only else [(source, destination), (destination, source)]
    for leg_source, leg_destination in legs:
        notes = f"perform-test-trade: {amount} USDC from Lighter account {leg_source} to account {leg_destination}"
        trade = position_manager.transfer_lighter_funds(leg_source, leg_destination, amount, notes=notes)
        _execute_custody_test_trade(execution_model, state, routing_model, routing_state, ts, trade)


def make_test_trade(
    web3: Web3,
    execution_model: ExecutionModel,
    pricing_model: PricingModel,
    sync_model: SyncModel,
    state: State,
    universe: TradingStrategyUniverse,
    routing_model: RoutingModel,
    routing_state: RoutingState,
    max_slippage: Percent,
    amount=Decimal("1.0"),
    pair: TradingPairIdentifier | HumanReadableTradingPairDescription | None = None,
    lending_reserve_description: LendingReserveDescription | None = None,
    buy_only: bool = False,
    close_only: bool = False,
    test_short: bool = True,
    anvil_time_skip_seconds: int = 24*3600,
    web3config=None,
    trade_flags: set[TradeFlag] | None = None,
    force_async_settlement_on_anvil: bool = True,
    update_statistics_after_trade: bool = True,
    sync_state_callback: Callable[[], None] | None = None,
    test_trade_checks: bool = False,
    revalue_positions: Callable[[], None] | None = None,
):
    """Perform a test trade.

    Buy and sell 1 token worth for 1 USD to check that
    our trade routing works.

    If the pair can be shorted, open and close short position for 1 USD.

    :param buy_only:
        Only open the position, do not close it.

    :param close_only:
        Only close an existing position. Raises if no open position exists.

    :param anvil_time_skip_seconds:
        Simulated wait between entry and exit on Anvil, in seconds. Protocol
        rules may shorten it because oracle prices are not updated on the local
        chain. A deposit lock may extend a positive wait until shares unlock;
        zero skips that adjustment for immediate-withdrawal tests.

    :param revalue_positions:
        Refresh position valuations before the treasury sync. Posting NAV
        refuses a stale position, and a close-only run can come days after
        the open, as with an Atoma share lock.
    """
    assert not (buy_only and close_only), "Cannot set both buy_only and close_only"

    if trade_flags is None:
        trade_flags = {TradeFlag.test_trade}
    else:
        trade_flags = set(trade_flags)
        trade_flags.add(TradeFlag.test_trade)

    assert isinstance(sync_model, SyncModel)
    assert isinstance(universe, TradingStrategyUniverse)
    assert isinstance(max_slippage, float)
    assert max_slippage > 0, "max_slippage not set"

    ts = native_datetime_utc_now()

    # Sync nonce for the hot wallet
    logger.info("make_test_trade() at %s", ts)
    execution_model.initialize()

    data_universe: Universe = universe.data_universe

    reserve_asset = universe.get_reserve_asset()

    is_cross_chain = False

    if pair:
        assert not lending_reserve_description

        pair = resolve_test_pair(universe, pair)

        # Detect if this pair is on a satellite chain (cross-chain trade).
        # Only attempt cross-chain when web3config is explicitly provided
        # (callers managing bridging themselves pass web3config=None).
        # Also skip when the default chain is a test chain (Anvil fork)
        # because the fork chain_id won't match real pair chain_ids.
        is_cross_chain = False
        if web3config is not None and web3config.default_chain_id not in TEST_CHAIN_IDS:
            home_chain_id = web3config.default_chain_id.value
            is_cross_chain = (
                not pair.is_cctp_bridge()
                and pair.chain_id != home_chain_id
            )

        if is_cross_chain:
            chain_name = ChainId(pair.chain_id).get_name()
            logger.info("Cross-chain pair detected: %s on %s (home chain: %s)",
                        pair.get_ticker(), chain_name, ChainId(home_chain_id).get_name())
        elif not close_only:
            logger.info("Getting price for pair %s using %s", pair, pricing_model)
            # Get estimated price for the asset we are going to buy
            assumed_price_structure = pricing_model.get_buy_price(
                ts,
                pair,
                amount,
            )

            logger.info(
                "Making a test trade on pair: %s, for %f %s price is %f %s/%s",
                pair,
                amount,
                reserve_asset.token_symbol,
                assumed_price_structure.mid_price,
                pair.base.token_symbol,
                reserve_asset.token_symbol,
            )

    elif lending_reserve_description:
        # Convert description to TradingPairIdentifier used in PositionManager
        assert type(lending_reserve_description) in (tuple, list), f"lending_reserve_description must be a tuple, got {type(lending_reserve_description)}"
        credit_pair = pair = lending_reserve = universe.get_lending_reserve_by_human_description(lending_reserve_description)

    if pair is not None:
        anvil_time_skip_seconds = get_vault_test_trade_time_skip_seconds(pair, anvil_time_skip_seconds)

    if test_trade_checks:
        test_trade_checks = pair is not None and pair.is_vault() and not is_cross_chain and is_synchronous_deposit_vault_test(pricing_model, pair)
        if close_only and not test_trade_checks and not is_cross_chain:
            raise ValueError("--close-only supports home-chain vault test positions with synchronous deposits, or satellite vault positions")
        if close_only and is_cross_chain:
            # Refuse ordinary or externally modified satellite holdings before
            # dispatch; a pending satellite deposit or exit is resumed later.
            test_position = get_test_position(state, pair, allow_pending_redemption=True, allow_pending_deposit=True)
            closed_tests = [
                p for p in state.portfolio.closed_positions.values()
                if p.pair == pair and p.trades and all(t.is_test() for t in p.trades.values())
            ]
            if test_position is None and not closed_tests:
                raise ValueError(f"--close-only found no test position for {pair.get_ticker()} on {ChainId(pair.chain_id).get_name()}")
    if test_trade_checks:
        # Refuse before treasury sync or dispatch to another execution route.
        test_position = get_test_position(state, pair, allow_pending_redemption=close_only)
        if close_only:
            if test_position is not None and test_position.has_pending_vault_settlement():
                execution_model.resolve_pending_vault_settlements(state=state, ts=ts)
                if sync_state_callback is not None:
                    sync_state_callback()
                if test_position.is_closed():
                    check_vault_test_closed(pricing_model, pair, test_position)
                else:
                    logger.info("Vault exit remains pending; rerun close-only after operator settlement. No new request was created.")
                # A resume never creates a replacement withdrawal request.
                return
            if test_position is None:
                closed_tests = [
                    p for p in state.portfolio.closed_positions.values()
                    if p.pair == pair and p.trades and all(t.is_test() and t.is_success() for t in p.trades.values()) and not p.balance_updates
                ]
                if closed_tests:
                    check_vault_test_closed(pricing_model, pair, closed_tests[-1])
                    return

    logger.info("Sync model is %s", sync_model)
    logger.info("Trading university reserve asset is %s", universe.get_reserve_asset())

    if revalue_positions is not None:
        revalue_positions()

    # Sync any incoming stablecoin transfers
    # that have not been synced yet
    balance_updates = sync_model.sync_treasury(
        ts,
        state,
        list(universe.reserve_assets),
        post_valuation=True,
    )

    logger.info("sync_treasury() received balance update events: %s", balance_updates)

    if sync_model.has_position_sync():
        balance_updates = sync_model.sync_positions(
            ts,
            state,
            universe,
            pricing_model,
        )
        logger.info("sync_positions(): received balance update events: %s", balance_updates)

    vault_address = sync_model.get_key_address()
    hot_wallet = sync_model.get_hot_wallet()
    gas_at_start = hot_wallet.get_native_currency_balance(web3)

    logger.info("Account data before test trade")
    logger.info("  Vault address: %s", vault_address)
    logger.info("  Hot wallet address: %s", hot_wallet.address)
    logger.info("  Hot wallet balance: %s", gas_at_start)

    if isinstance(sync_model, EnzymeVaultSyncModel):
        vault = sync_model.vault
        logger.info("  Comptroller address: %s", vault.comptroller.address)
        logger.info("  Vault owner: %s", vault.vault.functions.getOwner().call())
        sync_model.check_ownership()

    if pair is not None and pair.is_exchange_account():
        _make_exchange_account_test_trade(
            execution_model,
            state,
            universe,
            routing_model,
            routing_state,
            pricing_model,
            ts,
            pair,
            amount,
            buy_only=buy_only,
            close_only=close_only,
        )
        return

    if len(state.portfolio.reserves) == 0:
        raise RuntimeError("No reserves detected for the strategy. Does your wallet/vault have USDC deposited for trading?")

    reserve_currency = state.portfolio.get_default_reserve_position().asset.token_symbol
    reserve_currency_at_start = state.portfolio.get_default_reserve_position().get_value()

    logger.info("  Reserve currency balance: %s %s", reserve_currency_at_start, reserve_currency)

    if not close_only:
        assert reserve_currency_at_start > 0, f"No deposits available to trade. Vault at {vault_address}"

    def execute(trades: list[TradeExecution]) -> None:
        try:
            execution_model.execute_trades(ts, state, trades, routing_model, routing_state)
        finally:
            if sync_state_callback is not None:
                sync_state_callback()

    # Create PositionManager helper class
    # that helps open and close positions
    position_manager = PositionManager(
        ts,
        universe,
        state,
        pricing_model,
        default_slippage_tolerance=max_slippage,
    )

    # Cross-chain dispatch: if the target pair is on a satellite chain,
    # delegate to the cross-chain helper that handles bridge in/out
    if is_cross_chain:
        all_pairs = list(universe.iterate_pairs())
        # Lighter pools are funded and held on the Ethereum satellite.
        bridge_pair = _find_bridge_pair(all_pairs, pair.get_funding_chain_id())
        if bridge_pair is None:
            raise RuntimeError(
                f"Cross-chain pair detected on {ChainId(pair.chain_id).get_name()} but no CCTP bridge pair found. "
                f"Ensure auto_generate_cctp_bridges=True in your strategy."
            )

        return _make_cross_chain_test_trade(
            web3=web3,
            web3config=web3config,
            execution_model=execution_model,
            pricing_model=pricing_model,
            sync_model=sync_model,
            state=state,
            universe=universe,
            routing_model=routing_model,
            routing_state=routing_state,
            position_manager=position_manager,
            pair=pair,
            bridge_pair=bridge_pair,
            amount=amount,
            max_slippage=max_slippage,
            buy_only=buy_only,
            close_only=close_only,
            gas_at_start=gas_at_start,
            hot_wallet=hot_wallet,
            reserve_currency=reserve_currency,
            reserve_currency_at_start=reserve_currency_at_start,
            trade_flags=trade_flags,
            force_async_settlement_on_anvil=force_async_settlement_on_anvil,
            anvil_time_skip_seconds=anvil_time_skip_seconds,
            update_statistics_after_trade=update_statistics_after_trade,
            sync_state_callback=sync_state_callback,
        )

    # The message left on the test positions and trades
    notes = "A test trade created with perform-test-trade command line command"

    # Open the test position only if there isn't position already open
    # on the previous run

    buy_trade = open_short_trade = close_short_trade = open_credit_supply_trade = close_credit_supply_trade = None

    position = state.portfolio.get_position_by_trading_pair(pair)

    if close_only:
        if position is None or not position.is_open():
            raise RuntimeError(
                f"Close-only mode selected but no open position exists for {pair}. "
                f"Open a position first with 'open only' mode."
            )
        logger.info("Close-only mode: skipping buy, proceeding to close position %s", position)

    if position is None and not close_only:
        if test_trade_checks:
            check_vault_test_capacity(pricing_model, pair, amount, closing=False)
        # Create trades to open the position
        if lending_reserve_description:
            assert lending_reserve
            trades = position_manager.open_credit_supply_position_for_reserves(
                lending_reserve_identifier=lending_reserve,
                amount=float(amount),
                notes=notes,
                flags=trade_flags,
            )

            open_credit_supply_trade = trades[0]
        else:
            trades = position_manager.open_spot(
                pair,
                float(amount),
                notes=notes,
                flags=trade_flags,
            )

        trade = trades[0]
        buy_trade = trade

        # Compose the trades as approve() + swapTokenExact(),
        # broadcast them to the blockchain network and
        # wait for the confirmation
        execute(trades)

        position_id = trade.position_id
        position = state.portfolio.get_position_by_id(position_id)

        assert trade.is_test()
        assert position.is_test()

        # For async vaults (Ostium V1.5, ERC-7540), the open trade enters
        # vault_settlement_pending after execute. On Anvil we force settlement
        # and resolve; on a real chain we report the status and stop.
        if _resolve_home_chain_async_settlement(
            trade=trade,
            web3=web3,
            state=state,
            execution_model=execution_model,
            force_on_anvil=force_async_settlement_on_anvil,
        ):
            return

        if not trade.is_success() or not position.is_open():
            # Alot of diagnostics to debug Arbitrum / WBTC issues
            trades = sum_decimal([t.get_position_quantity() for t in position.trades.values() if t.is_success()])
            direct_balance_updates = position.get_base_token_balance_update_quantity()

            logger.error("Trade quantity: %s, direct balance updates: %s", trades, direct_balance_updates)

            logger.error("Test buy failed: %s", trade)
            logger.error("Tx hash: %s", trade.blockchain_transactions[-1].tx_hash)
            logger.error("Revert reason: %s", trade.blockchain_transactions[-1].revert_reason)
            logger.error("Trade dump:\n%s", trade.get_debug_dump())
            logger.error("Position dump:\n%s", position.get_debug_dump())

        if not trade.is_success():
            raise AssertionError(f"Test buy failed: {trade}, {trade.get_revert_reason()}")

        if not position.is_open():
            raise AssertionError("Test buy succeed, but the position was not opened\n"
                                 "Check for dust corrections.")

        _update_test_trade_statistics(
            state,
            enabled=update_statistics_after_trade,
        )
    else:
        logger.info("Position %s is already open. No need to open it again.", position)

    logger.info("Position %s is open. Now closing the position.", position)

    if not buy_only:

        logger.info("Position %s is open. Now closing the position.", position)

        if is_anvil(web3):
            # Skip time forward to bypass any potential
            # minimum holding period requirements like with IPOR vaults
            logger.info("Skipping time forward by %d seconds to bypass any minimum holding period requirements", anvil_time_skip_seconds)
            _advance_test_trade_time(web3, pricing_model, pair, anvil_time_skip_seconds)

        # Recreate the position manager for the new timestamp,
        # as time has passed
        ts = native_datetime_utc_now()
        position_manager = PositionManager(
            ts,
            universe,
            state,
            pricing_model,
            default_slippage_tolerance=max_slippage,
        )

        if lending_reserve_description:
            trades = position_manager.close_credit_supply_position(
                position,
                notes=notes,
                flags=trade_flags,
            )
            close_credit_supply_trade = trades[0]
        else:
            if test_trade_checks:
                check_vault_test_capacity(pricing_model, pair, position.get_quantity(), closing=True)
            trades = position_manager.close_position(
                position,
                notes=notes,
                flags=trade_flags,
            )
        assert len(trades) == 1
        sell_trade = trades[0]

        execute([sell_trade])

        assert sell_trade.is_test()

        # For async vaults (Ostium V1.5, ERC-7540), closing a position is a
        # requestRedeem()/requestWithdraw() that confirms on-chain but leaves the
        # trade in vault_settlement_pending until the vault operator settles the
        # queue off-chain. This is the symmetric sibling of the open-path
        # handling above: on Anvil we force-settle, on a real chain we report
        # that settlement is in flight and stop. Without it the close path falls
        # through to the is_success() assertion below and crashes with a
        # misleading "Test sell failed" even though the request succeeded and
        # nothing reverted (the production trade-ui Ostium close crash).
        if _resolve_home_chain_async_settlement(
            trade=sell_trade,
            web3=web3,
            state=state,
            execution_model=execution_model,
            force_on_anvil=force_async_settlement_on_anvil,
        ):
            return

        if not sell_trade.is_success():
            # Mirror the buy path: carry the decoded revert reason into the
            # raised error so a home-chain redemption failure is not collapsed
            # to a bare "Test sell failed" that hides the underlying selector
            # (e.g. cSigma WithdrawalPending, YieldNest ExceededMaxRedeem).
            logger.error("Test sell failed: %s", sell_trade)
            logger.error("Tx hash: %s", sell_trade.blockchain_transactions[-1].tx_hash)
            logger.error("Revert reason: %s", sell_trade.blockchain_transactions[-1].revert_reason)
            logger.error("Trade dump:\n%s", sell_trade.get_debug_dump())
            raise AssertionError(f"Test sell failed: {sell_trade}, {sell_trade.get_revert_reason()}")

        if test_trade_checks:
            check_vault_test_closed(pricing_model, pair, position)

        _update_test_trade_statistics(
            state,
            enabled=update_statistics_after_trade,
        )

    else:
        sell_trade = None

    if pair and universe.has_any_lending_data() and universe.can_open_short(native_datetime_utc_now(), pair) and test_short:
        short_pair = universe.get_shorting_pair(pair)
        position = state.portfolio.get_position_by_trading_pair(short_pair)

        if position is None:

            # Recreate the position manager for the new timestamp,
            # as time has passed
            ts = native_datetime_utc_now()
            position_manager = PositionManager(
                ts,
                universe,
                state,
                pricing_model,
                default_slippage_tolerance=max_slippage,
            )

            # Create trades to open the position
            trades = position_manager.open_short(
                pair,
                float(amount),
                notes=notes,
                leverage=2,
                flags=trade_flags,
            )

            trade = trades[0]
            open_short_trade = trade

            # Compose the trades as approve() + swapTokenExact(),
            # broadcast them to the blockchain network and
            # wait for the confirmation
            execution_model.execute_trades(
                ts,
                state,
                trades,
                routing_model,
                routing_state,
            )

            position_id = trade.position_id
            position = state.portfolio.get_position_by_id(position_id)

            assert position.is_test()
            assert open_short_trade.is_test()

            if not trade.is_success() or not position.is_open():
                # Alot of diagnostics to debug Arbitrum / WBTC issues
                trades = sum_decimal([t.get_position_quantity() for t in position.trades.values() if t.is_success()])
                direct_balance_updates = position.get_base_token_balance_update_quantity()

                logger.error("Trade quantity: %s, direct balance updates: %s", trades, direct_balance_updates)

                logger.error("Test open short failed: %s", trade)
                logger.error("Tx hash: %s", trade.blockchain_transactions[-1].tx_hash)
                logger.error("Revert reason: %s", trade.blockchain_transactions[-1].revert_reason)
                logger.error("Trade dump:\n%s", trade.get_debug_dump())
                logger.error("Position dump:\n%s", position.get_debug_dump())

            if not trade.is_success():
                raise AssertionError("Test buy failed.")

            if not position.is_open():
                raise AssertionError("Test buy succeed, but the position was not opened\n"
                                     "Check for dust corrections.")

            _update_test_trade_statistics(
                state,
                enabled=update_statistics_after_trade,
            )

        # Close the short

        # Recreate the position manager for the new timestamp,
        # as time has passed
        ts = native_datetime_utc_now()
        position_manager = PositionManager(
            ts,
            universe,
            state,
            pricing_model,
            default_slippage_tolerance=max_slippage,
        )

        # Create trades to open the position
        trades = position_manager.close_short(
            position,
            flags=trade_flags,
        )

        trade = trades[0]
        close_short_trade = trade

        assert close_short_trade.is_test()

        # Compose the trades as approve() + swapTokenExact(),
        # broadcast them to the blockchain network and
        # wait for the confirmation
        execution_model.execute_trades(
            ts,
            state,
            trades,
            routing_model,
            routing_state,
        )

        position_id = trade.position_id
        position = state.portfolio.get_position_by_id(position_id)

        if not trade.is_success() or position.is_open():
            # Alot of diagnostics to debug Arbitrum / WBTC issues
            trades = sum_decimal([t.get_position_quantity() for t in position.trades.values() if t.is_success()])
            direct_balance_updates = position.get_base_token_balance_update_quantity()

            logger.error("Trade quantity: %s, direct balance updates: %s", trades, direct_balance_updates)

            logger.error("Close short failed: %s", trade)
            logger.error("Tx hash: %s", trade.blockchain_transactions[-1].tx_hash)
            logger.error("Revert reason: %s", trade.blockchain_transactions[-1].revert_reason)
            logger.error("Trade dump:\n%s", trade.get_debug_dump())
            logger.error("Position dump:\n%s", position.get_debug_dump())

        if not trade.is_success():
            raise AssertionError(f"Short close failed, trade not marked as success: {trade.get_revert_reason()}")

        if not position.is_closed():
            raise AssertionError("Short close succeed, but the position was not opened\n"
                                 "Check for dust corrections.")

        _update_test_trade_statistics(
            state,
            enabled=update_statistics_after_trade,
        )

    gas_at_end = hot_wallet.get_native_currency_balance(web3)
    reserve_currency_at_end = state.portfolio.get_default_reserve_position().get_value()

    logger.info("Test trade report")
    logger.info("  Gas spent: %s", gas_at_start - gas_at_end)
    logger.info("  Trades done currently: %d", len(list(state.portfolio.get_all_trades())))
    logger.info("  Reserves currently: %s %s", reserve_currency_at_end, reserve_currency)
    logger.info("  Reserve currency spent: %s %s", reserve_currency_at_start - reserve_currency_at_end, reserve_currency)

    if buy_trade:
        logger.info("  Buy trade price, expected: %s, actual: %s (%s)", buy_trade.planned_price, buy_trade.executed_price, pair.get_ticker())
    if sell_trade:
        logger.info("  Sell trade price, expected: %s, actual: %s (%s)", sell_trade.planned_price, sell_trade.executed_price, pair.get_ticker())
    if open_short_trade:
        logger.info("  Open short, expected: %s, actual: %s (%s)", open_short_trade.planned_price, open_short_trade.executed_price, short_pair.get_ticker())
    if close_short_trade:
        logger.info("  Close short, expected: %s, actual: %s (%s)", close_short_trade.planned_price, close_short_trade.executed_price, short_pair.get_ticker())
    if open_credit_supply_trade:
        logger.info("  Open credit supply, expected: %s, actual: %s (%s)", open_credit_supply_trade.planned_price, open_credit_supply_trade.executed_price, credit_pair.get_ticker())
    if close_credit_supply_trade:
        logger.info("  Close credit supply, expected: %s, actual: %s (%s)", close_credit_supply_trade.planned_price, close_credit_supply_trade.executed_price, credit_pair.get_ticker())


# Public programmatic entry point shared by operational commands.  An alias
# retains the complete callable signature for introspection and type checking.
perform_test_trade = make_test_trade
