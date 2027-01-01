"""Apply accounting corrections on the strategy state.

- Read on-chain balances

- Compare them to the balances seen in the state

- Adjust statebalacnes to match chain based ones

- Generate the accounting events to reflect these changes

"""
import logging
import datetime
import enum
from _decimal import Decimal
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from typing import List, Iterable, Collection, Tuple, Dict, Set

import pandas as pd
from web3 import Web3
from web3.types import BlockIdentifier

from eth_defi.compat import native_datetime_utc_now
from eth_defi.provider.broken_provider import get_almost_latest_block_number
from eth_defi.token import fetch_erc20_details
from eth_defi.trace import assert_transaction_success_with_explanation
from eth_typing import HexAddress

from eth_defi.tx import AssetDelta
from tradeexecutor.ethereum.tx import TransactionBuilder
from tradeexecutor.exchange_account.lighter import LIGHTER_PROTOCOL
from tradeexecutor.exchange_account.state import open_exchange_account_position
from tradeexecutor.state.generic_position import GenericPosition
from tradeexecutor.state.portfolio import Portfolio
from tradeexecutor.state.repair import close_position_with_empty_trade
from tradeexecutor.state.trade import (
    HYPERCORE_ACCOUNTING_RECONCILIATION_REQUIRED_KEY,
    TradeFlag,
    TradeExecution,
    TradeStatus,
    TradeType,
    has_unresolved_hypercore_accounting,
)
from tradeexecutor.strategy.dust import DEFAULT_DUST_EPSILON, HYPERCORE_ACCEPTED_RESIDUAL_USD, get_close_epsilon_for_pair, get_dust_epsilon_for_asset, DEFAULT_RELATIVE_EPSILON, \
    get_relative_epsilon_for_asset, get_relative_epsilon_for_pair, DEFAULT_USD_LOW_VALUE_THRESHOLD
from tradeexecutor.strategy.lending_protocol_leverage import reset_credit_supply_loan
from tradeexecutor.strategy.pandas_trader.position_manager import PositionManager
from tradeexecutor.strategy.pricing_model import PricingModel
from tradeexecutor.strategy.trading_strategy_universe import translate_trading_pair, TradingStrategyUniverse
from tradingstrategy.pair import PandasPairUniverse

from tradeexecutor.state.balance_update import BalanceUpdate, BalanceUpdatePositionType, BalanceUpdateCause
from tradeexecutor.state.identifier import AssetIdentifier
from tradeexecutor.state.position import TradingPosition
from tradeexecutor.state.reserve import ReservePosition
from tradeexecutor.state.state import State
from tradeexecutor.state.sync import BalanceEventRef
from tradeexecutor.state.types import USDollarAmount
from tradeexecutor.strategy.asset import build_expected_asset_map
from tradeexecutor.strategy.sync_model import SyncModel
from tradeexecutor.ethereum.multichain_balance import fetch_onchain_balances_multichain


logger = logging.getLogger(__name__)


class UnexpectedAccountingCorrectionIssue(Exception):
    """Something wrong in the token accounting we do not expect to be automatically correct."""


class AccountingCorrectionCause(enum.Enum):

    #: Do not know what caused the incorrect amount
    unknown_cause = "unknown_cause"

    #: aUSDC, etc.
    rebase = "rebase"


class UnknownTokenPositionFix(enum.Enum):
    """How to fix tokens we see in the wallet, but for which we do not have a position open in the state."""

    #: Try to match the token with a spot position
    #:
    #: Open a new spot position with a fix trade for the token
    #:
    open_missing_position = "open_missing_position"

    #: Attempt to transfer unknown tokens to the hot wallet
    transfer_away = "tranfer_away"



class AccountingCorrectionAborted(Exception):
    """User presses n"""


def is_accounting_correction_confirmation_yes(response: str) -> bool:
    """Return true if an interactive correction confirmation accepts the action."""
    return response.casefold() == "y"


@dataclass
class AccountingBalanceCheck:
    """Accounting correction applied to a balance.

    Any irregular accounting correction will cause the position profit calcualtions
    and such to become invalid. Such positions should be separately market
    and not included in the profit calculations.
    """

    type: AccountingCorrectionCause

    #: Where is this token being stored
    #:
    #: Hot wallet address or Enzyme vault address
    holding_address: str

    #: Related on-chain asset
    asset: AssetIdentifier

    #: Related positions
    #:
    #: Set none if no open position was found
    #:
    positions: Set[GenericPosition] | None

    expected_amount: Decimal

    actual_amount: Decimal

    #: Dust epsilon
    dust_epsilon: Decimal

    #: Relative epsilon
    relative_epsilon: Decimal

    block_number: int | None

    timestamp: datetime.datetime | None

    #: The difference between expected and actual, in USD terms
    #:
    #: Keep track of monetary value of corrections.
    #:
    #: An estimated value at the time of the correction creation.
    #:
    #: Negative for negative corrections
    #:
    #: `None` if the the tokens are for a new position and we do not have pricing information yet available,
    #: or if the position is not a spot position.
    #:
    usd_value: USDollarAmount | None

    #: Is this correction for reserve asset
    #:
    reserve_asset: bool

    #: Was there a balance mismatch that is larger than the epsilon
    #:
    mismatch: bool

    #: Token price used in usd_value calcuulation
    price: Decimal | None

    #: Timestamp when we fetched the prcie
    price_at: datetime.datetime | None

    def __post_init__(self):
        assert type(self.relative_epsilon) == float, f"Got {type(self.relative_epsilon)}"

    def __repr__(self):

        if self.position:
            position_name = self.position.get_human_readable_name()
        else:
            position_name = "unknown trading position"

        return f"<Accounting correction type {self.type.value} for {position_name} asset {self.asset.token_symbol}, expected {self.expected_amount}, actual {self.actual_amount} at {self.timestamp}>"

    @property
    def quantity(self):
        """How many tokens we corrected"""
        return self.actual_amount - self.expected_amount

    @property
    def position(self) -> GenericPosition | None:
        """Backwards compatibility.

        TODO: Remove code paths touching this
        """
        if len(self.positions) >= 1:
            return next(iter(self.positions))
        return None

    def has_extra_tokens(self) -> bool:
        """We have extra"""
        return self.quantity > 0

    def is_vault_dust(self) -> bool:
        """Morpho Spark USDC workaround."""


    def is_dusty(self) -> bool:
        """If there is a mismatch, is the mismatch within the dust tolerance."""

        # Perfect accounting match
        if self.quantity == 0:
            return False

        # We have a mismatch, but is it larger
        # than the dust epsilon
        return not is_relative_mismatch(
            self.actual_amount,
            self.expected_amount,
            self.relative_epsilon,
            self.dust_epsilon,
        )

    def is_usd_low_value_diff(self, usd_value_threshold=DEFAULT_USD_LOW_VALUE_THRESHOLD):
        """Check for dust positions.

        - We have plenty of token as in base token quantity but it is zeor
        """

        # We don't calculate USD value for leveraged positions ATM
        # A missing $1,000 is a material deficit, not a value below ten cents.
        # Preserve the signed event delta, but compare magnitudes here. A zero
        # or unavailable price cannot certify that missing token units are dust.
        if self.usd_value is not None and (self.usd_value != 0 or self.quantity == 0):
            return abs(self.usd_value) < usd_value_threshold
        return False

    def is_mismatch(self) -> bool:
        return self.mismatch


def is_relative_mismatch(
    actual_amount: Decimal,
    expected_amount: Decimal,
    relative_epsilon: float | Decimal,
    dust_epsilon: float | Decimal,
) -> bool:
    """Calculate if we are within the relative tolerance.

    Mismatch has two methods of ronding

    - Close to zero as absolute units (dust)

    - Relative % of the position size
    """

    assert isinstance(actual_amount, Decimal), f"Got {type(actual_amount)}"
    assert isinstance(expected_amount, Decimal), f"Got {type(expected_amount)}"

    # Accounting dust.
    # The position has been closed but we have left fractions of tokens on the account.
    # Cannot be compared with relative match.
    if abs(actual_amount) < dust_epsilon and abs(expected_amount) < dust_epsilon:
        return False

    # Avoid division by zero
    if actual_amount == 0 or expected_amount == 0:
        return actual_amount != expected_amount

    return abs((expected_amount - actual_amount) / actual_amount) > relative_epsilon


def calculate_total_assets(portfolio: Portfolio) -> Dict[AssetIdentifier, Decimal]:
    """Calculate total tokens the portfolio should held."""

    assets: Counter[AssetIdentifier, Decimal] = Counter()
    for p in portfolio.get_open_and_frozen_positions():
        for asset, quantity in p.get_held_assets():
            assets[asset] += quantity

    return assets


def calculate_account_corrections(
    pair_universe: PandasPairUniverse | None,
    reserve_assets: Collection[AssetIdentifier],
    state: State,
    sync_model: SyncModel,
    relative_epsilon=None,
    all_balances=False,
    block_identifier: BlockIdentifier = None,
    excluded_assets: set[AssetIdentifier] | None = None,
    exact_assets: set[AssetIdentifier] | None = None,
) -> Iterable[AccountingBalanceCheck]:
    """Figure out differences between our internal ledger (state) and on-chain balances.

    :param pair_universe:
        Trading pairs whose known assets can be checked.
        ``None`` checks only the assets recorded in the state.

    :param reserve_assets:
        Configured reserve assets.

    :param state:
        The current state of the internal ledger

    :param sync_model:
        Reader for actual custody balances.

    :param relative_epsilon:
        Optional override for the existing relative quantity tolerance.

    :param all_balances:
        If `True` iterate all balances even if there are no mismatch.

    :param excluded_assets:
        Assets whose balances cannot establish a settled outcome while an
        operation is pending. The caller must report these as unchecked.

    :param exact_assets:
        Assets compared without any tolerance, because this command just moved
        some of them. The 0.5% USDC tolerance hides recovered dust beside a
        larger balance.

    :param block_identifier:
        Check at certain account height

    :param ignore_usd_low_value:
        If the position value is less than this, round to zero.

    :raise UnexpectedAccountingCorrectionIssue:
        If we find on-chain tokens we do not know how to map any of our strategy positions

    :return:
        Difference in balances or all balances if `all_balances` is true.

        Yield one entry per token in positions.
    """

    assert pair_universe is None or isinstance(pair_universe, PandasPairUniverse)
    assert isinstance(state, State)
    assert len(state.portfolio.reserves) > 0, "No reserve positions. Did you run init for the strategy?"

    logger.info(
        "Scanning for account corrections, we have %d open positions, %d frozen positions",
        len(state.portfolio.open_positions),
        len(state.portfolio.frozen_positions),
    )

    if len(state.portfolio.frozen_positions) > 0:
        logger.warning("Be careful when doing check-accounts for frozen positions, as you should run repair first.")

    # assets = get_relevant_assets(pair_universe, reserve_assets, state)
    asset_to_position = build_expected_asset_map(state.portfolio, pair_universe=pair_universe)
    # CLI inspection may still show independent holdings while a bridge or
    # claim is pending. Never compare its shared cash against a partial ledger.
    if excluded_assets:
        asset_to_position = {asset: mapping for asset, mapping in asset_to_position.items() if asset not in excluded_assets}

    asset_balances = sync_model.fetch_onchain_balances(
        asset_to_position.keys(),
        filter_zero=False,
        block_identifier=block_identifier
    )
    asset_balances = list(asset_balances)

    logger.info("Found %d on-chain tokens", len(asset_balances))

    for ab in asset_balances:

        asset = ab.asset
        mapping = asset_to_position[asset]

        actual_amount = ab.amount
        expected_amount = mapping.quantity

        # position = map_onchain_asset_to_position(ab.asset, state)

        # if isinstance(position, TradingPosition):
        #    if position.is_closed():
        #        raise UnexpectedAccountingCorrectionIssue(f"Mapped found tokens to already closed position:\n"
        #                                                  f"{ab}\n"
        #                                                  f"{position}")

        # if isinstance(position, TradingPosition):
        #    # We might have balances tied up in frozen positions for the same pair
        #    for frozen_position in state.portfolio.frozen_positions.values():
        #        if frozen_position.pair == position.pair:
        #            expected_amount += frozen_position.get_quantity()

        diff = actual_amount - expected_amount

        reserve = mapping.is_for_reserve()

        price = price_at = None

        if len(mapping.positions) == 0:
            # This asset does not have open our closed positions,
            # but is present in the trading universe
            usd_value = None
            dust_epsilon = 0

            # Use cached token price value if available.
            # This needs to looked upto deal with closed, dust like, positions
            positions = list(state.portfolio.get_all_positions())
            positions.sort(key=lambda p: p.position_id, reverse=True)
            for p in positions:
                if p.pair.base == ab.asset:
                    price = p.last_token_price
                    price_at = p.last_pricing_at
                    usd_value = float(diff) * price if price is not None else None
                    break

        elif mapping.is_one_to_one_asset_to_position():
            position = mapping.get_only_position()

            if isinstance(position, TradingPosition):
                dust_epsilon = get_close_epsilon_for_pair(position.pair)
            elif isinstance(position, ReservePosition):
                dust_epsilon = get_dust_epsilon_for_asset(position.asset)
            elif position is None:
                dust_epsilon = DEFAULT_DUST_EPSILON
            else:
                raise NotImplementedError(f"Could not figure out position: {position}")

            usd_value = position.calculate_quantity_usd_value(diff) if position else None

            if isinstance(position, TradingPosition):
                price = position.last_token_price
                price_at = position.last_pricing_at
        else:
            # Loan based positions have multiple assets, both in base and quote.
            # We use some values from the first position (across multiple) to
            # estimate values.
            first_position = mapping.get_first_position()
            dust_epsilon = get_dust_epsilon_for_asset(asset)
            usd_value = None

        logger.debug("Correction check worth of %s worth of %f USD, actual amount %s, expected amount %s", ab.asset, usd_value or 0, actual_amount, expected_amount)

        if exact_assets and ab.asset in exact_assets:
            pair_relative_epsilon = dust_epsilon = 0.0
        elif relative_epsilon is None:
            pair_relative_epsilon = get_relative_epsilon_for_asset(ab.asset)
        else:
            pair_relative_epsilon = relative_epsilon

        mismatch = is_relative_mismatch(actual_amount, expected_amount, pair_relative_epsilon, dust_epsilon)

        closed_bridge = next((p for p in mapping.positions if isinstance(p, TradingPosition) and p.is_closed() and p.pair.is_cctp_bridge()), None)
        if mismatch and closed_bridge:
            # A closed position counts as zero, but a bridge can close overdrawn.
            # Correct it from the balance it will have when it is reopened.
            expected_amount = closed_bridge.get_available_bridge_capital()
            usd_value = closed_bridge.calculate_quantity_usd_value(actual_amount - expected_amount)

        if mismatch or all_balances:
            yield AccountingBalanceCheck(
                AccountingCorrectionCause.unknown_cause,
                sync_model.get_token_storage_address(),
                ab.asset,
                mapping.positions,
                expected_amount,
                actual_amount,
                dust_epsilon,
                pair_relative_epsilon,
                ab.block_number,
                ab.timestamp,
                usd_value,
                reserve,
                mismatch,
                price=price,
                price_at=price_at,
            )


def apply_accounting_correction(
    state: State,
    correction: AccountingBalanceCheck,
    strategy_cycle_included_at: datetime.datetime | None,
):
    """Update the state to reflect the true on-chain balances."""

    assert correction.type == AccountingCorrectionCause.unknown_cause, f"Not supported: {correction}"
    assert correction.timestamp

    frozen_count = len(state.portfolio.frozen_positions)
    if frozen_count > 0:
        raise AssertionError(f"We have {frozen_count} frozen positions. Run repair for these first before attempting an accounting correction.")

    portfolio = state.portfolio
    asset = correction.asset
    position = correction.position
    block_number = correction.block_number

    event_id = portfolio.next_balance_update_id
    portfolio.next_balance_update_id += 1

    if isinstance(position, TradingPosition):
        position_type = BalanceUpdatePositionType.open_position
        position_id = correction.position.position_id
        assert position.is_spot() or position.is_credit_supply() or position.pair.is_cctp_bridge() or position.pair.is_vault(), f"Correction not yet implemented for all position types, got {position}"
        logger.info(
            "Correcting %s %s, asset %s, %f -> %f",
            position.pair.kind.name,
            position.get_human_readable_name(),
            asset,
            correction.expected_amount,
            correction.actual_amount,
        )
        # assert position.is_open(), f"Cannot correct already closed positions, got {position}"
    elif isinstance(position, ReservePosition):
        position_type = BalanceUpdatePositionType.reserve
        position_id = None
        logger.info("Correcting reserve %s, asset %s, %f -> %f", position, asset, correction.expected_amount, correction.actual_amount)
    elif position is None:
        # Tokens were for a trading position, but no position was open.
        # Open a new position
        raise NotImplementedError()
    else:
        raise NotImplementedError()

    notes = f"Accounting correction based on the actual on-chain balances.\n" \
        f"The internal ledger balance was  {correction.expected_amount} {asset.token_symbol}\n" \
        f"On-chain balance was {correction.actual_amount} {asset.token_symbol} at block {block_number or 0:,}\n" \
        f"Balance was updated {correction.quantity} {asset.token_symbol}\n"

    evt = BalanceUpdate(
        balance_update_id=event_id,
        position_type=position_type,
        cause=BalanceUpdateCause.correction,
        asset=correction.asset,
        block_mined_at=correction.timestamp,
        strategy_cycle_included_at=strategy_cycle_included_at,
        chain_id=asset.chain_id,
        old_balance=correction.expected_amount,
        usd_value=correction.usd_value,
        quantity=correction.quantity,
        owner_address=None,
        tx_hash=None,
        log_index=None,
        position_id=position_id,
        block_number=correction.block_number,
        notes=notes,
    )

    assert evt.balance_update_id not in position.balance_updates, f"Alreaddy written: {evt}"
    position.balance_updates[evt.balance_update_id] = evt

    ref = BalanceEventRef(
        balance_event_id=evt.balance_update_id,
        strategy_cycle_included_at=strategy_cycle_included_at,
        cause=evt.cause,
        position_type=position_type,
        position_id=evt.position_id,
        usd_value=evt.usd_value,
    )

    if isinstance(position, TradingPosition):
        # Balance_updates toggle is enough
        position.balance_updates[evt.balance_update_id] = evt

        # The position has gone to zero
        if position.can_be_closed():
            # In a lot of places we assume that a position with 1 trade cannot be closed
            # Make a 0-sized trade so that we know the position is closed
            t = close_position_with_empty_trade(portfolio, position)
            logger.info("Position %s closed with a trade %s", position, t)
            assert position.is_closed()
        elif not position.pair.is_cctp_bridge():
            # A bridge position holds free cash here even if bridged-back profits
            # took its gross quantity below zero
            assert position.get_quantity() > 0, \
                f"Spot position should have positive quantity, got {position} with {position.get_quantity()}\n" \
                f"Accounting correction is: {correction}"

        if position.is_credit_supply():
            logger.info("Credit tracking reset for: %s", position)
            reset_credit_supply_loan(
                position,
                timestamp=correction.timestamp,
                quantity=correction.actual_amount,
                block_number=correction.block_number,
            )

    elif isinstance(position, ReservePosition):
        # No fancy method to correct reserves
        position.quantity += correction.quantity
    else:
        raise NotImplementedError()

    # Bump our last updated date
    accounting = state.sync.accounting
    accounting.balance_update_refs.append(ref)
    accounting.last_updated_at = native_datetime_utc_now()
    accounting.last_block_scanned = evt.block_number

    return evt


def correct_accounts(
    state: State,
    corrections: List[AccountingBalanceCheck],
    strategy_cycle_included_at: datetime.datetime | None,
    tx_builder: TransactionBuilder,
    interactive=True,
    unknown_token_receiver: HexAddress | str | None = None,
    block_identifier: BlockIdentifier = None,
    block_timestamp: datetime.datetime = None,
    token_fix_method=UnknownTokenPositionFix.open_missing_position,
    strategy_universe: TradingStrategyUniverse | None = None,
    pricing_model: PricingModel | None = None,
) -> Iterable[BalanceUpdate]:
    """Apply the accounting corrections on the state (internal ledger).

    - Change values of the underlying positions

    - Create BalanceUpdate events and store them in the state

    - Create BalanceUpdateRefs and store them in the state

    .. note::

        You need to iterate the returend iterator to have any of the corrections applied.

    :return:
        Tuple (corrected anythimg, iterator of corrections).
    """

    if interactive:

        for c in corrections:
            print("Correction needed:", c)

        # print(f"Any tokens that cannot be assigned to an open position will be send to {unknown_token_receiver}")
        confirmation = input("Attempt to correct balances [y/n]")
        if not is_accounting_correction_confirmation_yes(confirmation):
            raise AccountingCorrectionAborted(
                f"Accounting correction aborted: expected exact 'y' to confirm, got {confirmation!r}. "
                f"No balances were changed. Re-run correct-accounts and type y at the prompt to apply corrections."
            )

    for correction in corrections:

        position = correction.position
        closed = False
        if isinstance(position, TradingPosition):
            if position.is_closed() and position.pair.is_cctp_bridge():
                # Bridging back all free cash closed the record that new cash on that chain belongs to
                reopened = state.portfolio.reopen_closed_bridge_position_for_chain(position.pair.get_destination_chain_id(), native_datetime_utc_now())
                assert reopened is position, f"Correction is for {position}, but the latest closed bridge position is {reopened}"
            elif position.is_closed():
                closed = True

        # Could not map to open position,
        # but we do not have code to open new positions yet.
        # Just deal with it by transferring away.
        if position is None:
            if token_fix_method == UnknownTokenPositionFix.transfer_away:
                logger.info("Transfer away token without open position: %s", correction)
                transfer_away_assets_without_position(
                    correction,
                    unknown_token_receiver,
                    tx_builder,
                )
            elif token_fix_method == UnknownTokenPositionFix.open_missing_position:

                if correction.is_usd_low_value_diff():
                    usd_value = correction.usd_value
                    logger.info(
                        "Position value %s USD is too low to correct - looks dusty: %s",
                        correction,
                        usd_value,
                    )
                    continue

                logger.info("Open a new position in the state to match our wallet balance: %s", correction)
                open_missing_position(
                    strategy_universe,
                    state,
                    pricing_model,
                    correction,
                )
            else:
                raise NotImplementedError()

        elif closed:

            if token_fix_method == UnknownTokenPositionFix.open_missing_position:
                logger.info("Closed position detected with tokens left. Open a new position in the state to match our wallet balance: %s", correction)
                open_missing_position(
                    strategy_universe,
                    state,
                    pricing_model,
                    correction,
                )

            elif token_fix_method == UnknownTokenPositionFix.transfer_away:

                logger.info("Asset transfer with closed position: %s", correction)
                # We have tokens on a closed position.
                # Likely we have a failure, we closed position internally,
                # but the selling trade failed to execute.
                # Alternatively we reopenend a position,
                # but the buying trade failed to execute.
                transfer_away_assets_without_position(
                    correction,
                    unknown_token_receiver,
                    tx_builder,
                )
            else:
                raise NotImplementedError(f"Does not know how to fix {token_fix_method} for position {correction}")
        else:
            logger.info("Internal state balance fix: %s", correction)
            # Change open position balance to match the on-chain balance
            yield apply_accounting_correction(state, correction, strategy_cycle_included_at)

    # Update last scanned block, so we do not rescan events we might have skipped
    if block_identifier is not None:
        state.sync.treasury.last_block_scanned = block_identifier
        if block_timestamp:
            state.sync.treasury.last_updated_at = block_timestamp

    else:
        logger.warning("Treasury sync block identifier missing")


def transfer_away_assets_without_position(
    correction: AccountingBalanceCheck,
    unknown_token_receiver: HexAddress | str,
    tx_builder: TransactionBuilder,
):
    """Transfer away non-reserve assets that cannot be mapped to an open position.

    TODO: Correct approach would be to open a new trading position
    directly in the correction, but it's complicated and we do not want to get there yet.

    :param correction:

    :param unknown_token_receiver:
    """

    position = correction.position

    if isinstance(position, TradingPosition):
        # Don't move tokens away from open position
        assert position.is_closed()
    else:
        # No closed or open position
        assert correction.position is None

    assert not correction.reserve_asset

    web3 = tx_builder.web3
    asset = correction.asset

    token = fetch_erc20_details(
        web3,
        asset.address,
    )

    tokens_to_transfer = correction.quantity
    tokens_to_transfer_raw = token.convert_to_raw(tokens_to_transfer)

    asset_delta = AssetDelta(
        Web3.to_checksum_address(token.address),
        -tokens_to_transfer_raw,
    )

    logger.info(f"Transfering %s %s to the clean up wallet %s as we could not map the token to any open position",
                correction.quantity,
                asset.token_symbol,
                unknown_token_receiver)

    args_bound_func = token.contract.functions.transfer(
        Web3.to_checksum_address(unknown_token_receiver),
        tokens_to_transfer_raw
    )

    blockchain_data = tx_builder.sign_transaction(
        token.contract,
        args_bound_func,
        gas_limit=250_000,
        asset_deltas=[asset_delta],
        notes="Accounting correction transaction, removing assets",
    )

    tx_hash = web3.eth.send_raw_transaction(blockchain_data.get_prepared_raw_transaction())
    logger.info("Broadcasted %s", tx_hash.hex())
    assert_transaction_success_with_explanation(web3, tx_hash)
    logger.info("Fix tx %s complete", tx_hash.hex())


def open_missing_spot_position_direct(
    strategy_universe: TradingStrategyUniverse,
    state: State,
    pricing_model: PricingModel,
    timestamp: datetime.datetime,
    asset: AssetIdentifier,
    quantity: Decimal,
) -> tuple[TradingPosition, TradeExecution]:
    """Open a missing spot position.

    - Assume the token belongs to a spot position which we attempted to open,
      but state update failed (tx went eventually thru).

    """

    logger.info(
        "Fixing missing open position, asset: %s, quantity: %s",
        asset,
        quantity,
    )

    pair_universe = strategy_universe.data_universe.pairs

    # Find all pairs that could match our
    # asset we hold
    matching_pairs = []
    for raw_pair in pair_universe.iterate_pairs():
        trading_pair = translate_trading_pair(raw_pair)
        if trading_pair.base == asset:
            matching_pairs.append(trading_pair)

    if len(matching_pairs) == 0:
        raise RuntimeError(f"Could not find any spot pair for asset {asset}")

    #
    # We can have a strategy where the same base token is on multiple pairs,
    # then assume we get can one with the lowest fees
    #
    if len(matching_pairs) > 1:
        logger.warning(f"Found multiple matching trading pairs for asset {asset}, {matching_pairs}")
        pair = sorted(matching_pairs, key=lambda tp: tp.fee)[0]
        logger.warning(f"Will pick one with the lowest fees: {pair}")
    else:
        pair = matching_pairs[0]

    assert pair.is_spot() or pair.is_vault(), f"Not spot: {pair}"

    quantity = quantity
    assert quantity > 0

    notes = f"Creating a position for tokens that did not have open position: {asset}"

    position_manager = PositionManager(timestamp, strategy_universe, state, pricing_model)

    value = pricing_model.get_mid_price(timestamp, pair) * float(quantity)
    assert position_manager.get_current_position_for_pair(pair) is None

    trades = position_manager.open_spot(
        pair,
        value,
        notes=notes,
    )
    assert len(trades) == 1
    trade = trades[0]

    position = position_manager.get_current_position_for_pair(pair)
    position.add_notes_message(notes)

    trade.flags |= {TradeFlag.missing_position_repair, TradeFlag.open}

    trade.executed_quantity = quantity
    trade.executed_reserve = value
    trade.executed_at = timestamp

    return position, trade


def open_missing_spot_position(
    strategy_universe: TradingStrategyUniverse,
    state: State,
    pricing_model: PricingModel,
    correction: AccountingBalanceCheck,
) -> tuple[TradingPosition, TradeExecution]:
    """Open a missing spot position.

    - Assume the token belongs to a spot position which we attempted to open,
      but state update failed (tx went eventually thru).

    """
    logger.info("Open missing spot position for correction: %s", correction)
    timestamp = native_datetime_utc_now()
    return open_missing_spot_position_direct(
        strategy_universe,
        state,
        pricing_model,
        timestamp,
        correction.asset,
        correction.quantity,
    )


def open_missing_credit_position(
    strategy_universe: TradingStrategyUniverse,
    state: State,
    pricing_model: PricingModel,
    correction: AccountingBalanceCheck,
) -> tuple[TradingPosition, TradeExecution]:
    """Open a missing spot position.

    - Assume the token belongs to a spot position which we attempted to open,
      but state update failed (tx went eventually thru).

    """


    logger.info("Fixing missing open position: %s", correction)

    # Find all pairs that could match our
    # asset we hold
    matching_pairs = []
    for trading_pair in strategy_universe.iterate_credit_for_reserve():
        if trading_pair.base == correction.asset:
            matching_pairs.append(trading_pair)

    if len(matching_pairs) == 0:
        raise RuntimeError(f"Could not find any credit pair for asset {correction.asset} for correction {correction}")

    assert len(matching_pairs) == 1, f"Found multiple matching trading pairs for asset {correction.asset}, correction {correction}, {matching_pairs}"

    pair = matching_pairs[0]
    assert pair.is_credit_supply(), f"Not credit: {pair}"

    quantity = correction.quantity
    assert quantity > 0

    notes = f"Creating an account correction position for tokens that did not have open position: {correction}"

    timestamp = native_datetime_utc_now()
    position_manager = PositionManager(timestamp, strategy_universe, state, pricing_model)
    interest_rate = strategy_universe.get_latest_supply_apr(pair.quote, timestamp)
    value = float(quantity)  # Assume USD loan

    trades = position_manager.open_credit_supply_position_for_reserves(
        amount=value,
        notes=notes,
    )
    assert len(trades) == 1
    trade = trades[0]
    assert trade.pair == pair  # Check we are still honouring our only lending reserve

    # Build Loan and Collateral data structures by hand
    position = position_manager.get_current_position_for_pair(pair)
    trade.flags |= {TradeFlag.missing_position_repair, TradeFlag.open}
    trade.executed_quantity = quantity
    trade.executed_at = timestamp
    trade.executed_loan_update = trade.planned_loan_update
    position.loan = trade.planned_loan_update
    position.loan.collateral.quantity = quantity
    position.loan.collateral.interest_rate_at_open = interest_rate
    position.loan.collateral.last_interest_rate = interest_rate
    position.loan.last_pricing_at = timestamp
    position.loan.last_usd_price = value
    return position, trade



def open_missing_position(
    strategy_universe: TradingStrategyUniverse,
    state: State,
    pricing_model: PricingModel,
    correction: AccountingBalanceCheck,
):
    """"We have tokens for a trading pair, but no position is closed.

    - Fix by initialising a new open position
    """

    assert isinstance(strategy_universe, TradingStrategyUniverse)
    assert (correction.position is None) or (correction.position.is_closed()) , "open_missing_credit_position(): this can be only applied to assets that do not match known open position"
    assert pricing_model is not None, "Pricing model must be given to give the initial value of created positions"

    credit = correction.asset.is_credit()

    if credit:
        position, trade = open_missing_credit_position(
            strategy_universe,
            state,
            pricing_model,
            correction,
        )
    else:
        position, trade = open_missing_spot_position(
            strategy_universe,
            state,
            pricing_model,
            correction,
        )

    assert trade.is_repair_trade()
    assert trade.is_executed()
    assert trade.is_success()

    quantity = position.get_quantity()

    logger.info("Fixed %s. Generated trade: %s, position: %s", correction, trade, position)
    assert position.is_open()
    assert position.get_quantity() == quantity, f"Mismatch: {position.get_quantity()} vs {quantity}"
    return trade


def create_missing_exchange_account_positions(
    strategy_universe: TradingStrategyUniverse,
    state: State,
    strategy_cycle_at: datetime.datetime,
) -> list[TradeExecution]:
    """Create positions for exchange account pairs that don't have open positions.

    Scans the trading universe for exchange account pairs (Derive, CCXT, Hyperliquid)
    and creates positions for any that don't already exist in the state.

    This is useful when:
    - A strategy defines exchange account pairs in create_trading_universe()
    - But hasn't yet called open_exchange_account_position() in decide_trades()
    - Running correct-accounts should auto-create these positions

    The function creates positions with placeholder values (1 USD). Subsequent
    sync via ExchangeAccountSyncModel will update positions with actual account values.

    :param strategy_universe:
        The trading universe containing all pairs (including exchange account pairs)

    :param state:
        Current strategy state to check for existing positions and create new ones

    :param strategy_cycle_at:
        Timestamp for position creation (typically native_datetime_utc_now())

    :return:
        List of created trades (for logging purposes only, not to be returned from decide_trades)

    :raise AssertionError:
        If reserve assets aren't configured properly in the universe
    """
    logger.info("Scanning universe for missing exchange account positions...")

    created_trades = []

    # Get pair universe
    pair_universe = strategy_universe.data_universe.pairs

    # Find exchange account pairs
    for dex_pair in pair_universe.iterate_pairs():
        # Translate to TradingPairIdentifier
        pair = translate_trading_pair(dex_pair)

        if not pair.is_exchange_account():
            continue

        # A frozen position still tracks the account; never open a second one next to it.
        if any(position.pair == pair for position in state.portfolio.get_open_and_frozen_positions()):
            logger.debug("Exchange account position already exists for %s, skipping", pair)
            continue

        # Get reserve asset
        assert len(strategy_universe.reserve_assets) > 0, \
            "Strategy universe must have at least one reserve asset to create exchange account positions"
        reserve_asset = strategy_universe.reserve_assets[0]

        # Create position with placeholder value
        logger.info("Creating exchange account position for %s (%s)",
                   pair.get_human_description(),
                   pair.get_exchange_account_protocol())

        # Lighter positions open at zero, as the Lighter strategies do: a
        # vault with several sub-accounts would otherwise move one placeholder
        # dollar out of reserves per account. Sync sets the real equity.
        placeholder = Decimal(0) if pair.get_exchange_account_protocol() == LIGHTER_PROTOCOL else Decimal(1)
        trades = open_exchange_account_position(
            state=state,
            strategy_cycle_at=strategy_cycle_at,
            pair=pair,
            reserve_currency=reserve_asset,
            reserve_amount=placeholder,  # Placeholder value, sync will update
            notes=f"Auto-created by correct-accounts for {pair.get_exchange_account_protocol()}",
        )
        created_trades.extend(trades)

    logger.info("Created %d exchange account position(s)", len(created_trades))
    return created_trades


def create_missing_cctp_bridge_positions(
    strategy_universe: TradingStrategyUniverse,
    state: State,
    strategy_cycle_at: datetime.datetime,
    sync_model: SyncModel,
) -> list[TradeExecution]:
    """Reconstruct missing CCTP positions from funded destination balances.

    A configured route can have an empty Safe. Creating a 1 USDC placeholder
    for such a route leaves a fictitious trade and write-off after reconciliation.
    Read destination custody through the same sync model as the account check
    and book only balances that actually exist on-chain. The reconstructed trade
    records destination cash already in custody. Source reserve changes are
    reconciled separately, and only open or frozen positions already track a
    destination balance.

    :param strategy_universe:
        The trading universe containing all pairs (including bridge pairs)

    :param state:
        Current strategy state to check for existing positions and create new ones

    :param strategy_cycle_at:
        Timestamp for position creation

    :param sync_model:
        Reads destination token balances from the configured custody accounts.

    :return:
        List of created trades (for logging purposes)
    """

    tracked_assets = {
        position.pair.base.get_identifier()
        for position in state.portfolio.get_open_and_frozen_positions()
        if position.pair.is_cctp_bridge()
    }
    candidates: dict[str, TradingPairIdentifier] = {}

    for pair in strategy_universe.iterate_pairs():
        if not pair.is_cctp_bridge():
            continue

        # A bridge ledger represents a destination token balance. Key by chain
        # and token so duplicate routes cannot book that same balance twice.
        asset_id = pair.base.get_identifier()
        if asset_id not in tracked_assets:
            candidates.setdefault(asset_id, pair)

    if not candidates:
        return []

    assert strategy_universe.reserve_assets, \
        "Strategy universe must have at least one reserve asset to create bridge positions"
    reserve_asset = strategy_universe.reserve_assets[0]
    assets = [pair.base for pair in candidates.values()]
    # Complete the custody reads before mutating state. A failed satellite
    # lookup must propagate and cannot stand in for an observed zero balance.
    balances = list(sync_model.fetch_onchain_balances(assets))
    created_trades = []
    for balance in balances:
        amount = balance.amount
        if amount <= 0:
            continue

        pair = candidates[balance.asset.get_identifier()]
        position, trade, _ = state.create_trade(
            strategy_cycle_at=strategy_cycle_at,
            pair=pair,
            quantity=None,
            reserve=amount,
            assumed_price=1.0,
            trade_type=TradeType.rebalance,
            reserve_currency=reserve_asset,
            reserve_currency_price=1.0,
            notes="Auto-created by correct-accounts for CCTP bridge",
            pair_fee=0.0,
            lp_fees_estimated=0,
        )

        if not position.portfolio_value_at_open:
            position.portfolio_value_at_open = float(amount)

        trade.mark_success(
            executed_at=strategy_cycle_at,
            executed_price=1.0,
            executed_quantity=amount,
            executed_reserve=amount,
            lp_fees=0,
            native_token_price=0,
            force=True,
        )

        created_trades.append(trade)

    return created_trades


def create_missing_vault_positions(
    strategy_universe: "TradingStrategyUniverse",
    state: State,
    strategy_cycle_at: datetime.datetime,
    vault_value_func: "Callable[[TradingPairIdentifier], Decimal]",
) -> list["TradeExecution"]:
    """Create positions for Hypercore vault pairs that don't have open positions.

    Scans the trading universe for Hypercore vault pairs and creates positions
    for any that don't already exist in the state. Queries the Hyperliquid info
    API for actual vault equity and creates the position with that value.

    Follows the same pattern as :func:`create_missing_exchange_account_positions`.

    :param strategy_universe:
        The trading universe containing all pairs (including vault pairs)

    :param state:
        Current strategy state to check for existing positions and create new ones

    :param strategy_cycle_at:
        Timestamp for position creation

    :param vault_value_func:
        Function that takes a TradingPairIdentifier and returns vault equity in USD.
        Created via ``create_hypercore_vault_value_func()``.

    :return:
        List of created trades (for logging purposes)
    """
    logger.info("Scanning universe for missing Hypercore vault positions...")

    created_trades = []

    pair_universe = strategy_universe.data_universe.pairs

    for dex_pair in pair_universe.iterate_pairs():
        pair = translate_trading_pair(dex_pair)

        if not pair.is_hyperliquid_vault():
            continue

        existing_position = state.portfolio.get_position_by_trading_pair(pair)
        if existing_position and existing_position.is_open():
            logger.debug("Vault position already exists for %s, skipping", pair)
            continue

        # Query actual vault equity from Hyperliquid API
        try:
            equity = vault_value_func(pair)
        except Exception as e:
            logger.error("Failed to query vault equity for %s: %s", pair, e)
            continue

        if equity <= 0:
            logger.info("No vault equity for %s, skipping position creation", pair)
            continue

        assert len(strategy_universe.reserve_assets) > 0, \
            "Strategy universe must have at least one reserve asset to create vault positions"
        reserve_asset = strategy_universe.reserve_assets[0]

        # Dust-level equity with no open position: write it off, the same way
        # leftover spot dust is ignored once a position has been closed.
        #
        # Hypercore vault withdrawals cannot safely request exact live equity.
        # A verified full close may leave up to five USD on-chain because NAV
        # can move before HyperCore processes the queued action. This is the
        # same global accounting boundary used by state settlement.
        #
        # We must NOT manufacture a closed "dust" position for the residual
        # here. This function runs on every correct-accounts cycle and the
        # residual stays on-chain indefinitely, so each run would re-detect the
        # same dust and create yet another empty closed position. That spammed
        # the hyper-ai closed-positions list with hundreds of zero-quantity
        # positions. Other trading pairs simply leave such sub-dust balances
        # written off; do the same for Hypercore vaults and just skip it.
        # We intentionally also ignore external deposits at or below this
        # operational minimum: tracking them creates positions that cannot be
        # distinguished safely from a retained close residual.
        dust_epsilon = HYPERCORE_ACCEPTED_RESIDUAL_USD
        if equity <= float(dust_epsilon):
            logger.info(
                "Vault equity $%.4f for %s is at or below dust epsilon %.2f, ignoring as written-off dust",
                equity, pair.get_human_description(), dust_epsilon,
            )
            continue

        logger.info(
            "Creating Hypercore vault position for %s (equity=$%.2f)",
            pair.get_human_description(),
            equity,
        )

        # Create position directly using state.create_trade() + mark_success()
        # pattern (same as create_missing_cctp_bridge_positions).
        # Cannot use open_exchange_account_position() because it asserts
        # pair.is_exchange_account().
        position, trade, created = state.create_trade(
            strategy_cycle_at=strategy_cycle_at,
            pair=pair,
            quantity=None,
            reserve=equity,
            assumed_price=1.0,
            trade_type=TradeType.rebalance,
            reserve_currency=reserve_asset,
            reserve_currency_price=1.0,
            notes="Auto-created by correct-accounts for Hypercore vault",
            pair_fee=0.0,
            lp_fees_estimated=0,
        )

        if not position.portfolio_value_at_open:
            position.portfolio_value_at_open = float(equity)

        trade.mark_success(
            executed_at=strategy_cycle_at,
            executed_price=1.0,
            executed_quantity=equity,
            executed_reserve=equity,
            lp_fees=0,
            native_token_price=0,
            force=True,
        )

        created_trades.append(trade)

    logger.info("Created %d Hypercore vault position(s)", len(created_trades))
    return created_trades


def check_accounts(
    pair_universe: PandasPairUniverse,
    reserve_assets: Collection[AssetIdentifier],
    state: State,
    sync_model: SyncModel,
    block_identifier: BlockIdentifier = None,
    exchange_account_value_func: Callable[..., Decimal] | None = None,
    check_clean: bool = True,
    excluded_assets: set[AssetIdentifier] | None = None,
) -> Tuple[bool, pd.DataFrame]:
    """Create a summary accounting corrections needed.

    Create a human-readable DataFrame of accounting inconsistencies.

    :param pair_universe:
        Trading pairs we have.

        Needed to get token addresses we read on-chain.

    :param reserve_assets:
        Cannot be deducted from pair universe.

    :param state:
        Current strategy state we check

    :param block_identifier:
        Observation block for the primary chain. Satellite readers select
        their own safe observation blocks.

    :param exchange_account_value_func:
        Optional public account-value reader for external exchange positions.
        The check is read-only and does not create balance update events.

    :param check_clean:
        Refuse a state with unfinished trades. ``check-accounts`` turns this
        off after classifying supported pending routed operations or Lighter
        transfers, which it reports instead of declaring the account clean.

    :param excluded_assets:
        Explicitly unchecked assets affected by those pending operations,
        including cash shared with them. These assets are not compared.

    :return:
        Tuple (accounts clean, accounting clean Dataframe that can be printed to the console)
    """

    # Any unbroadcasted trades need to be cleaned up first
    if check_clean:
        state.check_if_clean()

    if block_identifier is None:
        web3 = sync_model.web3
        block_identifier = get_almost_latest_block_number(web3)

    logger.info(f"Checking accounts at block {block_identifier:,}")

    clean = True
    corrections = list(calculate_account_corrections(
        pair_universe,
        reserve_assets,
        state,
        sync_model,
        relative_epsilon=None,
        all_balances=True,
        block_identifier=block_identifier,
        excluded_assets=excluded_assets,
    ))
    corrections.extend(_build_hypercore_vault_account_checks(state, sync_model, block_identifier))
    if exchange_account_value_func is not None:
        corrections.extend(_build_exchange_account_checks(
            state,
            exchange_account_value_func,
            block_identifier,
        ))

    idx = []
    items = []
    for c in corrections:
        row_idx, row_item = _format_account_check_row(c, state)
        idx.append(row_idx)
        items.append(row_item)

        if c.mismatch and row_item["Lowval"] != "Y":
            clean = False

    df = pd.DataFrame(items, index=idx)
    df = df.fillna("")
    df = df.replace({pd.NaT: ""})
    return clean, df


def _build_exchange_account_checks(
    state: State,
    account_value_func: Callable[..., Decimal],
    block_identifier: BlockIdentifier,
) -> list[AccountingBalanceCheck]:
    """Compare tracked exchange-account equity with a live public reading."""
    positions = [
        position
        for position in state.portfolio.get_open_and_frozen_positions()
        if position.is_exchange_account()
    ]
    checks: list[AccountingBalanceCheck] = []
    observed_at = native_datetime_utc_now()

    for position in positions:
        expected_amount = position.get_quantity()
        protocol = position.pair.get_exchange_account_protocol()
        account_id = position.pair.get_exchange_account_id()
        actual_amount = account_value_func(
            position.pair,
            block_identifier=block_identifier,
        )
        dust_epsilon = get_close_epsilon_for_pair(position.pair)
        relative_epsilon = get_relative_epsilon_for_pair(position.pair)
        mismatch = is_relative_mismatch(
            actual_amount,
            expected_amount,
            relative_epsilon,
            dust_epsilon,
        )
        checks.append(AccountingBalanceCheck(
            type=AccountingCorrectionCause.unknown_cause,
            holding_address=f"{protocol}:{account_id}",
            asset=position.pair.base,
            positions={position},
            expected_amount=expected_amount,
            actual_amount=actual_amount,
            dust_epsilon=dust_epsilon,
            relative_epsilon=relative_epsilon,
            block_number=block_identifier,
            timestamp=observed_at,
            usd_value=abs(float(actual_amount - expected_amount)),
            reserve_asset=False,
            mismatch=mismatch,
            price=position.last_token_price,
            price_at=position.last_pricing_at,
        ))

    return checks


def _build_hypercore_vault_account_checks(
    state: State,
    sync_model: SyncModel,
    block_identifier: BlockIdentifier = None,
) -> list[AccountingBalanceCheck]:
    """Create read-only account check rows for Hypercore vault positions.

    Hypercore vaults are tracked via the Hyperliquid API, not ERC-20
    balances, so they never enter the generic asset-map based correction
    path. Reuse the pair-aware multichain balance helper to fetch live
    equity for the vault pairs already present in state.

    Duplicate open positions for the same Hypercore vault must be rejected
    here. One live vault equity reading cannot be mapped to multiple state
    positions, and allowing that would produce a misleading accounting
    mismatch table instead of pointing at the real state corruption.

    Hypercore positions keep ``quantity`` as deposited USDC and
    ``last_token_price`` as the latest share price multiplier, so the
    account check must compare live equity against the position's
    expected USD equity, not against raw quantity.
    """

    vault_positions = [
        p for p in state.portfolio.get_open_and_frozen_positions()
        if p.pair.is_hyperliquid_vault()
    ]

    transit_trades = []
    for position in state.portfolio.get_open_and_frozen_positions():
        # Real TradingPosition instances always have ``trades``. Keep this
        # audit-only scan tolerant of the lightweight position objects used by
        # integrations which only need the vault-equity account check.
        for trade in getattr(position, "trades", {}).values():
            metadata = trade.other_data or {}
            if has_unresolved_hypercore_accounting(trade):
                reconciliation = (
                    metadata.get("hypercore_stranded_usdc")
                    or metadata.get("hypercore_deposit_capital_at_risk")
                    or metadata.get(HYPERCORE_ACCOUNTING_RECONCILIATION_REQUIRED_KEY)
                )
                transit_trades.append((trade.trade_id, reconciliation))
    for trade_id, transit in transit_trades:
        # HyperCore transit USDC is not an ERC-20 Safe balance and must not be
        # manufactured by account correction. Keep the condition visible to the
        # operator while the routing/repair guards retain the allocation.
        logger.warning(
            "HyperCore live reconciliation required for failed trade #%s: %s. "
            "This HyperCore-specific check will not infer settlement; reconcile live balances first.",
            trade_id,
            transit,
        )

    logger.debug("Hypercore vault account checks discovered %d vault position(s)", len(vault_positions))

    if not vault_positions:
        return []

    positions_by_vault: dict[str, list[TradingPosition]] = {}
    for position in vault_positions:
        vault_address = Web3.to_checksum_address(
            position.pair.pool_address or position.pair.base.address
        )
        positions_by_vault.setdefault(vault_address, []).append(position)

    duplicate_vault_positions = {
        vault_address: positions
        for vault_address, positions in positions_by_vault.items()
        if len(positions) > 1
    }
    if duplicate_vault_positions:
        logger.error(
            "Duplicate Hypercore vault positions detected before account checks. "
            "Hypercore full withdrawals can leave residual dust, so this usually means a stale dust "
            "position stayed open and a later cycle opened a second live position for the same vault."
        )
        for vault_address, positions in duplicate_vault_positions.items():
            sample_pair = positions[0].pair
            logger.error(
                "Hypercore vault %s at %s has %d open/frozen positions",
                sample_pair.get_vault_name() or sample_pair.get_ticker(),
                vault_address,
                len(positions),
            )
            for position in positions:
                logger.error(
                    "Position #%s: quantity=%s, planned_quantity=%s, has_planned_trades=%s, "
                    "is_about_to_close=%s, can_be_closed=%s",
                    position.position_id,
                    position.get_quantity(),
                    position.get_quantity(planned=True),
                    position.has_planned_trades(),
                    position.is_about_to_close(),
                    position.can_be_closed(),
                )

        raise UnexpectedAccountingCorrectionIssue(
            "Duplicate Hypercore vault positions detected in state. "
            "This usually means a stale Hypercore dust residual stayed open and a later cycle opened "
            "a second live position for the same vault. Repair or close the residual state before "
            "running account checks."
        )

    balances = list(fetch_onchain_balances_multichain(
        sync_model.web3,
        sync_model.get_token_storage_address(),
        [],
        pairs=[p.pair for p in vault_positions],
        filter_zero=False,
        block_number=block_identifier,
    ))
    assert len(balances) == len(vault_positions), \
        f"Expected {len(vault_positions)} Hypercore balances, got {len(balances)}"

    corrections: list[AccountingBalanceCheck] = []
    for position, balance in zip(vault_positions, balances, strict=True):
        quantity = position.get_quantity()
        expected_amount = Decimal(str(position.calculate_quantity_usd_value(quantity)))
        actual_amount = balance.amount
        dust_epsilon = get_close_epsilon_for_pair(position.pair)
        relative_epsilon = get_relative_epsilon_for_pair(position.pair)
        mismatch = is_relative_mismatch(
            actual_amount,
            expected_amount,
            relative_epsilon,
            dust_epsilon,
        )

        corrections.append(AccountingBalanceCheck(
            type=AccountingCorrectionCause.unknown_cause,
            holding_address=sync_model.get_token_storage_address(),
            asset=position.pair.base,
            positions={position},
            expected_amount=expected_amount,
            actual_amount=actual_amount,
            dust_epsilon=dust_epsilon,
            relative_epsilon=relative_epsilon,
            block_number=balance.block_number,
            timestamp=balance.timestamp,
            usd_value=float(actual_amount - expected_amount),
            reserve_asset=False,
            mismatch=mismatch,
            price=position.last_token_price,
            price_at=position.last_pricing_at,
        ))

    logger.debug("Built %d Hypercore vault account check row(s)", len(corrections))
    return corrections


def _format_account_check_row(
    correction: AccountingBalanceCheck,
    state: State,
) -> tuple[str, dict]:
    """Turn one account check into a CLI table row."""

    low_value = correction.is_usd_low_value_diff()
    position = correction.position

    match position:
        case None:
            position_label = "No open position"
        case ReservePosition():
            position_label = "Reserves"
        case TradingPosition():
            if position.pair.is_vault():
                position_label = position.pair.get_vault_name() or position.pair.get_ticker()
            else:
                position_label = position.pair.get_ticker()
        case _:
            raise NotImplementedError()

    dust = correction.is_dusty()

    if correction.expected_amount:
        relative_diff = (correction.actual_amount - correction.expected_amount) / correction.expected_amount
        mismatch_str = f"{relative_diff * 100:.2f}%"
    else:
        mismatch_str = "Y"

    blacklisted = False
    if isinstance(position, TradingPosition):
        blacklisted = not state.is_good_pair(position.pair)
        if blacklisted:
            logger.info(f"Detected blacklisted pair in accounting: {position_label}")

    return correction.asset.token_symbol, {
        "Chain": correction.asset.chain_id,
        "Owner": correction.holding_address,
        "Block": correction.block_number,
        "Observed at": correction.timestamp,
        "Address": correction.asset.address,
        "Position": position_label,
        "Actual": f"{correction.actual_amount:.6f}",
        "Expected": f"{correction.expected_amount:.6f}",
        "Diff": f"{correction.quantity:.4f}",
        "Dusty": "Y" if dust else "N",
        "Lowval": "Y" if low_value else "N",
        "Misma": mismatch_str if correction.mismatch else "N",
        "Dust eps.": f"{correction.dust_epsilon:.4f}",
        "Rel eps": f"{correction.relative_epsilon:.4f}",
        "USD diff": f"{correction.usd_value:,.2f}" if correction.usd_value is not None else "-",
        "Blacklisted": blacklisted,
    }


def check_state_internal_coherence(state: State):
    """Check that no position has a trade which makes accounting unsafe.

    A planned trade is included in a position's available trading quantity, so
    the existing quantity comparison detects it. A started trade without a
    transaction is a separate crash window: reserve capital may already be
    allocated, but no transaction exists for the normal on-chain checks to
    reconcile. Detect it explicitly before any account correction can move
    funds or make that allocation look available again.
    """

    for p in state.portfolio.get_open_and_frozen_positions():
        quantity = p.get_quantity()
        trading_quantity = p.get_available_trading_quantity()
        assert quantity == trading_quantity, f"Position {p}, quantity {quantity}, available for trading {trading_quantity}, probably unexecuted trades. You need to run repair command first."
        started_without_transaction = [
            trade
            for trade in p.trades.values()
            if trade.get_status() == TradeStatus.started and not trade.blockchain_transactions
        ]
        assert not started_without_transaction, (
            f"Position {p} has started trade(s) without blockchain transactions "
            f"{started_without_transaction}. Run repair command first."
        )


def preflight_state_for_account_correction(
    state: State,
    *,
    allow_at_risk_hypercore_deposit: bool = False,
    allow_at_risk_hypercore_withdrawal: bool = False,
) -> None:
    """Refuse account correction before an unexecuted trade can cause a partial run.

    Account correction may include external side effects such as protocol-specific
    balance recovery.  Validate the internal state before those effects so a
    caller either receives a complete reconciliation or makes no balance move.

    :param state: State whose unfinished trades could make correction unsafe.
    :param allow_at_risk_hypercore_deposit: Permit only the single started
        HyperCore opening buy handled by the explicit incident correction path.
    :param allow_at_risk_hypercore_withdrawal: Permit only one ambiguous
        second-stage sell for the evidence-led withdrawal correction path.
    """
    at_risk_trades = [
        trade for trade in state.portfolio.get_all_trades()
        if has_unresolved_hypercore_accounting(trade)
    ]
    if at_risk_trades and allow_at_risk_hypercore_withdrawal:
        if len(at_risk_trades) != 1:
            raise RuntimeError("Expected exactly one unresolved withdrawal")
        trade = at_risk_trades[0]
        if not (trade.is_sell() and trade.pair.is_hyperliquid_vault()
                and trade.other_data.get("hypercore_second_stage_status") == "verification_ambiguous"):
            raise RuntimeError("Unsupported withdrawal recovery state")
        if any(t.trade_id != trade.trade_id and t.get_status() not in
               (TradeStatus.success, TradeStatus.failed, TradeStatus.repaired, TradeStatus.expired)
               for position in state.portfolio.get_open_and_frozen_positions()
               for t in position.trades.values()):
            raise RuntimeError("Repair other unfinished trades before withdrawal recovery")
        return
    if at_risk_trades:
        eligible = (
            allow_at_risk_hypercore_deposit
            and len(at_risk_trades) == 1
            and at_risk_trades[0].pair.is_hyperliquid_vault()
            and at_risk_trades[0].is_buy()
            and at_risk_trades[0].get_status() == TradeStatus.started
            and bool(at_risk_trades[0].blockchain_transactions)
        )
        if not eligible:
            raise AssertionError(
                "Unresolved HyperCore capital requires a single started vault deposit "
                "and explicit correct-accounts reconciliation; refusing other state changes"
            )

    has_pending_external_transfer = any(
        trade.is_exchange_account_transfer_pending()
        for position in state.portfolio.get_open_and_frozen_positions()
        for trade in position.trades.values()
    )
    if has_pending_external_transfer:
        state.check_if_clean()

    try:
        check_state_internal_coherence(state)
    except AssertionError as exc:
        raise AssertionError(
            "Cannot run correct-accounts because state has unexecuted trades. "
            "Run repair first, then retry correct-accounts --dry-run. "
            "This preflight runs before any HyperCore transit recovery or "
            "accounting mutation."
        ) from exc
