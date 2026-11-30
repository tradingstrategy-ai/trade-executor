"""Helper functions to translate Trading Strategy client data to trade executor data format."""
from math import isnan

import numpy as np

from eth_defi.erc_4626.core import GENERIC_ERC4626_PROTOCOL_SLUG

from tradeexecutor.state.identifier import AssetIdentifier, AssetType, TradingPairIdentifier, TradingPairKind
from tradeexecutor.strategy.vault_protocol import enrich_vault_pair
from tradeexecutor.strategy.vault_fee_data import get_vault_fee_internalised
from tradingstrategy.chain import ChainId
from tradingstrategy.exchange import ExchangeType
from tradingstrategy.lending import LendingReserve
from tradingstrategy.pair import DEXPair
from tradingstrategy.token import Token
from tradingstrategy.token_metadata import TokenMetadata
from tradingstrategy.vault import VaultMetadata


LEGACY_UNKNOWN_VAULT_PROTOCOL_SLUG = "<protocol-not-yet-identified>"


def _normalise_token_decimals(decimals: int | float) -> int | float:
    """Restore integer token decimal counts when Pandas promotes them to floats.

    Pass other values through so AssetIdentifier still rejects invalid counts.
    """
    if isinstance(decimals, (float, np.floating)) and decimals.is_integer():
        return int(decimals)
    return decimals


def translate_token(
    token: Token,
    require_decimals=True,
    underlying: AssetIdentifier | None = None,
    type: AssetType | None = AssetType.token,
    liquidation_threshold: float | None = None,
) -> AssetIdentifier:
    """Translate Trading Strategy token data definition to trade executor.

    Trading Strategy client uses compressed columnar data for pairs and tokens.

    Creates `AssetIdentifier` based on data coming from
    Trading Strategy :py:class:`tradingstrategy.pair.PandasPairUniverse`.

    :param underlying:
        Underlying asset for dynamic lending tokens.

    :param require_decimals:
        Most tokens / trading pairs are non-functional without decimals information.
        Assume decimals is in place. If not then raise AssertionError.
        This check allows some early error catching on bad data.

    :param type:
        What kind of asset this is.

    :param liquidation_theshold:
        Aave liquidation threhold for this asset, only collateral type asset can have this.
    """

    if require_decimals:
        assert token.decimals, f"Bad token: {token}"
        assert token.decimals > 0, f"Bad token: {token}"

    if liquidation_threshold:
        assert type == AssetType.collateral, f"Only collateral tokens can have liquidation threshold, got {type}"

    return AssetIdentifier(
        token.chain_id.value,
        token.address,
        token.symbol,
        _normalise_token_decimals(token.decimals),
        underlying=underlying,
        type=type,
        liquidation_threshold=liquidation_threshold,
    )


def translate_trading_pair(dex_pair: DEXPair, cache: dict | None = None) -> TradingPairIdentifier:
    """Translate trading pair from client download to the trade executor.

    Trading Strategy client uses compressed columnar data for pairs and tokens.

    Translates a trading pair presentation from Trading Strategy client Pandas format to the trade executor format.

    Trade executor work with multiple different strategies, not just Trading Strategy client based.
    For example, you could have a completely on-chain data based strategy.
    Thus, Trade Executor has its internal asset format.

    This module contains functions to translate asset presentations between Trading Strategy client
    and Trade Executor.


    This is called when a trade is made: this is the moment when trade executor data format must be made available.

    :param cache:
        Cache of constructed objects.

        Pair internal id -> TradingPairIdentifier

        See :py:class:`tradingstrategy.state.identifier.AssetIdentifier` for life cycle notes.
    """

    if cache is not None:
        cached = cache.get(dex_pair.pair_id)
        if cached is not None:
            return cached

    assert isinstance(dex_pair, DEXPair), f"Expected DEXPair, got {type(dex_pair)}"

    base_token_decimals = dex_pair.base_token_decimals

    # Synthetic non-EVM vaults (Hypercore HLP, Lighter pools) have no on-chain ERC-20
    # share token, so the data server emits share_token_decimals=null and
    # base_token_decimals arrives as None. The share token is purely an internal
    # accounting unit for these vaults (positions are valued via NAV/share price), so a
    # representational 18 decimals is safe. We default ONLY the base/share token of these
    # synthetic vaults here — never the quote/denomination token (defaulting 6-decimal
    # USDC to 18 scaled raw amounts by 10**12 and reverted on-chain CCTP transfers; see
    # trading-strategy #234) and never a real ERC-4626 vault, whose missing decimals
    # should still surface as an error.
    if (
        base_token_decimals is None
        and dex_pair.dex_type == ExchangeType.erc_4626_vault
        and dex_pair.chain_id in (ChainId.hypercore, ChainId.lighter)
    ):
        base_token_decimals = 18

    assert base_token_decimals is not None, f"Base token missing decimals: {dex_pair}"
    assert dex_pair.quote_token_decimals is not None, f"Quote token missing decimals: {dex_pair}"

    # For CCTP bridge pairs, base and quote may have the same symbol (USDC/USDC)
    # which confuses generate_address_columns. Use stored addresses from other_data.
    if dex_pair.other_data and dex_pair.other_data.get("bridge_protocol") == "cctp":
        base_addr = dex_pair.other_data.get("_base_address", dex_pair.base_token_address)
        quote_addr = dex_pair.other_data.get("_quote_address", dex_pair.quote_token_address)
        base_chain_id = dex_pair.other_data.get("_base_chain_id", dex_pair.chain_id.value)
        quote_chain_id = dex_pair.other_data.get("_quote_chain_id", dex_pair.chain_id.value)
        # Legacy fallback for older data without stored addresses
        if "_base_chain_id" not in dex_pair.other_data:
            destination_chain_id = dex_pair.other_data.get("destination_chain_id")
            if destination_chain_id is not None:
                base_chain_id = destination_chain_id
    else:
        base_addr = dex_pair.base_token_address
        quote_addr = dex_pair.quote_token_address
        base_chain_id = dex_pair.chain_id.value
        quote_chain_id = dex_pair.chain_id.value

    base = AssetIdentifier(
        chain_id=base_chain_id,
        address=base_addr,
        token_symbol=dex_pair.base_token_symbol,
        decimals=_normalise_token_decimals(base_token_decimals),
    )
    quote = AssetIdentifier(
        chain_id=quote_chain_id,
        address=quote_addr,
        token_symbol=dex_pair.quote_token_symbol,
        decimals=_normalise_token_decimals(dex_pair.quote_token_decimals),
    )

    if dex_pair.fee and isnan(dex_pair.fee):
        # Repair some broken data
        fee = None
    else:
        # Convert DEXPair.fee BPS to %
        # So, after this, fee can either be multiplier or None
        if dex_pair.fee is not None:
            # If BPS fee is set it must be more than 1 BPS.
            # Allow explicit fee = 0 in testing.
            # if pair.fee != 0:
            #     assert pair.fee > 1, f"DEXPair fee must be in BPS, got {pair.fee}"

            # can receive fee in bps or multiplier, but not raw form
            if dex_pair.fee >= 1:
                fee = dex_pair.fee / 10_000
            else:
                fee = dex_pair.fee

            # highest fee tier is currently 1% and lowest in 0.01%
            if fee != 0:
                assert 0.0001 <= fee <= 0.01, f"bug in converting fee to multiplier, make sure bps, got fee {fee}"
        else:
            fee = None

    if dex_pair.dex_type == ExchangeType.erc_4626_vault:
        # For vaults, exchange_name is set as the vault protocol name e.g. "morpho" or "hypercore"
        kind = TradingPairKind.vault
    elif dex_pair.dex_type in (ExchangeType.derive, ExchangeType.lighter):
        kind = TradingPairKind.exchange_account
    elif dex_pair.other_data and dex_pair.other_data.get("bridge_protocol") == "cctp":
        kind = TradingPairKind.cctp_bridge
    else:
        kind = TradingPairKind.spot_market_hold

    pair = TradingPairIdentifier(
        base=base,
        quote=quote,
        pool_address=dex_pair.address,
        internal_id=int(dex_pair.pair_id),
        info_url=dex_pair.get_trading_pair_page_url(),
        exchange_address=dex_pair.exchange_address,
        fee=fee,
        reverse_token_order=dex_pair.token0_symbol != dex_pair.base_token_symbol,
        exchange_name=dex_pair.exchange_name,
        kind=kind,
        internal_exchange_id=dex_pair.exchange_id,
        other_data=dex_pair.other_data or {},
    )

    # Need to be loaded with load_extra_metadata()
    if dex_pair.buy_tax and dex_pair.buy_tax < 900:
        # 900+ are error codes for built-in internal token tax measurer
        # that should be no longer used - don't bring over these error codes from DEXPair
        pair.base.other_data["buy_tax"] = dex_pair.buy_tax
        pair.base.other_data["sell_tax"] = dex_pair.sell_tax

    # Need to be loaded with load_extra_metadata().
    # see _reduce_other_data() for caveats.
    if dex_pair.other_data:
        # Because other_data is very heavy, we should only copy fields we really care.
        # Below are the whitelisted fields.

        pair.other_data = {}

        # Pass and parse TokenMetadata instance
        token_sniffer_data = None
        metadata = dex_pair.other_data.get("token_metadata")

        match metadata:
            case TokenMetadata():
                pair.other_data["token_metadata"] = metadata
                token_sniffer_data = metadata.token_sniffer_data
            case VaultMetadata():
                vault_protocol_slug = metadata.protocol_slug
                if not metadata.features and vault_protocol_slug == LEGACY_UNKNOWN_VAULT_PROTOCOL_SLUG:
                    # Older vault exports use this placeholder for featureless generic ERC-4626 vaults.
                    vault_protocol_slug = GENERIC_ERC4626_PROTOCOL_SLUG
                pair.other_data["token_metadata"] = metadata
                pair.other_data["vault_features"] = metadata.features
                pair.other_data["vault_protocol"] = vault_protocol_slug
                pair.other_data["vault_name"] = metadata.vault_name
                pair.other_data["vault_performance_fee"] = metadata.performance_fee
                pair.other_data["vault_management_fee"] = metadata.management_fee
                pair.other_data["vault_fee_internalised"] = get_vault_fee_internalised(metadata)
                pair.other_data["vault_lockup_days"] = metadata.lockup_days
                pair.other_data["vault_estimated_settlement"] = getattr(metadata, "estimated_settlement", None)
                # Deposit/redemption gating
                pair.other_data["deposit_closed_reason"] = metadata.deposit_closed_reason
                pair.other_data["redemption_closed_reason"] = metadata.redemption_closed_reason
                pair.other_data["deposit_next_open"] = metadata.deposit_next_open
                pair.other_data["redemption_next_open"] = metadata.redemption_next_open
                # Retain the producer's access metadata for universe diagnostics.
                pair.other_data["deposit_permission"] = metadata.deposit_permission
                # Risk and status
                pair.other_data["risk_level"] = metadata.risk_level
                pair.other_data["flags"] = metadata.flags
                pair.other_data["vault_display_flags"] = getattr(metadata, "vault_display_flags", None)
                # Informational metadata
                pair.other_data["tvl"] = metadata.tvl
                pair.other_data["tvl_peak"] = metadata.tvl_peak
                pair.other_data["age_years"] = metadata.age_years
                pair.other_data["volatility"] = metadata.volatility
                pair.other_data["sharpe"] = metadata.sharpe
                pair.other_data["max_drawdown"] = metadata.max_drawdown
                pair.other_data["link"] = metadata.link
                pair.other_data["fee_mode"] = metadata.fee_mode
                pair.other_data["last_share_price"] = metadata.last_share_price
            case None:
                pass
            case _:
                raise NotImplementedError(f"Unknown token metadata type {type(metadata)}")

        if token_sniffer_data is None:
            token_sniffer_data = dex_pair.other_data.get("token_sniffer_data")

        if token_sniffer_data:
            # TODO: Legacy, remove. Instead use TradingPairIdentifier.get_xxx() accessor functions.
            pair.other_data.update({
                "token_sniffer_data": {
                    "swap_simulation": token_sniffer_data.get("swap_simulation"),
                    "score": token_sniffer_data.get("score"),
                }
            })

        # Preserve exchange account fields (Derive, CCXT, etc.) and bridge fields.
        #
        # Hypercore vaults use pair.pool_address as the canonical vault address,
        # so we do not carry a duplicate address field in other_data.
        for key in ("exchange_protocol", "exchange_subaccount_id", "exchange_is_testnet",
                     "ccxt_account_id", "ccxt_exchange_id", "bridge_protocol",
                     "vault_protocol", "lighter_deployment", "lighter_account_role",
                     "lighter_master_account_index", "lighter_sub_account_id"):
            val = dex_pair.other_data.get(key)
            if val is not None and key not in pair.other_data:
                pair.other_data[key] = val

    # if dex_pair.dex_type == ExchangeType.erc_4626_vault:
    #    import ipdb ; ipdb.set_trace()

    # Resolve before caching so every consumer of this pair sees the same rules.
    enrich_vault_pair(pair)

    if cache is not None:
        cache[pair.internal_id] = pair

    return pair


def translate_credit_reserve(
    lending_reserve: LendingReserve,
    strategy_reserve: AssetIdentifier,
) -> TradingPairIdentifier:
    """Translate lending protocol reserve from client download to the trade executor.

    :param lending_reserve:
        Raw Token data from Trading Strategy Client

    :param reverse:
        The trading universe reserve asset
    """

    assert isinstance(lending_reserve, LendingReserve)
    internal_id = lending_reserve.reserve_id
    atoken = lending_reserve.get_atoken()

    assert isinstance(atoken, Token)
    assert isinstance(strategy_reserve, AssetIdentifier)

    lending_reserve_underlying = translate_token(lending_reserve.get_asset())

    # TODO: This is the hack fix when Polygon renamed
    # token symbol USDC -> USDC.e
    # In this case
    # Reserve asset: AssetIdentifier(chain_id=137, address='0x2791bca1f2de4661ed88a30c99a7a9449aa84174', token_symbol='USDC', decimals=6, internal_id=None, info_url=None, underlying=None, type=None, liquidation_threshold=None)
    # Underlying: AssetIdentifier(chain_id=137, address='0x2791bca1f2de4661ed88a30c99a7a9449aa84174', token_symbol='USDC.e', decimals=6, internal_id=None, info_url=None, underlying=None, type=<AssetType.token: 'token'>, liquidation_threshold=None)
    if lending_reserve.asset_symbol == "USDC.e":
        underlying = reserve_asset = lending_reserve_underlying
    else:
        underlying = strategy_reserve

    atoken = translate_token(atoken, underlying=underlying)

    return TradingPairIdentifier(
        atoken,
        underlying,
        pool_address=strategy_reserve.address,  # TODO: Now using reserve asset
        exchange_address=strategy_reserve.address,  # TODO: Now using reserve asset
        internal_id=internal_id,
        kind=TradingPairKind.credit_supply,
    )
