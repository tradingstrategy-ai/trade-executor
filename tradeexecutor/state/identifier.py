"""Asset and trading pair identifiers.

How executor internally knows how to connect trading pairs in data and in execution environment (on-chain).
"""
import datetime
import enum
from dataclasses import dataclass, field
from decimal import Decimal, localcontext
from typing import Optional, Literal, TypeAlias

import numpy as np
from web3 import Web3
from dataclasses_json import dataclass_json, config
from eth_typing import HexAddress

from eth_defi.compat import native_datetime_utc_fromtimestamp, native_datetime_utc_now
from eth_defi.erc_4626.core import ERC4626Feature, is_generic_erc4626_protocol_slug
from eth_defi.utils import is_good_multichain_address
from tradingstrategy.chain import ChainId
from tradingstrategy.lending import LendingProtocolType
from tradingstrategy.stablecoin import is_stablecoin_like
from tradingstrategy.token_metadata import TokenMetadata
from tradingstrategy.types import PrimaryKey
from tradingstrategy.exchange import ExchangeType

from tradeexecutor.utils.accuracy import sum_decimal, ensure_exact_zero, SUM_EPSILON
from tradingstrategy.vault import VaultMetadata, VaultProtocolRules
from tradeexecutor.state.types import JSONHexAddress, USDollarAmount, LeverageMultiplier, USDollarPrice, Percent

#: Asset unique id as a human-readable string.
#:
#: chain id - address tuple as string.
#:
#: Can be persisted.
#: Can be used in JSON serialisation.
#:
AssetFriendlyId: TypeAlias = str


class AssetType(enum.Enum):
    """What kind of asset is this.

    We mark special tokens that are dynamically created
    by lending protocols.
    """

    #: Normal ERC-20
    token = "token"

    #: ERC-20 aToken with dynamic balance()
    collateral = "collateral"

    #: ERC-20 vToken with dynamic balance()
    borrowed = "borrowed"


#: Ignore reason for pairs whose fee metadata is too incomplete to model
#: investor-net returns - see :py:meth:`TradingPairIdentifier.get_ignore_reason`
#: and :py:mod:`tradeexecutor.strategy.vault_fee_data`.
IGNORE_REASON_LACKS_FEE_DATA = "lacks_fee_data"


#: Ignore reason for vaults that require a depositor allow-list entry.
#:
#: The pair remains in the strategy universe so its history can be used for
#: diagnostics, but a strategy must not allocate capital to it.
IGNORE_REASON_REQUIRES_WHITELIST = "requires_whitelist"

#: Unsupported integrations are retained for diagnostics, excluded from investment.
IGNORE_REASON_UNSUPPORTED_PROTOCOL = "unsupported_protocol"


#: Ignore reason for a vault that the data pipeline classifies as blacklisted.
#:
#: The pair remains visible for diagnostics, but no strategy may allocate to it.
IGNORE_REASON_BLACKLISTED_VAULT = "blacklisted_vault"


#: Vault feature flags that mark a two-stage (request/claim) deposit and
#: redemption flow. Capital sent to such a vault is queued until the vault
#: operator or epoch settles the request - see
#: :py:meth:`TradingPairIdentifier.is_async_vault`.
ASYNC_VAULT_FEATURES = {
    ERC4626Feature.erc_7540_like,
    ERC4626Feature.lagoon_like,
    ERC4626Feature.ostium_like,
    ERC4626Feature.t3tris_like,
}


#: Vault feature flags whose redemption cash must not fund a same-cycle buy.
#:
#: D2, Atoma and Gains redemptions are bounded by epoch windows and Ember
#: redemptions require operator fulfilment. Their deposits remain synchronous, so they
#: intentionally do not belong to :py:data:`ASYNC_VAULT_FEATURES`.
#: Nova Markets inherits the Gains epoch manager; Accountable also deposits
#: synchronously but defers exit proceeds. Plutus Hedge is covered by its
#: additional ERC-7540 flag, while Dolomite's Plutus-only flags remain synchronous.
#: Upshift uses this same conservative funding rule even when its current lag
#: is zero; the deposit manager independently selects instant or queued execution.
DELAYED_VAULT_REDEMPTION_FEATURES = ASYNC_VAULT_FEATURES | {
    ERC4626Feature.d2_like,
    ERC4626Feature.atoma_like,
    ERC4626Feature.upshift_like,
    ERC4626Feature.gains_like,
    ERC4626Feature.nova_markets_like,
    ERC4626Feature.ember_like,
    ERC4626Feature.accountable_like,
}


#: Address prefix of synthetic Lighter public-pool identities on dataset chain 9998.
LIGHTER_POOL_ADDRESS_PREFIX = "lighter-pool-"


def normalise_custody_chain_id(chain_id: int) -> int:
    """Map a synthetic native-vault dataset chain to the EVM chain that holds its custody.

    Hypercore vaults (dataset chain 9999) are reached through the HyperEVM
    Safe on 999. Lighter public pools (dataset chain 9998) are reached
    through the Ethereum Safe on chain 1; their API signatures use Lighter's
    separate signing chain 304, which is never an RPC chain. Every other
    chain id is returned unchanged.

    Use this for deployment, signing and RPC selection. For CCTP funding use
    :py:meth:`TradingPairIdentifier.get_funding_chain_id`, which resolves native
    vault funding to its physical custody chain.

    :param chain_id:
        Dataset or EVM chain id.
    :return:
        EVM chain id holding the assets.
    """
    if chain_id == ChainId.hypercore.value:
        return ChainId.hyperliquid.value
    if chain_id == ChainId.lighter.value:
        return ChainId.ethereum.value
    return chain_id


def _normalise_erc_4626_features(features) -> set[ERC4626Feature] | None:
    """Normalise persisted vault feature metadata to enum values."""
    if features is None:
        return None

    if isinstance(features, (str, ERC4626Feature)):
        features = [features]

    return {
        feature if isinstance(feature, ERC4626Feature) else ERC4626Feature(feature)
        for feature in features
    }


@dataclass_json
@dataclass
class AssetIdentifier:
    """Identify a blockchain asset for trade execution.

    This is pass-by-copy (as opposite to pass-by-reference) asset identifier
    we use across the persistent state. Because we copy a lot of information
    about asset, not just its id, this makes data reads and diagnosing problems
    simpler.

    As internal token_ids and pair_ids may be unstable, trading pairs and tokens are explicitly
    referred by their smart contract addresses when a strategy decision moves to the execution.
    We duplicate data here to make sure we have a persistent record that helps to diagnose the issues.

    Setting custom data:

    - Both :py:class:`AssetIdentifier` and :py:class:`TradingPairIdentifier` offer :py:attr:`AssetIdentifier.other_data` allowing you to set custom attributes.

    - Most useful of them is to categorise tokens with different tags, see :py:meth:`get_tags` and :py:meth:`set_tags`.

    - You must set these attributes in `create_trading_universe` function.

    - For more usage examples see `test_custom_labels`.

    A custom asset tagging example:

    .. code-block:: python

        def create_trading_universe(
            ts: datetime.datetime,
            client: Client,
            execution_context: ExecutionContext,
            universe_options: UniverseOptions,
        ) -> TradingStrategyUniverse:

            assert universe_options.start_at

            pairs = [
                (ChainId.polygon, "uniswap-v3", "WETH", "USDC", 0.0005)
            ]

            dataset = load_partial_data(
                client,
                execution_context=unit_test_execution_context,
                time_bucket=TimeBucket.d1,
                pairs=pairs,
                universe_options=default_universe_options,
                start_at=universe_options.start_at,
                end_at=universe_options.end_at,
            )

            strategy_universe = TradingStrategyUniverse.create_single_pair_universe(dataset)

            # IMPORTANT
            # Warm up must be called before any tags are set
            strategy_universe.warm_up_data()

            # Set custom labels on the token WETH on the trading pair
            weth_usdc = strategy_universe.get_pair_by_human_description(pairs[0])
            weth_usdc.base.set_tags({"L1", "EVM", "bluechip"})

            assert strategy_universe.data_universe.pairs.pair_map is not None, "Cache data structure missing?"

            weth_usdc = strategy_universe.get_pair_by_human_description(pairs[0])
            assert len(weth_usdc.base.get_tags()) > 0

            return strategy_universe

    Then how to read tag data and use it in trade decision making:

    .. code-block:: python

        def decide_trades(input: StrategyInput) -> list[TradeExecution]:
            # Show how to read pair and asset labels in decide_trade()
            for pair in input.strategy_universe.iterate_pairs():
                if "L1" in pair.get_tags():
                    # Do some trading logic for L1 tokens only
                    pass

            return []


    """

    #: See https://chainlist.org/
    chain_id: int

    #: Smart contract address of the asset.
    #: Always lowercase.
    address: JSONHexAddress

    #: The ticker symbol of this token.
    token_symbol: str

    #: How many tokens this decimals.
    #: Must be always set and non-negative.
    decimals: int

    #: How this asset is referred in the internal database
    internal_id: Optional[PrimaryKey] = None

    #: Info page URL for this asset
    info_url: Optional[str] = None

    #: The underlying asset for aTokens, vTokens and such
    underlying: Optional["AssetIdentifier"] = None

    #: What kind of asset is this
    #:
    #: Legacy data will default to ``None``.
    #:
    type: Optional[AssetType] = None

    #: Aave liquidation threhold for this asset
    #:
    #: Set on aTokens that are used as collateral.
    #:
    liquidation_threshold: float | None = None

    #: User storeable properties.
    #:
    #: You can add any of your own metadata on the assets here.
    #:
    #: Be wary of the life cycle of the instances. The life time of the class instances
    #: tied to the trading universe that is recreated for every strategy cycle.
    #:
    #: See also :py:meth:`get_tags`.
    #:
    other_data: Optional[dict] = field(default_factory=dict)

    def __str__(self):
        if self.underlying:
            return f"<{self.token_symbol} ({self.underlying.token_symbol}) at {self.address}>"
        else:
            return f"<{self.token_symbol} at {self.address}>"

    def __hash__(self):
        assert self.chain_id is not None, "chain_id needs to be set to be hashable"
        assert self.address, "address needs to be set to be hashable"
        return hash((self.chain_id, self.address))

    def __eq__(self, other):
        assert isinstance(other, TradingPairIdentifier), f"Got {other}"
        return self.chain_id == other.chain_id and self.address == other.address

    def __post_init__(self):
        """Validate asset description initialisation."""
        assert type(self.address) == str, f"Got address {self.address} as {type(self.address)}"
        # Accept EVM 0x addresses plus synthetic non-EVM vault ids (Lighter
        # ``lighter-pool-``, GRVT ``vlt:``, Hibachi ``hibachi-vault-``), whose
        # share tokens have no on-chain ERC-20 address.
        assert is_good_multichain_address(self.address), f"Bad asset address: {self.address}"
        self.address= self.address.lower()
        assert type(self.chain_id) == int
        # Pair data can carry NumPy integer scalars, or floats such as 6.0 for
        # USDC when an integer column has missing values. Restore exact integer
        # counts here so every construction path is covered, and still reject
        # fractional counts that corrupt raw amounts. NumPy durations subclass
        # np.integer, so exclude them explicitly.
        if isinstance(self.decimals, np.integer) and not isinstance(self.decimals, np.timedelta64):
            self.decimals = int(self.decimals)
        elif isinstance(self.decimals, (float, np.floating)) and self.decimals.is_integer():
            self.decimals = int(self.decimals)
        assert type(self.decimals) == int, f"Bad decimals {type(self.decimals)}: {self.decimals}"
        assert self.decimals >= 0

        if self.type:
            assert isinstance(self.type, AssetType), f"Got {self.type.__class__}: {self.type}"

    def get_identifier(self) -> AssetFriendlyId:
        """Assets are identified by their smart contract address.

        JSON/Human friendly format to give hash keys to assets,
        in the format chain id-address.

        :return:
            JSON friendly hask key
        """
        return f"{self.chain_id}-{self.address.lower()}"

    @property
    def checksum_address(self) -> HexAddress:
        """Ethereum madness."""
        return Web3.to_checksum_address(self.address)

    def __eq__(self, other: "AssetIdentifier") -> bool:
        """Assets are considered be identical if they share the same smart contract address."""
        assert isinstance(other, AssetIdentifier), f"Compared to wrong class: {other} {other.__class__}"
        return self.address.lower() == other.address.lower()

    def convert_to_raw_amount(self, amount: Decimal) -> int:
        """Convert a token amount to integer units without losing balance digits.

        Temporarily increase Decimal precision to fit the input before scaling
        by the token's decimal places. Otherwise a large share balance can round
        up and produce a withdrawal request for more shares than the owner holds.
        Fractions smaller than one token unit are truncated towards zero; the
        caller's Decimal precision is unchanged.

        :param amount: Token amount expressed as an exact Decimal.
        :return: Amount in the token's smallest integer units.
        """
        assert isinstance(amount, Decimal), "Input only exact numbers for the conversion, not fuzzy ones like floats"
        assert self.decimals is not None, f"Cannot perform human to raw token amount conversion, because no decimals given: {self}"
        with localcontext() as context:
            context.prec = max(context.prec, len(amount.as_tuple().digits))
            return int(amount * Decimal(10**self.decimals))

    def convert_to_decimal(self, raw_amount: int) -> Decimal:
        """Convert integer token units while preserving large balances exactly.

        Use enough local Decimal precision for every input digit so converting
        the result back to integer units recovers the original balance. The
        caller's Decimal precision is unchanged.

        :param raw_amount: Balance in the token's smallest integer units.
        :return: Token amount scaled by this asset's decimal places.
        """
        assert self.decimals is not None, f"Cannot perform human to raw token amount conversion, because no decimals given: {self}"
        with localcontext() as context:
            context.prec = max(context.prec, len(str(abs(raw_amount))))
            return Decimal(raw_amount) / Decimal(10**self.decimals)

    def is_stablecoin(self) -> bool:
        """Do we think this asset reprents a stablecoin"""
        return is_stablecoin_like(self.token_symbol)

    def is_interest_accruing(self) -> bool:
        """Will this token gain on-chain interest thru rebase"""

        # TODO: this condition may change in the future when new asset types are introduced
        return self.underlying is not None

    def is_credit(self) -> bool:
        """Is this a credit asset that accrue interest for us"""
        return self.underlying and self.token_symbol.startswith("a")  # TODO: Hardcoded Aave v3

    def is_debt(self) -> bool:
        """Is this a credit asset that accrue interest for us"""
        assert self.underlying
        return self.token_symbol.startswith("v")  # TODO: Hardcoded Aave v3

    def get_pricing_asset(self) -> "AssetIdentifier":
        """Get the asset that delivers price for this asset.

        :return:

            If this asset is a derivative of another,
            then get the underlying, otherwise return self.
        """
        return self.underlying if self.underlying else self

    def get_tags(self) -> set[str]:
        """Return list of tags associated with this asset.

        - Used in basket construction strategies

        - Cen be source from CoinGecko, CoinMarketCap or hand labelled

        - Is Python :py:class:`set`

        - See also :py:meth:`TradingPairIdentifier.get_tags`

        - See also :py:meth:`set_tags`

        To set tags:

            asset.other_data["tags"] = {"L1", "memecoin"}

        :return:
            For WETH return e.g. [`L1`, `bluechip`]
        """
        return self.other_data.get("tags", set())

    def set_tags(self, tags: set[str]):
        """Set tags for this asset.

        - See also :py:meth:`get_tags`

        - See also :py:meth:`other_data`

        - Must be called in `create_trading_universe`

        - Be wary of `AssetIdentifier` life time as it is passed by value, not be reference,
          so you cannot update instance data after it has been copied to open positions, etc.

        - `translate_trading_pair()` is the critical method for understanding and managing identifier life times
        """
        assert type(tags) == set
        self.other_data["tags"] = tags

    def get_buy_tax(self) -> Percent | None:
        """Expose supported vault entry charges through the existing pricing tax path.

        Explicit base-token tax takes precedence, including a configured zero.
        Otherwise use a supported entry fee from this pair's rules; keeping it
        on the pair avoids changing other routes that share the same base asset.
        ``None`` means no supported rate was found, not proof of free entry.
        """
        return self.other_data.get("buy_tax")

    def get_sell_tax(self) -> Percent | None:
        """Expose one exit charge so pricing does not add token tax and vault fees twice.

        Prefer explicit base-token tax, otherwise use the supported redemption
        fee from this pair's rules. ``None`` does not establish a zero fee;
        strategies requiring complete costs must validate metadata at construction.
        """
        return self.other_data.get("sell_tax")


class TradingPairKind(enum.Enum):
    """What kind of trading position this is.

    - Spot markets are base:quote token pairs

    - Credit supplies are aToken:token pairs
    """

    #: Bought tokens from DEX
    #:
    spot_market_hold = "spot_market_hold"

    #: Bought rebalancing tokens from DEX
    #:
    #: E.g. buy stETH or aUSD directly through DEX,
    #: instead of thru vault/reserves deposit.
    #:
    spot_market_hold_rebalancing_token = "spot_market_rebalancing token"

    #: Supplying credit to Aave reserves/gaining interest
    #:
    credit_supply = "credit_supply"

    #: Leveraged long constructd using lending protocols
    #:
    lending_protocol_long = "lending_protocol_long"

    #: Leveraged short constructd using lending protocols
    #:
    lending_protocol_short = "lending_protocol_short"

    #: ERC-4626 vault or similar
    vault = "vault"

    #: Cash.
    #:
    #: Not a real trading pair, but expresses cash place holder in weighting calculations.
    cash = "cash"

    #: Freqtrade bot managed position.
    #:
    #: Capital allocated to an external Freqtrade bot instance.
    freqtrade = "freqtrade"

    #: Exchange account position on external perp DEX.
    #:
    #: Capital allocated to an external trading account (Derive, Hyperliquid, etc.)
    #: The position value is the total account value in USD from the exchange API.
    exchange_account = "exchange_account"

    #: CCTP bridge position for cross-chain USDC transfers.
    #:
    #: Represents reserve assets (USDC) bridged to a satellite chain via Circle's CCTP V2.
    #: Base token is USDC on the destination chain, quote token is USDC on the source chain.
    #: Fee is always zero. Trades are called "bridge in" and "bridge out".
    cctp_bridge = "cctp_bridge"

    def is_interest_accruing(self) -> bool:
        """Do base or quote or both gain interest during when the position is open."""
        return self in (TradingPairKind.lending_protocol_short, TradingPairKind.lending_protocol_long, TradingPairKind.credit_supply)

    def is_credit_based(self) -> bool:
        return self.is_interest_accruing()

    def is_credit_supply(self) -> bool:
        """This trading pair is for gaining interest."""
        return self == TradingPairKind.credit_supply

    def is_shorting(self) -> bool:
        """This trading pair is for shorting."""
        return self == TradingPairKind.lending_protocol_short

    def is_longing(self) -> bool:
        """This trading pair is for shorting."""
        return self == TradingPairKind.lending_protocol_long

    def is_leverage(self) -> bool:
        """This is a leverage trade on a lending protocol."""
        return self.is_shorting() or self.is_longing()

    def is_spot(self) -> bool:
        """This is a spot market pair."""
        return self == TradingPairKind.spot_market_hold or self == TradingPairKind.spot_market_hold_rebalancing_token

    def is_vault(self):
        return self == TradingPairKind.vault

    def is_cash(self):
        return self == TradingPairKind.cash

    def is_freqtrade(self):
        """This is a Freqtrade managed position."""
        return self == TradingPairKind.freqtrade

    def is_exchange_account(self):
        """This is an exchange account position (Derive, Hyperliquid, etc.)."""
        return self == TradingPairKind.exchange_account

    def is_cctp_bridge(self):
        """This is a CCTP bridge position for cross-chain USDC transfers."""
        return self == TradingPairKind.cctp_bridge


_TRANSIENT_OTHER_DATA_KEYS = {
    # Coingecko + TokenSniffer data combined
    "token_metadata",
    # Externally loaded Token Risk data
    "token_risk_data",
    # Unserialisable because uses raw Python objects
    "lagoon_compat_check_data",
}

def _reduce_other_data(val):
    """See translate_trading_pair() on how TradingPairIdentifier.other_data is populated"""
    if isinstance(val, dict):
        # Remove remote data from the dict
        for key in _TRANSIENT_OTHER_DATA_KEYS:
            if key in val:
                del val[key]
    return val


@dataclass_json
@dataclass(slots=True)
class TradingPairIdentifier:
    """Uniquely identify one trading pair across all tradeable blockchain assets.

    This is pass-by-copy (as opposite to pass-by-reference) trading pair identifier
    we use across the persistent state. Because we copy a lot of information
    about asset, not just its id, this makes data reads and diagnosing problems
    simpler.

    - Tokens are converted from machine readable token0 - token1 pair
      to more human-friendly base and quote token pair.
      See :ref:`conversion <trading pair>`.

    - This class is a data class that is a copy-by-value in the persistent state:
      We copy both machine-readable information (smart contract addresses)
      and human readable information (symbols), as both are important
      to store for the persistent use - we do not expect to be able to lookup
      the information again with smart contract addresses in the future,
      as API access is expensive and blockchains may permanently be abandon.


    - This class is preferred to be used as immutable, but
      sometimes it is handy to manually override :py:attr`fee`
      for different backtesting scenarios

    - This identifier is also used for :term:`lending protocols <lending protocol>`.
      In this case :py:attr:`base` is aToken like aUSDC. and :py:attr:`quote`
      is USDC.
    """

    #: Base token in this trading pair
    #:
    #: E.g. `WETH`.
    #:
    #: In leveraged positions this is borrowed asset with :py:attr:`AssetIdentifier.underlying` set.
    #:
    #:
    base: AssetIdentifier

    #: Quote token in this trading pair
    #:
    #: E.g. `USDC`
    #:
    #: In leveraged positions and credit supply positions, this is borrowed asset with :py:attr:`AssetIdentifier.underlying` set.
    #:
    quote: AssetIdentifier

    #: Smart contract address of the pool contract.
    #:
    #: - Uniswap v2 pair contract address
    #:
    #: - Uniswap v3 pool contract address
    #:
    #: Set to asset address for Aave pools.
    #:
    pool_address: str

    #: Exchange address.
    #: Identifies a decentralised exchange.
    #: Uniswap v2 likes are identified by their factor address.
    #:
    #: Legacy state files may have this as ``null``.
    #: Keep this optional only for state deserialisation compatibility; live runtime code should still populate
    #: a real exchange address because routing, reverse-universe lookups, and exchange matching assume a string.
    exchange_address: str | None

    #: How this asset is referred in the internal database
    #:
    #: Internal ids are not stable over the long duration.
    #: Internal ids are not also stable across different oracles.
    #: Always use `(chain_id, pool_address)` pair for persistent lookups.
    #:
    #: For synthetic pairs, like leveraged pairs on lending protocols,
    #: the internal id is the same as the underlying spot pair id.
    #: TODO: Confirm this, or missing?
    #:
    internal_id: Optional[PrimaryKey] = None

    #: What is the internal exchange id of this trading pair.
    internal_exchange_id: Optional[PrimaryKey] = None

    #: Info page URL for this trading pair e.g. with the price charts
    info_url: Optional[str] = None

    #: Trading fee for this pair.
    #:
    #: Liquidity provider fee expressed as the percent of the trade.
    #:
    #: E.g. `0.0030` for 0.30% fee.
    #:
    #: Should be filled for all Uniswap v2 and Uniswap v3 pairs.
    #: If the smaller Uni v2 forks do not have good data, 0.0030% is assumed.
    #:
    fee: Optional[float] = None

    #: The underlying token0/token1 for Uniswap pair is flipped compared to base token/quote token.
    #:
    #: Use :py:meth:`has_reverse_token_order` to access - might not be set.
    #: This is set when :py:class:`TradingPairIdentifier` is constructed.
    #:
    reverse_token_order: Optional[bool] = None

    #: What kind of position this is
    #:
    kind: TradingPairKind = TradingPairKind.spot_market_hold

    #: Underlying spot trading pair
    #: 
    #: This is used e.g. by alpha models to track the underlying pairs
    #: when doing leveraged positions.
    #:
    underlying_spot_pair: Optional["TradingPairIdentifier"] = None

    #: Exchange name where this pair trades on.
    #:
    #: May or may not be filled.
    #:
    exchange_name: Optional[str] = None

    #: User storeable properties.
    #:
    #: You can add any of your own metadata on the assets here.
    #:
    #: Be wary of the life cycle of the instances. The life time of the class instances
    #: tied to the trading universe that is recreated for every strategy cycle.
    #:
    #: .. warning::
    #:
    #:     Heavy external metadata is removed when serialising to keep State small.
    #:     Plain execution metadata, including resolved vault rules, is retained.
    #:
    other_data: Optional[dict] = field(default_factory=dict, metadata=config(encoder=_reduce_other_data))

    def __post_init__(self):
        # CCTP bridge pairs are cross-chain by design (base on destination, quote on source)
        if self.kind != TradingPairKind.cctp_bridge:
            assert self.base.chain_id == self.quote.chain_id, "Cross-chain trading pairs are not possible"

        # float/int zero fix
        # TODO: Can be carefully removed later
        if self.fee == 0:
            self.fee = 0.0

        assert (type(self.fee) in {float, type(None)}) or (self.fee == 0)

        if self.reverse_token_order is None:
            # TODO: Make this lazy property
            self.reverse_token_order = int(self.base.address, 16) > int(self.quote.address, 16)

        if self.internal_id:
            assert isinstance(self.internal_id, int), f"Expected int, got {self.internal_id} of type {type(self.internal_id)}: {self.internal_id}"

    def __repr__(self):
        fee = self.fee or 0
        type_name = self.kind.name if self.kind else "spot"
        exchange_name = self.exchange_name or self.exchange_address or "<unknown exchange>"

        if self.is_vault():
            return f"<Pair for vault {self.get_vault_name()} on {self.get_vault_protocol()},  {self.base.token_symbol}-{self.quote.token_symbol} {exchange_name}, id #{self.internal_id}>"
        elif self.chain_id not in (ChainId.unknown, ChainId.centralised_exchange):
            # DEX pair
            return f"<Pair {self.base.token_symbol}-{self.quote.token_symbol} {type_name} at {self.pool_address} ({fee * 100:.4f}% fee) on exchange {exchange_name}>"
        else:
            # Backtesting with CEX data
            return f"<Pair {self.base.token_symbol}-{self.quote.token_symbol} {type_name} at {exchange_name}>"

    def get_vault_protocol_rules(self) -> VaultProtocolRules | None:
        """Keep fee and timing decisions available after a pair is restored from State.

        Translation enriches ``VaultMetadata`` from its published fees/features.
        The accessor uses its typed rules when available, then falls back to
        ``other_data["vault_protocol_rules"]`` after State JSON strips full metadata.
        That snapshot uses plain values and needs no dedicated pair schema field.
        Older/manual pairs without loaded rules return ``None``.
        """
        metadata = self.get_vault_metadata() if self.other_data else None
        rules = getattr(metadata, "vault_protocol_rules", None)
        if rules is not None:
            return rules
        rules = (self.other_data or {}).get("vault_protocol_rules")
        return VaultProtocolRules(**rules) if rules is not None else None

    def __hash__(self):
        """Trading pair hash is hash(base, quote, fee).

        This might not hold true for all upcoming markets.
        """
        return hash((self.base.address, self.quote.address, self.fee))

    def __eq__(self, other: "TradingPairIdentifier | None"):
        # TODO: Include exchange slug in comparison
        if other is None:
            return False

        assert isinstance(other, TradingPairIdentifier), f"TradingPairIdentifier comparison failed, the other object is: {type(other)}"
        return self.base == other.base and self.quote == other.quote and self.fee == other.fee

    @property
    def chain_id(self) -> int:
        """Return raw chain id.

        Get one from the base token, because both tokens are on the same chain.

        For CCTP bridge pairs, returns the destination chain (base token chain),
        since that is where the bridged position's value resides.

        See also :py:class:`tradingstrategy.chain.ChainId`
        """
        return self.base.chain_id

    def get_source_chain_id(self) -> int:
        """Return the source chain id for cross-chain pairs.

        For CCTP bridge pairs, this is the chain where USDC is burned (quote token chain).
        For same-chain pairs, same as chain_id.
        """
        return self.quote.chain_id

    def get_destination_chain_id(self) -> int:
        """Return the destination chain id for cross-chain pairs.

        For CCTP bridge pairs, this is the chain where USDC is minted (base token chain).
        For same-chain pairs, same as chain_id.
        """
        return self.base.chain_id

    def get_identifier(self) -> str:
        """We use the smart contract pool address to uniquely identify trading positions.

        Ethereum address is lowercased, not checksummed.
        """
        return self.pool_address.lower()

    def get_ticker(self) -> str:
        """Return base token symbol - quote token symbol human readable ticket.

        Example: ``WETH-USDC``, ``

        For CCTP bridge pairs, returns e.g. "USDC (CCTP bridged to Base)".

        See also :py:meth:`get_human_description`.
        """
        if self.kind == TradingPairKind.cctp_bridge:
            return self.get_cctp_bridge_label()
        return f"{self.base.token_symbol}-{self.quote.token_symbol}"

    def get_human_description_for_code(self) -> str:
        """Get reverse of get_pair_byhuman_description() function.

        - Handle mainnet fork issues

        :return:
            E.g "(ChainId.polygon, "quickswap", "WETH", "USDC", 0.0030)

        """
        chain_id = ChainId(self.chain_id)
        assert chain_id != ChainId.anvil, f"Cannot use with anvil: {self}"
        return f"(ChainId.{chain_id.name}, {self.base.token_symbol}, {self.quote.token_symbol}, {self.fee})"

    def get_easy_label(self) -> str:
        """Get the short name used in charting for this pair.

        - Base token symbol if spot
        - Vault name if vault
        - Bridge label if CCTP bridge
        """
        if self.is_vault():
            return self.get_vault_name()
        if self.is_cctp_bridge():
            return self.get_cctp_bridge_label()
        return self.base.token_symbol

    get_chart_label = get_easy_label

    def get_lending_protocol(self) -> LendingProtocolType | None:
        """Is this pair on a particular lending protocol."""
        if self.kind in (TradingPairKind.lending_protocol_short, TradingPairKind.lending_protocol_long):
            return LendingProtocolType.aave_v3
        return None

    def get_human_description(self, describe_type=False) -> str:
        """Get short ticker human description for this pair.

        :param describe_type:
            Handle spot, short and such pairs.

        See :py:meth:`get_ticker`.
        """

        if describe_type:
            underlying = self.underlying_spot_pair or self
            if self.is_short():
                return f"{underlying.get_ticker()} short"
            elif self.is_spot():
                return f"{self.get_ticker()} spot"
            elif self.is_credit_supply():
                return f"{underlying.get_ticker()} credit"
            elif self.is_vault():
                return self.get_vault_name()
            elif self.is_cctp_bridge():
                return self.get_cctp_bridge_label()

        return self.get_ticker()

    def get_diagnostics_info(self, extended=False) -> dict:
        """Return data for debugginb about this pair.

        - Used for table formatting

        .. warning ::

            When TradingPairIdentifier is serialised, other_data is dicarded.

        :return:
            Human readable dict of various data points
        """

        metadata = self.get_token_metadata()

        data = {
            "internal_id": self.internal_id,
            "kind": self.kind.value,
            "chain": self.chain_id,
            "exchange": self.exchange_name,
            "address": self.pool_address,
            "base": self.base.token_symbol,
            "base_decimals": self.base.decimals,
            "base_address": self.base.address,
            "quote": self.quote.token_symbol,
            "quote_address": self.quote.address,
            "fee": self.fee,
            "buy_tax": self.get_buy_tax(),
            "sell_tax": self.get_sell_tax(),
            "risk_score": self.get_risk_score(),
            "vault_features": self.get_vault_features(),
        }

        if extended:
            data["coingecko_categories"] = self.get_coingecko_categories()

            if metadata:
                data["metadata_cached_on_disk"] = metadata.cached
                data["metadata_queried_at"] = metadata.queried_at

                tokensniffer_data = metadata.token_sniffer_data
                if tokensniffer_data:
                    data["tokensniffer_fetched_at"] = tokensniffer_data["data_fetched_at"]
                    data["tokensniffer_refreshed_at"] = native_datetime_utc_fromtimestamp(int(tokensniffer_data["refreshed_at"] / 1000))
                    data["tokensniffer_token_created_at"] = tokensniffer_data["created_at"]
                    data["tokensniffer_token_flagged_at"] = tokensniffer_data["flagged_at"]

                coingecko_data = metadata.coingecko_data
                if coingecko_data:
                    data["coingecko_queried_at"] = coingecko_data["queried_at"]
                    data["coingecko_last_updated"] = coingecko_data["last_updated"]
                    data["coingecko_id"] = coingecko_data["id"]
                    data["coingecko_symbol"] = coingecko_data["symbol"]
                    data["coingecko_slug"] = coingecko_data["web_slug"]
                    data["coingecko_public_notice"] = coingecko_data["public_notice"]

        data = {k: str(v) for k, v in data.items()}

        return data

    def get_token_metadata(self) -> TokenMetadata | None:
        """Get full metadata for the base token.

        Not serialised.
        """
        return self.other_data.get("token_metadata")

    def get_minimal_tokesniffer_data(self) -> dict | None:
        """Always serialised if avail.

        See translate_trading_pair().
        """
        data = self.other_data.get("token_sniffer_data")
        if data:
            return data
        return None

    def get_token_risk_data(self) -> dict | None:
        """From Token Risk API by Hexen"""
        data = self.other_data.get("token_risk_data")
        if data:
            return data
        return None

    def get_lagoon_compat_check_data(self) -> "eth_defi.lagoon.lagoon_compatibility.LagoonTokenCompatibilityData | None":
        """Get Lagoon compatibility check data.

        - Internally generated by :py:func:`eth_defi.lagoon.lagoon_compatibility.check_lagoon_compatibility_with_database`
        """
        return self.other_data.get("lagoon_compat_check_data")

    def get_tokensniffer_data(self) -> dict | None:
        """From TokenSniffer APY by Solidly"""
        meta = self.get_token_metadata()
        if meta:
            return meta.token_sniffer_data
        return None

    def get_coingecko_categories(self) -> set | None:
        meta = self.get_token_metadata()
        if meta:
            return meta.get_coingecko_categories()
        return None

    def get_risk_score(self) -> int | None:
        """Refers to TokenSniffe risk score."""
        tokensniffer_data = self.get_minimal_tokesniffer_data()
        if tokensniffer_data:
            return tokensniffer_data["score"]
        return None

    def get_token_risk_score(self) -> int | None:
        """Refers to Token Risk API score."""
        data = self.get_token_risk_data()
        if data:
            return data["score"]
        return None

    def get_token_risk_flags(self) -> set[str] | None:
        """Get all flags set by Token Risk API."""
        data = self.get_token_risk_data()
        if not data:
            return None
        flags = set()
        for flag in data["results"]:
            if flag["value"] in ("true", True):
                flags.add(flag["key"])
        return flags

    def get_vault_features(self) -> set[ERC4626Feature] | None:
        """Get list of vault feature flags if the pair is a vault.

        Needed for ERC-4626 compatibility.
        """
        other_data = self.other_data or {}
        if "vault_features" in other_data:
            feats = other_data["vault_features"]
        else:
            feats = None

        if feats is None:
            metadata = other_data.get("token_metadata")
            if isinstance(metadata, dict):
                feats = metadata.get("features")
            else:
                feats = getattr(metadata, "features", None)

        return _normalise_erc_4626_features(feats)

    def is_async_vault(self) -> bool:
        """Does this vault's classification require a queued deposit?

        ERC-7540 (Lagoon), T3tris and Ostium-style vaults queue deposit and redemption
        requests for a later claim instead of settling in the same transaction.
        Capital committed to such a request is unavailable until the vault
        operator (or epoch) settles the queue.

        Accountable and Plutus deposits stay synchronous even when withdrawal
        interfaces carry ERC-7540 flags. Use :py:meth:`has_delayed_vault_redemption`
        when deciding whether exit proceeds can fund trades. Live calls follow
        the deposit manager's capabilities rather than this planning category.

        :return:
            True if the pair is a vault whose feature flags mark a
            deposit request/claim queue. With known-empty features, any slug
            other than an explicit generic ERC-4626 marker (including a missing
            slug) retains the queued fallback. Missing features return false.
        """
        if not self.is_vault():
            return False
        features = self.get_vault_features()
        if features is None:
            return False
        if ERC4626Feature.d2_like in features:
            from tradeexecutor.strategy.vault_protocol.d2 import has_synchronous_settlement

            if has_synchronous_settlement(self):
                return False
        if not features:
            return not is_generic_erc4626_protocol_slug(self.get_vault_protocol())
        # These managers mint shares immediately even when their withdrawal
        # interface carries ERC-7540 metadata. Plutus Dolomite is synchronous
        # in both directions; Hedge additionally carries erc_7540_like.
        if features & {ERC4626Feature.accountable_like, ERC4626Feature.plutus_like}:
            return False
        return bool(features & ASYNC_VAULT_FEATURES)

    def has_delayed_vault_redemption(self) -> bool:
        """Does this vault's redemption cash settle after the decision cycle?

        Unlike :py:meth:`is_async_vault`, this also covers protocols with
        synchronous deposits but delayed or window-gated redemptions. It is
        used for allocation cash accounting, not to choose the live protocol
        adapter.

        This also selects delayed backtest execution and affects satellite
        bridging. It is not a live claimability check or a per-vault timing
        model. Backtests use existing delay estimates and overrides.
        """
        if not self.is_vault():
            return False
        features = self.get_vault_features()
        if features is None:
            return False
        if ERC4626Feature.d2_like in features:
            from tradeexecutor.strategy.vault_protocol.d2 import has_synchronous_settlement

            if has_synchronous_settlement(self):
                return False
        if not features:
            return not is_generic_erc4626_protocol_slug(self.get_vault_protocol())
        return bool(features & DELAYED_VAULT_REDEMPTION_FEATURES)

    def get_vault_estimated_settlement(self) -> datetime.timedelta | None:
        """Get the non-binding vault settlement estimate used by backtests.

        The public metadata serialises this as seconds. Accept a timedelta as
        well to keep manually constructed test and strategy universes useful.

        A pair-level ``vault_estimated_settlement`` takes precedence over the
        attached metadata. Non-positive values do not imply instant settlement;
        the simulator falls back to its protocol/default delay. An explicit
        executor delay override is required to model a zero delay.

        :return:
            Positive duration, or ``None`` for a non-vault, missing estimate or
            unsupported/non-positive value.
        """
        if not self.is_vault():
            return None

        raw_value = self.other_data.get("vault_estimated_settlement")
        if raw_value is None:
            metadata = self.get_vault_metadata()
            raw_value = getattr(metadata, "estimated_settlement", None)

        if isinstance(raw_value, datetime.timedelta):
            return raw_value if raw_value > datetime.timedelta(0) else None
        if isinstance(raw_value, (int, float)) and raw_value > 0:
            return datetime.timedelta(seconds=raw_value)
        return None

    def get_ignore_reason(self) -> str | None:
        """Why this pair is retained in the universe, but cannot be traded or backtested.

        - Ignored pairs are kept in the trading universe for their price data
          (benchmarks, diagnostics, incomplete metadata),
          but the strategy must not enter new positions in them

        - :py:meth:`AlphaModel.set_signal` forces the signal of an ignored pair to zero,
          so no new position is entered, while any existing position can still be exited

        - Known values: :py:data:`IGNORE_REASON_LACKS_FEE_DATA`,
          :py:data:`IGNORE_REASON_REQUIRES_WHITELIST`,
          :py:data:`IGNORE_REASON_UNSUPPORTED_PROTOCOL`,
          :py:data:`IGNORE_REASON_BLACKLISTED_VAULT`

        - See :py:meth:`set_ignore_reason`

        :return:
            Machine-readable reason string, or ``None`` if the pair is tradeable.
        """
        other_data = self.other_data or {}
        return other_data.get("ignore_reason")

    def set_ignore_reason(self, reason: str) -> None:
        """Flag this pair as retained in the universe, but not tradeable.

        - The flag lives in :py:attr:`other_data` and is not serialised with the state

        - Set the flag when constructing the trading universe,
          on pair instances cached by :py:attr:`tradeexecutor.strategy.trading_strategy_universe.TradingStrategyUniverse.pair_cache`

        - See :py:meth:`get_ignore_reason`

        :param reason:
            Machine-readable snake_case reason, e.g. :py:data:`IGNORE_REASON_LACKS_FEE_DATA`.
        """
        assert type(reason) == str and reason, f"Got bad ignore reason: {reason}"
        if self.other_data is None:
            self.other_data = {}
        self.other_data["ignore_reason"] = reason

    def get_vault_protocol(self) -> str | None:
        """Get the vault protocol name.

        - Lowercased, slug
        """
        return self.other_data.get("vault_protocol")

    def get_vault_name(self) -> str | None:
        """Get the vault name,

        - Human readable
        """
        return self.other_data.get("vault_name")

    def get_performance_fee(self) -> Percent | None:
        """Get the vault performance fee.

        - None if unknown
        """
        return self.other_data.get("vault_performance_fee")

    def get_management_fee(self) -> Percent | None:
        """Get the vault management fee.

        - None if unknown
        """
        return self.other_data.get("vault_management_fee")

    def get_deposit_closed_reason(self) -> str | None:
        """Get the reason why vault deposits are closed.

        - ``None`` if deposits are open or unknown
        """
        return self.other_data.get("deposit_closed_reason")

    def get_redemption_closed_reason(self) -> str | None:
        """Get the reason why vault redemptions are closed.

        - ``None`` if redemptions are open or unknown
        """
        return self.other_data.get("redemption_closed_reason")

    def get_deposit_next_open(self) -> datetime.datetime | None:
        """Estimated time the vault's deposit window next opens.

        Diagnostics / ETA only: a scan-time snapshot copied from the vault
        metadata (written by ``dex_data_translation.py``) and refreshed from the
        trading universe each cycle - a live estimate, not a persisted historical
        series. Never use it for historical backtest decisions (look-ahead).
        ``None`` if unknown or the vault is always open.
        """
        return self.other_data.get("deposit_next_open")

    def get_redemption_next_open(self) -> datetime.datetime | None:
        """Estimated time the vault's redemption window next opens.

        Diagnostics / ETA only: a scan-time snapshot refreshed from the trading
        universe each cycle - a live estimate, not a persisted historical series.
        Never use it for historical backtest decisions (look-ahead). ``None`` if
        unknown or the vault is always open.
        """
        return self.other_data.get("redemption_next_open")

    def get_vault_risk_level(self) -> str | None:
        """Get the vault risk classification.

        E.g. ``"low"``, ``"medium"``, ``"high"``, ``"blacklisted"``.

        - ``None`` if unknown
        """
        return self.other_data.get("risk_level")

    def get_vault_tvl(self) -> float | None:
        """Get the current vault TVL in USD.

        This is a data-pipeline snapshot, not a live value.

        - ``None`` if unknown
        """
        return self.other_data.get("tvl")

    def get_vault_link(self) -> str | None:
        """Get the external link to the vault's official page.

        - ``None`` if unknown
        """
        return self.other_data.get("link")

    def can_deposit(self) -> bool:
        """Check whether deposits appear open based on data-pipeline metadata.

        This is a point-in-time snapshot from the Trading Strategy data
        pipeline, not a live check.  For authoritative gating during trade
        execution, use
        :py:meth:`~tradeexecutor.strategy.pricing_model.PricingModel.can_deposit`
        instead.

        - Asserts this pair is a vault.
        - Checks ``deposit_closed_reason`` in :py:attr:`other_data`.
        - If the data-pipeline metadata does not expose a closed reason,
          treats deposits as open.
        """
        assert self.is_vault(), f"Not a vault pair: {self}"
        return self.other_data.get("deposit_closed_reason") is None

    def can_redeem(self) -> bool:
        """Check whether redemptions appear open based on data-pipeline metadata.

        This is a point-in-time snapshot from the Trading Strategy data
        pipeline, not a live check. For authoritative gating during trade
        execution, use
        :py:meth:`~tradeexecutor.strategy.pricing_model.PricingModel.can_redeem`
        instead.

        - Asserts this pair is a vault.
        - Checks ``redemption_closed_reason`` in :py:attr:`other_data`.
        - If the data-pipeline metadata does not expose a closed reason,
          treats redemptions as open.
        """
        assert self.is_vault(), f"Not a vault pair: {self}"
        return self.other_data.get("redemption_closed_reason") is None

    def get_vault_metadata(self) -> "VaultMetadata | None":
        """Get the full vault metadata object.

        - Returns the complete VaultMetadata with all available fields
        - None if not a vault pair or metadata not loaded

        .. warning::

            VaultMetadata is not serialised when state is saved.
            It is only available during strategy execution with a loaded trading universe.

        :return:
            VaultMetadata object or None
        """
        metadata = self.other_data.get("token_metadata")
        if isinstance(metadata, VaultMetadata):
            return metadata
        return None

    def get_freqtrade_id(self) -> str | None:
        """Get the Freqtrade instance ID.

        - None if not a Freqtrade pair
        """
        if not self.is_freqtrade():
            return None
        return self.other_data.get("freqtrade_id")

    def get_freqtrade_api_url(self) -> str | None:
        """Get the Freqtrade API URL.

        - None if not a Freqtrade pair
        """
        if not self.is_freqtrade():
            return None
        return self.other_data.get("freqtrade_api_url")

    def get_freqtrade_transfer_method(self) -> str | None:
        """Get the Freqtrade transfer method.

        - None if not a Freqtrade pair

        Returns one of: "on_chain_transfer", "aster", "hyperliquid", "orderly_vault"
        """
        if not self.is_freqtrade():
            return None
        return self.other_data.get("freqtrade_transfer_method")

    def get_freqtrade_config(self) -> dict | None:
        """Get full Freqtrade configuration from other_data.

        - Combines pair.other_data with environment variables for credentials

        - Returns None if not a Freqtrade pair

        Environment variables:
        - FREQTRADE_{FREQTRADE_ID}_USERNAME
        - FREQTRADE_{FREQTRADE_ID}_PASSWORD
        """
        if not self.is_freqtrade():
            return None

        import os

        freqtrade_id = self.get_freqtrade_id()
        if not freqtrade_id:
            return None

        # Get credentials from environment variables
        username_key = f"FREQTRADE_{freqtrade_id.upper().replace('-', '_')}_USERNAME"
        password_key = f"FREQTRADE_{freqtrade_id.upper().replace('-', '_')}_PASSWORD"

        api_username = os.environ.get(username_key)
        api_password = os.environ.get(password_key)

        config = {
            "freqtrade_id": freqtrade_id,
            "api_url": self.get_freqtrade_api_url(),
            "api_username": api_username,
            "api_password": api_password,
            "exchange_name": self.other_data.get("freqtrade_exchange"),
            "transfer_method": self.get_freqtrade_transfer_method(),
        }

        # Add deposit-specific fields
        if self.other_data.get("freqtrade_recipient_address"):
            config["recipient_address"] = self.other_data["freqtrade_recipient_address"]
        if self.other_data.get("freqtrade_vault_address"):
            config["vault_address"] = self.other_data["freqtrade_vault_address"]
        if self.other_data.get("freqtrade_broker_id") is not None:
            config["broker_id"] = self.other_data["freqtrade_broker_id"]
        if self.other_data.get("freqtrade_orderly_account_id"):
            config["orderly_account_id"] = self.other_data["freqtrade_orderly_account_id"]
        if self.other_data.get("freqtrade_token_id"):
            config["token_id"] = self.other_data["freqtrade_token_id"]
        if self.other_data.get("freqtrade_is_mainnet") is not None:
            config["is_mainnet"] = self.other_data["freqtrade_is_mainnet"]

        return config

    def get_exchange_account_protocol(self) -> str | None:
        """Get the exchange protocol name (e.g., 'derive', 'hyperliquid').

        - None if not an exchange account pair
        """
        if not self.is_exchange_account():
            return None
        return self.other_data.get("exchange_protocol")

    def get_exchange_account_id(self) -> int | None:
        """Get the exchange subaccount/account ID.

        - None if not an exchange account pair
        """
        if not self.is_exchange_account():
            return None
        return self.other_data.get("exchange_subaccount_id")

    def get_exchange_account_config(self) -> dict | None:
        """Get exchange account config from other_data.

        Common fields stored in other_data:
        - exchange_protocol: str (e.g., 'derive', 'hyperliquid')
        - exchange_subaccount_id: int
        - exchange_is_testnet: bool

        Returns None if not an exchange account pair.
        """
        if not self.is_exchange_account():
            return None
        return dict(self.other_data)

    def has_complete_info(self) -> bool:
        """Check if the pair has good information.

        Because of the open-ended  nature a lot of irrelevant broken
        data can be found on blockchains.

        Both base and quote token must have

        - Symbol

        - Decimals

        This check is mainly useful to filter out crap tokens
        from the trading decisions.
        """
        return (self.base.decimals > 0 and
                self.base.token_symbol and
                self.quote.decimals > 0 and
                self.quote.token_symbol)

    def has_reverse_token_order(self) -> bool:
        """Has Uniswap smart contract a flipped token order.

        - Is token0 base token or token0 is the quote token

        See :py:func:`eth_defi.uniswap_v3.price.get_onchain_price`
        """
        assert self.reverse_token_order is not None, \
            f"reverse_token_order not set for: {self}.\n" \
            f"This is needed for Uniswap routing.\n" \
            f"If you construct TradingPairIdentifier by hand remember to set TradingPairIdentifier.reverse_token_order"
        return self.reverse_token_order

    def get_max_leverage_at_open(
        self,
        side: Literal["long", "short"] = "short",
    ) -> LeverageMultiplier:
        """Return the max leverage we can set for this position at open.

        E.g. for AAVE WETH short this is 0.8 because we can supply
        1000 USDC to get 800 USDC loan. This gives us the health factor
        of 1.13 on open.

        Max Leverage in pair: l=1/(1-cfBuy); cfBuy = collateralFacor of Buy Asset

        - `See 1delta documentation <https://docs.1delta.io/lenders/metrics>`__.

        :param side:
            Order side: long or short
        """
        assert self.kind in (TradingPairKind.lending_protocol_short, TradingPairKind.lending_protocol_long)

        max_long_leverage = 1 / (1 - self.get_collateral_factor())
        max_short_leverage = max_long_leverage - 1

        return max_short_leverage if side == "short" else max_long_leverage

    def is_leverage(self) -> bool:
        return self.kind.is_leverage()

    def is_short(self) -> bool:
        """Leveraged short."""
        return self.kind.is_shorting()

    def is_long(self) -> bool:
        """Leveraged long, not spot."""
        return self.kind.is_longing()

    def is_spot(self) -> bool:
        return self.kind.is_spot()

    def is_cash(self) -> bool:
        return self.kind.is_cash()

    def is_vault(self) -> bool:
        return self.kind.is_vault()

    def is_hyperliquid_vault(self) -> bool:
        """Check if this is a Hyperliquid/Hypercore vault pair.

        Only matches chain_id 9999 (ChainId.hypercore), our synthetic
        chain ID for native Hyperliquid vaults. Hyperliquid has no real
        EVM chain ID so we invented this one.

        Chain 999 (ChainId.hyperliquid / HyperEVM) is the actual L1
        where EVM contracts live — it does NOT host these vaults.
        ``create_hypercore_vault_pair()`` re-homes the pair to 9999.

        This is the reliable detection method — the pair's other_data
        does not carry vault_protocol metadata for vault-exported pairs.
        """
        return self.is_vault() and self.chain_id == ChainId.hypercore.value

    def is_lighter_pool(self) -> bool:
        """Check if this is a Lighter public-pool vault pair.

        Lighter pools live on synthetic dataset chain 9998 with
        ``lighter-pool-<account index>`` identities. They are executed by
        :py:class:`~tradeexecutor.ethereum.lighter.lighter_pool_routing.LighterPoolRouting`
        through the Ethereum satellite Safe, not by the generic ERC-4626 router.
        """
        return (
            self.is_vault()
            and self.chain_id == ChainId.lighter.value
            and self.pool_address is not None
            and self.pool_address.startswith(LIGHTER_POOL_ADDRESS_PREFIX)
        )

    def get_lighter_pool_index(self) -> int:
        """Return the Lighter public-pool account index of a pool pair.

        :return:
            Integer pool index parsed from ``lighter-pool-<index>``.
        """
        assert self.is_lighter_pool(), f"Not a Lighter pool pair: {self}"
        index = self.pool_address.removeprefix(LIGHTER_POOL_ADDRESS_PREFIX)
        assert index.isdigit(), f"Malformed Lighter pool identity: {self.pool_address}"
        return int(index)

    def get_funding_chain_id(self) -> int:
        """Return the chain whose CCTP bridge position funds trades on this pair.

        Lighter pools use Ethereum custody and HyperCore vaults use HyperEVM.
        Dataset identities remain unchanged; the planner preserves the labelled
        historical convention when no physical native bridge route is configured.

        :return:
            Chain id used to look up the bridge position.
        """
        if self.is_lighter_pool() or self.is_hyperliquid_vault():
            return normalise_custody_chain_id(self.chain_id)
        return self.chain_id

    def is_freqtrade(self) -> bool:
        return self.kind.is_freqtrade()

    def is_exchange_account(self) -> bool:
        return self.kind.is_exchange_account()

    def is_cctp_bridge(self) -> bool:
        """This is a CCTP bridge position for cross-chain USDC transfers."""
        return self.kind.is_cctp_bridge()

    def get_cctp_bridge_label(self) -> str:
        """Get human-readable label for a CCTP bridge pair.

        :return:
            E.g. "USDC (CCTP bridged to Base)"
        """
        assert self.is_cctp_bridge(), f"Not a CCTP bridge pair: {self}"
        try:
            dest_chain = ChainId(self.base.chain_id)
            dest_chain_name = dest_chain.get_name()
        except Exception:
            dest_chain_name = str(self.base.chain_id)
        return f"{self.base.token_symbol} (CCTP bridged to {dest_chain_name})"

    def is_credit_supply(self) -> bool:
        return self.kind.is_credit_supply()

    def is_volume_generating(self) -> bool:
        """Should this pair to be included in total volume calculations"""
        return not self.is_credit_supply()

    def get_liquidation_threshold(self) -> Percent:
        """What's the liqudation threshold for this leveraged pair"""
        assert self.kind.is_leverage()
        # Liquidation threshold comes from the collateral token
        threshold = self.quote.liquidation_threshold
        assert type(threshold) == float, f"Liquidation theshold must be 0..1, got {threshold}, {type(threshold)}, pair: {self}"
        assert 0 < threshold < 1, f"Liquidation theshold must be 0..1, got {threshold}, pair: {self}"
        return threshold

    def get_collateral_factor(self) -> Percent:
        """Same as liquidation threshold.

        Alias for :py:meth:`get_liquidation_threshold`
        """
        return self.get_liquidation_threshold()

    def get_pricing_pair(self) -> Optional["TradingPairIdentifier"]:
        """Get the the trading pair that determines the price for the asset.

        - For spot pairs this is the trading pair itself

        - For pairs that may lack price feed data like USDC/USD
          pairs used in credit supply, return None

        :return:
            The trading pair we can use to query underlying asset price.

            Return ``None`` if the trading pair does not have price information.
        """
        if self.is_spot() | self.is_vault():
            return self
        elif self.is_credit_supply():
            # Credit supply does not have a real trading pair,
            # but any position price is simply the amount of collateral
            return self
        elif self.is_leverage():
            assert self.underlying_spot_pair is not None, f"For a leveraged pair, we lack the price feed for the underlying spot: {self}"
            return self.underlying_spot_pair
        elif self.is_cctp_bridge():
            # CCTP bridge pairs are always 1:1 USDC-USDC
            return self
        raise AssertionError(f"Cannot figure out how to get the underlying pricing pair for: {self}")

    def get_tags(self) -> set[str]:
        """Get tags asssociated with the base asset of this trading pair.

        - See :py:meth:`AssetIdentifier.get_tags`
        """
        underlying = self.underlying_spot_pair or self
        return underlying.base.get_tags()

    def can_have_tax(self) -> bool:
        """Can this token pair have a tax.

        Token tax is usually only applicable to Uniswap v2 pairs.
        """
        return self.exchange_name != "uniswap-v3"

    def get_buy_tax(self) -> Percent | None:
        """Get buy tax associated with this token if any.

        .. note ::

            This property should be per trading pair, but all other DEX systems use per token tax values.
        """

        if not self.can_have_tax():
            # Shortcut for untaxable pairs
            return 0

        if self.base.get_buy_tax() is not None:
            return self.base.get_buy_tax()
        rules = self.get_vault_protocol_rules()
        if rules is not None and rules.deposit_fee_supported:
            return rules.deposit_fee
        return self.base.get_buy_tax()

    def get_sell_tax(self) -> Percent | None:
        """Get sell tax associated with this token if any.

        .. note ::

            This property should be per trading pair, but all other DEX systems use per token tax values.

        """

        if not self.can_have_tax():
            # Shortcut for untaxable pairs
            return 0

        if self.base.get_sell_tax() is not None:
            return self.base.get_sell_tax()
        rules = self.get_vault_protocol_rules()
        if rules is not None and rules.redemption_fee_supported:
            return rules.redemption_fee
        return self.base.get_sell_tax()

    def set_tradeable(self, value: bool, reason: str | None = None):
        """Set the tradeable flag for this trading pair.

        - Used in backtesting to disable trading on some pairs
          that are not available in the backtesting data.

        - By default pairs are tradeable

        - Indicator data will be generared for non-tradeabl pairs by default (TODO: how to di
        """
        assert isinstance(value, bool), f"Tradeable value must be boolean, got {value}"
        self.other_data["tradeable"] = value
        self.other_data["tradeable_reason"] = reason

    def is_tradeable(self) -> bool:
        """Check the tradeable flag.

        Use :py:meth:`tradeexecutor.strategy.state.State.is_good_pair()` to access.
        """
        return self.other_data.get("tradeable", True)


@dataclass_json
@dataclass(slots=True)
class AssetWithTrackedValue:
    """Track one asset with a value.

    - Track asset quantity \

    - The asset can be vToken/aToken for interest based tracking,
      in this case :py:attr:`presentation` is set

    - Any tracked asset must get USD oracle price from somewhere
    """

    #: Asset we are tracking
    #:
    #: The is aToken or vToken asset.
    #:
    #: Use ``asset.underlying`` to get the token.
    #:
    asset: AssetIdentifier

    #: How many token units we have.
    #:
    #: In the case of loans this represents the underlying asset (WETH),
    #: not any gained interest (vWETH).
    #:
    quantity: Decimal

    #: What was the last known USD price of a single unit of quantity
    last_usd_price: USDollarPrice

    #: When the last pricing happened
    last_pricing_at: datetime.datetime

    #: Strategy cycle time stamp when the tracking was started
    #:
    created_at: datetime.datetime = field(default_factory=native_datetime_utc_now)

    #: Strategy cycle time stamp when the tracking was started
    #:
    created_strategy_cycle_at: datetime.datetime | None = None

    #: Supply or borrow interest rate for this asset when the loan is created
    #: 
    #: This is recorded using lending candles data when position is created
    #:
    interest_rate_at_open: Percent | None = None

    #: Latest supply or borrow interest rate for this asset
    #: 
    #: This is recorded using lending candles data every time `sync_interests` is called
    #:
    last_interest_rate: Percent | None = None

    def __repr__(self):
        return f"<AssetWithTrackedValue {self.asset.token_symbol} {self.quantity} at price {self.last_usd_price} USD>"

    def __post_init__(self):
        assert isinstance(self.quantity, Decimal), f"Got {self.quantity.__class__}"
        # __post_init__ is also called on de-serialisation
        # Quantity si ze
        assert self.quantity >= 0, f"Any tracked asset must have positive quantity, received {self.asset} = {self.quantity}"
        assert self.last_usd_price is not None, "Price is None - asset price must set during initialisation"
        assert self.last_usd_price > 0

    def get_usd_value(self) -> USDollarAmount:
        """Rrturn the approximate value of this tracked asset.

        Priced in the `last_usd_price`
        """
        return float(self.quantity) * self.last_usd_price

    def revalue(self, price: USDollarPrice, when: datetime.datetime):
        """Update the latest known price of the asset."""
        assert isinstance(when, datetime.datetime)
        assert type(price) == float
        assert 0 < price < 1_000_000, f"Price sanity check {price}"
        self.last_usd_price = price
        self.last_pricing_at = when

    def change_quantity_and_value(
        self,
        delta: Decimal,
        price: USDollarPrice,
        when: datetime.datetime,
        allow_negative: bool = False,
        available_accrued_interest: Decimal = Decimal(0),
        epsilon: Decimal = SUM_EPSILON,
        close_position=False,
    ):
        """The tracked asset amount is changing due to position increase/reduce.

        :param allow_negative:
            Backtesting helper parameter.

            Bail out with an exception if delta is too high and balance would go negative.

        :param available_accrued_interest:
            How much interest we have gained.

            To be used with ``allow_negative``.
        """
        assert delta is not None, "Asset delta must be given"
        self.revalue(price, when)

        if not allow_negative:
            total_available = self.quantity + available_accrued_interest
            s = sum_decimal((total_available, delta,), epsilon=epsilon)

            # See close_position=True
            #
            # Round loan value to zero
            #
            if close_position and (abs(s) < abs(delta * epsilon)) and s != 0:
                delta = -self.quantity
            else:
                assert s >= 0, f"Tracked asset cannot go negative: {self}. delta: {delta}, total available: {total_available}, sum: {s}, quantity: {self.quantity}, interest: {available_accrued_interest}"

        self.quantity += delta

        # Fix decimal math issues
        self.quantity = ensure_exact_zero(self.quantity, epsilon=epsilon)

        # TODO: this is a temp hack for testing to make sure the borrowed quantity can be minimum 0
        if self.quantity < 0:
            self.quantity = Decimal(0)

    def reset(self, quantity: Decimal):
        """Reset the loan quantity.

        See also :py:func:`tradeexecutor.strategy.lending_protocol_leverage.reset_credit_supply_loan`.
        """
        assert isinstance(quantity, Decimal)
        self.quantity = quantity
        self.interest_rate_at_open = None
        self.last_interest_rate = None
