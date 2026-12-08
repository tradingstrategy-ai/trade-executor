"""Price vault entry and exit gas for a synchronous AlphaModel rebalance.

Trading Strategy publishes observations by scenario and direction in the
vault JSON's ``transaction_costs``. Pair translation retains each
``last_success`` in ``vault_transaction_costs`` so a held position can carry
the evidence through a State round trip. The estimator checks the proposed
route because a direct deposit and a deposit through a Safe can require
different calls.

Historical replay resolves each required direction independently.

::

    Can we price the vault's reference total for this route and direction?
      |
      +-- Yes --> Convert each component to whole fee tokens,
      |           then apply its fixed USD price and sum.
      |
      +-- No  --> Is a direct-investor median available for this
                    chain, protocol and direction?
                    |
                    +-- Yes --> Use the median reference fee in USD.
                    |
                    +-- No  --> Use zero and record the missing evidence.

    Budget estimate = sum of the USD costs for the required directions.

Replay prices each complete reference total in the fee asset's units.
Some routes have fees on more than one chain. Shared cycle quotes avoid
fetching the same native USD price for each route. A live rollup fee depends
on the transaction and the current source market, so a dated reference total
cannot substitute for a current route quote.

If only entry is missing, a measured exit still counts in full. Read
``signal.other_data["vault_gas_budget"]`` to distinguish a cheap route from
incomplete coverage. ``known_cost_usd`` counts vault-specific observations,
``estimated_usd`` includes any median, and ``protocol_median`` and ``unknown``
identify directions that used a median or zero respectively. A zero fallback
lets the strategy proceed to its other trade checks despite the data gap.
For a suppressed signal, ``reason_code`` is ``vault_gas_budget_exceeded`` and
``reason`` gives the USD comparison. ``stage`` identifies when AlphaModel made
the decision. The same reason appears in the signal table and cycle log.

See :py:mod:`tradeexecutor.backtest.vault_gas` for the decision rules and a
worked example with dollar and basis-point caps.
"""

import datetime
import logging
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Callable

from eth_defi.chain import CHAIN_GAS_TOKEN_TICKERS
from eth_defi.gas import BlockType, estimate_gas_price
from eth_defi.gasd_price import get_current_gas_token_price
from requests.exceptions import RequestException
from tabulate import tabulate
from tradingstrategy.chain import ChainId
from tradingstrategy.vault import VaultDepositPermission, VaultDepositStatus
from web3.exceptions import Web3Exception
from web3.types import TxParams

from tradeexecutor.ethereum.web3config import Web3Config
from tradeexecutor.state.identifier import TradingPairIdentifier
from tradeexecutor.strategy.vault_closure import get_manual_deposit_closure
from tradeexecutor.strategy.vault_gas_medians import PROTOCOL_MEDIAN_GAS_UNITS, PROTOCOL_MEDIAN_REFERENCE_COST_WEI

logger = logging.getLogger(__name__)

VAULT_GAS_SNAPSHOT_KEY = "vault_transaction_costs"


def snapshot_vault_transaction_costs(costs: dict | None) -> dict:
    """Keep pricing evidence on pairs after State drops full vault metadata.

    The Trading Strategy metadata retains the original export, including failed
    attempts and receipt details. Only successful observations enter this
    snapshot. A malformed direction can be discarded without losing its sibling.
    """
    snapshot = {}
    for scenario, directions in (costs or {}).items():
        if not isinstance(directions, dict):
            continue
        for direction in ("entry", "exit"):
            outcome = directions.get(direction)
            success = outcome.get("last_success") if isinstance(outcome, dict) else None
            if not isinstance(success, dict) or success.get("status") != "success":
                continue
            steps = success.get("steps")
            if not isinstance(steps, list) or not all(isinstance(step, dict) for step in steps):
                continue
            observation = {
                name: success.get(name)
                for name in ("route", "observed_at", "fork_block", "input_asset", "input_raw", "input_decimals")
            }
            observation["steps"] = [
                {name: step.get(name) for name in ("chain_id", "fee_asset", "chargeable_gas")}
                for step in steps
            ]
            totals = success.get("totals")
            if isinstance(totals, list):
                observation["totals"] = [
                    {name: total.get(name) for name in ("chain_id", "fee_asset", "total_cost_raw")}
                    for total in totals if isinstance(total, dict)
                ]
            estimate = success.get("fee_estimate")
            if "fee_estimate" in success or any(step.get("reference_fee") is not None for step in steps):
                # The first additive exports only included the field when the
                # total was complete. Per-step evidence also marks those rows.
                observation["fee_estimate"] = None
            estimate_totals = estimate.get("totals") if isinstance(estimate, dict) else None
            if isinstance(estimate_totals, list) and all(isinstance(total, dict) for total in estimate_totals):
                observation["fee_estimate"] = {
                    "basis": estimate.get("basis"),
                    "block": estimate.get("block"),
                    "totals": [
                        {name: total.get(name) for name in ("chain_id", "fee_asset", "fee_decimals", "total_cost_raw")}
                        for total in estimate_totals
                    ],
                }
            if steps or "fee_estimate" in observation:
                snapshot.setdefault(scenario, {})[direction] = observation
    return snapshot


@dataclass(frozen=True, slots=True)
class VaultGasRoute:
    """Match one executor route to a published scenario and observed route."""

    scenario: str
    route: str


@dataclass(frozen=True, slots=True)
class VaultGasNativeFee:
    """One complete component of the investor's network fee."""

    #: Network or venue that charges the fee.
    chain_id: int
    #: Canonical currency symbol used by the quote source.
    asset: str
    #: Decimal precision of the quoted fee units.
    decimals: int
    #: Fee in the smallest units of the fee currency.
    raw: int


#: Return the native fee components for a route and proposed trade amount in USD.
#: A missing mandatory leg returns None for the direction.
VaultGasRouteQuoter = Callable[[TradingPairIdentifier, VaultGasRoute, str, float], tuple[VaultGasNativeFee, ...] | None]


@dataclass(frozen=True, slots=True)
class VaultGasQuote:
    """Native gas pricing for one fee chain and one decision cycle."""

    #: US dollars per whole native token.
    token_usd: Decimal | None

    #: Native currency in raw units per unit of gas.
    raw_per_gas: int | None


@dataclass(frozen=True, slots=True)
class VaultGasQuoteSnapshot:
    """Share these quotes across every AlphaModel check in one cycle."""

    #: Naive UTC timestamp identifying the decision cycle.
    timestamp: datetime.datetime

    #: One quote or unavailable result for each requested supported chain.
    by_chain: dict[int, VaultGasQuote]

    #: Reuse complete catalogue costs as fixed assumptions in a backtest.
    use_reference_costs: bool = False

    #: Additional USD quotes for routes with non-native fee currencies.
    asset_prices: Mapping[str, Decimal] = field(default_factory=dict)

    #: Optional current route pricing, supplied by the strategy's routing layer.
    quote_route: VaultGasRouteQuoter | None = None

    #: Share route results across sizing passes when the proposed amount matches.
    route_fees: dict[tuple[int, str, VaultGasRoute, str, float], tuple[VaultGasNativeFee, ...] | None] = field(default_factory=dict)


def _finite_decimal(value: int | float | Decimal | None) -> Decimal | None:
    """Accept finite numerical quotes and caps without converting booleans."""
    if type(value) not in (int, float, Decimal):
        return None
    amount = Decimal(str(value))
    return amount if amount.is_finite() else None


def collect_vault_gas_quotes(
    timestamp: datetime.datetime,
    chain_ids: set[int],
    token_price: Callable[[int], float],
    gas_rate: Callable[[int], int | None],
) -> VaultGasQuoteSnapshot:
    """Fetch once per supported chain ID, including chains sharing a token.

    :param token_price: USD per whole native token for a chain.
    :param gas_rate: Native raw units per gas. Missing and failed quotes are
        retained for the cycle so later checks never retry them.
    """
    by_chain = {}
    for chain_id in sorted(chain_ids & CHAIN_GAS_TOKEN_TICKERS.keys()):
        try:
            token_usd = _finite_decimal(token_price(chain_id))
        except (ValueError, RequestException) as exc:
            logger.warning("Native gas token price unavailable for chain %s (%s)", chain_id, type(exc).__name__)
            token_usd = None
        if token_usd is not None and token_usd <= 0:
            token_usd = None

        try:
            raw_per_gas = gas_rate(chain_id)
        except (KeyError, ValueError, OSError, RequestException, Web3Exception) as exc:
            logger.warning("Gas rate unavailable for chain %s (%s)", chain_id, type(exc).__name__)
            raw_per_gas = None
        if type(raw_per_gas) is not int or raw_per_gas <= 0:
            raw_per_gas = None
        by_chain[chain_id] = VaultGasQuote(token_usd, raw_per_gas)
    return VaultGasQuoteSnapshot(timestamp, by_chain)


def collect_live_vault_gas_quotes(
    timestamp: datetime.datetime,
    chain_ids: set[int],
    web3config: Web3Config,
    block_types: dict[int, BlockType] | None = None,
    *,
    quote_route: VaultGasRouteQuoter | None = None,
    asset_prices: Mapping[str, Decimal] | None = None,
) -> VaultGasQuoteSnapshot:
    """Price the opted-in strategy's fee chains using its existing connections.

    The quotes describe the current fee market. For fixed backtest costs use
    :py:func:`tradeexecutor.backtest.vault_gas.collect_backtest_vault_gas_quotes`.

    :py:meth:`tradeexecutor.strategy.pandas_trader.strategy_input.StrategyInput.get_vault_gas_quotes`
    uses this collector to share one market snapshot between parking and
    cash sizing. Strategies can deliberately omit ``quote_route``, as ECO
    does, to keep fee quote latency independent of per-order simulations.
    The estimator then reprices compatible recorded gas units where supported
    and reports other routes as unknown.

    :param timestamp: Naive UTC timestamp identifying the decision cycle.
    :param chain_ids: Chains paying the fees for the strategy's vault routes.
    :param web3config: Existing RPC connections used for market gas rates.
    :param block_types: Execution block type for chains with separate fee
        markets, when specified by the strategy's route.
    :param quote_route: Current native network fees using the strategy's actual
        investor calls. The callback uses the route and size and does not fetch USD prices.
    :param asset_prices: Cycle USD values for any non-native fee assets.
    :return: Shared market prices and optional route quoter for this cycle.
    """
    def gas_rate(chain_id: int) -> int | None:
        web3 = web3config.get_connection(ChainId(chain_id))
        if web3 is None:
            return None
        suggestion = estimate_gas_price(web3, chain_id=chain_id, block_type=(block_types or {}).get(chain_id))
        if suggestion.base_fee is None:
            return suggestion.legacy_gas_price
        if suggestion.max_priority_fee_per_gas is not None:
            return suggestion.base_fee + suggestion.max_priority_fee_per_gas
        return None

    native_quotes = collect_vault_gas_quotes(timestamp, chain_ids, get_current_gas_token_price, gas_rate)
    return VaultGasQuoteSnapshot(timestamp, native_quotes.by_chain, asset_prices=asset_prices or {}, quote_route=quote_route)


def estimate_live_evm_vault_step(
    web3config: Web3Config,
    quotes: VaultGasQuoteSnapshot,
    chain_id: int,
    transaction: TxParams,
) -> VaultGasNativeFee | None:
    """Price a current Ethereum or Arbitrum investor call for a route quoter.

    The caller supplies the real unsigned transaction, including sender and
    value. Arbitrum's native estimate includes the posting allowance. Other
    rollup fee models need their own complete quote.

    :param web3config: Strategy's source connections.
    :param quotes: Current rate snapshot shared by both sizing passes.
    :param chain_id: Fee chain, which may differ from the vault chain.
    :param transaction: Call prepared by the existing routing adapter.
    :return: Complete native allowance if the current call can be estimated.
    """
    if chain_id not in (ChainId.ethereum.value, ChainId.arbitrum.value):
        return None
    quote = quotes.by_chain.get(chain_id)
    web3 = web3config.get_connection(ChainId(chain_id))
    if web3 is None or quote is None or quote.raw_per_gas is None:
        return None
    try:
        units = web3.eth.estimate_gas(transaction)
    except (ValueError, OSError, RequestException, Web3Exception):
        return None
    return VaultGasNativeFee(chain_id, CHAIN_GAS_TOKEN_TICKERS[chain_id], 18, units * quote.raw_per_gas)


@dataclass(frozen=True, slots=True)
class VaultGasBudget:
    """Opt-in investor gas limits for long-only vault rebalances.

    Supply routes explicitly per pair ID and direction to use matching vault
    observations. A missing fee can use a protocol median for a matching route
    or zero. The current median table covers Ethereum direct investor routes.

    With ``round_trip_buys_only``, both opening and increasing exposure use
    deposit plus prospective redemption gas. Reductions bypass this check.
    Mandatory sell IDs are cycle-specific strategy decisions.
    """

    max_bps: float | None = None
    max_usd: float | None = None
    routes: dict[int, dict[str, VaultGasRoute]] = field(default_factory=dict)
    mandatory_sell_pair_ids: frozenset[int] = frozenset()
    round_trip_buys_only: bool = False

    def __post_init__(self):
        for cap in (self.max_bps, self.max_usd):
            if cap is not None:
                amount = _finite_decimal(cap)
                if amount is None or amount < 0:
                    raise ValueError(f"Invalid vault gas budget: {cap!r}")

    def get_allowance(self, position_size: float) -> Decimal | None:
        """Return the stricter configured cap in dollars."""
        caps = []
        if self.max_bps is not None:
            caps.append(Decimal(str(position_size)) * Decimal(str(self.max_bps)) / 10_000)
        if self.max_usd is not None:
            caps.append(Decimal(str(self.max_usd)))
        return min(caps, default=None)


def build_round_trip_vault_gas_budget(
    pairs: Iterable[TradingPairIdentifier],
    max_bps: float,
    *,
    safe_wrapped: bool,
) -> VaultGasBudget:
    """Build the buy-only policy for ECO's live or historical custody route.

    Live Lagoon orders require quotes for the Safe wrapper. The catalogue's
    direct investor observations are used only for the historical model.
    Pass any complete Safe route quoter to
    :py:meth:`tradeexecutor.strategy.pandas_trader.strategy_input.StrategyInput.get_vault_gas_quotes`.

    :param pairs: Vault pairs with the current universe's cost observations.
    :param max_bps: Maximum round-trip gas as basis points of the resulting holding.
    :param safe_wrapped: Require Safe route evidence for live EVM custody.
    :return: Round-trip policy for openings and increases.
    """
    routes = {}
    for pair in pairs:
        if not pair.is_vault():
            continue
        if safe_wrapped:
            if pair.chain_id in CHAIN_GAS_TOKEN_TICKERS:
                route = VaultGasRoute("default", "safe")
                routes[pair.internal_id] = {"entry": route, "exit": route}
            continue
        observations = (pair.other_data or {}).get(VAULT_GAS_SNAPSHOT_KEY, {}).get("default", {})
        routes[pair.internal_id] = {
            direction: VaultGasRoute("default", observation["route"])
            for direction, observation in observations.items()
            if observation["route"] in (
                "direct_investor", "direct_investor_claim", "direct_investor_operator_payout",
            )
        }
    return VaultGasBudget(max_bps=max_bps, routes=routes, round_trip_buys_only=True)


def warn_open_vaults_missing_entry_cost(pairs: Iterable[TradingPairIdentifier]) -> None:
    """Warn once at universe construction for open vaults without observed entry gas.

    This reports catalogue evidence, including ignored pairs retained in the
    universe. A complete historical reference is enough for this table. Live
    route failures are reported by AlphaModel when an eligible signal needs
    a fallback. Call this after translating and filtering the universe.
    """
    rows = []
    for pair in pairs:
        if not pair.is_vault() or not pair.can_deposit() or get_manual_deposit_closure(pair) is not None:
            continue
        metadata = pair.get_vault_metadata()
        if metadata is None or metadata.deposit_permission in (
            VaultDepositPermission.whitelisted, VaultDepositPermission.unsupported_protocol,
        ):
            continue
        if metadata.deposit_status != VaultDepositStatus.open and not (
            metadata.deposit_status is None and metadata.deposit_permission == VaultDepositPermission.permissionless
        ):
            continue
        observation = (pair.other_data or {}).get(VAULT_GAS_SNAPSHOT_KEY, {}).get("default", {}).get("entry")
        if observation and (
            _reference_fees(observation, pair.chain_id)
            or (
                pair.chain_id == ChainId.ethereum.value
                and observation["steps"]
                and all(type(step["chargeable_gas"]) is int and step["chargeable_gas"] >= 0 for step in observation["steps"])
            )
        ):
            continue
        rows.append((pair.chain_id, pair.get_vault_protocol() or "unknown", pair.get_vault_name(), pair.pool_address))
    if rows:
        logger.warning(
            "%d open vaults lack observed entry gas costs:\n%s",
            len(rows), tabulate(rows, headers=("Chain", "Protocol", "Vault", "Address")),
        )


def estimate_protocol_median_gas_usd(
    pair: TradingPairIdentifier,
    direction: str,
    quotes: VaultGasQuoteSnapshot,
    *,
    route: VaultGasRoute | None = VaultGasRoute("default", "direct_investor"),
) -> Decimal | None:
    """Price a fallback for AlphaModel when the vault's own route has no estimate.

    Live estimates use the protocol's observed gas-unit median with the cycle's
    Ethereum quote. The current model lacks rollup data fees. Replay uses a
    median complete reference cost from the vault's own fee chain instead.
    The current reference snapshot contains Ethereum observations.

    :param route: The median table was sampled from direct investor routes.
        Safe wraps, separate claim legs and batch payouts need their own data.
    """
    if route != VaultGasRoute("default", "direct_investor"):
        return None

    chain_id = pair.chain_id
    quote = quotes.by_chain.get(chain_id)
    if quote is None or quote.token_usd is None:
        return None

    protocol = pair.get_vault_protocol()
    if protocol:
        # Older metadata may retain brackets around the unknown protocol label.
        protocol = protocol.strip("<>")
    index = 0 if direction == "entry" else 1
    if quotes.use_reference_costs:
        median_raw = PROTOCOL_MEDIAN_REFERENCE_COST_WEI.get(chain_id, {}).get(protocol, (None, None))[index]
    elif chain_id == ChainId.ethereum.value and quote.raw_per_gas is not None:
        gas = PROTOCOL_MEDIAN_GAS_UNITS.get(protocol, (None, None))[index]
        median_raw = gas * quote.raw_per_gas if gas is not None else None
    else:
        return None

    if median_raw is not None:
        return Decimal(median_raw).scaleb(-18) * quote.token_usd
    return None


def _is_raw_reference_cost(raw: object) -> bool:
    """Identify a complete native cost in the catalogue integer-string format."""
    return isinstance(raw, str) and raw.isascii() and raw.isdecimal()


def _reference_fees(observation: dict, chain_id: int) -> tuple[VaultGasNativeFee, ...]:
    """Read a complete additive estimate or a legacy single-chain wei total."""
    estimate = observation.get("fee_estimate")
    if estimate and estimate.get("block") == observation.get("fork_block") and type(estimate.get("block")) is int:
        totals = estimate["totals"]
        fees = []
        for total in totals:
            if (
                type(total["chain_id"]) is not int
                or not isinstance(total["fee_asset"], str)
                or not total["fee_asset"]
                or type(total["fee_decimals"]) is not int
                or not 0 <= total["fee_decimals"] <= 255
                or not _is_raw_reference_cost(total["total_cost_raw"])
            ):
                break
            fees.append(VaultGasNativeFee(
                total["chain_id"], total["fee_asset"], total["fee_decimals"], int(total["total_cost_raw"]),
            ))
        else:
            if fees:
                return tuple(fees)

    if "fee_estimate" in observation:
        return ()
    totals = observation.get("totals", [])
    if chain_id in (ChainId.ethereum.value, ChainId.base.value, ChainId.optimism.value) and len(totals) == 1:
        total, = totals
        ticker = CHAIN_GAS_TOKEN_TICKERS[chain_id]
        if (
            total["chain_id"] == chain_id
            and total["fee_asset"] in (ticker, f"native:{chain_id}")
            and _is_raw_reference_cost(total["total_cost_raw"])
        ):
            return (VaultGasNativeFee(chain_id, ticker, 18, int(total["total_cost_raw"])),)
    return ()


def _price_native_fees(
    fees: tuple[VaultGasNativeFee, ...],
    quotes: VaultGasQuoteSnapshot,
) -> tuple[Decimal | None, str | None]:
    """Convert each native component to USD before summing the route."""
    if not fees:
        return None, "reference_cost_unknown"
    cost = Decimal(0)
    for fee in fees:
        if fee.raw == 0:
            continue
        native = fee.asset == CHAIN_GAS_TOKEN_TICKERS.get(fee.chain_id)
        token_usd = quotes.asset_prices.get(fee.asset) if quotes.use_reference_costs or not native else None
        if token_usd is None and native:
            chain_quote = quotes.by_chain.get(fee.chain_id)
            token_usd = chain_quote.token_usd if chain_quote is not None else None
        if token_usd is None:
            return None, "gas_quote_unavailable"
        cost += Decimal(fee.raw).scaleb(-fee.decimals) * token_usd
    return cost, None


def estimate_vault_gas_usd(
    pair: TradingPairIdentifier,
    route: VaultGasRoute | None,
    direction: str,
    quotes: VaultGasQuoteSnapshot,
    *,
    trade_size: float | None = None,
) -> tuple[Decimal | None, str | None]:
    """Return investor gas in dollars or the reason the estimate is unknown.

    Live pricing uses the current route quote when available. Ethereum also
    supports repricing observed chargeable units. Replay accepts a complete
    reference fee from the selected catalogue snapshot.

    :param trade_size: Trade amount in USD supplied to a live route quoter.
        Use the entire redemption value for a full close. The size is part of
        the cache key because it can change calldata.
    """
    if route is None:
        return None, "execution_route_unknown"
    if not quotes.use_reference_costs and quotes.quote_route is not None and trade_size is not None:
        key = (pair.chain_id, pair.pool_address.lower(), route, direction, trade_size)
        if key not in quotes.route_fees:
            try:
                quotes.route_fees[key] = quotes.quote_route(pair, route, direction, trade_size)
            except (ValueError, OSError, RequestException, Web3Exception):
                quotes.route_fees[key] = None
        if fees := quotes.route_fees[key]:
            return _price_native_fees(fees, quotes)

    costs = (pair.other_data or {}).get(VAULT_GAS_SNAPSHOT_KEY, {})
    observation = costs.get(route.scenario, {}).get(direction)
    if observation is None:
        return None, "observation_missing"
    if observation["route"] != route.route:
        return None, "execution_route_mismatch"
    observed_at_iso = observation["observed_at"]
    if not isinstance(observed_at_iso, str):
        return None, "observation_timestamp_invalid"
    try:
        # The catalogue emits UTC with a Z suffix. Use naive UTC in the model.
        observed_at = datetime.datetime.fromisoformat(observed_at_iso.removesuffix("Z").removesuffix("+00:00"))
    except ValueError:
        return None, "observation_timestamp_invalid"
    if observed_at.tzinfo is not None:
        return None, "observation_timestamp_invalid"
    if quotes.use_reference_costs:
        return _price_native_fees(_reference_fees(observation, pair.chain_id), quotes)
    if observed_at > quotes.timestamp:
        return None, "observation_after_cycle"

    chain_id = pair.chain_id
    ticker = CHAIN_GAS_TOKEN_TICKERS.get(chain_id)
    gas = 0
    for step in observation["steps"]:
        if ticker is None or step["chain_id"] != chain_id or step["fee_asset"] not in (ticker, f"native:{chain_id}"):
            return None, "fee_chain_or_asset_mismatch"
        chargeable_gas = step["chargeable_gas"]
        if type(chargeable_gas) is not int or chargeable_gas < 0:
            return None, "chargeable_gas_unknown"
        gas += chargeable_gas
    if not observation["steps"]:
        return None, "chargeable_gas_unknown"
    if chain_id in (ChainId.base.value, ChainId.optimism.value):
        return None, "rollup_data_fee_unknown"
    if chain_id != ChainId.ethereum.value:
        return None, "fee_model_unsupported"
    quote = quotes.by_chain.get(chain_id)
    if quote is None or quote.raw_per_gas is None or quote.token_usd is None:
        return None, "gas_quote_unavailable"

    # The complete estimator above is Ethereum-only. One ETH is 10**18 wei.
    return Decimal(gas * quote.raw_per_gas).scaleb(-18) * quote.token_usd, None
