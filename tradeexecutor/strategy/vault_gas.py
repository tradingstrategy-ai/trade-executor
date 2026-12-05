"""Price published investor gas using one quote snapshot per decision cycle."""

import datetime
import logging
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Callable

from eth_defi.chain import CHAIN_GAS_TOKEN_TICKERS
from eth_defi.gas import BlockType, estimate_gas_price
from eth_defi.gasd_price import get_current_gas_token_price
from requests.exceptions import RequestException
from tradingstrategy.chain import ChainId
from web3.exceptions import Web3Exception

from tradeexecutor.ethereum.web3config import Web3Config
from tradeexecutor.state.identifier import TradingPairIdentifier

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
            if not isinstance(steps, list) or not steps or not all(isinstance(step, dict) for step in steps):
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
            snapshot.setdefault(scenario, {})[direction] = observation
    return snapshot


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
) -> VaultGasQuoteSnapshot:
    """Price the opted-in strategy's fee chains using its existing connections.

    The quotes describe the current fee market. For fixed backtest costs use
    :py:func:`tradeexecutor.backtest.vault_gas.collect_backtest_vault_gas_quotes`.

    :param block_types: Execution block type for chains with separate fee
        markets, when specified by the strategy's route.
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

    return collect_vault_gas_quotes(timestamp, chain_ids, get_current_gas_token_price, gas_rate)


@dataclass(frozen=True, slots=True)
class VaultGasRoute:
    """Match one executor route to a published scenario and observed route."""

    scenario: str
    route: str


@dataclass(frozen=True, slots=True)
class VaultGasBudget:
    """Opt-in investor gas limits for long-only vault rebalances.

    Supply routes explicitly per pair ID and direction. A missing route leaves
    the cost unknown, which matters for strategies that use wrapped execution.
    Mandatory sell IDs are cycle-specific strategy decisions.
    """

    max_bps: float | None = None
    max_usd: float | None = None
    routes: dict[int, dict[str, VaultGasRoute]] = field(default_factory=dict)
    mandatory_sell_pair_ids: frozenset[int] = frozenset()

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


def _estimate_reference_cost_usd(
    observation: dict,
    chain_id: int,
    quote: VaultGasQuote | None,
) -> tuple[Decimal | None, str | None]:
    """Convert the complete reference total, including any rollup data fee.

    The current publisher provides complete raw totals in wei for Ethereum,
    Base and Optimism. Use the all-in total once to avoid charging the data
    fee twice or substituting partial reference execution costs.
    """
    if chain_id not in (ChainId.ethereum.value, ChainId.base.value, ChainId.optimism.value):
        return None, "fee_model_unsupported"
    totals = observation.get("totals", [])
    if len(totals) != 1:
        return None, "reference_cost_unknown"
    total, = totals
    ticker = CHAIN_GAS_TOKEN_TICKERS[chain_id]
    if total["chain_id"] != chain_id or total["fee_asset"] not in (ticker, f"native:{chain_id}"):
        return None, "fee_chain_or_asset_mismatch"
    raw = total["total_cost_raw"]
    if not isinstance(raw, str) or not raw.isascii() or not raw.isdecimal():
        return None, "reference_cost_unknown"
    if quote is None or quote.token_usd is None:
        return None, "gas_quote_unavailable"
    return Decimal(raw).scaleb(-18) * quote.token_usd, None


def estimate_vault_gas_usd(
    pair: TradingPairIdentifier,
    route: VaultGasRoute | None,
    direction: str,
    quotes: VaultGasQuoteSnapshot,
) -> tuple[Decimal | None, str | None]:
    """Return investor gas in dollars or the reason the estimate is unknown.

    Only Ethereum execution gas has a complete current fee model here. Separate
    rollup fees require a route-specific current quote. Reference fees from the
    fork and receipt gas on other chains cannot fill the gap in live quotes.
    Historical simulations can select the complete reference cost as a fixed
    model input and apply it throughout the replay.
    """
    if route is None:
        return None, "execution_route_unknown"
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
        return _estimate_reference_cost_usd(observation, pair.chain_id, quotes.by_chain.get(pair.chain_id))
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
    if chain_id in (ChainId.base.value, ChainId.optimism.value):
        return None, "rollup_data_fee_unknown"
    if chain_id != ChainId.ethereum.value:
        return None, "fee_model_unsupported"
    quote = quotes.by_chain.get(chain_id)
    if quote is None or quote.raw_per_gas is None or quote.token_usd is None:
        return None, "gas_quote_unavailable"

    # The complete estimator above is Ethereum-only. One ETH is 10**18 wei.
    return Decimal(gas * quote.raw_per_gas).scaleb(-18) * quote.token_usd, None
