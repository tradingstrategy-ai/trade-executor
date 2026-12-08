"""Apply a vault rebalance gas budget in a historical strategy replay.

A small allocation can earn too little to justify even one deposit and
redemption. To test that decision we need the investor's cost in dollars.
The catalogue supplies a simulated transaction cost at a particular fork
block. For now, that observation and a fixed USD price per whole native token
are sufficient to compare position sizes and budgets under the same fee
assumptions. Replay applies them even to cycles before the observation date.
Historical congestion and exchange-rate changes are therefore absent from
the result. To reproduce a comparison, use the same vault JSON, protocol
median table and native-token price table for both runs.

In the strategy's decision callback, collect one snapshot for the fee chains
of candidate vaults and existing holdings. A holding can need an exit quote
after it drops out of the selected signals. Pass the snapshot, the per-pair
entry and exit routes, and the strategy's USD or basis-point limits to
:py:meth:`tradeexecutor.strategy.alpha_model.AlphaModel.generate_rebalance_trades_and_triggers`
through its ``vault_gas_quotes`` and ``vault_gas_budget`` arguments. Set
``cap_buys_to_sync_cash=True`` to fund only executable buys and recheck
their gas costs at the funded size. Phase-aware strategies pass the same
snapshot and budget to
:py:meth:`tradeexecutor.strategy.phase_aware.PhaseAwareAlphaModel.apply_phase_aware_intent`
before a deferred deposit reserves cash.

The default policy prices the following adjustments::

    Adjustment         Gas to include
    Open               Entry + eventual exit  --+
    Increase           Entry only             --+--> Sum in USD
    Reduce or close    Exit only              --+        |
                                                         v
                                    Does the sum exceed the allowance?
                                        |
                                        +-- Yes --> Suppress adjustment
                                        |
                                        +-- No  --> Apply cash sizing,
                                                    then recheck buys

The default policy lets a strategy exempt mandatory sales by pair ID.
With ``round_trip_buys_only=True``, both opens and increases price the
deposit and the prospective redemption of the resulting holding. Actual
reductions bypass the check. The basis-point allowance uses the resulting
position value for a buy and the pre-sale holding value for a sell. When both
caps are set, the smaller dollar allowance applies. Cash sizing can shrink
a buy enough to breach its percentage cap on the second check. The estimate determines
whether to plan the trade. It creates no gas debit in the simulated portfolio.

Worked example
--------------
The offline IPOR strategy fixture publishes entry and exit totals of
400,000,000,000,000 and 40,000,000,000,000 wei. At the table's USD 2,000 per
ETH these cost USD 0.80 and USD 0.08. Opening a USD 200 position therefore
requires a USD 0.88 round-trip allowance. A 30 basis-point limit allows
USD 0.60 and suppresses the deposit. A USD 1 limit allows it. Counting only
entry would understate the capital needed to unwind the position.

See :py:mod:`tradeexecutor.strategy.vault_gas` for the catalogue fields,
supported fee chains and treatment of a missing direction.
"""

import datetime
from decimal import Decimal
from types import MappingProxyType

from eth_defi.chain import CHAIN_GAS_TOKEN_TICKERS

from tradeexecutor.strategy.vault_gas import VaultGasQuote, VaultGasQuoteSnapshot


#: Fixed USD prices per whole native gas token, keyed by the eth-defi ticker.
BACKTEST_NATIVE_TOKEN_USD = MappingProxyType({
    "AVAX": Decimal("25"),
    "BERA": Decimal("2"),
    "BNB": Decimal("600"),
    "CELO": Decimal("0.50"),
    "ETH": Decimal("2000"),
    "HYPE": Decimal("30"),
    "MNT": Decimal("0.75"),
    "MON": Decimal("0.05"),
    "PLUME": Decimal("0.10"),
    "POL": Decimal("0.30"),
    "S": Decimal("0.50"),
    "TAC": Decimal("0.01"),
    "USDC": Decimal("1"),
    "XPL": Decimal("0.50"),
    "xDAI": Decimal("1"),
})


def collect_backtest_vault_gas_quotes(
    timestamp: datetime.datetime,
    chain_ids: set[int],
) -> VaultGasQuoteSnapshot:
    """Build the offline quote snapshot shared by both gas checks in a cycle.

    The timestamp associates these prices with the AlphaModel decision. Each
    quote leaves the per-gas rate unset because the catalogue reference total
    already includes the fee paid per gas unit at the fork block.

    :param timestamp: Naive UTC decision timestamp identifying this snapshot.
    :param chain_ids: Fee chains used by this strategy.
    :return: Cycle snapshot with a fixed USD price by asset so a multi-chain
        route can price its bridge and venue legs independently.
    """
    by_chain = {
        chain_id: VaultGasQuote(BACKTEST_NATIVE_TOKEN_USD.get(CHAIN_GAS_TOKEN_TICKERS[chain_id]), None)
        for chain_id in sorted(chain_ids & CHAIN_GAS_TOKEN_TICKERS.keys())
    }
    return VaultGasQuoteSnapshot(
        timestamp, by_chain, use_reference_costs=True, asset_prices=BACKTEST_NATIVE_TOKEN_USD,
    )
