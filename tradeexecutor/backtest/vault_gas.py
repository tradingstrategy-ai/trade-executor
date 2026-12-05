"""Fixed native-token USD prices for historical vault gas budgets.

Use the published vault JSON's complete entry and exit costs as constant route
assumptions across the replay. Fixed token prices are sufficient for now. They
are illustrative USD values per whole token, so the estimate describes the
modelled cost of the route rather than the fees paid on the decision date.

:py:func:`collect_backtest_vault_gas_quotes` gives strategies an offline input
for :py:meth:`tradeexecutor.strategy.alpha_model.AlphaModel.generate_rebalance_trades_and_triggers`.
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
    """Supply fixed token USD prices and select the published reference costs.

    :param timestamp: Naive UTC decision timestamp identifying this snapshot.
    :param chain_ids: EVM fee chains used by this strategy.
    :return: Cycle snapshot. A chain without a fixed USD price remains unknown.
    """
    by_chain = {
        chain_id: VaultGasQuote(BACKTEST_NATIVE_TOKEN_USD.get(CHAIN_GAS_TOKEN_TICKERS[chain_id]), None)
        for chain_id in sorted(chain_ids & CHAIN_GAS_TOKEN_TICKERS.keys())
    }
    return VaultGasQuoteSnapshot(timestamp, by_chain, use_reference_costs=True)
