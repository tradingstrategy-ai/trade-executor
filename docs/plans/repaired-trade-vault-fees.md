# Fix plan: ignore repaired trades when calculating vault fees

Status on 1 January 2027: implemented, not released. "Today" below describes
the code before this change, at commit `19b72480d` (image `v1502`).

## Problem

On 1 January 2027 at 00:12:43 UTC the DeFi Ecosystem executor
(`defi-ecosystem-vault`, image `v1502`) stopped during cycle #9 with:

```
File "tradeexecutor/ethereum/cctp/planner.py", line 371, in inject_cctp_bridge_trades
File "tradeexecutor/backtest/vault_fees.py", line 157, in calculate_vault_fees
File "tradeexecutor/backtest/vault_fees.py", line 89, in remaining_basis
TypeError: unsupported operand type(s) for /: 'NoneType' and 'int'
```

The cycle was planning a partial sale of the HyperCore vault Bunny. It stopped
before execution, so none of its trades were sent: the saved state ends with the
previous cycle's trade #144. The same error
returns on every cycle that sells Bunny or PF1, so a restart does not fix it.

## Root cause

1. On 29 December 2026 the operator ran `repair` after
   [strategies issue 155](https://github.com/tradingstrategy-ai/strategies/issues/155).
   It cancelled the planned Bunny purchase, trade #121, through
   `repair_tx_missing()` in [`repair.py`](../../tradeexecutor/state/repair.py).
2. That function sets `executed_at`, `repaired_at` and a zero
   `executed_quantity`. It leaves `executed_price` as `None`, because nothing
   was bought. `_repair_trade_accounting()` does the same for failed trades.
3. `TradeExecution.is_success()` only checks `executed_at`, so
   `get_successful_trades()` returns the repaired purchase.
4. `remaining_basis()` in
   [`vault_fees.py`](../../tradeexecutor/backtest/vault_fees.py) divides the
   price of every successful buy, and fails on `None`.

The cycles on 30 and 31 December succeeded because neither sold a HyperCore
vault.

## Fix

Skip trades that moved no shares in `remaining_basis()`:

```python
shares = abs(trade.get_position_quantity())
if shares == 0:
    continue
```

`get_position_quantity()` already returns zero for both the repaired trade and
the counter-trade that `repair` adds. The function derives principal and holding
time from that quantity, so a zero contributes nothing to either. Skipping it
leaves every result that the function can calculate today unchanged.

A purchase with a positive quantity and no price still fails. Skipping that one
would drop real principal and overstate the fee.

Checking the quantity is better than checking `is_repaired()`. The
counter-trade is not itself marked repaired. When a position's first purchase
was repaired, its counter-trade would fail the `Reduction without acquisition`
assertion in the same loop.

The fix reads existing state correctly, so the live state file needs no edit.

### Alternatives not chosen

- **Exclude repaired trades in `is_success()` or `get_successful_trades()`.**
  `is_success()` has about 90 callers, including the repair code, which
  requires a repaired trade to count as finished.
- **Save a price on the repaired trade.** It would record a price at which
  nothing was traded, and would not help the states already saved.

### Cleanup in the same change

- `repair_tx_missing()` and `_repair_trade_accounting()` contained the same
  bookkeeping. Both now call `_mark_trade_repaired()`, with the same result.
- The docstrings of `is_success()`, `is_failed()` and `get_successful_trades()`
  were wrong or hid that repaired trades are included. They now say so, as does
  [state persistence](../state-persistence.md#repaired-trades).

## Other code paths

I searched `tradeexecutor/` for readers of `executed_price` and for callers of
`is_success()` and `get_successful_trades()`. I then ran the suspects on a
state with two positions: one with a purchase and a repaired top-up, and one
whose only purchase was repaired. A control run with the same trades executed
normally separated this fault from limits of the test data.

Affected by the same fault, and fixed by this change because they call
`remaining_basis()`:

| Code path | Effect today |
| --- | --- |
| `inject_cctp_bridge_trades()`, sale of a HyperCore vault | Stops the live loop |
| `BacktestPricing.get_sell_price()`, which also values open positions | Stops a backtest or replay that starts from a state with a repaired purchase |
| `BacktestExecution`, direct withdrawals and withdrawal requests | The same |
| `BacktestExecution`, settlement of a queued withdrawal | The same, through the price it quotes. The fee itself uses the basis saved with the request, when there is one |

These stages of a live sale passed the probe or were read through to the end,
and need no change: valuation, sale sizing, settlement, share price, profit,
statistics and account checks. They either use the zero quantity or never read
the price. Some statistics count the repaired trades, as listed below.

Affected in reports only, and not changed here:

| Code path | Effect today |
| --- | --- |
| `calculate_position_timeline()` | Raises `NotImplementedError` for a trade of zero shares |
| `display_vault_position_table()` | Raises `RuntimeError` when a position's first purchase was repaired |
| `get_position_hover_text()` | Fails when a position's first purchase was repaired |
| `analyse_trading_fees()` | Raises `AssertionError`, because `get_fees_paid()` does not accept the repaired status. The zero value of the counter-trade would then cause a division by zero |
| `display_vault_position_table()`, `summarise_native_vault_fees()`, `calculate_yield_metrics()` and the trade analysis | Complete, but count repaired trades or their counter-trades as real ones |
| Saved statistics and key metrics (`statistics/core.py`, `statistics/key_metric.py`) | Complete, but include both in the trade counts and can show a repair as the last trade |

None of these can stop trading. Charts shown on the website go through
`renderer.py`, which returns the error as the chart's result. Each report needs
a decision about how to show a trade that never happened, so they belong in a
separate change.

One related defect has a different cause. `open_missing_spot_position_direct()`
in [`account_correction.py`](../../tradeexecutor/strategy/account_correction.py)
records a purchase with a real quantity and no executed price, which
`remaining_basis()` cannot use. It cannot stop the live planner, because
HyperCore positions are reconstructed by another function that does save a
price. It could stop a replay that starts from such a state. The fix there is to
save the price, not to skip the trade.

The planner calls the fee calculation only when the universe has bridge routes.
Hyper-AI has none, so it is not affected. Lighter pools do not take this branch
in live trading. The automatic recovery of a rejected HyperCore deposit refuses
a deposit that was funded through the bridge, so it does not create these
records on the affected vaults.

## Test

One test in
[`test_hypercore_cctp_funding.py`](../../tests/backtest/test_hypercore_cctp_funding.py),
which already builds a bridged HyperCore vault with real state and no network
access. It follows the incident:

1. Bridge 800 USDC to HyperEVM and buy 600 shares of a vault with a 10%
   performance fee at 1.00 USD.
2. Plan a 100 USDC top-up, cancel it with `repair_tx_missing()`, and reload the
   state from JSON as a restart does. Check that the top-up counts as
   successful, has no executed price, and leaves the position at 600 shares.
3. Plan a sale of 300 shares at 1.20 USD through `inject_cctp_bridge_trades()`.
   The bridge-back must be 354 USDC: 360 gross, less 10% of the 60 profit.

Without the fix, the test fails with the incident's `TypeError`.

## Rollout

1. Merge, release and verify the image.
2. Back up the state and restart `defi-ecosystem-vault` on the new image,
   following the strategies repository's
   [image update procedure](https://github.com/tradingstrategy-ai/strategies/blob/master/AGENTS.md#updating-a-production-executor-image).
3. Confirm that the next cycle that sells a HyperCore vault completes.

Until then, `repair` on a vault that bridges funds to HyperCore can create the
same records. A companion pull request adds this warning to the
[refused mint runbook](https://github.com/tradingstrategy-ai/strategies/blob/master/docs/runbooks/lighter-refused-pool-mint-recovery.md).

## Review outcomes

Codex (`gpt-6.3-astra`) reviewed this plan, and then the implementation, on
1 January 2027. Both reviews agreed with the code change, the test and the 354
USDC figure. They asked for narrower claims about fees and more entries in the
lists of affected code paths, which are applied above. The plan review
recommended against widening this fix to the reports.
