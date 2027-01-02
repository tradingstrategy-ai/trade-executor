# Fix plan: stop HyperCore price moves from reserving staff slots

Status on 2 January 2027: implemented on branch `fix/hypercore-slot-retention`, not
merged or deployed. "Today" below describes commit `558dee3f5` (image `v1505`),
which the live Hyper-AI executor runs.

## Problem

On 2 January 2027 Hyper-AI placed a full close for its 16,143.98 USDC position in
Titan Vault. Titan was the top-ranked staff pick, with a score of 47.49. It lost
its slot to vaults that scored between 4.52 and 18.22. The trade paid out 16,010.24
USDC and left 80.72 USDC in the vault, which is the executor's normal withdrawal
margin. The position stays open for that remainder.

Hyper-AI v16 gives staff picks four slots. Before it admits ranked candidates, it
reserves a slot for each holding that it cannot sell in full. It asks
[`PositionManager.can_fully_redeem_hypercore_position()`](../../tradeexecutor/strategy/pandas_trader/position_manager.py),
and that method returned `False` for four holdings whose value had
fallen slightly. They filled all four slots before Titan was considered. The
strategy applies the same check to its six fallback slots, so the fix affects
those too.

## Root cause

1. The executor values every position at the start of the cycle. Slot selection
   runs 4 to 10 minutes later and reads each vault again through
   `HypercoreVaultPricing.check_redemption()`.
2. That check returns `max_redemption`, the lower of the account's live equity
   and the vault's `maxWithdrawable`. Both follow the vault's current value.
3. `can_fully_redeem_hypercore_position()` passes the earlier valuation and the
   new limit to `prepare_hypercore_position_reduction()`, which sets
   `redemption_cap_bound` when the limit is lower, with no tolerance.
4. A bound limit makes `treat_as_full_close` false, so the holding is treated as
   one that cannot be sold in full.

Any fall in value between the two reads therefore looks like a withdrawal
restriction. A vault that lost 0.001 USDC keeps its slot, and a vault that was
flat or rose can lose it. Rounding alone is enough: on 29 December Titan was
valued at 15986.388238000001 and the limit was 15986.388238.

The recorder database `state/hyper-ai-record.duckdb` holds these checks for the
2 January decision. Every one has `can_redeem: true`.

| Vault | Score | Valuation at 02:46 UTC, USDC | Limit at 02:52 UTC, USDC | Fall | Treated as fully redeemable |
| --- | ---: | ---: | ---: | ---: | --- |
| Titan Vault | 47.49 | 16,143.979876 | 16,143.979876 | 0 | Yes, so it could be dropped |
| FuturAI Labs - High Sharpe, Medium Volatility | 18.22 | 14,841.458708 | 14,834.020432 | 0.050% | No |
| BitRocket | 13.87 | 18.628504 | 18.627524 | 0.005% | No |
| Buyback Spread Engine | 13.70 | 32.246209 | 32.097275 | 0.462% | No |
| FuturAI Labs - High Sharpe, Low Volatility | 4.52 | 15,914.724212 | 15,910.639832 | 0.026% | No |

### Decisions affected

In each case FuturAI Low Volatility kept a slot although another holding scored
higher. This is the fault if the limits below were not real restrictions, which
[the recorder cannot confirm](#expected-effect-on-the-recorded-decisions).

| Decision, UTC | Sold despite a higher score | Proceeds, USDC | Bought into FuturAI Low Volatility, USDC |
| --- | --- | ---: | ---: |
| 29 December 2026 00:00 | BitRocket, score 12.29 against 7.19 | 3,696 | 11,263 |
| 31 December 2026 18:41 | Buyback Spread Engine, score 13.81 against 5.79 | 5,975 | 4,683 |
| 2 January 2027 00:00 | Titan Vault, score 47.49 against 4.52 | 16,010 | 0 |

The rule dates from the first v16 module on 23 November 2026. Strategies
[#138](https://github.com/tradingstrategy-ai/strategies/pull/138) moved it into
the executor without changing it. Backtests do not show the fault, because they
have no delay between the valuation and the limit.

## Fix

Keep today's rule, and add one way to pass: release the slot when the vault's own
reply shows that the whole balance can be withdrawn.

Hyperliquid's `vaultDetails` reply contains both numbers that this needs, read at
the same moment: `maxWithdrawable` and the account's own entry in `followers`.
The pinned eth-defi revision `84e570c2a` already parses both.

1. Add an optional `follower_equity` field to `VaultInfoSnapshot` in
   [`redemption.py`](../../tradeexecutor/strategy/redemption.py).
2. In `HypercoreVaultPricing.check_redemption()`, fill it from the entry in
   `info.followers` whose `user` is the Safe. Compare addresses in lower case.
   Round the balance down to six decimals, `HYPERCORE_USDC_QUANTUM`, before it
   becomes a float. Leave it as `None` when there is no such entry.
3. In `can_fully_redeem_hypercore_position()`, return true when today's rule
   does, or when `can_redeem` is true, both values are known, the balance is
   positive and the limit covers it:

   ```python
   max_withdrawable >= follower_equity > 0
   ```

   The rounding in step 2 matches the replies described below, where
   `maxWithdrawable` has six decimals and the balance has more. A limit that is
   0.000001 USDC lower does not pass.

There is no tolerance for price moves, because both numbers come from one reply.
The API does not document this. It is what the sampled replies show:

On 2 January 2027, between 09:42 and 10:03 UTC, I read `vaultDetails` for 17
vaults in which the Hyper-AI Safe has a balance, from 6 to 15,907 USDC. In all
17 the Safe was listed, and `maxWithdrawable` equalled its balance rounded down to
six decimals. The list normally stops at 100 followers. One reply had 101, and the
smallest balance in it was ours, so the API appears to add the requested account.
That is an inference, which is why a missing entry keeps today's behaviour.

### What does not change

| Case | Result |
| --- | --- |
| Locked up, no liquidity, no equity reply, or pending settlement | Keeps its slot |
| The limit is below the balance, by any amount above rounding | Today's rule decides |
| The Safe is not in `followers` | Today's rule decides |
| Backtest, replay with `market_data_source`, or `simulate` | Today's rule decides, as these have no `follower_equity` |
| Selling, sizing and accounting | Not touched |

### What a free slot means

A free slot means that the strategy may leave a vault out of its target. It does
not mean that the position will disappear. A HyperCore close leaves the larger of
0.5% and 6.50 USDC behind, and a residual above 8 USDC stays open as
`pending_retry`. Hyper-AI can therefore hold more than four staff positions, as it
does today after a normal close. This plan keeps that meaning.

It also applies to an unlocked holding of 8 USDC or less, which the executor cannot
close at all. Such a holding stays open but gives up its slot. Otherwise a few dollars could
again exclude a top-ranked vault, which is the fault this plan fixes. Today the
result for such a holding depends on whether its value fell.

### Alternatives not chosen

- **Allow the 0.5% withdrawal margin between the valuation and the limit.** It is
  too small: on 29 December Buyback Spread Engine fell 0.541% between the two
  reads, from 5,624.203657 to 5,593.773564 USDC. It would also hide a real limit
  of the same size.
- **Compare the limit with the separate `userVaultEquities` read.** That call comes
  a moment later, so the vault can move between the two and a tolerance is needed
  again.
- **Change `prepare_hypercore_position_reduction()`.** The sell path in
  `AlphaModel` also uses it, to decide how much cash a withdrawal can safely fund
  in the same cycle. There the strict comparison is deliberate.
- **Value the positions again just before slot selection.** It shortens the gap
  but does not remove it, and it changes the equity used for sizing.

## Recorder

Today the recorder cannot show whether a limit was real. Add two fields to
`PositionManager.record_vault_redemption_check()`:

- `follower_equity`: the balance from the `vaultDetails` reply, or null.
- `fully_redeemable`: the answer given to slot selection. It is false for a
  pending or refused holding, and null for the alpha model's own checks, which do
  not ask this question.

Keep `treat_as_full_close` and `redemption_cap_bound`. They describe the sell that
today's rule would plan at slot selection, and can now differ from
`fully_redeemable`. Say so in the
[recorder guide](../strategy-input-recorder.md#reconcile-vault-decisions). The
recorder stores JSON, so nothing needs migrating.

## Tests

Add one parametrised test to
[`test_hypercore_tradeability.py`](../../tests/hyperliquid/test_hypercore_tradeability.py).
Use a real position and the real `check_redemption()`, and replace only the two API
replies. Extend the `_make_info()` helper so that it accepts followers.

"User equity" is the separate `userVaultEquities` reply. All amounts are in USDC.

| Case | Valuation | User equity | `follower_equity` | `maxWithdrawable` | Today | After |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| FuturAI Medium fell, 2 January | 14,841.458708 | 14,834.020432 | 14,834.0204325 | 14,834.020432 | Keeps slot | Releases |
| Buyback fell between all reads, 29 December | 5,624.203657 | 5,593.773564 | 5,594.3980235 | 5,594.398023 | Keeps slot | Releases |
| Rounding only, Titan on 29 December | 15,986.388238000001 | 15,986.388238 | 15,986.3882385 | 15,986.388238 | Keeps slot | Releases |
| Balance that a float would round up | 10,001 | 10,000.999999 | 10,000.9999999999999 | 10,000.999999 | Keeps slot | Releases |
| Holding too small to close | 8.01 | 8 | 8 | 8 | Keeps slot | Releases |
| Real limit, far below the balance | 10,000 | 10,000 | 10,000 | 7,000 | Keeps slot | Keeps slot |
| Real limit, one unit below the balance | 10,000 | 10,000 | 10,000 | 9,999.999999 | Keeps slot | Keeps slot |
| Value fell and the Safe is not listed | 10,000 | 9,990 | None | 9,990 | Keeps slot | Keeps slot |
| Value fell and the Safe is listed with no balance | 10,000 | 9,990 | 0 | 9,990 | Keeps slot | Keeps slot |
| Value fell during a lock-up | 10,000 | 9,990 | 9,990 | 9,990 | Keeps slot | Keeps slot |

- In the first three rows the valuations and limits are recorded values. The
  recorder did not store follower balances, so the last decimal is made up. It did
  not store user equity either: the Buyback value is known because it was the lower
  of the two, and the other two are assumed.
- Before each new assertion, assert that today's plan has
  `redemption_cap_bound is True` and `treat_as_full_close is False` for every case
  that reaches it. This proves that the case shows the fault.
- For the rounding case, use a quantity of 14,002 and a price of
  1.1417217710327097. Many other pairs give the same valuation but do not show the
  fault, for example 13,002 and 1.229533013228734.
- Check that today's rule still passes on its own: a position valued at 40 USDC with
  a limit of 40 and a balance of 50 gives up its slot, as it does today.
- Check that the new field survives saving and loading, and that a state file
  without it still loads.
- Backtests and replays have no API reply at all. The recorder test below already
  uses such results with a known limit. Add one with an unknown limit, and check
  that both keep today's answer.
- Extend `test_recorder_keeps_sizing_reads_and_redemption_checks_in_order()` with a
  reply where `fully_redeemable` and `redemption_cap_bound` are both true. Update
  its exact comparison of the pending-settlement row.
- Run the existing HyperCore tradeability, accounting and recorder tests. Also run
  `test_alpha_model_preserves_full_close_flag_with_capped_hypercore_funding()` and
  `test_alpha_model_uses_capped_hypercore_cash_release_for_buy_checks()` in
  `tests/test_rebalance.py`, and
  `test_tiny_close_is_expired_before_execution()` in
  `tests/hyperliquid/test_hypercore_withdrawal_containment.py`, to show that
  selling is unchanged.

A v16 backtest comparison is not needed. `follower_equity` is filled only in the
live branch of `check_redemption()`, so a backtest cannot reach the new condition.
The cases without an API reply cover that path.

## Expected effect on the recorded decisions

Each row applies the corrected rule to that decision's own recorded scores and
holdings. The rows do not form one continuous simulation.

| Decision | Staff picks made | Staff picks with the fix |
| --- | --- | --- |
| 25 December | Titan, Buyback, FuturAI Low, BitRocket | The same |
| 27 December | Titan, FuturAI Medium, Buyback, BitRocket | The same |
| 29 December | Titan, FuturAI Medium, Buyback, FuturAI Low | Titan, FuturAI Medium, Buyback, BitRocket |
| 31 December | Titan, FuturAI Medium, BitRocket, FuturAI Low | Titan, FuturAI Medium, Buyback, BitRocket |
| 2 January | FuturAI Medium, BitRocket, Buyback, FuturAI Low | Titan, FuturAI Medium, BitRocket, Buyback |

The result depends on two assumptions that the recorder cannot confirm:

- **The limits were not real.** `follower_equity` was not stored. The 17 readings on
  2 January support the assumption.
- **Two vaults that Hyper-AI does not hold were closed to it.** `0x490af7d4…` and
  `0xc3b1bf1f…` scored high enough to be picked. The recorder shows that both were
  refused at every decision from 21 to 27 December, because the leader's share was
  too low. From 29 December the slots were full, so they were not checked. If one
  had been open, it would have taken a slot from the lowest-scoring pick.

## Rollout

The next decision slot is 4 January 2027 at 00:00 UTC, and trades usually start
between 02:35 and 02:55. Each step needs the operator's approval.

1. Merge the pull request after CI passes, and release a new image.
2. Update only `hyper-ai`, outside a decision cycle, with the
   [production image procedure](https://github.com/tradingstrategy-ai/strategies/blob/master/AGENTS.md#updating-a-production-executor-image).
   The state file needs no migration.
3. After the next decision, read its `vault_redemption_check` rows with
   `caller: slot_selection` and `can_redeem: true`. Where the limit matches
   `follower_equity`, `fully_redeemable` should be true even if
   `redemption_cap_bound` is true. In these rows a null `follower_equity` means that
   the fix did not apply to that vault, so investigate it. It is normal in rows that
   were refused or skipped.
4. Compare `retained_slot_ids` and `staff_core_ids` in the state with the scores,
   and check the proceeds and residual of each close.

If the release is not ready in time, the operator decides whether to let the
4 January decision run on `v1505`. It could drop a top-ranked vault again.

The fix does not move funds by itself. At the next decision the strategy will
probably sell FuturAI Low Volatility, about 15,900 USDC, and buy the higher-ranked
vaults again. Do not reverse the earlier trades by hand.

## What this does not fix

- A holding that is locked up still takes a slot, even a small leftover, and four of
  them could still exclude a higher-ranked vault. That is a strategy decision.
- The strategy has no limit per manager. About 65% of Hyper-AI was with FuturAI on
  2 January. This fix is expected to reduce that, but does not cap it.

## Review

Codex CLI reviewed this plan twice with `gpt-6.3-astra` on 2 January 2027.

1. It confirmed the root cause and rejected the first draft. That draft allowed a
   0.5% tolerance, which could hide a real limit, and its fallback changed
   backtests. Codex pointed to the balance in the `vaultDetails` reply.
2. It found the new comparison sound and asked for stricter rounding, a test case
   that is certain to show the fault, and a decision on holdings of 8 USDC or less.
   All are included. For the small holdings it suggested keeping the slot or
   accepting the release. This plan accepts the release.

It also reviewed the implementation on the same day. It found the backtest scope
unchanged and asked for three corrections: round the balance before it becomes a
float, state more exactly when `fully_redeemable` differs from the planned sale, and
cover a zero balance and older state files in the tests. All are included.

Codex ran no tests and had no access to the production recorder.
