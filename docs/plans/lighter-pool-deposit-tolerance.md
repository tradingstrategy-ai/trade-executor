# Fix plan: size Lighter pool buys with a price tolerance and skip a rejected buy

Status on 29 December 2026: implemented, not released. Tracks
[strategies issue 155](https://github.com/tradingstrategy-ai/strategies/issues/155).
"Today" and "current" below describe the code before this change.
[Review outcomes](#review-outcomes) lists the review findings that were not
applied.

## Problem

On 29 December 2026 at 00:51 UTC the DeFi Ecosystem executor
(`defi-ecosystem-vault`, image `v1500`) stopped during cycle #7. Lighter
rejected the purchase of Steady Wealth Builder pool shares in trade #119 with
`{"code": 21301, "message": "not enough collateral"}`, and
`LighterPoolRouting._run_operation()` raised `VaultRequestInvariantViolation`,
which ends the live loop. The rejection is saved on the trade, so a restart
stops at the same place.

## Root cause

A Lighter pool mint states a number of raw shares. It cannot state a maximum
USDC price. `eth_defi.lighter.execution.prepare_pool_amount()` says so in its
docstring: "Monetary values are estimates: mint/burn signatures carry only
share amounts."

`LighterPoolRouting._advance_buy()` in
[`lighter_pool_routing.py`](../../tradeexecutor/ethereum/lighter/lighter_pool_routing.py)
sizes the mint from the whole budget:

```python
return prepare_pool_deposit(executor, pool_index, min(trade.planned_reserve, equity.available_balance))
```

`prepare_pool_amount()` then divides that budget by the current share value
and rounds down to whole shares. The only spare collateral is the rounding
remainder, which is less than the value of one raw share.

| Trade #119 | Value |
|---|---|
| Budget and available collateral | 53.563791 USDC |
| Signed shares | 28,291 |
| Highest affordable share value | 0.00189332 USDC |
| Spare collateral | under 0.002 USDC, or 0.0035% |

The pool trades perpetual futures, so its share value changes continuously. A
rise of more than 0.0035% between the sizing read and the sequencer executing
the mint makes the same shares cost more than the account holds. The pool's
published share value moved by up to 0.2% a day in the preceding week.

Confirmed: the sizing code, the signed share amount and Lighter's rejection.
Inferred: that the share value rose in those two seconds. Lighter does not
report the value it executed against, which is why this plan also records the
sizing inputs.

A second fault turned one failed purchase into a stopped strategy: a rejected
mint is treated as an accounting invariant failure, although Lighter refused
it outright and nothing moved after the deposit.

## Scope

In this change:

1. A price tolerance for Lighter pool purchases: a documented module constant
   of 0.5%, used as a function default argument.
2. Saved and logged sizing details for every pool mint, so the tolerance can
   be checked against observed share-value movement.
3. A mint that Lighter refuses skips that position for the cycle, as a
   rejected HyperCore deposit already does. The executor keeps running.
4. `repair` and `correct-accounts` can both resolve a saved refused mint such
   as trade #119.

Not in this change:

- A CLI option, environment variable or strategy parameter for the tolerance.
- Retrying a rejected mint with a fresh size in the same cycle. The next
  decision cycle plans the buy again.
- Returning the skipped purchase's USDC from Lighter to the Safe.
- Any change to rejected burns or withdrawals, which still halt, or to
  `web3-ethereum-defi`.

## Design

### Tolerance constant

The tolerance is a sizing allowance: the fraction by which the purchase
budget is reduced before it is converted to shares. It is a protocol default
in code, as [strategy parameters](../strategy-parameters.md) prescribes for
protocol constants: "code constants, with sensible defaults in the functions
that use them".

In `lighter_pool_routing.py`:

```python
#: Fraction of a pool purchase budget left unspent when sizing the mint.
#:
#: A mint signs a share count, not a USDC amount, so a rise in the pool's
#: share value before the sequencer executes it makes the mint cost more.
#: ... (incident, how to judge the value from the saved mint_sizing records)
DEFAULT_LIGHTER_POOL_DEPOSIT_TOLERANCE = Decimal("0.005")
```

It is the default of two arguments:

- `LighterPoolRouting.__init__(..., deposit_tolerance: Decimal = DEFAULT_LIGHTER_POOL_DEPOSIT_TOLERANCE)`,
  stored as `self.deposit_tolerance`. The constructor requires a finite
  `Decimal` from `0` to `0.05` inclusive; check `is_finite()` first.
- `calculate_lighter_pool_mint_budget(budget, reserve, tolerance=DEFAULT_LIGHTER_POOL_DEPOSIT_TOLERANCE)`,
  described under [Sizing](#sizing).

`0` gives the current behaviour and is what tests use to force a rejection.
The 5% ceiling is a chosen guard against a value entered as a percentage.

No caller passes the argument in production. `create_lighter_pool_adapter()`
and the settlement sweep's `_resolve_lighter_pool_trade()` both build
`LighterPoolRouting` without it, so live trading and resumed trades use the
same default. Changing the value is a code change and a release.

### Sizing

In the `collateral_credited` phase of `_advance_buy()`, the `prepare` callback
becomes:

1. Read the account with `fetch_execution_account()` and the pool with
   `fetch_pool_state()`.
2. `budget = min(trade.planned_reserve, equity.available_balance)`, as now.
3. Run `check_lighter_pool_mint()`. If the pool cannot take the purchase,
   raise `LighterMintNotPossible`, which the buy phase turns into a skip.
4. `sized = calculate_lighter_pool_mint_budget(budget, trade.reserve_currency, self.deposit_tolerance)`.
5. Size with upstream `prepare_pool_amount()` and sign with
   `executor.prepare("mint_shares", …)`. These are the two steps inside
   `prepare_pool_deposit()`. Calling them directly makes the check, the sizing
   and the saved share value use one pool read, so a pool that fills up
   between two reads cannot halt the executor.
6. Save the sizing record described below, including the signed share count.

`calculate_lighter_pool_mint_budget()` is a new module-level function. It
returns `budget * (1 - tolerance)` rounded down to whole USDC units with the
reserve currency's `convert_to_raw_amount()` and `convert_to_decimal()`, as
`Portfolio.plan_lighter_idle_funding()` does. The
[checks before funding](#checks-before-funding) call the same function, so
the two cannot round differently.

The record is saved by the next checkpoint, which the upstream `submit()`
makes before it posts the operation.

The tolerance applies only when a fresh mint is prepared: when the trade has
no saved mint, or a saved one that was never sent (stage `prepared`). A saved
mint that was submitted, has an unknown outcome or is confirmed keeps its
signed share count.

With the default, trade #119 would have been sized at 53.295972 USDC, a
reduction of 0.267819 USDC. The mint would then be rejected only if the share
value rose by more than 0.5025% before execution. What is left unspent after
a mint depends on the price at execution and on rounding to whole shares, so
it is not exactly the reduction.

The unspent USDC needs no new accounting. `invested_usdc` is already measured
as the fall in account collateral, `finalise_trade()` books that as the
executed reserve, and `refresh_lighter_idle_collateral()` records the
remainder as idle collateral, which a later pool buy can consume through
`Portfolio.plan_lighter_idle_funding()`.

### Checks before funding

Two conditions make a funded mint impossible, and upstream reports both with
an assertion after the Safe deposit has moved USDC to Lighter:

- The reduced budget buys zero shares.
- The pool has room for fewer shares than the mint needs. The current check
  refuses only a pool with no room at all.

`check_trade_before_execution()` already reads the pool before cash is
reserved. Extend it to compute
`sized = calculate_lighter_pool_mint_budget(trade.planned_reserve, trade.reserve_currency, self.deposit_tolerance)`
and `shares = floor(sized / pool.share_value)`, and to refuse the buy when
`shares` is zero or exceeds `get_lighter_pool_mint_capacity(pool)`. The
message names the figures. The trade then expires with nothing moved.

The check must use the rounded budget. A budget of 0.001005 USDC gives
0.000999975 USDC before rounding and 0.000999 USDC after it. Against a share
worth 0.0009995 USDC, the unrounded figure passes and the mint then sizes to
zero shares.

Either condition can still arise after the check, while the deposit is being
credited. The router therefore repeats the check when it sizes the mint, as
described under [Sizing](#sizing). A failure there is skipped in the same way
as a refused mint; see [Skipping a refused mint](#skipping-a-refused-mint).

### Sizing record and logging

The record lives on the trade, in the existing
`trade.other_data["lighter_pool"]` evidence dict, and is saved by the existing
checkpoints. This follows [state persistence](../state-persistence.md): no new
store. The sizing and result records are diagnostic only.

`data["mint_sizing"]`, written between signing and submission. It uses only
values already in hand, so it adds no request and no delay before the mint is
sent. Decimals are stored as strings, like the other fields of this dict.

| Field | Meaning |
|---|---|
| `observed_at` | Naive UTC time the mint was sized, ISO 8601 |
| `tolerance` | Tolerance applied, as a fraction |
| `budget_usdc` | Budget before the tolerance |
| `sized_usdc` | Amount passed to `prepare_pool_amount()` |
| `available_balance` | Account available balance at sizing |
| `shares` | Raw shares signed |
| `sizing_share_value` | The pool share value used for sizing |
| `affordable_share_value` | `available_balance / shares` |
| `pool_equity_usdc`, `pool_total_shares` | Size of the pool in the same read |

`sizing_share_value` is the reference for measuring drift.
`affordable_share_value` is the highest execution price at which Lighter
accepts the mint.

`data["mint_result"]`, written after the shares are confirmed, in the same
block that sets `executed_shares` and `invested_usdc`:

| Field | Meaning |
|---|---|
| `paid_share_value` | `invested_usdc / shares` |
| `share_value_drift` | `paid_share_value / sizing_share_value - 1` |
| `budget_unspent_usdc` | `budget_usdc - invested_usdc` |
| `collateral_after_usdc` | Whole account collateral after the mint |
| `pool_share_value_after` | USDC per raw share from a pool read after the mint |

`share_value_drift` is the figure to compare with the tolerance.

`pool_share_value_after` comes from one `fetch_pool_state()` call. It is best
effort: if the call fails, log a warning and save the record without it.

A trade that completes without `mint_sizing`, because its mint was prepared
by an earlier release, gets a `mint_result` without `share_value_drift` and
`budget_unspent_usdc`. Never rebuild a missing sizing record from a later
price.

`data["mint_rejection"]` is described in the next section. Log one `INFO`
line at sizing and one at completion with the record's fields, and a
`WARNING` with the sizing and rejection figures when a mint is skipped. The
numbers must be in the log text itself, because production diagnosis starts
from `docker compose logs`.

### Skipping a refused mint

The framework already continues a sequential batch when a venue refuses a
deposit and the router leaves the trade repaired:
`EthereumExecution._execute_trades_sequentially()` with
`HypercoreVaultRouting.recover_failed_trade()` and
`repair_rejected_hypercore_deposit()` in
[`repair.py`](../../tradeexecutor/state/repair.py). The Lighter path reuses
the same accounting helpers, with two differences:

- The money is not returned to the Safe. It is already Lighter collateral,
  which the executor accounts for as idle collateral inside net asset value
  and which a later pool buy spends.
- The trade goes from `vault_settlement_pending` straight to `repaired`. It
  is never marked failed, so its position is never frozen and the batch loop
  simply moves on. `TradeExecution.get_status()` already ranks `repaired`
  above the pending marker.

**What counts as refused.** Only these two cases. Every other failure keeps
today's behaviour and halts.

| Case | Evidence |
|---|---|
| Lighter refused the submitted mint | The saved mint operation has stage `rejected` and its receipt code is in `LIGHTER_SKIPPABLE_MINT_REJECTION_CODES`, which starts as `{21301}` |
| The mint cannot be prepared | The router's own check during sizing found zero shares, too little room in the pool, or a pool closed to deposits. Nothing was signed |

Upstream records stage `rejected` for any unsuccessful submission response,
including an invalid nonce, so the stage alone is not enough. Other codes are
added to the set only after they have been observed and understood. An
uncertain outcome is stage `unknown` and is never skipped.

The second case is decided by the router, not by catching an upstream
assertion: upstream's assertions do not separate zero shares from a share
count outside the signer's range, and an unrelated assertion must stay
fatal. An upstream assertion that still fires halts as today, and the restart
runs the router's check again.

**Evidence is saved with the decision.** When `_advance_buy()` decides either
case, it writes `data["mint_rejection"]` and sets the new phase
`LighterPoolPhase.mint_rejected` in one checkpoint. A restart at that point
therefore has what it needs to classify the trade again. For the second case
it also removes any earlier unsent mint, of stage `prepared`, from
`data["operations"]`; today that operation is discarded only in a local
variable.

`mint_rejection` holds: `observed_at`; the case; the receipt's code and
message, or the router's reason with the share count and pool capacity; the
account's collateral and shares; the trade's `planned_reserve`, `deposit_usdc`
and idle allocation; and, best effort, the pool's share value read again with
`required_usdc = shares * share_value`. The funding figures are recorded here
because the repair sets `planned_reserve` to zero. Trade #119 has no such
record, because it was saved by the current release: the resolver writes one
from the saved operation.

**Custody check.** Before anything is changed, read the account through the
public endpoint and require all of these. If any fails, raise
`VaultRequestInvariantViolation` as today.

- The trade's saved pool, account and Safe match the configured pool account,
  and a saved mint operation is of kind `mint_shares` for that pool and
  account. The saved evidence holds no independent API key index, so the key
  is not checked.
- The saved `collateral_credited` equals `collateral_before + deposit_usdc`
  within `LIGHTER_COLLATERAL_TOLERANCE`. The router records the first
  collateral reading that is at least the expected credit, so this is what
  catches an unexpected deposit that arrived at the same time.
- The account's collateral equals `collateral_credited`, within the same
  tolerance in both directions. Less means the mint may have executed; more
  is unexplained money that must not enter net asset value by this route.
- The account holds exactly the saved `shares_before` shares of the pool.
- The trade still carries its funding: the retained allocation plus the idle
  allocation equals the original budget, and `deposit_usdc` equals the
  retained allocation. A failed trade whose allocation was already refunded
  is not accepted, because its USDC would otherwise be counted twice.
- No other Lighter pool trade is unresolved.

**One resolver.** `resolve_refused_lighter_pool_mint()` is new, in
`lighter_pool_routing.py`. Live execution, the settlement sweep, `repair` and
`correct-accounts` all call it.

The new balance is read before the trade is repaired, because a repaired trade
without it would leave the USDC out of net asset value:

1. Run the classification and the custody check.
2. Call `refresh_lighter_idle_collateral(…, resolving=trade)`. The new argument
   lets this one unfinished trade through the check that otherwise refuses a
   pending pool trade. Mark the observation invalid again until step 4 is
   done, because the USDC would otherwise count twice.
3. Require that the balance equals `collateral_credited` within
   `LIGHTER_COLLATERAL_TOLERANCE`. The account may have changed since step 1.
4. Write `data["mint_rejection"]` unless one exists, call
   `repair_rejected_lighter_pool_mint()` and mark the observation valid.
5. Save through the caller's persistence callback.

If a step before 4 fails, the trade stays pending and the observation stays
invalid, so no net asset value is published. Live execution and the sweep try
again after a failed read, and halt if the account does not match.

`repair_rejected_lighter_pool_mint()` is a new state-only function in
`repair.py`, modelled on `repair_rejected_hypercore_deposit()`:

- It accepts a Lighter pool buy that is `vault_settlement_pending` or
  `failed`.
- It makes the counter-trade with
  `_repair_trade_accounting(portfolio, trade, reserve_credit=Decimal(0))`.
  Nothing is credited to reserves.
- It clears the trade's own `reserve_currency_allocated` or
  `bridge_currency_allocated`, the pending marker and the
  `retain_reserve_allocation_on_failure` marker. It does not release the
  bridge position's allocated capital: that USDC left the Ethereum Safe, and
  releasing it would count the money twice.
- If the position is frozen, it unfreezes it with
  `unfreeze_position(..., allow_unfunded_plans=True)`, after checking that the
  position has no other unresolved trade. It checks membership first, because
  `unfreeze_position()` deletes from `frozen_positions` unconditionally and
  trade #119's position is open, not frozen.
- If the position holds no shares, it first expires the position's other
  untouched plans, as classified by `_is_unfunded_planned_trade()`, and then
  closes the position. Without this, a later buy of the same pool in the
  batch would execute against a closed position. Position #59 keeps its
  42,451 shares and their cost.

The new idle collateral observation equals the account's whole
collateral, which includes the skipped purchase's USDC, so the skip moves
value from the bridge or reserve into idle collateral and leaves net asset
value unchanged.

**A required change to shared code.** `make_counter_trade()` calls
`Portfolio.create_trade()`, which calls `calculate_total_equity()` to fill
`portfolio_value_at_creation`. That raises while the Lighter collateral
observation is invalid, which would also block the repair of an unrelated
trade. In `create_trade()`, leave the value unset for a `TradeType.repair`
trade when `has_incomplete_lighter_valuation()` is true. Net asset value
publication keeps its guard.

**Entry points.**

- `_advance_buy()`: on either refused case it saves the evidence and the
  `mint_rejected` phase, as described above. `_run_operation()` is unchanged,
  so rejected burns and withdrawals still halt.
- `finalise_trade()`: for phase `mint_rejected` it calls the resolver, before
  its existing branch for an incomplete phase.
- `advance_trade()` returns `True` for phase `mint_rejected`, because no phase
  remains. `resume_pending_trade()` returns `True` for a repaired trade, so
  the settlement sweep counts it as resolved and saves it.
- A restart that finds a saved rejected mint, as with trade #119, reaches the
  same code through the sweep.

In the same batch, later buys of other pools keep the idle funding planned
for them before the skip, so they may still deposit from the Safe. The
skipped USDC is picked up by the next decision cycle.

**Code that reads a repaired buy as a success.** `_repair_trade_accounting()`
sets `executed_at`, and `TradeExecution.is_success()` looks only at that
field. Three places need a change:

- `_wait_for_pool_lockup()` takes the latest successful buy as the start of
  the exit lockup. Exclude repaired buys, which minted nothing.
- `perform-test-trade` in
  [`testtrade.py`](../../tradeexecutor/cli/testtrade.py) would treat a skipped
  buy as bought and go on to close it. Make it stop with a message that the
  purchase was refused and skipped.
- `calculate_statistics()` in
  [`statistics/core.py`](../../tradeexecutor/statistics/core.py) leaves idle
  Lighter collateral out of `total_equity`, although net asset value includes
  it. This gap exists today. A skipped buy, and the unspent 0.5% of every
  buy, would make it visible as a dip in the equity curve. Add the observed
  idle collateral when the valuation is complete.

### `repair` and `correct-accounts`

Trade #119 is saved as `vault_settlement_pending`, in phase
`collateral_credited`, with a mint of stage `rejected` and code 21301. It was
funded through the Ethereum bridge position, and its position holds shares
from an earlier buy.

Both commands use one function, `recover_refused_lighter_pool_mints(state, account, *, interactive, save)`,
beside the resolver. It finds unresolved Lighter pool buys that are refused by
the classification above, shows the evidence, asks for confirmation unless
the command was told not to, and calls the resolver for each. It needs the
pool account, which the sync model already has from
`configure_lighter_pool_nav()`, and creates a public session itself. It needs
no API key.

**`repair`.** Call it beside the existing Lighter steps,
`recover_unmined_lighter_deposits()` and
`reconcile_verified_lighter_transfers()`, before `repair_trades()`.

What the rest of `repair` does with trade #119's state today:

| Step | Effect |
|---|---|
| `repair_tx_not_generated()` | Ignores pending #119. Offers to counter-trade the planned, unstarted trades #120 to #122 |
| `rebroadcast_all()` | Ignores #119: it handles broadcast trades only |
| `repair_zero_quantity()` | Ignores #119's position, which holds shares |
| `repair_trades()` | Ignores #119: it handles failed trades only |

Add one guard. `repair_trade()` credits the planned reserve back to reserves,
which is wrong for a pool buy whose deposit has left the Safe. Make
`repair_trade()` raise `RepairAborted` for a Lighter pool buy that is pending
settlement, or that failed and carries
`retain_reserve_allocation_on_failure`, and make `repair_trades()`
defer it and leave its position frozen, as it does for HyperCore
capital-at-risk trades.

**`correct-accounts`.** Two places in the command stop it today before it can
help:

- It raises `UncleanState` for any pending routed trade, from
  `pending_account_trades()`, before it reaches `check_pool_accounts()`.
- Its dry-run branch returns before the Lighter pool report is printed.

Changes:

- When the state holds a refused mint, delay the pending-trade refusal until
  the recovery has run. Without one, the command refuses at once as today.
- Run the recovery as its own step, straight after the command has loaded or
  backed up its state and checked its HyperCore incident options, and before
  any other recovery or correction. With `--dry-run` it works on the
  simulated store's state and prints what it resolves. Without `--dry-run` it
  saves, unless `--skip-save` is given.
- Recompute the pending trades after the step. If any remain, or the state
  still holds unexecuted plans, the command refuses the ordinary corrections
  as it does today and names `repair`.
- Print the Lighter pool report in the dry-run branch too.

For trade #119 this means `correct-accounts` resolves the refused mint, and
then stops at the planned trades #120 to #122 until `repair` has dealt with
them. `repair` alone handles both. The recovery procedure therefore
runs `repair` first.

`check-accounts` shares `check_pool_accounts()`. Its report for a refused
mint names the trade and both commands.

### Fake sequencer

`FakeLighterCore.handle_send_tx()` in
[`lighter_core.py`](../../tradeexecutor/testing/lighter_core.py) rejects an
unaffordable mint with code 21700 and "insufficient collateral". Change it to
the observed mainnet response, code 21301 and "not enough collateral". The
tests need no other change to the fake: `FakeLighterSubmission.post()` calls
`handle_send_tx()` when the mint is submitted, so a test can wrap it to raise
`pool.equity` first.

## Tests

Four new tests in
[`test_lighter_idle_collateral.py`](../../tests/lagoon/test_lighter_idle_collateral.py),
using `FakeLighterCore`, `get_pool_patches()` and the mocked execution context
of `test_lighter_idle_only_buy_does_not_sign_safe_transactions`. Each has a
numbered docstring with matching body comments, and states what is simulated
and why. The sequencer is simulated in all four. Where a buy is funded from
the Safe, the Safe deposit is simulated too: the router's deposit phases are
stubbed and the fake account is credited once, as
`test_pending_lighter_settlement_change_is_saved_when_collateral_refresh_fails`
credits it, because that mocked context has no ZkLighter contract. Tests 1 and 2 wrap
`handle_send_tx` so that the pool's equity rises by 0.3% after the mint is
signed and before it executes.

| Input or outcome | Default tolerance | Zero tolerance |
|---|---:|---:|
| Budget and account collateral | 5 USDC | 5 USDC |
| Pool equity and raw shares | 1,000 USDC and 1,000,000 | same |
| Share value at sizing | 0.001 USDC | 0.001 USDC |
| Signed shares | 4,975 | 5,000 |
| Cost after the 0.3% rise | 4.989925 USDC | 5.015 USDC |
| Outcome | Accepted | Refused and skipped |

1. **A rise within the tolerance is absorbed.** Default router.
   - The trade succeeds with an executed reserve of 4.989925 USDC, and the
     remaining 0.010075 USDC is idle collateral.
   - `mint_sizing` and `mint_result` hold the table's values, with
     `share_value_drift` of 0.003. The same figures appear in the `INFO` log.
   - Before finalising, simulate a restart on evidence saved by an earlier
     release: reload the state from its JSON, remove `mint_sizing` and
     `mint_result`, set the phase back to `collateral_credited` and resume.
     The confirmed operation is reused, nothing new is submitted, and
     `mint_result` has no drift.
   - `check_trade_before_execution()` on the default router refuses
     0.001005 USDC against a share worth 0.0009995 USDC, and refuses a buy
     needing more shares than the pool has room for.
2. **A refused mint is skipped and the batch continues.**
   `LighterPoolRouting(deposit_tolerance=Decimal(0))`, run through the real
   `EthereumExecution._execute_trades_sequentially()` as
   `test_pending_lighter_batch_expires_unfunded_pool_buys` does, with a
   second trade after the pool buy. The buy is funded with 1 USDC of idle
   collateral and 4 USDC from a bridge position, on a position that already
   holds shares, and the saved collateral observation is invalid when the
   repair runs.
   - No exception is raised. The buy ends `repaired`, its position is open and
     not frozen with its earlier shares and cost, and the second trade
     executes.
   - `calculate_statistics()` reports a `total_equity` equal to net asset
     value.
   - A sell on the position does not wait for a lockup counted from the
     skipped buy.
   - Idle collateral is 5 USDC. Reserves are unchanged and the bridge
     position's available capital stays reduced by 4 USDC.
   - Net asset value equals its value before the trade plus the rise in value
     of the earlier shares, which the 0.3% move revalues.
   - The state read back from the persistence callback's JSON holds the
     rejected operation with code 21301 and the `mint_rejection` record. The
     `WARNING` log holds the sizing figures.
   - `LighterPoolRouting` accepts tolerances `0` and `0.05` and refuses
     `-0.001`, `0.5` and `Decimal("NaN")`.
3. **The settlement sweep, `repair` and `correct-accounts` resolve a saved
   refused mint.** A state shaped like trade #119, with three planned trades
   after it like #120 to #122 and no `mint_rejection` record, serialised and
   reloaded.
   - `check_and_resolve_vault_settlements()` resolves it, lists it as
     resolved and saves the state.
   - On a second copy, without any collateral observation, the account read
     fails once. The trade stays pending and the next sweep resolves it.
   - On a third copy, `recover_refused_lighter_pool_mints()` resolves it, and
     `check_pool_accounts()` is then clean.
   - On a fourth copy, the registered `correct-accounts` command with
     `--dry-run`, invoked in process, reports that it would resolve the
     trade, refuses the ordinary corrections because of the three planned
     trades, names `repair` and writes nothing. With `--skip-save` it writes
     nothing either.
4. **Anything short of proof still halts.** The same state, varied:
   - Rejection code 21104, an invalid nonce.
   - Account shares differing from `shares_before`.
   - Collateral 1 USDC above, and 1 USDC below, `collateral_credited`.
   - Mint stage `unknown`.
   - A `collateral_credited` that exceeds `collateral_before + deposit_usdc`
     by 1 USDC.

   Each raises `VaultRequestInvariantViolation` and leaves the state
   unchanged. If the collateral changes between the custody check and the
   refresh, the resolver also raises: the trade stays pending and the
   observation invalid.

   Then two cases that must skip: a pool that fills after the deposit is
   credited, so the router's check during sizing refuses, with a restart
   from the saved `mint_rejected` phase; and a refused first buy of a pool
   followed in the same batch by a second buy of that pool and a buy of
   another pool. The second buy expires, the empty position closes and the
   other pool's buy executes.

   Last, a separate failed and frozen pool buy carrying the retain marker is
   deferred by `repair_trades()` without a reserve credit. `repair_trade()`
   also refuses it while it is still pending.

Existing tests:

- `test_lighter_pool_operation_resume_never_resubmits` stays as it is: step 4
  exercises `_run_operation()`, which still raises for a rejected operation.
- `test_lighter_idle_only_buy_does_not_sign_safe_transactions` buys one share
  worth exactly 1 USDC, which the default reduces to zero shares. Give its
  pool 100,000 raw shares for the same equity, with 90,000 operator shares so
  that the pool is not full, and update the expected executed reserve to
  0.995 USDC.
- `tests/lagoon/test_multi_vault_start_e2e.py` runs the registered `start`
  command against the fake sequencer, including a provider refusal. Run it
  and update expected values that the default tolerance changes. It is skipped
  on CI, so it is local evidence only.

Commands, from the worktree, per the worktree rules in `CLAUDE.md`. Run each
module separately:

```shell
source .local-test.env && PYTHONPATH="$(pwd):$PYTHONPATH" poetry run pytest tests/lagoon/test_lighter_idle_collateral.py -n auto
source .local-test.env && PYTHONPATH="$(pwd):$PYTHONPATH" poetry run pytest tests/lagoon/test_lighter_pool_universe.py -n auto
source .local-test.env && PYTHONPATH="$(pwd):$PYTHONPATH" poetry run pytest tests/lagoon/test_multi_vault_start_e2e.py -n auto
```

Not covered by tests:

- `repair` and a writing `correct-accounts` run as whole commands against a
  Lighter deployment. Test 3 calls the function both use.
- Whether Lighter's 21301 response can ever accompany an executed mint. The
  custody check does not rely on the code alone.
- How far a live pool's share value moves within a few seconds. That evidence
  comes from the sizing records of live trades.

## Documentation

- [`docs/lagoon-lighter-deployment.md`](../lagoon-lighter-deployment.md), in
  "Arbitrum hub with Lighter public pools": a buy is sized below its budget
  and leaves the difference as idle collateral; a refused mint is skipped and
  its USDC stays as idle collateral; `repair` and `correct-accounts` resolve a
  saved refused mint; how to read the three records.
- `lighter_pool_routing.py` module docstring: "A buy spends its total
  investment budget" and "Rejections ... raise
  `VaultRequestInvariantViolation`" both become inaccurate for mints.
- `CHANGELOG.md`: one line dated with the pull request.
- A companion runbook in the strategies repository for the recovery below.

## Checking the tolerance in production

After the release, read the records from the executor's `/state`:

```shell
curl -sS --compressed http://127.0.0.1:19012/state | jq -c '
  [.portfolio.open_positions[], .portfolio.frozen_positions[], .portfolio.closed_positions[]] | .[] | .trades[]
  | select(.other_data.lighter_pool.mint_sizing or .other_data.lighter_pool.mint_rejection)
  | {trade_id, pool: .pair.base.token_symbol,
     sizing: .other_data.lighter_pool.mint_sizing,
     result: .other_data.lighter_pool.mint_result,
     rejection: .other_data.lighter_pool.mint_rejection}'
```

Look at the records after about twenty pool buys, and at once after any
skipped mint. These thresholds are starting points for a discussion, not
measured limits:

- A `share_value_drift` above half the tolerance, or any mint rejected with
  code 21301, suggests raising the constant.
- Drift that always stays below a tenth of the tolerance suggests it could be
  lowered.

A mint funded exactly to its budget succeeds for a rise of up to
`tolerance / (1 - tolerance)`, and for more when the account holds other idle
collateral, so successful mints cannot show how much larger a move could have
been. A rejection shows the share value read after the event, not the one
Lighter executed against.

## Risks and limits

- **A skipped buy leaves its USDC on Lighter.** It is counted in net asset
  value as idle collateral and can fund a later pool buy, but it is not Safe
  cash and cannot pay an investor redemption until a pool exit returns it.
- **A pool that keeps refusing is retried every cycle**, with a warning each
  time.
- **Only code 21301 and the router's own preparation check are skipped.**
  Any other rejection still halts until its code is understood and added.
- **The API key that signed a refused mint is not verified independently.**
  The custody check relies on the pool, account, Safe, shares and collateral.
- **Unspent collateral is not invested.** At 0.5% it is about 0.67 USDC on a
  133 USDC position.
- **The position ends about 0.5% below its target.** On 29 December 2026
  `defi-ecosystem-vault.py` ignored buys below 50 USDC and had a no-trade band
  of 1.5% of equity, so this causes no top-up unless a position is above
  10,000 USDC.
- **A fall in share value is not a problem.** The mint costs less and more
  collateral is left over.

## Recovering the stopped deployment

This is an operator procedure, not part of the code change. The strategies
repository owns operator runbooks, so the steps are in its
`docs/runbooks/lighter-refused-pool-mint-recovery.md`. In short: release this
change, stop the executor, run `repair`, check the account with
`correct-accounts --dry-run` and `check-accounts`, and restart. For trade #119
the account must hold 42,451 shares and 53.563791 USDC of collateral.

`start` alone would also resolve the trade through the settlement sweep. The
runbook uses the commands so that a person confirms the evidence.

## Open questions

1. Should the skipped USDC be withdrawn to the Safe instead of staying as
   idle collateral? A secure withdrawal took 44 minutes on 3 November 2026.
2. Which other Lighter rejection codes are definitive refusals? Only 21301
   has been observed on mainnet.
3. Should `web3-ethereum-defi` accept a pool observation in
   `prepare_pool_deposit()`? The router could then use that function again.

## Review outcomes

Codex CLI reviewed the plan four times and the code twice on 29 December 2026,
in a read-only sandbox. The findings were checked against the code and are
included above, except these three from the last code review:

| Finding | Why it was not applied |
|---|---|
| Collateral that arrived before the buy without explanation is booked as idle | Every refresh books the account's whole balance, also after a successful buy |
| Without any earlier observation, a pending trade does not block net asset value | Each treasury sync records an observation before trading |
| An account response without data halts live execution instead of leaving the trade pending | The halt is safe, and the settlement sweep resolves the trade after a restart |
