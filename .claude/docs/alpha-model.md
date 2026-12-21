# Alpha model

What the synchronous `AlphaModel` does, how a strategy wires it into
`decide_trades`, and where each stage of the pipeline lives. This is the base
model documentation; the window-gated subclass has its own deep-dive in
`phase-aware-alpha-model.md`, and the same-cycle financing caps are covered from
the strategy side in `vault-deposit-redeem.md`.

The canonical reference implementation is
[strategies/hyper-ai.py](../../strategies/hyper-ai.py) — a long-only
vault-of-vaults strategy whose `decide_trades` exercises every stage described
here. Line references below point at it.

## What it does

`AlphaModel` (in
[tradeexecutor/strategy/alpha_model.py](../../tradeexecutor/strategy/alpha_model.py))
turns per-pair conviction numbers into a concrete list of rebalance trades, one
strategy cycle at a time. The mental model is a four-stage funnel:

```
signals  ─►  weights  ─►  dollar targets  ─►  trades
set_signal    assign_weights   calculate_target   generate_rebalance
select_top    normalise_weights  _positions       _trades_and_triggers
```

Each cycle the strategy creates a **fresh** `AlphaModel(timestamp)`, feeds it
raw signals, lets it compute target position values, and asks it to diff those
targets against the current portfolio. The output is a sorted list of
`TradeExecution` objects (sells before buys, so sells fund the buys). The model
instance is also serialised into state per cycle, which is what powers the
diagnostics charts.

One `TradingPairSignal` object per pair carries the pair through the whole
funnel: raw `signal`, `raw_weight`, `normalised_weight`, `old_weight` /
`old_value` (current portfolio), `position_target`, `position_adjust_usd`, and a
set of diagnostic `TradingPairSignalFlags` explaining every cap or skip applied
along the way.

## Wiring in decide_trades

The stage order matters. From `hyper-ai.py` (see
[hyper-ai.py:351-452](../../strategies/hyper-ai.py#L351)), slightly abridged:

```python
alpha_model = AlphaModel(timestamp, close_position_weight_epsilon=parameters.min_portfolio_weight_pct)

for pair_id in included_pairs:                       # 1. signal generation
    alpha_model.set_signal(pair, weight_signal_value)

locked = alpha_model.carry_forward_non_redeemable_positions(position_manager)
portfolio_target = calculate_portfolio_target_value(position_manager, parameters.allocation_pct)
deployable = max(portfolio_target - locked, 0.0)

alpha_model.select_top_signals(count=parameters.max_assets_in_portfolio)   # 2. selection
alpha_model.assign_weights(method=weight_passthrouh)                       # 3. weighting

alpha_model.normalise_weights(                                             # 4. normalisation + risk caps
    investable_equity=deployable,
    size_risk_model=USDTVLSizeRiskModel(pricing_model, per_position_cap=...),
    max_weight=parameters.max_concentration_pct,
    max_positions=parameters.max_assets_in_portfolio,
    waterfall=True,
)
alpha_model.update_old_weights(state.portfolio, ignore_credit=False)       # 5. current portfolio
alpha_model.calculate_target_positions(position_manager)                   # 6. dollar targets

trades = alpha_model.generate_rebalance_trades_and_triggers(               # 7. trades
    position_manager,
    min_trade_threshold=...,
    individual_rebalance_min_threshold=...,
    sell_rebalance_min_threshold=...,
    cap_buys_to_sync_cash=True,          # hyper-ai opts into the sync cash cap
    sync_cash_headroom_usd=...,
)
```

`carry_forward_non_redeemable_positions()` must run **before**
`select_top_signals()`: it pins positions that cannot be sold this cycle
(lock-ups, pending settlements) at their current value so top-N selection does
not evict a position the strategy could not exit anyway, and returns the locked
value the strategy subtracts from its deployable target.

## Signal generation

`set_signal(pair, alpha, ...)` records one signal per pair. The signal is any
float the strategy believes in — a momentum score, a trailing Sharpe, or a
precomputed weight. Zero means "no position / close". Optional per-signal inputs
include `stop_loss`, `take_profit` and `leverage`.

The model does not compute signals itself; that is indicator work. In
`hyper-ai.py` the signal is the `age_ramp_weight` indicator (vaults ramp from
zero weight to full weight over 0.75 years of track record), and pairs first
pass an `inclusion_criteria` indicator (TVL, age, data-availability filters)
before `set_signal` is called at all.

## Selection

`select_top_signals(count, threshold)` keeps the `count` strongest signals by
absolute value (optionally requiring a minimum `threshold`) and discards the
rest. Carried-forward (non-redeemable) signals occupy slots but are never
evicted. This is where "we track 120 vaults but hold at most 20 positions"
happens.

## Weighting

For capped proportional sizing (`size_risk_model`, `max_positions`,
`waterfall=False`), `normalise_weights(priority_pair_ids={...})` funds the
selected priority tier first, descending by raw weight, up to the existing
concentration and size-risk caps. Ordinary signals then share the remaining
budget proportionally. Both tiers' concentration caps use the original
deployable budget. An empty priority set preserves ordinary sizing. Membership,
admission and the subtraction of locked capital remain the caller's concern;
carried-forward signals never compete for this budget.

`assign_weights(method)` converts raw signals to unnormalised weights. Methods
live in [tradeexecutor/strategy/weighting.py](../../tradeexecutor/strategy/weighting.py):

| Method | Weighting |
|---|---|
| `weight_by_1_slash_n` | 1/1, 1/2, 1/3… by signal rank (default) |
| `weight_equal` | equal weight to every included pair |
| `weight_passthrouh` | signal value used as-is — for strategies whose indicator already outputs a weight (hyper-ai) |
| `weight_by_1_slash_signal` | inverse of the signal value |
| `weight_by_softmax` | softmax with a temperature parameter |
| `weight_by_log` / `weight_by_blend` | log-dampened / blended variants |

## Normalisation and risk caps

`normalise_weights(...)` scales weights to sum to 1.0 and applies every
portfolio-level risk control in one pass:

- **`investable_equity`** — the dollar pool the weights allocate. The strategy
  decides what is investable (hyper-ai: `portfolio target − locked capital`).
- **`max_weight`** (+ optional `max_weight_function`) — per-asset concentration
  cap; excess weight is redistributed or discarded.
- **`size_risk_model`** — per-pair dollar caps from market depth. Hyper-ai uses
  `USDTVLSizeRiskModel` so a position may not exceed a fixed % of the vault's
  TVL. Discarded allocation is tracked (`size_risk_discarded_value`).
- **`max_positions`** — hard position-count cap after size risk shuffling.
- **`waterfall=True`** — survivor-first allocation: fill the strongest signal to
  its cap, then the next, instead of pro-rata scaling everyone down.
- **`max_protocol_weight`** / `cap_chain_allocation()` — optional per-protocol
  and per-chain allocation ceilings (flags `capped_by_protocol_allocation`,
  `capped_by_chain_allocation`).

Signals capped here carry the corresponding flag, so the diagnostics table
shows *why* a position is smaller than its raw signal implied.

## Old weights and dollar targets

`update_old_weights(portfolio)` records what the portfolio currently holds
(`old_weight`, `old_value` per signal), so the model knows the starting point.
Queue/bridge/credit positions can be excluded via predicate — see the
phase-aware subclass for an example override.

`calculate_target_positions(position_manager)` turns normalised weights into
`position_target` dollars and the per-pair difference into
`position_adjust_usd` (positive = buy, negative = sell). Settlement-aware
details (pending deposits valued into old value, non-redeemable positions
pinned) are documented in `vault-deposit-redeem.md`.

## No-trade band

`apply_no_trade_band(policy, portfolio_equity=None)` suppresses small
adjustments to positions that stay open, so a portfolio does not trade every
cycle as weights drift. It is optional: nothing calls it unless the strategy
does. Call it after `calculate_target_positions()` and before trade generation;
a phase-aware strategy calls it before `apply_phase_aware_intent()`.

The rules live in
[tradeexecutor/strategy/no_trade_band.py](../../tradeexecutor/strategy/no_trade_band.py).
A `NoTradeBandRule` sets the band as `max(pct × basis, min_usd)`, where the
basis is either the signal's own `position_target` (the default) or
whole-portfolio equity. A `pct` of zero disables the rule, floor included: a
fixed-dollar band with no percentage is not available here. It can apply to top-ups, reductions or both. A
`NoTradeBandPolicy` holds rules at three levels, and the most specific wins:

1. **vault:** `pairs`, keyed by `(chain_id, pool address)`, any address case;
2. **category:** `categories`, by the name a strategy-supplied
   `category_function(pair)` returns;
3. **portfolio:** `default`.

The strategy builds the policy in `decide_trades()` each cycle, so any level can
depend on parameters or that cycle's state:

```python
policy = NoTradeBandPolicy(
    default=NoTradeBandRule(pct=parameters.no_trade_band_pct),
    categories={"hft": NoTradeBandRule(pct=parameters.hft_no_trade_band_pct)},
    pairs={(9999, "0x…"): NoTradeBandRule.disabled()},
    category_function=lambda pair: "hft" if is_hft(pair) else None,
)
alpha_model.apply_no_trade_band(policy)
```

What it never suppresses: new entries (`old_value == 0`), carried-forward
signals, zero or already-ignored adjustments, and positions whose weight is
below `close_position_weight_epsilon`, which trade generation closes whatever
the sign of the adjustment. A leveraged or flipping signal that would otherwise
be evaluated fails an assertion; the band supports long-only spot and vault
positions.

A suppressed signal has its adjustment zeroed and ignored, keeps its
`position_target`, and gets the `inside_no_trade_band` flag plus an
`other_data["no_trade_band"]` record (band, basis, pct, level and the
suppressed amount). The band applies to the requested adjustment, not the
executed size: a later cash cap can still shrink a surviving buy below it, and a
suppressed sell funds nothing.

Behaviour to expect from a target-relative band:
- a trade that passes the band moves the holding to its target, unless a later
  cash cap or threshold shrinks it, so the band itself does not make a position
  trade back and forth;
- the trigger moves with the target: if the target jumps by more than the band
  (for example when a TVL cap or the number of members changes), the position
  trades even though its holding did not change. A smaller band means more such
  trades, so measure turnover when choosing a width;
- a rule with `apply_to_reductions=False` trims any excess at once but waits for
  shortfalls to reach the band, so holdings sit between about `(1 − pct)` and
  1.0 of target rather than around it;
- a rule that does hold back reductions can keep a holding above a target that
  a concentration, pool-size or strategy ceiling has just lowered, by up to
  the band. If those ceilings must be enforced promptly, set
  `apply_to_reductions=False` for the positions they govern.

## Vault gas budget

A vault strategy can pass a `VaultGasBudget` and a cycle quote snapshot
to `generate_rebalance_trades_and_triggers()` with
`cap_buys_to_sync_cash=True`. The budget accepts a USD cap, a basis-point cap
on position value, or both. Supply a measured route for each applicable
direction.

- The default policy checks both legs for a new position, the entry leg
  for a top-up and the exit leg for a reduction. Mandatory sell pair IDs
  exempt those exits. This check runs before the portfolio threshold.
  A suppressed redemption releases no cash for other trades.
- With `round_trip_buys_only=True`, openings and top-ups both check the
  deposit and the prospective redemption of the resulting position.
  Reductions and closes bypass the gas budget. The first buy check runs
  after the portfolio threshold and its full-close exception, before cash
  sizing. Eligible reductions can still run when the gas budget rejects
  a buy. Buys skipped by the portfolio threshold carry that reason and
  are absent from the gas refusal count.

Give phase-aware strategies the same budget and quotes in
`apply_phase_aware_intent()` so a deferred deposit is checked before it
reserves cash. The rebalance checks executable purchases again after cash
sizing. AlphaModel stores the estimate, allowance, stage and skip reason
under `signal.other_data["vault_gas_budget"]`.

The live collector shares current native token and RPC fee prices across
the cycle. An optional quoter can supply fees for the actual investor
route. ECO uses compatible recorded route observations to keep the quote
work independent of the number of orders. In backtests,
`collect_backtest_vault_gas_quotes()` uses fixed fee-token prices and
complete recorded costs. The
[backtest gas module](../../tradeexecutor/backtest/vault_gas.py) explains
the USD 200 IPOR example, and the
[vault gas pricing module](../../tradeexecutor/strategy/vault_gas.py)
describes the fallback for missing route evidence.

- Use the vault's own estimate, then a compatible
  [protocol median](../../tradeexecutor/strategy/vault_gas_medians.py), then
  zero for an unknown leg. The current median covers direct investor routes
  on Ethereum. The model logs missing evidence and records the measured
  subtotal. When budgeting actual exits, include routes for holdings that
  fall out of the selected signals.
- Call `warn_open_vaults_missing_entry_cost(universe.iterate_pairs())` after
  universe construction to report missing catalogue observations, including
  for ignored pairs retained in the universe. The per-signal warning covers
  current pricing and route gaps.
- The [ECO smoke test](../../scripts/manual-defi-ecosystem-vault-gas.py)
  uses a direct investor route and one Ethereum quote. The 30 basis point
  cap allows USD 0.60 for a USD 200 position. The
  [offline sample](../../strategies/test_only/vault_rebalance_gas_example.py)
  uses mocked Ethereum metadata and fixed backtest prices.

## Trade generation

`generate_rebalance_trades_and_triggers(position_manager, ...)` compares target
positions with current holdings and emits trades. Before calculating the
portfolio threshold or cash caps, it checks HyperCore buys large enough to
trade. For live buys of normal HyperCore vaults, `requires_deposit_limit`
means the model must cap the increase at `max_deposit`. Pricing has already
reserved 5% of the available capacity. A refused deposit or a missing
required limit saves the requested amount in `missed_deposit_usd` and sets
the adjustment to zero. Historical positive limits do not resize buys.

Cash sizing and trade generation reuse the saved HyperCore result. A second
API read between these passes could exclude an accepted buy from the cash
budget while still generating it. The early gate excludes blocked buys from
the portfolio threshold and both synchronous and asynchronous cash checks.
Routing checks the amount again before execution starts moving funds.

The remaining checks run in this order:

1. **Whole-portfolio gate** — if the largest single adjustment is below
   `min_trade_threshold`, the rebalance is skipped (flag
   `max_adjust_too_small`) except for full-close intents. In that exception
   only full closes are emitted; every unrelated adjustment is cleared.
2. **Same-cycle cash caps** — the always-on **async cap** (queued ERC-7540 /
   Ostium redemptions pay out later, so buys are scaled to the cash that
   actually arrives; flag `capped_by_pending_settlement_cash`) and the
   **opt-in sync cap** (`cap_buys_to_sync_cash=True`: sells dropped by the
   min-trade gate free no cash either, so buys are scaled to the sells that
   actually execute; flag `capped_by_sync_cash`). A softband-bypassed full
   close is excluded from that opt-in cap's assumed funding. Opt-in rules and the worked
   hyper-ai example live in `vault-deposit-redeem.md`.
3. **Per-signal gates** — problematic/frozen pairs, remaining buys whose vault
   deposit window is closed (`cannot_deposit`), partial sells below
   `sell_rebalance_min_threshold` or sells below the pair dust epsilon
   (`individual_trade_size_too_small` / `individual_trade_quantity_too_small`),
   positions with a pending vault settlement (`settlement_pending`), and
   positions not yet redeemable (`cannot_redeem`). A full-close intent bypasses
   only the individual sell softband; all other gates still apply.
4. **Emission** — position closes for signals under
   `close_position_weight_epsilon`, adjust trades for the rest, plus optional
   stop-loss/take-profit triggers. Trades are returned sorted by
   `get_execution_sort_position()`: credit withdrawals → closes → vault
   redemptions → sells → bridge legs → buys → vault deposits → credit supply,
   so cash is always released before it is spent.

A zero-target HyperCore signal remains a real full-position close even when
its live redemption cap only supports a conservative first withdrawal. The
signal keeps the capped amount for thresholds and same-cycle buy sizing, while
the emitted trade carries the full position quantity, `TradeFlag.close`,
`TradeFlag.reduce`, and `closing=True`. The conservative amount is persisted as
`hypercore_first_stage_conservative_reserve_usd`; cash tripwire checks use it
instead of assuming the full accounting quantity will settle immediately.

Thresholds exist because tiny rebalances cost more in fees and execution risk
than they earn: hyper-ai floors both at Hyperliquid's $5 hard minimum
([hyper-ai.py:178-220](../../strategies/hyper-ai.py#L178)).

## Diagnostics and charts

Every stage writes its reasoning onto the signal, and the per-cycle model
snapshot is stored in state, so post-hoc "why did it trade like that?" is
answerable without re-running the strategy:

- **`format_signals(alpha_model)`** — one DataFrame row per signal: raw signal,
  old/new weight, target value, adjust, flags, pending settlement columns and
  the latest blocked-deposit reason/message/capacity. This is the primary
  debugging table.
- **`alpha_model_diagnostics`** chart
  ([chart/standard/alpha_model.py](../../tradeexecutor/strategy/chart/standard/alpha_model.py))
  — renders that table for the last cycle in the web/notebook UI. Related:
  `skipped_signals` (allocations rejected by deposit checks) and
  `missed_vault_deposit_redemption_events` / `_timeline`.
- **Weight charts** ([chart/standard/weight.py](../../tradeexecutor/strategy/chart/standard/weight.py))
  — `equity_curve_by_asset` (stacked equity bands per asset, curator/chain
  symbols in the legend), `equity_curve_by_chain`,
  `equity_curve_by_liquidity_state` (cash, free queue capital, window-waiting
  deposits, in-flight deposits and deployed capital), and
  `weight_allocation_statistics`.
- **Strategy thinking** — hyper-ai composes a per-cycle text report (cash,
  redeemable capital, investable equity, allocated value, discarded-by-liquidity
  value, trades decided; [hyper-ai.py:465-514](../../strategies/hyper-ai.py#L465))
  and stores it via `state.visualisation.add_message`, surfaced by the
  `last_messages` chart.
- **Flag rollup** — `get_flag_diagnostics_data()` aggregates flag counts per
  cycle; `get_unallocatable_signals()` and `get_missed_vault_events()` expose
  liquidity-capped and window-blocked allocations.

Chart registration happens in the strategy's `create_charts()`
([hyper-ai.py:779-807](../../strategies/hyper-ai.py#L779)); everything above is
registered there and rendered in backtest notebooks and the live web UI alike.

## Cross-references

| Doc / code | What it covers |
|---|---|
| [strategies/hyper-ai.py](../../strategies/hyper-ai.py) | Reference implementation of the full pipeline (long-only, vault universe, waterfall + TVL size risk, sync cash cap opt-in) |
| `phase-aware-alpha-model.md` | `PhaseAwareAlphaModel` subclass: window-gated deposits parked in a queue vault, the three base hooks, correctness invariants |
| `vault-deposit-redeem.md` | Async vault lifecycle, settlement-aware sizing, both same-cycle cash caps and the sync-cap opt-in rules |
| [tradeexecutor/strategy/alpha_model.py](../../tradeexecutor/strategy/alpha_model.py) | `AlphaModel`, `TradingPairSignal`, `TradingPairSignalFlags`, `format_signals` |
| [tradeexecutor/strategy/weighting.py](../../tradeexecutor/strategy/weighting.py) | Weighting methods and weight normalisation helpers |
| [tradeexecutor/strategy/size_risk_model.py](../../tradeexecutor/strategy/size_risk_model.py) | Size-risk base class; `USDTVLSizeRiskModel` in `tvl_size_risk.py` |
| [tests/units_tests/test_alpha_model_sync_cash_cap.py](../../tests/units_tests/test_alpha_model_sync_cash_cap.py) | Sync cash cap unit coverage |
| [tradeexecutor/strategy/no_trade_band.py](../../tradeexecutor/strategy/no_trade_band.py) | No-trade band rules and policy; unit coverage in `tests/units_tests/test_alpha_model_no_trade_band.py` |
