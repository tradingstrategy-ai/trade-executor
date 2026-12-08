# Preserve eligible trims when the vault gas budget rejects a buy

## Problem

The buy-only vault gas budget can suppress an unrelated reduction.
`AlphaModel.generate_rebalance_trades_and_triggers()` applies the gas
budget before it compares the largest adjustment with
`min_trade_threshold`. A $100 buy and a $25 trim pass ECO's $50
portfolio threshold, and the trim clears its $10 sell minimum. At
30 basis points the buy allows $0.30 of gas. A $0.88 round-trip estimate
zeros the buy, leaving $25 as the largest adjustment. The portfolio
gate then marks the trim `max_adjust_too_small`.

An offline probe using the existing IPOR vault fixtures reproduced the
failure. Moving the first buy-only check just after the portfolio gate
produced the $25 trim and suppressed the buy. A second probe added a
$100 affordable buy with $101 in total buying power, including the trim.
The placement before cash sizing funded the affordable buy at $100.
Using only the final gas check funded it at $50.50 because both buys
shared the cash allocation before the expensive buy was suppressed.

The saved NB24 replay used 412 vaults and five staff picks. Both recorded
gas refusals were after cash sizing, and its matched wallets produced
the same trade records. The regression is established by the offline
probe. The historical replay showed no instance of a buy suppressing a trim.

## Implementation

Change the order inside
[AlphaModel.generate_rebalance_trades_and_triggers()](../../tradeexecutor/strategy/alpha_model.py)
for `VaultGasBudget(round_trip_buys_only=True)`.

1. Run the existing admission and redemption prechecks and evaluate the
   portfolio threshold and full-close-only pruning as usual. For the
   buy-only policy, use the adjustments before any economic gas refusal
   to determine whether the cycle qualifies for a rebalance. A standalone
   $25 trim still falls below the $50 portfolio threshold.
2. Run the existing first gas pass for the buy-only policy immediately
   after the portfolio gate and its full-close-only pruning. Place it before
   `_cap_buys_by_async_sell_proceeds()` and synchronous cash reconciliation
   so a suppressed buy does not consume any share of the available funds.
3. Keep the existing final gas check after cash sizing. It applies the
   same cycle's quotes to the funded amount. For ECO's fixed recorded
   route costs, a reduced buy can have a lower allowance at the same cost.
   Preserve the diagnostic stages `before_cash_cap` and `after_cash_cap`
   and the existing skip reason. The shared helper derives its stage
   from the `buys_only` argument, so keep both call signatures.

Use the current `round_trip_buys_only` policy flag and
`_apply_vault_gas_budget()` at both call sites. Run the legacy gas
policy in its original position before the portfolio gate. It can
reject sells, and suppressed proceeds must stay out of buy funding.
The branch's existing full-close pricing fix uses the executable
redemption size for sub-threshold close targets, including when a sized
adjustment is positive.
Runs with the gas budget disabled take their existing path.

Deferred windowed deposits continue through
[`PhaseAwareAlphaModel.apply_phase_aware_intent()`](../../tradeexecutor/strategy/phase_aware.py)
before the rebalance and are checked before they reserve cash. The
existing gas-aware parking path also releases an earmark when a
promotion fails its gas check. This ordering fix is confined to the
checks for executable buys. Preserve
NB24's frozen universe, ranking, historical admission and window assumptions,
cash rules, settlement and inherited fees. Live coverage, the Ethereum
signing gas limit, quote pricing and missing-cost fallback are outside scope.
The same shared ordering applies in simulation and to opted-in live
callers. ECO's live cap stays unset.

## Verification

Extend the existing [gas budget tests](../../tests/units_tests/test_vault_rebalance_gas.py).
Use deterministic catalogue quotes, the existing IPOR fixture and real
AlphaModel trade generation. In each changed-order case inspect the
emitted orders and the gas skip reason, as well as the stage where it
was recorded.

- With a $100 buy, a $25 trim, a $50 portfolio gate and a $10 sell
  minimum, the disabled-budget control should emit both orders. At
  30 basis points a $0.88 buy should be suppressed at `before_cash_cap`,
  the trim should still emit, and the portfolio maximum should be $100.
  Run the same case under the legacy policy and verify its current
  behaviour. The buy is suppressed before the portfolio gate, the trim
  gets `max_adjust_too_small`, and the cycle emits no trades.
- With a second $100 buy priced at $0.088 and $101 of realisable cash
  including the trim, the affordable buy should emit at its full $100.
  Use synchronous vaults and `cap_buys_to_sync_cash=True`, so the sync
  cap is the only proration step. The $50.50 comparison came from the
  final-check-only probe using that same cap.
- Cover two below-threshold cycles with the buy-only policy. A $40 buy
  and a $25 trim emit no orders and both get `max_adjust_too_small`.
  Replacing the trim with a $25 full close emits just the close.
  The $40 buy carries the portfolio flag and has no gas diagnostic
  in either case because the portfolio gate removes it first.
- Use a $400 buy with $0.88 of gas and only $200 of buying power to
  exercise the final recheck. The $1.20 planned allowance passes and the
  $0.60 funded allowance fails. Verify that the funded buy is suppressed
  at `after_cash_cap`.
- Run the existing legacy sell-gas, mandatory exit, cash-cap and
  phase-aware regressions. Confirm that queued proceeds remain unavailable
  for buys and that gas refusals still prevent parking or release a
  promotion's earmark.

Update the [AlphaModel guide](../../.claude/docs/alpha-model.md) to record
the two buy-only checks around cash sizing and their position relative
to the portfolio gate. Note that buys skipped by the portfolio gate or
full-close-only pruning now carry the threshold reason and are absent
from the gas refusal count. Focused offline tests are the acceptance
check for this ordering change.
