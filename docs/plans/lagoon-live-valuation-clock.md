# Keep Lagoon’s live valuation clock separate from the decision slot

## What happened

ECO’s forced cycle on v1489 stopped at 18:47 CET on 4 December 2026. Startup valued five positions at 17:47:02 UTC. Lagoon accepted those marks. The forced runner then used the previous daily boundary, 00:00 UTC, for its second revaluation. The CCTP position’s price stayed at 1 USD per USDC, but its `last_pricing_at` moved back 17 hours and 47 minutes. Lagoon compared that mark with the current time and refused to post the share price under its existing four-hour guard.

The cycle stopped before `decide_trades`. Startup had saved the fresh marks and treasury observations. Position IDs, trades and the cycle counter matched the pre-run state. The saved marks may grow stale naturally while ECO is stopped.

## Fix

1. In [the strategy runner](../../tradeexecutor/strategy/runner.py), use current UTC when live treasury valuation is needed by a sync model with asynchronous deposits. Apply the same rule to the pre-treasury revaluation and to the revaluation after treasury balance events. The latter can otherwise save old marks again even after the first check succeeds. Continue passing the logical slot to universe selection, indicators, treasury cycle records, decision hooks and strategy trades. Historical valuation continues to use its simulation clock. The Lagoon four-hour freshness check stays in place. Both revaluations must actually run the existing valuation model and propagate pricing failures.
2. In [correct-accounts](../../tradeexecutor/cli/commands/correct_accounts.py), use the same freshness rule as the Lagoon guard for non-zero open and frozen holdings. Report candidate IDs during the preview and before confirming. Once confirmed and the existing custody and investor checks pass, refresh the reconciled holdings with the same live routing and valuation model as the runner, verify freshness, then use the existing state save. Failed or still-stale quotes leave both the refresh and ordinary in-memory balance corrections unsaved. A fully fresh portfolio needs no extra routing setup or quotes. Dry runs report candidates without building the valuation model for this step. Scope this read-only refresh to ordinary Lagoon accounting with a configured valuation model. Preserve legacy balance-only strategies and existing separately checkpointed or specialised recovery actions. No new CLI parameter or state format is needed.
3. Use `repair` for unfinished trades and `correct-accounts` for saved valuations. A runner clock fix is necessary even when the saved valuation is already fresh, as on ECO immediately after this crash.

The live tick and ordinary credit reconciliation already synchronise interest with current UTC. Loan positions derive freshness from the interest observation and stay on that path. The correction’s quote refresh targets price-based marks. Exercise the real CCTP face-value calculation and require successful valuation calls for any refreshed position. CCTP stores its mark in `last_pricing_at`, so it needs no new valuation event format.

## Regression coverage

- Exercise a real live runner tick with a daily decision slot over four hours behind the controlled wall clock, a nonzero CCTP holding and Lagoon’s real freshness check. Seed the fresh startup mark first to reproduce the backdating. Confirm the treasury sees a fresh mark and the decision receives the original slot. Exercise a treasury balance event so any second revaluation also keeps fresh marks on reload. Cover the unchanged simulation clock with the existing historical runner checks. The docstring must explain the ECO midnight timestamp and why it tripped the share-price guard.
- Exercise the ordinary Lagoon `correct-accounts` entry point with stale saved marks and clean custody. Assert that the dry run reports the IDs without a write, and a plain confirmed invocation refreshes valuation even when there are zero balance corrections. Check that trade history and token quantities stay the same. A failed valuation should preserve the saved state byte for byte. Name the ECO failure in the test docstring and reuse existing Anvil or runner fixtures.

## Production acceptance

After review, merge and verify the image built from the merged executor revision. With ECO stopped, back up current state, run `repair`, preview `correct-accounts`, reconcile any verified changes and run `check-accounts`. Verify any refreshed marks from the saved state. Confirm the interrupted tick created no trades for the slot, then re-run one off-slot cycle and verify that treasury and decision both execute with their respective timestamps. Compare new trades and final custody before resuming the scheduler. Retain the logs and current saved state if another problem appears.

Claude CLI reviewed the plan with Fable 5.2 on 4 December 2026. The review clarified the existing interest clock, the post-treasury revaluation and when failed quotes prevent saving ordinary corrections. The final pass reported no blocking findings.
