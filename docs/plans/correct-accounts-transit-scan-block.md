# Correct-accounts reads the Safe before its HyperCore sweep is visible

Planned and implemented 30 November 2026 on branch
`fix/correct-accounts-transit-scan-block`.
The operator runbook changes are on strategies branch
`docs/hypercore-rejected-deposit-runbook`.

## Incident

During the production repair of Hyper-AI trade #1931 on 30 November 2026, on
image v1482, the first real `correct-accounts --no-cleanup-hypercore-small-positions`
run swept the Safe's HyperCore perp USDC back to HyperEVM, then prompted with a
reserve correction computed from the balance before the sweep.

| Time (UTC) | Event | Evidence |
| --- | --- | --- |
| 20:13:45 | Planned `perp_to_spot` 825.565449 and `spot_to_evm` 825.564203 USDC | Command log |
| 20:13:49 | `perp_to_spot` executed | Ledger `accountClassTransfer` 825.565449 |
| 20:14:03 | `spot_to_evm` broadcast | Command log |
| 20:14:05 | `spot_to_evm` executed on HyperCore | Ledger `send` 825.564203 |
| 20:14:07 | `HyperCore transit recovery completed`; `Correcting accounts at block 52,676,115` | Command log |
| 20:14:07 | Prompt: expected 1316.485863, actual **725.106528** at 20:14:02 | The pre-sweep Safe balance |

The operator answered `n`, which raises `AccountingCorrectionAborted` without
changing balances. A second run planned no sweep and prompted with actual
1550.670731, the correct figure, and was accepted. `check-accounts` was then
clean.

## Cause

`execute_spot_to_evm()` calls `wait_for_evm_usdc_balance()` in
`tradeexecutor/ethereum/vault/hypercore_transit_recovery.py`. The wait polls
`TokenDetails.fetch_balance_of()` with its default `block_identifier="latest"`
and returns as soon as the tip shows the credit.

`correct_accounts()` then picks the block for every account read with
`get_almost_latest_block_number(web3)`: the tip less
`get_block_tip_latency(web3)`, which is 4 blocks for the `FallbackProvider`
used in production. HyperEVM small blocks are about one second apart, so the
scan block can predate a credit the wait has just seen. Block 52,676,115 had a
20:14:02 timestamp; the credit landed after it.

`hyperliquid_cleanup.py` has the same sequence: `_execute_spot_to_evm()` uses
the same wait, then the cleanup computes its corrections at
`get_almost_latest_block_number()` (line 790).

### Consequence

The prompt shows a correction that books the swept USDC as missing. Answering
`y` would apply it in memory only: after `chain_settle_wait_seconds` the final
`check_accounts()` reads a later block, finds the Safe above the booked reserve,
skips `store.sync()` and exits with "Accounts still broken after the
correction". The state is not corrupted, but the run fails, and an operator
who trusts the prompt has no explanation. The runbook's expected-figure check
was what caught it on 30 November.

## Goals

1. After a transit sweep, `correct-accounts` and the cleanup compute their
   corrections from a block that includes the swept USDC.
2. Until an image with the fix is deployed, the runbook tells the operator how
   to recognise the stale prompt and what to do.

Out of scope: `hypercore_dust_claim._wait_for_evm_usdc_balance()`, which books
its own measured delta rather than feeding a later correction scan, and the
standalone `scripts/lagoon/manual-trade-executor-hyperliquid.py`.

## Change 1: wait at the account-check horizon (trade-executor)

In `wait_for_evm_usdc_balance()`, read the balance at
`get_almost_latest_block_number(token.contract.w3)` instead of `latest`, so
the wait returns only when the block horizon used by the later account reads
includes the credit. Update its docstring with the reason and the 30 November
incident. No new parameter, helper or configuration.

This follows the existing framework pattern in
`settlement_retry._wait_for_settlement_tx_receipt()`: wait until newly
credited cash is inside the next lagged snapshot, "without another waiting
loop". That function waits on a receipt; the HyperCore credit arrives in a
later HyperEVM block than the CoreWriter transaction, so the receipt cannot be
used here, and the balance read is the only available signal. eth-defi has no
HyperCore-to-EVM arrival wait to reuse (its Hyperliquid waits cover vault
deposits, EVM escrow and big blocks).

Effect: the wait lasts a few more blocks, about 4 s on HyperEVM, inside the
existing 60 s `BALANCE_TIMEOUT`, which is not changed. A timeout after the
broadcast already raises and needs operator reconciliation; this change only
makes that slightly more likely near the deadline. Every sweep inside `correct-accounts`, which
covers the ordinary transit hook, an interrupted deposit and
`recover_partial_withdrawal()`, and the Hyperliquid cleanup then reaches an
account scan at a block at or after the one where the credit was seen. The
snapshots those paths read at `latest` after the sweep are unaffected.

The baseline in `execute_spot_to_evm()` stays the `latest` snapshot. While the
executor is stopped, nothing else moves Safe USDC out, so a baseline taken at
the tip is never lower than the lagged balance, and the threshold stays
conservative.

Alternatives not taken:

- Waiting in `correct_accounts()` after the transit hook until the almost-latest
  block passes the tip seen at completion. This fixes only one of the two
  callers and adds a second wait loop.
- Scanning at `latest`. The tip latency protects against fallback providers
  that have not yet seen the tip block; removing it for one read reopens that
  failure.

- Returning the block where the wait saw the credit and requiring it as the
  minimum for the scan and final check in both commands (Codex review finding
  1). The framework already assumes fallback providers stay within the tip
  latency; every live cycle depends on that. Plumbing a minimum block through
  two commands protects only against a provider breaking that assumption
  within seconds of a sweep. Not taken; see the remaining risk.
- Accepting balances only from the CoreWriter receipt block onwards (Codex
  review finding 3). It protects against a Safe outflow during the lag, which
  needs the asset manager, and every caller runs with the executor stopped.

Remaining risk: a fallback switch to a provider more than the tip latency
behind could still give a scan block before the credit.

- `correct-accounts`: the prompt is stale, and if accepted, the final
  `check_accounts()` at a fresh block refuses to save.
- Hyperliquid cleanup: it is non-interactive and checks at the same block it
  corrected at, so it could save the reserve understated by the swept amount.
  No funds move; the next `correct-accounts` books the difference. Record this
  in the docstring as a known limit rather than adding a guard.

## Change 2: runbook workaround and results (strategies)

In `docs/runbooks/hypercore-rejected-deposit-recovery.md`:

1. Step 5: after step 4 has credited the deposit, a correct prompt shows
   `actual` at or above `expected`: the sweep returns at least the deposit.
   If the real run's prompt shows `actual` below `expected`, by about the
   swept amount, the read was stale: answer `n`. That declines the accounting
   change only; the sweep has already happened. Keep the executor stopped and
   re-run `correct-accounts`, which plans from live balances and should plan
   no further sweep, then check its prompt again. Observed on v1482; needed
   until the release with Change 1.
2. Worked example: replace the predicted figures with the observed production
   run, including the stale first prompt, the second run's +234.184868 and the
   final reserve of 1,550.670731, and the backup file name.
3. Image requirement: keep v1482 as the minimum for the repair helper.

In `docs/deployment-and-manual-operations.md`, add a row under "Bugs and
workarounds → Open" linking the runbook step, and move it to "Fixed" with the
release tag once Change 1 is released.

The same branch carries the runbook itself, the `docs/runbooks/` row and the
"Operator runbooks" section in `AGENTS.md`, and the runbook row in the
operations guide, which are not yet on strategies `master`.

## Tests

In `tests/hyperliquid/test_hypercore_transit_recovery.py`, add one test for
the 30 November shape:

1. Mock a token whose `fetch_balance_of(address, block_identifier=...)` shows
   the credit only from block 105, and a web3 tip that advances one block per
   poll. Monkeypatch `get_almost_latest_block_number` in the module to the tip
   less 4.
2. Call `wait_for_evm_usdc_balance()` when the tip is already 105.
3. Assert it keeps polling while only the tip has the credit, returns once the
   lagged block reaches 105, and passed that block number to
   `fetch_balance_of()`.

Two existing cleanup tests reach the real wait with a bare `MagicMock` token
and need small mock fixes, not new tests:

- `test_wait_for_evm_usdc_balance_accepts_threshold_instead_of_exact_match`:
  monkeypatch `hypercore_transit_recovery.get_almost_latest_block_number` to
  return an integer.
- `test_hyperliquid_cleanup_recovers_stranded_safe_balances`: its `fetch_balance_of` lambda must accept
  `block_identifier`, and the selector must be patched in
  `hypercore_transit_recovery` as well as `hyperliquid_cleanup`.

Run serially, from the worktree:

```shell
source .local-test.env && PYTHONPATH="$(pwd):$PYTHONPATH" poetry run pytest \
  tests/hyperliquid/test_hypercore_transit_recovery.py \
  tests/hyperliquid/test_hyperliquid_cleanup.py \
  tests/hyperliquid/test_hypercore_partial_withdrawal_recovery.py \
  tests/hyperliquid/test_claim_hypercore_vault_dust.py
```

HyperCore transfers cannot run on an Anvil fork, so there is no fork test. The
next production transit sweep is the live check: its prompt must show the
post-sweep balance.

## Documentation and release

- `.claude/docs/hypercore-vault.md`, "Correct-accounts transit recovery": one
  sentence saying the EVM wait reads at the same lagged block as the account
  check, and why.
- `CHANGELOG.md`: one line with the PR date.
- After merge, release a tag. Hyper-AI does not need an urgent update: #1931
  is repaired, and the runbook workaround covers older images.

## Order

1. Open the strategies PR with Change 2 first; it documents the current images.
2. Open the trade-executor PR with Change 1. After release, update the
   strategies "Bugs and workarounds" row and the runbook's image note in a
   follow-up commit.

## Review record

Codex CLI (`gpt-6.2-sol`, read-only) reviewed the plan on 30 November 2026.
It confirmed the root cause: the logged scan block is the block of the Safe
USDC `balanceOf`, and Lagoon's 16-block buffer does not apply to it.

| Finding | Disposition |
| --- | --- |
| 1. Carry the observed credit block into the scan and final check | Not taken: protects only against a provider breaking the framework's tip-latency assumption; recorded as a cleanup limit |
| 2. Runbook should not rely on an estimated post-sweep figure | Taken in a simpler form: a correct prompt has `actual` at or above `expected` |
| 3. Accept balances only from the receipt block | Not taken: needs a Safe outflow while the executor is stopped |
| 4. The timeout claim was too strong | Taken: wording corrected; timeout unchanged |
| 5. A second cleanup test mock breaks | Taken |

The sanity check against the repository then removed the minimum-block
plumbing, linked the change to the existing
`_wait_for_settlement_tx_receipt()` pattern, and confirmed eth-defi has no
HyperCore-to-EVM arrival wait to reuse.
