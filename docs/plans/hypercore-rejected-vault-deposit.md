# Rejected HyperCore vault deposits: detection, alerting and manual repair

Implemented on branch `fix/hypercore-rejected-vault-deposit`, 30 November
2026. Simplified before implementation: the automated recovery in the earlier
draft is replaced by a runbook.

## Incident

On 29 November 2026 at 04:14 UTC, Hyper-AI trade #1931 (position #574, vault
`Gucky_4coin_2dot5x`, `0x73f6553d3a6b570ab37957b32a75c7fc0ebff6e9`) deposited
591.379335 USDC from Safe `0xa8F8DEbb722c6174B814b432169BF569603F673F`.

| Step | Evidence | Result |
| --- | --- | --- |
| Phases 1 and 2, HyperEVM to spot to perp | Executor log and ledger | Verified |
| Phase 3, perp to vault | HyperEVM tx `0x8ea4675805d18ffa2ab3a7559d4c559346a9eb94f8a344bafff80fd3fa96b198`, receipt status 1 | Enqueued |
| HyperCore execution | Explorer `txDetails` for `0x4e950f98aa7f19c0500e0449d4e42b0000d0277e45723892f25dbaeb6972f3aa`, 04:14:09 | `Unexpected action error` |
| Ledger | `userNonFundingLedgerUpdates` for the Safe | No `vaultDeposit` row for this vault |
| Equity polls | 26 polls over 60 s | Unchanged at 6.510064 |

The executor booked the trade as successful. Position #574 holds a 591.379335
quantity against 6.5 USDC of old residual dust, so it shows −98.9%. The USDC
is idle in the Safe's HyperCore perp account, together with an unrelated
233.227748 USDC `vaultDistribution` from 28 October. Hyperliquid gives no
more specific reason for the rejection.

## Cause in our code

`HypercoreVaultRouting` in `tradeexecutor/ethereum/vault/hypercore_routing.py`
treats the post-phase-3 equity read as advisory. When
`wait_for_vault_deposit_confirmation()` does not confirm, it logs
`UNVERIFIED HyperCore deposit` at WARNING and calls
`state.mark_trade_success()` anyway. This was deliberate: for trade #1765,
market movement hid a credited deposit and an equity gate halted the basket.
Equity cannot tell a credited deposit from a rejected one. The Hyperliquid
ledger and explorer can.

## Goals

1. A deposit that HyperCore verifiably rejected is never booked as a fill.
2. The rejection produces an ERROR with full context, so it alerts.
3. An operator can repair it by hand from a runbook, including trade #1931.

Not in scope: automated recovery commands, returning the USDC inside the
trading cycle, finding Hyperliquid's reason, rewriting historical statistics,
and any `web3-ethereum-defi` change.

## Change 1: check execution evidence when equity does not confirm

Keep the 60 s equity wait as it is. Only when it does not confirm, make one
ledger read and one explorer read, each with a 15 s timeout and no retries,
both limited to entries after the phase-3 receipt's block time:

- **Ledger**, `userNonFundingLedgerUpdates` for the Safe: a `vaultDeposit`
  row with this vault and the exact amount.
- **Explorer**, `userDetails` for the Safe: a `vaultTransfer` deposit entry
  with this vault and the exact raw amount that carries a non-empty `error`.

| Outcome | Rule | Result |
| --- | --- | --- |
| Credited | Ledger row found | Success as today, at INFO, without the warning |
| Rejected | Explorer error found and no ledger row | Trade failed, nothing booked, executor halts |
| Unknown | Anything else, including failed reads | Today's behaviour: booked, `UNVERIFIED` warning |

A missing ledger row alone is not proof of rejection; the explorer error is
required. The unknown case keeps the #1765 behaviour, so an API outage does
not halt trading. It can still book an unproven deposit, which the runbook
below can repair afterwards.

For **rejected**, reuse the existing phase-3 revert sequence unchanged:
`_mark_stranded_usdc(trade, deposit_raw, "hypercore_perp")`,
`diagnose_hyperliquid_vault_redemption_failure()`, `report_failure()`,
return. The reserve allocation stays retained, no quantity is added, and the
existing guards stop the executor from restarting until an operator has
reconciled it. Store the HyperCore execution hash and error in
`trade.other_data["hypercore_deposit_rejection"]` for the runbook.

## Change 2: error log

One `logger.error()`, also stored as a trade note, built from values the
routing already holds. The first line is fixed so it can be grepped and
alerted on; hashes are printed in full; an unread value prints as
`not available`.

```text
REJECTED HyperCore vault deposit: trade #1931, position #574, vault Gucky_4coin_2dot5x (0x73f6553d3a6b570ab37957b32a75c7fc0ebff6e9)
  Safe: 0xa8F8DEbb722c6174B814b432169BF569603F673F
  Amount: 591.379335 USDC (raw 591379335)
  HyperEVM phase 1 / 2 / 3 tx: <full hashes>, all receipts succeeded
  HyperCore execution: <full hash> at 2026-11-29 04:14:09 UTC, error "Unexpected action error"
  Ledger: no vaultDeposit for this vault and amount since the phase-3 receipt
  Vault equity: 6.510064 before, 6.510064 after 26 polls in 60 s
  Accounting: no fill booked; 591.379335 USDC retained as stranded in hypercore_perp
  Next step: docs/hypercore-rejected-deposit-recovery.md
```

Vault-level detail comes from the existing diagnostic call that follows.

## Change 3: runbook

[`docs/hypercore-rejected-deposit-recovery.md`](../hypercore-rejected-deposit-recovery.md).
No new command; it works on the current v1479 image.

1. Verify by hand: the explorer execution error, no ledger `vaultDeposit`,
   and the USDC still in perp with no open perp positions. Stop if the perp
   USDC has already been swept and booked.
2. Stop the executor and back up the state.
3. One `console` block for both shapes, a fill booked before detection
   (trade #1931) and a trade change 1 failed. It calls the existing
   `_repair_trade_accounting()`, which zeroes the fill and credits the planned
   reserve once; zeroes a retained allocation; clears the HyperCore markers;
   unfreezes or closes the position. It refuses capped, activation-cost and
   bridge-funded deposits.
4. `correct-accounts`, `check-accounts` and restart. The transit recovery
   returns the perp USDC, and the generic reserve correction books only cash
   that was unbooked for other reasons.

Implementation note: the earlier draft used `repair` for a failed trade.
Measured on state from the real settlement path, `repair` cannot unfreeze
the position while any trade of the halted cycle is unfinished, and the
retained allocation needed zeroing anyway. One console block for both shapes
replaced the two procedures.

## Tests

`tests/hyperliquid/test_hypercore_advisory_deposit.py`, protocol boundaries
mocked, accounting, sequential execution and JSON persistence real:

- The six existing advisory observations, with the evidence reads failing,
  pass unchanged apart from the evidence text in the warning.
- `ledger_confirmed`, `rejected` and `missing_row_without_explorer_error`.
  The rejected case checks the halt, the alert contents, the retained
  allocation, the markers and the reloaded state.
- The runbook's console block, read from the document and executed with the
  console's bindings, on #1931's booked opening, on a detected rejected
  top-up, and refusing a capped deposit without changing state.

The `correct-accounts` half of the runbook is existing behaviour and is
confirmed for #1931 by its dry run on production, not by a new test.

## Documentation and release

- The runbook, linked from `.claude/docs/hypercore-vault.md` and
  `docs/hyper-ai-withdrawal-recovery.md`. The vault guide's deposit diagram,
  policy paragraph and failure table now describe the evidence check.
- `CHANGELOG.md` entry.
- After release, a `strategies` PR adds the incident and the runbook link to
  `docs/deployment-and-manual-operations.md`.

## Known limits

- The console step has no built-in checks beyond its asserts; its safety
  rests on the hand verification.
- `correct-accounts` after a mid-basket halt has not been rehearsed: sibling
  trades and the pending decision slot follow the existing `repair` and
  restart handling.
- If the explorer is unavailable, a rejection is classified as unknown and
  booked, as before, and the runbook repairs it afterwards.
- Detection reads mainnet only; on testnet the outcome is always unknown.

## Review record

A Codex `gpt-6.2-sol` review of the earlier, larger draft (CLI 0.172.0,
read-only, 30 November 2026) produced three rules carried into this version:
rejection needs an explorer execution error, not just a missing ledger row;
cash must be booked from the real Safe balance so it cannot be credited
twice; and a halt is only safe on terminal evidence, because a late fill
after a halt has no recovery path. This simplified version has not been
reviewed again.
