# Rejected HyperCore vault deposits: detection, alerting and manual repair

Implemented on branch `fix/hypercore-rejected-vault-deposit`, 30 November
2026. Simplified before implementation: the automated recovery in the earlier
draft is replaced by a repair helper and an operator runbook in the
strategies repository.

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
explorer can.

## Goals

1. A deposit that HyperCore verifiably rejected is never booked as a fill.
2. The rejection produces an ERROR with full context, so it alerts.
3. An operator can repair it by hand, including trade #1931.

Not in scope: automated recovery commands, returning the USDC inside the
trading cycle, finding Hyperliquid's reason, rewriting historical statistics,
and any `web3-ethereum-defi` change.

## Change 1: check the explorer when equity does not confirm

Keep the 60 s equity wait as it is. Only when it does not confirm,
`_fetch_rejected_vault_deposit()` makes one explorer read through the
routing's existing Hyperliquid session: `userDetails` for the Safe, mainnet
only. A `vaultTransfer` deposit entry by the Safe with this vault, the exact
raw amount, a time from ten seconds before to two minutes after the phase-3
receipt and a non-empty `error` is a rejection. The window and the Safe check
follow the withdrawal evidence check in `hypercore_withdrawal_recovery.py`.

| Outcome | Result |
| --- | --- |
| Rejected | Trade failed, nothing booked, executor halts |
| Anything else, including a failed read | Today's behaviour: booked, `UNVERIFIED` warning |

The explorer error is terminal evidence for that action, so no ledger read
is needed. A deposit that was credited but whose credit is hidden by market
movement (#1765) still logs the `UNVERIFIED` warning, as before.

For a rejection, reuse the existing phase-3 revert sequence unchanged:
`_mark_stranded_usdc(trade, deposit_raw, "hypercore_perp")`,
`diagnose_hyperliquid_vault_redemption_failure()`, `report_failure()`,
return. The reserve allocation stays retained, no quantity is added, and the
existing guards stop the executor from restarting until an operator has
reconciled it.

## Change 2: error log

No new alert format. The diagnosis for phase
`deposit_perp_to_vault_rejected` receives the execution hash, HyperCore's
error, the phase-3 transaction and the runbook path as its original error. It
already logs at ERROR with the vault, equity, perp, spot and Safe balances,
the HyperEVM transaction hashes and the trade's stranded-USDC record, adds a
trade note and becomes the trade's revert reason, which `report_failure()`
and the sequential halt print.

## Change 3: repair helper and runbook

`repair_rejected_hypercore_deposit(state, trade, note)` in
`tradeexecutor/state/repair.py`, beside `repair_unmined_exchange_deposit()`,
which is the same kind of helper: the caller holds the proof, and
`repair_trade()` refuses the trade because its capital is at risk. It works
for both shapes, a fill booked before detection (trade #1931) and a trade
change 1 failed:

- refuses capped, activation-cost and bridge-funded deposits, and a halted
  decision slot that still has unfinished trades;
- makes the counter-trade with `_repair_trade_accounting()`, which credits
  the planned reserve once;
- zeroes the retained allocation and clears the capital-at-risk markers,
  keeping `hypercore_stranded_usdc` as audit metadata;
- unfreezes or closes the position;
- consumes the pending decision slot when the trade belongs to it, as
  `correct-accounts` does after its own deposit recovery, so the executor
  restarts at the next slot without replaying executed siblings.

The operator runbook is `docs/runbooks/hypercore-rejected-deposit-recovery.md`
in the strategies repository: verify by hand, stop and back up, `repair` for
the halted cycle's unsent trades, the helper in the `console`, then
`correct-accounts`, `check-accounts` and restart. It needs an image with this
change. If `correct-accounts` fails after the repair, the executor stays
stopped; the backup is restored only if no sweep was broadcast.

Implementation note: the earlier draft used `repair` for a failed trade.
Measured on state from the real settlement path, `repair` defers the at-risk
trade and cannot unfreeze its position, and the retained allocation needed
zeroing anyway.

## Tests

`tests/hyperliquid/test_hypercore_advisory_deposit.py`, protocol boundaries
mocked, accounting, sequential execution and JSON persistence real:

- The six existing advisory observations pass unchanged; the mocked
  explorer lists no rejection.
- A rejected top-up followed by a buy in another vault: no fill, retained
  allocation, markers, halt, revert reason and a refused restart after a
  save; then `repair_tx_not_generated()` and the helper return the
  allocation, unfreeze the position and let the slot scheduler move on.
- The helper on #1931's booked opening, and refusing a capped deposit
  without changing state.

The `correct-accounts` half of the runbook is existing behaviour and is
confirmed for #1931 by its dry run on production, not by a new test.

## Documentation and release

- `.claude/docs/hypercore-vault.md`: the deposit diagram, policy paragraph,
  known limits and failure table.
- `CHANGELOG.md` entry.
- The runbook and its link from `docs/deployment-and-manual-operations.md`
  are in the strategies repository.

## Known limits

- The helper checks the trade's shape only; whether HyperCore rejected the
  deposit rests on the hand verification.
- `correct-accounts` after a mid-basket halt has not been rehearsed on
  production state.
- If the explorer is unavailable, a rejection is classified as unknown and
  booked, as before, and the repair reverses it afterwards. Equity movement
  that meets the confirmation threshold, or an equity read error within a
  few seconds of the receipt, has the same result.
- The explorer read uses the routing's `HyperliquidSession`, whose adapter
  retries can extend it beyond 15 seconds during an outage.
- Detection reads mainnet only; on testnet the outcome is always unknown.

## Review record

The implementation was simplified after review: a ledger read, an evidence
dataclass, a separate alert format and its trade metadata duplicated the
existing failure diagnosis and were removed.

A Codex `gpt-6.2-sol` review of the earlier, larger draft (CLI 0.172.0,
read-only, 30 November 2026) produced three rules carried into this version:
rejection needs an explorer execution error, not just a missing ledger row;
cash must be booked from the real Safe balance so it cannot be credited
twice; and a halt is only safe on terminal evidence, because a late fill
after a halt has no recovery path.

A second `gpt-6.2-sol` review of the simplified pull request, for conformance
with the framework, led to the Safe and time-window checks on the explorer
entry, the repair helper replacing the console block that imported a private
function, the halted-slot consumption, the failure guidance in the runbook,
`pytest.approx()` for money values, and the documented limits above.
