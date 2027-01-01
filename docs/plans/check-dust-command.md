# Dust report command for the morning check

Status on 1 January 2027: implemented in this pull request. The morning check
step is in a companion strategies pull request. Not released yet.

## Goal

The operator's morning check shows, for every live executor, how much value sits
in its Safes and venue accounts without being counted in its state. It prints one table
with the executor, the account, the sub-account and the amount, and a total row.
The operator then decides whether a clean-up is worth it.

The report is a `trade-executor` command, `check-dust`, run on the executor
server with the service's own Docker Compose definition, as `check-accounts` and
`correct-accounts` are. It reads the same state file and environment as the live
executor and reuses the readers of `check-accounts` and the clean-up commands
instead of a second implementation.

Not goals: cleaning anything, modelling dust in the state, or changing the net
asset value.

## Background

Dust builds up in four places. Amounts are from 1 January 2027.

| Place | How it arises | Seen |
| --- | --- | --- |
| HyperCore spot and perp USDC of the Safe | Failed or rounded transfers, and the 0.50 USDC fee float that transit recovery leaves on purpose | Hyper-AI 0.51, DeFi Ecosystem 0.49 |
| Equity in HyperCore vaults without an open or frozen position | A full close leaves about 6.50 USDC and writes it off | Hyper-AI about 126 in 54 vaults, DeFi Ecosystem 6.50 in 1 |
| Lighter accounts of the Safe | Collateral left in an account without a position | None |
| Tokens in the Safes on each chain | A closed position leaves a few raw units of a vault share or token; a reserve balance differs from the state by a rounding amount | Not measured: the prototype did not read the chains |

The figures come from a prototype script that read public APIs. It duplicated the
executor's rules in a second code base, so this command replaces it.

## Assumptions

- The command is read-only: it sends no transaction and does not write the state
  file. It takes no state lock and runs beside the live executor.
- It is run when no trade is in progress. The morning check runs hours after the
  daily cycle. The command does not detect trades in progress; a balance that is
  passing through an account during a trade would be reported as dust.

## Design

### 1. The `check-dust` command in trade-executor

```shell
docker compose run --rm -T --no-deps <id> check-dust
```

It takes the options of `check-accounts` that a state-only reader needs: the
strategy file, the state file, the asset management mode, the vault and adapter
addresses and the JSON-RPC options. It builds its connections as `check-accounts` does, with
`create_sync_model(..., hot_wallet=None)` and `configure_account_check()`, so it
needs no signer and reads every chain of a multichain deployment. It does not
build the trading universe: the tokens to read come from the state.

It prints one table and exits with 0. If a venue cannot be read, the exception
stops the command with a non-zero status, so an unread account is never shown as
empty.

```text
Executor   Account               Sub-account                               Amount       Value (USD)  Note
hyper-ai   Safe 0x.. HyperCore   Spot USDC                                   0.008542      0.008542
hyper-ai   Safe 0x.. HyperCore   Perp withdrawable USDC                      0.500000      0.500000
hyper-ai   Safe 0x.. HyperCore   Vaults without a position (54)            126.356775    126.356775  1 over 8 USDC
hyper-ai   Total                                                                         126.865317
```

| Rows | Dust | Read with |
| --- | --- | --- |
| Tokens in the Safes | For every token the state has ever held, reserves included, the on-chain balance above the amount the state expects. A closed position expects zero, so its leftover units are dust. One row per token and chain with a difference. The value is 1:1 for a reserve and the amount at the position's last price otherwise, or empty when the state gives none. Loan tokens are listed without a value | `calculate_account_corrections(pair_universe=None, ..., all_balances=True)`, the comparison `check-accounts` runs. It takes the token list from `build_expected_asset_map(state.portfolio)` and reads balances through `sync_model.fetch_onchain_balances()`, the multichain reader `check-accounts` uses |
| HyperCore spot, perp | The Safe's USDC on spot and its withdrawable USDC on perp | The Hyperliquid reads of `fetch_hypercore_dust_snapshot()` in `ethereum/vault/hypercore_dust_claim.py`, which the dust claim uses too |
| HyperCore vaults without a position | Equity in vaults with no open or frozen position, as one row. The note counts vaults above `HYPERCORE_ACCEPTED_RESIDUAL_USD` (8 USDC), which need a look before a clean-up | The same reads and `get_state_hypercore_vault_addresses()` |
| Lighter accounts | Collateral of each account of the Safe that has no open or frozen position in the state. For the pool account, the live collateral above the recorded idle amount | The public account reader in `exchange_account/lighter.py` and `portfolio.lighter_idle_collateral` |

Notes on the reuse:

- **Universe.** `calculate_account_corrections()` required a pair universe,
  although `build_expected_asset_map()` accepts none. It now accepts none and
  then checks only the tokens in the state. `check-accounts` keeps passing its
  universe.
- **Token reader.** The reader is the one `check-accounts` uses. It picks the
  right connection and block for each chain, and calls `balanceOf()` once per
  token. That is a few dozen calls for the largest state, so there is no faster
  reader.
- **The Safe address.** A Lagoon deployment uses the same Safe address on every
  chain, and `configure_account_check()` validates that. The HyperCore and
  Lighter reads use that address from the sync model. The command does not call
  `resolve_hypercore_custody()`, which needs the satellite vaults that only the
  signing bootstrap builds.
- **No double counting.** The token comparison leaves out exchange accounts,
  HyperCore vaults and Lighter pools, so they appear only in their own rows. The
  HyperEVM USDC balance of the Safe appears only as a token row.
- **Closed bridge positions.** For a closed bridge position with a mismatch,
  the comparison expects the bridge's remaining capital, not zero, and the
  difference can exceed what the Safe holds. For these the report shows the
  actual Safe balance as the dust.

Token rows show the holding address that the comparison reports, which is the
Safe. A token the state has never held is not found: the command reads only the
tokens in the state, as `check-accounts` does without a universe. A balance below the
state's amount is not dust. It is shown with "below state" in the note and left
out of the total, and `check-accounts` is the command that judges it.

The command supports Lagoon vaults only, as all live executors are. The token
comparison always runs. The HyperCore rows appear for an executor
whose state has HyperCore vault positions. The Lighter rows appear when the
state has Lighter positions, recorded Lighter accounts or recorded idle
collateral, since collateral can sit in an account before the first purchase.

New code: `cli/commands/check_dust.py`, registered in `cli/main.py`. The row
building is a few functions in the same module. No new state, no new options.

Left out on purpose: JSON output, a per-vault listing, claimable estimates and
detection of trades in progress.

### 2. The morning check in strategies

The checklist skill gains a step, "Check for dust". All executors run on
`trade-executor-4-tailscale`, so that is the only server. Through the
SSH master connection that the check already has open, the step runs the command
for every running service with `docker compose run --rm -T --no-deps --pull never
<id> check-dust </dev/null`:

- Each executor is checked with the image its container runs, and nothing is
  pulled.
- `</dev/null` is required when the loop is sent over SSH: Compose otherwise
  reads the rest of the script.
- An image older than the release with `check-dust` fails with "No such command".
  That executor is reported as not checked.
- The agent copies the rows into one table in the report and adds a grand total
  row, naming any executor that was not checked.

The step then says how to act:

- Nothing is cleaned during the check. Report the table and ask.
- On the operator's request, follow "Cleaning up HyperCore dust" in
  `docs/deployment-and-manual-operations.md`, one executor at a time, and run
  `check-dust` again afterwards. A clean-up does not recover everything:
  HyperCore refused the 6.50 USDC Bunny claim on 1 January 2027.
- Token dust in a Safe needs no action by default. `correct-accounts` ignores
  differences inside its tolerances, such as 0.5% of the USDC reserve, so it
  does not absorb every row. Run it only on the operator's request, with the
  service stopped, as the manual operations guide describes.
- A vault over 8 USDC or Lighter collateral is not routine dust. Take it to the
  root cause step; the Lighter runbooks are linked there.

## Tests

`tests/hyperliquid/test_check_dust.py` uses a real state and mocked balances and
venue APIs:

1. The command on a fund with 0.49 USDC on spot, vault leftovers of 6.50 and 9
   USDC, one open vault position and a few raw units of a closed position's token
   in the Safe. It exits with 0, the open position is not counted, the total is
   the sum, no signer is created and the state file does not change.
2. Lighter accounts that are tracked, idle and unknown, a bridge that closed
   overdrawn and a reserve below the state.

On 1 January 2027 the command was also run from a developer computer against
copies of six live states with public chain and venue data. Each run took 14 to
47 seconds. It reported 126.55 USD for `hyper-ai`, 6.99 USD for
`defi-ecosystem-vault` and nothing for `lix`, `lighter-ai`, `master-vault` and
`gmx-ai`. All tokens in the first two Safes matched their state exactly.

## Rollout

1. Merge and release trade-executor. Nothing changes for running executors.
2. An executor appears in the report once it runs the new image. Updating the
   executors is a separate operator decision.
3. Merge the strategies pull request with the released tag.
