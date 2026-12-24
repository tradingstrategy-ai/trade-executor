# One hot wallet instance per chain

- Issue: https://github.com/tradingstrategy-ai/strategies/issues/143
- Status: implemented on 2026-12-24, see [Changes during implementation](#changes-during-implementation); plan reviewed twice with Codex CLI (`gpt-6.3-astra`), see [Review record](#review-record)
- Date: 2026-12-24
- Code references: `origin/master` at `4f9b99e2b`. `tradeexecutor/ethereum/cctp/`
  and `tradeexecutor/ethereum/execution.py` are identical in `v1495`, the image
  that crashed; line numbers in other files are for `origin/master` only.

## Problem

The DeFi Ecosystem Vault (ECO) executor crashed on 18 December 2026 with
`NonceMismatch`. Two transactions on Arbitrum, ECO's primary chain, were signed
with hot wallet nonce 87 two seconds apart:

1. `receiveMessage` of CCTP bridge-back trade #114, signed by a throwaway
   `HotWallet` in `CctpBridgeRouting.settle_trade()`
   (`tradeexecutor/ethereum/cctp/routing.py:355-356`), and mined;
2. the approval of the next trade in the same sequential batch, #113, signed by
   the executor's long-lived primary wallet through `LagoonTransactionBuilder`.

`eth_defi.hotwallet.HotWallet` keeps one in-memory nonce counter. Two instances
built from the same key hand out the same nonce unless one learns about the
other's transactions. `check_nonce_mismatch()` in eth-defi requires strict
equality between the signed nonce and the chain, so the second batch is refused
and the live loop terminates.

The cause is not one call site. The executor creates a new `HotWallet` from the
shared account wherever it signs on "another" chain, and it replays saved
signed transactions without telling any wallet:

| Site | What it does today |
| --- | --- |
| `tradeexecutor/ethereum/cctp/routing.py:355` | Clone and sync for every `receiveMessage`, including when the destination is the primary chain. **The ECO crash.** |
| `tradeexecutor/ethereum/cctp/retry.py:187` | Same, for the in-transit retry at startup |
| `tradeexecutor/strategy/generic/generic_router.py:205` | Clone and sync for every satellite trade in `_use_trade_chain()` |
| `tradeexecutor/ethereum/vault/settlement_retry.py:77` | Clone and sync for every satellite claim or reclaim |
| `tradeexecutor/ethereum/ethereum_protocol_adapters.py:772` | Passes the **primary** wallet as `HypercoreVaultRouting.deployer` even when HyperEVM is a satellite; `hypercore_routing.py:2730` later rebinds it to whichever wallet the routing state holds and never restores it |
| `cctp/retry.py:146-170`, `settlement_retry.py:572-587`, `lighter/lighter_pool_routing.py:840-865` | Rebroadcast saved signed bytes after a restart. No wallet allocates the nonce they consume |

Already correct, no change: the Lagoon treasury signs NAV and settlement with
the primary wallet that the transaction builder shares
(`lagoon/vault.py:633-661,1614`), and `LighterPoolRouting` signs new
transactions through the builder it is given (`lighter_pool_routing.py:497-504`).

`tradeexecutor/ethereum/nonce.py` already records the satellite case under
"Known gaps": satellite wallets are throwaway objects with no registry, and the
`wallets` argument of `refresh_hot_wallet_nonces()` is a chain-to-wallet
mapping "so that persistent per-chain wallets can be passed here without
changing the signature, should they be introduced". This plan introduces them.

### Why tests did not catch it

- Fork tests set `CctpBridgeRouting.skip_attestation=True`, which returns before
  phase 3, so `receiveMessage` is never signed in a multi-trade cycle.
- `tests/ethereum/test_cctp_settlement.py` builds a bridge-out, mocks both
  signing layers and never signs a following primary-chain transaction.

## Goal and scope

Within one executor process, exactly one `HotWallet` object signs for a given
chain, and every component obtains it from the same place.

A literal single instance for all chains is not possible: a `HotWallet` holds a
single counter and each chain has its own nonce sequence. "Single instance"
therefore means one per chain. The primary chain's instance is the object
created in `bootstrap.py:738`, which the sync model and the execution model's
transaction builder already share.

Order of preference, as agreed:

1. **Propagate the one instance** to every in-process signer.
2. **Resynchronise the nonce** only where propagation cannot help. That is two
   cases: a saved signed transaction is replayed, so no wallet allocates its
   nonce; and another process uses the same key (CLI commands, manual Safe
   transactions).

Every counter stays **raise-only** in live operation, on every chain. Nothing in
this plan lowers a live counter.

Out of scope:

- Repairing ECO's state and restarting it. That is tracked in strategies #143.
- `Web3Config.add_hot_wallet_signing()` (console only), which syncs one wallet
  against every connection in turn.
- Changes to eth-defi. `HotWallet` and `check_nonce_mismatch()` are used as is.
- CLI commands that only build their own `HotWallet.from_private_key()` and do
  not run alongside a bootstrapped execution model. `correct_accounts.py` uses
  two instances in one command but resynchronises them explicitly
  (lines 1421-1425); leave it.
- Comparing against the `pending` count instead of `latest` in
  `refresh_hot_wallet_nonces()` (`nonce.py:223`). It would detect external
  pending transactions earlier, but it is a separate behaviour change.

## Design

### Registry on `Web3Config`

`Web3Config` is the one object that already reaches the signing sites:
bootstrap, `CctpBridgeRouting.web3config`, `EthereumPairConfigurator.web3config`
used by `GenericRouting` (`ethereum_protocol_adapters.py:1025`), the
`web3config` argument of the CCTP retry, and `execution_model.web3config`
(`bootstrap.py:781`) used by `ExecutionLoop.refresh_nonces()`. It is keyed by
`ChainId` and already resolves synthetic custody chains (9999 to 999, 9998 to 1)
in `get_connection()`. No new class is added.

```python
# tradeexecutor/ethereum/web3config.py

#: The one HotWallet that signs for each chain in this process.
#: Filled by set_hot_wallet() at bootstrap and lazily by get_hot_wallet().
hot_wallets: dict[ChainId, HotWallet] = field(default_factory=dict)

def set_hot_wallet(self, chain_id: ChainId, hot_wallet: HotWallet) -> None:
    """Register the executor's primary-chain wallet. Called once, at bootstrap."""

def get_hot_wallet(self, chain_id: ChainId) -> HotWallet:
    """Return the single wallet that signs for ``chain_id``.

    The primary chain returns the bootstrap instance. A satellite chain gets
    one ``HotWallet(primary.account)``, kept for the life of the process.
    Synthetic chain ids are normalised with ``normalise_custody_chain_id()``
    exactly as ``get_connection()`` does, so 9999 and 999 share one wallet.

    A wallet whose counter has not been read yet is synced from its chain's
    connection before it is returned.

    Raises if no primary wallet has been registered.
    """
```

There is no clone fallback. The registry is only reached on multichain paths: a
CCTP bridge, a satellite trade, a satellite claim, or Hypercore on a satellite.
A missing registration on such a path is a wiring error and must stop the
executor before it signs, not fall back to the behaviour that caused this
incident. Single-chain executors never call `get_hot_wallet()`.

### Registration

In the live-trading branch of `create_execution_and_sync_model()`
(`tradeexecutor/cli/bootstrap.py`), register the `hot_wallet` created at
line 738 itself, under the chain key of the connection that
`web3config.get_default()` returns. Do not reach it through
`execution_model.tx_builder`: with `TradeRouting.ignore` the execution model is
a `DummyExecutionModel` with no transaction builder (`bootstrap.py:329-335`,
`strategy/dummy.py:19-20`), and registration must not break that monitoring
path. `refresh_nonces()` no longer needs its own chain rule once it reads the
registry.

Implementation checks:

- `sync_model.get_hot_wallet()` and `execution_model.tx_builder.hot_wallet` are
  the same object for the Lagoon and plain hot wallet sync models
  (`lagoon/vault.py:661`, `hot_wallet_sync_model.py:59`).
- The `vault_trade` runtime builds its execution model through
  `create_execution_and_sync_model()` (`cli/vault_trade/setup.py:474-481`), and
  a replacement simulated runtime brings its own registered `web3config`
  (`setup.py:155-156`).

### Call sites: option 1

| Site | Change |
| --- | --- |
| `cctp/routing.py:355` | `dest_wallet = self.web3config.get_hot_wallet(ChainId(dest_chain_id))`. For a bridge-back this is the primary instance, so its counter advances with `receiveMessage`. `self._hot_wallet` cannot be used: it is whichever wallet signed the burn, a satellite wallet for a bridge-back |
| `cctp/retry.py:187` | Same, from the `web3config` argument |
| `generic_router.py:205` | `satellite_wallet = web3config.get_hot_wallet(ChainId(trade_chain_id))`. Drop the per-trade `sync_nonce()`. The builder is still created per trade; the wallet is not |
| `settlement_retry.py:77` | Take the satellite wallet from the `web3config` the settlement resolver already holds (`execution_model.web3config`). Keep the raise-only `sync_nonce()` at line 688 |
| `ethereum_protocol_adapters.py:772` | The Hypercore factory has no `web3config` parameter; read it from `execution_model.web3config`. When the Hypercore chain differs from `execution_model.tx_builder.chain_id`, pass `web3config.get_hot_wallet(...)` for that chain as `deployer`, so the primary wallet is never synced against HyperEVM. The rebinding at `hypercore_routing.py:2730` then assigns the same object; keep it and correct its comment |
| `cli/loop.py:752` `refresh_nonces()` | Pass the whole registry: `refresh_hot_wallet_nonces(web3config, web3config.hot_wallets, context=context)`. The function itself is unchanged and stays raise-only |
| `cli/commands/reclaim_satellites.py:318,360,406` | This command bootstraps an execution model and calls the changed CCTP retry in the same process (lines 541-557, 686-706). Replace its three `HotWallet.from_private_key()` signers with `web3config.get_hot_wallet()` for the chain each one signs on. `_complete_unrecorded_burn()` already receives `web3config`; `_bridge_satellite_to_master()` does not (lines 330-340), so pass it in from the caller at lines 728-737 |
| `cli/vault_trade/runner.py:2491-2497` | After `restore_simulated_snapshots()` reverts the forks, reset and resync **every** registered wallet, not only the primary. The comment there relies on satellite wallets being disposable. This is the one place a counter is lowered, and only against a reverted Anvil fork |

### Replayed saved transactions: option 2

After a restart the wallet is read from the chain. If a saved signed
transaction with nonce N is not in any mempool, the wallet starts at N. The
recovery code then rebroadcasts the saved bytes, which consume N, and the next
signature (for example the startup NAV post at `cli/loop.py:1594`, before the
first scheduled `refresh_nonces()`) also takes N. This is the ECO failure
reached through a different door.

Rule: a recovery sweep reserves the nonces of the saved transactions it will
replay **before it signs anything new**. Reserving means raising the wallet of
that chain to at least `tx.nonce + 1`; it never lowers a counter. One small
helper in `tradeexecutor/ethereum/nonce.py` applies it. It is a comparison and
an assignment, not an RPC read, so a lagging node cannot defeat it, and a saved
transaction that is already mined or whose nonce is already spent has no
effect because the synced counter is already past it.

Reserving only just before each submission is too late: a sweep handles its
trades one by one and can sign a fresh transaction for one trade before it
reaches another trade's saved bytes on the same chain. So each sweep makes one
pass over its own trades first:

| Sweep | Saved transactions to reserve | Wallet |
| --- | --- | --- |
| `check_and_retry_cctp_in_transit()` (`cctp/retry.py:78-92`) | The saved `receiveMessage` of each in-transit trade (`retry.py:122-125`) | `web3config.get_hot_wallet()` for the destination chain |
| Vault settlement sweep (`settlement_retry.py:328-337`) | The saved claim or reclaim of each pending trade (`settlement_retry.py:572-587`), and the saved transactions of Lighter pool trades (`lighter_pool_routing.py:518-525,686-688`) | The wallet of the builder `_get_chain_aware_tx_builder()` returns, and `ctx.tx_builder.hot_wallet` for Lighter. Do not use a registry-only lookup here: the primary-chain builder works without a registry, which `scripts/manual-ostium-v15-test-trade.py:367-378` relies on |
| `reclaim-satellites` (`reclaim_satellites.py:686-706`) | The saved receives of the in-transit trades it is about to retry, before it signs receives for unrecorded burns | `web3config.get_hot_wallet()` for the destination chain |

Other processes using the key are covered by the existing task-start
`refresh_nonces()`, which now sees satellite wallets too. That closes the
"satellite chain wallets are not covered" gap in `nonce.py`.

### When `receiveMessage` cannot be submitted

`receiveMessage` for a bridge-back now consumes a nonce from the primary
wallet. If the broadcast or the receipt wait raises, the handler at
`cctp/routing.py:370-381` marks the trade in transit and keeps the signed
transaction on the trade. The counter is **not** rolled back: an RPC error does
not prove that no node accepted the transaction, and the same handler covers
receipt timeouts after a successful submission.

What follows uses existing mechanisms:

1. `_execute_trades_sequentially()` expires the remaining trades and raises
   `ExecutionHaltableIssue` (`execution.py:959-967`), so nothing else is signed
   in that batch.
2. If the receive never reaches a node, the primary counter is one ahead of
   the chain and the executor stops at its next primary-chain transaction. A
   trade batch fails `check_nonce_mismatch()`. A Lagoon NAV post does not pass
   through that check: it uses `wait_and_broadcast_multiple_nodes_mev_blocker()`
   (`lagoon/vault.py:1614-1618`), so it is submitted with the gapped nonce and
   the task ends in `ConfirmationTimedOut`. Either way the loop terminates.
3. On restart, `check_and_retry_cctp_in_transit()` replays the saved bytes
   (`cli/loop.py:1539-1547`) and, with the rule above, reserves their nonce.

Before this change the throwaway wallet hid step 2: the primary wallet reused
the nonce, which made the saved receive permanently unminable and left the
startup retry rebroadcasting it without effect.

## Accepted residual risks

- **A signed and then discarded satellite transaction needs a restart.** Today
  a satellite wallet is re-read for every trade, which silently repairs a
  counter left ahead by a discarded signature. A persistent raise-only counter
  does not, so the next trade on that chain fails the nonce check and the loop
  stops. The primary chain already behaves this way ("Known gaps" in
  `nonce.py`). Re-reading satellite counters at task start was considered and
  rejected: a claim can time out and stay pending across tasks
  (`settlement_retry.py:708-720`), and a node that does not hold that pending
  transaction would hand its nonce out again.
- **A NAV post signed behind an unsent `receiveMessage` may stay queued.** In
  the case above, the NAV transaction with the gapped nonce can remain in a
  mempool after the loop has stopped. When the restart replays the receive, the
  queued NAV transaction may become minable and compete with the fresh one.
  This was not tested. Today the same starting point leaves the bridge
  permanently in transit instead, so it is not a new class of outage, but it
  should be watched for in the first recovery of this kind.
- **Reservation is per sweep, not across sweeps.** At startup the CCTP retry
  runs before the vault settlement sweep. A fresh `receiveMessage` signed by
  the first can still take the nonce of a saved, never-submitted claim that the
  second would replay on the same chain. The claim then fails to rebroadcast
  and stays pending for an operator, as it does today.
- **Process death between submitting `receiveMessage` and saving state** is
  unchanged by this plan. `settle_trade()` does not call `checkpoint_state()`
  before the first submission, unlike the retry path
  (`cctp/retry.py:206-212`). Adding that checkpoint needs the in-transit
  metadata and bridge capital lock (`state/state.py:1209-1233`) to be applied
  exactly once, so it is a separate change.

## Implementation steps

1. Add `hot_wallets`, `set_hot_wallet()` and `get_hot_wallet()` to `Web3Config`.
2. Register the primary wallet in `create_execution_and_sync_model()`.
3. Switch the call sites in the table to the registry.
4. Add the reservation helper to `nonce.py` and call it at the start of the
   three recovery sweeps.
5. Pass the registry to `refresh_hot_wallet_nonces()` in `refresh_nonces()`.
6. Reset all registered wallets after a simulation snapshot restore.
7. Update the `nonce.py` module docstring and "Known gaps", and the comments at
   `generic_router.py:203-204`, `hypercore_routing.py:2723-2726` and
   `vault_trade/runner.py:2493-2494`.
8. Tests below.
9. Changelog entry and pull request with Why, Lessons learnt and Summary.

## Tests

Keep to one regression and one failure case per behaviour.

| Test | File | Proves |
| --- | --- | --- |
| Bridge-back to the primary chain, then a primary-chain signature | `tests/ethereum/test_cctp_settlement.py` | Build a real bridge-back as `test_cctp_in_transit_lifecycle.py:399-439` does, register a real `HotWallet` at nonce N for the destination chain, and do not mock `HotWalletTransactionBuilder`. `settle_trade()` signs `receiveMessage` with N, the registered wallet moves to N+1, and a following Lagoon-builder signature gets N+1. This is the ECO sequence and fails on `origin/master` |
| `receiveMessage` submission raises | same file | The trade is in transit, the signed receive is still on the trade, and the registered wallet stays at N+1 |
| Restart replay, then another signature | `tests/ethereum/test_cctp_in_transit_lifecycle.py` | A registered wallet freshly synced at N, one in-transit trade with a saved receive at nonce N and a second in-transit trade to the same chain that needs a fresh receive, listed first: the saved receive keeps N, the fresh one is signed with N+1 and the wallet ends at N+2 |
| Bootstrap without a transaction builder | existing bootstrap or CLI test for `TradeRouting.ignore` | `create_execution_and_sync_model()` still returns a `DummyExecutionModel` and registers the wallet |
| Registry identity and refresh | `tests/ethereum/test_hot_wallet_nonce_refresh.py` | The primary chain returns the registered object; a satellite returns the same lazily created object on repeated calls; `get_hot_wallet()` raises when nothing is registered; `refresh_nonces()` adopts an outside transaction on the satellite and never lowers a counter. The module has one Anvil fixture today (lines 28-54); add a second Anvil instance so the two chains have independent transaction counts |
| Two satellite trades in one task | `tests/test_generic_router_hypercore_satellite.py` | Two `_use_trade_chain()` entries for one satellite chain yield the same wallet. Give the test's `SimpleNamespace` configuration a real registry, and replace the broad `pytest.raises(Exception)` at lines 102-115 and 170-184 with a specific expectation so a missing registry method cannot pass as the expected failure |

Fixtures that attach a `web3config` by hand must register their wallet:
`tests/mainnet_fork/test_lagoon_vault_from_bridge.py:424-434` and
`tests/mainnet_fork/test_xchain_master_vault_multichain.py:349-359`. The
existing settlement tests build `MagicMock(spec=Web3Config)`; give
`_make_routing()` a wallet to return from `get_hot_wallet()`.

Regression runs, one module at a time, with the repository's
`source .local-test.env && poetry run pytest <path>` convention: the five files
above, `tests/ethereum/test_cctp_bridge_start.py`,
`tests/mainnet_fork/test_lagoon_vault_from_bridge.py` and
`tests/mainnet_fork/test_xchain_master_vault_multichain.py`. The last three
need fork RPC access, and `test_cctp_bridge_start.py` also needs a Trading
Strategy API key; if either is unavailable, report that as a gap.

The fork tests still skip attestation, so they do not exercise the live
`receiveMessage` path. The unit regression is the evidence for the fix. A fork
test that runs phase 3 with `replace_attester_on_fork()` is a possible
follow-up, not part of this change.

## Acceptance criteria

- `git grep -nE "HotWallet\([a-z_.]*\.account\)" tradeexecutor/ethereum tradeexecutor/strategy`
  matches only `Web3Config.get_hot_wallet()`.
- The ECO regression test fails on `origin/master` and passes on the branch.
- The restart replay test fails on `origin/master` and passes on the branch.

## Rollout

1. Merge, release with `scripts/release.sh`, and verify the image revision.
2. Follow strategies #143 for ECO: establish the Safe balance, resolve trades
   #113 and #112, then restart on the new tag.
3. Companion pull request in `strategies`: add the bug to the "Bugs and
   workarounds" table and the `NonceMismatch`-after-CCTP-receive symptom to
   "Recognising trouble" in `docs/deployment-and-manual-operations.md`.

Whether Hyper-AI, LIX and Lighter-AI can reach the same ordering was not
checked for this plan. They pick the change up on their next image update.

## Changes during implementation

- **Saved receives are replayed first, not only reserved.** A fresh receive
  signed with nonce N+1 cannot be mined until the saved one with N is sent. With
  reservation alone, a fresh trade listed first waits out its 120-second receipt
  timeout and stays in transit, and the executor then refuses to start.
  `check_and_retry_cctp_in_transit()` now processes trades with a saved receive
  first, in nonce order. `lagoon-reclaim-satellites` retries in-transit trades before it
  completes unrecorded burns, so it needs no reservation call of its own.
- **The vault sweep reserves by the chain each saved transaction records**,
  not by protocol. This covers claims and Lighter pool deposits with one rule.
  Transactions with a recorded receipt are left out.
- **The vault sweep also sends saved claims first, in nonce order.** Otherwise a
  fresh claim waits out its receipt timeout behind them, and its unreconciled
  payout stops the Lagoon treasury sync at startup. Found in the code review
  with Codex CLI, model `gpt-6.1-sol`, on 24 December 2026.
- **A saved transaction on a chain without a connection is skipped** in the
  reservation pass. Nothing can be signed there, and one such trade must not
  stop the sweep for the others.
- **Reservation skips transactions signed by another key**, so a rotated
  asset-manager key does not push the new wallet's counter ahead.
- **More hand-built test configurations needed the registry** than listed:
  `test_perform_test_trade_crosschain.py` and
  `test_vault_async_lagoon_erc_7540.py`.

Further residual risks:

- If a saved transaction's nonce is higher than the wallet's counter, reserving
  it leaves a gap that a restart does not repair. The reservation is logged as a
  warning with both values.
- The nonce refresh at task start now reads every satellite chain signed for
  since startup. If all providers of one of them fail, the live loop stops, even
  when the task signs nothing there. See
  [When a provider fails](../../docs/json-rpc.md#when-a-provider-fails).
- If one saved receive reverted and another was never sent, the fresh receive
  that replaces the first can wait out its timeout, and startup needs a second
  attempt.

## Review record

Reviewed read-only with Codex CLI 0.180.0, model `gpt-6.3-astra`, on
24 December 2026 against `origin/master` at `4f9b99e2b` and eth-defi
`b90d6d4ca`. Each finding was checked against the cited code before the plan
was changed. No tests were run by the reviewer.

| Finding | Disposition |
| --- | --- |
| Blocking: rolling the counter back after an unsent `receiveMessage` is unsafe, and the batch already halts | Accepted. Rollback removed; see "When `receiveMessage` cannot be submitted" |
| Blocking: re-reading satellite counters at task start can hand out a nonce held by our own pending claim | Accepted. All counters are raise-only; the trade-off is under "Accepted residual risks" |
| Blocking: replaying saved signed bytes bypasses the shared counter | Accepted. Added "Replayed saved transactions" and a restart regression test |
| Simulation snapshot restore resets only the primary wallet | Accepted. Added to the call-site table |
| Hypercore factory has no `web3config`; remove clone fallbacks and refuse missing registration | Accepted |
| `reclaim_satellites` mixes its own signers with the bootstrapped model | Accepted. Added to the call-site table |
| Test fixtures: bridge-out mock, single Anvil chain, unregistered fork fixtures, broad exception assertion | Accepted. Tests section rewritten |
| Checkpoint the first `receiveMessage` before submission | Deferred. Recorded under "Accepted residual risks" because it changes when in-transit accounting is applied |
| Use the `pending` count in the refresh comparison | Not included. Listed as out of scope |
| Drop the shared chain-resolution helper; the "identical to `v1495`" claim was too broad | Accepted |

Second pass, blocking findings only, same model and revisions:

| Finding | Disposition |
| --- | --- |
| Registration through `execution_model.tx_builder` crashes bootstrap for `TradeRouting.ignore` | Accepted. Register the wallet created at `bootstrap.py:738` directly |
| `_bridge_satellite_to_master()` has no `web3config` | Accepted. Pass it in from the caller |
| Reserving a replayed nonce just before submission can be too late within a sweep | Accepted. Each sweep reserves first; the cross-sweep case is under "Accepted residual risks" |
| NAV posting does not pass through the strict nonce check | Accepted. Statement corrected and the queued-transaction risk recorded |
| A registry-only wallet lookup would break the manual Ostium claim script | Accepted. The settlement sweep uses the builder's wallet |

The second pass confirmed the reservation rule at all three sites and that
refusing instead of falling back is safe on the bootstrapped signing paths it
reviewed. The changes made after it were not reviewed again.

Not verified by any pass: test results, fork RPC availability, mempool
behaviour of a gapped NAV transaction, and whether any live satellite path
signs a transaction and then discards it.
