# JSON-RPC behaviour in live execution

Read this before writing code that signs, broadcasts or waits for a transaction,
or that reads contract state after one. A test on Anvil cannot show most of the
problems below, because Anvil is a single node that always agrees with itself.
For block mining and confirmations in tests, see
[Blocks and confirmations on Anvil](testing.md#blocks-and-confirmations-on-anvil).

A live `Web3` connection from `create_multi_provider_web3()` has several
providers behind it, and each provider can balance requests across several
nodes. Two consecutive calls can be answered by nodes at different blocks.

## Rules

| When you | Do this | Why |
| --- | --- | --- |
| Sign for any chain | Take the wallet from `Web3Config.get_hot_wallet()` or the transaction builder you were given. Never build `HotWallet(other.account)` | A `HotWallet` counts nonces in memory. Two objects for one key and chain sign with the same nonce |
| Read state that depends on a transaction | Wait with `wait_for_transaction_receipt_robust()` first | web3.py returns when the first node has the receipt. The next `eth_call` can reach a node that has not applied the block |
| Resynchronise a nonce | Call `HotWallet.sync_nonce()`, which only raises the counter. Do not lower it on a live chain | A lagging node, or a transaction that is not mined yet, makes the chain's count look too low |
| Rebroadcast a transaction saved in the state | Call `reserve_saved_transaction_nonce()` for every saved transaction before signing a new one, and send saved ones in nonce order | After a restart the chain does not know a transaction that never reached a node, so its nonce looks free |
| Handle a failed broadcast | Keep the signed transaction and its nonce | An error does not prove that every node refused the transaction |
| Get a revert from a read just after a transaction | Consider a lagging node before treating it as final. Retry with a limit and log the active provider | A revert is a valid response, so `FallbackProvider` does not try another node |

## One wallet per chain

[`Web3Config`](../tradeexecutor/ethereum/web3config.py) owns the wallets.
Bootstrap registers the primary chain's wallet, which the sync model and the
transaction builder also use. `get_hot_wallet()` creates a satellite chain's
wallet when the chain is first signed for, and returns the same object after that.

This rule comes from the DeFi Ecosystem Vault stopping on 18 December 2026. The
Cross-Chain Transfer Protocol (CCTP) routing signed `receiveMessage` on Arbitrum
with a temporary copy of the wallet, using nonce 87. The executor's own wallet
did not know, and signed the next trade with nonce 87 too. See the
[incident report](https://github.com/tradingstrategy-ai/strategies/issues/143).

A hand-built `Web3Config` in a test or script must call `set_hot_wallet()`.
Otherwise `get_hot_wallet()` raises `RuntimeError`.

## What each check protects against

- **`check_nonce_mismatch()`** in eth-defi runs before a trade batch is
  broadcast. If the first read disagrees with the signed nonce, it samples every
  node and trusts the one with the highest block. A single lagging node does not
  cause `NonceMismatch`; a real duplicate or gap does. Lagoon share price
  updates and other transactions sent through the MEV blocker path skip it.
- **`refresh_hot_wallet_nonces()`** runs at the start of each scheduled task and
  picks up transactions sent by another process with the same key. It does not
  run between the trades of one cycle.
- **`wait_for_transaction_receipt_robust()`** waits until all read providers have
  the receipt and enough blocks have passed, 25 seconds by default. At the
  timeout, one provider that agrees is enough.

## When a provider fails

`FallbackProvider` retries failed requests on the next provider. When every
retry fails, the exception reaches the caller, and an exception in a scheduled
task stops the live loop.

`refresh_hot_wallet_nonces()` reads the primary chain and every satellite chain
signed for since startup. An outage of one satellite's providers therefore stops
the task even when the task needs no transaction on that chain.

When adding a read for a chain that the current task may not need, decide
whether its failure should stop the executor. If it should not, catch the error
for that chain, log the chain name, and continue.
