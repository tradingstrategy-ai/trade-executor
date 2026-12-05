# Estimate gas for live Lagoon treasury transactions

## Production incident

On 5 December 2026 at 00:47 CET, the ECO vault's forced cycle on executor
`v1491` revalued the portfolio to 2,594.203576 USDC and attempted to publish
it to the strategy's Lagoon treasury on Arbitrum. The signed
`updateNewTotalAssets` transaction used 500,000 gas and nonce 58. Goldsky and
dRPC both rejected it with `intrinsic gas too low`. Neither provider showed a
transaction or receipt, and both reported latest and pending nonce 58. The run
stopped before the strategy decision. Production state stayed at cycle 2 and
trade ID 54 after repair, with the Ethereum synUSDx deposit request still
awaiting settlement.

Goldsky, dRPC and the configured production RPC pool all estimated
1,146,653 gas for the exact call at Arbitrum block 530263056 (00:47:00 CET).
At block 530264555, the same call estimated 314,403 gas. Arbitrum converts
the cost of posting transaction data to Ethereum into L2 gas units, so the
gas requirement can change between identical calls. Both providers rejected
the historical estimate when the request included the old 500,000 cap.

Settlement has the same 500,000-gas limit. Both providers reported 922,146
gas for the NAV call's Ethereum posting component and 1,476,524 gas for the
wrapped settlement call's posting component at block 530263056, using
`NodeInterface.gasEstimateL1Component`. The latter measures the data cost
without executing settlement. The stopped run never got far enough to submit
settlement.

[Arbitrum gas estimation](https://docs.arbitrum.io/arbitrum-essentials/how-to-estimate-gas) ·
[NodeInterface reference](https://docs.arbitrum.io/arbitrum-essentials/nodeinterface/reference)

## Implementation

1. In [`vault.py`](../../tradeexecutor/ethereum/lagoon/vault.py), share one
   private signing helper between the live NAV and settlement calls and
   `_transact_anvil_sequentially`. Give the helper a keyword-only
   `gas_limit: int | None = None`. With `None`, call
   `func.estimate_gas({"from": hot_wallet.address})` on the bound contract's
   existing Web3 connection and use `estimate + 100_000` as the limit. The
   estimate uses the exact calldata and sender and leaves the gas field
   unset. Forward an explicit limit unchanged. Both live calls use the
   default and the existing Anvil/test path supplies its explicit limits.
   The examples above would sign with 1,246,653 and 414,403 gas respectively.
   A price jump between estimation and broadcast can still exceed the margin.
2. Keep the robust NAV receipt wait before settlement preflight and gas
   estimation. Log the confirmed NAV hash and block number. Remove the
   hardcoded gas field from the settlement simulation so the node can
   evaluate the actual GuardV0 call at the prevailing gas requirement.
   Keep `eth_call` for preflight, including the stale-NAV retry and custom
   error decoding for guard deferrals. Estimate and sign only when that
   preflight permits settlement. If the estimate still fails, report it
   before signing settlement. The confirmed NAV remains visible onchain
   and in the log.
3. Log the call, contract address, estimate and selected limit before signing.
   Surface an estimate failure before the signer allocates a nonce. Pass
   the resolved integer to the existing hot-wallet signer and keep its fee
   pricing and the current broadcast and receipt handling.

Live startup and regular trading cycles publish treasury NAV through
`LagoonVaultSyncModel.sync_treasury()`. The fix is local to that executor
path and requires no new CLI option, strategy setting or state migration.
See the [treasury settlement flow](../../.claude/docs/lagoon-treasury-settlement.md).

## Validation

1. Extend the existing Lagoon treasury test fixtures in
   [`tests/lagoon/test_lagoon_guard_settlement.py`](../../tests/lagoon/test_lagoon_guard_settlement.py).
   Exercise `sync_treasury(post_valuation=True)` with a real queued deposit.
   Set `sync_model.anvil = False` to exercise live signing and forward
   `wait_and_broadcast_multiple_nodes_mev_blocker` to the isolated Base
   Anvil node. Wrap the real contract gas estimates to verify the sender
   and calls, then inject the historical NAV estimate because Base Anvil
   cannot reproduce Arbitrum's Ethereum posting fee. Assert from the mined
   transactions that NAV uses 1,246,653 gas and settlement uses its own
   estimate plus 100,000. Verify the NAV receipt succeeds before settlement
   estimation. Check 314,403 resolves to 414,403 with a direct signing-helper
   assertion and a mocked signer. Explain the test seams and the incident in
   the docstring. Use numbered steps with matching comments.
2. Parametrise one failure test through the same live treasury entry point.
   On NAV estimation failure, assert no broadcast and no change to the
   in-memory or onchain nonce. On settlement estimation failure, assert the
   NAV receipt succeeded, the settlement nonce stays unused and the investor
   queue stays intact. Run the existing GuardV0 cap and stale-NAV preflight
   tests, including the direct Anvil path with explicit limits.
3. Use the completed read-only Arbitrum replay as the provider check.
   The Anvil fork validates signing, the fixed margin and settlement
   sequencing.
4. After approval and release, follow the
   [Compose maintenance procedure](../docker.md#production-maintenance-shell).
   Verify the image and saved state, stop the scheduler and take a state
   backup. Confirm that both latest and pending nonce are still 58 and the
   previous hash remains absent. If the nonce advanced, inspect its
   transaction and reconcile before proceeding. Recheck balances and fresh
   NAV using read-only calls. Allow for real portfolio price changes since
   the failed run. Check whether the repaired state still has the synUSDx
   ticket awaiting settlement.
5. Run one authorised live cycle. Verify the NAV receipt, GuardV0 settlement
   result and strategy decision before restarting scheduled cycles. Check
   the sender nonce and chain history before retrying an uncertain
   transaction.
