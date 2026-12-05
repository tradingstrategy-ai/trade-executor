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

Both providers independently estimated 1,146,653 gas for the same sender,
destination, value and calldata at Arbitrum block 530263056 (00:47:00 CET).
Around block 530264555 the same read-only estimates were about 314,000 gas.
Arbitrum's gas estimate includes the cost of posting transaction data to
Ethereum, so the required gas limit can vary between otherwise identical
calls. This is a fixed-limit bug in the executor. Switching providers
resubmitted the same signed gas limit.

Settlement has the same 500,000-gas limit. Both providers reported 922,146
gas for the NAV call's Ethereum posting component and 1,476,524 gas for the
wrapped settlement call's posting component at block 530263056, using
`NodeInterface.gasEstimateL1Component`. The latter measures the data cost
without executing settlement. The stopped run never got far enough to submit
settlement.

[Arbitrum gas estimation](https://docs.arbitrum.io/arbitrum-essentials/how-to-estimate-gas) ·
[NodeInterface reference](https://docs.arbitrum.io/arbitrum-essentials/nodeinterface/reference)

## Implementation

1. In [`LagoonVaultSyncModel.sync_treasury`](../../tradeexecutor/ethereum/lagoon/vault.py),
   use a small shared function for the two live gas limits. Estimate each
   bound call immediately before signing using `func.estimate_gas({"from":
   self.hot_wallet.address})` and the existing vault Web3 connection. Use
   `max(existing_default, math.ceil(estimate * 1.25))`. The default retains
   the existing allowance for cheaper calls. Proportional headroom protects
   against changes to the Ethereum posting cost between estimate and
   inclusion. The incident NAV estimate would sign with 1,433,317 gas. Keep
   Anvil's existing direct broadcast path and limits.
2. Keep the NAV receipt before settlement preflight. Remove the hardcoded
   gas field from the live settlement simulation so the node can evaluate
   the actual GuardV0 call at the prevailing gas requirement. Keep
   `eth_call` for preflight, including the stale-NAV retry and custom error
   decoding for guard deferrals. Estimate and sign only after an eligible
   settlement. This preserves the GuardV0 decision and applies to eligible
   legacy-module settlements as well. If a node fails the estimate after a
   successful preflight, report the error before signing and preserve the
   confirmed NAV receipt for diagnosis.
3. Log the operation, chain, vault address, estimate and selected limit
   before signing. An estimate failure surfaces before the corresponding
   nonce is allocated. Continue using the existing fee pricing, broadcast
   and receipt wait. Keep the deposit, redemption, frozen-position, NAV
   tolerance and disabled-broadcast checks in their current order.

Both the live startup loop and the normal trading cycle already call this
method when they publish treasury NAV. The fix is local to the shared
executor path and requires no strategy deployment setting or state migration.
See the [treasury settlement flow](../../.claude/docs/lagoon-treasury-settlement.md).

## Validation

1. Extend the existing Lagoon treasury test fixtures in
   [`tests/lagoon/test_lagoon_guard_settlement.py`](../../tests/lagoon/test_lagoon_guard_settlement.py).
   Exercise `sync_treasury(post_valuation=True)` with a real queued deposit.
   Set `sync_model.anvil = False` for this test instance and forward the
   existing live broadcast seam to the isolated Base Anvil fixture. Wrap the
   real contract gas estimates to check that the sender and calls work on the
   fork, then inject the historical NAV estimate and an above-floor
   settlement estimate. Verify the limits from the mined transactions and
   assert that the NAV receipt is successful before the wrapped settlement
   estimate. In the same fixture verify a normal estimate below the floor
   retains the default. Explain the three test seams and the incident in
   the docstring. Use numbered steps with matching comments.
2. Exercise an estimation failure through the same treasury entry point.
   Force the same live signing branch. Assert the error identifies the NAV
   step, the in-memory and onchain nonces stay unchanged, the queue stays
   intact and the broadcaster receives nothing. Run the existing GuardV0 cap
   and stale-NAV preflight tests to verify their behaviour.
3. Use the historical Arbitrum replay as the provider check. Eight
   one-second samples from block 530263056 ranged from 1,137,832 to
   1,150,325 gas, and samples over the first 60 seconds reached 1,177,060.
   The observed changes fit within the proposed headroom. The Anvil fork
   verifies exact signing and settlement sequencing.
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
