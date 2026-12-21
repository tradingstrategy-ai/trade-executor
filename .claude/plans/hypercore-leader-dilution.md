# Size HyperCore deposits against the leader’s share

## Why BitRocket passed the existing check

On 21 December 2026 Hyper-AI trade #1992 attempted to deposit 7,315.799596 USDC
into BitRocket. The HyperEVM transaction succeeded, then HyperCore rejected
the follower deposit because it would have reduced the leader’s share below
5%. The executor froze position #583 with the principal in the Safe’s perp
account and halted the remaining three trades. The failure diagnostic reported
a 5.5486% leader share, above our 5.5% entry threshold.
[HyperCore execution](https://app.hyperliquid.xyz/explorer/tx/0x76fd4c47500f002d7877044b6b18f8000038642ceb021eff1ac5f79a0f02da18)
· [Production log](https://hyper-ai.tradingstrategy.ai/logs)

The current check asks whether a vault accepts deposits. A follower adds
capital to the denominator while the leader’s equity stays fixed. Size the
increment before allocating cash, then check it again before the Safe
sends USDC into HyperCore.
Apply this to live purchases and top-ups of normal HyperCore leader vaults.
[Hyperliquid’s leader requirement](https://hyperliquid.gitbook.io/hyperliquid-docs/hypercore/vaults/for-vault-leaders-legacy)

## How much can we deposit?

Keep the existing manual closures, permission checks and conservative
`leaderFraction < 0.055` block. For an eligible normal vault, let `V` be the
vault’s current total equity in USDC, `f` the leader’s fraction and `D` the
additional deposit. Include the Safe’s existing shares in `V` exactly once.

```text
projected share = f × V / (V + D)
headroom        = max(0, V × (f / 0.05 − 1))
cap_raw         = floor_to_raw_usdc(headroom × 0.95)
buy_raw         = min(requested_raw, cap_raw)
```

Reserve 5% of the calculated deposit limit even when the request would
fit inside the unbuffered limit. For example, with 10,000 USDC in the vault
and a 5.5% leader share, the limit is 1,000 USDC. Accept up to 950 USDC.
Reduce requests of 980, 1,000 or 1,200 USDC to 950. Accept a request for
900 USDC in full. At preflight, compare against 95% of the freshly calculated
limit without discounting the already sized order again.

Use decimal arithmetic from the reported values, including
`Decimal(str(f))`, and the existing USDC conversion helpers. Round down
to six decimals. Reject a non-positive result or one below the applicable
minimum. Check the final raw amount against the cap and the projected
5% floor.

A later read of BitRocket’s `vaultDetails` on 21 December 2026 at 08:18:23 UTC
gave `V = 36,643.9128` and `f = 0.05537670982028503`. The table uses that
snapshot to illustrate the decision. The exact equity at rejection is unknown.
[BitRocket](https://app.hyperliquid.xyz/vaults/0xa415c4ded17cac76a1d81a54d9f4aeb48ffd4dd0)

| Deposit (USDC) | Projected leader share | Decision |
| ---: | ---: | --- |
| 7,315.799596 | 4.6161% | Reduce to 3,743.450030 USDC |
| 3,743.450030 | 5.0244% | Accept at the buffered cap |
| 1,000.000000 | 5.3906% | Accept in full |

This example leaves 197.023686 USDC of headroom. A larger competing
deposit after preflight could still cause rejection. The percentage applies
to the deposit limit. The resulting leader share depends on the vault.

## Read the fraction and equity together

Put the pure calculation and its 5% floor and 0.95 multiplier in
[hypercore_vault.py](../../tradeexecutor/ethereum/vault/hypercore_vault.py).
Share it between pricing and routing. Keep the 5.5% policy in the existing
eth-defi classifier. Read `leader_fraction` and the latest
`portfolio["day"].account_value_history`
point from the same fresh `HyperliquidVault.fetch_metadata()` response.
The pinned adapter exposes both fields. The example’s account value also
matched the sum of 57 follower equities. The returned list had no row
matching the leader address. A follower list can be incomplete,
so avoid using its sum, the Safe’s own equity, `maxDistributable` or a
separate scanner snapshot as the denominator.
[Pinned VaultInfo parser](https://github.com/tradingstrategy-ai/web3-ethereum-defi/blob/b90d6d4ca9c5e86a749ac53da2028677dd247b66/eth_defi/hyperliquid/vault.py#L412-L465)

On 21 December 2026 read-only `vaultDetails` checks on four more normal
vaults showed that the latest point in each day series was within a second
of receipt. FuturAI Labs reported 579,655.736698 USDC while the 100 balances
totalled 579,655.453208 USDC. The point advanced on a second request.
[FuturAI Labs](https://app.hyperliquid.xyz/vaults/0xb65dd7c56afbf3b272ab5fc49be44b47dca18003)

Before enabling sizing, verify that the series includes all capital backing
the fraction. The fraction lacks its own timestamp, so a single response
cannot prove exact synchronisation. Start with a proposed maximum age of
60 seconds at receipt and allow up to five seconds of clock skew ahead.
Verify these bounds against observed latency. The pinned parser uses local
`datetime.fromtimestamp`. Convert the parsed point back to epoch seconds
on the parsing host before comparing with the receipt clock. Record naive
UTC and test a non-UTC host. If the series proves unsuitable, establish a
reliable current equity source in the adapter before enabling sizing.

Refuse the live buy with an actionable reason on a failed read, mismatched
vault address, missing or stale point, non-finite value, `V <= 0` or fraction
outside `(0, 1]`. Preserve the existing classification of an explicit closure
or low-share block. Missing evidence is unknown. Keep parent and child vaults
on their existing rules. A capacity refusal applies to this purchase only.

## Where to enforce the limit

1. **Price the buy.** In [HypercoreVaultPricing.check_deposit](../../tradeexecutor/ethereum/vault/hypercore_valuation.py)
   attach an optional raw sizing limit to the live result after the existing
   eth-defi classifier allows a normal vault. Use zero for unusable capacity
   with a reason distinguishing missing evidence from a known low limit.
   Leave the field absent for other routes, historical data and simulation.
   Record the fraction, equity and observation time on the existing snapshot.
   Keep permission probes independent of this limit. Hyper-AI also passes
   `DepositCheckStage.buy_rebalance` during candidate selection, so the
   stage alone cannot identify an order. Old JSON must still load.
2. **Downsize before cash allocation.** In
   [AlphaModel._gate_vault_buys_before_cash_checks](../../tradeexecutor/strategy/alpha_model.py)
   consume the raw limit only for a proposed buy. On the signal’s copy of
   the check, report capacity in `DepositCheckResult.max_deposit` and keep
   the integer authoritative. For unavailable sizing evidence refuse with
   `can_deposit=False` and `DepositBlockReason.unknown`. For a known cap below
   the minimum use `can_deposit=False`, `reason_code=deposit_request_unavailable`
   and `evidence_status=policy_blocked`. Preserve existing permission refusals.
   Clip the positive `position_adjust_usd` increment, preserve the original
   target for diagnostics and record requested and accepted amounts.
   Use the existing refusal path for a blocked buy. Zero both adjustments if
   the reduced buy falls below the individual threshold or venue minimum.
   Compute the portfolio threshold and both cash caps from executable
   adjustments. Reuse the saved check through trade generation. Recheck
   minima after later reductions. Verify the generated reserve converts to
   at most the accepted raw amount. Any unspent balance stays in reserve.
   A blocked top-up must never cause a sale.
3. **Expire a stale plan before funding.** In
   [HypercoreVaultRouting.check_trade_before_execution](../../tradeexecutor/ethereum/vault/hypercore_routing.py)
   fetch fresh metadata for each new buy, including trades built outside
   AlphaModel. Recompute the cap and compare the planned raw reserve as a
   conservative upper bound. Account for the first Safe activation cost
   when checking the minimum net deposit before activation. If the request
   exceeds the new limit, evidence is unavailable or the net amount is too
   small, return a reason with the requested amount and available limit.
   [Sequential execution](../../tradeexecutor/ethereum/execution.py) expires
   the trade before its own reservation, signing or HyperCore bridge and
   continues the batch. Earlier cross-chain funding may already have reached
   the satellite Safe. Even a small market move can expire an order at the
   cap. Keep the full 5% margin at this check and leave resizing to the
   next decision. Keep the later Safe balance cap and
   settlement accounting separate from this preflight decision.
4. **Respect funds already in transit.** The interval between preflight and
   HyperCore settlement still permits a competing deposit or leader withdrawal.
   For a funded retry, pass the actual `deposit_raw` from settlement into
   the shared check, accounting for any activation cost or Safe balance cap
   exactly once. If it exceeds the fresh buffered limit, stop the retry.
   A refusal before retry exhaustion leaves no
   `hypercore_rejected_deposit_exhausted` marker. As with an explicit
   dilution rejection, the position can freeze and halt the batch with
   funds in perp. Automatic return requires the existing recovery evidence.
   Never expire a funded trade, repeat funding, release its
   allocation or silently shrink phase 3. Preserve rebroadcast handling and
   the existing retry restriction to `Unexpected action error`.
   [Deposit recovery](../docs/hypercore-vault.md#deposit-failures-recovery-and-crashes)

## Acceptance checks for implementation

| Exercise | Expected result |
| --- | --- |
| Read-only provider checks before enabling sizing | Confirm the day series measures the capital behind the leader fraction and validate both clock bounds. Keep sizing disabled until both checks pass. |
| [Pricing and preflight](../../tests/hyperliquid/test_hypercore_tradeability.py) | Give the live success fixture a fresh equity point. With an empty portfolio, preserve permission probes even at `buy_rebalance` and refuse the actual buy. Cover 5%, just below 5.5%, exactly 5.5%, stale data and parent/child cases. |
| 1,000 USDC headroom | Size 980 to 950, keep 900, accept 950 at preflight and expire 950.000001. Repeat with the dated fractional example to check rounding. |
| [Rebalance generation](../../tests/test_rebalance.py) with another buy sharing the cash | An opening buy and a top-up use the capped increment. A sub-minimum increment contributes zero to the rebalance and cash demand. Check the generated trade and serialised decision, including old JSON. |
| [Sequential execution](../../tests/hyperliquid/test_hypercore_advisory_deposit.py) with shrinking capacity | Expire the unfunded order with no reserve debit, activation or bridge. The next trade executes. Cover first activation and a funded retry refused after capacity falls. Verify attributed principal survives a state reload. |
| Two buys into one vault | Recompute capacity after the first settlement. If the second read still predates that settlement, expire the second order. Exercise delayed reporting even with a fresh timestamp and verify that a confirmed rejection retains the funded allocation. |
| [Historical admission](../../tests/backtest/test_backtest_vault_state_pricing.py) and [cutoff cases](../../tests/units_tests/test_vault_closure.py) | Preserve the pre-cutoff assumption, zero caps, explicit refusals and post-cutoff unknowns. A recorded positive cap stays informational in rebalancing. Replay and simulation set no live raw cap and perform no live equity reads. |

Keep the baseline universe, ranking, settlement windows and redemption rules
for existing holdings. Check that promoted and direct live purchases reach
the same execution guard. A dilution limit alone must never create a parking
window. Update the [HyperCore guide](../docs/hypercore-vault.md#deposit-buy-flow)
and [vault closure guide](../../docs/vault-closure.md) when implementing the
change. Document the observed follower rejection separately from the 5.5%
policy and qualify the statement about AlphaModel ignoring positive limits
for other venues.
