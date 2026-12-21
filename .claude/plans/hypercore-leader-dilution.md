# Size HyperCore deposits against the leader’s share

On 21 December 2026 Hyper-AI trade #1992 attempted to deposit 7,315.799596 USDC
into BitRocket. The failure diagnostic showed a 5.5486% leader share, above
the executor’s 5.5% entry threshold. HyperCore rejected the deposit because
it would dilute the leader below 5%. The executor froze position #583 with
the principal in the Safe’s perp account and halted the remaining three trades.
[HyperCore execution](https://app.hyperliquid.xyz/explorer/tx/0x76fd4c47500f002d7877044b6b18f8000038642ceb021eff1ac5f79a0f02da18)
· [Production log](https://hyper-ai.tradingstrategy.ai/logs)

## Leave 5% of the deposit limit unused

Apply the limit to new live follower deposits and top-ups of normal HyperCore
vaults. Keep manual closures and the existing eth-defi permission classifier,
including its 5.5% entry policy and parent and child rules.

Let `V` be total vault equity in USDC and `f` the leader’s current fraction.
A follower deposit `D` changes the fraction to `f × V / (V + D)`. Solving
for the largest increment that leaves the leader at 5% gives the limit.
[Hyperliquid’s leader requirement](https://hyperliquid.gitbook.io/hyperliquid-docs/hypercore/vaults/for-vault-leaders-legacy)

```text
limit = max(0, V × (f / 0.05 − 1))
cap   = round_down_to_six_decimals(limit × 0.95)
buy   = min(requested_increment, cap)
```

With 10,000 USDC in the vault and a 5.5% leader share, the limit is 1,000
USDC. Reduce requests of 980, 1,000 or 1,200 to 950. Accept 900 in full.
A fresh check compares the order with the new cap without discounting it again.

A later BitRocket observation on 21 December 2026 at 08:18:23 UTC gave
`V = 36,643.9128` and `f = 0.05537670982028503`. At these values the original
order projects to 4.6161%. A cap of 3,743.450030 USDC leaves the leader at
5.0244% with 197.023686 USDC of headroom. The exact rejection-time equity
is unknown. [BitRocket](https://app.hyperliquid.xyz/vaults/0xa415c4ded17cac76a1d81a54d9f4aeb48ffd4dd0)

## Calculate the limit once per observation

Share one pure function in [hypercore_vault.py](../../tradeexecutor/ethereum/vault/hypercore_vault.py)
between pricing and routing. Use the `VaultInfo` each caller already fetches.
Compute with `Decimal(str(info.leader_fraction))` and the latest account value
in `info.portfolio["day"].account_value_history`. Return a decimal USDC cap
or an unknown result for missing, stale, mismatched or invalid evidence.
Require finite values, `V > 0` and `0 < f <= 1`.
[Pinned VaultInfo parser](https://github.com/tradingstrategy-ai/web3-ethereum-defi/blob/b90d6d4ca9c5e86a749ac53da2028677dd247b66/eth_defi/hyperliquid/vault.py#L412-L465)

Calling [get_usd_tvl](../../tradeexecutor/ethereum/vault/hypercore_valuation.py)
would fetch again and sum follower balances. On 21 December 2026 the 100
balances returned for FuturAI Labs totalled 579,655.453208 USDC while the
vault reported 579,655.736698 USDC. Use the vault-wide value from the same
response as the fraction. [FuturAI Labs](https://app.hyperliquid.xyz/vaults/0xb65dd7c56afbf3b272ab5fc49be44b47dca18003)

On 21 December 2026 public API reads for BitRocket, Titan Vault, FuturAI Labs
and Buyback Spread Engine supported using the latest day point as total
equity. Multiplying it by the leader fraction matched the leader’s equity
from `userVaultEquities` within 0.003% in each sample. All four points were
within a second of receipt. Compare the point with receipt time, accounting
for the pinned parser’s local `datetime.fromtimestamp`, and refuse it if it
is over 60 seconds old or more than five seconds ahead. The fraction has no
independent timestamp. Even a fresh response can lag a competing deposit.
[Hyperliquid Info API](https://hyperliquid.gitbook.io/hyperliquid-docs/for-developers/api/info-endpoint)

## Use the existing buy path

1. **Pricing.** In [HypercoreVaultPricing.check_deposit](../../tradeexecutor/ethereum/vault/hypercore_valuation.py)
   return the buffered USDC amount in [DepositCheckResult.max_deposit](../../tradeexecutor/strategy/redemption.py).
   Keep `None` for unknown and zero for known zero. Add one default-false
   result field, `requires_deposit_limit`, set only by live normal-vault pricing.
   This distinguishes an unknown required limit, which blocks sizing, from
   an order that needs no limit.
   Historical caps are informational and other venues can require outright
   refusal. Keep `can_deposit` as the permission verdict. Hyper-AI also uses
   `buy_rebalance` for candidate selection, so that stage cannot identify an order.
2. **Sizing.** In [AlphaModel._gate_vault_buys_before_cash_checks](../../tradeexecutor/strategy/alpha_model.py)
   honour existing refusals first. For a buy requiring a limit, use a copy
   of the result with `can_deposit=False` for an unknown or zero cap.
   Record unknown evidence or a known `policy_blocked` outcome and reuse
   `_on_deposit_window_closed` so skipped cash and diagnostics agree.
   Otherwise clip only the positive `position_adjust_usd` before the portfolio
   threshold and cash checks. Clear sub-threshold increments. Reuse the
   saved check for cash sizing and trade generation. Leave existing holdings,
   sales and deposit windows alone.
3. **Minimum size.** Use AlphaModel’s `_skip_vault_signal_below_minimum` on
   the clipped amount and keep its final check after cash scaling. HyperCore
   currently inherits the [no-op minimum check](../../tradeexecutor/strategy/pricing_model.py).
   Implement the live buy side of `check_vault_trade_minimum` on its pricing
   route using the encoder’s `MINIMUM_VAULT_DEPOSIT` and existing raw USDC
   conversion. At preflight allow for any first activation cost before the
   Safe spends funds.
4. **Execution.** In [HypercoreVaultRouting.check_trade_before_execution](../../tradeexecutor/ethereum/vault/hypercore_routing.py)
   reuse the fresh permission read for each buy, including direct orders.
   Compare the planned raw reserve with the fresh cap using `usdc_to_raw`.
   This integer check protects against rounding in the USD sizing path.
   Return a refusal on unavailable or insufficient capacity.
   [Sequential execution](../../tradeexecutor/ethereum/execution.py) expires that order
   before its reserve debit or HyperCore bridge and continues the batch.
   A small fall in capacity can therefore defer a capped buy until the next decision.

For an already funded retry, compare the actual `deposit_raw` from settlement
with the fresh cap. Keep the existing retry and [recovery rules](../docs/hypercore-vault.md#deposit-failures-recovery-and-crashes).
A refusal here can still freeze the position and halt the batch. Never expire,
shrink or release a funded allocation. Keep the existing Safe balance cap
and rebroadcast handling separate from sizing.

## Acceptance checks

| Existing coverage | Extend it to verify |
| --- | --- |
| [Tradeability](../../tests/hyperliquid/test_hypercore_tradeability.py) | Check both examples, the 5.5% boundary, missing or stale equity on a non-UTC host, and parent and child exceptions. Preserve candidate permissions when only sizing data is missing. Accept 950 at preflight and expire 950.000001 against the same 1,000 limit. |
| [Rebalancing](../../tests/test_rebalance.py) | Size entries and top-ups alongside a second buy with one observation per buy gate. Check sub-minimum amounts before and after cash scaling, planned reserves, and older JSON without the new field. |
| [Sequential deposits](../../tests/hyperliquid/test_hypercore_advisory_deposit.py) | Shrink capacity between sizing and funding, then between two buys into the same vault. Check expiry before activation, progress of the next trade and retained principal on a refused funded retry or late rejection. |
| [Historical pricing](../../tests/backtest/test_backtest_vault_state_pricing.py) and [closure](../../tests/units_tests/test_vault_closure.py) | Preserve the pre-cutoff assumption, zero caps, explicit refusals and post-cutoff unknowns. A recorded positive cap must not resize a backtest buy. Replay and simulation need no live reads. |
