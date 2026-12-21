# Vault closure and strategy interaction

Use `tradeexecutor.strategy.vault_closure` for both strategy decisions and charts. A closed **deposit or redemption operation** is not necessarily a permanently shut-down vault. Do not infer closure directly from an ERC-4626 maximum, a missing sample, or a trading-policy restriction.

```python
from tradeexecutor.strategy.vault_closure import (
    VaultClosureOutcome, get_vault_closure,
    is_vault_closed, can_interact_with_vault,
)

assessment = get_vault_closure(
    pair, timestamp=timestamp, pricing_model=pricing_model, operation="deposit",
)
closed = is_vault_closed(assessment)
allowed = can_interact_with_vault(assessment)
if assessment.status is VaultClosureOutcome.unknown:
    # Report missing evidence separately from whether the strategy allows it.
    pass
```

## Outcomes and controls

Before adding selection filters, read
[backtest universe preservation](backtest-universe-preservation.md). It records
the NB05 scope error and required implementation/review checks. A strategy-wide
filter on current unknown permission must not replace this contract's historical
admission policy.

| Enum outcome | Meaning | Default interaction |
| --- | --- | --- |
| `open` | Available evidence permits the operation | Allowed |
| `closed` | Explicit operation closure, meaningful zero capacity or a configured closed window | Refused |
| `unknown` | Missing, stale or unsuitable admission evidence | Protocol/history dependent |
| `policy_blocked` | Optional trading policy, rather than observed venue closure | Refused |
| `account_restricted` | Live owner lockup or owner-scoped zero capacity | Refused; policy overrides cannot waive this |

`is_vault_closed()` returns true only for `closed`. `can_interact_with_vault()` returns the assessment's interaction permission. Both delegate to `get_vault_closure()`; keyword arguments are forwarded and misspellings raise an error. The latter returns the frozen `VaultClosure` dataclass with enum `status`, `blocked`, `source`, `reason`, `message` and `max_amount`.

Keyword-only controls are `timestamp`, `operation`, `pricing_model`, `historical_state`, `window_override`, `deposit_check`, `position`, `include_strategy_policy`, `unknown_is_closed`, `trust_protocol_state` and `apply_hypercore_cutoff`. See the [API reference](api/vault-closure.md) and function docstrings for their contracts. Changes to policy belong in explicit call-site options, never ad hoc chart filters. Pass a captured assessment directly to either boolean helper to avoid a second live request. Captured assessments accept no query kwargs; requesting a different vault, operation or timestamp requires a new query.

## Protocol cases and evidence

| Case | Interpretation and evidence |
| --- | --- |
| Explicit synthetic window | Takes precedence over recorded history. NB04/NB05 HYPE++ (Arbitrum `0x75288264fdfea8ce68e6d852696ab1ce2f3e5004`) uses an assumed schedule. A live `isFunding=false` on 27 October 2026 does not establish historical closure. [PR 1570](https://github.com/tradingstrategy-ai/trade-executor/pull/1570), [PR 1612](https://github.com/tradingstrategy-ai/trade-executor/pull/1612). |
| Lagoon | ERC-7540 `maxDeposit` describes settled claims, not acceptance of new requests. Syntropia Core `0x1b2cb79a4564206f53ba80b4d780f251b4ae6765` and Boosted `0x8df3deba711ae4a9af16cbca5e4fbb1402f036d5` had zero maxima while unpaused, permissionless and accepting requests on 27 October 2026. Historical generic fields are unknown admission; the existing backtest assumption allows deposits. Live checks use the request adapter. |
| Morpho V2 | ERC-4626 maxima deliberately return zero. Api3 dCOMP USDC `0x36cfe1568461e499391ef0a555300f1ae2da2439` and Alpha Forex `0x153bd1abe60104bd46aa05a27fa12d1346d64a57` had zero maxima and no external gates on 27 October 2026. A transaction was not simulated. Generic maxima do not establish closure. |
| Yearn V3 | A zero-address query may return zero while a nonzero receiver can deposit. Chimi USDC (Base `0xcb2f26898c0893c0bdd5cf76417cf9b2258af0ed`) and Turbo (`0x0c352ab624313ae28ed4073dc5d469eb36e164c6`) demonstrated this on 27 October 2026. Generic historical fields are not owner-aware admission evidence. |
| Redemption maxima for those three groups | Claimable requests, always-zero protocol maxima or a zero-address share balance do not prove a vault-wide withdrawal closure. Ignore these generic caps by default, but honour an explicit redemption permission flag. Live account/position checks remain authoritative. |
| Native Hyperliquid permission | After the collection cutoff, explicit permanent closure or leader-disabled deposits blocks deposits. The pre-cutoff unknown/allowed assumption takes precedence over historical flags; it does not assert those flags were open. A historical native deposit query requires a timestamp. HLP parent permission exceptions are handled by the shared eth-defi protocol classifier. Before the collection cutoff, admission is an explicit unknown/allowed assumption; afterwards missing or stale permission is unknown/refused. [PR 1660](https://github.com/tradingstrategy-ai/trade-executor/pull/1660), [PR 1670](https://github.com/tradingstrategy-ai/trade-executor/pull/1670). |
| Hyperliquid leader share | The 5.5% threshold remains an entry policy. On 21 December 2026 HyperCore rejected a BitRocket follower deposit that would have diluted the leader below 5%. For live normal-vault buys AlphaModel caps the increment at 95% of the estimated deposit limit and routing checks the amount again before funding. Historical positive limits remain informational. [PR 1671](https://github.com/tradingstrategy-ai/trade-executor/pull/1671) · [BitRocket rejection](https://app.hyperliquid.xyz/explorer/tx/0x76fd4c47500f002d7877044b6b18f8000038642ceb021eff1ac5f79a0f02da18) |
| Other historical vaults | Explicit false flags or meaningful zero capacities restrict their respective operation. Missing data stays unknown. Do not ignore every zero: HYPE++, Earn ctUSD and Blackhole have meaningful restrictions. [PR 1542](https://github.com/tradingstrategy-ai/trade-executor/pull/1542). |
| Live account restrictions | Owner availability, account lockups and request permissions remain with live adapters; they are not reconstructed from historical prices. Unknown/fetch failures, account restrictions and policy blocks must not be described as permanent shutdown. |
| Universe exclusions | Whitelisted/data-only vaults are not made investable by an admission check. Keep selection rules separate: [getting-started PR 40](https://github.com/tradingstrategy-ai/getting-started/pull/40), [PR 52](https://github.com/tradingstrategy-ai/getting-started/pull/52), [PR 56](https://github.com/tradingstrategy-ai/getting-started/pull/56). The separate [LLP selection PR #1687](https://github.com/tradingstrategy-ai/trade-executor/pull/1687) excludes Lighter LLP by default because it requires staked LIT; this closure module does not itself change universe membership. |

The Lagoon/Morpho/Yearn interpretation follows [the earlier Hyper AI investigation](https://github.com/tradingstrategy-ai/trade-executor/pull/1622#issuecomment-5236615753), which examined observations dated 5 August 2026. Protocol definitions: [ERC-7540 request lifecycle](https://eips.ethereum.org/EIPS/eip-7540#request-lifecycle), [Morpho V2 ERC-4626 compliance](https://github.com/morpho-org/vault-v2#erc-4626-compliance). Current live observations corroborate protocol interpretation; they do not backfill historical permission.

## Ownership and integration

Manual vault-data overrides in `strategy/vault_protocol/` take precedence over
deposit providers, captured checks, synthetic schedules and historical unknown
policies. Growi HF-2 on native HyperCore is permanently deposit-closed by explicit
operator instruction (10 November 2026), including before the collection cutoff.
Its source is `manual_override`, reason `permanently_closed`, and outcome `closed`.
This is a recorded operator correction, not observed-open/closed history recovered
from the API. It neither removes the vault's data nor blocks supported redemptions.

- **eth-defi:** one Hyperliquid protocol classifier, shared by exporters, live pricing and execution revalidation.
- **trading-strategy:** loads observations, calls that classifier when projecting legacy sidecars, preserves explicit null capacities and selects coherent original-clock evidence. It does not import the executor or implement another leader-share threshold.
- **BacktestPricing:** performs as-of/freshness selection, then supplies evidence to `get_vault_closure()`; existing structured pricing methods are adapters around that rule.
- **GenericPricing:** routes to the appropriate provider without reinterpreting fields.
- **AlphaModel / PhaseAwareAlphaModel:** use `can_interact_with_vault()`. Only explicit window-gated vaults may park deposits; closure checks do not change ranking or membership.
- **Vault window analytics:** count shared enum outcomes and expose policy blocks and unknowns separately. Coverage/age/size lines are not counts of immediately investable vaults.

`strategy.deposit_check` remains a compatibility import shim. New code imports `strategy.vault_closure`. Amount-aware sizing, funding, transaction simulation and execution-time checks remain separate responsibilities. `trust_protocol_state=True` is only for independently verified protocol-specific admission evidence, not the generic zero-address fields.

## Captured checks and live evidence

`DepositCheckResult` retains the shared enum outcome and source when created by the historical rule, including through JSON serialisation. Older adapters without these optional fields are classified from their recorded reason and API evidence. A missing owner or unknown limit is not positive evidence that deposits are open. Zero live owner capacity and withdrawal lockups are `account_restricted`, not global vault closures; `include_strategy_policy=False` never bypasses them. Positive amount limits still require separate amount-aware sizing.

A captured `deposit_check` accepts policy controls only, not a replacement timestamp, position or historical interpretation. Directly passing a `VaultClosure` to either boolean helper accepts no query kwargs. Historical `apply_hypercore_cutoff=False` exists for legacy field-classification wrappers; normal strategy decisions retain the cutoff.

## Live deposit admission: venue preflight and custody guard

`PositionManager.check_vault_deposit(pair, amount=…)` decides whether a live
strategy may add new capital to a vault now. It exists because execution
enforced checks the decision never ran. On 10 December 2026 ECO selected
Bitwise Premium+ after a metadata refresh, but its Ethereum
`TradingStrategyModuleV0` had never registered the vault; the approval and
deposit reverted onchain and the rebalance halted
([issue #1758](https://github.com/tradingstrategy-ai/trade-executor/issues/1758)).

It combines three verdicts, read once per manager per pair and amount:

1. The pricing model's existing `check_deposit()`.
2. The vault's own deposit preflight: the same `create_deposit_request()`
   execution runs, through `eth_defi.vault.deposit_admission`. The deposit
   manager answers with a typed `DepositAcceptance`: accepted, or a pause, a
   closure, a depositor allow-list that excludes the Safe, capacity, a pending
   request or an unsupported deployment. The executor branches on its
   `DepositAcceptanceStatus` and never interprets adapter-specific strings.
3. For a Lagoon Safe, the module's `validateCall()` for every call execution
   would send, using the same `create_deposit_input_approval()` rule the vault router
   signs. The module is resolved by `tradeexecutor.ethereum.lagoon.custody`,
   the same chain-to-Safe rule `GenericRouting` uses.

An existing refusal from `check_deposit()` stands and nothing further is read.
Otherwise a guard refusal or an unreadable guard decides, then the venue
preflight.

The check is live only. `StrategyInput.get_position_manager()` sets
`live_deposit_admission` from the execution mode; backtests, tests and
directly constructed managers return `check_deposit()` unchanged, so historical
admission is not affected. The venue preflight and the `validateCall()` read
apply to EVM vaults. HyperCore vaults keep their pricing check and the optional
Lagoon deployment record, which `check_vault_guard()` applies the same way;
Lighter pools keep their own route checks.

Callers: AlphaModel's pre-cash-check gate (every live EVM vault buy, with the
requested amount) and strategy entry-eligibility callbacks.
`PhaseAwareAlphaModel.apply_phase_aware_intent()` asks only
`PositionManager.check_vault_guard()`: a confirmed guard denial stops it
parking cash for a vault the Safe cannot enter, and every other case follows
the existing window rules. `is_whitelisted_vault()` is the same guard check as
a boolean.

Venue preflight mapping (`evidence_source="adapter_preflight"`; the
`DepositAcceptanceStatus` value is kept in `evidence_reason`, so a pause and a
closure stay distinguishable):

| Venue refusal | `can_deposit` | `reason_code` | `evidence_status` |
| --- | --- | --- | --- |
| Request built | `True` | — | `open` |
| Allow-list excludes the Safe, admission rejected, pending request | `False` | `deposit_request_unavailable` | `account_restricted` |
| Paused or closed | `False` | `vault_deposits_closed` | `closed` |
| Zero capacity | `False` | `vault_max_deposit_zero` | `account_restricted` |
| Planned amount above a positive capacity | `False`, capacity in `max_deposit` | `deposit_request_unavailable` | `account_restricted` |
| Below minimum | `True` | — | `unknown`; minimums stay with `check_vault_trade_minimum()` |
| Unsupported deployment | `False` | `deposit_request_unavailable` | `policy_blocked` (`unsupported_protocol`) |
| Untyped refusal with the planned amount, or unreadable state | `False` | `unknown` | `unknown` |

Without a planned amount the check probes with one token. An amount-dependent
refusal (`DepositAcceptanceStatus.amount_dependent`) or an unexplained
`unavailable` refusal from a probe is recorded as `unknown` and does not refuse.
A planned amount above a positive capacity from an EVM venue preflight
refuses the buy. AlphaModel resizes only when live pricing explicitly marks
`max_deposit` as a sizing limit.

Guard mapping (`evidence_source="lagoon_guard"`, revert reason in
`evidence_reason`):

| Guard verdict | `can_deposit` | `reason_code` | `evidence_status` |
| --- | --- | --- | --- |
| Denied, e.g. `Approve address not allowed` | `False` | `deposit_request_unavailable` | `account_restricted` |
| Every planned call accepted | `True` | — | `open` |
| Only the approval validated (no request was built) | `True` | — | `unknown` |
| Unreadable guard or unresolved Lagoon custody | `False` | `unknown` | `unknown` |

Producer metadata never refuses a deposit here; selection policies such as
`mark_whitelisted_vaults_ignored()` own metadata exclusions. Disagreements are
logged at `WARNING` once per manager per vault and recorded as admission
observations: `vault_selection_guard_mismatch`, `vault_guard_unknown`,
`vault_metadata_deposit_status_mismatch` and
`vault_metadata_permission_mismatch`.

The check is only as good as each adapter's preflight. Known gaps, such as
adapters that do not read a pause or a capacity limit when building a request,
are tracked in
[web3-ethereum-defi #1890](https://github.com/tradingstrategy-ai/web3-ethereum-defi/issues/1890).

Limits: the check detects only what each adapter's preflight and the guard's
pre-call policy detect. It does not cover a pause the adapter does not read, a
pause or blocklist on the denomination token, a disabled Safe module, the
module's post-call checks, gas, or state changes between the decision and
execution.

## Opt-in complete-route permission inspection

`PricingModel.check_permissionless_deposit()` checks policy before ordinary live
availability. `GenericPricingModel` dispatches it and `VaultPricing` delegates to
`VaultBase.is_permissionless(owner)`. Unsupported models/adapters return unknown;
ordinary `check_deposit()` behaviour is unchanged. No strategy enables the new
policy automatically.

Morpho V2 inspects outer entry/exit gates and the recognised inner-vault route at
one block. A refused gate blocks the candidate; admitting one account does not
prove a gate is permissionless, so unresolved gate semantics remain unknown.
The adapter does not traverse arbitrary nested graphs. Public outer deposit
metadata is preserved even when an inner route or exit is restricted.

The result uses the existing `DepositCheckResult`: a known restriction is
`deposit_request_unavailable` with `account_restricted` evidence, while an
unsupported inspection is `unknown`. Capacity and window restrictions retain
their existing meanings. Strategy membership and held-position handling belong
to the strategy's separately reviewed policy consumer.


`unsupported_protocol` is an explicit non-investable status, distinct from
unknown or an actual whitelist. Shared source filtering and diagnostic ignore
handling exclude it like a permissioned vault. The test-trade CLI reports the
exact status before any deposit/Guard validation, and live checks block it even
without a resolved custody owner. VaultMorpho uses this status on every chain
and implementation; price/history reads and existing-position redemption remain
available. The producer, JSON exporter and client enum preserve the same value.
