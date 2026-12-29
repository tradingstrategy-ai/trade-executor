# Vault deposit and redeem flows

A strategy can hold another vault as a trading position. Buying the position
means depositing the reserve currency (e.g. USDC) into the vault and receiving
its share token; selling means redeeming the shares back to the reserve. From
the strategy's point of view a vault position looks like any other spot
position — the complications come from *how* vaults hand the money over.

This document explains the two families of vault flows we support, walks
through the lifecycle of an asynchronous deposit and redemption, describes what
a pending request means for the portfolio's books, and then shows how the flow
is simulated in backtesting and executed in live trading. The final sections
map the relevant code and tests.

**Scope note.** This is about the strategy acting as a *depositor into an
external vault*. It is not about the strategy's own treasury being a Lagoon
vault (external investors depositing into *us* — `has_async_deposits()`,
`pending_redemptions`). The two systems share vocabulary but are separate code
paths, and confusing them is the most common mistake in this area. See
[`lagoon-treasury-settlement.md`](lagoon-treasury-settlement.md) for the
strategy-owned Lagoon treasury flow.

## Instant and queued vaults

Most ERC-4626 vaults are **synchronous**: `deposit()` mints shares in the same
transaction, `redeem()` pays out immediately. Trading them is no different from
swapping a token — the trade executes and settles within one strategy cycle.

Some vaults cannot do that. A vault whose capital sits in slow markets
(perpetual liquidity pools, RWA, cross-chain positions) cannot price and honour
a deposit on the spot. These vaults are **asynchronous**: you *request* a
deposit or redemption, the request waits in a queue, and only after the vault
settles the queue can you *claim* the result. ERC-7540 standardises this
request/claim pattern on top of ERC-4626.

We support:

| System | Example protocols | How settlement happens |
|---|---|---|
| Synchronous ERC-4626 | IPOR, Morpho, Euler | Immediately, in the deposit/redeem transaction |
| ERC-7540 | Lagoon | The vault's operator settles the queue manually — there is **no schedule** and the wait is unknowable in advance |
| T3tris | Closed-mode T3tris vaults | The curator settles deposit and redemption epochs; the existing manager handles T3tris request/claim calls through the shared async lifecycle |
| Ostium V1.5 | Ostium OLP | A settlement id is assigned when the request is made; `tryNewSettlement()` becomes eligible after the vault's on-chain interval |
| Atoma | Index / RWA on Arbitrum | Deposit is synchronous; `requestWithdrawal(shares)` escrows shares, the operator settles an epoch, and `claimWithdrawal(epoch)` pays net USDC |
| Hypercore-native | Hyperliquid HLP | Not on-chain ERC-20 flows at all; handled by a separate Hypercore code path and out of scope here |
| Lighter public pools | pmalt and other `lighter-pool-<index>` pools | API-signed mint, burn and secure withdrawal through the Ethereum Safe's Lighter account; `LighterPoolRouting` saves its phases on the trade and resumes a pending wait through the shared sweep. See [Arbitrum hub with Lighter public pools](../../docs/lagoon-lighter-deployment.md#arbitrum-hub-with-lighter-public-pools) |

The protocol differences are hidden behind one interface: every vault exposes a
`VaultDepositManager` (eth_defi), and routing simply asks
`has_synchronous_deposit()` / `has_synchronous_redemption()` to choose between
the instant path and the queued path. A request may additionally require an
immediate staged finish; see [staged recovery](#staged-recovery-for-a-synchronous-vault).

## Agent workflow for a vault integration

For changes affecting simulation or allocation, first read
[backtest universe preservation](../../docs/backtest-universe-preservation.md).
Apply its scope and exclusion review checks before treating deployment-validation
gaps as missing backtest support.

Follow the existing route:

`vault factory → protocol manager → generic routing → persisted trade/ticket → settlement resolver`

Keep protocol-specific conditions out of shared framework code. Generalise vault
exceptions as capabilities or metadata fields, populate them through protocol
overlays during pair enrichment, and let shared consumers read those fields.
Keep contract-specific reads and transactions in the existing eth-defi managers.
Use their ABI-backed contract proxies whenever the stored ABI provides the
function; do not handcraft equivalent selectors, arguments or return decoding.
This keeps adapter calls readable and maintainable; see the
[ABI guide](../../deps/web3-ethereum-defi/eth_defi/abi/README.md).
Do not add protocol-name, feature-flag or address branches to generic CLI,
pricing, routing or accounting code; see [protocol overlays](../../docs/vault-protocol-overlays.md).

Atoma's overlay populates `redemption_delay_is_deposit_lock`. Fork test trades
use that field to query `get_redemption_delay_over(owner)` and wait
out a known custody-specific deposit lock before creating the withdrawal. This
is separate from settling a submitted async ticket. Accountable's Anvil driver
fulfils an exact request by impersonating the configured strategy, using only
existing vault liquidity; it does not model the strategy's external unwind,
approval policy or FIFO queue liquidity, or grant settlement permission to the
asset manager. Atoma retains its existing
operator epoch driver after the deposit lock has expired.

Guard deployment is configured through eth-defi's existing `setup_guard()`.
Lagoon is the reference for using shared queued execution; a different ABI or
separate share token belongs in the adapter and guard configuration. It does
not establish a need for another execution path. Before changing either
package, read eth-defi's
[protocol support contract](../../deps/web3-ethereum-defi/eth_defi/erc_4626/README-vault-protocol-support.md)
and [integration workflow](../../deps/web3-ethereum-defi/.claude/docs/vault-integration.md).

1. **Locate the actual gap.** Trace the existing manager, request parser,
   settlement resolver and valuation path. Prefer implementing missing ABI
   calls or receipt analysis in the protocol manager. A one-caller factory
   wrapper added mainly for a mocked test is not a framework requirement.
2. **Keep deployment callers descriptive.** CLI commands, universe translation
   and simulated diagnostics pass ordinary `ERC4626Vault` descriptors with
   identities, token caches and known features. Shared `setup_guard()` resolves
   supported specialised policies before any policy broadcast. Preserve generic
   handling for other descriptors; arbitrary factory feature sets can select
   classes outside the ERC-4626 hierarchy. Do not repeat protocol allow-lists
   or adapter construction branches in all three callers.
3. **Use execution adapters for trades.** Deployment descriptors are not proof
   of executable support. Resolve the actual adapter through the existing
   factory, then ask its manager for calls, approvals, status and analysis.
   Keep selectors, epoch/date fields and separate LP tokens in eth-defi.
   Extend shared hooks only for a demonstrated gap; do not add a parallel router
   or settlement controller for another queued vault.
4. **Persist through existing state.** Reuse `TradeExecution`, its request
   ticket, `BlockchainTransaction`, the state store and pre-broadcast callback.
   Reuse the mined-request parser, pending-value and completed-payout hooks.
   Checkpoint completed outcomes before reporting or external-account refreshes
   can raise. An invalid Lighter collateral observation can outlive its pending
   trade: retry it through the shared sweep even when no ticket remains.
   Run the shared live sweep before valuation and treasury sync in startup,
   ticks, scheduled statistics refresh and manual settlement. Do not
   infer generic executor behaviour from protocol ticket keys, add compatibility fallbacks
   for an unpublished intermediate implementation, or write another lifecycle
   copy during pricing. Additional persistence systems require the permission
   described in [state persistence](../../docs/state-persistence.md).
   Dedicated Lighter pool idle collateral lives in `Portfolio.lighter_idle_collateral`,
   outside spendable Safe cash. The shared Lagoon treasury refreshes it using
   public deployment metadata before NAV publication, including before the first
   pool purchase. Pool buy amounts include the idle contribution; deposit only
   the shortfall, and do not sign zero-value transactions for idle-only buys.
   Round the total budget to USDC units before splitting the funding sources.
   A mint Lighter refuses leaves its USDC there: the trade is repaired without a
   reserve credit and the idle balance is refreshed. See
   [refused mints](../../docs/lagoon-lighter-deployment.md#pool-purchase-tolerance-and-refused-mints).
   Pending pool operations defer decisions, NAV publication and statistics while
   the daemon continues running its settlement sweep. A queued investor exit
   with insufficient hub cash must defer settlement without blocking the trades
   that recover satellite capital.
5. **Separate timing decisions.** Manager capabilities choose actual instant
   or queued execution. Existing pair classification controls expected cash
   available for allocation and satellite bridging; the same classification
   also selects asynchronous backtest execution and affects pending-settlement
   charts. Check every consumer before changing a flag. Use existing backtest
   estimates and `vault_settlement_delay_overrides` to model timing, and
   document defaults.
   A synchronous deposit does not establish a synchronous round trip. Public
   test-trade commands use `has_async_vault_lifecycle()` and manager capabilities;
   reserve parking must also reject `has_delayed_vault_redemption()`.
   Upshift's conservative classification does not reproduce its configured lag:
   simulated sells use `vault_settlement_delay` (two days by default), even
   at zero lag, unless a positive `estimated_settlement` or a per-vault override
   applies. A zero override still
   settles on a later resolver cycle.
6. **Keep admission and token identity separate.** Supported calls and accepted
   USDC inputs do not establish permissionless admission or a USDC payout.
   Preserve the actual withdrawal denomination and existing permission filter.
   Persisted admission repairs need numbered migrations in eth-defi and normal
   publication before downloaded strategy metadata changes.

For Upshift, use the ordinary denomination-token manager methods for both
pricing and requests. Deposits, payouts and the funded reserve must use the
same token. The eth-defi library retains explicit multi-token deposits, but
alternative stablecoin inputs are a convenience handled by vault-side
conversion into reference-asset accounting. That feature is not needed by
trade-executor. Do not restore accepted-token selection, a deposit-asset override
or a separate pricing path for it. The `vault-test-trade --deposit-asset`
option has been removed; diagnostics use denomination-token units too.

Use focused tests at these boundaries: actual guarded requests and payouts,
descriptor resolution and failure before broadcast, pending-state reload,
valuation and reserve accounting, and the existing backtest timing overrides.
Keep public and restricted deployment controls. A new mocked test of a thin
factory wrapper does not replace those checks.

Check which public CLI branch the test reaches. With `STRATEGY_FILE` supplied,
`lagoon-deploy-vault` uses its multichain branch and does not exercise the
single-chain `--erc-4626-vaults` path. An explicit-address deployment test must
omit that strategy input and supply the single-chain denomination settings.
Verify the installed selectors, receiver checks and LP-token permissions,
then run the actual trade. Report unit, fork and live-provider coverage
accurately; do not claim a branch ran because an ignored flag was present.

## The asynchronous lifecycle

An asynchronous deposit takes three steps, usually spread over several strategy
cycles:

1. **Request.** The strategy approves and calls `requestDeposit()`. The USDC
   leaves our wallet into the vault's pending silo. We have paid, but received
   nothing yet — no shares exist for us at this point.
2. **Settle.** The vault's asset manager values the vault and processes the
   queue (for Lagoon: `updateNewTotalAssets()` followed by `settleDeposit()`).
   For Ostium this is replaced by an epoch boundary passing. We take no action;
   we can only watch the request move from *pending* to *claimable*.
3. **Claim.** We call the claim form of `deposit()`, the vault mints our
   shares, and the position is finally backed by real tokens.

Redemption is the mirror image — `requestRedeem()`, settle, claim with
`redeem()` — with one important twist: **the share tokens leave our wallet at
request time**, moved into the vault's escrow. While a redemption is pending we
own a position whose tokens are visibly *not* in our wallet.

Atoma burns those escrowed shares at operator settlement, before paying USDC.
Keep the same position and pending sell: `VaultValuator` replaces the burned
shares' quoted value with the ticket's current net entitlement, including fees
and later haircuts. Remaining wallet shares and claims are valued once, using
one block. The entitlement remains valued if liquidity temporarily prevents
claiming; only a confirmed claim credits reserve cash. A validated zero-payout
claim realises a loss and consumes shares without a cash credit.

Atoma's quote and claim analysis require attribution to one ticket. An aggregate
owner/epoch request is an invariant violation: assertions halt settlement or
valuation before further claims or NAV publication. Its mined evidence remains
in state. See the operating assumption below.
Missing receipts or a consumed ticket are recovery cases, not evidence of zero
proceeds. Live startup and each live tick resolve all pending vault trades once
before revaluation and treasury sync, using the existing resolver and state
callback. Backtests retain settlement after treasury sync. This ordering needs
no protocol predicate, saved valuation flag or separate claim ledger.
Their conservative protocol delays live in `VAULT_SETTLEMENT_DELAY_FALLBACKS`
in `backtest_execution.py`; the existing per-vault override takes precedence.
Use that configuration rather than another protocol-specific scheduling branch.

Hand-built universes must carry a `VaultMetadata` object through pair translation
so protocol features survive the dataset boundary. Deployment callers preserve
these hints on ordinary descriptors. Shared guard setup resolves Atoma and
Upshift policy; other protocol descriptors retain generic handling. A generic
Atoma policy installs the wrong withdrawal selectors.

Inside the trade executor each step maps onto the trade lifecycle. A trade that
has broadcast its request but not yet claimed sits in the dedicated status
`vault_settlement_pending` (between `broadcasted` and `success`). Each strategy
cycle a settlement resolver checks every pending trade against the chain and
claims whatever has become claimable; only then is the trade marked `success`
with the actually-executed amounts.

ERC-7540 has one querying subtlety worth knowing: `pendingDepositRequest(0,
owner)` aggregates *all* of an owner's outstanding requests, while
`claimableDepositRequest(request_id, owner)` is per-request. A status check
must look at the request-specific claimable amount first — otherwise, when two
requests are outstanding, an already-claimable one is misreported as still
pending.

## What a pending request means for the books

### One redemption request per trade

The supported operating model has one executor writing the custody account's
state and at most one pending redemption per custody account and external vault.
Strategies wait for that redemption to complete before requesting another exit.
Do not submit independent/manual requests from the same custody account, run
concurrent executors against it, or import component tickets for an aggregate
claim. Under these assumptions, multiple requests combining into one payout
will not occur in supported operation.

Keep this restriction for now across generic vault integrations, including
Lagoon, Ostium and Atoma. Each redemption is accounted for by its own
`TradeExecution`; do not build aggregate reconciliation, ticket supersession or
multi-trade payout allocation. Such machinery is outside the current scope,
not an outstanding requirement for ordinary Atoma support. Protocol getters
that aggregate balances, or operator transactions settling several independent
owners, do not themselves violate this rule.

The shared resolver asserts that pending redemptions do not compete for the
same vault/owner before resolving the batch. Atoma also asserts one request
contribution and no reconciliation marker when parsing, resolving and valuing
a ticket; an adapter-reported aggregate mismatch halts settlement. Assertions
must propagate out of settlement retry rather than becoming warnings and a
retry on the next cycle. Keep the evidence, stop and inspect custody/state if
an assumption is violated. Do not clear the marker, invent a payout split or
submit a replacement request to continue. Ordinary operator delays, temporary
illiquidity and indexer lag remain pending/retry conditions.

### Accounting invariants

Between request and claim the capital is in limbo, and the portfolio
accounting is built around three invariants:

**Equity stays continuous.** A pending deposit's position has quantity zero
(no shares yet), so it values to nothing — but the committed capital is
counted back into total equity as *vault settlement pending value*. Total
equity therefore does not dip when a deposit enters the queue, and does not
jump when it settles. A pending redemption needs no such correction: the
position still holds its shares (in escrow) and keeps its normal valuation
until the claim pays out.

**Committed capital cannot be spent twice.** Reserves are debited the moment
the trade starts, so `get_cash()` already excludes the money sitting in a
deposit queue. Symmetrically, shares locked in a pending redemption are
subtracted from the position's *available trading quantity*, so a strategy
cannot request the same shares twice.

**Reconciliation expects the wallet to disagree.** The shared on-chain balance
checker compares the wallet projection of our books against actual custody.
In live trading a pending deposit leaves both sides in agreement (cash gone
on both, shares zero on both). A pending redemption would *not* agree
naively: our books hold the full share quantity while the wallet holds none,
because the vault escrowed them. The expected-balance calculation therefore
subtracts escrowed-in-redemption shares. The live accounting gate can therefore
validate this projection without mistaking escrow for a lost position.
The manual `check-accounts` command adds a separate pending-operation check:
it reports pending trade IDs, excludes affected assets including shared cash,
checks unaffected holdings and exits nonzero. `correct-accounts` refuses generic
correction until those operations settle. Keep this command-specific rule out
of the shared startup gate so the settlement sweep and CCTP retry can recover.
Backtests follow the same wallet projection:
the simulated wallet is debited on the request cycle and settlement only
credits the claim output.

### Writing a strategy against an async vault

- `carry_forward_non_redeemable_positions()` pins positions with an in-flight
  settlement at the value of their settled shares plus committed deposit cash.
  If the strategy uses `calculate_portfolio_target_value()`, pass
  `pending_deposits_already_deducted=True` to the carry-forward method. The
  portfolio target already excludes that cash, so the locked amount returned
  for subtraction includes only the settled shares of those pinned positions.
- `update_old_weights()` values pending deposit capital into the position's
  old value, so adjustment sizing never sees a phantom zero-value position.
- Trade generation skips any signal whose position has a pending settlement
  (the `settlement_pending` flag), even for strategies that never call
  carry-forward. The skipped signal carries `pending_deposit_usd` /
  `pending_redemption_usd` diagnostics, shown as columns in the
  `format_signals()` table and the `alpha_model_diagnostics` chart, and the
  `pending_vault_settlements` chart plots the queued buffers over time.
- A blocked buy also carries a serialisable `DepositCheckResult`: the stable
  reason code, explanatory message, vault address, check stage and reported
  capacity. This is retained on the signal and in missed-vault events, so a
  later notebook can distinguish a closed window from a zero cap or an
  unavailable request adapter.
- Live ERC-4626 sizing also reads the adapter's minimum for the order. The
  deposit limit uses denomination-token units and the redemption limit uses
  shares. Check redemptions before the cash caps so a refused sale funds no
  buys. Check deposits and top-ups after the caps with the amount they would
  actually spend. The decision records the refusal in missed-vault events.
  An unknown deposit minimum defaults to zero and records
  `minimum_deposit_unknown` separately from the readable message. The order
  still passes through ordinary admission and funding checks. A failed check
  of a known floor leaves existing closed-window reservations open. When a
  confirmed below-minimum amount prevents promotion, release its reservation
  for the next allocation. Historical decisions do not read current minimums.
- For an order that passes the venue's preflight checks, sequential execution
  reads the minimum again before it reserves cash or signs. If a sale fails
  this check, expire the remaining planned buys and bridge transfers in both
  directions so the next cycle can size trades from
  the current balances. Other exits can proceed. This also covers cash-venue
  sales generated after the alpha model. A bridge already settled before an
  undersized buy leaves usable cash on its destination chain.
- Same-cycle financing is settlement-aware, via two complementary buy caps on
  `AlphaModel.generate_rebalance_trades_and_triggers()`. Rebalance buys are
  normally funded by the cycle's sells executing first, but some "sells" free no
  cash this cycle, and a buy sized as if they did overspends the reserve
  (`OutOfSimulatedBalance` in backtest, a bounced deposit live):
  - **Async redemptions** pay out only after settlement. The **async cap**
    (`_cap_buys_by_async_sell_proceeds`, always on) scales buys down to cash plus
    synchronous sell proceeds, flags `capped_by_pending_settlement_cash`, and
    redeploys the withheld capital once the redemption settles. Async vaults are
    recognised by feature flags (`pair.is_async_vault()`) or, for vaults simulated
    as async via a backtest delay override, by the `vault_async_flow` stamp on the
    position's earlier settlement requests (`position.has_async_vault_flow()`).
  - **Synchronous trims below the sell threshold** are dropped by the per-signal
    min-trade gate but still free no cash. The **sync cap**
    (`_cap_buys_by_realisable_sync_cash`, enabled by `cap_buys_to_sync_cash`
    or when a live minimum check refuses a redemption)
    scales spot/vault buys down to cash plus the sells that *actually* execute —
    excluding sub-threshold trims, frozen/problematic/dust/pending-settlement/
    non-redeemable sells, and async redemptions — and flags `capped_by_sync_cash`.
    This bites when a strategy rebalances many small positions to ~equal weights and
    one large underweight buy is funded by several trims that each fall below the
    threshold (the Hyper AI 2025-08-20 overshoot: a $46.72 buy against $44.10
    realisable). Classification is read-only — it mirrors the generation loop's own
    drop gates — so opting in changes nothing for signals it does not scale.

  Both caps read the overridable `_available_same_cycle_cash()` hook, so a subclass
  that widens the budget (e.g. `PhaseAwareAlphaModel`, adding redeemable queue-venue
  balance) applies to both.

**Opting a strategy into the sync cap.** Pass `cap_buys_to_sync_cash=True` and a
`sync_cash_headroom_usd` (a small margin for fee/slippage realisation, e.g.
`max(0.50, initial_cash * 0.0005)`) to `generate_rebalance_trades_and_triggers()`;
the default is opt-out, so existing strategies are unchanged until they do. Two
constraints, both enforced or load-bearing:

- **Supported scope only.** The opt-in asserts every reserve-spending buy is an
  unleveraged, non-flipping spot or vault buy. Leveraged, short, flip and
  credit-supply strategies must not opt in — their cash flow is not reserve-linear.
- **Do not opt in if buys are funded by capital released *after* trade generation
  and not visible to `_available_same_cycle_cash()`.** A plain-`AlphaModel` +
  `YieldManager` strategy (e.g. `base-ath-ipor`) releases managed yield only after
  `generate_rebalance_trades_and_triggers()` returns, so the sync cap — seeing only
  raw reserve — would wrongly shrink those buys. Such a strategy either stays opted
  out, or overrides `_available_same_cycle_cash()` to include that funding first
  (as `PhaseAwareAlphaModel` does for its queue venue).

For hand-rolled (non-AlphaModel) `decide_trades` the manual rules still
apply:

- After requesting a deposit the position already exists and `is_any_open()`
  is true; the position simply has quantity zero until settlement. Do not
  open it again. Check `position.has_pending_vault_settlement()` before
  touching a position.
- `get_cash()` is already safe to spend — committed capital is excluded.
- If you size positions from `calculate_total_equity()`, subtract
  `get_vault_settlement_pending_value()` first, otherwise you allocate the
  in-flight capital a second time.
- The simplest robust pattern is to skip rebalancing entirely while any
  trade is in `vault_settlement_pending`, and rebalance on the next cycle
  once capital has actually moved.

## Backtesting

USDC Lighter Liquidity Provider (LLP), `lighter-pool-281474976710654` on synthetic
chain 9998, requires staked LIT. Reserve-only vault strategies exclude it by
default rather than implicitly acquiring or staking another asset. The shared
curator parser and `build_lighter_vault_universe()` accept
`include_lighter_llp=True` only for explicit inclusion requests; membership opt-in
does not model LIT acquisition, staking, lock-up or valuation. This identity rule
does not cover Hyperliquid HLP, Lighter XLP or Robinhood's USDG pool.

A backtest has no vault operator, so the settlement wait must be declared.
Two parameters on the backtest entry points (`run_backtest_inline()` and
friends) control it:

- `vault_settlement_delay` — the default delay for every async vault.
  Defaults to **two days** (`DEFAULT_VAULT_SETTLEMENT_DELAY`): with the
  common one-day decision cycle a one-day delay would settle every request
  exactly on the next cycle, hiding the multi-cycle pending window the
  simulation exists to model.
- `vault_settlement_delay_overrides` — per-vault delays, keyed by vault
  address. These take precedence over everything else, and giving a vault an
  override also marks it as asynchronous even if its metadata carries no
  async feature flags, which is convenient for synthetic test universes.

Ostium-style vaults get a schedule instead of a fixed delay: with no
override, a request settles **the next day at the epoch settlement hour**
(`OSTIUM_BACKTEST_SETTLEMENT_HOUR`, 18:00 UTC). This is a backtest
approximation kept for reproducibility. Live Ostium V1.5 reads the concrete
settlement id from the request event and estimates the eligibility timestamp
from the vault's on-chain `lastSettlementTs` and `maxSettlementInterval`.

**Note a behaviour change for older backtests.** The two-stage simulation
switches on *automatically* for any vault whose metadata carries async
features — there is no separate opt-in. A vault pair that used to settle
instantly in an old backtest now requests on one cycle and settles days
later (at the settlement-time price), so results for such pairs change once
their dataset metadata gains async feature flags. The defaults are
deliberately non-zero to make this visible; pass an explicit
`vault_settlement_delay`/override to control it precisely (an explicit zero
still settles no earlier than the next cycle).

Otherwise a vault counts as asynchronous when its feature flags include
`erc_7540_like`, `lagoon_like`, `t3tris_like` or `ostium_like`, except Accountable and Plutus
deposits, which mint shares synchronously despite overlapping ERC-7540 flags.
Gains (including Nova Markets' inherited epoch manager), Ember, Accountable, Atoma and Upshift have synchronous deposits and
conservatively delayed redemption proceeds. Plutus Hedge is identified by
`plutus_like` plus `erc_7540_like` and has delayed exits; Plutus Dolomite has
only `plutus_like` and is synchronous in both directions. Live managers remain
authoritative for actual execution, including zero-lag Upshift exits. The flags are read via
`pair.get_vault_features()`, which accepts either a plain
`other_data["vault_features"]` list or the features carried inside the pair's
`VaultMetadata` object (`other_data["token_metadata"]`) —
`translate_vault_to_trading_pair()` writes both. One caveat for hand-built
test universes: the pairs DataFrame round-trip preserves the `VaultMetadata`
object but drops a bare `vault_features` key, so synthetic pairs should carry
their features in `VaultMetadata`.

**Historical admission and settlement evidence.** Historical ERC-4626 state
does not reliably express a new deposit request for Lagoon, Morpho V2 or
Yearn. Backtests therefore keep those protocols open by default until their
readers expose a protocol-specific admission signal; other vaults still honour
an explicit closed marker or a zero hard cap. Lagoon and T3tris deposits
use the two-stage flow in backtests and settle on the first
resolver cycle at or after the request timestamp plus the settlement estimate,
subject to the existing override and default precedence. Their operators
could have settled at a different time if they had seen the simulated deposit
in the queue.

HYPE++ on Arbitrum settles eligible deposits and withdrawals in the same
cycle. The existing directional window rules determine eligibility. Other D2
deposits use the reported `estimated_settlement` as a minimum delay, with a
documented 14-day fallback when the estimate is absent. If the historical
feed contains observations, a qualifying event must follow the request and
meet the minimum delay. An empty feed uses the delay plus a conservative
two-day grace period, recorded on the trade. Plutus deposits are synchronous.
The 14-day Plutus fallback applies to delayed Hedge exits.

Upshift's positive `estimated_settlement` is honoured for delayed redemptions;
without a positive estimate it retains the default delay. NB05 supplies NEMO's
thirty-day redemption assumption through the existing pair estimate, leaving
deposits synchronous. A two-direction delay override would also queue deposits
and must not be used to represent only a delayed exit.

YieldManager applies the active pair ignore reason and the shared, timestamped
deposit-admission check before adding to a vault cash venue. These checks block
only positive adjustments; existing holdings remain available for release through
normal PositionManager withdrawal handling. Do not halt the whole strategy merely
because its parking venue cannot currently accept deposits.

The vault-history reader loads the optional `vault_settlement_at` marker
when the source contains it. For event-gated deposits, the executor uses the
markers supplied in `vault_state` or the explicit no-observation fallback.

The simulation mirrors the live lifecycle:

- On the request cycle the trade is marked `vault_settlement_pending` with a
  settlement due time of *cycle timestamp + delay*. The simulated wallet is
  debited immediately: a deposit removes the vault quote token from the wallet
  into the deposit queue, and a redemption removes the vault share token into
  the redeem queue. The exact request amount is recorded on the trade and is
  the input for later settlement.
- On each later cycle the backtest's settlement resolver (the same hook the
  live runner calls) settles every ordinary async trade whose due time has
  arrived. Event-gated D2 deposits additionally follow the historical
  settlement-evidence rule above. The earliest a trade can settle is the *next*
  cycle, even with a zero delay, because requests are created after the resolver
  step within a cycle.
- Settlement executes at the price valid *at settlement time*, not at request
  time, so a long queue delay realises whatever the share price did in
  between — exactly the economics the delay exists to model. After settling,
  only the claim output is credited to the simulated wallet: deposit claims
  mint shares, redeem claims pay quote token. The request input is not debited
  a second time. The position is revalued at the settlement price so equity is
  immediately correct.

Besides the settlement wait, backtests also gate deposits and redemptions on
per-cycle window availability; `tradeexecutor.analysis.vault_windows.calculate_vault_window_diagnostics()`
summarises those gating inputs (open/closed/unknown days per vault) for
notebook inspection.

For a universe chart over time, use
`tradeexecutor.analysis.vault_windows.calculate_vault_window_counts()` or the
standard `available_trading_pairs()` chart. The count table has separate
deposit-closed and redemption-closed series, price-history coverage and separate
unknown-state counts, optional strategy-policy blocks and total interactions blocked by the rules. Pass `pair_ids` (`vault_pair_ids` on the chart) to exclude
cash-management vaults; non-vault pairs are always excluded. Match
`availability_tolerance` to the run. The count helper reuses `BacktestPricing`'s
as-of evidence clocks, never future samples. Synthetic overrides take precedence
and are labelled in the closure series. Missing/stale state is unknown rather
than an observed closure, even where trading policy blocks unknown deposits.
Price coverage alone does not establish strategy eligibility or an open window.

## Live trading

In live trading nobody knows when a Lagoon operator will settle, so the
design is: persist everything needed to finish the trade, then poll.

When the request transaction confirms, the routing layer serialises a
*settlement ticket* into the trade's `other_data`, via
`State.mark_vault_settlement_pending()`: `vault_chain_id` and
`vault_direction` (`"deposit"` or `"redeem"`) for dispatch,
`vault_request_tx_count` so the resolver can tell request transactions from a
later claim transaction, and the deposit manager's own ticket fields (vault
address, owner, raw amounts, the ERC-7540 request id). Raw token amounts are
stored as strings because 18-decimal values exceed the JavaScript
safe-integer limit that the state file enforces. Because the ticket lives in
the persisted state, a restarted executor reconstructs it and carries on; no
settlement is lost to a crash or redeploy.

Every cycle the runner invokes the settlement resolver
(`ExecutionModel.resolve_pending_vault_settlements()` — the same polymorphic
hook the backtest overrides). The live implementation rebuilds the ticket,
asks the vault's deposit manager for the request status, and acts:

- *pending* — do nothing, check again next cycle.
- *claimable* — sign and broadcast the claim, read the actual share/asset
  amounts from the claim events, and mark the trade `success`.
- *reclaimable* (Ostium only; Lagoon has no reclaim) — recover the funds and
  mark the trade failed, restoring reserves.

The resolver is idempotent: it recognises an already-confirmed claim,
rebroadcasts a stuck one, and discards a reverted one before retrying.
Whenever it needs to wait for a claim or reclaim transaction, it uses
`wait_for_transaction_receipt_robust()` instead of Web3.py's direct receipt
wait. This matters on live multi-RPC providers: the first backend may see the
receipt before another backend can serve the block, logs, or state trie needed
by the immediate follow-up claim analysis. The robust wait gives every read
provider time to catch up before the resolver reads events and marks the trade
`success` or `failed`.

The resolver also runs once at executor startup, so settlements left pending
by a previous run are picked up before the first cycle. Unlike a stuck CCTP
bridge transfer — which halts startup, because in-transit bridge funds are an
error state — an ordinary unresolved vault settlement does not block: queues can
legitimately take hours or days, and the trade simply resolves on a future
tick. An assertion failure for competing requests or an aggregate claim halts
execution instead.

Bind the existing pre-broadcast save callback for every live startup, including
Lagoon and Ostium claims. Adapter-reported `VaultRequestInvariantViolation`
errors escape retry handling for every protocol; Atoma uses this type for an
owner/epoch aggregate that does not match its ticket. Ordinary
`VaultFlowUnavailable` errors can defer settlement. Keep the few
stored-ticket and request-upgrade exceptions in
`tradeexecutor.ethereum.vault.settlement_policy`. Validate the whole batch
before claiming anything, and persist a mined request before refusing it.
Validated zero-proceeds redemption receipts use the existing state accounting
opt-in; do not gate loss recognition on a protocol class.
The resolver also records confirmation fields for new, retried and recovered
claims through the existing transaction method. The robust receipt waiter uses
the same minimum buffer as the Lagoon snapshot, plus its usual time-based
protection, so a normal claim does not cost a strategy cycle. Lagoon refuses a
treasury snapshot older than these home-chain flows, using its existing deferred-sync
error before reconciling reserves or publishing NAV; see the
[treasury guide](lagoon-treasury-settlement.md).

### Gas limits of vault transactions

A node refuses a transaction unless the hot wallet holds its gas limit times
its maximum fee, regardless of the gas it would use. Do not sign vault calls
with a fixed allowance for the most expensive vault. On 5 December 2026 ECO's
Ethereum nUSDC share approval and `requestRedeem` each carried 15,500,000 gas
and needed 0.634 ETH upfront, while both calls used 375,098 gas together
([#1749](https://github.com/tradingstrategy-ai/trade-executor/issues/1749)).

`VaultRouting.prepare_vault_flow()` builds every call of a trade, including
the router's own approval, without signing.
[gas_preflight.py](../../tradeexecutor/ethereum/vault/gas_preflight.py) then:

- simulates the exact outer transactions (Safe-wrapped for Lagoon) in order
  with `eth_simulateV1`, so a request is measured after the approval it
  depends on; `eth_estimateGas` reverts with `ERC20InsufficientAllowance`;
- gives each call its measured gas plus 100,000 and 10% headroom, and signs
  every call with the same fee caps;
- refuses when the sum of the limits times the signed fee cap, plus the
  cost of trades already prepared but not yet signed, exceeds the gas
  wallet balance, then verifies the selected limits by a second simulation
  with the real balance; a failed verification also refuses;
- keeps the old fixed limits on chains other than Ethereum mainnet, when the
  RPC cannot simulate, or when a call reverts in the measuring simulation, for
  example because an earlier trade of the batch funds it. The affordability
  check still applies. Rollups charge for posting data to Ethereum in ways an
  unsigned simulation does not reproduce reliably; see #1748 for Arbitrum.

Both execution paths call `RoutingModel.prepare_trade_before_execution()`
before any trade starts: sequential execution per trade, batch execution for
every trade in order before `start_execution_all()`. `GenericRouting` points
the router state at the trade's chain first, as in `setup_trades()`. A
refusal expires the trade before anything is signed or any nonce is used, and
a refused sale expires the buys and bridge transfers it may fund. Signing
reuses the prepared flow unless the trade amount, chain or gas wallet changed,
for example when `start_execution()` snaps a buy to the available cash. The
plan is persisted as `trade.other_data["vault_gas_preflight"]`.

### Commands cannot wait for settlement

An ERC-7540 queue has no deadline — a Lagoon operator might settle in a
minute or in a week. A one-off CLI command therefore must never block waiting
for a request to become claimable. Every command instead leans on the same
foundation: the settlement ticket is persisted in the state file, so *any
later process* can finish the job. From that foundation the commands use
three completion routes:

- **The `start` daemon completes it.** The canonical route. Any pending trade
  left behind by a one-off command is picked up by the daemon's startup retry
  and per-cycle resolver. A command's job is only to get the request on-chain
  and report honestly that settlement is in flight.
- **Re-running the command completes it.** Commands are idempotent: a later
  run first sweeps anything that has become claimable, then continues. This
  is how an operator without a running daemon walks a position through the
  queue across days.
- **Tests force the queue.** On an Anvil fork the command itself can play the
  vault operator and settle immediately — never on a real chain.

How each command or context takes a request from pending to settled:

- **`start`** — fully automatic. The request is created during a cycle's
  trade execution; every subsequent cycle (and every restart) polls the
  request status and claims when the operator has settled. No operator action
  is needed on our side.
- **Backtests** — deterministic: the simulated clock reaches the configured
  delay and the resolver settles the trade on that cycle, as described in the
  backtesting section.
- **`perform-test-trade`** — on an Anvil fork it force-settles the vault
  queue as the operator (`_force_vault_settlement_and_resolve()`) and resolves
  in the same run, so a test trade completes its whole cycle in one command.
  On a real chain it leaves the trade pending and prints
  "re-run perform-test-trade after settlement" — the second run (or the
  daemon) claims it. **Cross-chain (CCTP-bridged) satellite vaults follow the
  same rule.** A satellite-chain ERC-7540 / Ostium deposit lands in
  `vault_settlement_pending` just like a home-chain one, so the cross-chain
  flow (`_make_cross_chain_test_trade()`) routes every satellite open/close
  through the shared `_resolve_satellite_async_settlement()` helper *before*
  asserting success — a bare `is_success()` check there would misread a pending
  request as a failure (revert reason `None`, because nothing reverted). On
  Anvil the helper force-settles on the *destination* chain
  (`web3config.get_connection(dest_chain_id)`) and forwards `web3config` so the
  claim is broadcast chain-aware; on a real chain it stops cleanly and leaves
  the daemon or a re-run to claim it once the operator settles.
- **`trade-ui`** — observability plus the test-trade route: before drawing the
  table it runs the same pending-settlement resolver as `start`, so claimable
  vault requests are completed and display-only settlement metadata is
  refreshed from chain. The position table shows the settlement eligibility
  ETA for pending deposits (a real timestamp for Ostium; `pending` for Lagoon,
  where no ETA exists). Test trades executed from the UI follow the
  `perform-test-trade` path above.
- **`check-wallet`** — observability only: reports pending and
  settled-but-unclaimed vault amounts (`maxDeposit`/`maxRedeem`/
  `pendingRedeemRequest`) so the operator can see where in the lifecycle the
  capital sits. It never resolves trades.
- **`check-accounts` / `correct-accounts`** — neither resolves queued work.
  Inspection reports pending operations and explicitly unchecked assets,
  checks unaffected balances and exits nonzero. Generic correction refuses
  before side effects. Settlement still happens via the daemon or a re-run of
  the originating command. Once settled, ordinary corrections use the existing
  balance events and save only after confirmation and final validation.
  Specialised HyperCore recovery remains available while an investor queue
  waits; recover uncertain capital before treasury valuation. Exchange-account
  sync records one successful equity snapshot rather than requiring market
  prices to remain unchanged during confirmation. The separate read-only
  command still reports a fresh equity observation.
  The correction command also records failed equity reads locally and refuses
  to save if a shared non-Lighter sync backend swallows the transport error.
- **`repair` / `retry`** — not involved: they act on *failed* trades, and a
  pending settlement is not a failure. Both explicitly leave
  `vault_settlement_pending` trades alone.
- **HyperCore native vaults** — use neither this pending-event model nor its
  generic repair path. Their bridge deposit is a separate spot → perp → vault
  state machine. Once phase 1 may have left the Safe, the failed trade retains
  its allocation until HyperCore live balances are reconciled; see
  [`hypercore-vault.md`](./hypercore-vault.md).
- **`close-position` / `close-all`** — the full re-run pattern. Each run
  first sweeps claimable settlements (so a re-run after the operator settles
  claims the earlier redeem and may close the position with no new on-chain
  action), then skips positions whose settlement is still in flight with a
  clear message, and only then requests new redeems. A new redeem that lands
  in `vault_settlement_pending` is force-settled on Anvil; on a real chain
  the command reports the request is on-chain and exits cleanly — the
  position closes on a later re-run or via the daemon. Walking a position
  through the queue is therefore: run once (request), wait for the operator,
  run again (claim and close).

The own-treasury sibling command `lagoon-redeem` (out of scope here, but the
origin of the idempotent-sweep pattern) shows the re-run route in full: each
invocation first claims any settled-but-unclaimed deposits and redemptions
from previous runs, then proceeds with the new redemption.

## Where the code lives

The protocol layer, in eth_defi:

| Module | Role |
|---|---|
| `eth_defi/vault/deposit_redeem.py` | `VaultDepositManager` interface, request status enum, ticket (de)serialisation |
| `eth_defi/erc_4626/vault_protocol/lagoon/deposit_redeem.py` | ERC-7540 implementation (Lagoon) |
| `eth_defi/erc_4626/vault_protocol/t3tris/deposit_redeem.py` | T3tris request/claim ABI, owner preflights and Anvil curator settlement |
| `eth_defi/erc_4626/vault_protocol/gains/deposit_redeem.py` | Ostium V1.5 implementation |
| `eth_defi/erc_4626/vault_protocol/atoma/deposit_redeem.py` | Atoma request parsing, epoch tickets, attributed claim quotes and real receipt analysis |
| `eth_defi/erc_4626/vault_protocol/lagoon/testing.py` | `force_lagoon_settle()` for acting as the operator in tests |

The execution layer, in trade-executor:

| Module | Role |
|---|---|
| [tradeexecutor/ethereum/vault/vault_routing.py](../../tradeexecutor/ethereum/vault/vault_routing.py) | Chooses instant vs queued flow, builds request transactions, persists the ticket |
| [tradeexecutor/ethereum/vault/gas_preflight.py](../../tradeexecutor/ethereum/vault/gas_preflight.py) | Ordered `eth_simulateV1` gas sizing and gas wallet affordability check before signing |
| [tradeexecutor/ethereum/vault/settlement_retry.py](../../tradeexecutor/ethereum/vault/settlement_retry.py) | Live settlement resolver: poll, claim/reclaim, robust receipt wait and idempotent retry |
| [tradeexecutor/ethereum/vault/settlement_policy.py](../../tradeexecutor/ethereum/vault/settlement_policy.py) | Small protocol exceptions for stored-ticket admission and original request upgrade evidence; no RPC or separate state |
| [tradeexecutor/strategy/execution_model.py](../../tradeexecutor/strategy/execution_model.py) | The polymorphic settlement hook called by the runner each cycle |
| [tradeexecutor/backtest/backtest_execution.py](../../tradeexecutor/backtest/backtest_execution.py) | Simulated requests and delayed settlement; delay configuration |
| [tradeexecutor/strategy/vault_closure.py](../../tradeexecutor/strategy/vault_closure.py) | Shared closure/interaction assessments and protocol-aware live/backtest admission; deposit_check.py is a compatibility shim |
| [tradeexecutor/state/trade.py](../../tradeexecutor/state/trade.py), [state.py](../../tradeexecutor/state/state.py) | The `vault_settlement_pending` status and its bookkeeping |
| [tradeexecutor/state/portfolio.py](../../tradeexecutor/state/portfolio.py), [position.py](../../tradeexecutor/state/position.py) | `get_vault_settlement_pending_value()` in equity; `has_pending_vault_settlement()` and the per-position pending value; available-quantity guard against double redemption |
| [tradeexecutor/strategy/alpha_model.py](../../tradeexecutor/strategy/alpha_model.py) | Settlement-aware carry-forward pinning, pending-inclusive old weights, the `settlement_pending` rebalance skip, and the pending columns in `format_signals()` |
| [tradeexecutor/strategy/chart/standard/vault.py](../../tradeexecutor/strategy/chart/standard/vault.py) | Pending settlement buffers and per-vault historical settlement observation table |
| [tradeexecutor/strategy/chart/standard/weight.py](../../tradeexecutor/strategy/chart/standard/weight.py) | Asset bands and allocation-by-liquidity-state chart |
| [tradeexecutor/strategy/asset.py](../../tradeexecutor/strategy/asset.py) | Escrow-aware expected balances for account reconciliation |
| [tradeexecutor/ethereum/vault/vault_valuation.py](../../tradeexecutor/ethereum/vault/vault_valuation.py) | `VaultValuator`: existing position value, including settled Atoma entitlements; failed quotes do not refresh valuation timestamps |
| [tradeexecutor/cli/vault_test_trade.py](../../tradeexecutor/cli/vault_test_trade.py) | Test-owned position checks and capability-based pending-exit resume admission |
| [tradeexecutor/ethereum/lagoon/universe_config.py](../../tradeexecutor/ethereum/lagoon/universe_config.py) | Pass vault identities and known features to shared guard setup |
| [tradeexecutor/ethereum/vault/vault_utils.py](../../tradeexecutor/ethereum/vault/vault_utils.py) | Turning a vault into a tradeable pair identifier |
| [tradeexecutor/cli/loop.py](../../tradeexecutor/cli/loop.py) | Startup-time settlement retry (non-halting, unlike CCTP) |
| [tradeexecutor/cli/trade_ui_tui.py](../../tradeexecutor/cli/trade_ui_tui.py) | Settlement ETA display for pending deposits |
| [tradeexecutor/cli/testtrade.py](../../tradeexecutor/cli/testtrade.py) | Test-trade pending-settlement handling: forced settlement on Anvil forks, and the cross-chain satellite resolver (`_resolve_satellite_async_settlement()`) that keeps a pending satellite deposit/redeem from being misread as a failure |

Mined deposit and redemption requests are reconstructed through the manager's
`create_deposit_request_for_analysis()` and
`create_redemption_request_for_analysis()` hooks. Parsing must not rerun
admission checks against the pending request or require tokens already escrowed.

## Tests to read

Each test doubles as a worked example:

- [tests/erc_4626/test_atoma_async_cli.py](../../tests/erc_4626/test_atoma_async_cli.py)
  — real Lagoon deployment and Guard, `init` and repeated Typer `start` calls
  with the [dummy strategy](../../strategies/test_only/atoma_async.py), escrow,
  operator settlement, restart, claim and investor withdrawal for both Atoma
  deployments. Additional cases cover public test-trade resume, induced losses
  and interrupted claim accounting. Only fork funding, time and operator/admin
  setup are spoofed; production routing and receipts remain real.
- [tests/ethereum/test_atoma_valuation.py](../../tests/ethereum/test_atoma_valuation.py)
  — partial/illiquid entitlement arithmetic and zero-loss accounting using real
  executor positions with a labelled manager stub. See the
  [Atoma implementation plan](../../docs/plans/nb05-atoma-integration-subplan.md)
  for scope and upstream provenance.

- [tests/backtest/test_backtest_async_vault.py](../../tests/backtest/test_backtest_async_vault.py)
  — the backtest behaviour end to end: the two-stage lifecycle cycle by
  cycle, settlement pricing, several vaults with different delays, partial
  redemptions, the double-deposit guard, the alpha-model wait-for-settlement
  pattern, and a backtest that ends while a request is still queued.
  `test_backtest_async_vault_alpha_model_native_settlement_handling` is the
  worked example of the framework-native handling: an alpha model rebalances
  every cycle with no manual pending guard, gradually entering and exiting
  async vaults on different settlement schedules;
  `test_backtest_async_vault_naive_alpha_model_guarded` shows the
  trade-generation safety net for strategies without carry-forward.
- [tests/erc_4626/test_vault_async_lagoon_erc_7540.py](../../tests/erc_4626/test_vault_async_lagoon_erc_7540.py)
  — the live flow against a real Lagoon ERC-7540 vault on an Anvil fork. The
  test plays the vault operator, first holding the queue and then settling
  it, and verifies the on-chain escrow, the account checks during both
  pending windows, and that a persisted state survives a simulated restart.
- [tests/erc_4626/test_vault_async_ostium_v15.py](../../tests/erc_4626/test_vault_async_ostium_v15.py)
  — the same lifecycle for the time-window (Ostium) flavour.
- [tests/erc_4626/test_vault_async_t3tris.py](../../tests/erc_4626/test_vault_async_t3tris.py)
  — T3tris through the shared live checks, Lagoon Safe/Guard routing and
  settlement retry, including pending-state reload and restricted requests.
- [tests/erc_4626/test_vault_async_cli_commands.py](../../tests/erc_4626/test_vault_async_cli_commands.py)
  — the flow driven through the CLI (`init`/`start`) as a black box.
- [tests/units_tests/test_cross_chain_satellite_async_settlement.py](../../tests/units_tests/test_cross_chain_satellite_async_settlement.py)
  — the cross-chain test-trade control-flow decision in isolation: a pending
  satellite deposit stops `perform-test-trade` gracefully on a real chain and
  force-settles on the destination chain on Anvil, instead of crashing.
- [strategies/test_only/async_vault_backtest_example.py](../../strategies/test_only/async_vault_backtest_example.py)
  — a minimal strategy module written against an async vault.

## Shared vault admission rule

Strategies and charts use `tradeexecutor.strategy.vault_closure`: `is_vault_closed()` reports closure, while `can_interact_with_vault()` applies interaction policy. See [protocol cases and API controls](../../docs/vault-closure.md). Do not reinterpret raw maximum-capacity fields at call sites.

The shared closure analytics expose unknown evidence, optional policy blocks and total interactions blocked by the strategy rules separately. Account restrictions in live adapters are not global vault closures. `strategy.deposit_check` is a compatibility import shim. See [the unified rule](../../docs/vault-closure.md).


## Upshift

Upshift uses the shared manager, request ticket, pending trade and settlement
resolver. Multi-asset vaults mint a separate LP token and need its approval
before a queued request. Deployment callers pass ordinary vault descriptors
and their known features to the existing `setup_guard()`. It resolves Atoma
and Upshift with the shared vault factory, then configures existing guard
validators for the actual ABI family. Address-only inputs are detected there;
other protocols keep the generic descriptor. CLI commands, strategy universes
and simulated diagnostics do not select Upshift guard policies themselves.

Upshift uses the existing conservative delayed-redemption allocation category,
like Atoma. Expected sale proceeds do not fund same-cycle purchases, including
when current Upshift lag is zero. Actual instant or queued execution follows
the manager's capabilities; pricing does not write a separate lifecycle cache.
This category also selects the existing asynchronous backtest simulator and
defers satellite bridging until a later cycle. Without a per-vault override,
backtests use `vault_settlement_delay` (two days by default), including zero-lag
Upshift exits. This does not model a vault's actual configured lag. Set the
existing `vault_settlement_delay_overrides` for calibrated simulations, notably
NEMO's 30-day queue. A zero override still settles on the next backtest cycle.

Legacy zero-lag requests pay immediately; multi-asset zero-lag exits use the
instant selector. Delayed legacy entitlement is fixed at request time, while
multi-asset entitlement floats until claim. `VaultValuator` asks the shared
`fetch_pending_redemption_value()` hook where ordinary share valuation is
insufficient; Atoma uses the same hook for burned claims. Mined request parsing
uses `create_redemption_request_for_analysis()` so it never repeats Upshift's
live admission checks against shares already moved to escrow.
Pre-valuation recovery uses the same live sweep for every vault. It does not
need a saved capability flag or infer behaviour from an Upshift ticket's dates.

The ordinary public test command resumes delayed, synchronous-deposit vaults
by manager capability and saved test position, including Upshift and Atoma.
A repeat close-only invocation resolves the original request before considering
another withdrawal. Public batch payouts use the existing indexed completion
hook. Ambiguous receiver/date aggregates halt; the restriction and the risk
that an outside dust request can force a halt remain intentional.

### Public batch payouts

Anyone can call Upshift's `processAllClaimsByDate()` once a withdrawal matures,
so the vault may pay the Safe without a claim from the executor. Some
multi-asset versions, such as Wildcat's wildUSD, emit no `WithdrawalProcessed`
event for that payment. Once a request reads as consumed, the settlement
resolver calls eth-defi's `fetch_completed_redemption_tx_hash()`. For a
multi-asset vault it finds the payout from the token transfers; legacy vaults
keep the event search. The lookup needs `HYPERSYNC_API_KEY` and has no RPC
fallback. Its outcomes reach the executor differently:

- It returns the payout transaction. The resolver analyses the receipt and
  books the trade.
- It raises `VaultFlowUnavailable` when no payout is proven: Hypersync has no
  server for the chain or is behind, or the payout was not recognised. The
  resolver logs a warning. Valuation then refuses the request with
  `Consumed Upshift claim awaits payout receipt recovery` and the executor
  stops. Any other exception, such as an expired Hypersync key or an
  incomplete stream, takes the same path.
- It raises `AssertionError` when the evidence is ambiguous, such as two
  matching payouts, or when `HYPERSYNC_API_KEY` is not set. The resolver
  re-raises it at once.
- It returns `None` only when a stale read showed an unpaid request as
  consumed. The resolver logs `Unexpected NONE status` and the trade stays
  pending.

The final error is always the one from valuation, so read the resolver's
warning before it. `indexer is behind chain` means the payout is newer than
the Hypersync index, which can happen when a sweep runs within a block or two
of the payout: restart the executor. `consumed by block N, but no indexed
transaction proves its payout` means a recognition defect. Fix it in eth-defi.
Do not search for a payout event here or infer the proceeds from a balance
change. The [Wildcat variant](../../deps/web3-ethereum-defi/eth_defi/abi/upshift/README.md#wildcat-variant)
section describes the evidence eth-defi accepts.

`strategies/test_only/upshift.py` and `tests/erc_4626/test_upshift_cli.py` cover
real Lagoon-guarded execution on the shared Ethereum midnight fork, both public
test-trade commands, and pending-state reload. The standalone command also uses
the real licensed metadata catalogue when its credentials are supplied.

Upshift's denomination is its native withdrawal payout token, returned by
`asset()`. Additional deposit inputs do not change it: Axis pays USDx, Tori
Ecosystem pays trUSD and earnAUSD pays AUSD even when a deposit uses USDC.
Routing refuses a payout token different from the funded reserve until an
explicit conversion route is supported. Keep accepted inputs separate from
the denomination in metadata and valuation.

Ordinary manager deposits and estimates now default to that denomination,
including multi-asset vaults. Explicit alternative inputs remain available in
eth-defi's library API; they are vault-side conversion convenience rather than
another executor capability. Guard setup registers the denomination and LP
token rather than every accepted input. The guard's token permissions remain
shared across integrations; this does not create a per-vault token restriction.

Account admission also varies by deployment. USPC Custody Vault requires
approved accounts and is excluded from permissionless strategy shortlists,
even when one particular custody account is admitted. Reuse
`mark_whitelisted_vaults_ignored()` with the published `deposit_permission`;
do not use adapter capability, an accepted-token list or a public app listing
as evidence of public admission. Eth-defi's numbered migrations 017 and 018
must be applied and the normal scanner must publish corrected metadata before
the downloaded universe reflects these fixes. A current adapter preflight
remains necessary at execution time.

## Backtest data windows

When extending a backtest, rebuild its universe for the same
requested end. `create_from_dataset()` retains that end as `data_load_end_at`,
and `run_backtest()` rejects a later run on a prebuilt universe before indicators or trades. Generated
candle dates cannot establish the original data window or observation freshness.

## Externalised fees in backtests

Hyper-AI v14 uses this shared model with a separate fixed sell-tax allowance.
V13's module docstring pins executor `09cc233` for its legacy pricing wrapper.
Preserve that baseline or migrate the caller; removing the engine's assertion
would hide duplicate fee handling.

`backtest/vault_fees.py` calculates externalised management and performance fees
from the position's successful trades. The normal runner binds the portfolio
to backtest pricing, including generic routes. Net sell quotes feed valuation
and funding; execution applies the same calculation to the actual reduction.
Legacy pricing factories and stop-loss pricing also need that portfolio reference;
binding only inside a decision cycle leaves freshly created valuations gross.
Internalised fees are already in share prices and are not deducted again.
Lighter pools and Hypercore managed vaults use the same metadata-driven path.
Fixed entry/exit costs remain configured token taxes; metadata withdrawal fees
are not automatically mapped to a tax. Keep them modelled explicitly or excluded.

Fees are assumed to be collected on withdrawal. Vault operators may deduct
externalised fees earlier; weekly or monthly management-fee collection is not
currently simulated and may be modelled in future. Current snapshot rates are
constant-rate assumptions, not evidence of historical fee schedules.

Partial withdrawals remove proportional acquisition principal and principal-time
exposure. Async requests retain their inputs in the existing trade's
`backtest_vault_externalised_fees` data; final fees use settlement price and time.
Open positions are valued net of estimated fees without debiting wallet cash.
The existing resolver handles restart and duplicate-settlement protection.
See `docs/reports/backtest-externalised-vault-fees.md` for real-data samples and
validation, and `tests/backtest/test_externalised_vault_fees.py` for regressions.

## Loaded protocol rules

[Vault protocol overlays](../../docs/vault-protocol-overlays.md) documents the
construction-time pair fields, D2 early-history fallback, shared operation timing,
fixed-fee calculation and optional entry-policy callbacks. Protocol enrichment
extends the existing managers and settlement lifecycle described above.

## Staged recovery for a synchronous vault

`RedemptionRequest.requires_settlement` can require a finish transaction even
when the manager's ordinary redemptions are synchronous. Routing persists that
specific request through the existing pending trade/ticket lifecycle and the
live EVM receipt handler immediately invokes the existing settlement resolver.
The paid ticket is checkpointed before the finish attempt. Do not
change a protocol's historical queue classification to express this execution
exception. `get_preflight_data()` and `restore_preflight_data()` retain the
adapter's original authorisation for receipt-only reconstruction.
Call these request hooks directly: Atoma retains its submission-time
`implementation` under the existing field name, while Morpho retains its cap
and exact deallocation. Shared routing does not inspect either request class.
Legacy Atoma records without the field keep the implementation read during
reconstruction; a saved implementation is never replaced by that read.

Morpho's reviewed public recovery burns fee shares before the final redeem.
The ticket retains the original disposal and fee burn; finish redeems only the
remainder. Pending valuation and terminal accounting must include that first
burn exactly once. Retained wallet shares are distinct from the whole request
reserved against duplicate selling; use the ticket's custody quantity for account
checks without releasing any requested shares for another trade.
Normal CLI settlement is attempted before any Anvil-only
operator simulation, so a public, immediately claimable finish also works live.
See [the Morpho rule and deployment requirements](../../docs/vault-protocol-overlays.md#morpho-public-liquidity-recovery)
and `tradeexecutor/strategy/vault_protocol/morpho.py` for the detailed case study.
