# HyperCore transfers and dust on bridged vaults

Status on 1 January 2027: implemented in one pull request, not released.

## Goal

In order of importance:

1. Moving USDC between the vault's accounts works.
2. Dust never stops execution, `repair` or `correct-accounts`.
3. An operator can run a manual dust-cleaning command now and then, and it
   leaves the state and the accounts in agreement.

Dust left between cleaning runs is acceptable. Modelling it in the state is not
part of this plan.

## Background

The HyperCore code was written for Hyper-AI, whose Lagoon vault and Safe are on
HyperEVM. The DeFi Ecosystem vault (`defi-ecosystem-vault`) is the first
deployment that reaches HyperCore through a satellite Safe: its Lagoon vault is
on Arbitrum, and USDC moves to HyperEVM over Circle's Cross-Chain Transfer
Protocol (CCTP). Normal trading already picks the satellite Safe. Recovery, the
dust command and the sale forecast do not.

```mermaid
flowchart LR
    subgraph Arbitrum["Arbitrum (42161): hub"]
        Vault["Lagoon vault"] --- HubSafe["Safe: reserve USDC"]
    end
    subgraph HyperEVM["HyperEVM (999): satellite"]
        SatSafe["Safe: bridged USDC"]
    end
    subgraph HyperCore["HyperCore: the Safe's venue account"]
        Spot["Spot USDC"] --- Perp["Perp USDC"] --- HLVault["Vault equity, e.g. Bunny"]
    end
    HubSafe -->|"CCTP bridge-out"| SatSafe
    SatSafe -->|"CCTP bridge-back"| HubSafe
    SatSafe -->|"deposit"| Spot
    Spot -->|"withdrawal"| SatSafe
```

The state records these places as follows. Nothing here changes.

| Place | Record in the state |
| --- | --- |
| Hub Safe USDC | Reserve position |
| HyperEVM Safe USDC | CCTP bridge position for chain 999; free cash is `get_available_bridge_capital()` |
| Vault equity | Vault position, valued from the Hyperliquid API |
| Spot and perp USDC | Not recorded. `correct-accounts` reads them live and sends them back |
| Up to 8 USD left in a vault after a full close | Written off on the closing trade (`strategy/dust.py`) |

## What failed on 1 January 2027

Image `v1503`, commit `d7af6652d`.

| # | Observed | Cause |
| --- | --- | --- |
| 1 | `correct-accounts` raised `KeyError: 42161` while returning 0.494813 USDC from spot. `--dry-run` had shown the plan without the fault | `_recover_hypercore_transit_balances()` in `cli/commands/correct_accounts.py` passes the hub's vault, connection and USDC token. eth-defi's `_get_hypercore_contracts()` knows chains 999 and 998 only |
| 2 | Bunny was fully closed (trade #145). 118.021296 USDC arrived on HyperEVM and 97.648980 was bridged back, so 20.372316 stayed on HyperEVM | `close_spot_position()` in `strategy/pandas_trader/position_manager.py` corrects the planned price for HyperCore but leaves `planned_mid_price` at the 1.0 that `HypercoreVaultPricing` quotes. `inject_cctp_bridge_trades()` in `ethereum/cctp/planner.py` forecasts the payout from that mid price |
| 3 | 6.50 USDC stayed in Bunny and was written off | Intended. HyperCore refuses a withdrawal that leaves under 5 USDC, so a full close leaves 5 plus a 1.50 margin |
| 4 | Not run, found by reading: `claim-hypercore-vault-dust` cannot work on this vault | `load_cleanup_context()` in `ethereum/vault/hyperliquid_cleanup.py` connected to HyperEVM only and loaded the Arbitrum vault there. `_record_reserve_balance_update()` in `ethereum/vault/hypercore_dust_claim.py` credits the hub reserve, but the USDC arrives on HyperEVM |
| 5 | Found by reading: the unused part of a capped HyperCore deposit is credited to the hub reserve | `_settle_deposit()` in `ethereum/vault/hypercore_routing.py` looks up the bridge position by `trade.pair.chain_id` (9999). The bridge position is keyed by the funding chain, 999 |

A forecast at the real price alone would be worse than today's. It gives about
124.5 USDC for trade #145, and 118.02 arrived. The sequential executor refuses a
bridge-back larger than the free cash, expires it and the trades after it, and
stops the cycle.

## Design

Four changes, each reusing what trading already does.

### 1. Resolve the HyperCore Safe in one way

`resolve_hypercore_custody()` stands beside `resolve_lagoon_custody()` in
`ethereum/lagoon/custody.py`. Given the Lagoon vault and its satellite Safes, it
returns the Safe, the connection and the native USDC token of the chain that
funds HyperCore. For Hyper-AI this is the Lagoon vault itself, so its behaviour
does not change. A deployment with no Safe for that chain raises the existing
`UnresolvedLagoonCustody`.

It is used in:

- `_recover_hypercore_transit_balances()`, for the dry run too, so the preview
  selects the same Safe and builds the same unsigned call;
- `load_cleanup_context()`, which now builds the multichain execution model
  through `create_execution_and_sync_model()` as `correct-accounts` does.

### 2. Credit recovered USDC to the chain it arrives on

- Dust claim: the claim is credited to the cash of the chain where it arrives.
  With a satellite that is a balance update on the bridge position. On Hyper-AI
  it stays a reserve credit. A vault is not claimable while the state has
  neither record, and the command refuses to start while a bridge transfer is
  pending, because that USDC could be credited twice.
- Capped deposit refund: look up the bridge position with
  `trade.pair.get_funding_chain_id()`.
- Transit recovery: the account correction that follows in the same command
  compares the HyperEVM Safe with the bridge position and books the arrival. Its
  normal USDC tolerance of 0.5% would hide 0.49 USDC beside 450, so the command
  passes the recovered token in `exact_assets`, which compares it exactly.
- If an earlier bridge-back closed the bridge position, both commands reopen it
  with the existing `reopen_closed_bridge_position_for_chain()` when they book the
  cash, even if the transfer's own check timed out.

### 3. Forecast a native sale low, and never burn more than arrived

```mermaid
flowchart TD
    A["Full close planned at the marked price"] --> B["Planner forecasts the payout:<br/>marked value, less the amount left in the vault, less fees"]
    B --> D["Bridge-back is planned at the low forecast"]
    E["Sale settles: USDC arrives on HyperEVM"] --> F{"Free HyperEVM cash, less what<br/>later HyperEVM purchases need,<br/>covers the bridge-back?"}
    D --> F
    F -->|"yes"| G["Burn the planned amount"]
    F -->|"no"| H["Warn and burn what is left.<br/>If nothing is left, skip the bridge-back"]
    G --> I["Any surplus stays as HyperEVM cash.<br/>The idle sweep returns it in a later cycle"]
    H --> I
```

- `close_spot_position()` sets both the price and the mid price from the
  position's mark, as partial sales already do.
- The planner subtracts what a full close leaves behind before it estimates
  fees. The amount comes from `get_hypercore_full_close_remainder()`, which the
  router also uses, so the two cannot drift apart. Backtests and fork
  simulations do not do this: a simulated close withdraws everything.
- In `EthereumExecution._execute_trades_sequentially()`, a bridge-back that the
  planner injected after a native sale in the same batch is reduced to the free
  bridge cash when that is smaller, with a warning. Cash that later purchases on
  HyperEVM need is kept there. If nothing is left, only the bridge-back is
  skipped. If those purchases are not covered, the batch stops. Bridge-backs from
  any other source keep today's refusal.

The forecast is low on purpose, and the existing idle sweep
(`sweep_idle_bridge_capital`) returns the surplus. Hub purchases are sized
earlier, by the alpha model, from the marked value of the sales. The gap to the
payout must fit in the cash headroom that the strategy keeps
(`sync_cash_headroom_usd` and the yield manager's reserve). If it does not, the
planner or the purchase's own funding check refuses, as before this change. No
logic for re-planning dependent trades is added.

### 4. Dust must not stop a command

| Step | When dust is involved |
| --- | --- |
| Transit recovery in `correct-accounts` | If the transfer fails and the amount is at most `HYPERCORE_ACCEPTED_RESIDUAL_USD` (8 USD), warn, leave it and continue. A larger amount stops the command as now |
| Dust claim, per vault | Skip a locked, illiquid or unverifiable vault, and one whose withdrawal HyperCore ignored, and continue with the next. Stop on an uncertain transaction |
| Dust claim, spot float | Accept the 0.50 USDC that transit recovery leaves on purpose. Any spot balance over 0.02 used to block the claim |
| Planned bridge-back | Reduced as in change 3 |
| Full close residual | Unchanged: written off up to 8 USD |

## Not changed

- No state model for spot, perp or written-off vault dust. A record like
  `LighterIdleCollateral` would keep it in the net asset value, but it changes
  the state format and needs the owner's decision.
- `HypercoreVaultPricing` still quotes 1.0.
- `repair`, the small-position clean-up, `perform-test-trade` and the manual
  close commands also contain single-chain assumptions. None failed, and
  `repair` already refuses bridge-funded HyperCore deposits. They are left for
  later.

## Known limits

- HyperCore may refuse to claim the 6.50 USDC that a full close leaves. The claim
  leaves 1.50 USDC behind, and HyperCore rejected two withdrawals of that shape in
  October 2026 with `Vault deposits must be at least $5.`, although earlier ones
  succeeded. Such a claim is reported as `rejected_by_hypercore` and skipped, if
  the vault equity, the perp balance and HyperCore's ledger agree that nothing
  moved. The same evidence is required before a smaller retry. Otherwise the
  outcome is uncertain and the command stops.
- A dust transfer that fails and arrives after the account check is not booked by
  that run. The next `correct-accounts` books it only if it exceeds the normal
  tolerance.

## Tests

Three tests, using real state and no network:

1. `tests/hyperliquid/test_hypercore_transit_recovery.py`: a hub on 42161 with
   a satellite on 999. The dry run and the live run build the call on 999, and
   the recovered USDC is booked to the bridge position, not to the reserve.
2. `tests/backtest/test_hypercore_cctp_funding.py`: a full close with the
   figures of trade #145 and a later purchase on HyperEVM. The forecast is below
   the payout, and a lower payout reduces or skips the bridge-back but not the
   purchase.
3. `tests/hyperliquid/test_claim_hypercore_vault_dust.py`: a claim on a bridged
   deployment with a 0.50 spot float credits the bridge position once.

## Manual dust cleaning

With the executor stopped and the state backed up:

1. `correct-accounts --dry-run`, then `correct-accounts`: returns spot and perp
   USDC to the Safe and books it.
2. `claim-hypercore-vault-dust`: withdraws what closed positions left in
   vaults. It lists them and asks once.
3. `check-accounts`, then restart.

## Rollout

1. Release, then run the cleaning steps above on `defi-ecosystem-vault`. Expect
   the 0.49 USDC on spot to reach the HyperEVM Safe and the bridge position to
   grow by the same amount, with the hub reserve unchanged.
2. At the next full close of a HyperCore vault, compare the forecast, the
   payout and the burn in the log.

## Questions for the owner

- Should a later change keep written-off dust in the net asset value? Each
  full close writes off up to 8 USD, about 0.3% of this fund.
