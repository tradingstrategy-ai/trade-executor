# Recovering a rejected HyperCore vault deposit

HyperCore can reject the final perp-to-vault `vaultTransfer` of a deposit after
its HyperEVM receipt has succeeded. The USDC then stays in the Safe's HyperCore
perp account, and no vault equity is acquired. This runbook reverses the
trade's accounting by hand and returns the USDC to the Safe with the existing
`correct-accounts` command. It does not need a new executor release.

The first known case is Hyper-AI trade #1931, position #574, vault
`Gucky_4coin_2dot5x`, on 29 November 2026. HyperCore reported
`Unexpected action error`; see the worked example at the end.

## When this applies

Either of these, for a HyperCore vault buy:

- The log or the trade note contains `REJECTED HyperCore vault deposit`. The
  trade is failed, its position is frozen, its reserve allocation is retained
  and the executor refuses to restart. Its
  `other_data["hypercore_deposit_rejection"]` holds the execution hash.
- The trade note contains `UNVERIFIED HyperCore deposit`, and the position is
  valued far below its cost because the vault equity never rose. The trade
  was booked as a fill before execution evidence was checked, or while that
  evidence could not be read. Trade #1931 is this shape.

Do not use it for a deposit HyperCore credited late, or for a capped,
activation-cost or bridge-funded deposit. The console step refuses those.

## 1. Verify the rejection by hand

All three checks must pass. Use the Safe address, the vault address in lower
case, the raw amount (USDC × 10⁶) and the execution hash from the alert or the
trade.

The execution failed:

```shell
curl -s https://rpc.hyperliquid.xyz/explorer -H 'Content-Type: application/json' \
  -d '{"type":"txDetails","hash":"<execution hash>"}' | jq .tx
```

The result must show the Safe as `user`, an `action` of type `vaultTransfer`
with `isDeposit: true`, the vault and the raw amount in `usd`, and a non-empty
`error`. For an `UNVERIFIED` trade without a stored hash, find it in the
Safe's recent actions:

```shell
curl -s https://rpc.hyperliquid.xyz/explorer -H 'Content-Type: application/json' \
  -d '{"type":"userDetails","user":"<safe>"}' \
  | jq '.txs[] | select(.action.type == "vaultTransfer" and .error != null)'
```

The ledger has no matching deposit since the trade, with `startTime` in
milliseconds a minute before the trade's `started_at`:

```shell
curl -s https://api.hyperliquid.xyz/info -H 'Content-Type: application/json' \
  -d '{"type":"userNonFundingLedgerUpdates","user":"<safe>","startTime":<ms>}' \
  | jq '[.[] | select(.delta.type == "vaultDeposit" and .delta.vault == "<vault>")]'
```

The result must not contain the trade's amount.

The USDC is still in perp, and nothing else is open there:

```shell
curl -s https://api.hyperliquid.xyz/info -H 'Content-Type: application/json' \
  -d '{"type":"clearinghouseState","user":"<safe>"}' \
  | jq '{withdrawable, positions: (.assetPositions | length)}'
```

`withdrawable` must be at least the trade amount, and `positions` must be 0.
If an earlier `correct-accounts` run has already swept the perp USDC back and
booked it as a reserve correction, stop: the console step below would credit
the same USDC a second time.

## 2. Stop the executor and back up the state

From the deployment checkout, as in [Production CLI commands](docker.md#production-cli-commands):

```shell
docker compose stop hyper-ai
sudo -n cp -p state/hyper-ai.json "state/hyper-ai.json.backup-$(date -u +%Y-%m-%dT%H-%M-%SZ)-before-rejected-deposit"
```

## 3. Reverse the trade in the console

```shell
docker compose run --rm --no-deps hyper-ai console
```

Set the trade and the verified execution hash:

```python
TRADE_ID = 1931
EXECUTION_HASH = "0x4e950f98aa7f19c0500e0449d4e42b0000d0277e45723892f25dbaeb6972f3aa"
```

Then run this block unchanged. The test suite executes this exact block, so do
not edit it here without running
`tests/hyperliquid/test_hypercore_advisory_deposit.py`.

<!-- console-step -->
```python
from decimal import Decimal

from eth_defi.compat import native_datetime_utc_now
from tradeexecutor.state.repair import _repair_trade_accounting, unfreeze_position

portfolio = state.portfolio
trade = portfolio.get_trade_by_id(TRADE_ID)
position = portfolio.get_position_by_id(trade.position_id)

# Only a reserve-funded HyperCore vault buy, booked or failed, is supported.
assert trade.is_buy() and trade.pair.is_hyperliquid_vault(), trade
assert trade.get_status().value in ("success", "failed"), trade.get_status()
assert trade.bridge_currency_allocated is None, "bridge-funded deposit"
assert "hypercore_capped_deposit_raw" not in trade.other_data, "capped deposit"
assert not trade.other_data.get("hypercore_activation_cost_raw"), "deposit with activation cost"

# Zero the fill and credit the reserve with the planned reserve once. The
# USDC is physically in HyperCore perp; correct-accounts returns it next.
_repair_trade_accounting(portfolio, trade)
trade.reserve_currency_allocated = Decimal(0)
for key in (
    "hypercore_stranded_usdc",
    "hypercore_deposit_capital_at_risk",
    "hypercore_accounting_reconciliation_required",
    "retain_reserve_allocation_on_failure",
):
    trade.other_data.pop(key, None)
trade.add_note(f"HyperCore rejected the vault transfer, execution {EXECUTION_HASH}; fill reversed by operator")

# A failed trade froze its position. Unfreezing closes it when nothing is left.
if position.position_id in portfolio.frozen_positions:
    unfreeze_position(portfolio, position)
if position.position_id in portfolio.open_positions and position.get_quantity() == 0:
    portfolio.close_position(position, native_datetime_utc_now())

store.sync(state)
```

Check the result before leaving the console:

```python
print(trade.get_status(), position.get_quantity(), position.is_closed())
print(portfolio.get_default_reserve_position().quantity)
```

The trade is `repaired`. The reserve has risen by the trade's planned
reserve. The position is closed if the rejected deposit was its only
holding; otherwise it is open with its earlier quantity.

## 4. Return the USDC with correct-accounts

```shell
docker compose run --rm --no-deps hyper-ai correct-accounts --dry-run --no-cleanup-hypercore-small-positions
docker compose run --rm --no-deps hyper-ai correct-accounts --no-cleanup-hypercore-small-positions \
  && docker compose run --rm --no-deps hyper-ai check-accounts \
  && docker compose up -d --no-deps --force-recreate hyper-ai
```

The transit recovery returns free perp USDC to the Safe, leaving a 0.50 USDC
margin in perp. The generic reserve correction then books the Safe balance
minus the booked reserve. Because the console step already credited the
deposit, that correction covers only cash that was unbooked for other
reasons, such as a vault distribution paid into perp. Its prompt shows the
amount; it should not include the rejected deposit again.

If the halt left other trades of the same cycle unfinished, `repair` handles
them as usual before `correct-accounts`.

After the restart, check the startup log, `/status` and the position on the
website.

## Worked example: trade #1931

Rehearsed on 30 November 2026 with v1479 on a copy of the production state:
the console step, then `correct-accounts --dry-run`.

| | Before | After console | After `correct-accounts` |
| --- | --- | --- | --- |
| Trade #1931 | Success, 591.379335 | Repaired, 0 | Repaired, 0 |
| Position #574 | Open, −98.9% | Closed, zero profit | Closed |
| Booked reserve | 725.106528 | 1,316.485863 | 1,550.670731 |
| Safe USDC | 725.106528 | 725.106528 | 1,550.670731 |
| HyperCore perp USDC | 826.065449 | 826.065449 | 0.50 |

The dry run plans `perp_to_spot` 825.565449 and `spot_to_evm` 825.564203 USDC,
the difference being the bridge fee. Because a dry run does not move the USDC,
its reserve correction is computed before the sweep: expected 1,316.485863,
actual 725.106528, so it shows −591.379335. The real run sweeps first and
then books +234.184868. That is the cash in perp that was never booked: a
233.227748 USDC `vaultDistribution` on 28 October 2026, two distributions of
about 0.69 USDC on 30 November and older dust, less the 0.50 margin and the
bridge fee. Statistics already recorded
between 29 November and the repair keep their −99% values, and the share
price for those days keeps its dip of about 1.7%. The 6.5 USDC left in the
vault by the earlier position #561 stays written off.

## Limits

- The console step has only its own assertions. Its safety rests on the
  checks in step 1.
- A capped, activation-cost or bridge-funded deposit has already had part of
  its reserve refunded or charged elsewhere; the step refuses it and it needs
  its own plan.
- If a later cycle sold the position after the rejected deposit, the reversed
  quantity can make the position's history inconsistent. Stop and plan that
  case separately.
- Detection needs the Hyperliquid explorer. When it cannot be read, a
  rejection is booked as `UNVERIFIED` and this runbook repairs it afterwards.
