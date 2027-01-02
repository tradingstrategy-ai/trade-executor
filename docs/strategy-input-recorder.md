# Live strategy-input recorder

The strategy-input recorder preserves the inputs and explicit calculations of a
live v0.5 pandas-runner strategy decision. It is intended for investigating why
a live decision differed from a backtest; it is not a state archive or a replay
engine.

## Enable it

Apply `@record_decision` to the strategy's `decide_trades()` callback, as shown
below. Live bootstrap detects the decorator and creates the recorder. No
strategy parameter or separate configuration flag is needed. Undecorated
strategies do not create a recorder database.

The executor uses one DuckDB file per executor ID. Its directory is the
configured state file's directory and its name comes from `EXECUTOR_ID`:

```text
STATE_FILE=state/custom-state.json
EXECUTOR_ID=hyper-ai-v8

state/hyper-ai-v8-record.duckdb
```

The state file's stem does not affect the recorder name. When bootstrap is
called without an executor ID, it uses the strategy file's stem instead.
Each executor process
appends one `runs` row to that file. A live run requires a persistent state
path; backtests and notebooks never create a recorder file.
Diagnostic commands that construct a runner without the execution loop's
persistent state path also leave recording disabled.

## Record a decision

Live bootstrap constructs the recorder and the pandas runner supplies
`input.recorder` to each decision. Strategy code
uses `@record_decision` to place the lifecycle around the complete callback:

```python
from tradeexecutor.strategy.recorder import record_decision


@record_decision
def decide_trades(input: StrategyInput) -> list[TradeExecution]:
    return _decide_trades(input)
```

Record decision-relevant intermediate values inside `_decide_trades()` or its
helpers:

```python
if input.recorder is not None:
    input.recorder.record("signal", "ranked_vaults", ranked_vaults)
    input.recorder.record("allocation", "target_weights", target_weights)
```

The decorator calls `begin()` before strategy calculations, `finish()` with the
returned trades, and `fail()` before re-raising a callback exception. When
`input.recorder` is absent, including backtests, it invokes the callback without
recording. Recorder errors are intentionally fatal; the executor also closes
the recorder when a strategy run exits through an exception.

### Reconcile vault decisions

Pass the active recorder to `USDTVLSizeRiskModel` and
`AlphaModel.update_old_weights()` to capture sizing inputs. Strategies that
reserve an allocation slot for a HyperCore holding can use
`PositionManager.can_fully_redeem_hypercore_position()` to check the full exit
and record the assessment in one call. The alpha model records its own
withdrawal checks during rebalancing.

| Observation | Evidence recorded |
| --- | --- |
| `sizing_pool_tvl` | Pool liquidity in USD returned to the size risk model. A configured fallback is labelled `configured_placeholder`. |
| `sizing_pool_cap` | Effective liquidity in USD and the fractional cap used to size a position. A missing buy price can reduce usable liquidity to zero. |
| `sizing_position_equity` | Opening value in USD used by the alpha model, linked to the position and its valuation time. The old value can include committed pending settlement capital. |
| `vault_redemption_check` | Eligibility, reason, maximum withdrawable amount and effective redemption cap in USD, and known lock-up expiries in UTC. Caller and stage distinguish slot selection, alpha-model pinning and sell sizing. HyperCore checks add the fields described below. |

`decision_at` is the scheduled slot. `started_at` is when the recorder began
the invocation. The recorder assigns `observed_at` as it receives each value.
The live HyperCore TVL lookup sums follower equity. The response has no source
timestamp for that sum, so `source_at` remains null. Repeated reads retain their
sequence. A skipped withdrawal check records the reason when pending settlement
bypasses pricing. A missing limit and a confirmed zero limit have different
meanings.

Two fields of a HyperCore `vault_redemption_check` show whether a limit was real:

- `follower_equity` is the account's balance in USD, from the same reply as
  `max_withdrawable` and rounded down to six decimals. It is null when the reply
  does not list the account, and in modes that make no live request.
- `fully_redeemable` is the answer given to slot selection. It is null for the
  alpha model's own checks.

`redemption_cap_bound` and `treat_as_full_close` describe a sale planned from the
valuation made earlier in the cycle. If the vault has lost value since then, they
report a limit even when there is none. When the withdrawal is allowed,
`fully_redeemable` is true if either condition holds:

- `treat_as_full_close` is true, because the earlier valuation is within the limit.
- `follower_equity` is above zero and `max_withdrawable` covers it.

#### HyperCore withdrawal amounts

Join the invocation's `output_trade_ids` to trades in the same executor state.
The recorder finishes before the router prepares the trade. Use the existing
trade and transaction records to follow execution.

| Amount | Evidence |
| --- | --- |
| Planned | `TradeExecution.get_planned_reserve()`, in USDC. |
| Adjusted request | `trade.other_data["hypercore_first_stage_requested_raw"]`, with `hypercore_capped_withdrawal_raw` as a fallback for older records. For an unchanged partial sell, the phase-one transaction note can supply the prepared amount. Convert raw units with `raw_to_usdc()`. When a retry updates the request, use transaction history to distinguish attempts. |
| Executed | `executed_reserve` and trade status. A prepared request establishes an amount, and settlement establishes the proceeds. |
| Accepted residual | `trade.other_data["hypercore_accepted_residual_writeoff_usd"]`, in USD when the executor accepted and wrote off the residual. Keep the separately observed remainder and second-stage status available as supporting evidence. |

Local dust cleanup stores its write-off only in `position.other_data`.
Use `hypercore_accepted_residual_writeoff_at` and
`hypercore_accepted_residual_writeoff_reason` to distinguish a later cleanup
from the withdrawal being reconciled.

## Stored data

The file has three native DuckDB tables:

| Table | Contents |
| --- | --- |
| `runs` | Strategy source reference, strategy and executor identities, Python and package versions |
| `objects` | Content-addressed JSON objects: source, parameters, execution context, constructed universe, universe frames, and indicator definitions/fingerprints |
| `decisions` | Cycle, timestamps, state path, input manifest, lifecycle status, observations, output trade IDs, and any exception summary |

The universe manifest contains the constructed pair and vault metadata plus
content-addressed chunks of decision-time universe frames. Indicator records
contain the definition, parameters, function hashes where available, result
hash, length, shape, non-null count, and first/last and time-range values.

The normal state file remains authoritative for portfolio and trade history. A
recorder decision keeps only the state file path plus open-position, pair, and
trade IDs needed to correlate it.

The recorder uses native DuckDB `JSON` columns and requests Zstandard
compression. Objects with identical content are stored once and referred to by
their SHA-256 hash.

It deliberately excludes credentials, RPC/provider handles, full API responses,
and state-file copies. It does not reconstruct or replay a decision.

## Operational constraints

The database retains decision history and grows as live decisions add new
universe or indicator content. Monitor it as part of the executor's normal
disk-space operations. DuckDB has a single writer, so do not run overlapping
executors with the same `EXECUTOR_ID` and recorder file.

## Inspect a completed run

Open the file with DuckDB after the executor has checkpointed or stopped:

```sql
SELECT cycle, decision_at, status, observations, error
FROM decisions
ORDER BY started_at;

SELECT kind, count(*) AS object_count
FROM objects
GROUP BY kind
ORDER BY kind;

SELECT
    d.cycle,
    json_pretty(json_extract(p.payload, '$.values')) AS parameters
FROM decisions AS d
JOIN objects AS p
    ON p.content_hash = json_extract_string(
        d.input_manifest,
        '$.parameters.object'
    )
ORDER BY d.started_at;
```

After a checkpoint, `pragma_storage_info('objects')` exposes the persisted
compression codecs.

## Examples and coverage

`strategies/test_only/strategy_input_recorder.py` is the minimal decorated
strategy. `tests/cli/test_cli_strategy_input_recorder.py` starts it through
Typer and checks state-adjacent file placement and completed decisions.

`strategies/test_only/hypercore_recorder_alpha_model.py` loads live HyperCore
vault metadata, share prices and TVL history, then records candidates and
AlphaModel selections. Its CLI test runs two decisions with a one-second
scheduler interval (data loading and recording add wall-clock time), reopens
DuckDB, and joins observations to the captured universe. It requires
`TRADING_STRATEGY_API_KEY`, `VAULT_PRO_API_KEY` and `JSON_RPC_HYPERLIQUID`.
The example uses a bounded universe and age-ramp selection, and returns no
trades. It does not test production allocation, deposit admission or settlement.

Python values are encoded once with `to_json_value()`; storage writes the
resulting JSON without encoding it again. Use `decode_json_value()` on parsed
JSON to read supported scalar tags, such as timestamps and decimals. This is
value inspection, not reconstruction of a strategy run.
