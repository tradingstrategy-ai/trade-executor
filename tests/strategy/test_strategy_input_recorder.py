"""Protect recorder schemas, serialisation, and lifecycle independently of CLI.

1. Build a small deterministic live decision input.
2. Record it through the public recorder API.
3. Reopen DuckDB and verify JSON objects, lifecycle rows and exact values.

These focused tests make storage failures easy to diagnose before the slower
black-box CLI test checks framework wiring.
"""

from pathlib import Path
import datetime
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import Mock
import json
from collections.abc import Iterator

import pandas as pd
import pytest
from duckdb import connect
from eth_defi.compat import native_datetime_utc_now
from tradingstrategy.candle import CandleSampleUnavailable
from tradingstrategy.chain import ChainId
from tradingstrategy.liquidity import LiquidityDataUnavailable

from tradeexecutor.ethereum.vault.hypercore_vault import create_hypercore_vault_pair
from tradeexecutor.state.identifier import AssetIdentifier
from tradeexecutor.state.trade import TradeExecution
from tradeexecutor.strategy.alpha_model import AlphaModel
from tradeexecutor.strategy.bootstrap import import_strategy_file
from tradeexecutor.strategy.run_state import RunState
from tradeexecutor.utils.timer import timed_task
from tradeexecutor.strategy.execution_context import ExecutionContext, ExecutionMode
from tradeexecutor.strategy.pandas_trader.position_manager import PositionManager
from tradeexecutor.strategy.pandas_trader.strategy_input import StrategyInput
from tradeexecutor.strategy.parameters import StrategyParameters
from tradeexecutor.strategy.recorder import DecisionRecorder, record_decision
from tradeexecutor.strategy.recorder.serialisation import (
    canonical_json,
    decode_json_value,
    encode_frame_chunks,
    to_json_value,
)
from tradeexecutor.strategy.recorder.storage import RecorderStorage
from tradeexecutor.strategy.redemption import (
    RedemptionApiSnapshot, RedemptionBlockReason, RedemptionCheckResult, RedemptionCheckStage, VaultInfoSnapshot,
)
from tradeexecutor.strategy.tvl_size_risk import USDTVLSizeRiskModel


class _Pair:
    """Mimic the pair fields and mutating codec used by universe capture.

    ``capture_universe()`` serialises this fixture to prove recording cannot
    mutate decision-relevant ``other_data`` on a live pair object.
    """

    internal_id = 1
    pair_id = 1
    pool_address = "0xabc"
    chain_id = 999
    other_data = {"decision_value": "kept", "token_metadata": {"symbol": "FIX"}}

    def to_dict(self, encode_json: bool = False) -> dict[str, int | str]:
        """Simulate the domain codec called by recorder serialisation.

        ``_domain_to_dict()`` invokes this method on a copy. Removing metadata
        in place mirrors ``TradingPairIdentifier`` and exposes any accidental
        mutation of the source universe.
        """
        del encode_json
        self.other_data.pop("token_metadata", None)
        return {"internal_id": self.internal_id, "pool_address": self.pool_address}


class _Pairs:
    """Provide the pair-collection interface consumed by universe capture.

    ``_make_input()`` attaches this to the synthetic data universe so recorder
    tests exercise both dataframe chunking and domain-object serialisation.
    """

    def __init__(self) -> None:
        """Create the deterministic frame and pair used by ``_make_input()``.

        One pair is enough to expose mutation and storage-shape regressions
        without introducing irrelevant universe fixtures.
        """
        self.df = pd.DataFrame({"pair_id": [1], "name": ["fixture"]})
        self.pair = _Pair()

    def iterate_pairs(self) -> Iterator[_Pair]:
        """Yield the domain object requested by ``capture_universe()``.

        The method mirrors the production pair-universe call site so the test
        does not depend on recorder-specific branches.
        """
        return iter([self.pair])


def _make_input(
    state_path: Path,
    recorder: DecisionRecorder | None = None,
) -> SimpleNamespace:
    """Create the smallest realistic input accepted by ``DecisionRecorder.begin``.

    Recorder unit tests call this instead of constructing the full live runner.
    The namespace includes every capture surface needed to test universe,
    parameters, timestamps, state references, and empty indicators in isolation.
    """
    data = SimpleNamespace(
        pairs=_Pairs(),
        candles=SimpleNamespace(df=pd.DataFrame({
            "pair_id": [1],
            "timestamp": [pd.Timestamp("2026-01-01")],
            "close": [1.25],
        })),
        liquidity=None,
        resampled_liquidity=None,
        lending_candles=None,
        time_bucket="1d",
        chains={999},
        forward_filled=None,
        vault_specs=None,
        start_hint=None,
        end_hint=None,
    )
    universe = SimpleNamespace(
        data_universe=data,
        reserve_assets=[],
        pair_cache={},
        options=None,
        primary_chain=None,
        required_history_period=None,
        price_data_delay_tolerance=None,
        other_data={},
        vault_history_diagnostics=None,
        vault_window_overrides=None,
        ignore_routing=False,
        backtest_stop_loss_time_bucket=None,
        vault_state=None,
    )
    return SimpleNamespace(
        execution_context=ExecutionContext(ExecutionMode.unit_testing_trading),
        parameters=StrategyParameters({"decimal": "1.2300"}),
        strategy_universe=universe,
        indicators=SimpleNamespace(indicator_results={}),
        other_data={"fixture": "ok", "object": "f" * 64},
        timestamp=pd.Timestamp("2026-01-01 00:00:00.123456789"),
        cycle=1,
        state_path=state_path,
        recorder=recorder,
    )


@pytest.mark.timeout(300)
def test_recorder_diagnostic_bootstrap_without_state_path() -> None:
    """Allow diagnostic CLI commands to load a decorated live-data strategy.

    Diagnostics share the live-data execution mode but do not run decisions or
    supply the execution loop's state path. Loading the strategy must not fail
    or open a recorder database.

    1. Load the checked-in decorated HyperCore strategy through the normal loader.
    2. Construct its diagnostic runner without execution services or a state path.
    3. Verify that the runner has no recorder and closes normally.
    """
    # 1. Load the checked-in decorated HyperCore strategy through the normal loader.
    path = Path(__file__).resolve().parents[2] / "strategies/test_only/hypercore_recorder_alpha_model.py"
    factory = import_strategy_file(path)
    # 2. Construct its diagnostic runner without execution services or a state path.
    description = factory(
        execution_context=ExecutionContext(ExecutionMode.one_off),
        execution_model=None,
        sync_model=None,
        pricing_model_factory=None,
        valuation_model_factory=None,
        client=None,
        timed_task_context_manager=timed_task,
        approval_model=None,
        run_state=RunState(),
    )
    # 3. Verify that the runner has no recorder and closes normally.
    assert description.runner.recorder is None
    description.runner.close()


@pytest.mark.timeout(300)
def test_strategy_input_recorder_round_trip(tmp_path: Path) -> None:
    """Persist and reopen one completed live decision without mutating its universe.

    This guards the core analyst use case: a completed decision must be
    inspectable with exact nanosecond timing while capture leaves live inputs
    unchanged.

    1. Exercise the decorated callback with recording disabled and enabled.
    2. Close the writer so DuckDB checkpoints the completed decision.
    3. Reopen the file and verify the lifecycle row, input objects, and timestamp.
    """
    # 1. Exercise the decorated callback with recording disabled and enabled.
    state_path = tmp_path / "hyper-ai.json"
    recorder = DecisionRecorder(
        tmp_path / "hyper-ai-record.duckdb",
        "hyper-ai",
        "fixture strategy",
        strategy_file="fixture.py",
    )
    strategy_input = _make_input(state_path, recorder)

    @record_decision
    def decide_trades(input: StrategyInput) -> list[TradeExecution]:
        if input.recorder is not None:
            input.recorder.record("calculation", "fixture", {"decimal": Decimal("1.2300"), "timestamp": input.timestamp})
        return []

    # Bootstrap can discover the opt-in on the callback without consulting
    # strategy parameters; backtests still call through with no recorder.
    assert decide_trades.__record_decision__ is True
    assert not getattr(decide_trades.__wrapped__, "__record_decision__", False)
    assert decide_trades(SimpleNamespace(recorder=None)) == []
    assert decide_trades(strategy_input) == []
    assert strategy_input.strategy_universe.data_universe.pairs.pair.other_data == {
        "decision_value": "kept",
        "token_metadata": {"symbol": "FIX"},
    }

    # 2. Close the writer so DuckDB checkpoints the completed decision.
    recorder.close()

    # 3. Reopen the file and verify the lifecycle row, input objects, and timestamp.
    connection = connect(str(tmp_path / "hyper-ai-record.duckdb"))
    assert connection.execute("SELECT count(*) FROM runs").fetchone()[0] == 1
    assert connection.execute("SELECT count(*) FROM decisions WHERE status = 'completed'").fetchone()[0] == 1
    assert connection.execute("SELECT epoch_ns(decision_at) FROM decisions").fetchone()[0] == 1767225600123456789
    kinds = {row[0] for row in connection.execute("SELECT kind FROM objects").fetchall()}
    assert {"source", "parameters", "execution_context", "frame_chunk", "universe"}.issubset(kinds)
    observations = json.loads(connection.execute("SELECT observations FROM decisions").fetchone()[0])
    manifest = json.loads(connection.execute("SELECT input_manifest FROM decisions").fetchone()[0])
    assert manifest["other_data"]["object"] == "f" * 64
    assert observations[0]["name"] == "fixture"
    decoded = decode_json_value(observations[0]["value"])
    assert decoded["decimal"] == Decimal("1.2300")
    assert decoded["timestamp"].value == 1767225600123456789
    universe = json.loads(connection.execute("SELECT payload FROM objects WHERE kind = 'universe'").fetchone()[0])
    candle_ref = universe["frames"]["data_universe.candles.df"]["chunks"][0]["object"]
    candle_chunk = json.loads(connection.execute("SELECT payload FROM objects WHERE content_hash = ?", [candle_ref]).fetchone()[0])
    assert decode_json_value(candle_chunk["rows"])[0][1] == pd.Timestamp("2026-01-01")
    assert decode_json_value(to_json_value(pd.Timestamp("2026-01-01 00:00:00.123456789"))).value == 1767225600123456789
    connection.close()


@pytest.mark.timeout(300)
def test_strategy_input_recorder_uses_zstd_for_persisted_history(tmp_path: Path) -> None:
    """Persist non-constant history with the requested Zstandard compression.

    Large universe and indicator histories make compression an operational
    requirement, so this checks DuckDB's physical storage rather than merely a
    connection setting.

    1. Write enough unique JSON history to form DuckDB storage segments.
    2. Checkpoint and reopen the database as a reader.
    3. Confirm DuckDB used Zstandard for the JSON payload column.
    """
    # 1. Write enough unique JSON history to form DuckDB storage segments.
    path = tmp_path / "compression-record.duckdb"
    storage = RecorderStorage(path)
    for index in range(1_000):
        # One realistic frame-like history object is intentionally large enough
        # to cross DuckDB's segment compression threshold.  The values are
        # unique so this does not only exercise constant compression.
        storage.put_object("history", {"rows": f"{index}:" + ("x" * 20_000)})

    # 2. Checkpoint and reopen the database as a reader.
    storage.checkpoint()
    storage.close()

    connection = connect(str(path))
    compressed_columns = {
        row[0]
        for row in connection.execute(
            "SELECT column_name FROM pragma_storage_info('objects') WHERE compression = 'ZSTD'"
        ).fetchall()
    }
    connection.close()

    # 3. Confirm DuckDB used Zstandard for the JSON payload column.
    assert "payload" in compressed_columns
    reopened = RecorderStorage(path)
    reopened.close()


def test_recorder_keeps_sizing_reads_and_redemption_checks_in_order(tmp_path: Path) -> None:
    """Keep pricing evidence even when a decision emits no trades.

    Two reads of the same vault can report different constraints within a
    decision. Reconciliation needs both results and the original call order.

    1. Size a position and check two withdrawal stages with and without recording.
    2. Read back the live observations and compare them with the pricing results.
    """
    # 1. Size a position and check two withdrawal stages with and without recording.
    path = tmp_path / "sizing.duckdb"
    recorder = DecisionRecorder(path, "hyper-ai", "fixture", strategy_file="fixture.py")
    strategy_input = _make_input(tmp_path / "hyper-ai.json", recorder)
    expiry = datetime.datetime(2026, 1, 2)
    quote = AssetIdentifier(ChainId.hypercore.value, "0xb88339cb7199b77e23db6e890353e22632ba630f", "USDC", 6)
    pair = create_hypercore_vault_pair(quote=quote, vault_address="0x1111111111111111111111111111111111111111")
    # Supply fixed portfolio values while using the executor's actual sizing
    # and reduction calculations.
    position = SimpleNamespace(
        pair=pair, position_id=7, last_pricing_at=datetime.datetime(2025, 12, 31),
        get_value=lambda: 1000.0, get_vault_settlement_pending_value=lambda: 300.0,
        has_pending_vault_settlement=lambda: False,
        get_current_price=lambda: 1.0, get_available_trading_quantity=lambda: Decimal("1000"),
    )
    stage = RedemptionCheckStage.carry_forward
    limited = RedemptionCheckResult(stage=stage, max_withdrawable=1200.0, max_redemption=700.0)
    blocked = RedemptionCheckResult(
        stage=stage, can_redeem=False, reason_code=RedemptionBlockReason.user_lockup_not_expired,
        max_withdrawable=0.0, max_redemption=0.0, user_lockup_expires_at=expiry,
    )
    unrestricted = RedemptionCheckResult(stage=stage, max_withdrawable=1200.0, max_redemption=1000.0)
    # The vault lost value after the valuation, but all of it can be withdrawn.
    fell = RedemptionCheckResult(
        stage=stage, max_withdrawable=990.0, max_redemption=990.0,
        raw_api_data=RedemptionApiSnapshot(vault_info=VaultInfoSnapshot(max_withdrawable=990.0, follower_equity=990.0)),
    )
    readings = []

    @record_decision
    def decide_trades(input: StrategyInput) -> list[TradeExecution]:
        """Read the real TVL and alpha model paths against fixed venue replies."""
        # Fix venue responses to exercise repeated checks and missing TVL
        # without calling a live API or relying on current vault conditions.
        pricing = Mock()
        pricing.get_usd_tvl.side_effect = [20_000.0, LiquidityDataUnavailable("fixture")]
        pricing.get_buy_price.side_effect = CandleSampleUnavailable("fixture")
        pricing.check_redemption.side_effect = [limited, unrestricted, fell, blocked]
        manager = PositionManager.__new__(PositionManager)
        manager.pricing_model = pricing
        manager.recorder = input.recorder
        alpha = AlphaModel(input.timestamp.to_pydatetime(warn=False))
        manager.timestamp = alpha.timestamp
        sizer = USDTVLSizeRiskModel(
            pricing, per_position_cap=0.2, missing_tvl_placeholder_usd=5000.0, recorder=input.recorder,
        )
        alpha.update_old_weights(SimpleNamespace(open_positions={7: position}), ignore_credit=False, recorder=input.recorder)
        size = sizer.get_acceptable_size_for_position(alpha.timestamp, pair, asked_value=4000.0, check_price=True)
        fallback = sizer.get_tvl(alpha.timestamp, pair)
        capped_close = manager.can_fully_redeem_hypercore_position(position, caller="slot_selection")
        full_close = manager.can_fully_redeem_hypercore_position(position, caller="slot_selection")
        fell_close = manager.can_fully_redeem_hypercore_position(position, caller="slot_selection")
        # A pending holding must keep its slot without a new venue lookup.
        pending = SimpleNamespace(**(vars(position) | {"has_pending_vault_settlement": lambda: True}))
        pending_close = manager.can_fully_redeem_hypercore_position(pending, caller="slot_selection")
        denied = alpha._check_redemption_for_position(manager, position, stage=stage)
        readings.append((
            alpha.signals[pair.internal_id].old_value, size.accepted_size, fallback,
            capped_close, full_close, fell_close, pending_close, denied,
            pricing.get_usd_tvl.call_count, pricing.check_redemption.call_count,
        ))
        return []

    assert decide_trades(_make_input(tmp_path / "hyper-ai.json")) == []
    started_at = native_datetime_utc_now()
    assert decide_trades(strategy_input) == []
    completed_at = native_datetime_utc_now()
    assert readings == [(1300.0, 0.0, 5000.0, False, True, True, False, blocked, 2, 4)] * 2
    recorder.close()

    # 2. Read back the live observations and compare them with the pricing results.
    with connect(str(path), read_only=True) as connection:
        (raw,) = connection.execute("SELECT observations FROM decisions").fetchone()
    observations = decode_json_value(json.loads(raw))
    assert [row["sequence"] for row in observations] == list(range(9))
    assert all(row["pair_key"] == pair.pool_address for row in observations)
    equity, tvl, cap, placeholder, partial, full, moved, skipped, denied = observations
    assert equity["name"] == "sizing_position_equity"
    assert equity["value"] == {"equity_usd": 1300.0, "valuation_at": position.last_pricing_at}
    assert equity["state_refs"] == [{"position_id": 7}]
    assert tvl["value"] == pytest.approx(20_000.0)
    assert tvl["source_at"] is None
    assert started_at <= tvl["observed_at"] <= completed_at
    assert cap["name"] == "sizing_pool_cap"
    assert cap["value"] == {"tvl_usd": 0.0, "cap_pct": 0.2}
    assert placeholder["value"] == pytest.approx(5000.0)
    assert placeholder["provenance"] == "configured_placeholder"
    assert partial["value"]["max_withdrawable"] == pytest.approx(1200.0)
    assert partial["value"]["max_redemption"] == pytest.approx(700.0)
    assert partial["value"]["user_lockup_expires_at"] is None
    assert partial["value"]["caller"] == "slot_selection"
    assert partial["value"]["redemption_cap_bound"] is True
    assert partial["value"]["treat_as_full_close"] is False
    assert partial["value"]["fully_redeemable"] is False
    assert partial["value"]["follower_equity"] is None
    assert full["value"]["treat_as_full_close"] is True
    assert full["value"]["fully_redeemable"] is True
    assert moved["value"]["follower_equity"] == pytest.approx(990.0)
    assert moved["value"]["redemption_cap_bound"] is True
    assert moved["value"]["treat_as_full_close"] is False
    assert moved["value"]["fully_redeemable"] is True
    assert skipped["value"] == {"caller": "slot_selection", "stage": stage.value, "fully_redeemable": False, "skipped": "pending_settlement"}
    assert denied["state_refs"] == [{"position_id": 7}]
    assert denied["value"]["stage"] == stage.value
    assert denied["value"]["can_redeem"] is False
    assert denied["value"]["fully_redeemable"] is None
    assert denied["value"]["max_withdrawable"] == 0
    assert denied["value"]["user_lockup_expires_at"] == expiry


@pytest.mark.timeout(300)
def test_strategy_input_recorder_persists_callback_failure(tmp_path: Path) -> None:
    """Persist a strategy exception as a failed decision for later diagnosis.

    Live failures are the decisions most likely to need forensic data; this
    ensures the terminal failure and preceding observations survive shutdown.

    1. Invoke a decorated live decision that records before raising an exception.
    2. Confirm the decorator re-raises the original callback exception.
    3. Retry the same slot and reopen the file to verify independent results.
    """
    # 1. Invoke a decorated live decision that records before raising an exception.
    path = tmp_path / "failed-record.duckdb"
    recorder = DecisionRecorder(
        path,
        "hyper-ai",
        "fixture strategy",
        strategy_file="fixture.py",
    )

    @record_decision
    def decide_trades(input: StrategyInput) -> list[TradeExecution]:
        input.recorder.record("calculation", "before_failure", 1)
        raise ValueError("fixture failure")

    # 2. Confirm the decorator re-raises the original callback exception.
    with pytest.raises(ValueError, match="fixture failure"):
        decide_trades(_make_input(tmp_path / "hyper-ai.json", recorder))
    # 3. Retry the same slot and reopen the file to verify independent results.
    @record_decision
    def retry(input: StrategyInput) -> list[TradeExecution]:
        """Complete the same decision slot with a fresh invocation."""
        return []

    assert retry(_make_input(tmp_path / "hyper-ai.json", recorder)) == []
    recorder.close()
    connection = connect(str(path))
    failed, completed = connection.execute(
        "SELECT invocation_id, status, error, observations FROM decisions ORDER BY started_at"
    ).fetchall()
    connection.close()
    assert failed[0] != completed[0]
    assert failed[1] == "failed"
    assert json.loads(failed[2])["type"] == "ValueError"
    assert json.loads(failed[3])[0]["name"] == "before_failure"
    assert completed[1] == "completed"
    assert json.loads(completed[3]) == []


@pytest.mark.timeout(300)
def test_strategy_input_recorder_canonicalises_unordered_values() -> None:
    """Keep content hashes stable when unordered values change insertion order.

    Content-addressed deduplication depends on logically equal inputs producing
    identical bytes, regardless of Python mapping or set construction order.

    1. Canonicalise mappings containing non-string keys in both insertion orders.
    2. Canonicalise frozensets containing the same values in both insertion orders.
    3. Compare the canonical JSON used as the content-hash input.
    4. Read back tagged values and preserve the original Series schema.
    """
    # 1. Canonicalise mappings containing non-string keys in both insertion orders.
    first_mapping = canonical_json(to_json_value({2: "two", 1: "one"}))
    second_mapping = canonical_json(to_json_value({1: "one", 2: "two"}))

    # 2. Canonicalise frozensets containing the same values in both insertion orders.
    first_frozenset = canonical_json(to_json_value(frozenset({"a", "b"})))
    second_frozenset = canonical_json(to_json_value(frozenset({"b", "a"})))

    # 3. Compare the canonical JSON used as the content-hash input.
    assert first_mapping == second_mapping
    assert first_frozenset == second_frozenset
    # 4. Read back tagged values and preserve the original Series schema.
    # Tagged scalar values remain decodable after canonical storage, while a
    # user dictionary containing "$type" stays an ordinary dictionary.
    literal_mapping = {"$type": "timestamp_ns", "value": "123"}
    assert decode_json_value(json.loads(canonical_json(to_json_value(literal_mapping)))) == literal_mapping
    enum_set = {ExecutionMode.unit_testing_trading}
    assert decode_json_value(json.loads(canonical_json(to_json_value(enum_set)))) == {ExecutionMode.unit_testing_trading.value}
    series = pd.Series([1.0], index=pd.DatetimeIndex(["2026-01-01"]), name="tvl")
    schema, chunks = encode_frame_chunks(series)
    assert schema["container"] == "series"
    assert schema["name"] == "tvl"
    assert decode_json_value(json.loads(canonical_json(chunks[0]["payload"])))["index_values"][0][0] == series.index[0]
