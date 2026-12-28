"""Decision-time vault deposit admission: venue preflight, guard and strategy gates.

ECO's 10 December 2026 incident (issue #1758): the strategy selected Bitwise
Premium+ after a metadata refresh, but the Ethereum Safe's
TradingStrategyModuleV0 had never registered it. Nothing before signing asked
the guard, so both calls reverted onchain and the rebalance halted.

These tests use a real :py:class:`PositionManager` and real AlphaModel code
with a pricing double that returns fixed eth-defi admission evidence. The
eth-defi side, including a real ``validateCall()``, is covered by
``deps/web3-ethereum-defi/tests/guard/test_guard_deposit_admission.py``.
"""

import dataclasses
import datetime
import json
import logging
from pathlib import Path
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from eth_defi.vault.deposit_admission import (
    DepositAdmission,
    GuardAdmissionOutcome,
    GuardDepositAdmission,
    GuardEvidenceScope,
    VenueDepositPreflight,
)
from eth_defi.vault.deposit_redeem import DepositAcceptance, DepositAcceptanceStatus, GuardV0ValidationCall
from hexbytes import HexBytes
from tradingstrategy.chain import ChainId
from tradingstrategy.exchange import ExchangeUniverse
from tradingstrategy.timebucket import TimeBucket
from tradingstrategy.universe import Universe
from tradingstrategy.vault import VaultDepositPermission, VaultDepositStatus, VaultMetadata
from web3 import Web3

from tradeexecutor.ethereum.lagoon.custody import UnresolvedLagoonCustody, resolve_lagoon_custody, resolve_lagoon_guard_context
from tradeexecutor.ethereum.ethereum_protocol_adapters import create_vault_adapter
from tradeexecutor.ethereum.lagoon.tx import LagoonTransactionBuilder
from tradeexecutor.ethereum.vault.hypercore_vault import create_hypercore_vault_pair
from tradeexecutor.ethereum.vault import vault_live_pricing
from tradeexecutor.state.identifier import AssetIdentifier, TradingPairIdentifier, TradingPairKind
from tradeexecutor.state.other_data import OtherData
from tradeexecutor.strategy.generic.pair_configurator import ProtocolRoutingId
from tradeexecutor.testing.vault_protocol_universe import create_vault_protocol_universe
from tradeexecutor.state.state import State
from tradeexecutor.strategy.alpha_model import AlphaModel, TradingPairSignal, TradingPairSignalFlags
from tradeexecutor.strategy.pandas_trader.position_manager import PositionManager
from tradeexecutor.strategy.phase_aware import EVENT_PARK, PhaseAwareAlphaModel, QueueVaultEvent, append_queue_event, read_open_park_events
from tradeexecutor.strategy.redemption import DepositBlockReason, DepositCheckResult, DepositCheckStage, VaultClosureOutcome
from tradeexecutor.strategy.vault_closure import (
    LAGOON_GUARD_RECORD_SOURCE,
    LAGOON_GUARD_SOURCE,
    DepositAdmissionChecks,
    can_interact_with_vault,
    deposit_check_from_guard_admission,
    deposit_check_from_venue_preflight,
)

TIMESTAMP = datetime.datetime(2026, 12, 10)
GUARD = "0xb0458abb4dE4FD92f835196bA82eb8aC884f0330"
SAFE = "0x79836398110da85D0459199B4699d353e14dCC77"
USDC = "0xA0b86991c6218b36c1d19D4a2e9Eb0cE3606eB48"
PPLUS = "0xbc5d3722376d44f3bc316c6ea61c9bd553be8cbe"


def _vault_pair(internal_id: int, address: str, *, metadata: VaultMetadata | None = None) -> TradingPairIdentifier:
    """Build an Ethereum USDC vault pair, optionally with producer metadata."""
    usdc = AssetIdentifier(ChainId.ethereum.value, USDC, "USDC", 6, 1)
    share = AssetIdentifier(ChainId.ethereum.value, address, f"V{internal_id}", 6, internal_id)
    pair = TradingPairIdentifier(share, usdc, address, address, internal_id=internal_id, kind=TradingPairKind.vault)
    if metadata is not None:
        pair.other_data["token_metadata"] = metadata
    return pair


def _metadata(*, status: VaultDepositStatus | None = None, permission: VaultDepositPermission | None = None) -> VaultMetadata:
    """Producer metadata as a refreshed universe would carry it."""
    return VaultMetadata(
        vault_name="Bitwise Premium+",
        protocol_name="Ember",
        protocol_slug="ember",
        features=[],
        deposit_status=status,
        deposit_permission=permission,
        deposit_status_observed_at=datetime.datetime(2026, 12, 9, 23),
    )


def _preflight(status: DepositAcceptanceStatus = DepositAcceptanceStatus.accepted, *, available: int | None = None) -> VenueDepositPreflight:
    """eth-defi's venue preflight outcome for one deposit manager answer."""
    return VenueDepositPreflight(
        acceptance=DepositAcceptance(status, f"legacy_{status.value}"),
        message=f"adapter says {status.value}",
        available_raw_amount=available,
        request=None,
    )


def _guard(outcome: GuardAdmissionOutcome, scope: GuardEvidenceScope = GuardEvidenceScope.complete, reason: str | None = None) -> GuardDepositAdmission:
    """eth-defi's guard verdict; a denial names the incident's approval call."""
    approval = GuardV0ValidationCall(target=USDC, calldata="0x095ea7b3", selector=HexBytes("0x095ea7b3"))
    return GuardDepositAdmission(
        outcome=outcome,
        scope=scope,
        guard_address=GUARD,
        validated_calls=(),
        denied_call=approval if outcome is GuardAdmissionOutcome.denied else None,
        reason=reason,
    )


# Mapping tables


@pytest.mark.parametrize(
    ("preflight", "planned", "can_deposit", "reason_code", "status"),
    [
        (_preflight(), True, True, None, VaultClosureOutcome.open),
        (_preflight(DepositAcceptanceStatus.whitelisting_required), False, False, DepositBlockReason.deposit_request_unavailable, VaultClosureOutcome.account_restricted),
        (_preflight(DepositAcceptanceStatus.admission_rejected), False, False, DepositBlockReason.deposit_request_unavailable, VaultClosureOutcome.account_restricted),
        (_preflight(DepositAcceptanceStatus.request_pending), False, False, DepositBlockReason.deposit_request_unavailable, VaultClosureOutcome.account_restricted),
        (_preflight(DepositAcceptanceStatus.paused), False, False, DepositBlockReason.vault_deposits_closed, VaultClosureOutcome.closed),
        (_preflight(DepositAcceptanceStatus.closed), False, False, DepositBlockReason.vault_deposits_closed, VaultClosureOutcome.closed),
        (_preflight(DepositAcceptanceStatus.capacity_limited, available=0), False, False, DepositBlockReason.vault_max_deposit_zero, VaultClosureOutcome.account_restricted),
        (_preflight(DepositAcceptanceStatus.capacity_limited, available=50_000_000), True, False, DepositBlockReason.deposit_request_unavailable, VaultClosureOutcome.account_restricted),
        (_preflight(DepositAcceptanceStatus.capacity_limited, available=50_000_000), False, True, None, VaultClosureOutcome.unknown),
        (_preflight(DepositAcceptanceStatus.below_minimum), True, True, None, VaultClosureOutcome.unknown),
        (_preflight(DepositAcceptanceStatus.unsupported), False, False, DepositBlockReason.deposit_request_unavailable, VaultClosureOutcome.policy_blocked),
        (_preflight(DepositAcceptanceStatus.unavailable), True, False, DepositBlockReason.unknown, VaultClosureOutcome.unknown),
        (_preflight(DepositAcceptanceStatus.unavailable), False, True, None, VaultClosureOutcome.unknown),
        (_preflight(DepositAcceptanceStatus.unknown), False, False, DepositBlockReason.unknown, VaultClosureOutcome.unknown),
    ],
    ids=[
        "built", "allow_list", "admission", "pending", "paused", "closed", "zero_capacity",
        "planned_above_capacity", "probe_above_capacity", "below_minimum", "unsupported",
        "planned_unavailable", "probe_unavailable", "read_failed",
    ],
)
def test_venue_preflight_mapping(preflight: VenueDepositPreflight, planned: bool, can_deposit: bool, reason_code: DepositBlockReason | None, status: VaultClosureOutcome) -> None:
    """Each adapter outcome maps to the documented decision and evidence.

    1. Map one eth-defi venue preflight outcome, with or without a planned amount.
    2. Check the decision, reason code, evidence status and the typed status
       kept in ``evidence_reason``, which separates a pause from a closure.
    3. Check capacity is reported in USD and the shared closure rule agrees.
    """
    # 1. Map one eth-defi venue preflight outcome.
    pair = _vault_pair(1, PPLUS)
    result = deposit_check_from_venue_preflight(preflight, pair=pair, timestamp=TIMESTAMP, stage=DepositCheckStage.buy_rebalance, planned_amount=planned, denomination_decimals=6)

    # 2. Check the decision and its evidence.
    assert (result.can_deposit, result.reason_code, result.evidence_status) == (can_deposit, reason_code, status)
    assert (result.evidence_reason, result.message) == (preflight.acceptance.status.value, preflight.message)

    # 3. Check capacity units and agreement with the shared closure rule.
    if preflight.available_raw_amount:
        assert result.max_deposit == pytest.approx(50.0)
    assert can_interact_with_vault(pair, deposit_check=result) is can_deposit


@pytest.mark.parametrize(
    ("guard", "can_deposit", "reason_code", "status"),
    [
        (_guard(GuardAdmissionOutcome.denied, reason="Approve address not allowed"), False, DepositBlockReason.deposit_request_unavailable, VaultClosureOutcome.account_restricted),
        (_guard(GuardAdmissionOutcome.allowed), True, None, VaultClosureOutcome.open),
        (_guard(GuardAdmissionOutcome.allowed, GuardEvidenceScope.partial), True, None, VaultClosureOutcome.unknown),
        (_guard(GuardAdmissionOutcome.unknown, reason="Guard read failed"), False, DepositBlockReason.unknown, VaultClosureOutcome.unknown),
    ],
    ids=["denied", "complete", "partial", "unknown"],
)
def test_guard_admission_mapping(guard: GuardDepositAdmission, can_deposit: bool, reason_code: DepositBlockReason | None, status: VaultClosureOutcome) -> None:
    """A partial pass never claims an open route; a denial names the refused call.

    1. Map one eth-defi guard verdict.
    2. Check the decision and evidence, and that a denial names the call.
    """
    # 1. Map one eth-defi guard verdict.
    result = deposit_check_from_guard_admission(guard, pair=_vault_pair(1, PPLUS), timestamp=TIMESTAMP, stage=DepositCheckStage.buy_rebalance)

    # 2. Check the decision and evidence.
    assert (result.can_deposit, result.reason_code, result.evidence_status, result.evidence_source) == (can_deposit, reason_code, status, LAGOON_GUARD_SOURCE)
    if guard.outcome is GuardAdmissionOutcome.denied:
        assert "Approve address not allowed" in result.message
        assert USDC in result.message and "0x095ea7b3" in result.message


# Custody resolution


def _lagoon_builder(chain_id: int, vault: object) -> LagoonTransactionBuilder:
    """A primary Lagoon builder without a connection; only routing fields are read."""
    builder = object.__new__(LagoonTransactionBuilder)
    builder.chain_id = chain_id
    builder.vault = vault
    builder.hot_wallet = SimpleNamespace(address="0x0000000000000000000000000000000000000abc")
    return builder


def test_custody_resolution_matches_execution_routing() -> None:
    """Pick the Safe the router would sign through, and fail on a missing satellite.

    1. Configure an Arbitrum primary vault with Ethereum and HyperEVM satellites.
    2. Resolve the primary, a satellite and a native dataset chain.
    3. Refuse a Lagoon chain without a satellite; return nothing for hot-wallet custody.
    4. Resolve the guard context for the Ethereum satellite.
    """
    # 1. Configure an Arbitrum primary vault with two satellites.
    primary = SimpleNamespace(safe_address=SAFE, trading_strategy_module_address="0x1", trading_strategy_module="primary-module")
    ethereum = SimpleNamespace(safe_address=SAFE, trading_strategy_module_address=GUARD, trading_strategy_module="ethereum-module")
    hyperevm = SimpleNamespace(safe_address=SAFE, trading_strategy_module_address="0x2", trading_strategy_module="hyperevm-module")
    builder = _lagoon_builder(ChainId.arbitrum.value, primary)
    satellites = {ChainId.ethereum.value: ethereum, ChainId.hyperliquid.value: hyperevm}

    # 2. Resolve the primary, a satellite and HyperCore's custody chain.
    assert resolve_lagoon_custody(builder, satellites, ChainId.arbitrum.value) is primary
    assert resolve_lagoon_custody(builder, satellites, ChainId.ethereum.value) is ethereum
    assert resolve_lagoon_custody(builder, satellites, ChainId.hypercore.value) is hyperevm

    # 3. A missing satellite is a configuration fault; a hot wallet has no guard.
    with pytest.raises(UnresolvedLagoonCustody, match="No satellite vault configured for chain 8453"):
        resolve_lagoon_custody(builder, satellites, ChainId.base.value)
    assert resolve_lagoon_custody(SimpleNamespace(chain_id=1), satellites, ChainId.ethereum.value) is None

    # 4. The guard context carries the module, Safe and asset manager.
    context = resolve_lagoon_guard_context(builder, satellites, ChainId.ethereum.value)
    assert (context.guard, context.owner, context.sender) == ("ethereum-module", SAFE, "0x0000000000000000000000000000000000000abc")


def test_guarded_route_uses_the_satellite_safe_from_the_effective_mapping(monkeypatch: pytest.MonkeyPatch) -> None:
    """The existing check, the venue preflight and the guard must see the Safe execution signs for.

    1. Build the vault adapter from a configurator mapping that the execution
       model does not hold, with a distinct satellite Safe.
    2. Check the pricing model's owner, used by the existing ``check_deposit()``,
       is the satellite Safe.
    3. Run the live admission check and check eth-defi was asked about the
       satellite Safe and its module.
    """
    # 1. The satellite exists only in the configurator's effective mapping.
    satellite_safe = "0x0000000000000000000000000000000000005a7e"
    primary = SimpleNamespace(safe_address=SAFE, trading_strategy_module_address="0x1", trading_strategy_module="primary-module")
    satellite = SimpleNamespace(safe_address=satellite_safe, trading_strategy_module_address=GUARD, trading_strategy_module="ethereum-module")
    builder = _lagoon_builder(ChainId.arbitrum.value, primary)
    builder.get_token_delivery_address = lambda: SAFE
    execution_model = SimpleNamespace(tx_builder=builder, satellite_vaults={})
    config = create_vault_adapter(
        Web3(),
        create_vault_protocol_universe(),
        ProtocolRoutingId(router_name="vault", exchange_slug=None),
        execution_model=execution_model,
        satellite_vaults={ChainId.ethereum.value: satellite},
    )
    pricing = config.pricing_model
    pair = _vault_pair(1, PPLUS)

    # 2. The existing deposit check's owner follows the same mapping.
    assert pricing.get_owner_address(pair) == satellite_safe

    # 3. Capture what eth-defi is asked; no RPC is made.
    asked = {}

    def fetch_deposit_admission(vault, owner, amount, guard=None, sender=None):
        asked.update(owner=owner, guard=guard, sender=sender, amount=amount)
        return DepositAdmission(venue=_preflight(), guard=_guard(GuardAdmissionOutcome.allowed))

    monkeypatch.setattr(vault_live_pricing, "fetch_deposit_admission", fetch_deposit_admission)
    monkeypatch.setattr(pricing, "get_vault", lambda pair: SimpleNamespace(denomination_token=SimpleNamespace(decimals=6)))
    checks = pricing.check_deposit_admission(TIMESTAMP, pair, amount=Decimal(100))
    assert asked == {"owner": satellite_safe, "guard": "ethereum-module", "sender": "0x0000000000000000000000000000000000000abc", "amount": Decimal(100)}
    assert checks.guard.can_deposit and checks.venue.can_deposit


# PositionManager decisions


@dataclasses.dataclass
class _AdmissionPricing:
    """Pricing double with the existing check and fixed live admission evidence."""

    #: Existing admission from ``check_deposit()``.
    base: dict[int, DepositCheckResult] = dataclasses.field(default_factory=dict)
    #: eth-defi evidence returned for each pair id; missing means no live adapter.
    admission: dict[int, DepositAdmission] = dataclasses.field(default_factory=dict)
    #: Pair ids that also have a guard; others behave as hot-wallet custody.
    guarded: set[int] = dataclasses.field(default_factory=set)
    admission_calls: list[tuple[int, Decimal | None]] = dataclasses.field(default_factory=list)

    def check_deposit(self, ts, pair, *, stage=DepositCheckStage.unknown) -> DepositCheckResult:
        return self.base.get(pair.internal_id, DepositCheckResult(timestamp=ts, stage=stage))

    def can_deposit(self, ts, pair) -> bool:
        return self.check_deposit(ts, pair).can_deposit

    def check_vault_trade_minimum(self, pair, amount, *, is_buy):
        return None

    def check_deposit_admission(self, ts, pair, *, amount=None, stage=DepositCheckStage.unknown) -> DepositAdmissionChecks | None:
        self.admission_calls.append((pair.internal_id, amount))
        admission = self.admission.get(pair.internal_id)
        if admission is None:
            return None
        venue = deposit_check_from_venue_preflight(admission.venue, pair=pair, timestamp=ts, stage=stage, planned_amount=amount is not None, denomination_decimals=6)
        guard = deposit_check_from_guard_admission(admission.guard, pair=pair, timestamp=ts, stage=stage) if admission.guard is not None else None
        return DepositAdmissionChecks(venue=venue, guard=guard, admission=admission)


def _manager(pricing: _AdmissionPricing, *, live: bool = True, recorder: MagicMock | None = None, state: State | None = None) -> PositionManager:
    """Real position manager for one Ethereum decision."""
    universe = Universe(time_bucket=TimeBucket.d1, chains={ChainId.ethereum}, exchange_universe=ExchangeUniverse({}))
    return PositionManager(TIMESTAMP, universe, state or State(), pricing, recorder=recorder, live_deposit_admission=live)


def test_guard_refusal_decides_for_an_open_vault(caplog: pytest.LogCaptureFixture) -> None:
    """The PPLUS case: the vault accepts deposits, the Safe's guard refuses them.

    1. Check an open vault whose guard refuses the approval, twice.
    2. Check one read, one warning and one recorded observation per manager.
    3. Check an existing refusal stands without reading live admission.
    """
    # 1. Check an open vault whose guard refuses the approval.
    pair = _vault_pair(1, PPLUS)
    pricing = _AdmissionPricing(admission={1: DepositAdmission(venue=_preflight(), guard=_guard(GuardAdmissionOutcome.denied, reason="Approve address not allowed"))})
    recorder = MagicMock()
    manager = _manager(pricing, recorder=recorder)
    with caplog.at_level(logging.WARNING):
        first = manager.check_vault_deposit(pair, amount=Decimal("136.456164"))
        second = manager.check_vault_deposit(pair, amount=Decimal("136.456164"))
    assert first is second
    assert (first.can_deposit, first.evidence_source, first.evidence_reason) == (False, LAGOON_GUARD_SOURCE, "Approve address not allowed")

    # 2. Check one read set, one warning and one observation.
    assert pricing.admission_calls == [(1, Decimal("136.456164"))]
    assert caplog.text.count("Safe's guard refuses") == 1
    assert [call.args[1] for call in recorder.record.call_args_list] == ["vault_selection_guard_mismatch"]
    assert recorder.record.call_args.kwargs["pair_key"] == PPLUS
    assert not manager.is_whitelisted_vault(pair)

    # 3. A vault the existing check already refuses needs no live read.
    closed = DepositCheckResult(timestamp=TIMESTAMP, can_deposit=False, reason_code=DepositBlockReason.vault_deposits_closed)
    refusing = _AdmissionPricing(base={1: closed}, admission=pricing.admission)
    assert _manager(refusing).check_vault_deposit(pair) is closed
    assert refusing.admission_calls == []


def test_hypercore_guard_record_refuses_through_the_same_check(tmp_path: Path) -> None:
    """A HyperCore vault missing from the Lagoon deployment record is refused like any guard denial.

    1. Write a deployment record that permits one HyperCore vault.
    2. Check the permitted vault passes and the missing vault is refused with
       the record as evidence, in both the boolean and the structured check.
    """
    # 1. Write a deployment record that permits one HyperCore vault.
    allowed = "0x0034cd90f5a6195a2e282282a9e551502b7b516c"
    missing = "0xb8f43ee0513e53309b9d6d6a42dce8fdb694b04d"
    record = tmp_path / "deployment.json"
    record.write_text(json.dumps({"deployments": {"hyperliquid": {
        "module_address": GUARD,
        "config": {"any_hypercore_vault": False, "hypercore_vaults": [allowed]},
    }}}))
    usdc = AssetIdentifier(999, "0x0000000000000000000000000000000000000002", "USDC", 6)
    universe = Universe(time_bucket=TimeBucket.d1, chains={ChainId.hypercore}, exchange_universe=ExchangeUniverse({}))
    manager = PositionManager(TIMESTAMP, universe, State(), _AdmissionPricing(), vault_record_file=record, live_deposit_admission=True)

    # 2. The record decides, and no live EVM admission is read for HyperCore.
    assert manager.check_vault_deposit(create_hypercore_vault_pair(usdc, allowed, internal_id=1)).can_deposit
    missing_pair = create_hypercore_vault_pair(usdc, missing, internal_id=2)
    refusal = manager.check_vault_deposit(missing_pair)
    assert (refusal.can_deposit, refusal.evidence_source, refusal.evidence_reason) == (False, LAGOON_GUARD_RECORD_SOURCE, "not_in_guard_record")
    assert not manager.is_whitelisted_vault(missing_pair)
    assert manager.pricing_model.admission_calls == []


def test_venue_refusals_decide_and_metadata_only_warns(caplog: pytest.LogCaptureFixture) -> None:
    """Live venue state decides; producer metadata disagreements are reported, never enforced.

    1. Refuse a paused vault whose metadata says open, and report the
       disagreement once with the metadata observation time.
    2. Refuse a vault whose allow-list excludes the Safe although metadata
       says permissionless, and report it.
    3. Allow a vault that metadata calls closed and whitelisted but whose live
       preflight builds a request, and report the status disagreement.
    """
    # 1. A pause execution would hit is refused now.
    paused = _vault_pair(1, PPLUS, metadata=_metadata(status=VaultDepositStatus.open, permission=VaultDepositPermission.permissionless))
    pricing = _AdmissionPricing(admission={1: DepositAdmission(venue=_preflight(DepositAcceptanceStatus.paused), guard=_guard(GuardAdmissionOutcome.allowed))})
    recorder = MagicMock()
    manager = _manager(pricing, recorder=recorder)
    with caplog.at_level(logging.WARNING):
        result = manager.check_vault_deposit(paused, amount=Decimal(100))
        manager.check_vault_deposit(paused, amount=Decimal(100))
    assert (result.can_deposit, result.reason_code, result.evidence_reason) == (False, DepositBlockReason.vault_deposits_closed, DepositAcceptanceStatus.paused.value)
    assert caplog.text.count("disagrees with live deposit state") == 1
    assert "2026-12-09 23:00:00" in caplog.text
    assert [call.args[1] for call in recorder.record.call_args_list] == ["vault_metadata_deposit_status_mismatch"]

    # 2. The vault's own allow-list refuses; metadata disagreed.
    allow_listed = _vault_pair(2, "0x0000000000000000000000000000000000000002", metadata=_metadata(permission=VaultDepositPermission.permissionless))
    recorder = MagicMock()
    pricing = _AdmissionPricing(admission={2: DepositAdmission(venue=_preflight(DepositAcceptanceStatus.whitelisting_required), guard=None)})
    assert _manager(pricing, recorder=recorder).check_vault_deposit(allow_listed).reason_code is DepositBlockReason.deposit_request_unavailable
    assert [call.args[1] for call in recorder.record.call_args_list] == ["vault_metadata_permission_mismatch"]

    # 3. Metadata alone never refuses.
    stale = _vault_pair(3, "0x0000000000000000000000000000000000000003", metadata=_metadata(status=VaultDepositStatus.closed, permission=VaultDepositPermission.whitelisted))
    recorder = MagicMock()
    pricing = _AdmissionPricing(admission={3: DepositAdmission(venue=_preflight(), guard=_guard(GuardAdmissionOutcome.allowed))})
    assert _manager(pricing, recorder=recorder).check_vault_deposit(stale).can_deposit
    assert [call.args[1] for call in recorder.record.call_args_list] == ["vault_metadata_deposit_status_mismatch"]


def test_unreadable_guard_refuses_without_claiming_a_mismatch(caplog: pytest.LogCaptureFixture) -> None:
    """Fail closed for this vault and say why, without asserting a disagreement.

    1. Return an open venue and an unreadable guard.
    2. Check the deposit is refused as unknown and reported as unverifiable.
    """
    # 1. Return an open venue and an unreadable guard.
    pair = _vault_pair(1, PPLUS)
    pricing = _AdmissionPricing(admission={1: DepositAdmission(venue=_preflight(), guard=_guard(GuardAdmissionOutcome.unknown, reason="Guard read failed: SYNTHETIC_RPC_SECRET"))})
    recorder = MagicMock()
    with caplog.at_level(logging.WARNING):
        result = _manager(pricing, recorder=recorder).check_vault_deposit(pair)

    # 2. Refuse as unknown and record the unverifiable guard.
    assert (result.can_deposit, result.reason_code) == (False, DepositBlockReason.unknown)
    assert "Cannot verify guard permission" in caplog.text
    assert "SYNTHETIC_RPC_SECRET" not in result.to_json()
    assert "SYNTHETIC_RPC_SECRET" not in caplog.text
    assert "SYNTHETIC_RPC_SECRET" not in repr(recorder.record.call_args)
    assert [call.args[1] for call in recorder.record.call_args_list] == ["vault_guard_unknown"]


def test_unguarded_and_non_live_managers() -> None:
    """Hot-wallet custody gets the venue preflight only; non-live managers keep existing admission.

    1. With no guard, refuse a paused vault and allow an open one.
    2. Without the live flag, return the pricing model's check without live reads.
    3. Reject a non-vault pair as a caller error.
    """
    # 1. Hot-wallet custody: no guard, but the venue preflight still applies.
    paused = _vault_pair(1, PPLUS)
    open_vault = _vault_pair(2, "0x0000000000000000000000000000000000000002")
    manager = _manager(_AdmissionPricing(admission={
        1: DepositAdmission(venue=_preflight(DepositAcceptanceStatus.paused), guard=None),
        2: DepositAdmission(venue=_preflight(), guard=None),
    }))
    assert not manager.check_vault_deposit(paused).can_deposit
    assert manager.check_vault_deposit(open_vault).can_deposit
    assert manager.is_whitelisted_vault(paused)

    # 2. Backtests, tests and directly built managers never read live admission.
    base = DepositCheckResult(timestamp=TIMESTAMP, can_deposit=True)
    pricing = _AdmissionPricing(base={1: base}, admission={1: DepositAdmission(venue=_preflight(), guard=_guard(GuardAdmissionOutcome.denied, reason="Target not allowed"))})
    non_live = _manager(pricing, live=False)
    assert non_live.check_vault_deposit(paused) is base
    assert non_live.is_whitelisted_vault(paused)
    assert pricing.admission_calls == []

    # 3. A non-vault pair is a caller error.
    spot = dataclasses.replace(paused, kind=TradingPairKind.spot_market_hold)
    with pytest.raises(ValueError, match="requires a vault pair"):
        non_live.check_vault_deposit(spot)
    with pytest.raises(ValueError, match="requires a vault pair"):
        non_live.is_whitelisted_vault(spot)


# Strategy gates


def _signal(pair: TradingPairIdentifier, usd: float) -> TradingPairSignal:
    """A positive buy adjustment."""
    signal = TradingPairSignal(pair=pair, signal=1.0)
    signal.position_adjust_usd = usd
    signal.position_adjust_quantity = usd
    return signal


def test_alpha_model_gate_refuses_before_cash_checks() -> None:
    """A guard-denied buy is zeroed before budgeting; an independent buy keeps its adjustment.

    1. Give a live manager one guard-denied and one admitted vault buy.
    2. Run AlphaModel's pre-cash-check gate.
    3. Check the denied buy is skipped with its evidence and the other is kept,
       and that the live check saw ``Decimal(adjustment)``, the form
       ``adjust_position()`` puts in the trade.
    4. Check a non-live manager leaves EVM buys to the later existing check.
    """
    # 1. One denied and one admitted buy.
    denied_pair = _vault_pair(1, PPLUS)
    open_pair = _vault_pair(2, "0x0000000000000000000000000000000000000002")
    admission = {
        1: DepositAdmission(venue=_preflight(), guard=_guard(GuardAdmissionOutcome.denied, reason="Approve address not allowed")),
        2: DepositAdmission(venue=_preflight(), guard=_guard(GuardAdmissionOutcome.allowed)),
    }
    pricing = _AdmissionPricing(admission=admission)
    alpha = AlphaModel(TIMESTAMP)
    alpha.signals = {1: _signal(denied_pair, 136.456164), 2: _signal(open_pair, 1000.0)}

    # 2. Run the gate.
    alpha._gate_vault_buys_before_cash_checks(_manager(pricing), frozen_pairs=set(), individual_rebalance_min_threshold=0)

    # 3. The denied buy is skipped; the independent buy keeps its adjustment.
    denied, allowed = alpha.signals[1], alpha.signals[2]
    assert denied.position_adjust_usd == 0
    assert TradingPairSignalFlags.cannot_deposit in denied.flags
    assert denied.other_data["missed_deposit_usd"] == pytest.approx(136.456164)
    assert denied.other_data["deposit_check"]["evidence_source"] == LAGOON_GUARD_SOURCE
    assert allowed.position_adjust_usd == pytest.approx(1000.0)
    assert allowed.get_deposit_check_result(DepositCheckStage.buy_rebalance).can_deposit
    assert pricing.admission_calls == [(1, Decimal(136.456164)), (2, Decimal(1000.0))]

    # 4. A non-live manager does not run the live check.
    non_live_pricing = _AdmissionPricing(admission=admission)
    alpha = AlphaModel(TIMESTAMP)
    alpha.signals = {1: _signal(denied_pair, 100.0)}
    alpha._gate_vault_buys_before_cash_checks(_manager(non_live_pricing, live=False), frozen_pairs=set(), individual_rebalance_min_threshold=0)
    assert alpha.signals[1].position_adjust_usd == pytest.approx(100.0)
    assert non_live_pricing.admission_calls == []


def test_phase_aware_parks_unless_the_guard_denies() -> None:
    """Only a confirmed guard denial stops parking; other refusals keep the existing window rules.

    1. Start with cash parked for a window-gated vault on an earlier cycle.
    2. With a guard denial, check the buy is skipped and the earmark released.
    3. With a permitted guard, or an unreadable one, check a venue-refused
       buy is still parked as before.
    """
    pair = _vault_pair(101, PPLUS)
    venue_refuses = {101: DepositCheckResult(timestamp=TIMESTAMP, can_deposit=False, reason_code=DepositBlockReason.vault_deposits_closed)}

    def run(guard: GuardDepositAdmission) -> tuple[TradingPairSignal, State]:
        # 1. An earlier cycle parked cash for this vault.
        state = State()
        state.other_data = OtherData()
        append_queue_event(state.other_data, QueueVaultEvent(EVENT_PARK, 101, 1000.0, 1))
        pricing = _AdmissionPricing(base=venue_refuses, admission={101: DepositAdmission(venue=_preflight(), guard=guard)})
        alpha = PhaseAwareAlphaModel(TIMESTAMP, cycle=2, venue_pair_ids={999}, window_gated_pair_ids={101})
        alpha.signals = {101: _signal(pair, 1000.0)}
        alpha.apply_phase_aware_intent(_manager(pricing, state=state))
        return alpha.signals[101], state

    # 2. The Safe can never enter this vault: skip, do not park, release the earmark.
    signal, state = run(_guard(GuardAdmissionOutcome.denied, reason="Approve address not allowed"))
    assert signal.position_adjust_usd == 0
    assert TradingPairSignalFlags.cannot_deposit in signal.flags
    assert TradingPairSignalFlags.parked_in_queue_vault not in signal.flags
    assert read_open_park_events(state.other_data) == {}

    # 3. Otherwise the existing rule parks the venue-refused buy.
    for guard in (_guard(GuardAdmissionOutcome.allowed), _guard(GuardAdmissionOutcome.unknown, reason="Guard read failed")):
        signal, state = run(guard)
        assert TradingPairSignalFlags.parked_in_queue_vault in signal.flags
        assert set(read_open_park_events(state.other_data)) == {101}
