"""Reproduce ECO's 10 December 2026 guard refusal with the live deposit check.

Issue #1758: ECO selected Bitwise Premium+ (PPLUS) after a metadata refresh,
but its Ethereum ``TradingStrategyModuleV0`` had been deployed on 1 December
without it. The executor signed an approval and a deposit that both reverted
in block 26,596,321. Two blocks earlier the same Safe had deposited into
``0xc92a…7528``, a vault in the deployment list.

This forks Ethereum just before the incident block and asks the real module
through :py:meth:`VaultPricing.check_deposit_admission` and
:py:meth:`PositionManager.check_vault_deposit`. Only ``eth_call`` reads are
made; nothing is signed.
"""

import datetime
import os
from collections.abc import Iterator
from decimal import Decimal

import pytest
from eth_defi.abi import get_deployed_contract
from eth_defi.provider.anvil import AnvilLaunch, fork_network_anvil
from eth_defi.provider.multi_provider import create_multi_provider_web3
from tradingstrategy.chain import ChainId
from tradingstrategy.exchange import ExchangeUniverse
from tradingstrategy.timebucket import TimeBucket
from tradingstrategy.universe import Universe
from web3 import Web3

from tradeexecutor.ethereum.lagoon.custody import LagoonGuardContext
from tradeexecutor.ethereum.vault.vault_live_pricing import VaultPricing
from tradeexecutor.state.identifier import AssetIdentifier, TradingPairIdentifier, TradingPairKind
from tradeexecutor.state.state import State
from tradeexecutor.strategy.pandas_trader.position_manager import PositionManager
from tradeexecutor.strategy.redemption import DepositCheckStage

JSON_RPC_ETHEREUM = os.environ.get("JSON_RPC_ETHEREUM")

#: Last block before the incident's reverted approval and deposit.
FORK_BLOCK = 26_596_320

#: ECO's Ethereum satellite Safe, its module and the asset-manager hot wallet.
ECO_SAFE = "0x79836398110da85D0459199B4699d353e14dCC77"
ECO_MODULE = "0xb0458abb4dE4FD92f835196bA82eb8aC884f0330"
ECO_ASSET_MANAGER = "0x35124160da9D6be7898B754ccD447B1862343A51"

#: Bitwise Premium+, refused by the module in the incident.
PPLUS = "0xbc5d3722376d44f3bC316C6EA61C9Bd553Be8CBe"

#: The vault ECO deposited into at block 26,596,318 through the same module.
ALLOWED_VAULT = "0xc92A37Fd0250F4eecF092960a2F70A1334217528"

USDC = "0xA0b86991c6218b36c1d19D4a2e9Eb0cE3606eB48"

pytestmark = pytest.mark.skipif(not JSON_RPC_ETHEREUM, reason="JSON_RPC_ETHEREUM required")


@pytest.fixture(scope="module")
def anvil_ethereum() -> Iterator[AnvilLaunch]:
    """Fork Ethereum at the incident's state."""
    launch = fork_network_anvil(JSON_RPC_ETHEREUM, fork_block_number=FORK_BLOCK)
    try:
        yield launch
    finally:
        launch.close()


@pytest.fixture(scope="module")
def web3(anvil_ethereum: AnvilLaunch) -> Web3:
    """Connect through the fallback provider, as production does."""
    return create_multi_provider_web3(anvil_ethereum.json_rpc_url, retries=1)


def _vault_pair(internal_id: int, address: str) -> TradingPairIdentifier:
    """Ethereum USDC vault pair resolved by autodetection."""
    usdc = AssetIdentifier(ChainId.ethereum.value, USDC, "USDC", 6, 1)
    share = AssetIdentifier(ChainId.ethereum.value, address, f"V{internal_id}", 6, internal_id)
    return TradingPairIdentifier(share, usdc, address, address, internal_id=internal_id, kind=TradingPairKind.vault)


def test_eco_module_refuses_pplus_before_any_transaction(web3: Web3) -> None:
    """The live check refuses PPLUS with the incident's revert and admits a listed vault.

    1. Build live vault pricing that resolves ECO's Safe and module.
    2. Check the incident's 136.456164 USDC PPLUS deposit and a listed vault.
    3. Confirm the position manager refuses PPLUS and allows the listed vault.
    """
    # 1. Build live vault pricing that resolves ECO's Safe and module.
    module = get_deployed_contract(web3, "safe-integration/TradingStrategyModuleV0.json", ECO_MODULE)
    context = LagoonGuardContext(chain_id=1, guard=module, sender=ECO_ASSET_MANAGER, owner=ECO_SAFE)
    pricing = VaultPricing(web3, owner_address_resolver=lambda pair: ECO_SAFE, guard_resolver=lambda pair: context)
    pplus = _vault_pair(1, PPLUS)
    allowed = _vault_pair(2, ALLOWED_VAULT)
    timestamp = datetime.datetime(2026, 12, 10)

    # 2. Check the incident's PPLUS deposit and a listed vault.
    pplus_checks = pricing.check_deposit_admission(timestamp, pplus, amount=Decimal("136.456164"), stage=DepositCheckStage.buy_rebalance)
    assert pplus_checks.venue.can_deposit
    assert not pplus_checks.guard.can_deposit
    assert pplus_checks.guard.evidence_reason == "Approve address not allowed"
    assert pplus_checks.admission.guard.denied_call.target == USDC

    allowed_checks = pricing.check_deposit_admission(timestamp, allowed, amount=Decimal(100), stage=DepositCheckStage.buy_rebalance)
    assert allowed_checks.guard.can_deposit
    assert len(allowed_checks.admission.guard.validated_calls) == 2

    # 3. Confirm the position manager refuses PPLUS and allows the listed vault.
    universe = Universe(time_bucket=TimeBucket.d1, chains={ChainId.ethereum}, exchange_universe=ExchangeUniverse({}))
    manager = PositionManager(timestamp, universe, State(), pricing, live_deposit_admission=True)
    assert not manager.check_vault_deposit(pplus, amount=Decimal("136.456164")).can_deposit
    assert manager.check_vault_deposit(allowed, amount=Decimal(100)).can_deposit
    assert not manager.is_whitelisted_vault(pplus)
