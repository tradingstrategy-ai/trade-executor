"""Resolve which Lagoon Safe and guard module act for a pair's chain.

A multichain Lagoon deployment has one Safe address on every chain, each with
its own ``TradingStrategyModuleV0``. The primary chain's module belongs to the
Lagoon vault; every other chain uses a satellite Safe configured through
``SATELLITE_MODULES``. Execution and the decision-time deposit check must agree
on that choice. Otherwise the check could ask one guard while the router signs
through another.

Callers:

- :py:meth:`tradeexecutor.strategy.generic.generic_router.GenericRouting._use_trade_chain`
  selects the satellite transaction builder for a trade on another chain.
- :py:func:`tradeexecutor.ethereum.ethereum_protocol_adapters.create_vault_adapter`
  gives :py:class:`tradeexecutor.ethereum.vault.vault_live_pricing.VaultPricing`
  the guard context for a decision-time deposit check.
"""

from dataclasses import dataclass

from eth_defi.erc_4626.vault_protocol.lagoon.vault import AutomatedSafe
from eth_typing import HexAddress
from web3.contract import Contract

from tradeexecutor.ethereum.lagoon.tx import LagoonTransactionBuilder
from tradeexecutor.state.identifier import normalise_custody_chain_id


class UnresolvedLagoonCustody(Exception):
    """A Lagoon deployment trades on a chain with no configured satellite Safe.

    This is a configuration error, not an unguarded route. Funds bridged to
    such a chain could not be deposited.
    """


@dataclass(frozen=True, slots=True)
class LagoonGuardContext:
    """Guard and accounts that validate a guarded deposit on one chain."""

    #: EVM chain holding the custody account.
    chain_id: int

    #: ``TradingStrategyModuleV0`` of that chain's Safe; it exposes ``validateCall()``.
    guard: Contract

    #: Asset-manager hot wallet the module accepts as caller.
    sender: HexAddress

    #: Safe that owns vault shares.
    owner: HexAddress


def resolve_lagoon_custody(
    tx_builder: object,
    satellite_vaults: dict[int, AutomatedSafe],
    chain_id: int,
) -> AutomatedSafe | None:
    """Return the Lagoon Safe that trades on a chain.

    :param tx_builder:
        The execution model's primary transaction builder.
    :param satellite_vaults:
        Effective mapping of EVM chain id to satellite Safe, as held by the
        pair configurator.
    :param chain_id:
        Dataset or EVM chain id of the trade. Native-vault dataset chains are
        mapped to their custody chain.
    :return:
        The primary Lagoon vault on its own chain, the satellite Safe on any
        other chain, or ``None`` when custody is not a Lagoon Safe, e.g. a hot
        wallet.
    :raise UnresolvedLagoonCustody:
        If custody is Lagoon but the chain has no satellite Safe.
    """
    if not isinstance(tx_builder, LagoonTransactionBuilder):
        return None
    custody_chain_id = normalise_custody_chain_id(chain_id)
    if custody_chain_id == tx_builder.chain_id:
        return tx_builder.vault
    satellite = satellite_vaults.get(custody_chain_id)
    if satellite is None:
        raise UnresolvedLagoonCustody(f"No satellite vault configured for chain {custody_chain_id}. Available satellite chains: {list(satellite_vaults.keys())}")
    return satellite


def resolve_lagoon_guard_context(
    tx_builder: object,
    satellite_vaults: dict[int, AutomatedSafe],
    chain_id: int,
) -> LagoonGuardContext | None:
    """Return the guard that validates a deposit on a chain.

    :param tx_builder:
        The execution model's primary transaction builder.
    :param satellite_vaults:
        Effective mapping of EVM chain id to satellite Safe.
    :param chain_id:
        Dataset or EVM chain id of the vault.
    :return:
        Guard context, or ``None`` when custody is not a Lagoon Safe.
    :raise UnresolvedLagoonCustody:
        If custody is Lagoon but the chain has no satellite Safe or module.
    """
    safe = resolve_lagoon_custody(tx_builder, satellite_vaults, chain_id)
    if safe is None:
        return None
    if not safe.trading_strategy_module_address:
        raise UnresolvedLagoonCustody(f"Safe {safe.safe_address} on chain {normalise_custody_chain_id(chain_id)} has no TradingStrategyModuleV0 configured")
    return LagoonGuardContext(
        chain_id=normalise_custody_chain_id(chain_id),
        guard=safe.trading_strategy_module,
        sender=tx_builder.hot_wallet.address,
        owner=safe.safe_address,
    )
