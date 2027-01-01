"""Report the value a Lagoon vault holds outside its state.

The command sends no transaction, needs no private key and never writes the
state file, so it takes no state lock and can run beside the live executor.
"""

from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path

from eth_defi.hyperliquid.session import (
    HYPERLIQUID_API_URL,
    HYPERLIQUID_TESTNET_API_URL,
    create_hyperliquid_session,
)
from eth_defi.lighter.api import fetch_lighter_accounts
from eth_defi.lighter.session import create_lighter_session
from eth_defi.lighter.valuation import fetch_lighter_accounts_equity
from tabulate import tabulate
from tradingstrategy.chain import ChainId
from web3 import Web3

from . import shared_options
from .app import app
from ..account_check import configure_account_check
from ..bootstrap import (
    configure_default_chain,
    create_state_store,
    create_sync_model,
    create_web3_config,
    prepare_executor_id,
    resolve_deployment_file,
)
from ..log import setup_logging
from ...ethereum.vault.hypercore_dust_claim import (
    fetch_hypercore_dust_snapshot,
    get_state_hypercore_vault_addresses,
)
from ...exchange_account.lighter import is_lighter_exchange_account_pair
from ...exchange_account.sub_account import get_lighter_account_resolution
from ...state.position import TradingPosition
from ...state.state import State
from ...state.types import USDollarAmount
from ...strategy.account_correction import calculate_account_corrections
from ...strategy.dust import HYPERCORE_ACCEPTED_RESIDUAL_USD
from ...strategy.execution_model import AssetManagementMode
from ...strategy.strategy_module import read_strategy_module
from ...strategy.sync_model import SyncModel


@dataclass(slots=True)
class DustRow:
    """One line of the dust report."""

    #: Where the balance is: a chain or a venue
    location: str

    #: Token, or sub-account of the venue
    sub_account: str

    #: Balance above the state. Negative if the state expects more.
    amount: Decimal

    #: ``None`` if the state gives no usable price for the token
    usd_value: USDollarAmount | None

    note: str = ""


def find_token_dust(state: State, sync_model: SyncModel) -> list[DustRow]:
    """Compare the Safe's token balances with the state, on every chain.

    Only tokens recorded in the state are read.
    """
    rows = []
    for check in calculate_account_corrections(None, [], state, sync_model, all_balances=True):
        amount, usd_value = check.quantity, check.usd_value
        closed_bridge = next((p for p in check.positions if isinstance(p, TradingPosition) and p.is_closed() and p.pair.is_cctp_bridge()), None)
        if closed_bridge:
            # The check compares with the capital of the reopened bridge, which
            # is negative for an overdrawn bridge. The Safe's balance is the dust.
            amount = check.actual_amount
            usd_value = closed_bridge.calculate_quantity_usd_value(amount)
        if any(isinstance(p, TradingPosition) and p.is_loan_based() for p in check.positions):
            # The check prices both loan tokens as the base token, and debt is not dust
            usd_value = None
        if amount:
            rows.append(DustRow(ChainId(check.asset.chain_id).get_name(), check.asset.token_symbol, amount, usd_value))
    return rows


def find_hypercore_dust(state: State, safe_address: str) -> list[DustRow]:
    """List the Safe's HyperCore cash and the equity in vaults without a position."""
    pairs = [p.pair for p in state.portfolio.get_all_positions() if p.pair.is_hyperliquid_vault()]
    if not pairs:
        return []
    is_testnet = pairs[0].other_data.get("exchange_is_testnet", False)
    session = create_hyperliquid_session(api_url=HYPERLIQUID_TESTNET_API_URL if is_testnet else HYPERLIQUID_API_URL)
    snapshot = fetch_hypercore_dust_snapshot(session, safe_address)
    tracked = get_state_hypercore_vault_addresses(state)
    leftovers = [e.equity for e in snapshot.vault_equities if Web3.to_checksum_address(e.vault_address) not in tracked]
    large = sum(equity > HYPERCORE_ACCEPTED_RESIDUAL_USD for equity in leftovers)
    vaults = sum(leftovers, Decimal(0))
    return [
        DustRow("HyperCore", "Spot USDC", snapshot.spot_total_usdc, float(snapshot.spot_total_usdc)),
        DustRow("HyperCore", "Perp withdrawable USDC", snapshot.perp_withdrawable, float(snapshot.perp_withdrawable)),
        DustRow("HyperCore", f"Vaults without a position ({len(leftovers)})", vaults, float(vaults), f"{large} over {float(HYPERCORE_ACCEPTED_RESIDUAL_USD):g} USDC" if large else ""),
    ]


def find_lighter_dust(state: State, sync_model: SyncModel, safe_address: str) -> list[DustRow]:
    """List the collateral of the Safe's Lighter accounts that the state does not count.

    Collateral can reach an account before its first position, so recorded
    accounts are checked as well as positions.
    """
    portfolio = state.portfolio
    pool_account = getattr(sync_model, "lighter_pool_account", None)
    has_positions = any(is_lighter_exchange_account_pair(p.pair) or p.pair.is_lighter_pool() for p in portfolio.get_all_positions())
    if not (has_positions or pool_account or portfolio.lighter_idle_collateral or get_lighter_account_resolution(state)):
        return []

    if portfolio.has_incomplete_lighter_valuation():
        raise RuntimeError("The recorded Lighter idle collateral is not valid, so dust cannot be told apart; run check-accounts")

    with create_lighter_session() as session:
        accounts = fetch_lighter_accounts(session, safe_address)
        if accounts is None:
            raise RuntimeError(f"Lighter lists no accounts for {safe_address}")
        equities = fetch_lighter_accounts_equity(session, safe_address)

    tracked = {int(p.pair.get_exchange_account_id()) for p in portfolio.get_open_and_frozen_positions() if is_lighter_exchange_account_pair(p.pair)}
    idle = {record.account_index: record.amount for record in portfolio.lighter_idle_collateral.values()}
    rows = []
    for index in accounts.get_all_indices():
        collateral = equities[index].collateral
        if index in tracked:
            amount, note = Decimal(0), "valued in the state"
        else:
            amount, note = collateral - idle.get(index, Decimal(0)), ""
        rows.append(DustRow("Lighter", f"Account {index}", amount, float(amount), note))
    return rows


def format_dust_report(executor_id: str, safe_address: str, rows: list[DustRow]) -> str:
    """Format the rows and their USD total.

    A balance below the state is not dust, so it is shown but not added up.
    """
    table = []
    total = 0.0
    for row in rows:
        note = row.note
        if row.amount < 0:
            note = "below state, not in total"
        elif row.usd_value is None:
            note = "not valued, not in total"
        else:
            total += row.usd_value
        usd_value = "" if row.usd_value is None else f"{row.usd_value:.6f}"
        table.append([executor_id, f"Safe {safe_address} {row.location}", row.sub_account, f"{row.amount:f}", usd_value, note])
    table.append([executor_id, "Total", "", "", f"{total:.6f}", ""])
    return tabulate(
        table,
        headers=["Executor", "Account", "Sub-account", "Amount", "Value (USD)", "Note"],
        tablefmt="rounded_outline",
        disable_numparse=True,
        colalign=("left", "left", "left", "right", "right", "left"),
    )


@app.command()
@shared_options.with_json_rpc_options()
def check_dust(
    id: str = shared_options.id,
    strategy_file: Path = shared_options.strategy_file,
    state_file: Path | None = shared_options.state_file,
    log_level: str = shared_options.log_level,
    asset_management_mode: AssetManagementMode = shared_options.asset_management_mode,
    vault_address: str | None = shared_options.vault_address,
    vault_adapter_address: str | None = shared_options.vault_adapter_address,
    rpc_kwargs: dict | None = None,
    unit_testing: bool = shared_options.unit_testing,
):
    """Report the value a Lagoon vault holds outside its state.

    Lists the tokens in the Safe above their recorded balance, HyperCore spot
    and perp USDC, equity in HyperCore vaults without a position and untracked
    Lighter collateral, with a total in USD.

    The command is read-only and can run beside the live executor. Run it when
    no trade is in progress: a balance in transit is reported as dust. It exits
    with an error if a chain or a venue cannot be read.
    """
    id = prepare_executor_id(id, strategy_file)
    setup_logging(log_level)
    assert asset_management_mode == AssetManagementMode.lagoon, "check-dust supports Lagoon vaults only"

    web3config = create_web3_config(gas_price_method=None, unit_testing=unit_testing, **rpc_kwargs)
    configure_default_chain(web3config, read_strategy_module(strategy_file))
    sync_model = create_sync_model(
        asset_management_mode,
        web3config.get_default(),
        None,
        vault_address,
        vault_adapter_address,
    )

    state_file = Path(state_file or f"state/{id}.json")
    store = create_state_store(state_file)
    assert not store.is_pristine(), f"State does not exist yet: {state_file}"
    state = store.load()
    configure_account_check(sync_model, web3config, resolve_deployment_file(id, state_file), state)

    safe_address = sync_model.get_token_storage_address()
    rows = find_token_dust(state, sync_model)
    rows += find_hypercore_dust(state, safe_address)
    rows += find_lighter_dust(state, sync_model, safe_address)
    print(format_dust_report(id, safe_address, rows))
