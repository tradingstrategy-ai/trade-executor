"""Command-line entry point for the daemon build on the top of Typer."""

from .commands import enzyme_deploy_vault
from .commands.app import app
from .commands.backtest import backtest
from .commands.check_accounts import check_accounts
from .commands.check_dust import check_dust
from .commands.claim_hypercore_vault_dust import claim_hypercore_vault_dust
from .commands.check_universe import check_universe
from .commands.check_wallet import check_wallet
from .commands.close_all import close_all
from .commands.close_position import close_position
from .commands.console import console
from .commands.correct_accounts import correct_accounts
from .commands.correct_history import correct_history
from .commands.rebuild_exchange_account_share_price import rebuild_exchange_account_share_price
from .commands.deploy_guard import deploy_guard
from .commands.enzyme_asset_list import enzyme_asset_list
from .commands.export import export
from .commands.hello import hello
from .commands.lagoon_settle import lagoon_settle
from .commands.lagoon_lighter_test_trade import lagoon_lighter_test_trade
from .commands.lagoon_hypercore_vault_whitelist_status import lagoon_hypercore_vault_whitelist_status
from .commands.lighter_move_funds import lighter_move_funds
from .commands.lagoon_manual_settle import lagoon_manual_settle
from .commands.reclaim_satellites import lagoon_reclaim_satellites
from .commands.reset import reset
from .commands.reset_deposits import reset_deposits
from .commands.show_positions import show_positions
from .commands.show_hypercore_rebalance_costs import show_hypercore_rebalance_costs
from .commands.start import start
from .commands.perform_test_trade import perform_test_trade
from .commands.prepare_report import prepare_report
from .commands.token_cache import token_cache
from .commands.trading_pair import trading_pair
from .commands.version import version
from .commands.repair import repair
from .commands.repair_hypercore_dust import repair_hypercore_dust
from .commands.retry import retry
from .commands.visualise import visualise
from .commands.init import init
from .commands.webapi import webapi
from .commands.check_position_triggers import check_position_triggers
from .commands.send_log_message import send_log_message
from .commands.lagoon_deploy_vault import lagoon_deploy_vault
from .commands.lagoon_first_deposit import lagoon_first_deposit
from .commands.lagoon_redeem import lagoon_redeem
from .commands.show_valuation import show_valuation
from .commands.blacklist import blacklist
from .commands.prune import prune_state
from .commands.distribute_gas_funds import distribute_gas_funds
from .commands.trade_ui import trade_ui
from .commands.vault_test_trade import vault_test_trade

# Dummy export commands even though they are already registered
# to make the linter happy
__all__ = [
    app, backtest, blacklist, check_accounts, check_dust, claim_hypercore_vault_dust, check_position_triggers,
    check_universe, check_wallet, close_all, close_position, console,
    correct_accounts, correct_history, deploy_guard, distribute_gas_funds, enzyme_asset_list, enzyme_deploy_vault,
    export, hello, init, lagoon_deploy_vault, lagoon_first_deposit, lagoon_hypercore_vault_whitelist_status, lagoon_lighter_test_trade, lagoon_manual_settle, lagoon_reclaim_satellites, lagoon_redeem, lagoon_settle, lighter_move_funds, perform_test_trade, prepare_report, prune_state, rebuild_exchange_account_share_price,
    repair, repair_hypercore_dust, reset, reset_deposits, retry, send_log_message, show_hypercore_rebalance_costs, show_positions,
    show_valuation, start, token_cache, trade_ui, trading_pair, vault_test_trade,
    version, visualise, webapi,
]
