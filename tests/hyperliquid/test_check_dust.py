"""Test the read-only dust report."""

import datetime
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from eth_defi.hyperliquid.api import UserVaultEquity
from eth_defi.lighter.api import LighterAccounts
from tradingstrategy.chain import ChainId
from typer.testing import CliRunner

from tradeexecutor.cli import main
from tradeexecutor.cli.commands import check_dust
from tradeexecutor.ethereum.vault import hypercore_dust_claim
from tradeexecutor.ethereum.vault.hypercore_vault import create_hypercore_vault_pair
from tradeexecutor.exchange_account.lighter import create_lighter_exchange_account_pair
from tradeexecutor.exchange_account.state import open_exchange_account_position
from tradeexecutor.state.identifier import AssetIdentifier, TradingPairIdentifier, TradingPairKind
from tradeexecutor.state.lighter import LighterIdleCollateral
from tradeexecutor.state.position import TradingPosition
from tradeexecutor.state.state import State
from tradeexecutor.state.store import JSONFileStore
from tradeexecutor.state.trade import TradeType
from tradeexecutor.strategy.sync_model import OnChainBalance

SAFE_ADDRESS = "0xB136581dFB3efA76Ae71293C1A70942f0726E8fD"
OPEN_VAULT = "0x07fd993f0fa3a185f7207adccd29f7a87404689d"
CLOSED_VAULT = "0xabcdefabcdefabcdefabcdefabcdefabcdefabcd"
LARGE_VAULT = "0x1111111111111111111111111111111111111111"
NOW = datetime.datetime(2027, 1, 1)


def _trade(state: State, pair: TradingPairIdentifier, quantity: Decimal, closing: bool = False) -> TradingPosition:
    """Execute a trade at the price of 1 USD."""
    reserve = state.portfolio.get_default_reserve_position().asset
    position, trade, _ = state.create_trade(NOW, pair, quantity, None, 1.0, TradeType.rebalance, reserve, 1.0, closing=closing)
    state.start_execution(NOW, trade)
    state.mark_broadcasted(NOW, trade)
    state.mark_trade_success(NOW, trade, 1.0, trade.planned_quantity, trade.planned_reserve, 0.0, 1.0)
    return position


def _create_state(reserve: AssetIdentifier) -> State:
    """Create a fund with 1,000 USD in its reserve."""
    state = State()
    state.portfolio.initialise_reserves(reserve, reserve_token_price=1.0)
    state.portfolio.get_default_reserve_position().quantity = Decimal(1000)
    return state


def _create_sync_model(balances: dict[AssetIdentifier, Decimal]) -> SimpleNamespace:
    """Create a Safe that holds the given tokens, and no unlisted ones."""
    return SimpleNamespace(
        get_token_storage_address=lambda: SAFE_ADDRESS,
        fetch_onchain_balances=lambda assets, **kwargs: [OnChainBalance(1, NOW, asset, balances[asset]) for asset in assets if asset in balances],
    )


def test_check_dust(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Report the dust of a HyperCore fund from the command line.

    1. Create a fund with an open HyperCore vault, a closed one and a closed token position, and save its state.
    2. Put 0.000002 of the token in the Safe, 0.49 USDC on spot and leftovers of 6.50 and 9 USDC in two vaults.
    3. Run the command without a private key.
    4. Check that each leftover is listed, the open vault is not counted and the total is their sum.
    5. Check that no signer was created and the state file did not change.
    """
    # 1. Create a fund with an open HyperCore vault, a closed one and a closed token position, and save its state.
    usdc = AssetIdentifier(ChainId.hyperliquid.value, "0x" + "22" * 20, "USDC", 6)
    token = AssetIdentifier(ChainId.hyperliquid.value, "0x" + "33" * 20, "vTOKEN", 18)
    state = _create_state(usdc)
    for pair in (
        create_hypercore_vault_pair(quote=usdc, vault_address=CLOSED_VAULT),
        TradingPairIdentifier(token, usdc, token.address, "0x" + "01" * 20, internal_id=7, fee=0, kind=TradingPairKind.vault),
    ):
        _trade(state, pair, Decimal(50))
        assert _trade(state, pair, Decimal(-50), closing=True).is_closed()
    _trade(state, create_hypercore_vault_pair(quote=usdc, vault_address=OPEN_VAULT), Decimal(100))
    state_file = tmp_path / "test-fund.json"
    JSONFileStore(state_file).sync(state)
    saved_state = state_file.read_bytes()

    # 2. Put 0.000002 of the token in the Safe, 0.49 USDC on spot and leftovers of 6.50 and 9 USDC in two vaults.
    reserve = state.portfolio.get_default_reserve_position().quantity
    sync_model = _create_sync_model({usdc: reserve, token: Decimal("0.000002")})
    create_sync_model = MagicMock(return_value=sync_model)
    # Live balances change, so replace the chain and venue reads and keep the state and the comparison real
    monkeypatch.setattr(check_dust, "create_web3_config", MagicMock())
    monkeypatch.setattr(check_dust, "read_strategy_module", MagicMock())
    monkeypatch.setattr(check_dust, "configure_default_chain", MagicMock())
    monkeypatch.setattr(check_dust, "configure_account_check", MagicMock())
    monkeypatch.setattr(check_dust, "create_sync_model", create_sync_model)
    spot = SimpleNamespace(balances=[SimpleNamespace(coin="USDC", total=Decimal("0.49"), hold=Decimal(0))])
    perp = SimpleNamespace(withdrawable=Decimal(0), asset_positions=[])
    equities = [UserVaultEquity(OPEN_VAULT, Decimal(101), NOW), UserVaultEquity(CLOSED_VAULT, Decimal("6.50"), NOW), UserVaultEquity(LARGE_VAULT, Decimal(9), NOW)]
    monkeypatch.setattr(hypercore_dust_claim, "fetch_spot_clearinghouse_state", lambda session, user: spot)
    monkeypatch.setattr(hypercore_dust_claim, "fetch_perp_clearinghouse_state", lambda session, user: perp)
    monkeypatch.setattr(hypercore_dust_claim, "fetch_user_vault_equities", lambda session, user: equities)

    # 3. Run the command without a private key.
    result = CliRunner().invoke(main.app, ["check-dust"], env={
        "EXECUTOR_ID": "test-fund",
        "STRATEGY_FILE": str(Path(__file__)),
        "STATE_FILE": str(state_file),
        "ASSET_MANAGEMENT_MODE": "lagoon",
        "JSON_RPC_HYPERLIQUID": "http://localhost:1",
        "LOG_LEVEL": "disabled",
    })
    assert result.exit_code == 0, result.output

    # 4. Check that each leftover is listed, the open vault is not counted and the total is their sum.
    lines = [[cell.strip() for cell in line.split("│")[2:-1]] for line in result.output.splitlines() if "test-fund" in line]
    assert lines == [
        [f"Safe {SAFE_ADDRESS} HyperEVM", "vTOKEN", "0.000002", "0.000002", ""],
        [f"Safe {SAFE_ADDRESS} HyperCore", "Spot USDC", "0.49", "0.490000", ""],
        [f"Safe {SAFE_ADDRESS} HyperCore", "Perp withdrawable USDC", "0", "0.000000", ""],
        [f"Safe {SAFE_ADDRESS} HyperCore", "Vaults without a position (2)", "15.50", "15.500000", "1 over 8 USDC"],
        ["Total", "", "", "15.990002", ""],
    ]

    # 5. Check that no signer was created and the state file did not change.
    assert create_sync_model.call_args.args[2] is None
    assert state_file.read_bytes() == saved_state


def test_check_dust_lighter_and_closed_bridge(monkeypatch: pytest.MonkeyPatch) -> None:
    """Report Lighter collateral and a bridge that closed overdrawn.

    1. Create a fund with one open Lighter account, recorded idle collateral in a second, and a bridge closed 0.20 USDC overdrawn.
    2. Check that the bridge row is the 0.49 USDC in the Safe and a reserve shortfall is listed below the state.
    3. Check that Lighter dust is all collateral of an unknown account and only the excess of the idle one.
    4. Check that the total leaves out the shortfall.
    5. Check that an invalid idle collateral record stops the report instead of giving a wrong amount.
    """
    # 1. Create a fund with one open Lighter account, recorded idle collateral in a second, and a bridge closed 0.20 USDC overdrawn.
    usdc = AssetIdentifier(ChainId.ethereum.value, "0x" + "22" * 20, "USDC", 6)
    bridged = AssetIdentifier(ChainId.hyperliquid.value, "0x" + "33" * 20, "USDC", 6)
    state = _create_state(usdc)
    bridge = TradingPairIdentifier(bridged, usdc, "0x" + "20" * 20, "0x" + "01" * 20, internal_id=1, fee=0, kind=TradingPairKind.cctp_bridge, other_data={"bridge_protocol": "cctp"})
    _trade(state, bridge, Decimal(100))
    bridge_position = _trade(state, bridge, Decimal(-100), closing=True)
    assert bridge_position.is_closed()
    bridge_position.bridge_capital_allocated = Decimal("0.2")
    open_exchange_account_position(state, NOW, create_lighter_exchange_account_pair(usdc, 10), usdc)
    idle = LighterIdleCollateral(1, SAFE_ADDRESS, 11, Decimal(5), NOW)
    state.portfolio.lighter_idle_collateral[idle.get_identifier()] = idle
    reserve = state.portfolio.get_default_reserve_position().quantity
    sync_model = _create_sync_model({usdc: reserve - 1, bridged: Decimal("0.49")})

    # 2. Check that the bridge row is the 0.49 USDC in the Safe and a reserve shortfall is listed below the state.
    token_rows = check_dust.find_token_dust(state, sync_model)
    assert [(row.location, row.amount, row.usd_value) for row in token_rows] == [
        ("Ethereum", Decimal(-1), pytest.approx(-1)),
        ("HyperEVM", Decimal("0.49"), pytest.approx(0.49)),
    ]

    # 3. Check that Lighter dust is all collateral of an unknown account and only the excess of the idle one.
    equities = {index: SimpleNamespace(collateral=Decimal(collateral)) for index, collateral in ((10, "100"), (11, "5.25"), (12, "2"))}
    monkeypatch.setattr(check_dust, "fetch_lighter_accounts", lambda session, address: LighterAccounts(10, (11, 12)))
    monkeypatch.setattr(check_dust, "fetch_lighter_accounts_equity", lambda session, address: equities)
    lighter_rows = check_dust.find_lighter_dust(state, sync_model, SAFE_ADDRESS)
    assert [row.amount for row in lighter_rows] == [0, Decimal("0.25"), 2]

    # 4. Check that the total leaves out the shortfall.
    report = check_dust.format_dust_report("test-fund", SAFE_ADDRESS, token_rows + lighter_rows)
    assert "below state, not in total" in report
    assert "2.740000" in report

    # 5. Check that an invalid idle collateral record stops the report instead of giving a wrong amount.
    idle.valid = False
    with pytest.raises(RuntimeError, match="not valid"):
        check_dust.find_lighter_dust(state, sync_model, SAFE_ADDRESS)
