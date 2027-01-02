"""Test Hypercore live tradeability checks."""

import datetime
import time
from decimal import Decimal, InvalidOperation
from unittest.mock import MagicMock

from eth_defi.compat import native_datetime_utc_now
from eth_defi.hyperliquid.api import UserVaultEquity
from eth_defi.hyperliquid.vault import HyperliquidVault, PortfolioHistory, VaultFollower, VaultInfo
import pytest
from requests.exceptions import Timeout

from tradeexecutor.ethereum.vault.hypercore_valuation import (
    HypercoreVaultPricing,
)
from tradeexecutor.ethereum.vault.hypercore_routing import HypercoreVaultRouting
from tradeexecutor.ethereum.vault.hypercore_vault import (
    HLP_VAULT_ADDRESS,
    create_hypercore_vault_pair,
)
from tradeexecutor.state.identifier import AssetIdentifier
from tradeexecutor.state.position import TradingPosition
from tradeexecutor.state.trade import TradeExecution, TradeType
from tradeexecutor.strategy.pandas_trader.position_manager import PositionManager
from tradeexecutor.strategy.redemption import (
    DepositBlockReason,
    DepositCheckStage,
    RedemptionBlockReason,
    RedemptionCheckResult,
    RedemptionCheckStage,
)


def _make_pair() -> object:
    quote = AssetIdentifier(
        chain_id=999,
        address="0x0000000000000000000000000000000000000002",
        token_symbol="USDC",
        decimals=6,
    )
    return create_hypercore_vault_pair(
        quote=quote,
        vault_address=HLP_VAULT_ADDRESS["mainnet"],
    )


def _make_info(
    *,
    max_withdrawable: Decimal = Decimal("100"),
    is_closed: bool | None = False,
    allow_deposits: bool | None = True,
    relationship_type: str = "normal",
    leader_fraction: float | None = 0.10,
    followers: list[VaultFollower] | None = None,
) -> VaultInfo:
    return VaultInfo(
        name="Test vault",
        vault_address=HLP_VAULT_ADDRESS["mainnet"],
        leader="0x0000000000000000000000000000000000000003",
        description="",
        followers=followers or [],
        portfolio={},
        max_distributable=Decimal("0"),
        max_withdrawable=max_withdrawable,
        is_closed=is_closed,
        allow_deposits=allow_deposits,
        relationship_type=relationship_type,
        commission_rate=None,
        leader_fraction=leader_fraction,
        leader_commission=None,
        parent=None,
    )


@pytest.fixture()
def pricing() -> HypercoreVaultPricing:
    return HypercoreVaultPricing(
        value_func=lambda pair: Decimal("100"),
        safe_address_resolver=lambda pair: "0x0000000000000000000000000000000000000004",
        session_factory=lambda pair: MagicMock(),
    )


def test_hypercore_deposit_closed_when_vault_closed(
    pricing: HypercoreVaultPricing,
    monkeypatch: pytest.MonkeyPatch,
):
    pair = _make_pair()
    monkeypatch.setattr(pricing, "_get_vault_info", lambda pair, user=None: _make_info(is_closed=True))

    assert pricing.get_max_deposit(None, pair) == 0
    assert pricing.can_deposit(None, pair) is False
    check = pricing.check_deposit(None, pair, stage=DepositCheckStage.buy_rebalance)
    assert check.reason_code == DepositBlockReason.vault_deposits_closed
    assert check.message == "Vault is permanently closed"


def test_hypercore_deposit_closed_when_leader_disables_deposits(
    pricing: HypercoreVaultPricing,
    monkeypatch: pytest.MonkeyPatch,
):
    pair = _make_pair()
    monkeypatch.setattr(pricing, "_get_vault_info", lambda pair, user=None: _make_info(allow_deposits=False))

    assert pricing.get_max_deposit(None, pair) == 0
    assert pricing.can_deposit(None, pair) is False


def test_hypercore_low_share_is_capacity_policy_not_closure(
    pricing: HypercoreVaultPricing,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A low leader share blocks buys without claiming the vault was closed.

    1. Supply an explicitly open vault with a low observed leader share.
    2. Check the zero policy cap, reason code and source snapshot.
    """
    # 1. Fix the response so changing live vault flags cannot affect the test.
    pair = _make_pair()
    monkeypatch.setattr(pricing, "_get_vault_info", lambda pair, user=None: _make_info(leader_fraction=0.04))

    # 2. Only our temporary capacity policy blocks a new deposit.
    assert pricing.get_max_deposit(None, pair) == 0
    assert pricing.can_deposit(None, pair) is False
    check = pricing.check_deposit(None, pair, stage=DepositCheckStage.buy_rebalance)
    assert check.reason_code == DepositBlockReason.vault_max_deposit_zero
    assert check.message.startswith("Leader share")
    assert check.used_vault_info.leader_fraction == pytest.approx(0.04)
    restored = type(check).from_json(check.to_json())
    assert restored.reason_code == DepositBlockReason.vault_max_deposit_zero
    assert restored.used_vault_info.leader_fraction == pytest.approx(0.04)


def test_hypercore_missing_deposit_flags_are_unknown(
    pricing: HypercoreVaultPricing,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An incomplete API response must not be reported as an open or closed vault.

    1. Supply a vault-details result with absent deposit flags.
    2. Verify live pricing blocks new capital with an unknown reason.
    """
    # 1. The parser now preserves missing source flags as None.
    pair = _make_pair()
    monkeypatch.setattr(pricing, "_get_vault_info", lambda pair, user=None: _make_info(is_closed=None, allow_deposits=None))

    # 2. Unknown is neither a confirmed closure nor executable permission.
    check = pricing.check_deposit(None, pair, stage=DepositCheckStage.buy_rebalance)
    assert check.can_deposit is False
    assert check.reason_code == DepositBlockReason.unknown
    assert check.max_deposit is None


def test_hypercore_execution_preflight_rechecks_live_status(pricing: HypercoreVaultPricing, monkeypatch: pytest.MonkeyPatch) -> None:
    """Block a changed vault before activation or USDC transfer starts.

    1. Construct a live routing model and planned buy without broadcasting.
    2. Check explicit open, low-share policy, actual closure and API failure.
    """
    # 1. Preflight only reads metadata. Supply each API outcome locally so the
    # test covers changes and timeouts without a network call or transaction.
    routing = object.__new__(HypercoreVaultRouting)
    routing.simulate = False
    routing._session = MagicMock()
    trade = MagicMock()
    trade.is_buy.return_value = True
    trade.pair = _make_pair()

    # 2. The low-share block is distinct from source closure and API failure.
    trade.get_planned_reserve.return_value = Decimal(10)
    for relationship in ("parent", "child"):
        monkeypatch.setattr(HyperliquidVault, "fetch_metadata", lambda vault: _make_info(relationship_type=relationship))
        assert routing.check_trade_before_execution(trade) is None
        assert not pricing.check_deposit(None, trade.pair).requires_deposit_limit
    monkeypatch.setattr(HyperliquidVault, "fetch_metadata", lambda vault: _make_info(leader_fraction=0.05))
    assert routing.check_trade_before_execution(trade).startswith("Leader share")
    monkeypatch.setattr(HyperliquidVault, "fetch_metadata", lambda vault: _make_info(allow_deposits=False))
    assert routing.check_trade_before_execution(trade) == "Vault deposits disabled by leader"

    def timeout(_vault: HyperliquidVault) -> None:
        """Reproduce a timed-out metadata request without contacting the API."""
        raise Timeout("vaultDetails unavailable")

    monkeypatch.setattr(HyperliquidVault, "fetch_metadata", timeout)
    assert routing.check_trade_before_execution(trade) == "Hyperliquid vaultDetails unavailable before deposit: Timeout"
    with pytest.raises(Timeout):
        pricing.can_deposit(None, trade.pair)
    check = pricing.check_deposit(None, trade.pair, stage=DepositCheckStage.buy_rebalance)
    assert not check.can_deposit and check.reason_code == DepositBlockReason.unknown

    # A malformed successful response is also unavailable, before funds move.
    monkeypatch.setattr(HyperliquidVault, "fetch_metadata", lambda vault: None)
    assert routing.check_trade_before_execution(trade) == "Hyperliquid vaultDetails unavailable before deposit: AttributeError"
    # A non-numeric balance fails inside the adapter, before VaultInfo exists.
    monkeypatch.setattr(HyperliquidVault, "fetch_metadata", MagicMock(side_effect=InvalidOperation))
    assert pricing.check_deposit(None, trade.pair, stage=DepositCheckStage.buy_rebalance).reason_code == DepositBlockReason.unknown
    assert "unavailable" in routing.check_trade_before_execution(trade)


def test_hypercore_deposit_limit_reuses_fresh_vault_equity(
    pricing: HypercoreVaultPricing,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep 5% of the headroom unused at both sizing and execution.

    1. Replay fixed vaultDetails observations in pricing and routing.
    2. Verify the cap, raw-unit boundary and the funded retry amount.
    3. Check stale evidence, first activation and synthetic quote decimals.
    """
    # 1. Supply fixed public metadata so both paths can run offline.
    pair = _make_pair()
    routing = object.__new__(HypercoreVaultRouting)
    routing.simulate = False
    routing._session = MagicMock()
    trade = MagicMock()
    trade.pair = pair
    trade.is_buy.return_value = True
    now = time.time()
    info = _make_info(leader_fraction=0.055)
    info.portfolio["day"] = PortfolioHistory(
        period="day",
        account_value_history=[(datetime.datetime.fromtimestamp(now), Decimal("10000"))],
        pnl_history=[],
        volume=Decimal(0),
    )
    monkeypatch.setattr(HyperliquidVault, "fetch_metadata", lambda vault: info)

    # 2. Compute the same limit in pricing and preflight, without moving funds.
    check = pricing.check_deposit(None, pair, stage=DepositCheckStage.buy_rebalance)
    assert check.can_deposit and check.requires_deposit_limit and check.max_deposit == 950
    legacy_check = type(check).from_dict({"can_deposit": True, "max_deposit": 950})
    assert legacy_check.can_deposit and not legacy_check.requires_deposit_limit
    trade.get_planned_reserve.return_value = Decimal("950")
    assert routing.check_trade_before_execution(trade) is None
    trade.get_planned_reserve.return_value = Decimal("950.000001")
    assert "exceeds" in routing.check_trade_before_execution(trade)
    assert routing.check_trade_before_execution(trade, funded_deposit_raw=950_000_000) is None
    assert "exceeds" in routing.check_trade_before_execution(trade, funded_deposit_raw=950_000_001)
    info.leader_fraction = 0.05537670982028503
    info.portfolio["day"].account_value_history[-1] = (datetime.datetime.fromtimestamp(now), Decimal("36643.9128"))
    assert pricing.get_max_deposit(None, pair) == Decimal("3743.450030")

    # 3. Preserve eligibility when sizing data is stale, and refuse a buy
    # that cannot cover both activation and the encoder minimum.
    info.portfolio["day"].account_value_history[-1] = (datetime.datetime.fromtimestamp(now - 61), Decimal("10000"))
    check = pricing.check_deposit(None, pair)
    assert check.can_deposit and check.requires_deposit_limit and check.max_deposit is None
    assert "unavailable" in routing.check_trade_before_execution(trade)
    info.portfolio["day"].account_value_history[-1] = (datetime.datetime.fromtimestamp(now), Decimal("10000"))
    trade.get_planned_reserve.return_value = Decimal(6)
    routing.web3 = MagicMock()
    routing.lagoon_vault = MagicMock(safe_address="0x0000000000000000000000000000000000000004")
    monkeypatch.setattr("tradeexecutor.ethereum.vault.hypercore_routing.is_account_activated", lambda web3, safe: False)
    assert "activation" in routing.check_trade_before_execution(trade)
    monkeypatch.setattr("tradeexecutor.ethereum.vault.hypercore_routing.is_account_activated", MagicMock(side_effect=Timeout))
    assert "activation status is unavailable" in routing.check_trade_before_execution(trade)
    for decimals in (6, 18):
        pair.quote.decimals = decimals
        assert pricing.check_vault_trade_minimum(pair, Decimal("4.999999"), is_buy=True).is_refusal
        assert pricing.check_vault_trade_minimum(pair, Decimal("5"), is_buy=True) is None


def test_hypercore_parent_vault_ignores_allow_deposits_flag(
    pricing: HypercoreVaultPricing,
    monkeypatch: pytest.MonkeyPatch,
):
    pair = _make_pair()
    monkeypatch.setattr(
        pricing,
        "_get_vault_info",
        lambda pair, user=None: _make_info(allow_deposits=False, relationship_type="parent"),
    )

    assert pricing.get_max_deposit(None, pair) is None
    assert pricing.can_deposit(None, pair) is True


def test_hypercore_redemption_closed_without_position(
    pricing: HypercoreVaultPricing,
    monkeypatch: pytest.MonkeyPatch,
):
    pair = _make_pair()
    monkeypatch.setattr(pricing, "_get_vault_info", lambda pair, user=None: _make_info())
    monkeypatch.setattr(
        "tradeexecutor.ethereum.vault.hypercore_valuation.fetch_user_vault_equity",
        lambda session, user, vault_address, **kwargs: None,
    )

    assert pricing.get_max_redemption(None, pair) == 0
    assert pricing.can_redeem(None, pair) is False


def test_hypercore_redemption_closed_during_lockup(
    pricing: HypercoreVaultPricing,
    monkeypatch: pytest.MonkeyPatch,
):
    """Check Hypercore lockup diagnostics report a blocked user lockup.

    1. Mock a vault with withdrawable liquidity but a user lockup still in force.
    2. Run both the legacy and structured redemption checks.
    3. Verify the structured result records the user-lockup reason and stage.
    """
    pair = _make_pair()
    monkeypatch.setattr(pricing, "_get_vault_info", lambda pair, user=None: _make_info())
    monkeypatch.setattr(
        "tradeexecutor.ethereum.vault.hypercore_valuation.fetch_user_vault_equity",
        lambda session, user, vault_address, **kwargs: UserVaultEquity(
            vault_address=vault_address,
            equity=Decimal("50"),
            locked_until=native_datetime_utc_now() + datetime.timedelta(hours=1),
        ),
    )

    # 1. Mock a vault with withdrawable liquidity but a user lockup still in force.
    result = pricing.check_redemption(None, pair, stage=RedemptionCheckStage.carry_forward)

    # 2. Run both the legacy and structured redemption checks.
    assert pricing.get_max_redemption(None, pair) == 0
    assert pricing.can_redeem(None, pair) is False
    assert result.can_redeem is False

    # 3. Verify the structured result records the user-lockup reason and stage.
    assert result.reason_code == RedemptionBlockReason.user_lockup_not_expired
    assert result.stage == RedemptionCheckStage.carry_forward
    assert result.user_lockup_expires_at is not None
    assert result.max_redemption == pytest.approx(0.0)


def test_hypercore_redemption_closed_when_vault_has_no_withdrawable_liquidity(
    pricing: HypercoreVaultPricing,
    monkeypatch: pytest.MonkeyPatch,
):
    """Check Hypercore diagnostics report a zero-withdrawable vault block.

    1. Mock a vault whose user lockup is expired but whose max withdrawable value is zero.
    2. Run both the legacy and structured redemption checks.
    3. Verify the structured result records the vault-liquidity block reason.
    """
    pair = _make_pair()
    monkeypatch.setattr(pricing, "_get_vault_info", lambda pair, user=None: _make_info(max_withdrawable=Decimal("0")))
    monkeypatch.setattr(
        "tradeexecutor.ethereum.vault.hypercore_valuation.fetch_user_vault_equity",
        lambda session, user, vault_address, **kwargs: UserVaultEquity(
            vault_address=vault_address,
            equity=Decimal("50"),
            locked_until=native_datetime_utc_now() - datetime.timedelta(hours=1),
        ),
    )

    # 1. Mock a vault whose user lockup is expired but whose max withdrawable value is zero.
    result = pricing.check_redemption(None, pair, stage=RedemptionCheckStage.sell_rebalance)

    # 2. Run both the legacy and structured redemption checks.
    assert pricing.get_max_redemption(None, pair) == 0
    assert pricing.can_redeem(None, pair) is False
    assert result.can_redeem is False

    # 3. Verify the structured result records the vault-liquidity block reason.
    assert result.reason_code == RedemptionBlockReason.vault_max_withdrawable_zero
    assert result.stage == RedemptionCheckStage.sell_rebalance
    assert result.max_withdrawable == pytest.approx(0.0)
    assert result.max_redemption == pytest.approx(0.0)


def test_hypercore_redemption_allowed_when_lockup_expired(
    pricing: HypercoreVaultPricing,
    monkeypatch: pytest.MonkeyPatch,
):
    """Check Hypercore diagnostics report an allowed redemption and round-trip cleanly.

    1. Mock a vault with an expired user lockup and positive withdrawable liquidity.
    2. Run both the legacy and structured redemption checks.
    3. Verify the structured result round-trips through dataclasses-json intact.
    4. Verify that a position worth no more than the limit gives up its slot,
       even though the account's current balance is above the limit.
    """
    pair = _make_pair()
    followers = [
        VaultFollower(
            user=pricing.safe_address_resolver(pair), vault_equity=Decimal("50.0000005"), pnl=Decimal(0),
            all_time_pnl=Decimal(0), days_following=10, vault_entry_time=0,
        )
    ]
    info = _make_info(max_withdrawable=Decimal("40"), followers=followers)
    monkeypatch.setattr(pricing, "_get_vault_info", lambda pair, user=None: info)
    monkeypatch.setattr(
        "tradeexecutor.ethereum.vault.hypercore_valuation.fetch_user_vault_equity",
        lambda session, user, vault_address, **kwargs: UserVaultEquity(
            vault_address=vault_address,
            equity=Decimal("50"),
            locked_until=native_datetime_utc_now() - datetime.timedelta(hours=1),
        ),
    )

    # 1. Mock a vault with an expired user lockup and positive withdrawable liquidity.
    result = pricing.check_redemption(None, pair, stage=RedemptionCheckStage.sell_rebalance)

    # 2. Run both the legacy and structured redemption checks.
    assert pricing.get_max_redemption(None, pair) == Decimal("40")
    assert pricing.can_redeem(None, pair) is True
    assert pricing.is_tradeable(None, pair) is True
    assert result.can_redeem is True
    assert result.reason_code is None
    assert result.max_redemption == pytest.approx(40.0)
    assert result.raw_api_data is not None
    assert result.raw_api_data.vault_info is not None
    assert result.raw_api_data.user_equity is not None

    # 3. Verify the structured result round-trips through dataclasses-json intact.
    restored = RedemptionCheckResult.from_json(result.to_json())
    assert restored.can_redeem is True
    assert restored.stage == RedemptionCheckStage.sell_rebalance
    assert restored.max_redemption == pytest.approx(40.0)
    assert restored.raw_api_data is not None
    assert restored.raw_api_data.user_equity is not None
    assert restored.raw_api_data.vault_info.follower_equity == pytest.approx(50.0)
    # State files written before the field existed must still load.
    old_payload = result.to_dict()
    del old_payload["raw_api_data"]["vault_info"]["follower_equity"]
    assert RedemptionCheckResult.from_dict(old_payload).raw_api_data.vault_info.follower_equity is None

    # 4. Verify that a position worth no more than the limit gives up its slot,
    # even though the account's current balance is above the limit.
    position = _make_position(Decimal(40), 1.0)
    assert _make_position_manager(pricing).can_fully_redeem_hypercore_position(position) is True


def test_hypercore_redemption_defaults_to_open_when_safe_unknown(
    monkeypatch: pytest.MonkeyPatch,
):
    pair = _make_pair()
    pricing = HypercoreVaultPricing(
        value_func=lambda pair: Decimal("100"),
        safe_address_resolver=None,
        session_factory=lambda pair: MagicMock(),
    )

    monkeypatch.setattr(pricing, "_get_vault_info", lambda pair, user=None: _make_info())

    assert pricing.get_max_redemption(None, pair) is None
    assert pricing.can_redeem(None, pair) is True


def _make_position(quantity: Decimal, price: float) -> TradingPosition:
    """Create an open vault position valued at ``quantity * price`` USDC."""
    pair = _make_pair()
    ts = datetime.datetime(2027, 1, 2)
    position = TradingPosition(
        position_id=1,
        pair=pair,
        opened_at=ts,
        last_pricing_at=ts,
        last_token_price=price,
        last_reserve_price=1.0,
        reserve_currency=pair.quote,
    )
    trade = TradeExecution(
        trade_id=1,
        position_id=1,
        trade_type=TradeType.rebalance,
        pair=pair,
        opened_at=ts,
        planned_quantity=quantity,
        planned_price=1.0,
        planned_reserve=quantity,
        reserve_currency=pair.quote,
    )
    trade.started_at = ts
    trade.mark_broadcasted(ts)
    trade.mark_success(
        executed_at=ts,
        executed_price=1.0,
        executed_quantity=quantity,
        executed_reserve=quantity,
        lp_fees=0.0,
        native_token_price=0.0,
    )
    position.trades[1] = trade
    return position


def _make_position_manager(pricing: HypercoreVaultPricing) -> PositionManager:
    """Create a manager for slot checks, which need no universe or state."""
    manager = PositionManager.__new__(PositionManager)
    manager.pricing_model = pricing
    manager.timestamp = datetime.datetime(2027, 1, 2)
    manager.recorder = None
    return manager


@pytest.mark.parametrize(
    ("quantity", "price", "user_equity", "follower_equity", "max_withdrawable", "locked", "releases_slot"),
    [
        # Recorded valuations and limits. The last decimal of the follower
        # balance is made up, because the recorder did not store it.
        pytest.param("14841.458708", 1.0, "14834.020432", "14834.0204325", "14834.020432", False, True, id="value_fell"),
        pytest.param("5624.203657", 1.0, "5593.773564", "5594.3980235", "5594.398023", False, True, id="value_fell_between_all_reads"),
        # This pair gives the recorded 15986.388238000001. Most other pairs
        # with the same product do not reproduce the fault.
        pytest.param("14002", 1.1417217710327097, "15986.388238", "15986.3882385", "15986.388238", False, True, id="rounding_only"),
        # As a float this balance is 10001, which is above the limit.
        pytest.param("10001", 1.0, "10000.999999", "10000.9999999999999", "10000.999999", False, True, id="balance_rounded_before_float"),
        pytest.param("8.01", 1.0, "8", "8", "8", False, True, id="too_small_to_close"),
        pytest.param("10000", 1.0, "10000", "10000", "7000", False, False, id="real_limit"),
        pytest.param("10000", 1.0, "10000", "10000", "9999.999999", False, False, id="real_limit_by_one_unit"),
        pytest.param("10000", 1.0, "9990", None, "9990", False, False, id="safe_not_listed"),
        pytest.param("10000", 1.0, "9990", "0", "9990", False, False, id="safe_listed_without_balance"),
        pytest.param("10000", 1.0, "9990", "9990", "9990", True, False, id="value_fell_during_lockup"),
    ],
)
def test_hypercore_price_move_does_not_reserve_slot(
    pricing: HypercoreVaultPricing,
    monkeypatch: pytest.MonkeyPatch,
    quantity: str,
    price: float,
    user_equity: str,
    follower_equity: str | None,
    max_withdrawable: str,
    locked: bool,
    releases_slot: bool,
) -> None:
    """Tell a fall in vault value from a real withdrawal limit.

    Hyper-AI reserves a slot for each holding that it cannot sell in full. On
    2 January 2027 four holdings had lost a little value since the cycle's
    valuation. They looked capped, filled every slot and forced out the
    top-ranked vault. Real limits and lock-ups must still keep their slot.

    1. Value a real position, then supply later replies from the venue.
    2. Confirm the valuation-based plan sees a limit in every unlocked case.
    3. Check whether the holding gives up its slot.
    """
    # 1. Value a real position, then supply later replies from the venue.
    # Only the two API reads are replaced, as live balances cannot be fixed.
    safe_address = "0xABcdEFABcdEFabcdEfAbCdefabcdeFABcDEFabCD"
    pricing.safe_address_resolver = lambda pair: safe_address
    balances = {"0x0000000000000000000000000000000000000005": "123"}
    if follower_equity is not None:
        balances[safe_address.lower()] = follower_equity
    followers = [
        VaultFollower(
            user=user, vault_equity=Decimal(equity), pnl=Decimal(0),
            all_time_pnl=Decimal(0), days_following=10, vault_entry_time=0,
        )
        for user, equity in balances.items()
    ]
    info = _make_info(max_withdrawable=Decimal(max_withdrawable), followers=followers)
    monkeypatch.setattr(pricing, "_get_vault_info", lambda pair, user=None: info)
    lockup_change = datetime.timedelta(hours=1 if locked else -1)
    monkeypatch.setattr(
        "tradeexecutor.ethereum.vault.hypercore_valuation.fetch_user_vault_equity",
        lambda session, user, vault_address, **kwargs: UserVaultEquity(
            vault_address=vault_address,
            equity=Decimal(user_equity),
            locked_until=native_datetime_utc_now() + lockup_change,
        ),
    )
    position = _make_position(Decimal(quantity), price)
    manager = _make_position_manager(pricing)

    # 2. Confirm the valuation-based plan sees a limit in every unlocked case.
    result = pricing.check_redemption(None, position.pair, position=position)
    assert result.can_redeem is not locked
    recorded_equity = result.raw_api_data.vault_info.follower_equity
    if follower_equity is None:
        assert recorded_equity is None
    else:
        # Rounding down removes less than one unit; allow for float error too.
        assert recorded_equity == pytest.approx(float(follower_equity), abs=2e-6)
    if not locked:
        plan = manager.prepare_hypercore_position_reduction(
            position, -float(position.get_value()), result.max_redemption,
        )
        assert plan.redemption_cap_bound is True
        assert plan.treat_as_full_close is False

    # 3. Check whether the holding gives up its slot.
    assert manager.can_fully_redeem_hypercore_position(position) is releases_slot


def test_hypercore_slot_check_without_venue_reply() -> None:
    """Keep the slot answer of simulations, which have no venue reply.

    Backtests must not change when live checks learn to compare balances.

    1. Check a position with simulated pricing, which reports no limit.
    2. Verify that it is fully redeemable and that no balance was invented.
    """
    # 1. Check a position with simulated pricing, which reports no limit.
    pricing = HypercoreVaultPricing(value_func=None, simulate=True)
    position = _make_position(Decimal(10_000), 1.0)
    result = pricing.check_redemption(None, position.pair, position=position)

    # 2. Verify that it is fully redeemable and that no balance was invented.
    assert result.max_redemption is None
    assert result.raw_api_data is None
    assert _make_position_manager(pricing).can_fully_redeem_hypercore_position(position) is True
