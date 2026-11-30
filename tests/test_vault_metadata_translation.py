"""Test vault metadata translation into trade-executor pair identifiers."""

from decimal import Decimal

import numpy as np
import pytest
from tradingstrategy.chain import ChainId
from tradingstrategy.exchange import ExchangeType
from tradingstrategy.pair import DEXPair
from tradingstrategy.vault import VaultMetadata

from tradeexecutor.strategy.dex_data_translation import translate_token, translate_trading_pair


def _make_vault_dex_pair(metadata: VaultMetadata | None = None) -> DEXPair:
    """Build a vault DEX pair for translation."""
    return DEXPair(
        pair_id=1,
        chain_id=ChainId.ethereum,
        exchange_id=1,
        address="0x0000000000000000000000000000000000000001",
        token0_address="0x0000000000000000000000000000000000000001",
        token0_symbol="vUSDC",
        token0_decimals=18,
        token1_address="0x0000000000000000000000000000000000000002",
        token1_symbol="USDC",
        token1_decimals=6,
        base_token_symbol="vUSDC",
        quote_token_symbol="USDC",
        dex_type=ExchangeType.erc_4626_vault,
        exchange_slug="morpho",
        exchange_name="morpho",
        fee=0,
        other_data={"token_metadata": metadata},
    )


def test_translate_trading_pair_preserves_vault_display_flags() -> None:
    """Preserve display flags when translation copies metadata to attach execution rules.

    1. Build immutable vault metadata with display flags using its public constructor.
    2. Translate a DEX pair carrying the metadata.
    3. Assert the translated pair exposes the flags to trade-ui.
    """

    # 1. Build immutable vault metadata with display flags using its public constructor.
    display_flags = [
        {"severity": "yellow", "type": "not_whitelisted", "source": "morpho"},
    ]
    metadata = VaultMetadata(
        vault_name="Morpho USDC",
        protocol_name="Morpho",
        protocol_slug="morpho",
        features=[],
        vault_display_flags=display_flags,
    )

    # 2. Translate a DEX pair carrying the metadata.
    pair = translate_trading_pair(_make_vault_dex_pair(metadata))

    # 3. The translated pair exposes the flags to trade-ui.
    assert pair.other_data["vault_display_flags"] == display_flags


def test_translate_trading_pair_preserves_vault_lockup_days() -> None:
    """Vault lockup days are reduced from metadata into pair other data.

    Steps:
    1. Build a vault metadata object with a lockup duration.
    2. Translate a DEX pair carrying the metadata.
    3. Assert the translated pair exposes the lockup days to trade-ui.
    """

    # 1. Build a vault metadata object with a lockup duration.
    metadata = VaultMetadata(
        vault_name="Plutus plHEDGE",
        protocol_name="PlutusDAO",
        protocol_slug="plutus",
        features=[],
        lockup_days=30.0,
    )

    # 2. Translate a DEX pair carrying the metadata.
    pair = translate_trading_pair(_make_vault_dex_pair(metadata))

    # 3. The translated pair exposes the lockup days to trade-ui.
    assert pair.other_data["vault_lockup_days"] == 30.0


def test_translate_trading_pair_preserves_integral_decimal_counts() -> None:
    """Translate integral floats without changing the raw token units.

    1. Build a vault pair with decimal counts represented by floats.
    2. Translate the pair and verify both tokens retain their raw units.
    3. Translate its quote token as a reserve asset and verify the same units.
    """

    # 1. Build a vault pair with decimal counts represented by floats.
    dex_pair = _make_vault_dex_pair()
    dex_pair.token0_decimals = np.float32(18.0)
    dex_pair.token1_decimals = 6.0

    # 2. Translate the pair and verify both tokens retain their raw units.
    pair = translate_trading_pair(dex_pair)
    assert type(pair.base.decimals) is int
    assert pair.base.decimals == 18
    assert pair.base.convert_to_raw_amount(Decimal(1)) == 10**18
    assert type(pair.quote.decimals) is int
    assert pair.quote.decimals == 6
    assert pair.quote.convert_to_raw_amount(Decimal(1)) == 1_000_000

    # 3. Translate its quote token as a reserve asset and verify the same units.
    quote_token = dex_pair.get_quote_token()
    assert type(quote_token.decimals) is float
    reserve = translate_token(quote_token)
    assert type(reserve.decimals) is int
    assert reserve.convert_to_raw_amount(Decimal(1)) == 1_000_000


def test_translate_trading_pair_rejects_fractional_decimals() -> None:
    """Reject fractional decimal counts that would corrupt raw token amounts.

    1. Build a vault pair with a fractional quote token decimal count.
    2. Verify translation rejects the data.
    """

    # 1. Build a vault pair with a fractional quote token decimal count.
    dex_pair = _make_vault_dex_pair()
    dex_pair.token1_decimals = 6.5

    # 2. Verify translation rejects the data.
    with pytest.raises(AssertionError, match="Bad decimals"):
        translate_trading_pair(dex_pair)
