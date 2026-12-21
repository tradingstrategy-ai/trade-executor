"""Test correct interest accounting for aUSDC position.

- Does Ethereum mainnet fork

- Archive node needed
"""
import logging
import os.path
import secrets
from pathlib import Path
from unittest import mock

import flaky
import pytest
from pytest import FixtureRequest

from eth_defi.provider.anvil import AnvilLaunch, launch_anvil

from tradeexecutor.cli.main import app  # cli.main import registers all @app.command()s
from tradeexecutor.utils.hex import hexbytes_to_hex_str


pytestmark = [
    pytest.mark.skipif(not os.environ.get("JSON_RPC_ETHEREUM") or not os.environ.get("TRADING_STRATEGY_API_KEY"), reason="Set JSON_RPC_ETHEREUM and TRADING_STRATEGY_API_KEY environment variables to run this test"),
    pytest.mark.warm_rpc_test_group,
    pytest.mark.xdist_group("fork:ethereum:20438662:isolated"),
]


@pytest.fixture()
def anvil(request: FixtureRequest) -> AnvilLaunch:
    """Do Ethereum mainnet fork from the damaged situation."""

    mainnet_rpc = os.environ["JSON_RPC_ETHEREUM"]

    anvil = launch_anvil(
        mainnet_rpc,
        fork_block_number=20438662,  # The timestamp on when the broken position was created
    )

    try:
        yield anvil
    finally:
        #anvil.close(log_level=logging.INFO)
        anvil.close()


@pytest.fixture()
def state_file() -> Path:
    """A sample of a state file where we should have an open spot position for WBTC.

    - This position was not opened due to Alchemy JSON-RPC error
    """
    p = Path(os.path.join(os.path.dirname(__file__), "ausdc-wrong-interest.json"))
    assert p.exists(), f"{p} missing"
    return p


@pytest.fixture()
def strategy_file() -> Path:
    """The strategy module where the broken accounting happened."""
    p = Path(os.path.join(os.path.dirname(__file__), "..", "..", "strategies", "test_only", "enzyme-ethereum-btc-eth-stoch-rsi.py"))
    assert p.exists(), f"{p.resolve()} missing"
    return p


@pytest.fixture()
def environment(
    anvil: AnvilLaunch,
    state_file: Path,
    strategy_file: Path,
    persistent_test_client,
    ) -> dict:
    """Passed to init and start commands as environment variables"""
    # Set up the configuration for the live trader
    environment = {
        "STRATEGY_FILE": strategy_file.as_posix(),
        "PRIVATE_KEY": hexbytes_to_hex_str(secrets.token_bytes(32)),
        "JSON_RPC_ANVIL": anvil.json_rpc_url,
        "STATE_FILE": state_file.as_posix(),
        "ASSET_MANAGEMENT_MODE": "enzyme",
        "UNIT_TESTING": "true",
        "UNIT_TEST_FORCE_ANVIL": "true",  # check-wallet command legacy hack
        "LOG_LEVEL": "disabled",
        # "LOG_LEVEL": "info",
        # "CONFIRMATION_BLOCK_COUNT": "0",  # Needed for test backend, Anvil
        "TRADING_STRATEGY_API_KEY": os.environ["TRADING_STRATEGY_API_KEY"],
        "VAULT_ADDRESS": "0x773C9f40a7aeCcB307dFFFD237Fc55e649bf375a",
        "VAULT_ADAPTER_ADDRESS": "0xf2be1e782a8512BEC56515c8b879a2BF0dC030A2",
        "VAULT_PAYMENT_FORWARDER_ADDRESS": "0x7424DaceaC1F64c266B85f9C43A0e0851EdB3234",
        "VAULT_DEPLOYMENT_BLOCK_NUMBER": "20362579",
        "SKIP_SAVE": "true",
        "CACHE_PATH": str(persistent_test_client.transport.cache_path),  # Use unit test cache
        "RAISE_ON_UNCLEAN": "true",
    }
    return environment


# Anvil is fucked up eth_defi.provider.fallback:fallback.py:317 Encountered JSON-RPC retryable error HTTPConnectionPool(host='localhost', port=29391): Max retries exceeded with url: / (Caused by NewConnectionError('<urllib3.connection.HTTPConnection object at 0x7f69bc270810>: Failed to establish a new connection: [Errno 111] Connection refused'))
@flaky.flaky
def test_correct_interest_not_accrued(
    environment: dict,
    fork_accounting_clock: None,
):
    """Fix missing aUSDC interest.

    - We have open aUSDC position, but the amount is incorrect
    """

    # TODO: How to cache data download between separate commands
    # to speed up the test a bit

    # Accounting is detect to be incorrect
    with mock.patch.dict('os.environ', environment, clear=True):
        app(["check-accounts"], standalone_mode=False)

    # Fix issued
    with mock.patch.dict('os.environ', environment, clear=True):
        app(["correct-accounts"], standalone_mode=False)
