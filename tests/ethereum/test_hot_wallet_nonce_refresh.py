"""Hot wallet nonce refresh tests.

The executor keeps the hot wallet nonce in an in-memory counter that is read
from the chain only once at startup. If the same private key is used outside the
executor process, for example a manual Safe multisig transaction or an operator
running a CLI command, the counter falls behind the chain and every transaction
the executor signs afterwards is permanently rejected with ``nonce too low``.

:py:func:`~tradeexecutor.ethereum.nonce.refresh_hot_wallet_nonces` is called at
the start of every scheduled live task to correct this before anything is signed.

Within the process, :py:class:`~tradeexecutor.ethereum.web3config.Web3Config`
keeps one wallet per chain, so no two components count nonces separately.
"""

import datetime
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from eth_defi.hotwallet import HotWallet
from eth_defi.provider.anvil import AnvilLaunch, launch_anvil
from eth_defi.provider.multi_provider import create_multi_provider_web3
from eth_defi.trace import assert_transaction_success_with_explanation
from tradingstrategy.chain import ChainId
from web3 import Web3

from tradeexecutor.cli.bootstrap import create_execution_and_sync_model
from tradeexecutor.cli.loop import ExecutionLoop
from tradeexecutor.cli.vault_trade.runner import VaultTestBatchRunner
from tradeexecutor.ethereum.nonce import refresh_hot_wallet_nonces
from tradeexecutor.ethereum.web3config import Web3Config
from tradeexecutor.strategy.default_routing_options import TradeRouting
from tradeexecutor.strategy.execution_model import AssetManagementMode

ZERO_ADDRESS = "0x0000000000000000000000000000000000000000"


@pytest.fixture()
def anvil() -> AnvilLaunch:
    """Local test chain."""
    anvil = launch_anvil()
    try:
        yield anvil
    finally:
        anvil.close()


@pytest.fixture()
def web3(anvil: AnvilLaunch) -> Web3:
    """Web3 connection to the local test chain."""
    return create_multi_provider_web3(anvil.json_rpc_url)


@pytest.fixture()
def hot_wallet(web3: Web3) -> HotWallet:
    """Funded hot wallet with an unsynced nonce counter."""
    return HotWallet.create_for_testing(web3)


@pytest.fixture()
def web3config(web3: Web3) -> Web3Config:
    """Web3Config holding the single test chain connection."""
    config = Web3Config()
    config.connections[ChainId.anvil] = web3
    config.set_default_chain(ChainId.anvil)
    return config


def _broadcast_outside_the_counter(web3: Web3, hot_wallet: HotWallet):
    """Spend a nonce without touching the hot wallet's in-memory counter.

    Simulates the private key being used by another process, a manual Safe
    transaction or a CLI command while the executor is running.
    """
    tx = {
        "from": hot_wallet.address,
        "to": ZERO_ADDRESS,
        "value": 1,
        "gas": 100_000,
        "gasPrice": web3.eth.gas_price,
        "chainId": web3.eth.chain_id,
        # Read straight from the chain, bypassing HotWallet.allocate_nonce()
        "nonce": web3.eth.get_transaction_count(hot_wallet.address),
    }
    signed = hot_wallet.account.sign_transaction(tx)
    tx_hash = web3.eth.send_raw_transaction(signed.raw_transaction)
    assert_transaction_success_with_explanation(web3, tx_hash)


def test_refresh_hot_wallet_nonces_adopts_external_nonce(
    web3: Web3,
    web3config: Web3Config,
    hot_wallet: HotWallet,
):
    """Refreshing adopts a nonce burned outside the trade executor.

    This is the failure that took the hyper-ai executor down: a manual Safe
    settlement spent the next nonce, the executor kept its stale counter and
    every NAV update it signed afterwards was rejected as ``nonce too low``.

    1. Initialise the counter from the chain through the refresh helper.
    2. Spend a nonce outside the counter, as an external process would.
    3. Refresh again and confirm the counter adopted the on-chain nonce.
    """

    # 1. Initialise the counter from the chain through the refresh helper.
    # create_for_testing() has already synced it, so clear it first to cover
    # the unsynced startup path as well.
    hot_wallet.current_nonce = None
    result = refresh_hot_wallet_nonces(web3config, {ChainId.anvil: hot_wallet}, context="unit_test")
    assert result == {ChainId.anvil: 0}
    assert hot_wallet.current_nonce == 0

    # 2. Spend a nonce outside the counter, as an external process would
    _broadcast_outside_the_counter(web3, hot_wallet)
    assert hot_wallet.current_nonce == 0, "External use must not touch the in-memory counter"
    assert web3.eth.get_transaction_count(hot_wallet.address) == 1

    # 3. Refresh again and confirm the counter adopted the on-chain nonce
    result = refresh_hot_wallet_nonces(web3config, {ChainId.anvil: hot_wallet}, context="unit_test")
    assert result == {ChainId.anvil: 1}
    assert hot_wallet.current_nonce == 1


def test_refresh_hot_wallet_nonces_never_rewinds_counter(
    web3: Web3,
    web3config: Web3Config,
    hot_wallet: HotWallet,
):
    """Refreshing does not rewind a counter that is ahead of the chain.

    A local counter ahead of the chain is the normal state while our own
    transaction is broadcast but not yet mined. Rewinding it would hand the same
    nonce out twice and cause a collision, so the counter must be left alone.

    1. Initialise the counter from the chain.
    2. Allocate a nonce locally without broadcasting anything.
    3. Refresh and confirm the counter was not lowered back to the chain value.
    """

    # 1. Initialise the counter from the chain
    refresh_hot_wallet_nonces(web3config, {ChainId.anvil: hot_wallet}, context="unit_test")
    assert hot_wallet.current_nonce == 0

    # 2. Allocate a nonce locally without broadcasting anything
    allocated = hot_wallet.allocate_nonce()
    assert allocated == 0
    assert hot_wallet.current_nonce == 1
    assert web3.eth.get_transaction_count(hot_wallet.address) == 0

    # 3. Refresh and confirm the counter was not lowered back to the chain value
    result = refresh_hot_wallet_nonces(web3config, {ChainId.anvil: hot_wallet}, context="unit_test")
    assert result == {ChainId.anvil: 1}
    assert hot_wallet.current_nonce == 1


def test_one_wallet_per_chain(web3: Web3, hot_wallet: HotWallet):
    """Each chain has one wallet object, and the task-start refresh covers all.

    Two wallet objects for one chain count nonces separately and sign two
    transactions with the same nonce, which stops the live loop.

    1. Refuse to supply a wallet before the primary one is registered.
    2. Check the primary chain returns the registered object.
    3. Check a satellite chain keeps one object with its own counter.
    4. Spend a satellite nonce outside the executor and refresh.
    5. Check only the satellite counter moved, and no counter is lowered.
    """
    satellite_anvil = launch_anvil()
    try:
        satellite_web3 = create_multi_provider_web3(satellite_anvil.json_rpc_url)
        satellite_web3.provider.make_request("anvil_setBalance", [hot_wallet.address, hex(10**18)])
        web3config = Web3Config(connections={ChainId.arbitrum: web3, ChainId.hyperliquid: satellite_web3})

        # 1. Refuse to supply a wallet before the primary one is registered.
        with pytest.raises(RuntimeError, match="no hot wallet registered"):
            web3config.get_hot_wallet(ChainId.hyperliquid)

        # 2. Check the primary chain returns the registered object.
        web3config.set_hot_wallet(ChainId.arbitrum, hot_wallet)
        assert web3config.get_hot_wallet(ChainId.arbitrum) is hot_wallet

        # 3. Check a satellite chain keeps one object with its own counter.
        # HyperCore vault pairs use a synthetic chain, signed for on HyperEVM.
        satellite_wallet = web3config.get_hot_wallet(ChainId.hyperliquid)
        assert satellite_wallet is not hot_wallet
        assert satellite_wallet.address == hot_wallet.address
        assert web3config.get_hot_wallet(ChainId.hypercore) is satellite_wallet

        # 4. Spend a satellite nonce outside the executor and refresh.
        hot_wallet.allocate_nonce()
        _broadcast_outside_the_counter(satellite_web3, satellite_wallet)
        loop = SimpleNamespace(execution_model=SimpleNamespace(web3config=web3config))
        ExecutionLoop.refresh_nonces(loop, "unit_test")

        # 5. Check only the satellite counter moved, and no counter is lowered.
        assert satellite_wallet.current_nonce == 1
        assert hot_wallet.current_nonce == 1
        assert web3.eth.get_transaction_count(hot_wallet.address) == 0
    finally:
        satellite_anvil.close()


def test_bootstrap_registers_primary_wallet(web3config: Web3Config, hot_wallet: HotWallet):
    """Bootstrap registers the wallet that signs primary-chain trades.

    CCTP receives look the wallet up by the primary chain id. Registering
    another object, or the right one under another chain, would silently
    restore the duplicate nonce counter.

    1. Bootstrap with no on-chain routing, which has no transaction builder.
    2. Check the registry holds the sync model's wallet for the default chain.
    """
    # 1. Bootstrap with no on-chain routing, which has no transaction builder.
    _, sync_model, _, _ = create_execution_and_sync_model(
        asset_management_mode=AssetManagementMode.hot_wallet,
        private_key=hot_wallet.private_key.hex(),
        web3config=web3config,
        confirmation_timeout=datetime.timedelta(seconds=60),
        confirmation_block_count=0,
        max_slippage=0.01,
        min_gas_balance=None,
        vault_address=None,
        vault_adapter_address=None,
        vault_payment_forwarder_address=None,
        routing_hint=TradeRouting.ignore,
    )

    # 2. Check the registry holds the sync model's wallet for the default chain.
    registered = web3config.get_hot_wallet(web3config.default_chain_id)
    assert registered is sync_model.get_hot_wallet()
    assert registered is sync_model.create_transaction_builder().hot_wallet


def test_simulated_attempt_restore_resets_wallets(web3: Web3, web3config: Web3Config, hot_wallet: HotWallet):
    """Reverting a simulation fork also reverts its wallet nonce counters.

    Wallets now outlive a simulated attempt. A counter left ahead of the
    reverted fork makes every transaction of the next attempt unminable.

    1. Snapshot the fork and spend a nonce, as a simulated attempt does.
    2. Restore the attempt.
    3. Check the counter matches the reverted chain.
    """
    # 1. Snapshot the fork and spend a nonce, as a simulated attempt does.
    web3config.set_hot_wallet(ChainId.anvil, hot_wallet)
    snapshot = web3.provider.make_request("evm_snapshot", [])["result"]
    _broadcast_outside_the_counter(web3, hot_wallet)
    hot_wallet.allocate_nonce()

    # 2. Restore the attempt. The real restore needs the runner's snapshot
    # bookkeeping, so it is replaced with a plain revert of this fork.
    def revert(*args) -> None:
        web3.provider.make_request("evm_revert", [snapshot])

    runner = SimpleNamespace(runtime=SimpleNamespace(web3config=web3config))
    with patch("tradeexecutor.cli.vault_trade.runner.restore_simulated_snapshots", side_effect=revert):
        VaultTestBatchRunner._restore_simulated_attempt(runner, None, {})

    # 3. Check the counter matches the reverted chain.
    assert web3.eth.get_transaction_count(hot_wallet.address) == 0
    assert hot_wallet.current_nonce == 0
