# Testing

## Prerequisites

- Python 3.10
- Node 16 (prefer through NVM)
- Install with `poetry`
- Get [Trading Strategy API KEY](https://tradingstrategy.ai/trading-view/api)

Set up environment:

```shell

# We use production serverPlain to get datasets needed in tests
export TRADING_STRATEGY_API_KEY="" 

# We use BNB chain mainnet forking for some tests
export JSON_RPC_BINANCE="https://bsc-dataseed.binance.org/"

# ... and tons of other JSON RPCs for other chains
```

Set up Anvil:

```shell
# TODO foundryup
```

Make sure you install with the optional QSTrader dependency:

```shell
poetry install --a
```

## Running

To run the tests:

```shell
pytest 
```

## Running (parallel)

You need to use `loadscope` to parallerise the tests only on module level. 
Some fixtures cannot be parallerised between tests in the same module.

```shell
pytest --tb=native --dist loadscope -n 6
```

## Warm RPC fork tests

Fixed-block fork tests marked `warm_rpc_test_group` or
`warm_rpc_high_value_group` use eth-defi's Foundry RPC cache seeds. Read-only
and snapshot-safe mutating groups may share a worker-local `AnvilForkPool`;
mutating tests that need an isolated chain keep one Anvil process per test. Run
them with `loadgroup` so every matching `xdist_group` is serialised on one
worker:

```shell
source .local-test.env && PYTHONPATH="$(pwd):$(pwd)/deps/web3-ethereum-defi:$PYTHONPATH" \
  poetry run pytest -m warm_rpc_test_group -n auto --dist loadgroup --timeout=300
```

Test startup seeds the live Foundry cache non-destructively with eth-defi's
defaults and this repository's pinned fork entries in `tests/rpc_cache_seed/`.
An existing local cache is never replaced. Mutating warm-fork tests need either
a function-scoped `evm_snapshot_revert()` fixture when sharing Anvil or a
function-scoped isolated Anvil fixture. Refer to
`eth_defi.testing.anvil_fork_pool` for the pool contract and marker conventions.

### Anvil fork isolation

Read [PR #1626](https://github.com/tradingstrategy-ai/trade-executor/pull/1626)
and its corrective [PR #1630](https://github.com/tradingstrategy-ai/trade-executor/pull/1630)
before changing fork scope or replacing isolated forks with snapshot/revert pooling.
PR #1626 pooled the deployment-heavy Lagoon Base tests. Two CI attempts and a
CI-like local module run then left Anvil unresponsive during repeated Safe,
Lagoon and Guard deployments, followed by an `evm_revert` timeout. PR #1630
restored a fresh Anvil process per test in `tests/lagoon/conftest.py`.

Keep that process isolation for deployment-heavy Lagoon tests. A pool's liveness
probe runs between tests and cannot recover a process that wedges midway through
a deployment. Pooling remains appropriate for read-only or demonstrably
snapshot-safe groups; snapshot/revert alone is not evidence of that safety.

A fixed fork block and a shared Anvil process are separate optimisations.
Isolated forks still replay the committed Foundry RPC cache, and graceful
shutdown lets Anvil save newly fetched entries. Preserve fixed blocks, cache
seeding and graceful shutdown when retaining or restoring process isolation.
Validate any proposed scope change with the full affected modules under their
CI xdist configuration, including repeated deployment cases, rather than relying
on a single passing test or increasing timeouts around an unresponsive process.

### Blocks and confirmations on Anvil

Anvil mines a block when it receives a transaction, and then stops. A wait for
more than zero confirmations never finishes unless something mines the next
blocks. The helpers differ:

| Wait | On Anvil |
| --- | --- |
| `wait_and_broadcast_multiple_nodes()`, used by `EthereumExecution` | Mines a block about once a second while it waits, so confirmations arrive. `mine_blocks=True` also mines on every poll |
| `wait_for_transaction_receipt_robust()` | Returns at the receipt and ignores the confirmation settings |
| `wait_transactions_to_complete()` | Does not mine. Raises `ConfirmationTimedOut` when asked for confirmations |
| Your own loop on `eth.block_number` | Does not mine. Call `mine(web3)` from `eth_defi.provider.anvil` |

`EthereumExecution` refuses `confirmation_block_count=0` with
`AssertionError: confirmation_block_count set to 0` when the chain ID is a real
one, even if the node is Anvil. Pass `confirmation_block_count=1`, or
`mainnet_fork=True` when the test is a fork. Plain Anvil, chain ID 31337, accepts
zero.

To give a plain Anvil a real chain ID without forking, set it before creating the
connection the test uses. The connection caches the chain ID on its first read:

```python
anvil = launch_anvil()
setup = create_multi_provider_web3(anvil.json_rpc_url)
setup.provider.make_request("anvil_setChainId", [42161])
setup.provider.make_request("anvil_setNonce", [address, hex(87)])
web3 = create_multi_provider_web3(anvil.json_rpc_url)
assert web3.eth.chain_id == 42161
```

### What Anvil tests do not show

- **CCTP receives.** `EthereumPairConfigurator` turns on `skip_attestation` for
  any Anvil connection, so `receiveMessage` is never signed. A test about its
  nonce or signature must create `CctpBridgeRouting(web3config=...)` directly and
  mock only `eth_defi.cctp.attestation.fetch_attestation`. See
  `tests/ethereum/test_cctp_settlement.py::test_primary_chain_trade_after_bridge_back`.
- **Nonce collisions between components.** Sign for real when two components use
  the same key. Mocking the wallet or the transaction builder hides a duplicate
  nonce. Check the sequence of nonces, not only that each trade succeeded.
- **Lagging nodes.** Anvil is one node with one state. Simulate a stale read by
  patching the call, and follow
  [JSON-RPC behaviour in live execution](json-rpc.md) in the code under test.

## Interactive tests

Some tests provide interactivity. By default everything runs non-interactively.
But to test the user interface you might want to run the tests with user input enabled.

Tests that use this feature include
- `test_cli_approval`

```shell
USER_INTERACTION=true pytest
```

## Discord logging tests

You might want to test how Discord trade position mesages look like.

You can do it with:

```shell
# Webhook URL for the private trash channel
export DISCORD_TRASH_WEBHOOK_URL=...
export JSON_RPC_BINANCE="https://bsc-dataseed.binance.org/"
pytest -k test_pancake_4h_candles
```

This will execute 6 strategy cycles and log output.
