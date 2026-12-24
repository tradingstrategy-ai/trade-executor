# Instructions to work with the code base

## Reference docs for Claude

Topic deep-dives live under `.claude/docs/`. Consult the relevant one before
working on that area:

| Doc | Description |
|-----|-------------|
| `.claude/docs/agent-tricks-and-troubleshooting.md` | **MANDATORY read before ANY Claude CLI or Codex CLI invocation** (reviews, sanity checks, or one-off runs) |
| [sanity-check-plan](.claude/skills/sanity-check-plan/SKILL.md) | Use after writing or substantially revising a software implementation plan: check conversation/scope, repository docs and code, reuse of existing mechanisms, meaningful validation and overengineering; directly correct the plan |
| `.claude/docs/cli-command.md` | CLI command patterns for trade-executor |
| [docs/state-persistence.md](docs/state-persistence.md) | Existing state mechanism for data, transactions, journaling and checkpoints; explicit user permission required before adding another system |
| `.claude/docs/alpha-model.md` | Base synchronous `AlphaModel` — the signals → weights → targets → trades pipeline, risk caps, the optional no-trade band, trade generation gates, diagnostics charts, with `hyper-ai.py` as the reference implementation |
| [.claude/docs/vault-deposit-redeem.md](.claude/docs/vault-deposit-redeem.md) | **Read before changing vault integration, async settlement, recovery or accounting**: shared Lagoon / Ostium / Atoma managers, tickets, state, resolver, valuation and funding gates, with code/test map; reuse these mechanisms |
| `.claude/docs/lagoon-treasury-settlement.md` | Lagoon treasury NAV posting, GuardV0 settlement limits, cooldowns and Safe-governance recovery |
| `.claude/docs/hypercore-vault.md` | HyperCore native vault execution — properties, data structures, deposit/withdrawal phases, HyperEVM interactions, modules and diagrams |
| [Lighter public pools](docs/lagoon-lighter-deployment.md#arbitrum-hub-with-lighter-public-pools) | **Read before changing Lighter pool routing, activation, settlement or NAV**: dataset/custody/signing chains, `LighterPoolRouting` phases, simulation and the `manual-multi-vault-cli.sh` runbook |
| `.claude/docs/phase-aware-alpha-model.md` | Phase-aware alpha model — parking window-gated vault deposits in a yield-bearing queue vault, park/promote event log, correctness invariants, backtest window modelling, diagnostics charts |
| `docs/vault-closure.md` and `docs/api/vault-closure.md` | Unified admission rules for strategies and charts; keep protocol evidence, live account restrictions and optional strategy policy separate |
| [Backtest universe preservation](docs/backtest-universe-preservation.md) | **Read before changing or reviewing backtest selection, admission, timing or notebook conversion**: prevent live-readiness requirements from silently narrowing historical coverage |
| [JSON-RPC behaviour](docs/json-rpc.md) | **Read before writing code that signs, broadcasts, waits for a transaction or reads state after one**: one hot wallet per chain, nonce rules, lagging nodes and provider failures |
| [Blocks and confirmations on Anvil](docs/testing.md#blocks-and-confirmations-on-anvil) | **Read before writing a test that broadcasts**: which waits mine blocks, chain ID and confirmation settings, and what Anvil tests cannot show |
| `docs/strategy-parameters.md` | **Read before writing or editing a strategy module**: the one module-level variable, which `Parameters` the engine reads, and what must not go in `Parameters` (deployment output, protocol constants, test knobs, environment variables) |

## Vault protocol special cases

Avoid protocol-specific checks in shared framework code. Generalise vault-specific
behaviour into capabilities or data fields that pricing, routing, accounting,
simulation and CLI consumers can use without checking protocol names, feature
flags or vault addresses.

Put manual data corrections and protocol defaults in
`tradeexecutor/strategy/vault_protocol/<protocol>.py`. Populate the existing
`VaultMetadata.vault_protocol_rules` fields during pair enrichment and preserve
them through the existing pair snapshot. Keep protocol selection in the overlay
dispatcher and contract-specific reads and calls in the eth-defi adapter.
Dynamic owner-specific values still come from that adapter; do not hardcode
them into static metadata. See [Vault protocol overlays](docs/vault-protocol-overlays.md).

## State persistence

Use the existing executor state mechanism as the main mechanism for all data,
transactions, journaling, checkpoints and recovery progress. Reuse its models,
state store and persistence callbacks. **Do not build additional systems for
these purposes without first asking for and obtaining explicit permission from
the user.** Read [State persistence](docs/state-persistence.md) before changing
persistence or recovery behaviour, including in CLI commands and manual scripts.

## Agent review workflows

- **BLOCKING REQUIREMENT: before running ANY `codex` / `codex exec`, `claude`, or `grok` CLI command — reviews, sanity checks, or one-off runs — you MUST first read `.claude/docs/agent-tricks-and-troubleshooting.md`.** Do not invoke any of these CLIs until you have read it in the current session. This is not optional and applies even when the call "looks trivial".
- Follow its recommended invocation patterns for plan reviews, code reviews, PR reviews, tool restrictions, timeouts, and handling silent or hanging agent runs.
- Always run non-interactive Codex reviews in **streaming mode** (`codex exec --json`) written to a raw file — never plain text mode piped through `tail`/`head`, which buffers output until completion and makes the run look hung.
- `codex exec` selects the sandbox directly (`--sandbox read-only` for reviews) and does **not** accept `--ask-for-approval` (that flag is interactive-only).
- Always run non-interactive Grok reviews in **streaming JSON mode** written to a raw file. Validate the final `end` event has `stopReason == "EndTurn"`; cancellation, a missing end event, and turn-limit exhaustion are incomplete reviews, not no-findings results.
- Do not fall back to generic `claude --help`, plugin docs, or ad-hoc CLI flags until the local troubleshooting doc has been checked.

## English

- Use UK/British English instead of US English
- Say things like `visualise` instead of `visualize`
- For headings, only capitalise the first letter of heading, do not use title case

## Running notebooks

You can run a notebook from the command line using `jupyter execute`.
This supports multiprocessing (unlike `ipython` which forces single-process execution).

```shell
source .local-test.env && poetry run jupyter execute my-notebook.ipynb --inplace --timeout=900
```

- `--inplace` overwrites the notebook with executed results (cell outputs)
- `--timeout=900` sets a 15 minute per-cell execution timeout (use `-1` to disable for long-running optimisers)

Never use `ipython` command as it does not work with multiprocessing.

Alternative if you have IDE access, you can use the IDE to run the notebook.

## Running Python scripts

When running a Python script use `poetry run python` command instead of plain `python` command, so that the virtual environment is activated.

```shell
source .local-test.env && poetry run python scripts/logos/post-process-logo.py
```

### Running production repair and migration scripts

Run production maintenance from the deployment's Docker Compose project. Never
use a standalone `docker run` container for a production repair or migration:
it does not inherit the service's production state and cache mounts or its full
environment.

The canonical way to open the Hyper AI production shell is:

```shell
docker compose run --entrypoint /bin/bash hyper-ai --
```

For any script that can change production state:

1. Confirm that the Compose deployment uses an image containing the script. All
   repository `scripts/` are copied into current release images. If a script is
   missing, update the image; do not download or copy a different revision into
   the container.
2. Stop the running executor before opening the maintenance shell. `docker
   compose run` creates a separate one-off container and does not stop the live
   service, so otherwise both processes could write the same state file.
3. In the shell, confirm the authoritative state file exists, for example with
   `test -s state/hyper-ai.json`.
4. Run scripts with `poetry run python scripts/<path>.py ...`. Do not source
   `.local-test.env` in production; Docker Compose supplies the service
   environment.
5. For repairs that support preview mode, run the preview first, inspect the
   proposed changes, then rerun with the script's explicit write option. Do not
   assume that migration scripts use the same options: check `--help` and their
   runbook before executing them.
6. Confirm that a backup was created before a state mutation. Run the script's
   post-migration validation or repeat an idempotent preview, then restart the
   executor and verify its state endpoint.

See `docs/docker.md` for the production maintenance runbook.

## Running trade-executor

E.g. to test CLI commands

```shell
source .local-test.env && poetry run trade-executor --help
```

## Running tests

Settings are sourced from `.local-test.env` in the repository root. This will use `source` shell command to include the actual test secrets which lie outside the repository structure. Note: this file does not contain actual environment variables, just a `source` command to get them from elsewhere. **Never edit this file** and always ask the user to prepare the file for Claude Code.

Check that the environment is ready by running:

```shell
source .local-test.env
```

This should exit without errors.

To run tests you need to use the installed Poetry environment, with given environment secrets file.

To run tests use the `pytest` wrapper command:

```shell
source .local-test.env && poetry run pytest {test case name or pattern here}
```

Always prefix pytest command with relevant source command,
otherwise the test cannot find environment variables.

- Avoid running the whole test suite as it takes several minutes
- Only run specific test cases you need and if you need to run multiple tests, run them one by one to deal with timeout issues
- If you are running more than five tests in one command, you need to use `pytest -n auto` because the command will fail due to long test duration, use this also if you run a single test module with multiple slow test cases
- Use `pytest --log-cli-level=info` when diagnosing failingtests
- Prefer in-process Typer calls (`get_command(app).main()` or `CliRunner.invoke()`) over black-box subprocess/CLI tests. Keep subprocess tests for behaviour that specifically requires process isolation, shell integration or a fresh-process restart.
- Multiprocessing inside tests is discouraged because startup, resource contention and process cleanup slow CI and make failures harder to diagnose. Prefer single-process execution unless multiprocessing itself is being tested; use the existing pytest-xdist configuration for suite parallelism.

Timeouts

- When running a single pytest or any test commands, always use an extended timeout
  by specifying `timeout: 180000` (3 minutes) in the bash tool parameters.
- When running multiple tests, specify `timeout: 360000` (6 minutes) in the bash tool parameters.

## Formatting code

Don't format code.

## Git worktrees

- When creating a git worktree, copy `.local-test.env` from the repo root.
- For worktrees, unless you are changing package dependencies, use `poetry run` from the parent repo virtualenv
- The editable install `.pth` file hardcodes the parent repo path, so Python imports resolve to parent repo source instead of worktree source. When running tests or scripts in a worktree, always prepend `PYTHONPATH="$(pwd):$PYTHONPATH"` so the worktree path takes priority:

```shell
source .local-test.env && PYTHONPATH="$(pwd):$PYTHONPATH" poetry run pytest tests/my_test.py
```

- Never use `importlib` hacks in tests to work around this — use normal imports and set `PYTHONPATH` instead

## Pull requests

- For pull request, issue, CI, and merge work, use the `git` and `gh` command-line tools; no plugins are required.
- Do not format code for a pull request.
- Pull request description must have sections Why (the rational of change), Lessons learnt (memory) and Summary (what was changed). No test plan or verification section. Use Markdown formatting, headings.
- When updating a pull request description, prefer `gh api` with the REST pull request endpoint instead of `gh pr edit --body`, because `gh pr edit` can fail with `GraphQL: Projects (classic) is being deprecated ... (repository.pullRequest.projectCards)`. Write longer descriptions to a temporary Markdown file and run `gh api repos/:owner/:repo/pulls/{pr-number} --method PATCH -F body=@/tmp/pr-body.md`.
- Only push changes to remote when asked, never update pull requess automatically.
- Never push directly to a master if not told explicitly
- If the user ask to open a pull request as feature then start the PR title with "feat:" prefix and also add one line about the feature into `CHANGELOG.md`
- Each changelog entry should follow the date of the PR in YYYY-MM-DD format. Example: Something was updated (2026-01-01).
- When merging pull request, squash and merge commits and use the PR description as the commit message
- If continuous integration (CI) tests fail on your PR, and they are marked flaky, run tests locally to repeat the issue if it is real flakiness or regression
- If we add unrelated test fixes to the PR, include a section "Unrelated test fixes for CI green" in the PR description

### datetime and timestamps

- Use naive UTC datetimes everywhere: `datetime.datetime`, `pd.Timestamp` - never use timezones
- When using datetime class use `import datetime.datetime` and use `datetime.datetime` and `datetime.timedelta` as type hints
- Instead of `datetime.datetime.utcnow()` use `native_datetime_utc_now()` that is compatible across Python versions

### Python

- Write docstrings and comments in clear, grammatical English and follow sound software
  engineering practice. Explain why the code is needed and how the approach works; avoid
  merely restating what each statement does. Document parameters and return values,
  including units, ownership, side effects and failure conditions where relevant.

- When a function’s purpose is not obvious from its local context, cross-reference
  relevant callers in the rationale with Sphinx roles such as
  :py:func:`package.function` or :py:meth:`package.Class.method`. Include a one-line
  explanation of why each caller uses the function. Use real or explicitly documented
  intended call sites; avoid speculative links and obvious boilerplate.

- Always use global, level imports, unless facing circular import exception. NEVER USE FUNCTION LOCAL IMPORTS UNLESS TOLD SO OR ABSOLUTE NECESSARAY TO AVOID CIRCULAR IMPORTS.
- Using `assert` is ok, we never run with `python -O` 
- Never write `del argument` or similar statements to mark an argument as unused. They only silence linters and read as if the value mattered. If a function takes an argument it does not use because an interface requires it, say so in the docstring and leave the body alone.
- Strategy modules follow `docs/strategy-parameters.md`: one module-level variable, `trading_strategy_engine_version`, and everything else in `Parameters`. No deployment output, protocol constants, test knobs or `os.environ` reads in `Parameters`.

### CLI configuration

- Parse command-line options and environment variables only at Typer command entry points such as `start.py`; use `bootstrap.py` patterns as the reference.
- Pass parsed settings to lower layers explicitly, either as individual parameters or a small typed dataclass. Do not write parsed values back to `os.environ`, read environment variables from loops, routers, execution models, or use module-level mutable configuration.

### Docstrings and comments

- Write for a maintainer who knows Python but may not know the protocol. Give the context needed to understand the decision.
- Explain why the code exists and how it addresses the problem. Describe assumptions, units, ownership, timing, side effects and failure behaviour where they affect correct use. Do not merely narrate the statements below a comment.
- Use plain language. Replace jargon and unexplained abbreviations with concrete descriptions; retain exact API names and explain unfamiliar protocol terms on first use.
- Keep explanations proportionate: a concise summary and relevant rationale are more useful than padding. Keep comments accurate when behaviour changes, and link to authoritative sources for non-obvious protocol constraints.
- Use Sphinx reStructuredText for Python docstrings and `#:` for documented fields. Document parameters and return values when their meaning is not clear from the signature.

### Enum

- For string enums, both members and values must in snake_case

### Pytest

- Before changing Anvil fork scope, pooling or snapshot/revert behaviour, read [PR #1626](https://github.com/tradingstrategy-ai/trade-executor/pull/1626) and its corrective [PR #1630](https://github.com/tradingstrategy-ai/trade-executor/pull/1630), plus [the fork isolation guidance](docs/testing.md#anvil-fork-isolation).
- Keep deployment-heavy Lagoon tests on a fresh Anvil process per test. Repeated Safe/Lagoon/Guard deployment and snapshot/revert cycles wedged shared forks in CI and a local module run; a between-test liveness probe cannot fix a mid-test hang. Fixed blocks and graceful shutdown retain RPC cache reuse without sharing a mutable process. Validate any scope change on the full affected modules under the CI xdist configuration, not only individual tests.
- Never use test classes in pytest
- `pytest` tests should not have stdout output like `print`
- Use `pytest.approx()` to compare values of data and money `assert abs(aave_total_pnl - 96.6087) < 0.01` 
- Don't use logger.info() or logger.debug() inside test and fixture function bodies unless specifically asked
- Do not do excessive number of tests. Prefer one test for happy path and one test for bad path. Do several asserts within a single test case to have test coverage, but keeping the number of tests low.
- Add a pytest timeout marker only to tests known to be long-running or prone to hanging. Always use an appropriate command/chat timeout when running tests; use 5 minutes unless you are running the full test suite.
- All tests must have a docstring explaining the behaviour being tested and why a regression would matter.
- Include a numbered list of the test's main steps in the docstring and repeat those steps as line comments in the test body. Describe the scenario and expected behaviour rather than each assignment or assertion.
- If we mock something, we must describe why
- Have Python type hints for used pytest fixtures
- We cannot import from tests sub-tree: helper functions must go to live in `testing` submodules in the actual source tree
- Never set log level to `info` in pytest tests permanently, as it clogs CI output
- Don't write worktree path hacks into test - instead run Python using PYTHONPATH environment variable set to workaround worktree issues. Test and other Python modules should never contain refernces to worktrees.

### pyproject.toml

- When adding or updating dependencies in `pyproject.toml`, always add a comment why this dependency is needed for this project

## Python notebooks

- Whenever possible, prefer table output instead of print(). Use Pandas DataFrame and notebook's built-in display() function to render tabular data.

## Type Hints
- Always prefer native Python types over importing from typing module
- Use `dict`, `list`, `tuple`, `set` instead of `Dict`, `List`, `Tuple`, `Set`
- Use `type | None` instead of `Optional[type]`
- Use `str | int` instead of `Union[str, int]`
- Only import from typing when necessary (e.g., `Any`, `Callable`, `TypeVar`)

## ERC-20

- Don't do hardcoded token decimal multiply, use `TokenDetails.convert_to_raw()`
- Use `TokenDetails.transfer()` and similar - do not do raw ERC-20 contract calls unless needed
- Use `eth_defi.hotwallet.HotWallet` for deployer accounts and signing transactions when possible
- Inside the executor, get the wallet for a chain from `Web3Config.get_hot_wallet()`. Never create a second `HotWallet` from the same account: the two sign with the same nonce. See [JSON-RPC behaviour](docs/json-rpc.md#one-wallet-per-chain).

## Web3

- Always use ABI-backed contract proxies when a stored ABI provides the required
  function. Prefer `contract.functions.method(...).call()` and shared transaction
  helpers over handcrafted selectors, argument padding and return decoding for
  readability and maintainability. Use `EncodedCall.from_contract_call()` for
  ABI-backed multicalls; document why an ABI-less probe is needed when no ABI
  provides the interface. See the [ABI guide](deps/web3-ethereum-defi/eth_defi/abi/README.md).

- Use create_multi_provider_web3() to create an RPC connection from JSON_xxx env vars
- Always use `create_multi_provider_web3()` for Web3 objects. Do not construct raw `Web3(HTTPProvider(...))` instances in code or tests unless explicitly requested by the user for a narrow debugging experiment. The eth-defi helper installs required middleware, including cached `eth_chainId` reads, retry/fallback behaviour, Anvil metadata handling, and chain-specific middleware.
- When waiting for a transaction and then making smart contract calls that depend on its state changes, always use [`wait_for_transaction_receipt_robust()`](deps/web3-ethereum-defi/eth_defi/provider/receipt.py) instead of `web3.eth.wait_for_transaction_receipt()`. The robust helper waits for the transaction state change to propagate across RPC nodes and avoids stale reads from load-balanced providers.

## Web Fetching and 403

When fetching web pages, if `web_fetch` returns a 403 error, retry the request using the Chrome MCP tool to load the page in a real browser instead.

Prerequisites:

1. **Claude in Chrome extension** (v1.0.36+) - [Chrome Web Store](https://chromewebstore.google.com/detail/claude/fcoeoabgfenejglbffodgkkbkcdhcgfn)
2. **Google Chrome** running
3. **Direct Anthropic plan** (Pro, Max, Team, or Enterprise)


Browser tools are automatically available when the Chrome extension is connected. Use `@browser` in your Visual Studio Code prompt to activate the connection.

When using browser tools, Claude may ask for permission to visit specific domains. **Approve these prompts** to allow browser automation. You can also pre-approve domains in the Chrome extension settings.
