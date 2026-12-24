# Running with Docker

**Note**: [See the docuemtation for up-to-date documentation how to run live trade execution instances](https://tradingstrategy.ai/docs/running/strategy-deployment.html).

The trade executor is packaged as a Docker container.
Multiple strategy executors can use the same container image. 
The container is run by a docker-compose.
Different strategies are configured by their environment variables.

Hyper-AI deployments using the manifest-triggered clock must also follow the
[HyperCore readiness and recovery runbook](hypercore-data-availability.md).

# Environment

There is a mapping of 1 strategy : 1 container : 1 domain : 1 internal TCP/IP port : 1 domain name. 

- Each strategy executor runs as its own container
- Port 3456 is exposed for the executor webhook integration - mapped in `docker-compose.yml`
- All executor parameters must be passed as environment variables
- The application files are copied to `/usr/src/trade-executor`
- Work dir is `/usr/src/trade-executor`
- You need to configure a domain name for each strategy executions
- Local `/state` and `/cache` are mapped to `/usr/src/trade-executor` - note that these folders are **shared across instances**
  and trade executor application code must deal with having specific state files for each strategy

# Running

You need to first login to Github Container Registry.

* [Check the latest released version from Github](https://github.com/tradingstrategy-ai/trade-executor/pkgs/container/trade-executor)

* You can start `trade-executor` binary as:

```shell
export TRADE_EXECUTOR_VERSION=v50
docker run ghcr.io/tradingstrategy-ai/trade-executor:$TRADE_EXECUTOR_VERSION --help
```

For an image-level debugging shell that does not need production files, you can
use:

```shell
docker run -ti --entrypoint /bin/bash ghcr.io/tradingstrategy-ai/trade-executor:$TRADE_EXECUTOR_VERSION 
```

This standalone container does **not** have the production Compose service's
state or cache volumes. Do not use it for production repairs or migrations.

## Production CLI commands

The image entrypoint runs `trade-executor "$@"`, and the Compose service
supplies the executor ID, strategy file, state file, RPC endpoints and keys from
its env files. Run a production CLI command by naming the service and the
subcommand. Pass only the command's own options; do not repeat `--id`,
`--strategy-file` or `--state-file`.

From the deployment checkout, with the service stopped:

```shell
cd ~/strategies
export COMPOSE_FILE=docker-compose-yubi.yml
export TRADE_EXECUTOR_VERSION="<deployed-tag>"
docker compose stop hyper-ai

docker compose run --rm --no-deps hyper-ai repair
docker compose run --rm --no-deps hyper-ai correct-accounts --dry-run --no-cleanup-hypercore-small-positions

docker compose run --rm --no-deps hyper-ai correct-accounts --no-cleanup-hypercore-small-positions \
  && docker compose run --rm --no-deps hyper-ai check-accounts \
  && docker compose up -d --no-deps --force-recreate hyper-ai
```

- `--rm` removes the one-off container; `--no-deps` starts no other service.
- `docker compose run` attaches a terminal, so confirmation prompts such as
  `repair`'s work as usual.
- `docker compose run --rm --no-deps hyper-ai <command> --help` lists the
  options of the deployed image's command.
- `-e NAME=value` before the service name overrides one environment variable
  for that run only.
- Chain the final steps with `&&` so the service only restarts after the
  correction and account check succeed.

For CCTP routes, `correct-accounts` checks the destination custody balance
before reconstructing a missing bridge position. An empty route creates no
accounting entries. A funded route is booked at the observed USDC quantity
through the usual confirmation and final account check. The dry run reports
the proposed bridge booking without saving it.

For Lagoon strategies with a live valuation model, ordinary
`correct-accounts` also detects stale saved position marks. The dry run
reports which positions need a refresh. After custody checks pass, the
confirmed command obtains fresh valuations and saves them with the balance
correction. A failed quote prevents the ordinary save. Existing interest
sync supplies the freshness timestamp for loan positions. During a live
cycle, treasury valuation uses the time of revaluation while strategy
decisions use the configured decision slot.

`docker compose run` starts a separate container and does not stop the live
service, so stop it first whenever a command may write state. Use the
maintenance shell below for repository scripts that are not CLI commands.

## Production maintenance shell

Run production repairs and migrations through the deployment's Docker Compose
project so that the container receives the same image, environment, state
volume, and cache volume as the `hyper-ai` service.

Stop the live service before any command that may write state. The maintenance
shell is a separate one-off container; opening it does not stop the running
executor or prevent concurrent state writes.

Updated state-changing commands also acquire an exclusive kernel lock beside
the state JSON, for example `state/hyper-ai.json.lock`. The service and one-off
Compose containers use the existing shared state-directory mount, so a second
writer exits immediately with status 1 and instructions to stop the other
process. `compose exec` and host maintenance using the same directory share
this protection. Use compatible filesystem permissions for all writers.

Keep the stop → maintenance → validate → restart workflow. Restart existing
daemons using the updated image before relying on locking: older binaries and
unmodified external scripts do not honour advisory locks. Ownership releases
automatically on process exit or death; the empty lock file stays and is safe
to reuse. **Never delete lock files or clear the state directory while writers
may be running**, as this could allow concurrent ownership of different inodes.

```shell
docker compose stop hyper-ai
docker compose run --entrypoint /bin/bash hyper-ai --
```

Inside the shell, first confirm that the authoritative production state is
mounted:

```shell
test -s state/hyper-ai.json
```

Run repository scripts directly from the image with Poetry. For example, the
Hyper AI closed-position profitability repair is previewed and applied with:

```shell
poetry run python scripts/hyper-ai/repair-closed-position-profitability.py state/hyper-ai.json
poetry run python scripts/hyper-ai/repair-closed-position-profitability.py state/hyper-ai.json --write
```

Run the preview again after writing; an idempotent repair should report no
remaining changes. The repair creates a numbered backup before replacing the
state and also refreshes the compressed state copy.

For other repair and migration scripts:

1. Ensure the deployed image contains the intended script revision. A missing
   script means the deployment image must be updated; do not download a script
   from another revision into a production container.
2. Read the script's `--help` and its specific runbook. Preview first when the
   script supports it. Do not add `--write` unless that script documents the
   option.
3. Confirm the authoritative input path and the backup behaviour before any
   mutation.
4. Run the documented post-migration validation before restarting the service.

Leave the maintenance shell and restart the service:

```shell
exit
docker compose start hyper-ai
```

Finally, check that the executor starts cleanly and that its production state
endpoint loads. Keep the numbered backup until the result has been verified.

# Building locally

Build the Docker image from the local source code and tags it as `latest` for your local usage:

```shell
docker build -t ghcr.io/tradingstrategy-ai/trade-executor:latest .
docker run ghcr.io/tradingstrategy-ai/trade-executor:latest --help 
```

To pop open a Bash shell:

```shell
docker run -it --entrypoint /bin/bash ghcr.io/tradingstrategy-ai/trade-executor:latest --
```

This image is referred in `docker-container.yml`.
