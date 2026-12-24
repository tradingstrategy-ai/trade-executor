"""Dynamic Hyperliquid (Hypercore) vault universe construction with caching.

Fetches qualifying Hypercore vaults from the Trading Strategy API, filters
them using the same logic as the notebook helpers, and caches the result by
filter parameters.
"""

import hashlib
import inspect
import json
import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

from tradingstrategy.chain import ChainId

from tradeexecutor.curator import curator as curator_module
from tradeexecutor.curator import vault_universe_creation as vault_universe_creation_module
from tradeexecutor.curator.curator import EXCLUDED_PROTOCOLS, EXCLUDED_VAULTS, MUST_INCLUDE
from tradingstrategy.vault_data_client import VaultDataClient, VaultDataset

from tradeexecutor.curator.vault_universe_creation import (
    fetch_vaults,
    parse_vault,
    select_top_vaults,
)


CHAIN_CONFIG = {
    9999: {"name": "Hypercore", "enum": "HYPERCORE_CHAIN_ID", "top_n": 120},
}

CHAIN_ORDER = [9999]

ALLOWED_DENOMINATIONS = {
    "USDC", "USDC.E",
    "USDT", "USD₮0", "USDT0", "USDT.E",
    "CRVUSD",
    "USDS",
}

EXCLUDED_RISKS = {"Blacklisted", "Dangerous"}
EXCLUDED_FLAGS = {"malicious", "broken"}
REQUIRE_KNOWN_PROTOCOL = True

TRACKED_PERIODS = ("1M", "3M", "1Y")

CACHE_DIR = Path.home() / ".cache" / "indicators"

#: Local cache override for one archive-backed universe build.
_cache_dir_override: ContextVar[Path | None] = ContextVar("hyperliquid_vault_cache_dir", default=None)

#: Bump this whenever cache invalidation needs to cover a new policy dimension.
CURATOR_POLICY_VERSION = 2


def _source_digest(*objects) -> str:
    """Create a stable digest from the current selector implementation source."""
    source_parts = []
    for obj in objects:
        source_parts.append(inspect.getsource(obj))
    return hashlib.md5("\n".join(source_parts).encode()).hexdigest()[:8]


def _curator_fingerprint() -> str:
    """Short hash of all selector inputs used by the cached universe.

    Include both explicit policy constants and implementation source so that
    cached universes are invalidated when the selection logic itself changes.
    """
    policy = {
        "policy_version": CURATOR_POLICY_VERSION,
        "data_source": VaultDataset.vault_metadata.value,
        "chain_config": {str(chain_id): CHAIN_CONFIG[chain_id] for chain_id in sorted(CHAIN_CONFIG)},
        "chain_order": CHAIN_ORDER,
        "tracked_periods": TRACKED_PERIODS,
        "excluded_vaults": sorted(EXCLUDED_VAULTS),
        "must_include": sorted(MUST_INCLUDE),
        "excluded_protocols": sorted(EXCLUDED_PROTOCOLS.items()),
        "allowed_denominations": sorted(ALLOWED_DENOMINATIONS),
        "excluded_risks": sorted(EXCLUDED_RISKS),
        "excluded_flags": sorted(EXCLUDED_FLAGS),
        "require_known_protocol": REQUIRE_KNOWN_PROTOCOL,
        "selection_behaviour": {
            "skip_cagr_filter": True,
            "use_peak_tvl": True,
        },
        "implementation_digest": _source_digest(
            build_hyperliquid_vault_universe,
            fetch_vaults,
            parse_vault,
            select_top_vaults,
            curator_module,
            vault_universe_creation_module,
        ),
    }
    digest = hashlib.md5(json.dumps(policy, sort_keys=True).encode()).hexdigest()[:8]
    return digest


def _make_cache_key(min_tvl: float, top_n: int | None, min_age: float, sort_period: str, include_closed_vaults: bool) -> str:
    """Derive a cache key from filter parameters."""
    top_part = "topall" if top_n is None else f"top{top_n}"
    closed_part = "-closed" if include_closed_vaults else ""
    return f"tvl{int(min_tvl)}-{top_part}-age{min_age}-sort{sort_period}{closed_part}-cur{_curator_fingerprint()}"


@contextmanager
def use_hyperliquid_vault_cache(cache_dir: Path) -> Iterator[None]:
    """Use a separate candidate cache for the enclosed universe build.

    An archive replay can scope this directory to its metadata digest.
    All curator cache reads and writes stay in that directory.

    :param cache_dir:
        Directory for cache entries owned by the caller.
    """
    token = _cache_dir_override.set(cache_dir)
    try:
        yield
    finally:
        _cache_dir_override.reset(token)


def _cache_path(cache_key: str) -> Path:
    """Resolve the candidate cache for the current universe build."""
    cache_dir = _cache_dir_override.get()
    if cache_dir is None:
        cache_dir = CACHE_DIR
    return cache_dir / f"vault-universe-{cache_key}.json"


def _load_cache(cache_key: str) -> list[tuple[ChainId, str]] | None:
    """Load cached vault universe if it exists."""
    path = _cache_path(cache_key)
    if not path.exists():
        return None
    with path.open() as inp:
        data = json.load(inp)
    return [(ChainId(entry["chain_id"]), entry["address"]) for entry in data]


def _save_cache(cache_key: str, vaults: list[tuple[ChainId, str]]) -> None:
    """Save vault universe to cache."""
    path = _cache_path(cache_key)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = [{"chain_id": chain_id.value, "address": address} for chain_id, address in vaults]
    with path.open("w") as out:
        json.dump(data, out, indent=2)


def build_hyperliquid_vault_universe(
    min_tvl: float = 10_000,
    top_n: int | None = None,
    min_age: float = 0.15,
    sort_period: str = "1Y",
    include_closed_vaults: bool = False,
    printer: Callable[[str], None] = print,
    vault_data_client: VaultDataClient | None = None,
) -> list[tuple[ChainId, str]]:
    """Build a filtered Hypercore vault universe, cached by parameters.

    :param printer:
        Output callback used for cache and selection diagnostics.
        Defaults to :py:func:`print` so notebook calls surface the
        fingerprint and vault count in cell output.

    :param vault_data_client:
        Client used to download the vault metadata.

        Pass the strategy's client, see
        :py:func:`tradeexecutor.strategy.trading_strategy_universe.create_vault_data_client`,
        so the download lands in the strategy's persistent cache. The default
        client caches under the home directory, which containers do not keep,
        and then shares no download with the later vault universe load.
    """
    cache_key = _make_cache_key(min_tvl, top_n, min_age, sort_period, include_closed_vaults)
    fingerprint = _curator_fingerprint()
    printer(f"Hypercore universe fingerprint: {fingerprint}")
    cached = _load_cache(cache_key)
    if cached is not None:
        printer(f"Loaded {len(cached)} cached Hypercore vaults ({cache_key})")
        return cached

    chain_config = dict(CHAIN_CONFIG)
    if top_n is not None:
        chain_config[9999] = {**chain_config[9999], "top_n": top_n}

    raw_vaults = fetch_vaults(vault_data_client)

    parsed = []
    for rv in raw_vaults:
        v = parse_vault(rv, chain_config, TRACKED_PERIODS)
        if v is not None:
            parsed.append(v)

    printer(f"Parsed {len(parsed)} Hypercore vaults from API")

    selected = select_top_vaults(
        parsed,
        min_tvl,
        min_age,
        chain_config,
        CHAIN_ORDER,
        sort_period,
        allowed_denominations=ALLOWED_DENOMINATIONS,
        excluded_risks=EXCLUDED_RISKS,
        excluded_flags=EXCLUDED_FLAGS,
        require_known_protocol=REQUIRE_KNOWN_PROTOCOL,
        hypercore_min_tvl=min_tvl,
        top_n_override=top_n,
        skip_cagr_filter=True,
        use_peak_tvl=True,
        include_closed_vaults=include_closed_vaults,
    )

    result = []
    for chain_id in CHAIN_ORDER:
        for v in selected.get(chain_id, []):
            if not v.excluded and v.excluded_protocol_reason is None:
                result.append((ChainId.hypercore, v.address))

    top_label = f"top {top_n}" if top_n is not None else "all"
    printer(f"Selected {len(result)} Hypercore vaults (peak TVL >= ${min_tvl:,.0f}, {top_label})")

    _save_cache(cache_key, result)
    return result
