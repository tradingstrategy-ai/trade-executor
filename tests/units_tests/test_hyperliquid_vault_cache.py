"""Verify that archive-backed curation has its own candidate cache."""

import hashlib
import json
from pathlib import Path

import pytest
from tradingstrategy.chain import ChainId
from tradingstrategy.vault_data_client import VaultDataset

from tradeexecutor.curator import hyperliquid_vault_universe as curator


class ArchiveMetadata:
    """Supply one metadata file without calling the live dataset API."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def download(self, dataset: VaultDataset) -> Path:
        """Return the archive used for the curator's metadata lookup."""
        assert dataset == VaultDataset.vault_metadata
        return self.path


def test_archive_curation_isolates_candidate_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep archived eligibility independent of a warm shared cache.

    1. Warm the shared cache with an eligible vault.
    2. Run two archives under the same selector parameters, including an
       archive where the vault became ineligible.
    3. Check that the ordinary caller still reads the shared selection.
    """
    # 1. Warm the shared cache with an eligible vault in a test-owned directory.
    shared = tmp_path / "shared"
    monkeypatch.setattr(curator, "CACHE_DIR", shared)
    address = "0x1111111111111111111111111111111111111111"
    vault = {
        "chain_id": ChainId.hypercore.value,
        "address": address,
        "name": "Fixture vault",
        "denomination": "USDC",
        "protocol_slug": "hyperliquid",
        "years": 1.0,
        "current_nav": 100_000,
        "peak_nav": 100_000,
    }

    def write_archive(name: str, **fields: str) -> ArchiveMetadata:
        """Write one archive with the metadata fields under test."""
        path = tmp_path / name
        path.write_text(json.dumps({"generated_at": "2026-12-19", "vaults": [{**vault, **fields}]}))
        return ArchiveMetadata(path)

    eligible = write_archive("eligible.json")
    blocked = write_archive("blocked.json", risk="Blacklisted")
    expected = [(ChainId.hypercore, address)]
    assert curator.build_hyperliquid_vault_universe(vault_data_client=eligible) == expected

    # 2. Independent archives share selector parameters but own their cache entries.
    for archive, result in ((eligible, expected), (blocked, [])):
        digest = hashlib.sha256(archive.path.read_bytes()).hexdigest()
        cache_dir = tmp_path / "replay" / digest
        with curator.use_hyperliquid_vault_cache(cache_dir):
            assert curator.build_hyperliquid_vault_universe(vault_data_client=archive) == result
        assert len(list(cache_dir.glob("vault-universe-*.json"))) == 1

    # 3. Leaving the archive scope restores the shared cache and its original contents.
    assert curator.build_hyperliquid_vault_universe(vault_data_client=blocked) == expected
