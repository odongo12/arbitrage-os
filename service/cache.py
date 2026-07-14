"""Content-addressed cache — the only layer that guarantees byte-identical
output (Custom_GPT_Enhancer_Spec_v6.pdf section 3, Layer 3). Every other
layer (schema-constrained/template generation) reduces variance; this cache
is what makes repeated identical calls return provably identical bytes.

v6 addition: cache_key() folds in adapter_rev, because two identical
prompts against different LoRA adapters are different computations
(section 3, "The correct one-line claim (v6)"). Swapping the active
adapter therefore opens a new key space instead of corrupting old answers.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
from pathlib import Path
from typing import Any


def canonical_hash(payload: dict[str, Any]) -> str:
    canon = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canon.encode("utf-8")).hexdigest()


def cache_key(
    *,
    base_rev: str,
    adapter_rev: str | None,
    endpoint: str,
    payload: dict[str, Any],
    schema_version: str = "v1",
) -> str:
    """Canonical cache key per spec section 3, Layer 3's cache_key() sketch."""
    return canonical_hash(
        {
            "base_rev": base_rev,
            "adapter_rev": adapter_rev or "none",
            "endpoint": endpoint,
            "payload": payload,
            "schema": schema_version,
        }
    )


class ContentAddressedCache:
    """Disk-backed cache keyed on sha256(canonicalized request). Thread-safe."""

    def __init__(self, cache_dir: str | Path):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._hits = 0
        self._misses = 0

    def _path(self, key: str) -> Path:
        return self.cache_dir / f"{key}.json"

    def get(self, key: str) -> dict[str, Any] | None:
        path = self._path(key)
        with self._lock:
            if path.exists():
                self._hits += 1
                return json.loads(path.read_text(encoding="utf-8"))
            self._misses += 1
            return None

    def put(self, key: str, value: dict[str, Any]) -> None:
        path = self._path(key)
        tmp = path.with_suffix(".tmp")
        with self._lock:
            tmp.write_text(json.dumps(value, sort_keys=True), encoding="utf-8")
            os.replace(tmp, path)

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "hits": self._hits,
                "misses": self._misses,
                "entries": sum(1 for _ in self.cache_dir.glob("*.json")),
            }


def atomic_write_json(path: str | Path, value: Any) -> None:
    """Shared atomic-write helper (tmp + os.replace) reused by vault.py and
    adapters.py so every mutating write in this service follows the same
    non-destructive pattern as the cache above."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp, path)
