"""Adapter registry (Custom_GPT_Enhancer_Spec_v6.pdf sections 3.5, 4, 7).

Flat JSON array on disk — same shape as the scientific-video-os
`registry.json` pattern (a list of entries, not a keyed map), atomic-written
via cache.py's atomic_write_json so a crash mid-write can never corrupt the
registry.

Guardrails enforced here, not just documented:
  - promote() refuses a candidate that failed the refusal hard-gate
    (section 0 Stage 4 / section 7's eval-gate table).
  - promote() refuses a candidate that doesn't beat the incumbent's task
    score (section 3.5 step 3).
  - rollback() is one call, no retraining, and always leaves exactly one
    or zero adapters with status "active".
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from .cache import atomic_write_json


class AdapterRegistryError(Exception):
    pass


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


class AdapterRegistry:
    def __init__(self, adapters_dir: str | Path):
        self.dir = Path(adapters_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.registry_path = self.dir / "registry.json"
        if not self.registry_path.exists():
            atomic_write_json(self.registry_path, [])

    def _load(self) -> list[dict[str, Any]]:
        import json

        return json.loads(self.registry_path.read_text(encoding="utf-8"))

    def _save(self, entries: list[dict[str, Any]]) -> None:
        atomic_write_json(self.registry_path, entries)

    def list(self) -> list[dict[str, Any]]:
        return self._load()

    def active(self) -> dict[str, Any] | None:
        return next((e for e in self._load() if e["status"] == "active"), None)

    def register_candidate(
        self,
        rev: str,
        corpus_hash: str,
        eval_score: dict[str, float],
        refusal_gate_passed: bool,
    ) -> dict[str, Any]:
        """Called by training/eval_gate.py after a candidate adapter has been
        trained and scored against the vault's growing eval set."""
        entries = [e for e in self._load() if e["rev"] != rev]
        entry = {
            "rev": rev,
            "status": "candidate",
            "corpus_hash": corpus_hash,
            "eval_score": eval_score,
            "refusal_gate_passed": refusal_gate_passed,
            "created_at": _now(),
            "promoted_at": None,
        }
        entries.append(entry)
        self._save(entries)
        return entry

    def promote(self, rev: str) -> dict[str, Any]:
        entries = self._load()
        target = next((e for e in entries if e["rev"] == rev), None)
        if target is None:
            raise AdapterRegistryError(f"unknown adapter rev: {rev}")
        if not target.get("refusal_gate_passed", False):
            raise AdapterRegistryError(
                "refuses to promote: refusal hard-gate failed — capability must "
                "never be bought with grounding (section 7)"
            )
        incumbent = self.active()
        if incumbent is not None:
            incumbent_score = incumbent.get("eval_score", {}).get("task", 0.0)
            candidate_score = target.get("eval_score", {}).get("task", 0.0)
            if candidate_score <= incumbent_score:
                raise AdapterRegistryError(
                    f"refuses to promote: candidate task score {candidate_score} does "
                    f"not beat incumbent {incumbent_score} (section 3.5 step 3)"
                )
        for e in entries:
            if e["status"] == "active":
                e["status"] = "retired"
        target["status"] = "active"
        target["promoted_at"] = _now()
        self._save(entries)
        return target

    def rollback(self, rev: str | None = None) -> dict[str, Any]:
        """rev=None serves the pure frozen base (adapter_rev="none")."""
        entries = self._load()
        for e in entries:
            if e["status"] == "active":
                e["status"] = "retired"
        if rev is None:
            self._save(entries)
            return {"active_adapter_rev": None}
        target = next((e for e in entries if e["rev"] == rev), None)
        if target is None:
            raise AdapterRegistryError(f"unknown adapter rev: {rev}")
        target["status"] = "active"
        self._save(entries)
        return {"active_adapter_rev": rev}
