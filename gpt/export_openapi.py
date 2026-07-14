"""Regenerate gpt/openapi.json from the live (or in-process) FastAPI app.

Usage:
    python gpt/export_openapi.py                              # in-process export
    python gpt/export_openapi.py https://your-deployment.example.com  # from a deployed URL
"""
from __future__ import annotations

import json
import sys
import urllib.request
from pathlib import Path

OUT_PATH = Path(__file__).resolve().parent / "openapi.json"


def export_in_process() -> dict:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    import os

    os.environ.setdefault("ARBITRAGE_OS_API_KEY", "export-only-placeholder-not-a-real-secret")
    from service.main import app

    return app.openapi()


def export_from_url(base_url: str) -> dict:
    with urllib.request.urlopen(f"{base_url.rstrip('/')}/openapi.json") as resp:
        return json.loads(resp.read())


def main() -> None:
    spec = export_from_url(sys.argv[1]) if len(sys.argv) > 1 else export_in_process()
    OUT_PATH.write_text(json.dumps(spec, indent=2, sort_keys=True), encoding="utf-8")
    print(f"wrote {OUT_PATH} ({len(spec.get('paths', {}))} paths)")


if __name__ == "__main__":
    main()
