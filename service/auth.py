"""Bearer-token auth dependency (Custom_GPT_Enhancer_Spec_v6.pdf section 8: Auth & secrets)."""
from __future__ import annotations

import os
import secrets

from fastapi import Header, HTTPException, status

_ENV_VAR = "ARBITRAGE_OS_API_KEY"


def _expected_key() -> str:
    key = os.environ.get(_ENV_VAR)
    if not key:
        raise RuntimeError(
            f"{_ENV_VAR} is not set. Generate one and set it as a Space/host "
            "secret before exposing this service — never hardcode it."
        )
    return key


async def require_bearer(
    authorization: str | None = Header(default=None, include_in_schema=False),
) -> None:
    if authorization is None or not authorization.startswith("Bearer "):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Missing Bearer token")
    token = authorization.removeprefix("Bearer ").strip()
    if not secrets.compare_digest(token, _expected_key()):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Invalid Bearer token")
