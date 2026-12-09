"""Configuration loading from environment variables and CLI overrides."""

from __future__ import annotations

import os
from dataclasses import dataclass

DEFAULT_RAGBOX_URL = "http://localhost:8080"
DEFAULT_TIMEOUT_SECONDS = 30.0
DEFAULT_EVAL_SOURCE = "eval"


@dataclass(frozen=True)
class EvalConfig:
    """Runtime configuration for connecting to a RAG in a Box server."""

    base_url: str
    token: str | None = None
    timeout_s: float = DEFAULT_TIMEOUT_SECONDS
    source: str = DEFAULT_EVAL_SOURCE


def load_config(
    base_url: str | None = None,
    token: str | None = None,
    timeout_s: float = DEFAULT_TIMEOUT_SECONDS,
    source: str = DEFAULT_EVAL_SOURCE,
) -> EvalConfig:
    """Build EvalConfig from explicit overrides or environment variables."""
    resolved_url = (base_url or os.environ.get("RAGBOX_URL") or DEFAULT_RAGBOX_URL).strip()
    resolved_url = resolved_url.rstrip("/")

    raw_token = token if token is not None else os.environ.get("RAGBOX_TOKEN")
    resolved_token = raw_token.strip() if raw_token and raw_token.strip() else None

    return EvalConfig(
        base_url=resolved_url,
        token=resolved_token,
        timeout_s=timeout_s,
        source=source,
    )
