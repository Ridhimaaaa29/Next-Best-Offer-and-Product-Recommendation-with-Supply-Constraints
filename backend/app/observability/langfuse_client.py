"""Non-critical Langfuse observability integration (Langfuse SDK v5+).

All tracing helpers are strictly fail-safe: missing credentials, disabled flags,
network timeouts, or SDK exceptions never interrupt recommendation or assistant
execution, and secret keys are never logged.
"""

from __future__ import annotations

import logging
import os
import threading
from contextlib import contextmanager
from typing import Any, Iterator

from backend.app.config import settings

logger = logging.getLogger("nbo.observability.langfuse")

_CLIENT_LOCK = threading.Lock()
_CACHED_CLIENT: Any = None
_CACHED_KEY: tuple[Any, ...] | None = None

_SENSITIVE_KEY_MARKERS = (
    "api_key",
    "secret",
    "password",
    "token",
    "database_url",
    "db_url",
    "authorization",
    "location",
    "age_group",
    "email",
    "phone",
)


def _is_enabled_flag() -> bool:
    env_val = os.getenv("LANGFUSE_ENABLED")
    if env_val is not None:
        return env_val.strip().lower() in ("true", "1", "yes")
    return bool(getattr(settings, "langfuse_enabled", True))


def _resolve_config() -> tuple[bool, str | None, str | None, str]:
    enabled = _is_enabled_flag()
    public_key = (
        os.getenv("LANGFUSE_PUBLIC_KEY")
        or getattr(settings, "langfuse_public_key", None)
        or ""
    ).strip() or None
    secret_key = (
        os.getenv("LANGFUSE_SECRET_KEY")
        or getattr(settings, "langfuse_secret_key", None)
        or ""
    ).strip() or None
    host = (
        os.getenv("LANGFUSE_HOST")
        or getattr(settings, "langfuse_host", None)
        or "https://cloud.langfuse.com"
    ).strip()
    return enabled, public_key, secret_key, host


def is_langfuse_configured() -> bool:
    """Return True when Langfuse is enabled and both public & secret keys exist."""
    enabled, public_key, secret_key, _ = _resolve_config()
    return bool(enabled and public_key and secret_key)


def should_trace_prompts() -> bool:
    """Return True when prompt/response body capture is explicitly enabled."""
    env_val = os.getenv("LANGFUSE_TRACE_PROMPTS")
    if env_val is not None:
        return env_val.strip().lower() in ("true", "1", "yes")
    return bool(getattr(settings, "langfuse_trace_prompts", False))


def sanitize_trace_data(value: Any) -> Any:
    """Strip sensitive keys and unnecessary PII before sending metadata to Langfuse."""
    if isinstance(value, dict):
        cleaned: dict[str, Any] = {}
        for k, v in value.items():
            key_lower = str(k).lower()
            if any(marker in key_lower for marker in _SENSITIVE_KEY_MARKERS):
                continue
            cleaned[k] = sanitize_trace_data(v)
        return cleaned
    if isinstance(value, list):
        return [sanitize_trace_data(item) for item in value]
    return value


def reset_langfuse_client() -> None:
    """Reset the cached Langfuse client (intended for unit tests)."""
    global _CACHED_CLIENT, _CACHED_KEY
    with _CLIENT_LOCK:
        _CACHED_CLIENT = None
        _CACHED_KEY = None


def get_langfuse_client() -> Any | None:
    """Lazily initialize and return a shared Langfuse client, or None if disabled/unavailable."""
    global _CACHED_CLIENT, _CACHED_KEY
    enabled, public_key, secret_key, host = _resolve_config()
    if not enabled or not public_key or not secret_key:
        return None

    cfg_key = (public_key, host)
    with _CLIENT_LOCK:
        if _CACHED_CLIENT is not None and _CACHED_KEY == cfg_key:
            return _CACHED_CLIENT
        try:
            from langfuse import Langfuse

            _CACHED_CLIENT = Langfuse(
                public_key=public_key,
                secret_key=secret_key,
                host=host,
                environment=getattr(settings, "app_env", "local"),
                release=getattr(settings, "app_version", "1.0.0"),
            )
            _CACHED_KEY = cfg_key
            return _CACHED_CLIENT
        except Exception as exc:
            logger.warning("Langfuse initialization skipped: %s", type(exc).__name__)
            _CACHED_CLIENT = None
            _CACHED_KEY = None
            return None


@contextmanager
def trace_context_attributes(
    *,
    trace_name: str | None = None,
    user_id: str | None = None,
    session_id: str | None = None,
    metadata: dict[str, Any] | None = None,
    tags: list[str] | None = None,
) -> Iterator[None]:
    """Safely propagate Langfuse trace attributes across nested observations."""
    client = get_langfuse_client()
    if client is None:
        yield
        return

    try:
        from langfuse import propagate_attributes

        safe_meta = (
            {str(k): str(v) for k, v in sanitize_trace_data(metadata).items()}
            if metadata
            else None
        )
        cm = propagate_attributes(
            trace_name=trace_name,
            user_id=user_id,
            session_id=session_id,
            metadata=safe_meta,
            tags=tags,
        )
        cm.__enter__()
    except Exception as exc:
        logger.debug("Langfuse propagate_attributes skipped: %s", type(exc).__name__)
        yield
        return

    try:
        yield
    finally:
        try:
            cm.__exit__(None, None, None)
        except Exception:
            pass


@contextmanager
def observe_span(
    name: str,
    *,
    as_type: str = "span",
    input_data: Any | None = None,
    metadata: dict[str, Any] | None = None,
) -> Iterator[Any | None]:
    """Fail-safe context manager wrapping Langfuse `start_as_current_observation`."""
    client = get_langfuse_client()
    if client is None:
        yield None
        return

    cm = None
    span = None
    try:
        cm = client.start_as_current_observation(
            name=name,
            as_type=as_type,
            input=sanitize_trace_data(input_data) if input_data is not None else None,
            metadata=sanitize_trace_data(metadata) if metadata is not None else None,
        )
        span = cm.__enter__()
    except Exception as exc:
        logger.debug("Langfuse span '%s' start skipped: %s", name, type(exc).__name__)
        yield None
        return

    try:
        yield span
    except Exception as exc:
        safe_update_span(
            span,
            level="ERROR",
            status_message=type(exc).__name__,
            metadata={"error_type": type(exc).__name__},
        )
        raise
    finally:
        if cm is not None:
            try:
                cm.__exit__(None, None, None)
            except Exception:
                pass


def safe_update_span(
    span: Any | None,
    *,
    output: Any | None = None,
    metadata: dict[str, Any] | None = None,
    level: str | None = None,
    status_message: str | None = None,
    usage_details: dict[str, int] | None = None,
    model: str | None = None,
) -> None:
    """Update a Langfuse observation without ever raising an exception."""
    if span is None:
        return
    try:
        kwargs: dict[str, Any] = {}
        if output is not None:
            kwargs["output"] = sanitize_trace_data(output)
        if metadata is not None:
            kwargs["metadata"] = sanitize_trace_data(metadata)
        if level is not None:
            kwargs["level"] = level
        if status_message is not None:
            kwargs["status_message"] = status_message
        if usage_details is not None:
            kwargs["usage_details"] = usage_details
        if model is not None:
            kwargs["model"] = model
        if kwargs:
            span.update(**kwargs)
    except Exception as exc:
        logger.debug("Langfuse span update skipped: %s", type(exc).__name__)


def flush_traces() -> None:
    """Best-effort flush of buffered Langfuse spans."""
    client = get_langfuse_client()
    if client is None:
        return
    try:
        client.flush()
    except Exception as exc:
        logger.debug("Langfuse flush skipped: %s", type(exc).__name__)


def shutdown_traces() -> None:
    """Best-effort shutdown of the cached Langfuse client."""
    client = get_langfuse_client()
    if client is None:
        return
    try:
        client.shutdown()
    except Exception as exc:
        logger.debug("Langfuse shutdown skipped: %s", type(exc).__name__)

