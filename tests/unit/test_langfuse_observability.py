"""Unit tests for non-critical Langfuse observability and Groq assistant tracing."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

from fastapi.testclient import TestClient

from backend.app.main import app
from backend.app.observability import langfuse_client as lf_mod


def test_langfuse_disabled_when_credentials_missing(monkeypatch):
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)
    monkeypatch.setenv("LANGFUSE_ENABLED", "true")
    lf_mod.reset_langfuse_client()

    assert lf_mod.is_langfuse_configured() is False
    assert lf_mod.get_langfuse_client() is None

    # Spans and flush must be safe no-ops
    with lf_mod.observe_span("test.noop") as span:
        assert span is None
        lf_mod.safe_update_span(span, metadata={"x": 1})
    lf_mod.flush_traces()


def test_langfuse_creates_client_when_configured_and_sanitizes_secrets(monkeypatch):
    monkeypatch.setenv("LANGFUSE_ENABLED", "true")
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-lf-test-123")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-lf-secret-xyz")
    monkeypatch.setenv("LANGFUSE_HOST", "https://cloud.langfuse.com")
    lf_mod.reset_langfuse_client()

    mock_span = MagicMock()
    mock_cm = MagicMock()
    mock_cm.__enter__.return_value = mock_span
    mock_cm.__exit__.return_value = False
    mock_instance = MagicMock()
    mock_instance.start_as_current_observation.return_value = mock_cm

    with patch("langfuse.Langfuse", return_value=mock_instance) as mock_cls:
        client = lf_mod.get_langfuse_client()
        assert client is mock_instance
        mock_cls.assert_called_once()

        with lf_mod.observe_span(
            "test.span",
            metadata={"customer_id": "CUST_0001", "api_key": "secret-leak", "location": "NYC"},
        ) as span:
            lf_mod.safe_update_span(span, metadata={"decision_id": "DEC_1"})

        call_kwargs = mock_instance.start_as_current_observation.call_args.kwargs
        assert call_kwargs["metadata"] == {"customer_id": "CUST_0001"}
        mock_span.update.assert_called_once()

    lf_mod.reset_langfuse_client()


def test_langfuse_exceptions_never_break_execution(monkeypatch):
    monkeypatch.setenv("LANGFUSE_ENABLED", "true")
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-lf-test")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-lf-test")
    lf_mod.reset_langfuse_client()

    mock_instance = MagicMock()
    mock_instance.start_as_current_observation.side_effect = RuntimeError("Langfuse down")
    mock_instance.flush.side_effect = RuntimeError("Flush failed")

    with patch("langfuse.Langfuse", return_value=mock_instance):
        with lf_mod.observe_span("failing.span") as span:
            assert span is None
            result = 42
        lf_mod.flush_traces()

    assert result == 42
    lf_mod.reset_langfuse_client()


def test_assistant_chat_traces_llm_without_leaking_credentials(monkeypatch):
    monkeypatch.setenv("LANGFUSE_ENABLED", "true")
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-lf-test")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-lf-secret-do-not-leak")
    lf_mod.reset_langfuse_client()

    mock_span = MagicMock()
    mock_cm = MagicMock()
    mock_cm.__enter__.return_value = mock_span
    mock_cm.__exit__.return_value = False
    mock_lf = MagicMock()
    mock_lf.start_as_current_observation.return_value = mock_cm

    mock_http_resp = MagicMock()
    mock_http_resp.raise_for_status = MagicMock()
    mock_http_resp.json.return_value = {
        "choices": [{"message": {"content": "PROD_A is recommended due to high margin."}}],
        "usage": {"prompt_tokens": 120, "completion_tokens": 18, "total_tokens": 138},
    }

    mock_http_client = AsyncMock()
    mock_http_client.__aenter__.return_value = mock_http_client
    mock_http_client.__aexit__.return_value = False
    mock_http_client.post.return_value = mock_http_resp

    with (
        patch("backend.app.api.routes.assistant._groq_config", return_value=("gsk_secret_key", "https://api.groq.com/openai/v1")),
        patch("backend.app.api.routes.assistant.httpx.AsyncClient", return_value=mock_http_client),
        patch("langfuse.Langfuse", return_value=mock_lf),
    ):
        client = TestClient(app)
        resp = client.post(
            "/api/v1/assistant/chat",
            json={"question": "Why PROD_A?", "context": {"selected_product_id": "PROD_A"}},
        )

    assert resp.status_code == 200
    assert "PROD_A" in resp.json()["answer"]
    mock_span.update.assert_called_once()
    update_kwargs = mock_span.update.call_args.kwargs
    assert update_kwargs["usage_details"] == {"input": 120, "output": 18, "total": 138}
    assert "gsk_secret_key" not in str(update_kwargs)
    assert "sk-lf-secret-do-not-leak" not in str(update_kwargs)
    lf_mod.reset_langfuse_client()

