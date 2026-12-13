from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from openai import APIError, APITimeoutError, RateLimitError

from core.llm_client import LLMClient, extract_json


@pytest.fixture
def client(settings):
    return LLMClient(settings, logger=MagicMock())


@pytest.fixture
def queue():
    return [
        {"router": "openrouter", "model_id": "nvidia/nemotron-3-ultra-550b-a55b:free",
         "base_url": "https://openrouter.ai/api/v1", "api_key": "k1", "priority_rank": 0},
        {"router": "openrouter", "model_id": "google/gemma-4-31b-it:free",
         "base_url": "https://openrouter.ai/api/v1", "api_key": "k2", "priority_rank": 1},
    ]


def _mock_response(content: str = '{"ok": true}') -> MagicMock:
    response = MagicMock()
    response.choices = [MagicMock()]
    response.choices[0].message.content = content
    response.usage.prompt_tokens = 10
    response.usage.completion_tokens = 5
    return response


def _patch_openai(create: AsyncMock):
    """AsyncOpenAI-класс с моком: create + обязательный awaitable close()."""
    instance = MagicMock()
    instance.chat.completions.create = create
    instance.close = AsyncMock()
    return patch("core.llm_client.AsyncOpenAI", return_value=instance)


def _http_request() -> httpx.Request:
    return httpx.Request("POST", "https://api.test/v1/chat/completions")


def _rate_limit() -> RateLimitError:
    return RateLimitError(
        "rate limit", response=httpx.Response(429, request=_http_request()), body=None
    )


class TestExtractJson:
    def test_markdown_fence(self):
        assert extract_json('```json\n{"a": 1}\n```') == {"a": 1}

    def test_array(self):
        assert extract_json('text [ {"step": 1} ] tail', "array") == [{"step": 1}]

    def test_wrong_type_raises(self):
        with pytest.raises(ValueError):
            extract_json("[1, 2]", "object")

    def test_no_json_raises(self):
        with pytest.raises(ValueError):
            extract_json("no json here")


class TestFallback:
    async def test_first_config_succeeds(self, client, queue):
        create = AsyncMock(return_value=_mock_response())
        with patch.object(client._resolver, "get_execution_queue", new=AsyncMock(return_value=queue)):
            with _patch_openai(create):
                result = await client.chat("sys", "user", json_kind="object")
        assert result.success is True
        assert result.data == {"ok": True}
        assert result.model == "nvidia/nemotron-3-ultra-550b-a55b:free"
        assert create.await_count == 1

    async def test_openrouter_headers_sent(self, client, queue):
        """Регрессия бага №1: default_headers реально передаётся в AsyncOpenAI."""
        create = AsyncMock(return_value=_mock_response())
        with patch.object(client._resolver, "get_execution_queue", new=AsyncMock(return_value=queue)):
            with _patch_openai(create) as mock_cls:
                await client.chat("sys", "user", json_kind="object")
        kwargs = mock_cls.call_args.kwargs
        assert "HTTP-Referer" in kwargs["default_headers"]
        assert kwargs["max_retries"] == 0

    async def test_rate_limit_fallback(self, client, queue):
        create = AsyncMock(side_effect=[_rate_limit(), _mock_response()])
        with patch.object(client._resolver, "get_execution_queue", new=AsyncMock(return_value=queue)):
            with _patch_openai(create):
                result = await client.chat("sys", "user", json_kind="object")
        assert result.success is True
        assert result.router == "openrouter"
        assert result.model == "google/gemma-4-31b-it:free"
        assert create.await_count == 2

    async def test_timeout_fallback(self, client, queue):
        create = AsyncMock(side_effect=[APITimeoutError(request=_http_request()), _mock_response()])
        with patch.object(client._resolver, "get_execution_queue", new=AsyncMock(return_value=queue)):
            with _patch_openai(create):
                result = await client.chat("sys", "user", json_kind="object")
        assert result.success is True
        assert result.router == "openrouter"
        assert result.model == "google/gemma-4-31b-it:free"

    async def test_404_fallback(self, client, queue):
        create = AsyncMock(side_effect=[
            APIError("model_not_found", request=_http_request(), body=None),
            _mock_response(),
        ])
        with patch.object(client._resolver, "get_execution_queue", new=AsyncMock(return_value=queue)):
            with _patch_openai(create):
                result = await client.chat("sys", "user", json_kind="object")
        assert result.success is True
        assert result.model == "google/gemma-4-31b-it:free"

    async def test_invalid_json_fallback(self, client, queue):
        create = AsyncMock(side_effect=[_mock_response("not json"), _mock_response()])
        with patch.object(client._resolver, "get_execution_queue", new=AsyncMock(return_value=queue)):
            with _patch_openai(create):
                result = await client.chat("sys", "user", json_kind="object")
        assert result.success is True
        assert result.model == "google/gemma-4-31b-it:free"
        assert create.await_count == 2

    async def test_all_fail(self, client, queue):
        create = AsyncMock(side_effect=_rate_limit())
        with patch.object(client._resolver, "get_execution_queue", new=AsyncMock(return_value=queue)):
            with _patch_openai(create):
                result = await client.chat("sys", "user", json_kind="object")
        assert result.success is False
        assert "Все конфигурации недоступны" in result.error_message

    async def test_no_queue(self, client):
        with patch.object(client._resolver, "get_execution_queue", new=AsyncMock(return_value=[])):
            result = await client.chat("sys", "user")
        assert result.success is False

    async def test_text_mode(self, client, queue):
        create = AsyncMock(return_value=_mock_response("plain answer"))
        with patch.object(client._resolver, "get_execution_queue", new=AsyncMock(return_value=queue)):
            with _patch_openai(create):
                result = await client.chat("sys", "user")
        assert result.success is True
        assert result.data == "plain answer"
