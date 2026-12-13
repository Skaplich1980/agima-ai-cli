# core/llm_client.py
"""Универсальный LLM-клиент: плоская очередь fallback по роутерам/моделям."""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Any, Literal

from openai import (
    APIConnectionError,
    APIError,
    APITimeoutError,
    AsyncOpenAI,
    RateLimitError,
)

from core.config import Settings
from core.model_resolver import ModelResolver

JsonKind = Literal["object", "array"]


@dataclass
class LLMResult:
    success: bool
    data: Any = None
    error_message: str | None = None
    model: str | None = None
    router: str | None = None
    tokens_used: dict[str, int] | None = None


def extract_json(text: str, kind: JsonKind = "object") -> Any:
    """Вырезает JSON из ответа: защита от markdown-обёрток и текста вокруг."""
    open_ch, close_ch = ("{", "}") if kind == "object" else ("[", "]")
    start, end = text.find(open_ch), text.rfind(close_ch)
    if start == -1 or end <= start:
        raise ValueError(f"JSON {kind} not found in response")
    parsed = json.loads(text[start:end + 1])
    expected = dict if kind == "object" else list
    if not isinstance(parsed, expected):
        raise ValueError(f"Expected JSON {kind}, got {type(parsed).__name__}")
    return parsed


class LLMClient:
    def __init__(self, settings: Settings, logger: logging.Logger | None = None) -> None:
        self._settings = settings
        self._logger = logger or logging.getLogger(__name__)
        self._resolver = ModelResolver(settings)

    async def chat(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.2,
        max_tokens: int = 2000,
        json_kind: JsonKind | None = None,
    ) -> LLMResult:
        """json_kind=None → data=сырой текст; иначе распарсенный JSON."""
        queue = await self._resolver.get_execution_queue()
        if not queue:
            return LLMResult(
                success=False, error_message="Нет доступных моделей: проверь ключи в .env"
            )
        if self._settings.max_retries > 0:
            queue = queue[: self._settings.max_retries]

        last_error = "unknown"
        for config in queue:
            model, router = config["model_id"], config["router"]
            self._logger.info("LLM попытка: %s (%s)", model, router)
            headers: dict[str, str] = {}
            if router == "openrouter":
                headers = {
                    "HTTP-Referer": "https://github.com/Skaplich1980",
                    "X-Title": "AGIMA AI test task",
                }
            client = AsyncOpenAI(
                api_key=config["api_key"],
                base_url=config["base_url"],
                timeout=self._settings.llm_timeout,
                max_retries=0,  # retry управляем вручную: мгновенное переключение
                default_headers=headers,
            )
            try:
                response = await client.chat.completions.create(
                    model=model,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
                raw = response.choices[0].message.content or ""
                if not raw.strip():
                    raise ValueError("Пустой ответ модели")
                data = extract_json(raw, json_kind) if json_kind else raw
                return LLMResult(
                    success=True, data=data, model=model, router=router,
                    tokens_used=self._extract_tokens(response),
                )
            except RateLimitError as exc:
                last_error = f"rate limit: {exc}"
            except (APITimeoutError, APIConnectionError) as exc:
                last_error = f"network: {exc}"
            except APIError as exc:
                last_error = f"api: {exc}"
            except (json.JSONDecodeError, ValueError) as exc:
                last_error = f"parse: {exc}"
            finally:
                await client.close()  # не течём httpx-соединениями
            self._logger.warning(
                "%s (%s): %s — следующая конфигурация", model, router, last_error
            )

        return LLMResult(
            success=False,
            error_message=f"Все конфигурации недоступны. Последняя ошибка: {last_error}",
        )

    @staticmethod
    def _extract_tokens(response: Any) -> dict[str, int] | None:
        usage = getattr(response, "usage", None)
        if usage is None:
            return None
        try:
            return {
                "input": int(getattr(usage, "prompt_tokens", 0) or 0),
                "output": int(getattr(usage, "completion_tokens", 0) or 0),
            }
        except (TypeError, ValueError):
            return None
