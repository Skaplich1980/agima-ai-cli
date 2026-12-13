# main.py
"""CLI: python main.py "текст" [--json] [--system "..."]"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

from core.config import Settings
from core.llm_client import LLMClient
from core.logger_setup import (
    create_run_directory,
    emit_structured_event,
    setup_agent_logger,
)

DEFAULT_SYSTEM = "You are a helpful assistant. Answer concisely."
JSON_SYSTEM = (
    'Return ONLY a JSON object with keys "summary" (string) and '
    '"keywords" (array of strings). No markdown.'
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="LLM CLI (OpenRouter free-модели)")
    parser.add_argument("text", help="Текст задачи/запроса")
    parser.add_argument("--system", default=None, help="Свой system-промт")
    parser.add_argument("--json", action="store_true", help="Structured JSON-ответ")
    parser.add_argument("--max-tokens", type=int, default=1000)
    return parser.parse_args(argv)


async def run(args: argparse.Namespace) -> int:
    settings = Settings()
    run_paths = create_run_directory(Path("logs"))
    logger = setup_agent_logger("cli", "cli", "llm-client", run_paths, settings.log_level)

    if not settings.llm_available:
        print("LLM не настроен: заполни OPENROUTER_API_KEY в .env", file=sys.stderr)
        return 1

    system = args.system or (JSON_SYSTEM if args.json else DEFAULT_SYSTEM)
    client = LLMClient(settings, logger)
    result = await client.chat(
        system_prompt=system,
        user_prompt=args.text,
        max_tokens=args.max_tokens,
        json_kind="object" if args.json else None,
    )
    emit_structured_event(
        logger, "cli_request", "cli", result.model or "-", result.success,
        tokens_used=result.tokens_used, error=result.error_message,
    )
    if not result.success:
        print(f"Ошибка: {result.error_message}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(result.data, ensure_ascii=False, indent=2))
    else:
        print(result.data)
    print(f"\n[model: {result.model}]", file=sys.stderr)
    return 0


def main(argv: list[str] | None = None) -> int:
    # Windows-консоль может быть cp866 — не падаем на кириллице
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, OSError):
            pass
    args = parse_args(argv)
    try:
        return asyncio.run(run(args))
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
