# agima-ai-cli

Каркас CLI-приложения с LLM: универсальный клиент с fallback по бесплатным
моделям OpenRouter. Веб-фреймворка нет.

## Стек
Python 3.12+, Pydantic v2, openai (AsyncOpenAI), httpx, pytest.

## Быстрый старт (Windows)
```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt -r requirements-dev.txt
copy .env.example .env   # впиши OPENROUTER_API_KEY
python main.py "Объясни разницу между list и tuple"
```
Без ключа приложение стартует и сообщает, что LLM не настроен (код возврата 1).

## Использование
```powershell
python main.py "текст запроса"
python main.py "Проанализируй текст: ..." --json
python main.py "..." --system "Отвечай только по-русски"
python main.py "..." --max-tokens 500
```
Код возврата: 0 — успех, 1 — ошибка, 130 — Ctrl+C. Логи: `logs/run_*/`.

## Тесты
```powershell
pytest          # unit: моки, без сети
pytest -m llm   # smoke: реальный запрос (нужен ключ в .env)
```

## Почему OpenRouter и бесплатные модели
- Доступно из Беларуси без иностранных карт: free-модели, оплата не требуется.
- Плоская очередь fallback: при RateLimit / Timeout / 404 / невалидном JSON —
  мгновенное переключение на следующую модель, без ожидания и retry-пауз.
- Автоподбор актуальных free-моделей через `/models` (суффикс `:free` или pricing=0),
  кэш на 7 дней, приоритет по ключевым словам.
- Сверка fallback-списка моделей: `python -m scripts.check_models`.

## Структура
- `core/` — config (pydantic-settings), логи (run-директория + JSONL-трейс),
  model_resolver, openrouter_utils, llm_client, agnes (опциональный CLI-агент)
- `main.py` — argparse + asyncio, тот же LLM-клиент
- `tests/` — unit + smoke (`@pytest.mark.llm`)
- `scripts/` — сверка free-моделей с живым API

## Ограничения
- `KNOWN_FREE_MODELS` — резервный список, ID быстро устаревают; основной путь — живой `/models`.
- Секреты только в `.env` (в git — `.env.example`).
