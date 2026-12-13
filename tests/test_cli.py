from unittest.mock import AsyncMock, patch

from core.llm_client import LLMResult
from main import parse_args, run


async def test_run_success(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test-key-1234567890")
    monkeypatch.chdir(tmp_path)  # logs/ и кэш во временной папке, .env не подхватится
    with patch("main.LLMClient") as cls:
        cls.return_value.chat = AsyncMock(return_value=LLMResult(
            success=True, data="answer", model="m",
        ))
        code = await run(parse_args(["hello"]))
    assert code == 0
    assert "answer" in capsys.readouterr().out


async def test_run_no_keys(monkeypatch, tmp_path, capsys):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.chdir(tmp_path)
    code = await run(parse_args(["hi"]))
    assert code == 1


async def test_run_llm_error(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test-key-1234567890")
    monkeypatch.chdir(tmp_path)
    with patch("main.LLMClient") as cls:
        cls.return_value.chat = AsyncMock(return_value=LLMResult(
            success=False, error_message="down",
        ))
        code = await run(parse_args(["hello"]))
    assert code == 1
