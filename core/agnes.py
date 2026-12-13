# core/agnes.py
"""Опциональный исполнитель через Agnes CLI. Подключается, если задание про агентов."""
from __future__ import annotations

import asyncio
import logging
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

from core.config import Settings
from core.llm_client import LLMResult

PROMPT_LENGTH_LIMIT = 7000  # лимит CLI Windows ~8191, с запасом


class AgnesExecutor:
    def __init__(self, settings: Settings, logger: logging.Logger | None = None) -> None:
        self._settings = settings
        self._logger = logger or logging.getLogger(__name__)

    async def execute(
        self,
        task: str,
        project_path: Path,
        target_files: list[str] | None = None,
        backups_dir: Path | None = None,
    ) -> LLMResult:
        if not self._settings.agnes_api_key:
            return LLMResult(success=False, error_message="AGNES_API_KEY не задан")
        target_files = target_files or []
        if backups_dir is not None:
            self._backup_files(project_path, target_files, backups_dir)

        # Длинный промт — через stdin, короткий — позиционным аргументом
        if len(task) > PROMPT_LENGTH_LIMIT:
            cmd = [self._settings.agnes_cli_path, "run",
                   "--model", self._settings.agnes_model, "--auto"]
            stdin_data: str | None = task
        else:
            cmd = [self._settings.agnes_cli_path, "run", task,
                   "--model", self._settings.agnes_model, "--auto"]
            stdin_data = None

        env = os.environ.copy()
        env["AGNES_API_KEY"] = self._settings.agnes_api_key

        def _run() -> subprocess.CompletedProcess:
            return subprocess.run(
                cmd, cwd=str(project_path), capture_output=True, text=True,
                env=env, timeout=self._settings.agnes_timeout,
                encoding="utf-8", errors="replace", input=stdin_data,
            )

        try:
            result = await asyncio.get_running_loop().run_in_executor(None, _run)
        except FileNotFoundError:
            return LLMResult(
                success=False,
                error_message=f"Agnes не найден: {self._settings.agnes_cli_path}",
            )
        except subprocess.TimeoutExpired as exc:
            return LLMResult(
                success=False,
                data={"stdout": self._coerce(exc.stdout), "stderr": self._coerce(exc.stderr)},
                error_message=f"timeout {self._settings.agnes_timeout}s",
            )
        except OSError as exc:
            return LLMResult(success=False, error_message=f"OS error: {exc}")

        data = {"stdout": result.stdout, "stderr": result.stderr, "returncode": result.returncode}
        if result.returncode == 0:
            return LLMResult(success=True, data=data, model=self._settings.agnes_model)
        return LLMResult(
            success=False, data=data,
            error_message=f"code {result.returncode}: {result.stderr.strip()[:300]}",
        )

    def _backup_files(
        self, project_path: Path, target_files: list[str], backups_dir: Path
    ) -> None:
        try:
            backups_dir.mkdir(parents=True, exist_ok=True)
            project_resolved = project_path.resolve()
            for rel in target_files:
                src = project_path / rel
                # Защита от path traversal: файл строго внутри проекта
                if not src.resolve().is_relative_to(project_resolved):
                    self._logger.warning("Пропуск '%s': вне проекта", rel)
                    continue
                if not src.is_file():
                    continue
                dst = backups_dir / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
        except OSError as exc:
            self._logger.warning("Сбой бэкапа: %s", exc)

    @staticmethod
    def _coerce(value: Any) -> str:
        if value is None:
            return ""
        if isinstance(value, bytes):
            return value.decode("utf-8", errors="replace")
        return str(value)
