"""Сведения о коде и окружении: чистота рабочего дерева, коммит, версии.

Правила, п. 4.3: итоговый запуск начинается только из закоммиченного кода.
"""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

_GIT_EXE: str | None = None

_WINDOWS_DEFAULTS = (
    r"C:\Program Files\Git\cmd\git.exe",
    r"C:\Program Files (x86)\Git\cmd\git.exe",
    r"C:\Program Files\Git\bin\git.exe",
)


class GitError(RuntimeError):
    """Git недоступен или каталог не является репозиторием."""


class DirtyTreeError(RuntimeError):
    """В рабочем дереве есть незакоммиченные изменения."""


def git_executable() -> str:
    """Ищет git в PATH, затем в стандартных каталогах установки.

    Сразу после установки Git каталог установки может ещё не попасть в PATH
    уже запущенного процесса, поэтому запасной поиск обязателен.
    """
    global _GIT_EXE
    if _GIT_EXE:
        return _GIT_EXE
    exe = shutil.which("git")
    if exe:
        _GIT_EXE = exe
    else:
        for candidate in _WINDOWS_DEFAULTS:
            if Path(candidate).is_file():
                _GIT_EXE = candidate
                break
    if not _GIT_EXE:
        raise GitError(
            "git не найден ни в PATH, ни в стандартных каталогах установки — "
            "итоговый запуск невозможен (Правила, п. 4.3)"
        )
    os.environ.setdefault("GIT_PYTHON_GIT_EXECUTABLE", _GIT_EXE)
    return _GIT_EXE


def repo_root(start: str | Path | None = None) -> Path:
    """Ищет каталог с .git вверх от start (по умолчанию — текущий)."""
    current = Path(start or Path.cwd()).resolve()
    for candidate in (current, *current.parents):
        if (candidate / ".git").exists():
            return candidate
    return current


def _git(root: Path, *args: str) -> str:
    try:
        proc = subprocess.run(
            [git_executable(), "-C", str(root), *args],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
    except FileNotFoundError as exc:  # git не установлен
        raise GitError("git не найден") from exc
    if proc.returncode != 0:
        message = (proc.stderr or proc.stdout).strip()
        if "not a git repository" in message.lower():
            raise GitError(f"{root} не является git-репозиторием")
        raise GitError(f"git {' '.join(args)} завершился с кодом {proc.returncode}: {message}")
    return proc.stdout


def status_porcelain(root: str | Path | None = None) -> str:
    """Вывод git status --porcelain (пустая строка — дерево чистое)."""
    return _git(Path(root or repo_root()), "status", "--porcelain").strip()


def commit_hash(root: str | Path | None = None) -> str:
    """Полный хеш HEAD (git rev-parse HEAD)."""
    return _git(Path(root or repo_root()), "rev-parse", "HEAD").strip()


def assert_clean_tree(root: str | Path | None = None) -> str:
    """Возвращает хеш коммита или падает с DirtyTreeError."""
    root = Path(root or repo_root())
    dirty = status_porcelain(root)
    if dirty:
        raise DirtyTreeError(
            "Есть незакоммиченные изменения — итоговый запуск невозможен.\n"
            "Закоммитьте код или запустите с флагом --allow-dirty (отладочный запуск):\n"
            + dirty
        )
    return commit_hash(root)

def versions() -> dict[str, str]:
    """Версии интерпретатора и библиотек, влияющих на результат.

    Набор зависит от лабораторной: в окружении ЛР4 нет torch и optuna, поэтому
    отсутствующие пакеты помечаются строкой «нет», а не роняют запись метаданных.
    """
    import importlib.metadata as metadata

    packages = (
        ("torch", "torch"), ("numpy", "numpy"), ("pandas", "pandas"),
        ("scikit_learn", "scikit-learn"), ("optuna", "optuna"),
        ("mlflow", "mlflow"), ("pyyaml", "PyYAML"), ("openai", "openai"),
        ("agentdojo", "agentdojo"),
    )
    out = {"python": sys.version.split()[0], "platform": platform.platform()}
    for key, dist in packages:
        try:
            out[key] = metadata.version(dist)
        except metadata.PackageNotFoundError:
            out[key] = "нет"
    return out
