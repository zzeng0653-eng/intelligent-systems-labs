"""Обёртка над MLflow: единое хранилище sqlite:///mlflow.db (Правила, п. 4.4)."""

from __future__ import annotations

import os
from contextlib import contextmanager
from pathlib import Path

TRACKING_URI = "sqlite:///mlflow.db"
EXPERIMENT = "lr0"

_INITIALIZED = False


def init_tracking(project_root: str | Path | None = None) -> None:
    """Направляет MLflow в mlflow.db каталога проекта (а не в ./mlruns).

    Повторный вызов безопасен: активный запуск не должен менять эксперимент.
    """
    global _INITIALIZED
    if _INITIALIZED:
        return
    import logging

    import mlflow

    # MLflow ищет git для тегов; подскажем путь, если его нет в PATH.
    os.environ.setdefault("GIT_PYTHON_REFRESH", "quiet")
    try:
        from .gitmeta import git_executable

        os.environ.setdefault("GIT_PYTHON_GIT_EXECUTABLE", git_executable())
    except Exception:  # noqa: BLE001 — без git теги проставит сам каркас
        pass
    logging.getLogger("mlflow").setLevel(logging.ERROR)

    from mlflow.tracking import MlflowClient

    root = Path(project_root or Path.cwd()).resolve()
    mlflow.set_tracking_uri(f"sqlite:///{(root / 'mlflow.db').as_posix()}")

    client = MlflowClient()
    if client.get_experiment_by_name(EXPERIMENT) is None:
        client.create_experiment(
            EXPERIMENT,
            artifact_location=(root / "mlartifacts").as_uri(),
        )
    mlflow.set_experiment(EXPERIMENT)
    _INITIALIZED = True


@contextmanager
def start_run(*, run_name: str, nested: bool = False, tags: dict | None = None):
    """Открывает запись MLflow. Идентификатор записи выдаёт сам MLflow."""
    import mlflow

    with mlflow.start_run(run_name=run_name, nested=nested, tags=tags or {}) as run:
        yield mlflow, run.info.run_id
