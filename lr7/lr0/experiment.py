"""Один запуск: обучение, оценка, каталог запуска, MLflow (Правила, п. 4.2; работа, п. 3.3).

Одна и та же функция обучения используется и обычным запуском (train.py),
и функцией цели Optuna (search.py): объект опытов не дублируется.
"""

from __future__ import annotations

import contextlib
import copy
import csv
import math
import os
import platform
import random
import re
import secrets
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from . import config as config_mod
from . import data as data_mod
from . import gitmeta, runio, tracking
from .model import build_model
from .runio import HISTORY_COLUMNS, PRED_COLUMNS, write_json


class StopExperiment(Exception):
    """Досрочная остановка по внешнему требованию, например прунером Optuna."""

    def __init__(self, status: str = "pruned") -> None:
        super().__init__(status)
        self.status = status


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def make_run_id(series: str) -> str:
    """Уникальный идентификатор запуска: время (UTC) + серия + случайных 3 байта."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    slug = re.sub(r"[^A-Za-z0-9_.-]+", "-", series).strip("-") or "run"
    return f"{stamp}_{slug}_{secrets.token_hex(3)}"


def seed_everything(seed: int, num_threads: int) -> None:
    """Фиксирует все источники случайности (п. 3.2 работы)."""
    os.environ["OMP_NUM_THREADS"] = str(num_threads)
    os.environ["MKL_NUM_THREADS"] = str(num_threads)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(int(num_threads))
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass  # уже инициализировано в этом процессе


def preflight(cfg: dict[str, Any], *, final: bool, project_root: str | Path | None = None) -> dict[str, Any]:
    """Проверки до обучения: конфигурация, данные, манифест, чистота рабочего дерева."""
    root = Path(project_root or Path.cwd()).resolve()
    cfg = copy.deepcopy(cfg)
    config_mod.validate(cfg)

    split_path = root / cfg["data"]["split_path"]
    manifest_path = root / cfg["data"]["manifest_path"]
    if not split_path.is_file():
        raise data_mod.DataError(
            f"файл разбиения не найден: {split_path}. Соберите данные: python scripts/build_data.py"
        )
    manifest = data_mod.load_manifest(manifest_path)
    data_mod.verify_manifest_against_split(manifest, split_path)

    info: dict[str, Any] = {
        "split_sha256": data_mod.sha256_file(split_path),
        "manifest_datasets": sorted(manifest["datasets"]),
        "dirty": "",
        "commit": None,
    }
    try:
        info["dirty"] = gitmeta.status_porcelain(root)
        if final:
            info["commit"] = gitmeta.assert_clean_tree(root)
        else:
            try:
                info["commit"] = gitmeta.commit_hash(root)
            except gitmeta.GitError:
                info["commit"] = None
    except gitmeta.GitError:
        if final:
            raise
        info["git_error"] = True
    return info


def _evaluate(model: nn.Module, X: torch.Tensor, y: torch.Tensor,
              criterion: nn.Module) -> tuple[float, np.ndarray]:
    model.eval()
    with torch.no_grad():
        logits = model(X)
        loss = float(criterion(logits, y).item())
        pred = logits.argmax(dim=1).cpu().numpy().astype(np.int64)
    return loss, pred


def _predict(model: nn.Module, X: torch.Tensor) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        return model(X).argmax(dim=1).cpu().numpy().astype(np.int64)


def run_experiment(
    cfg: dict[str, Any],
    *,
    series: str = "adhoc",
    variant: str | None = None,
    eval_test: bool = False,
    final: bool = True,
    run_root: str | Path = "runs",
    epoch_callback: Callable[[int, float], None] | None = None,
    nested: bool = False,
    log_mlflow: bool = True,
    config_path: str | None = None,
    extra_tags: dict[str, str] | None = None,
    extra_metadata: dict[str, Any] | None = None,
    project_root: str | Path | None = None,
) -> dict[str, Any]:
    """Обучает и оценивает одну конфигурацию; возвращает каталог запуска и метрики."""
    root = Path(project_root or Path.cwd()).resolve()
    cfg = copy.deepcopy(cfg)
    config_mod.validate(cfg)

    info = preflight(cfg, final=final, project_root=root)
    split_path = root / cfg["data"]["split_path"]

    run_id = make_run_id(series)
    run_dir = root / run_root / run_id
    run_dir.mkdir(parents=True, exist_ok=False)

    wall_start = time.perf_counter()
    started_at = _now()

    metadata: dict[str, Any] = {
        "schema_version": 1,
        "run_id": run_id,
        "experiment": cfg["experiment"],
        "series": series,
        "variant": variant,
        "status": "running",
        "final": bool(final),
        "started_at": started_at,
        "finished_at": None,
        "duration_s": None,
        "config_path": config_path,
        "config_sha256": None,
        "commit": info["commit"],
        "git_dirty": info["dirty"],
        "seed": int(cfg["seed"]),
        "split_seed": int(cfg["split_seed"]),
        "split_sha256": info["split_sha256"],
        "data": {
            "split_path": cfg["data"]["split_path"],
            "manifest_path": cfg["data"]["manifest_path"],
            "max_feature_value": float(cfg["data"]["max_feature_value"]),
        },
        "model": {
            "kind": "MLP",
            "in_features": 64,
            "n_layers": int(cfg["model"]["n_layers"]),
            "hidden": int(cfg["model"]["hidden"]),
            "dropout": float(cfg["model"]["dropout"]),
            "n_classes": 10,
            "optimizer": "Adam",
            "loss": "cross_entropy",
            "lr": float(cfg["train"]["lr"]),
            "weight_decay": float(cfg["train"]["weight_decay"]),
            "batch_size": int(cfg["train"]["batch_size"]),
            "epochs": int(cfg["train"]["epochs"]),
        },
        "runtime": {
            "device": cfg["runtime"]["device"],
            "num_threads": int(cfg["runtime"]["num_threads"]),
            "host": platform.node(),
        },
        "eval_test": bool(eval_test),
        "versions": gitmeta.versions(),
        "error": None,
    }
    if extra_metadata:
        metadata.update(extra_metadata)

    config_mod.write_config(cfg, run_dir / "config.yaml")
    metadata["config_sha256"] = data_mod.sha256_file(run_dir / "config.yaml")
    write_json(run_dir / "metadata.json", metadata)

    tags: dict[str, str] = {
        "experiment": cfg["experiment"],
        "series": series,
        "variant": variant or "",
        "seed": str(cfg["seed"]),
        "split_seed": str(cfg["split_seed"]),
        "commit": info["commit"] or "unknown",
        "final": str(bool(final)),
        "mlflow.runName": run_id,
    }
    if extra_tags:
        tags.update({k: str(v) for k, v in extra_tags.items()})

    stack = contextlib.ExitStack()
    mlf = None
    mlflow_run_id = None
    if log_mlflow:
        tracking.init_tracking(root)
        mlf, mlflow_run_id = stack.enter_context(
            tracking.start_run(run_name=run_id, nested=nested, tags=tags)
        )
        metadata["mlflow_run_id"] = mlflow_run_id
        metadata["mlflow_tracking_uri"] = tracking.TRACKING_URI
        write_json(run_dir / "metadata.json", metadata)

    status = "running"
    metrics: dict[str, Any] = {}
    error_text: str | None = None

    try:
        seed_everything(int(cfg["seed"]), int(cfg["runtime"]["num_threads"]))

        arrays = data_mod.load_arrays(split_path, float(cfg["data"]["max_feature_value"]))
        Xtr = torch.from_numpy(arrays["train"]["X"])
        ytr = torch.from_numpy(arrays["train"]["y"])
        Xval = torch.from_numpy(arrays["val"]["X"])
        yval = torch.from_numpy(arrays["val"]["y"])

        generator = torch.Generator()
        generator.manual_seed(int(cfg["seed"]))
        loader = DataLoader(
            TensorDataset(Xtr, ytr),
            batch_size=int(cfg["train"]["batch_size"]),
            shuffle=True,
            generator=generator,
            num_workers=0,
            drop_last=False,
        )

        model = build_model(cfg)
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=float(cfg["train"]["lr"]),
            weight_decay=float(cfg["train"]["weight_decay"]),
        )
        criterion = nn.CrossEntropyLoss()
        epochs = int(cfg["train"]["epochs"])

        if mlf is not None:
            mlf.log_params({k: v for k, v in config_mod.flatten(cfg).items()})

        history_path = run_dir / "history.csv"
        with open(history_path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=HISTORY_COLUMNS, lineterminator="\n")
            writer.writeheader()
            fh.flush()
            os.fsync(fh.fileno())

            for epoch in range(1, epochs + 1):
                t_epoch = time.perf_counter()
                model.train()
                total, seen = 0.0, 0
                for xb, yb in loader:
                    optimizer.zero_grad()
                    logits = model(xb)
                    loss = criterion(logits, yb)
                    loss.backward()
                    optimizer.step()
                    total += float(loss.item()) * int(yb.shape[0])
                    seen += int(yb.shape[0])
                train_loss = total / seen

                val_loss, val_pred = _evaluate(model, Xval, yval, criterion)
                val_acc = float(np.mean(val_pred == yval.numpy()))
                epoch_time = time.perf_counter() - t_epoch

                writer.writerow({
                    "epoch": epoch,
                    "train_loss": f"{train_loss:.10f}",
                    "val_loss": f"{val_loss:.10f}",
                    "val_acc": f"{val_acc:.10f}",
                    "epoch_time_s": f"{epoch_time:.6f}",
                })
                fh.flush()
                os.fsync(fh.fileno())

                if mlf is not None:
                    mlf.log_metrics({"train_loss": train_loss, "val_loss": val_loss,
                                     "val_acc": val_acc, "epoch_time_s": epoch_time}, step=epoch)

                if epoch_callback is not None:
                    try:
                        epoch_callback(epoch, val_acc)
                    except StopExperiment as stop:
                        status = stop.status
                        break

        if status == "running":
            status = "completed"

        model.eval()
        val_pred = _predict(model, Xval)
        rows: list[dict[str, Any]] = []
        val_index = arrays["val"]["index"]
        for idx, y_true, y_pred in zip(val_index.tolist(), arrays["val"]["y"].tolist(), val_pred.tolist()):
            rows.append({"split": "val", "index": int(idx), "y_true": int(y_true), "y_pred": int(y_pred)})
        if eval_test:
            Xtest = torch.from_numpy(arrays["test"]["X"])
            test_pred = _predict(model, Xtest)
            test_index = arrays["test"]["index"]
            for idx, y_true, y_pred in zip(test_index.tolist(), arrays["test"]["y"].tolist(), test_pred.tolist()):
                rows.append({"split": "test", "index": int(idx), "y_true": int(y_true), "y_pred": int(y_pred)})

        with open(run_dir / "predictions.csv", "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=PRED_COLUMNS, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)

        metrics = runio.compute_metrics(run_dir, status=status)
        if "val_acc" in metrics and math.isnan(metrics["val_acc"]):
            status = "failed"
            metrics["status"] = status
            error_text = "val_acc = NaN: обучение разошлось"

    except BaseException as exc:  # noqa: BLE001 — сохраняем всё, что уже записано
        status = "failed"
        error_text = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
        (run_dir / "error.txt").write_text(error_text, encoding="utf-8")
        raise
    finally:
        wall = time.perf_counter() - wall_start
        try:
            if not metrics:
                try:
                    metrics = runio.compute_metrics(run_dir, status=status)
                except (OSError, ValueError, KeyError):
                    metrics = {"status": status}
            metrics["status"] = status
            metrics["wall_time_s"] = wall
            write_json(run_dir / "metrics.json", metrics)

            metadata["status"] = status
            metadata["finished_at"] = _now()
            metadata["duration_s"] = round(wall, 3)
            metadata["error"] = None if error_text is None else error_text.strip().splitlines()[-1]
            metadata["metrics"] = {k: v for k, v in metrics.items() if isinstance(v, (int, float, str))}
            write_json(run_dir / "metadata.json", metadata)
        finally:
            if mlf is not None:
                try:
                    state_tag = {"completed": "COMPLETE", "pruned": "PRUNED"}.get(status, "FAIL")
                    mlf.set_tag("state", state_tag)
                    for key, value in tags.items():
                        if key != "mlflow.runName":
                            mlf.set_tag(key, value)
                    mlf.log_metrics({k: float(v) for k, v in metrics.items()
                                     if isinstance(v, float) and not math.isnan(v)
                                     and k not in ("epoch_time_s",)})
                    mlf.log_artifacts(str(run_dir))
                except Exception:  # noqa: BLE001 — журнал не должен скрывать исход опыта
                    pass
            stack.close()

    return {"run_id": run_id, "run_dir": run_dir, "status": status,
            "metrics": metrics, "metadata": metadata, "config": cfg}
