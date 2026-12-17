"""Чтение и запись каталога запуска (Правила, п. 4.2).

Все сводные показатели пересчитываются из файлов на диске: число, которого нет
в predictions.csv, в отчёт не попадает.
"""

from __future__ import annotations

import csv
import json
import os
import statistics
from pathlib import Path
from typing import Any, Iterator

import numpy as np

PRED_COLUMNS = ["split", "index", "y_true", "y_pred"]
HISTORY_COLUMNS = ["epoch", "train_loss", "val_loss", "val_acc", "epoch_time_s"]


def write_json(path: str | Path, payload: dict[str, Any]) -> None:
    """Пишет JSON атомарно: читатель не увидит половину файла."""
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                   encoding="utf-8", newline="\n")
    os.replace(tmp, path)


def read_json(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_metadata(run_dir: str | Path) -> dict[str, Any]:
    return read_json(Path(run_dir) / "metadata.json")


def read_metrics(run_dir: str | Path) -> dict[str, Any]:
    return read_json(Path(run_dir) / "metrics.json")


def read_history(run_dir: str | Path) -> list[dict[str, Any]]:
    path = Path(run_dir) / "history.csv"
    if not path.is_file():
        return []
    with open(path, newline="", encoding="utf-8") as fh:
        rows = []
        for row in csv.DictReader(fh):
            rows.append({
                "epoch": int(row["epoch"]),
                "train_loss": float(row["train_loss"]),
                "val_loss": float(row["val_loss"]),
                "val_acc": float(row["val_acc"]),
                "epoch_time_s": float(row["epoch_time_s"]),
            })
    return rows


def read_predictions(run_dir: str | Path) -> list[dict[str, Any]]:
    path = Path(run_dir) / "predictions.csv"
    if not path.is_file():
        return []
    with open(path, newline="", encoding="utf-8") as fh:
        return [
            {"split": row["split"], "index": int(row["index"]),
             "y_true": int(row["y_true"]), "y_pred": int(row["y_pred"])}
            for row in csv.DictReader(fh)
        ]


def accuracy_of(rows: list[dict[str, Any]]) -> float:
    if not rows:
        raise ValueError("пустой список предсказаний")
    hits = sum(1 for r in rows if int(r["y_true"]) == int(r["y_pred"]))
    return hits / len(rows)


def compute_metrics(run_dir: str | Path, *, status: str) -> dict[str, Any]:
    """Считает итог заново из predictions.csv и history.csv (п. 3.3 работы)."""
    run_dir = Path(run_dir)
    preds = read_predictions(run_dir)
    history = read_history(run_dir)

    by_split: dict[str, list[dict[str, Any]]] = {}
    for row in preds:
        by_split.setdefault(row["split"], []).append(row)

    metrics: dict[str, Any] = {
        "status": status,
        "computed_from": ["predictions.csv", "history.csv"],
        "denominator": {split: len(rows) for split, rows in sorted(by_split.items())},
        "epochs_completed": len(history),
    }

    if "val" in by_split:
        metrics["val_acc"] = accuracy_of(by_split["val"])
        metrics["val_denominator"] = len(by_split["val"])
    if "test" in by_split:
        metrics["test_acc"] = accuracy_of(by_split["test"])
        metrics["test_denominator"] = len(by_split["test"])
    if history:
        val_accs = [row["val_acc"] for row in history]
        best = int(np.argmax(val_accs))
        metrics["val_loss"] = history[-1]["val_loss"]
        metrics["val_acc_last_epoch"] = history[-1]["val_acc"]
        metrics["best_val_acc"] = val_accs[best]
        metrics["best_val_epoch"] = history[best]["epoch"]
        times = [row["epoch_time_s"] for row in history]
        metrics["train_time_s"] = float(sum(times))
        metrics["epoch_time_s"] = {
            "min": float(min(times)),
            "median": float(statistics.median(times)),
            "max": float(max(times)),
        }
    return metrics


def iter_run_dirs(run_root: str | Path = "runs") -> Iterator[Path]:
    run_root = Path(run_root)
    if not run_root.is_dir():
        return
    for path in sorted(run_root.iterdir()):
        if path.is_dir() and (path / "metadata.json").is_file():
            yield path


def load_runs(run_root: str | Path = "runs") -> list[dict[str, Any]]:
    """Метаданные + метрики всех запусков каталога."""
    runs = []
    for run_dir in iter_run_dirs(run_root):
        try:
            meta = read_metadata(run_dir)
        except (OSError, json.JSONDecodeError):
            continue
        metrics: dict[str, Any] = {}
        if (run_dir / "metrics.json").is_file():
            try:
                metrics = read_metrics(run_dir)
            except json.JSONDecodeError:
                metrics = {}
        runs.append({"dir": run_dir, "run_id": meta.get("run_id", run_dir.name),
                     "meta": meta, "metrics": metrics})
    return runs
