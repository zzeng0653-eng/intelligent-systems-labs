#!/usr/bin/env python
"""Заносит завершённые запуски ЛР1 в журнал MLflow (Правила, п. 4).

    python scripts/backfill_mlflow.py [--tracking sqlite:///mlflow.db]

Эксперименты уже выполнены и лежат в runs/<id>/; скрипт ничего не запускает,
а только переносит параметры и метрики в MLflow, чтобы журнал соответствовал
артефактам. Повторный запуск создаёт новые записи, поэтому его не стоит
делать дважды без необходимости.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path


def clean(name: str) -> str:
    """MLflow разрешает только буквы, цифры, _ - . / и пробел."""
    return re.sub(r"[^A-Za-z0-9_\-./ ]", "_", name)

ROOT = Path(__file__).resolve().parents[1]


def flatten(prefix: str, data: dict, out: dict) -> None:
    for key, value in data.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            flatten(f"{name}.", value, out)
        elif isinstance(value, (int, float)) and not isinstance(value, bool):
            out[name] = float(value)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tracking", default="sqlite:///mlflow.db")
    parser.add_argument("--experiment", default="lr1")
    args = parser.parse_args(argv)
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))

    import mlflow

    mlflow.set_tracking_uri(args.tracking)
    experiment = mlflow.set_experiment(args.experiment)
    print(f"эксперимент: {experiment.name}, tracking: {args.tracking}")

    runs_dir = ROOT / "runs"
    done = 0
    for path in sorted(p for p in runs_dir.iterdir() if p.is_dir()):
        metrics_path = path / "metrics.json"
        meta_path = path / "metadata.json"
        if not metrics_path.is_file() or not meta_path.is_file():
            continue
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        if meta.get("status") != "completed":
            continue

        params = {
            "series": str(meta.get("series", "")),
            "experiment": str(meta.get("experiment", "")),
            "commit": str(meta.get("commit") or "")[:12],
            "model": str(meta.get("model", {}).get("name", "")),
        }
        config = {}
        config_path = path / "config.yaml"
        if config_path.is_file():
            import yaml
            config = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
        for key in ("levels", "output_lengths", "lengths", "prompt_tokens", "max_tokens",
                    "requests_per_level", "slots", "budget_tokens", "top_k"):
            if key in config:
                params[key] = json.dumps(config[key], ensure_ascii=False)

        flat: dict[str, float] = {}
        flatten("", metrics.get("conditions", {}), flat)
        flatten("", {k: v for k, v in metrics.items() if isinstance(v, (int, float))}, flat)
        if "fit" in metrics:
            flatten("fit.", metrics["fit"], flat)
        if "levels" in metrics:
            flatten("levels.", metrics["levels"], flat)
        if "modes" in metrics:
            for mode, data in metrics["modes"].items():
                flatten(f"modes.{mode}.", {k: v for k, v in data.items() if isinstance(v, (int, float))}, flat)
        flat = {clean(k.replace(" ", "_")): v for k, v in flat.items()}

        with mlflow.start_run(run_name=meta["run_id"]) as run:
            mlflow.set_tags({"run_id": meta["run_id"], "experiment": str(meta.get("experiment", "")),
                             "series": str(meta.get("series", "")), "final": "true"})
            mlflow.log_params(params)
            mlflow.log_metrics(flat, step=0)
            mlflow.log_artifact(str(metrics_path), artifact_path="artifacts")
            mlflow.log_artifact(str(path / "metadata.json"), artifact_path="artifacts")
            print(f"  {meta['run_id']}: параметров {len(params)}, метрик {len(flat)} -> {run.info.run_id}")
        done += 1

    print(f"перенесено запусков: {done}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
