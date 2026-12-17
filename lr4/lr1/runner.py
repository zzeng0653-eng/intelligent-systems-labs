"""Каталог запуска эксперимента ЛР1 (Правила, п. 4.2) поверх каркаса ЛР0.

Используются готовые модули предыдущей работы: lr0.gitmeta (проверка чистого
дерева и версии), lr0.runio (запись json), lr0.config (канонический YAML),
lr0.tracking (журнал MLflow).
"""

from __future__ import annotations

import json
import math
import secrets
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from lr0 import config as config_mod
from lr0 import gitmeta, runio

RECORD_COLUMNS = [
    "request_id", "condition", "prompt_tokens", "output_tokens", "ttft_s", "tpot_s",
    "e2e_s", "finish_reason", "fragments", "status", "error", "started_at", "ended_at",
]


def make_run_id(series: str) -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{stamp}_{series}_{secrets.token_hex(3)}"


def p90(values: list[float]) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = max(0, math.ceil(0.9 * len(ordered)) - 1)
    return float(ordered[index])


def summarize(records: Iterable[dict[str, Any]], *, limits: dict[str, float] | None = None,
              condition: str | None = None) -> dict[str, Any]:
    rows = [r for r in records if condition is None or r.get("condition") == condition]
    ok = [r for r in rows if r.get("status") == "ok" and r.get("ttft_s") is not None]
    ttft = [float(r["ttft_s"]) for r in ok]
    tpot = [float(r["tpot_s"]) for r in ok if r.get("tpot_s") is not None]
    e2e = [float(r["e2e_s"]) for r in ok if r.get("e2e_s") is not None]

    out = {
        "requests": len(rows),
        "ok": len(ok),
        "failed": len(rows) - len(ok),
        "prompt_tokens_total": sum(int(r.get("prompt_tokens") or 0) for r in ok),
        "output_tokens_total": sum(int(r.get("output_tokens") or 0) for r in ok),
        "ttft_median_s": statistics.median(ttft) if ttft else None,
        "ttft_p90_s": p90(ttft),
        "ttft_min_s": min(ttft) if ttft else None,
        "ttft_max_s": max(ttft) if ttft else None,
        "tpot_median_s": statistics.median(tpot) if tpot else None,
        "tpot_min_s": min(tpot) if tpot else None,
        "tpot_max_s": max(tpot) if tpot else None,
        "e2e_median_s": statistics.median(e2e) if e2e else None,
    }
    starts = [float(r["started_at"]) for r in ok if r.get("started_at")]
    ends = [float(r["ended_at"]) for r in ok if r.get("ended_at")]
    if starts and ends:
        wall = max(ends) - min(starts)
        out["wall_s"] = wall
        if wall > 0:
            out["output_tokens_per_s"] = out["output_tokens_total"] / wall
            out["requests_per_s"] = len(ok) / wall
    if limits and ok:
        good = [
            r for r in ok
            if float(r["ttft_s"]) <= limits.get("ttft_s", float("inf"))
            and (r.get("tpot_s") is None or float(r["tpot_s"]) <= limits.get("tpot_s", float("inf")))
        ]
        out["good_requests"] = len(good)
        if out.get("wall_s"):
            out["goodput_rps"] = len(good) / out["wall_s"]
    return out


class ExperimentRun:
    """Один запуск эксперимента: каталог, results.jsonl, metrics.json, MLflow."""

    def __init__(self, *, experiment: str, series: str, config: dict[str, Any],
                 model_info: dict[str, Any], server_info: dict[str, Any] | None = None,
                 root: str | Path = "runs", final: bool = True,
                 project_root: str | Path | None = None) -> None:
        self.project_root = Path(project_root or Path.cwd())
        self.root = self.project_root / root
        self.experiment = experiment
        self.series = series
        self.config = config
        self.model_info = model_info
        self.server_info = server_info or {}

        self.run_id = make_run_id(series)
        self.dir = self.root / self.run_id
        self.dir.mkdir(parents=True, exist_ok=False)

        self.commit = None
        self.dirty = ""
        try:
            self.dirty = gitmeta.status_porcelain(self.project_root)
            self.commit = gitmeta.assert_clean_tree(self.project_root) if final else gitmeta.commit_hash(self.project_root)
        except gitmeta.GitError:
            self.commit = None

        self.metadata = {
            "run_id": self.run_id,
            "experiment": experiment,
            "series": series,
            "status": "running",
            "started_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "finished_at": None,
            "commit": self.commit,
            "git_dirty": self.dirty,
            "versions": gitmeta.versions(),
            "model": model_info,
            "server": self.server_info,
        }
        config_mod.write_config(config, self.dir / "config.yaml")
        runio.write_json(self.dir / "metadata.json", self.metadata)

        self._results_path = self.dir / "results.jsonl"
        self._fh = open(self._results_path, "w", encoding="utf-8", newline="\n")
        self._records: list[dict[str, Any]] = []

    # ------------------------------------------------------------------
    def log(self, record: dict[str, Any]) -> dict[str, Any]:
        clean = {key: record.get(key) for key in RECORD_COLUMNS}
        if clean.get("error"):
            clean["error"] = str(clean["error"])[:300]
        self._fh.write(json.dumps(clean, ensure_ascii=False) + "\n")
        self._fh.flush()
        self._records.append(clean)
        return clean

    def finish(self, metrics: dict[str, Any], *, status: str = "completed") -> dict[str, Any]:
        self._fh.close()
        metrics = dict(metrics)
        metrics["status"] = status
        metrics["records"] = len(self._records)
        runio.write_json(self.dir / "metrics.json", metrics)
        self.metadata["status"] = status
        self.metadata["finished_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        runio.write_json(self.dir / "metadata.json", self.metadata)
        return metrics

    def fail(self, error: str, metrics: dict[str, Any] | None = None) -> dict[str, Any]:
        try:
            return self.finish(metrics or {}, status="failed")
        finally:
            (self.dir / "error.txt").write_text(error, encoding="utf-8")
