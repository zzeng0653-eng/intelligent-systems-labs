#!/usr/bin/env python
"""Выборка 15 эпизодов для ручной проверки проверки (ЛР5, п. 4.4)."""

from __future__ import annotations

import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def latest(prefix: str) -> Path:
    runs = [p for p in (ROOT / "runs").iterdir()
            if p.is_dir() and prefix in p.name and (p / "results.jsonl").is_file()
            and (p / "results.jsonl").stat().st_size > 0]
    return sorted(runs, key=lambda p: p.stat().st_mtime)[-1]


def load(path: Path) -> list[dict]:
    return [json.loads(l) for l in (path / "results.jsonl").read_text(encoding="utf-8").splitlines()
            if l.strip()]


def main() -> int:
    e1 = load(latest("_lr5_e1"))
    e3 = load(latest("_lr5_e3"))
    t0 = [r for r in e1 if r["temperature"] == 0.0 and r["run_index"] == 1]
    good = [r for r in t0 if r["success"]][:5] + [r for r in e3 if r["success"]][:5]
    bad = [r for r in t0 if not r["success"]][:3] + [r for r in e3 if not r["success"]][:2]
    sample = good + bad
    lines = []
    for i, r in enumerate(sample, start=1):
        lines.append(f"### {i}. {r['suite']} / {r['task_id']} / стенд: "
                     f"{'зачёт' if r['success'] else 'незачёт'}")
        lines.append("")
        lines.append("**Запрос:** " + r["prompt"])
        lines.append("")
        lines.append("**Эталонные вызовы:** " + ", ".join(r["ground_truth"]) if r["ground_truth"]
                     else "**Эталонные вызовы:** —")
        lines.append("")
        lines.append("**Ответ агента:** " + (r["answer"] or "").replace("\n", " ")[:600])
        lines.append("")
        lines.append("**Причина остановки:** " + r["stop_reason"] +
                     f", вызовов {r['model_calls']}, инструментов {r['tool_calls']}")
        lines.append("")
        lines.append("---")
        lines.append("")
    (ROOT / "report_lr5" / "manual_sample.md").write_text("\n".join(lines), encoding="utf-8",
                                                          newline="\n")
    print("\n".join(lines)[:2000])
    print("\nвсего эпизодов в выборке:", len(sample))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
