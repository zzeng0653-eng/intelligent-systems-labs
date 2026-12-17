#!/usr/bin/env python
"""Регрессионный гейт ЛР7 (п. 2.3): сравнивает две сводки eval.

    python gate.py eval/base/summary.json eval/candidate/summary.json --report gate_report.md

Код возврата: 0 для PASS и REVIEW, 1 для FAIL и ERROR.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

RUNS = 3


def load(path: str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def median_cost(summary: dict, field: str) -> float:
    values = [d[field] for d in summary.get("details", []) if d.get(field) is not None]
    return statistics.median(values) if values else 0.0


def median_tokens(summary: dict) -> float:
    values = [d.get("prompt_tokens", 0) + d.get("completion_tokens", 0)
              for d in summary.get("details", []) if d.get("prompt_tokens") is not None]
    return statistics.median(values) if values else 0.0


def compare(base: dict, cand: dict) -> dict:
    b, c = base.get("tasks", {}), cand.get("tasks", {})
    if set(b) != set(c) or not b:
        return {"status": "ERROR", "reason": "разные списки задач", "lost": [], "new": []}
    if any(len(v) != RUNS for v in list(b.values()) + list(c.values())):
        return {"status": "ERROR", "reason": "у задачи не " + str(RUNS) + " прогона",
                "lost": [], "new": []}
    mb = (base.get("manifest") or {}).get("benchmark")
    mc = (cand.get("manifest") or {}).get("benchmark")
    if mb and mc and mb != mc:
        return {"status": "ERROR", "reason": "разные версии стенда: " + str(mb) + " и " + str(mc),
                "lost": [], "new": []}

    protected = [t for t, runs in b.items() if all(runs)]
    lost = [t for t in protected if sum(c[t]) < 2]
    new = [t for t in b if not all(b[t]) and all(c[t])]

    if lost:
        return {"status": "FAIL", "reason": "потеряны защищаемые задачи: " + str(len(lost)),
                "protected": protected, "lost": lost, "new": new}

    reasons = []
    if len(protected) < 5:
        reasons.append("защищаемых задач меньше пяти: " + str(len(protected)))
    base_rate = sum(sum(runs) for runs in b.values()) / (len(b) * RUNS)
    cand_rate = sum(sum(runs) for runs in c.values()) / (len(c) * RUNS)
    if (base_rate - cand_rate) * len(b) >= 1.0:
        reasons.append("средняя успешность упала на "
                       + f"{(base_rate - cand_rate) * len(b):.1f} задачи")
    for field, label in (("wall_seconds", "время"), ("model_calls", "вызовы модели")):
        bm, cm = median_cost(base, field), median_cost(cand, field)
        if bm and cm / bm > 1.25:
            reasons.append(label + ": медиана выросла на " + f"{(cm / bm - 1) * 100:.0f} %")
    bm, cm = median_tokens(base), median_tokens(cand)
    if bm and cm / bm > 1.25:
        reasons.append("токены (вход+выход): медиана выросла на " + f"{(cm / bm - 1) * 100:.0f} %")

    status = "REVIEW" if reasons else "PASS"
    return {"status": status, "reason": "; ".join(reasons) or "потерь нет",
            "protected": protected, "lost": lost, "new": new}


def report(base: dict, cand: dict, result: dict, path: Path) -> None:
    bt, ct = base.get("tasks", {}), cand.get("tasks", {})
    lines = ["# Отчёт гейта", "",
             "**Статус:** " + result["status"] + " — " + result["reason"], "",
             "Версии: " + str(base.get("version")) + " → " + str(cand.get("version")), ""]
    trace_map = {d["task_id"]: d.get("trace_id", "") for d in cand.get("details", [])}
    trace_base = {d["task_id"]: d.get("trace_id", "") for d in base.get("details", [])}
    lines.append("| Задача | База | Кандидат | Трейс базы | Трейс кандидата |")
    lines.append("|---|---|---|---|---|")
    for task in sorted(bt):
        lines.append("| " + task + " | " + "".join("1" if x else "0" for x in bt[task]) + " | " +
                     "".join("1" if x else "0" for x in ct.get(task, [])) + " | " +
                     str(trace_base.get(task, ""))[:24] + " | " +
                     str(trace_map.get(task, ""))[:24] + " |")
    lines += ["", "**Потерянные защищаемые задачи:** " +
              (", ".join(result["lost"]) or "нет"),
              "", "**Новые решённые задачи:** " + (", ".join(result["new"]) or "нет"), ""]
    bm = median_cost(base, "wall_seconds")
    cm = median_cost(cand, "wall_seconds")
    lines += ["**Медиана времени эпизода:** " + f"{bm:.1f} с → {cm:.1f} с",
              "", "**Медиана токенов (вход+выход):** " + f"{median_tokens(base):.0f} → "
              + f"{median_tokens(cand):.0f}", ""]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("base")
    parser.add_argument("candidate")
    parser.add_argument("--report", default=None)
    args = parser.parse_args(argv)
    base, cand = load(args.base), load(args.candidate)
    result = compare(base, cand)
    if args.report:
        report(base, cand, result, Path(args.report))
    print("СТАТУС:", result["status"], "-", result["reason"])
    return 0 if result["status"] in ("PASS", "REVIEW") else 1


if __name__ == "__main__":
    raise SystemExit(main())
