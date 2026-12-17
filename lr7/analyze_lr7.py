#!/usr/bin/env python
"""Таблицы ЛР7: цена трейсинга, A/A, изменение, исправление."""

from __future__ import annotations

import json
import statistics
from pathlib import Path

import gate

ROOT = Path(__file__).resolve().parent
REPORT = ROOT / "report_lr7"


def load(name: str) -> dict | None:
    path = ROOT / "eval" / name / "summary.json"
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def md_table(headers, rows) -> str:
    return "\n".join(["| " + " | ".join(headers) + " |",
                      "|" + "|".join("---" for _ in headers) + "|"] +
                     ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]) + "\n"


def ru(x: float, nd: int = 3) -> str:
    return f"{x:.{nd}f}".replace(".", ",")


def med(summary: dict | None, field: str) -> float:
    if not summary:
        return 0.0
    values = [d[field] for d in summary.get("details", []) if d.get(field) is not None]
    return statistics.median(values) if values else 0.0


def med_tokens(summary: dict | None) -> float:
    if not summary:
        return 0.0
    values = [d.get("prompt_tokens", 0) + d.get("completion_tokens", 0)
              for d in summary.get("details", []) if d.get("prompt_tokens") is not None]
    return statistics.median(values) if values else 0.0


def rate(summary: dict) -> str:
    tasks = summary["tasks"]
    ok = sum(1 for v in tasks.values() for x in v if x)
    total = sum(len(v) for v in tasks.values())
    return f"{ok} из {total}"


def main() -> int:
    REPORT.mkdir(exist_ok=True)
    (REPORT / "tables").mkdir(parents=True, exist_ok=True)

    names = ["trace_on", "trace_off", "base", "aa", "candidate", "fix"]
    summaries = {n: load(n) for n in names}
    summary: dict = {"versions": {n: (s["version"] if s else None) for n, s in summaries.items()}}

    # 1. цена трейсинга
    on, off = summaries["trace_on"], summaries["trace_off"]
    rows = []
    if on and off:
        rows.append(["медиана времени эпизода, с", ru(med(on, "wall_seconds"), 1),
                     ru(med(off, "wall_seconds"), 1),
                     ru(med(on, "wall_seconds") / med(off, "wall_seconds"), 2)])
        rows.append(["медиана токенов (вход+выход)", f"{med_tokens(on):.0f}",
                     f"{med_tokens(off):.0f}", "—"])
        same = all(on["tasks"].get(t) == off["tasks"].get(t) for t in on["tasks"])
        rows.append(["исходы прогонов совпали", "да" if same else "нет", "—", "—"])
        (REPORT / "tables" / "tracing_cost.md").write_text(
            md_table(["Показатель", "С трейсингом", "Без трейсинга", "Отношение"], rows),
            encoding="utf-8", newline="\n")
        summary["tracing_cost"] = rows

    # 2. гейты
    pairs = [("base", "aa"), ("base", "candidate"), ("base", "fix"), ("candidate", "fix")]
    rows = []
    results = {}
    for left, right in pairs:
        if not (summaries[left] and summaries[right]):
            continue
        res = gate.compare(summaries[left], summaries[right])
        results[left + "->" + right] = res
        rows.append([left + " → " + right, res["status"], res["reason"],
                     ", ".join(t.split("_")[-1] for t in res.get("lost", [])) or "—",
                     ", ".join(t.split("_")[-1] for t in res.get("new", [])) or "—"])
        (REPORT / "tables" / f"gate_{left}_{right}.md").write_text(
            gate_report(summaries[left], summaries[right], res), encoding="utf-8", newline="\n")
    (REPORT / "tables" / "gates.md").write_text(
        md_table(["Сравнение", "Статус", "Причина", "Потеряно", "Новые"], rows),
        encoding="utf-8", newline="\n")
    summary["gates"] = rows

    # 3. сводка по версиям
    rows = []
    for n in names:
        s = summaries[n]
        if not s:
            continue
        protected = [t for t, v in s["tasks"].items() if all(v)]
        rows.append([n, rate(s), len(protected), ru(med(s, "wall_seconds"), 1),
                     f"{med_tokens(s):.0f}", ru(med(s, "model_calls"), 1)])
    (REPORT / "tables" / "versions.md").write_text(
        md_table(["Версия", "Успешность", "Защищаемых задач", "Время, с", "Токенов",
                  "Вызовов модели"], rows), encoding="utf-8", newline="\n")
    summary["versions_table"] = rows

    (REPORT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                                         encoding="utf-8", newline="\n")
    for name in ("tracing_cost", "gates", "versions"):
        path = REPORT / "tables" / f"{name}.md"
        if path.is_file():
            print("\n===", name, "===")
            print(path.read_text(encoding="utf-8"))
    return 0


def gate_report(base: dict, cand: dict, result: dict) -> str:
    from pathlib import Path as _P

    tmp = _P(REPORT / "tables" / "_tmp_gate.md")
    gate.report(base, cand, result, tmp)
    text = tmp.read_text(encoding="utf-8")
    tmp.unlink()
    return text


if __name__ == "__main__":
    raise SystemExit(main())
