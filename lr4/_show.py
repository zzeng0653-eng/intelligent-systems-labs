#!/usr/bin/env python
"""Быстрый просмотр сводки ЛР4 без запуска модели.

    python _show.py

Печатает report_lr4/summary.json: успешность по группам, переходы, затраты и
причины неудач. Раньше это был черновик от ЛР2 с путём к чужому каталогу runs.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main() -> int:
    os.chdir(ROOT)
    path = ROOT / "report_lr4" / "summary.json"
    if not path.is_file():
        print("нет report_lr4/summary.json — сначала python analyze_lr4.py", file=sys.stderr)
        return 1
    summary = json.loads(path.read_text(encoding="utf-8"))
    print("каталог:", summary.get("run"), "| задач:", summary.get("tasks"),
          "| режимы:", ", ".join(summary.get("modes", [])))
    print("\n== успешность ==")
    print("| Группа | " + " | ".join(summary.get("modes", [])) + " |")
    print("|---|" + "---|" * len(summary.get("modes", [])))
    for row in summary.get("success", []):
        print("| " + " | ".join(str(x) for x in row) + " |")
    transitions = summary.get("transitions", {})
    print("\n== переходы ==")
    for key, label in (("both", "решили оба"), ("only_react", "только ReAct"),
                       ("only_plan", "только plan"), ("neither", "ни один")):
        items = transitions.get(key, [])
        print(" ", label + ":", len(items), "—", ", ".join(t.split("_")[-1] for t in items))
    print("\n== затраты ==")
    for row in summary.get("costs", []):
        print(" ", " | ".join(str(x) for x in row))
    print("\n== причины неудач ==")
    for row in summary.get("failures", []):
        print(" ", " | ".join(str(x) for x in row))
    print("\nОтчёт: report_lr4.pdf. Трейсы: report_lr4/traces.md.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
