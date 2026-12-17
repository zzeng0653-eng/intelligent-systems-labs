#!/usr/bin/env python
"""Быстрый просмотр сводки ЛР3 без запуска модели.

    python _show.py

Печатает report_lr3/summary.json: поиск на dev и holdout, дополнительность,
время, ответы модели и попарные переходы. Раньше это был черновик для ЛР2,
который читал последний каталог runs/ и падал на другом формате метрик.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def print_md(path: Path) -> None:
    if path.is_file():
        print(path.read_text(encoding="utf-8").strip())
        print()


def main() -> int:
    os.chdir(ROOT)
    summary_path = ROOT / "report_lr3" / "summary.json"
    if not summary_path.is_file():
        print("нет report_lr3/summary.json — сначала python analyze_lr3.py", file=sys.stderr)
        return 1
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    print("запуски:", summary.get("search_run"), "|", summary.get("gen_run"), "|",
          summary.get("holdout_run"), "|", summary.get("lr2_run"))

    print("\n== поиск на dev ==")
    print("| Вариант | Hit@3 | Recall@3 | MRR@3 | Recall@20 |")
    print("|---|---|---|---|---|")
    for row in summary.get("search_table", []):
        print("| " + " | ".join([row[0]] + row[1:5]) + " |")

    print("\n== поиск на holdout (Q+) ==")
    print("| Вариант | Hit@3 | Recall@3 | MRR@3 | Recall@20 |")
    print("|---|---|---|---|---|")
    for row in summary.get("search_table", []):
        print("| " + " | ".join([row[0]] + row[5:9]) + " |")

    comp = summary.get("complementarity", {})
    if comp:
        print("\n== дополнительность ==")
        for depth, data in comp.items():
            print(" ", depth, "| группы:", data["groups"], "| RRF сохранил в топ-3:", data["rrf_kept_in_top3"])

    print("\n== ответы на dev ==")
    print("| Вариант | Accuracy | SUPPORT | CONTRADICT | NOINFO | Верная ссылка | Обоснование передано | Разобрано |")
    print("|---|---|---|---|---|---|---|---|")
    for row in summary.get("answers_dev", []):
        print("| " + " | ".join(str(x) for x in row) + " |")
    print("\n== ответы на holdout ==")
    print("| Вариант | Accuracy | SUPPORT | CONTRADICT | NOINFO | Верная ссылка | Обоснование передано | Разобрано |")
    print("|---|---|---|---|---|---|---|---|")
    for row in summary.get("answers_holdout", []):
        print("| " + " | ".join(str(x) for x in row) + " |")

    print("\n== переходы ==")
    print(" dev:", json.dumps(summary.get("transitions_dev", {}), ensure_ascii=False))
    print(" holdout:", json.dumps(summary.get("transition_holdout", {}), ensure_ascii=False))
    print("\n== время поиска, мс ==")
    for row in summary.get("timing", []):
        print(" ", " | ".join(str(x) for x in row))
    print("\nОтчёт: report_lr3.pdf. Разбор трейсов: report_lr3/traces.md.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
