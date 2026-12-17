#!/usr/bin/env python
"""Быстрый просмотр сводки ЛР2 без запуска модели.

    python _show.py

Печатает report_lr2/summary.json (режимы, поиск, этапы) и, если есть,
report_lr2/extra.json (сравнение на 60, переходы k, средние). Раньше скрипт
брал последний каталог runs/ и падал, когда последним оказывался запуск
пересчёта — теперь он читает готовую сводку.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main() -> int:
    os.chdir(ROOT)
    summary_path = ROOT / "report_lr2" / "summary.json"
    extra_path = ROOT / "report_lr2" / "extra.json"
    if not summary_path.is_file():
        print("нет report_lr2/summary.json — сначала python analyze_lr2.py", file=sys.stderr)
        return 1
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    print("запуски:", summary.get("exp1_run"), "|", summary.get("exp1_metrics"), "|",
          summary.get("exp2_run"), "|", summary.get("exp2_metrics"))
    print("источник поисковых метрик:", summary.get("retrieval_source"))

    print("\nрежимы (dev, 90 утверждений):")
    print("| Режим | Accuracy | SUPPORT | CONTRADICT | NOINFO | Верная ссылка | Разобрано |")
    print("|---|---|---|---|---|---|---|")
    for row in summary.get("modes", []):
        print("| " + " | ".join(str(x) for x in row) + " |")

    print("\nпоиск по k (Q+):")
    print("| k | Hit@k | Recall@k | MRR@k | Обоснование передано |")
    print("|---|---|---|---|---|")
    for row in summary.get("retrieval", []):
        print("| " + " | ".join(str(x) for x in row) + " |")

    print("\nгде теряется информация (Q+):")
    for k, data in summary.get("stages", {}).items():
        print(f"  {k}: " + ", ".join(f"{name} {value}" for name, value in data.items()))

    if extra_path.is_file():
        extra = json.loads(extra_path.read_text(encoding="utf-8"))
        qplus = extra.get("qplus", {})
        print("\nна одних 60 утверждениях:",
              " | ".join(f"{name}: {qplus[name]['correct']}/{qplus[name]['total']}"
                         for name in ("llm_only", "rag_k3", "oracle") if name in qplus))
        print("переходы:", json.dumps(extra.get("transitions_k", {}), ensure_ascii=False))
        budget = extra.get("budget", {})
        if budget:
            print("бюджет:", " | ".join(
                f"{key}: {value['evidence_passed']}/{value['total']} = {value['share']:.3f}"
                for key, value in budget.items()))
        print("четыре случая: report_lr2/cases.md; средние по k: report_lr2/extra.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
