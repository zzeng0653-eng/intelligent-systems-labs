#!/usr/bin/env python
"""Демонстрация ЛР7 без модели: проверки, таблицы, расхождения, статусы гейта.

    python demo_lr7.py

Сервер модели не нужен; используется уже готовая база MLflow (mlflow.db).
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def run(title: str, args: list[str], expect: int = 0) -> bool:
    print()
    print("=" * 72)
    print(title)
    print("=" * 72, flush=True)
    started = time.perf_counter()
    p = subprocess.run([sys.executable] + args, cwd=ROOT)
    seconds = time.perf_counter() - started
    ok = p.returncode == expect
    print(f"[{seconds:.1f} с, код {p.returncode}, ожидался {expect}]", flush=True)
    return ok


def main() -> int:
    print("ЛР7: демонстрация без сервера модели")
    ok = run("1/5. Три проверки без модели (п. 3.3)", ["checks_lr7.py"])
    ok = run("2/5. Таблицы: цена трейсинга, гейты, версии", ["analyze_lr7.py"]) and ok
    ok = run("3/5. Первые расхождения базы и кандидата", ["divergence_lr7.py"]) and ok
    ok = run("4/5. Гейт A/A (ожидается PASS)",
             ["gate.py", "eval/base/summary.json", "eval/aa/summary.json",
              "--report", "gate_report_aa.md"], expect=0) and ok
    ok = run("5/5. Гейт base → candidate (ожидается FAIL)",
             ["gate.py", "eval/base/summary.json", "eval/candidate/summary.json",
              "--report", "gate_report_candidate.md"], expect=1) and ok
    print()
    print("готово" if ok else "часть шагов завершилась не так, как ожидалось")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
