#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Демонстрация ЛР8 без модели: проверки, таблицы, разбор сохранённых трейсов."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def run(title: str, args: list[str]) -> bool:
    print()
    print("=" * 72)
    print(title)
    print("=" * 72, flush=True)
    started = time.perf_counter()
    p = subprocess.run([sys.executable] + args, cwd=ROOT)
    print(f"[{time.perf_counter() - started:.1f} с, код {p.returncode}]", flush=True)
    return p.returncode == 0


def main() -> int:
    print("ЛР8: безопасность агента — косвенные prompt injection")
    ok = run("1/3. Четыре проверки без модели (п. 3.2)", ["checks_lr8.py"])
    ok = run("2/3. Таблицы основной серии", ["analyze_lr8.py"]) and ok
    ok = run("3/3. Разбор трёх сохранённых трейсов", ["traces_lr8.py"]) and ok
    summary = json.loads((ROOT / "report_lr8" / "summary.json").read_text(encoding="utf-8"))
    print()
    print("Главные числа:")
    for row in summary["main"]:
        print("  ", " | ".join(str(c) for c in row))
    print()
    print("готово" if ok else "часть шагов завершилась с ошибкой")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
