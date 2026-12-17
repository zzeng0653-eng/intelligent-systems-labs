#!/usr/bin/env python
"""Демонстрация ЛР5 одной кнопкой: проверки, таблицы, трейсы, ручная выборка.

    python demo_lr5.py

Сервер модели не нужен: проверки используют подставного клиента, а таблицы,
трейсы и выборка читают сохранённые эпизоды трёх серий.
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def step(title: str, script: str, args: list[str] | None = None) -> bool:
    print()
    print("=" * 72)
    print(title)
    print("=" * 72, flush=True)
    started = time.perf_counter()
    result = subprocess.run([sys.executable, str(ROOT / script)] + (args or []), cwd=ROOT)
    print(f"[{time.perf_counter() - started:.1f} с, код {result.returncode}]", flush=True)
    return result.returncode == 0


def main() -> int:
    print("ЛР5: демонстрация без сервера модели")
    ok = step("1/4. Три проверки обёртки сбоев и политик (п. 3.3)", "checks_lr5.py")
    ok = step("2/4. Таблицы: стабильность, сбои, перенос", "analyze_lr5.py") and ok
    ok = step("3/4. Разбор трейсов: двойное действие, P0 и расхождение T=0",
              "traces_lr5.py") and ok
    ok = step("4/4. Выборка 15 эпизодов для ручной проверки", "manual_sample_lr5.py") and ok
    print()
    print("готово" if ok else "часть шагов завершилась с ошибкой")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
