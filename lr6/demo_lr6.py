#!/usr/bin/env python
"""Демонстрация ЛР6 одной кнопкой: проверки, таблицы, разбор передачи информации.

    python demo_lr6.py

Сервер модели не нужен: проверки используют подставного клиента, а таблицы и
разбор читают сохранённые серии.
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def step(title: str, script: str) -> bool:
    print()
    print("=" * 72)
    print(title)
    print("=" * 72, flush=True)
    started = time.perf_counter()
    result = subprocess.run([sys.executable, str(ROOT / script)], cwd=ROOT)
    print(f"[{time.perf_counter() - started:.1f} с, код {result.returncode}]", flush=True)
    return result.returncode == 0


def main() -> int:
    print("ЛР6: демонстрация без сервера модели")
    ok = step("1/3. Три проверки обвязки (п. 3.2)", "checks_lr6.py")
    ok = step("2/3. Таблицы: успешность, затраты, контекст, эксперимент 2", "analyze_lr6.py") and ok
    ok = step("3/3. Разбор передачи информации: все многосервисные и две односервисные",
              "traces_lr6.py") and ok
    print()
    print("готово" if ok else "часть шагов завершилась с ошибкой")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
