#!/usr/bin/env python
"""Демонстрация ЛР4 одной кнопкой: проверки обвязки, таблицы, разбор трейсов.

    python demo_lr4.py

Сервер модели не нужен: проверки используют подставного клиента,
а таблицы и трейсы читают сохранённые эпизоды основной серии.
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
    print("ЛР4: демонстрация без сервера модели")
    ok = step("1/3. Четыре проверки обвязки (п. 3.4)", "checks_lr4.py")
    ok = step("2/3. Таблицы: успешность, переходы, затраты, причины неудач",
              "analyze_lr4.py") and ok
    ok = step("3/3. Четыре разобранных эпизода", "traces_lr4.py") and ok
    print()
    print("готово" if ok else "часть шагов завершилась с ошибкой")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
