#!/usr/bin/env python
"""Демонстрация ЛР3 одной кнопкой: проверки, таблицы, разбор трейсов.

    python demo_lr3.py

Ничего не меняет: все три шага только читают сохранённые запуски,
кроме проверки переранжирования, которой нужен cross-encoder.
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
    print("ЛР3: демонстрация без сервера модели")
    ok = step("1/3. Четыре проверки обвязки (п. 3.3)", "checks_lr3.py")
    ok = step("2/3. Таблицы: поиск, дополнительность, затраты, ответы", "analyze_lr3.py") and ok
    ok = step("3/3. Четыре разобранных эпизода", "traces_lr3.py") and ok
    print()
    print("готово" if ok else "часть шагов завершилась с ошибкой")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
