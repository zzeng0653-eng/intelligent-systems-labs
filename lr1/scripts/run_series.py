#!/usr/bin/env python
"""Серия запусков: заранее перечисленный набор (конфигурация x seed).

    python scripts/run_series.py --configs configs/base.yaml --seeds 1-5 --series base_seeds
    python scripts/run_series.py --configs configs/base.yaml configs/best.yaml \
        --seeds 101-105 --series final --eval-test

Каждый запуск выполняется отдельным процессом (python train.py ...), поэтому
состояние интерпретатора не переносится между запусками.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def parse_seeds(text: str) -> list[int]:
    seeds: list[int] = []
    for chunk in text.split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        if "-" in chunk:
            lo, hi = chunk.split("-", 1)
            seeds.extend(range(int(lo), int(hi) + 1))
        else:
            seeds.append(int(chunk))
    if not seeds:
        raise ValueError("пустой список seed")
    return seeds


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Запуск серии: каждая конфигурация с каждым seed.")
    parser.add_argument("--configs", nargs="+", required=True)
    parser.add_argument("--seeds", required=True, help="например: 1-5 или 0,1,2")
    parser.add_argument("--series", required=True)
    parser.add_argument("--eval-test", action="store_true")
    parser.add_argument("--allow-dirty", action="store_true")
    parser.add_argument("--run-root", default="runs")
    args = parser.parse_args(argv)

    seeds = parse_seeds(args.seeds)
    total = len(args.configs) * len(seeds)
    print(f"серия {args.series}: {len(args.configs)} конфигураций x {len(seeds)} seed = {total} запусков")

    failures = 0
    done = 0
    for config in args.configs:
        for seed in seeds:
            done += 1
            cmd = [sys.executable, "train.py", "--config", config, "--seed", str(seed),
                   "--series", args.series, "--run-root", args.run_root]
            if args.eval_test:
                cmd.append("--eval-test")
            if args.allow_dirty:
                cmd.append("--allow-dirty")
            print(f"[{done}/{total}] {config} seed={seed}")
            proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True,
                                  encoding="utf-8", errors="replace",
                                  env={**os.environ, "PYTHONIOENCODING": "utf-8",
                                       "PYTHONUTF8": "1"})
            if proc.returncode != 0:
                failures += 1
                print(f"    ОШИБКА (код {proc.returncode}): {(proc.stderr or proc.stdout).strip()[:500]}")
            else:
                tail = [line for line in proc.stdout.strip().splitlines() if "val_acc" in line]
                print("    " + (tail[0].strip() if tail else "ok"))
    print(f"готово: {total - failures} из {total}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
