#!/usr/bin/env python
"""Сохраняет параметры лучшего trial поиска в configs/best.yaml (работа, п. 4.3).

    python scripts/make_best_config.py [--study-name lr0_search] [--out configs/best.yaml]
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Переносит лучший trial в configs/best.yaml.")
    parser.add_argument("--study-name", default="lr0_search")
    parser.add_argument("--storage", default="sqlite:///optuna.db")
    parser.add_argument("--base", default="configs/base.yaml")
    parser.add_argument("--out", default="configs/best.yaml")
    args = parser.parse_args(argv)

    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))
    import optuna

    from lr0 import config as config_mod
    from search import SPACE_TO_CONFIG, set_path

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.load_study(study_name=args.study_name, storage=args.storage)
    best = study.best_trial
    if best.value is None:
        print("у лучшего trial нет значения", file=sys.stderr)
        return 1

    cfg = config_mod.load_config(args.base)
    for name, value in best.params.items():
        if name not in SPACE_TO_CONFIG:
            continue
        set_path(cfg, SPACE_TO_CONFIG[name], value)
    config_mod.validate(cfg)

    value = float(best.value)
    epochs = best.user_attrs.get("epochs_completed", "?")
    header = (
        f"# Лучший trial поиска {args.study_name}: #{best.number}, "
        f"val_acc = {value:.4f} ({value * 100:.2f}%),\n"
        f"# состояние {best.state.name}, эпох выполнено: {epochs}.\n"
        "# Файл сгенерирован scripts/make_best_config.py из optuna.db;\n"
        "# отличается от base.yaml только гиперпараметрами модели и обучения.\n"
    )
    Path(args.out).write_text(header + config_mod.dump_yaml(cfg), encoding="utf-8")

    print(f"лучший trial: #{best.number}, val_acc = {float(best.value):.4f}")
    for name, value in sorted(best.params.items()):
        print(f"  {name} = {value}")
    print(f"записано в {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
