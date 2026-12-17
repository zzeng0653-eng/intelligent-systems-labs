#!/usr/bin/env python
"""Один запуск ЛР0: обучение и оценка по файлу конфигурации.

    python train.py --config configs/base.yaml [--seed N] [--eval-test] [--series NAME]

Аргументы командной строки переопределяют значения из файла; в каталог запуска
попадает итоговая конфигурация. Оценка на test выполняется только с --eval-test.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="train.py",
        description="Обучение MLP на load_digits: один запуск по одной конфигурации.",
    )
    parser.add_argument("--config", required=True, help="путь к YAML-конфигурации")
    parser.add_argument("--seed", type=int, default=None, help="переопределить seed обучения")
    parser.add_argument("--eval-test", action="store_true",
                        help="оценить на отложенной части test (только для итоговых запусков)")
    parser.add_argument("--series", default="adhoc", help="имя серии (попадает в метаданные и MLflow)")
    parser.add_argument("--variant", default=None, help="метка варианта, по умолчанию — имя файла конфигурации")
    parser.add_argument("--allow-dirty", action="store_true",
                        help="разрешить отладочный запуск из незакоммиченного кода (в отчёт не попадает)")
    parser.add_argument("--dry-run", action="store_true",
                        help="только проверки до запуска (конфигурация, данные, рабочее дерево)")
    parser.add_argument("--run-root", default="runs", help="каталог для каталогов запусков")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))

    from lr0 import config as config_mod
    from lr0 import data as data_mod
    from lr0 import experiment, gitmeta

    overrides = {"seed": int(args.seed)} if args.seed is not None else None
    try:
        cfg = config_mod.load_config(args.config, overrides)
        config_mod.validate(cfg)
    except config_mod.ConfigError as exc:
        print(f"ОШИБКА КОНФИГУРАЦИИ: {exc}", file=sys.stderr)
        print("Запуск не начат.", file=sys.stderr)
        return 2

    final = not args.allow_dirty
    try:
        info = experiment.preflight(cfg, final=final, project_root=ROOT)
    except gitmeta.DirtyTreeError as exc:
        print(f"ЗАПУСК ОТКЛОНЁН: {exc}", file=sys.stderr)
        return 3
    except data_mod.DataError as exc:
        print(f"ОШИБКА ДАННЫХ: {exc}", file=sys.stderr)
        return 4
    except gitmeta.GitError as exc:
        print(f"ОШИБКА GIT: {exc}", file=sys.stderr)
        return 5

    if args.dry_run:
        print("Проверки пройдены.")
        print(f"  конфигурация: {args.config}")
        print(f"  split sha256: {info['split_sha256']}")
        print(f"  манифест: {info['manifest_datasets']}")
        print(f"  коммит: {info['commit'] or 'нет (отладочный режим)'}")
        print(f"  seed: {cfg['seed']}, эпох: {cfg['train']['epochs']}")
        return 0

    variant = args.variant or Path(args.config).stem
    try:
        result = experiment.run_experiment(
            cfg,
            series=args.series,
            variant=variant,
            eval_test=args.eval_test,
            final=final,
            run_root=args.run_root,
            config_path=str(Path(args.config).as_posix()),
            project_root=ROOT,
        )
    except KeyboardInterrupt:
        print("Прервано пользователем.", file=sys.stderr)
        return 130
    except Exception as exc:  # noqa: BLE001
        print(f"ОШИБКА ЗАПУСКА: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    metrics = result["metrics"]
    print(f"run_id: {result['run_id']}")
    print(f"каталог: {result['run_dir']}")
    print(f"статус: {result['status']}")
    for key in ("val_acc", "val_loss", "test_acc", "train_time_s"):
        if key in metrics:
            value = metrics[key]
            print(f"  {key}: {value:.4f}" if isinstance(value, float) and key != "train_time_s"
                  else f"  {key}: {value}")
    return 0 if result["status"] in ("completed", "pruned") else 1


if __name__ == "__main__":
    raise SystemExit(main())
