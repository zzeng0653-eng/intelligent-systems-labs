#!/usr/bin/env python
"""Поиск гиперпараметров в Optuna (работа, п. 4.2).

    python search.py --n-trials 10        # первый заход; можно прервать в любой момент
    python search.py --n-trials 40        # продолжение: load_if_exists=True

--n-trials означает целевое *общее* число trial в study, поэтому повторный запуск
выполняет только недостающие trial. Значение совпадает с MaxTrialsCallback.
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parent

SPACE_TO_CONFIG = {
    "lr": "train.lr",
    "n_layers": "model.n_layers",
    "hidden": "model.hidden",
    "dropout": "model.dropout",
    "weight_decay": "train.weight_decay",
    "batch_size": "train.batch_size",
}


def load_space(path: str | Path) -> dict[str, dict[str, Any]]:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not raw:
        raise ValueError(f"{path}: пространство поиска должно быть непустым словарём")
    unknown = sorted(set(raw) - set(SPACE_TO_CONFIG))
    if unknown:
        raise ValueError(f"{path}: неизвестные параметры поиска {unknown}")
    for name, spec in raw.items():
        if spec.get("type") not in ("float", "int", "categorical"):
            raise ValueError(f"{path}: {name}: неизвестный тип {spec.get('type')!r}")
    return raw


def suggest(trial, name: str, spec: dict[str, Any]) -> Any:
    kind = spec["type"]
    if kind == "float":
        return trial.suggest_float(name, float(spec["low"]), float(spec["high"]),
                                   log=bool(spec.get("log", False)))
    if kind == "int":
        return trial.suggest_int(name, int(spec["low"]), int(spec["high"]),
                                 log=bool(spec.get("log", False)))
    return trial.suggest_categorical(name, list(spec["choices"]))


def set_path(cfg: dict[str, Any], dotted: str, value: Any) -> None:
    parts = dotted.split(".")
    node = cfg
    for part in parts[:-1]:
        node = node[part]
    node[parts[-1]] = value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Поиск гиперпараметров MLP в Optuna.")
    parser.add_argument("--config", default="configs/base.yaml", help="базовая конфигурация")
    parser.add_argument("--space", default="configs/search_space.yaml", help="пространство поиска")
    parser.add_argument("--n-trials", type=int, default=40, help="целевое общее число trial в study")
    parser.add_argument("--study-name", default="lr0_search")
    parser.add_argument("--storage", default="sqlite:///optuna.db")
    parser.add_argument("--sampler-seed", type=int, default=42)
    parser.add_argument("--prune-startup", type=int, default=5, help="n_startup_trials прунера")
    parser.add_argument("--prune-warmup", type=int, default=5, help="n_warmup_steps прунера")
    parser.add_argument("--trial-seed", type=int, default=0,
                        help="seed обучения, одинаковый для всех trial")
    parser.add_argument("--allow-dirty", action="store_true", help="отладочный режим")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))

    import mlflow
    import optuna
    from optuna.study import MaxTrialsCallback

    from lr0 import config as config_mod
    from lr0 import data as data_mod
    from lr0 import experiment, gitmeta, tracking

    optuna.logging.set_verbosity(optuna.logging.WARNING)

    try:
        base_cfg = config_mod.load_config(args.config)
        base_cfg["seed"] = int(args.trial_seed)
        config_mod.validate(base_cfg)
        space = load_space(args.space)
    except (config_mod.ConfigError, ValueError, KeyError) as exc:
        print(f"ОШИБКА КОНФИГУРАЦИИ: {exc}", file=sys.stderr)
        return 2

    final = not args.allow_dirty
    try:
        info = experiment.preflight(base_cfg, final=final, project_root=ROOT)
    except gitmeta.DirtyTreeError as exc:
        print(f"ЗАПУСК ОТКЛОНЁН: {exc}", file=sys.stderr)
        return 3
    except data_mod.DataError as exc:
        print(f"ОШИБКА ДАННЫХ: {exc}", file=sys.stderr)
        return 4

    study = optuna.create_study(
        study_name=args.study_name,
        storage=args.storage,
        load_if_exists=True,
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=args.sampler_seed),
        pruner=optuna.pruners.MedianPruner(
            n_startup_trials=args.prune_startup, n_warmup_steps=args.prune_warmup
        ),
    )
    done = len(study.trials)
    print(f"study: {args.study_name}; выполнено trial: {done}; цель: {args.n_trials}")
    remaining = args.n_trials - done
    if remaining <= 0:
        print("Целевое число trial уже достигнуто — поиск не нужен.")
        return 0

    def objective(trial: optuna.Trial) -> float:
        params = {name: suggest(trial, name, spec) for name, spec in space.items()}
        cfg = config_mod.deep_merge(base_cfg, {})
        for name, value in params.items():
            set_path(cfg, SPACE_TO_CONFIG[name], value)
        config_mod.validate(cfg)

        def epoch_callback(epoch: int, val_acc: float) -> None:
            trial.report(float(val_acc), epoch)
            if trial.should_prune():
                raise experiment.StopExperiment("pruned")

        result = experiment.run_experiment(
            cfg,
            series="search",
            variant=f"trial-{trial.number}",
            eval_test=False,
            final=final,
            nested=True,
            epoch_callback=epoch_callback,
            config_path=f"{args.config}+{args.space}",
            extra_tags={"study": args.study_name, "trial_number": str(trial.number)},
            extra_metadata={"trial_number": trial.number, "study": args.study_name,
                            "sampler_seed": args.sampler_seed},
            project_root=ROOT,
        )
        trial.set_user_attr("run_id", result["run_id"])
        trial.set_user_attr("epochs_completed", int(result["metrics"].get("epochs_completed", 0)))
        trial.set_user_attr("train_time_s", float(result["metrics"].get("train_time_s", 0.0)))
        if result["status"] == "pruned":
            raise optuna.TrialPruned()
        score = result["metrics"].get("val_acc_last_epoch")
        if score is None or math.isnan(float(score)):
            raise ValueError(f"trial {trial.number}: val_acc = {score}")
        return float(score)

    tracking.init_tracking(ROOT)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    session = f"{args.study_name}-{stamp}"
    started = time.perf_counter()

    callbacks = []
    try:
        callbacks.append(MaxTrialsCallback(args.n_trials, states=None))
    except TypeError:
        callbacks = []

    with mlflow.start_run(run_name=session):
        mlflow.set_tags({
            "study": args.study_name,
            "sampler": "TPESampler",
            "sampler_seed": str(args.sampler_seed),
            "pruner": "MedianPruner",
            "target_trials": str(args.n_trials),
            "trial_seed": str(args.trial_seed),
            "commit": info["commit"] or "unknown",
            "final": str(bool(final)),
        })
        mlflow.log_params({
            "sampler_seed": args.sampler_seed,
            "prune_startup": args.prune_startup,
            "prune_warmup": args.prune_warmup,
            "trial_seed": args.trial_seed,
            "n_trials_target": args.n_trials,
            "space": ",".join(sorted(space)),
        })
        study.optimize(objective, n_trials=remaining, callbacks=callbacks,
                       catch=(ValueError,))
        mlflow.log_metric("wall_time_s", time.perf_counter() - started)

    total = len(study.trials)
    states = Counter(t.state.name for t in study.trials)
    epochs = sum(
        int(t.user_attrs.get("epochs_completed", 0) or 0)
        for t in study.trials
    )
    print(f"trial в study: {total}")
    for state, count in sorted(states.items()):
        print(f"  {state}: {count}")
    if study.best_trial:
        best = study.best_trial
        print(f"лучший trial: #{best.number}, val_acc = {best.value:.4f}")
        print("параметры: " + ", ".join(f"{k}={v}" for k, v in best.params.items()))
    print(f"время поиска: {time.perf_counter() - started:.1f} c")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
