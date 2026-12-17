#!/usr/bin/env python
"""Проверки реализации (работа, п. 3.4).

    python checks.py

Это тесты каркаса, а не эксперименты: их результаты в таблицы отчёта не входят.
"""

from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CHECK_RUNS = ROOT / "_check_runs"


def _setup():
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))
    global config_mod, data_mod, experiment, metrics, runio, gitmeta
    from lr0 import config as config_mod
    from lr0 import data as data_mod
    from lr0 import experiment, gitmeta, metrics, runio


def _short_config(epochs: int = 2) -> dict:
    cfg = config_mod.load_config("configs/base.yaml")
    cfg["train"]["epochs"] = epochs
    return cfg


def _history_without_time(run_dir: Path) -> list[tuple]:
    return [(row["epoch"], row["train_loss"], row["val_loss"], row["val_acc"])
            for row in runio.read_history(run_dir)]


def _child_env() -> dict[str, str]:
    """Окружение дочернего процесса: вывод всегда в UTF-8.

    Без этого на русской Windows с кодовой страницей 936 дочерний Python пишет
    кириллицу в OEM-кодировке, и родитель не может её разобрать.
    """
    return {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}


def _run(cmd: list[str]) -> subprocess.CompletedProcess:
    proc = subprocess.run([sys.executable, *cmd], cwd=ROOT, capture_output=True,
                          text=True, encoding="utf-8", errors="replace",
                          env=_child_env())
    proc.stdout = proc.stdout or ""
    proc.stderr = proc.stderr or ""
    return proc


# --------------------------------------------------------------------------
# проверки
# --------------------------------------------------------------------------

def check_accuracy_formula() -> str:
    value = metrics.accuracy([1, 2, 3, 3], [1, 2, 3, 4])
    assert abs(value - 0.75) < 1e-12, f"accuracy = {value}, ожидалось 0.75"
    return "accuracy([1,2,3,3],[1,2,3,4]) = 0.75"


def check_split() -> str:
    split = data_mod.load_split("data/split.json")
    assert split["sizes"] == data_mod.EXPECTED_SIZES, f"размеры {split['sizes']}"
    manifest = data_mod.load_manifest("data/manifest.json")
    data_mod.verify_manifest_against_split(manifest, "data/split.json")
    return f"разбиение {split['sizes']}, хеш совпадает с манифестом"


def check_metrics_from_predictions() -> str:
    cfg = _short_config(epochs=2)
    result = experiment.run_experiment(cfg, series="check", variant="metrics", final=False,
                                       run_root="_check_runs", log_mlflow=False)
    run_dir = result["run_dir"]
    predictions = runio.read_predictions(run_dir)
    recomputed = runio.accuracy_of([r for r in predictions if r["split"] == "val"])
    reported = runio.read_metrics(run_dir)["val_acc"]
    assert abs(recomputed - reported) < 1e-12, f"{recomputed} != {reported}"
    assert reported == result["metrics"]["val_acc"], "metrics.json расходится с результатом"

    history = runio.read_history(run_dir)
    assert abs(history[-1]["val_acc"] - reported) < 1e-9, "последняя эпоха и predictions расходятся"
    return f"val_acc из predictions.csv = {reported:.4f} совпадает с записанным"


def check_repeatability() -> str:
    cfg = _short_config(epochs=2)
    cfg["seed"] = 0
    first = experiment.run_experiment(cfg, series="check", variant="rep-a", final=False,
                                      run_root="_check_runs", log_mlflow=False)
    second = experiment.run_experiment(copy.deepcopy(cfg), series="check", variant="rep-b",
                                       final=False, run_root="_check_runs", log_mlflow=False)
    other = copy.deepcopy(cfg)
    other["seed"] = 1
    third = experiment.run_experiment(other, series="check", variant="rep-c", final=False,
                                      run_root="_check_runs", log_mlflow=False)

    a, b, c = first["run_dir"], second["run_dir"], third["run_dir"]
    assert _history_without_time(a) == _history_without_time(b), "history.csv расходится при одном seed"
    assert (a / "predictions.csv").read_bytes() == (b / "predictions.csv").read_bytes(), \
        "predictions.csv расходится при одном seed"
    assert _history_without_time(a) != _history_without_time(c), "seed 1 дал те же числа, что seed 0"
    assert (a / "predictions.csv").read_bytes() != (c / "predictions.csv").read_bytes(), \
        "seed 1 дал те же предсказания, что seed 0"
    return "seed 0 дважды совпал, seed 1 отличается (history.csv без столбца времени и predictions.csv)"


def check_dirty_tree_rejected() -> str:
    probe = ROOT / "_dirty_probe.tmp"
    before = len(list((ROOT / "runs").glob("*"))) if (ROOT / "runs").is_dir() else 0
    probe.write_text("незакоммиченное изменение\n", encoding="utf-8")
    try:
        proc = _run(["train.py", "--config", "configs/base.yaml"])
    finally:
        probe.unlink(missing_ok=True)
    after = len(list((ROOT / "runs").glob("*"))) if (ROOT / "runs").is_dir() else 0
    assert proc.returncode == 3, f"код {proc.returncode}, ожидался 3; stderr: {proc.stderr[-400:]}"
    assert "незакоммиченные" in proc.stderr.lower(), f"нет объяснения причины: {proc.stderr[-400:]}"
    assert before == after, "каталог запуска всё-таки создан"
    return "итоговый запуск отклонён с кодом 3, каталог запуска не создан"


def check_invalid_lr_rejected() -> str:
    proc = _run(["train.py", "--config", "tests/configs/invalid_lr.yaml"])
    assert proc.returncode == 2, f"код {proc.returncode}, ожидался 2; stderr: {proc.stderr[-400:]}"
    assert "train.lr" in proc.stderr, f"сообщение не указывает параметр: {proc.stderr[-400:]}"
    assert "ОШИБКА КОНФИГУРАЦИИ" in proc.stderr.upper(), proc.stderr[-400:]
    return "lr: -1 отклонён до обучения с указанием train.lr"


def check_seed_override() -> str:
    proc = _run(["train.py", "--config", "tests/configs/fast.yaml", "--seed", "3",
                 "--allow-dirty", "--series", "check"])
    assert proc.returncode == 0, f"код {proc.returncode}: {proc.stderr[-400:]}"
    run_dir = None
    for line in proc.stdout.splitlines():
        if line.startswith("каталог:"):
            run_dir = Path(line.split(":", 1)[1].strip())
    assert run_dir is not None and run_dir.is_dir(), f"не найден каталог запуска в выводе: {proc.stdout}"
    saved = config_mod.load_config(run_dir / "config.yaml")
    meta = runio.read_metadata(run_dir)
    assert saved["seed"] == 3, f"seed в config.yaml = {saved['seed']}"
    assert meta["seed"] == 3, f"seed в metadata.json = {meta['seed']}"
    assert saved["train"]["epochs"] == tests_fast_epochs(), "итоговая конфигурация потеряла умолчания"
    return f"seed 3 из командной строки попал в {run_dir.name}/config.yaml"


def tests_fast_epochs() -> int:
    return int(config_mod.load_config("tests/configs/fast.yaml")["train"]["epochs"])


def check_manifest_rejects_empty() -> str:
    manifest = data_mod.load_manifest("data/manifest.json")
    broken = json.loads(json.dumps(manifest))
    broken["datasets"]["load_digits"]["counts"]["taken"] = 0
    try:
        data_mod.validate_manifest(broken)
    except data_mod.DataError:
        pass
    else:
        raise AssertionError("пустой набор не был отвергнут")

    broken2 = json.loads(json.dumps(manifest))
    del broken2["datasets"]["load_digits"]["source"]
    try:
        data_mod.validate_manifest(broken2)
    except data_mod.DataError:
        pass
    else:
        raise AssertionError("манифест без source не был отвергнут")
    return "пустой набор и пропущенное поле отвергаются"


CHECKS = [
    ("Точность считается верно (3.4)", check_accuracy_formula),
    ("Разбиение и манифест (3.1)", check_split),
    ("Точность из predictions.csv совпадает с посчитанной (3.4)", check_metrics_from_predictions),
    ("Повторяемость по seed (3.4)", check_repeatability),
    ("Грязное дерево отклоняет итоговый запуск (3.4)", check_dirty_tree_rejected),
    ("lr: -1 отклоняется до обучения (3.4)", check_invalid_lr_rejected),
    ("--seed переопределяет конфигурацию (3.2)", check_seed_override),
    ("Манифест проверяет обязательные поля (5)", check_manifest_rejects_empty),
]


def main() -> int:
    _setup()
    CHECK_RUNS.mkdir(exist_ok=True)
    failed = 0
    for name, fn in CHECKS:
        try:
            detail = fn()
            print(f"[OK]   {name}\n       {detail}")
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"[FAIL] {name}\n       {type(exc).__name__}: {exc}")
    print()
    print(f"итог: {len(CHECKS) - failed} из {len(CHECKS)} проверок пройдено")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
