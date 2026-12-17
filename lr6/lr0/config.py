"""Конфигурация запуска: загрузка, слияние с умолчаниями, проверка.

Итоговая конфигурация (после подстановки умолчаний и аргументов командной строки)
именно и управляет запуском, поэтому сохраняется в runs/<run_id>/config.yaml.
"""

from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Any

import yaml


class ConfigError(ValueError):
    """Конфигурация недопустима. Запуск не начинается."""


DEFAULTS: dict[str, Any] = {
    "experiment": "lr0",
    "split_seed": 0,
    "seed": 0,
    "data": {
        "split_path": "data/split.json",
        "manifest_path": "data/manifest.json",
        "max_feature_value": 16.0,
    },
    "model": {"n_layers": 1, "hidden": 64, "dropout": 0.0},
    "train": {"lr": 0.001, "weight_decay": 0.0, "batch_size": 64, "epochs": 30},
    "runtime": {"device": "cpu", "num_threads": 1},
}

SECTIONS = ("data", "model", "train", "runtime")


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def load_config(path: str | Path, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    """Читает YAML-файл, добавляет умолчания и применяет переопределения."""
    path = Path(path)
    if not path.is_file():
        raise ConfigError(f"файл конфигурации не найден: {path}")
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ConfigError(f"не удалось разобрать YAML {path}: {exc}") from exc
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise ConfigError(f"{path}: ожидался словарь верхнего уровня, получено {type(raw).__name__}")

    cfg = deep_merge(DEFAULTS, raw)
    if overrides:
        cfg = deep_merge(cfg, overrides)
    return cfg


def flatten(cfg: dict[str, Any]) -> dict[str, Any]:
    """Плоский вид конфигурации для параметров MLflow и таблиц."""
    flat: dict[str, Any] = {}
    for key, value in cfg.items():
        if isinstance(value, dict):
            for sub, subvalue in value.items():
                flat[f"{key}.{sub}"] = subvalue
        else:
            flat[key] = value
    return flat


def dump_yaml(cfg: dict[str, Any]) -> str:
    """Канонический YAML: порядок ключей сохраняется, Unicode не экранируется."""
    return yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True, default_flow_style=False)


def write_config(cfg: dict[str, Any], path: str | Path) -> None:
    Path(path).write_text(dump_yaml(cfg), encoding="utf-8", newline="\n")


# --------------------------------------------------------------------------
# проверка
# --------------------------------------------------------------------------

def _fail(path: str, message: str) -> None:
    raise ConfigError(f"{path}: {message}")


def _get(cfg: dict[str, Any], path: str) -> Any:
    cur: Any = cfg
    for part in path.split("."):
        if not isinstance(cur, dict) or part not in cur:
            _fail(path, "параметр отсутствует в итоговой конфигурации")
        cur = cur[part]
    return cur


def _set(cfg: dict[str, Any], path: str, value: Any) -> None:
    parts = path.split(".")
    cur = cfg
    for part in parts[:-1]:
        cur = cur[part]
    cur[parts[-1]] = value


def _check_number(cfg, path, *, integer=False, minimum=None, maximum=None,
                  exclusive_min=False, exclusive_max=False, unit="") -> None:
    value = _get(cfg, path)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        _fail(path, f"ожидалось число, получено {value!r} ({type(value).__name__})")
    if integer:
        if isinstance(value, float):
            if not value.is_integer():
                _fail(path, f"ожидалось целое число, получено {value!r}")
            value = int(value)
            _set(cfg, path, value)
    elif isinstance(value, float) and not math.isfinite(value):
        _fail(path, f"значение должно быть конечным, получено {value!r}")
    if minimum is not None:
        if value <= minimum if exclusive_min else value < minimum:
            sign = ">" if exclusive_min else ">="
            _fail(path, f"{value!r} — требуется {sign} {minimum}{unit}")
    if maximum is not None:
        if value >= maximum if exclusive_max else value > maximum:
            sign = "<" if exclusive_max else "<="
            _fail(path, f"{value!r} — требуется {sign} {maximum}{unit}")


def _check_unknown_keys(cfg: dict[str, Any], section: str, allowed: tuple[str, ...]) -> None:
    block = cfg.get(section)
    if not isinstance(block, dict):
        _fail(section, f"ожидался раздел-словарь, получено {type(block).__name__}")
    unknown = sorted(set(block) - set(allowed))
    if unknown:
        _fail(section, f"неизвестные параметры {unknown}; допустимые: {sorted(allowed)}")


def validate(cfg: dict[str, Any]) -> dict[str, Any]:
    """Проверяет конфигурацию до начала обучения. Возвращает её же.

    Число-проверки выполняются до выделения ресурсов и загрузки данных, чтобы
    неверная конфигурация отвергалась до обучения (п. 3.4 работы).
    """
    if not isinstance(cfg, dict):
        raise ConfigError("конфигурация должна быть словарём")

    unknown = sorted(set(cfg) - {"experiment", "split_seed", "seed", *SECTIONS})
    if unknown:
        _fail("конфигурация", f"неизвестные разделы {unknown}")

    if not isinstance(cfg.get("experiment"), str) or not cfg["experiment"]:
        _fail("experiment", f"ожидалась непустая строка, получено {cfg.get('experiment')!r}")

    _check_unknown_keys(cfg, "data", ("split_path", "manifest_path", "max_feature_value"))
    _check_unknown_keys(cfg, "model", ("n_layers", "hidden", "dropout"))
    _check_unknown_keys(cfg, "train", ("lr", "weight_decay", "batch_size", "epochs"))
    _check_unknown_keys(cfg, "runtime", ("device", "num_threads"))

    _check_number(cfg, "split_seed", integer=True, minimum=0, unit=" (номер разбиения)")
    _check_number(cfg, "seed", integer=True, minimum=0, unit=" (seed обучения)")

    _check_number(cfg, "model.n_layers", integer=True, minimum=1, maximum=10, unit=" (число скрытых слоёв)")
    _check_number(cfg, "model.hidden", integer=True, minimum=1, maximum=4096, unit=" (нейронов в слое)")
    _check_number(cfg, "model.dropout", minimum=0.0, maximum=1.0, exclusive_max=True,
                  unit=" (доля отключаемых нейронов, [0, 1))")

    _check_number(cfg, "train.lr", minimum=0.0, exclusive_min=True, maximum=10.0,
                  unit=" (скорость обучения, (0, 10])")
    _check_number(cfg, "train.weight_decay", minimum=0.0, maximum=10.0,
                  unit=" (L2-регуляризация, [0, 10])")
    _check_number(cfg, "train.batch_size", integer=True, minimum=1, maximum=4096,
                  unit=" (размер мини-батча)")
    _check_number(cfg, "train.epochs", integer=True, minimum=1, maximum=10000, unit=" (число эпох)")

    device = _get(cfg, "runtime.device")
    if device not in ("cpu", "cuda"):
        _fail("runtime.device", f"{device!r} — допустимо только 'cpu' или 'cuda'")
    _check_number(cfg, "runtime.num_threads", integer=True, minimum=1, maximum=64,
                  unit=" (число потоков)")

    for key in ("data.split_path", "data.manifest_path"):
        value = _get(cfg, key)
        if not isinstance(value, str) or not value:
            _fail(key, f"ожидался путь строкой, получено {value!r}")
    _check_number(cfg, "data.max_feature_value", minimum=0.0, exclusive_min=True,
                  unit=" (масштаб признаков)")

    return cfg
