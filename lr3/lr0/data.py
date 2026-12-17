"""Данные: разбиение load_digits, манифест, загрузка (работа, п. 3.1).

Правило разбиения фиксировано работой и не зависит от seed обучения:
сначала отделяется test (20%, стратификация по классу), затем от остатка val (25%).
При split_seed = 0 получается 1077 / 360 / 360.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

DATASET_KEY = "load_digits"
N_TOTAL = 1797
N_CLASSES = 10
EXPECTED_SIZES = {"train": 1077, "val": 360, "test": 360}

SPLIT_RULE = (
    "test = 20% набора, стратификация по классу, random_state = split_seed; "
    "val = 25% остатка, стратификация по классу, random_state = split_seed; "
    "train = остаток. Индексы фиксированы в этом файле и одинаковы во всех запусках."
)


class DataError(RuntimeError):
    """Данные или манифест не соответствуют требованиям."""


# --------------------------------------------------------------------------
# разбиение
# --------------------------------------------------------------------------

def build_split(split_seed: int = 0) -> dict[str, Any]:
    """Строит индексы train/val/test ровно тем кодом, что в приложении работы."""
    X, y = load_digits(return_X_y=True)
    idx = np.arange(len(y))
    rest, test = train_test_split(idx, test_size=0.2, stratify=y, random_state=split_seed)
    train, val = train_test_split(rest, test_size=0.25, stratify=y[rest], random_state=split_seed)

    split = {
        "dataset": DATASET_KEY,
        "split_seed": int(split_seed),
        "n_total": int(len(y)),
        "sizes": {
            "train": int(len(train)),
            "val": int(len(val)),
            "test": int(len(test)),
        },
        "parts": {
            "train": sorted(int(i) for i in train),
            "val": sorted(int(i) for i in val),
            "test": sorted(int(i) for i in test),
        },
    }
    check_split(split, strict_sizes=(int(split_seed) == 0))
    return split


def check_split(split: dict[str, Any], *, strict_sizes: bool = True) -> None:
    """Части не пересекаются, в сумме дают весь набор, в каждой есть все классы."""
    for key in ("dataset", "split_seed", "n_total", "sizes", "parts"):
        if key not in split:
            raise DataError(f"в разбиении отсутствует поле {key!r}")
    parts = split["parts"]
    if set(parts) != {"train", "val", "test"}:
        raise DataError(f"ожидались части train/val/test, получены {sorted(parts)}")

    n_total = int(split["n_total"])
    if n_total != N_TOTAL:
        raise DataError(f"n_total = {n_total}, ожидалось {N_TOTAL}")

    all_idx = np.concatenate([np.asarray(parts[p], dtype=np.int64) for p in ("train", "val", "test")])
    if len(all_idx) != n_total:
        raise DataError(f"сумма частей {len(all_idx)} != {n_total}")
    if len(np.unique(all_idx)) != n_total:
        raise DataError("части разбиения пересекаются")
    if set(np.unique(all_idx).tolist()) != set(range(n_total)):
        raise DataError("индексы разбиения не покрывают весь набор")

    if strict_sizes:
        for part, expected in EXPECTED_SIZES.items():
            if len(parts[part]) != expected:
                raise DataError(f"размер {part} = {len(parts[part])}, ожидался {expected}")

    _, y = load_digits(return_X_y=True)
    for part in ("train", "val", "test"):
        present = set(y[np.asarray(parts[part], dtype=np.int64)].tolist())
        if present != set(range(N_CLASSES)):
            missing = sorted(set(range(N_CLASSES)) - present)
            raise DataError(f"в части {part} нет классов {missing}")


def write_split(split: dict[str, Any], path: str | Path) -> str:
    """Пишет разбиение и возвращает SHA-256 файла."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(split, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8", newline="\n")
    return sha256_file(path)


def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            block = fh.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def load_split(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    if not path.is_file():
        raise DataError(f"файл разбиения не найден: {path}. Соберите его: python -m scripts.build_data")
    try:
        split = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise DataError(f"не удалось разобрать {path}: {exc}") from exc
    check_split(split)
    return split


# --------------------------------------------------------------------------
# загрузка
# --------------------------------------------------------------------------

def load_arrays(split_path: str | Path, max_feature_value: float = 16.0) -> dict[str, Any]:
    """Возвращает X, y по частям. Признаки делятся на 16 — масштаб известен заранее."""
    split = load_split(split_path)
    X, y = load_digits(return_X_y=True)
    X = (X.astype(np.float32) / float(max_feature_value))
    y = y.astype(np.int64)
    out: dict[str, Any] = {}
    for part in ("train", "val", "test"):
        idx = np.asarray(split["parts"][part], dtype=np.int64)
        out[part] = {"X": X[idx], "y": y[idx], "index": idx}
    return out


# --------------------------------------------------------------------------
# манифест данных (Правила, п. 5)
# --------------------------------------------------------------------------

MANIFEST_FIELDS = ("source", "source_version", "selection_rule", "split_rule",
                   "counts", "sizes", "files")


def build_manifest(split: dict[str, Any], split_path: str | Path, *, source_version: str) -> dict[str, Any]:
    path = Path(split_path)
    return {
        "version": 1,
        "datasets": {
            DATASET_KEY: {
                "source": "scikit-learn: sklearn.datasets.load_digits",
                "source_version": source_version,
                "selection_rule": "все 1797 записей источника; пропусков и отбраковки нет",
                "split_rule": SPLIT_RULE,
                "counts": {
                    "in_source": N_TOTAL,
                    "taken": int(sum(split["sizes"].values())),
                    "excluded": 0,
                    "excluded_reason": "нет",
                },
                "sizes": dict(split["sizes"]),
                "files": {
                    str(path).replace("\\", "/"): {
                        "sha256": sha256_file(path),
                        "records": N_TOTAL,
                    }
                },
            }
        },
    }


def write_manifest(manifest: dict[str, Any], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8", newline="\n")


def validate_manifest(manifest: dict[str, Any]) -> dict[str, Any]:
    """Проверяет обязательные поля, допустимые значения и непустоту набора."""
    if not isinstance(manifest, dict) or "datasets" not in manifest:
        raise DataError("манифест: отсутствует раздел datasets")
    datasets = manifest["datasets"]
    if not isinstance(datasets, dict) or not datasets:
        raise DataError("манифест: пустой раздел datasets — данных нет")

    for name, entry in datasets.items():
        if not isinstance(entry, dict):
            raise DataError(f"манифест: запись {name!r} должна быть словарём")
        for field in MANIFEST_FIELDS:
            if field not in entry:
                raise DataError(f"манифест: в записи {name!r} нет обязательного поля {field!r}")
        counts = entry["counts"]
        taken = int(counts.get("taken", 0))
        if taken <= 0:
            raise DataError(f"манифест: {name!r} — пустой набор (taken = {taken})")
        if int(counts.get("taken", 0)) + int(counts.get("excluded", 0)) != int(counts.get("in_source", -1)):
            raise DataError(f"манифест: {name!r} — taken + excluded != in_source")
        if sum(int(v) for v in entry["sizes"].values()) != taken:
            raise DataError(f"манифест: {name!r} — сумма размеров частей != taken")
        files = entry["files"]
        if not isinstance(files, dict) or not files:
            raise DataError(f"манифест: {name!r} — не указаны файлы с хешами")
        for fname, meta in files.items():
            digest = str(meta.get("sha256", ""))
            if len(digest) != 64 or any(ch not in "0123456789abcdef" for ch in digest):
                raise DataError(f"манифест: {name!r} — некорректный SHA-256 для {fname}")
            if int(meta.get("records", 0)) <= 0:
                raise DataError(f"манифест: {name!r} — records для {fname} должно быть > 0")
    return manifest


def load_manifest(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    if not path.is_file():
        raise DataError(f"манифест не найден: {path}")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    return validate_manifest(manifest)


def verify_manifest_against_split(manifest: dict[str, Any], split_path: str | Path) -> None:
    """Хеш в манифесте должен совпадать с фактическим файлом разбиения."""
    entry = manifest["datasets"][DATASET_KEY]
    actual = sha256_file(split_path)
    recorded = {meta["sha256"] for meta in entry["files"].values()}
    if actual not in recorded:
        raise DataError(
            f"SHA-256 {split_path} = {actual} не совпадает с манифестом {sorted(recorded)}. "
            "Файл разбиения изменён после регистрации в манифесте."
        )
