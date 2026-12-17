"""Метрики. Всегда считаются по сохранённым предсказаниям, а не по памяти."""

from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np


def accuracy(y_true: Sequence[int], y_pred: Sequence[int]) -> float:
    """Доля совпадений. Знаменатель — все переданные записи, без пропусков."""
    y_true = np.asarray(list(y_true), dtype=np.int64)
    y_pred = np.asarray(list(y_pred), dtype=np.int64)
    if y_true.shape != y_pred.shape:
        raise ValueError(f"длины не совпадают: {y_true.shape} и {y_pred.shape}")
    if y_true.size == 0:
        raise ValueError("пустой набор: точность не определена")
    return float(np.mean(y_true == y_pred))


def per_class_accuracy(y_true: Iterable[int], y_pred: Iterable[int]) -> dict[int, float]:
    y_true = np.asarray(list(y_true), dtype=np.int64)
    y_pred = np.asarray(list(y_pred), dtype=np.int64)
    out: dict[int, float] = {}
    for label in sorted(set(y_true.tolist())):
        mask = y_true == label
        out[int(label)] = float(np.mean(y_pred[mask] == label))
    return out


def error_overlap(y_true, pred_a, pred_b) -> dict[str, int]:
    """Сколько изображений верно классифицирует только A, только B, оба, ни один."""
    y_true = np.asarray(list(y_true), dtype=np.int64)
    a = np.asarray(list(pred_a), dtype=np.int64)
    b = np.asarray(list(pred_b), dtype=np.int64)
    ok_a = a == y_true
    ok_b = b == y_true
    return {
        "both_correct": int(np.sum(ok_a & ok_b)),
        "only_a": int(np.sum(ok_a & ~ok_b)),
        "only_b": int(np.sum(~ok_a & ok_b)),
        "both_wrong": int(np.sum(~ok_a & ~ok_b)),
    }
