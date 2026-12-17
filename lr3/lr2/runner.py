"""Каталог запуска ЛР2: своя схема записи (поля ЛР2 шире, чем у ЛР1).

Наследует ExperimentRun каркаса ЛР0 (чистота дерева, config.yaml, metadata.json),
но пишет results.jsonl целиком — с найденными документами, переданным контекстом,
полным промптом и разобранным ответом.
"""

from __future__ import annotations

import json
from typing import Any

from lr1.runner import ExperimentRun


class LR2Run(ExperimentRun):
    def log(self, record: dict[str, Any]) -> dict[str, Any]:  # type: ignore[override]
        clean = dict(record)
        if clean.get("error"):
            clean["error"] = str(clean["error"])[:300]
        self._fh.write(json.dumps(clean, ensure_ascii=False) + "\n")
        self._fh.flush()
        self._records.append(clean)
        return clean
