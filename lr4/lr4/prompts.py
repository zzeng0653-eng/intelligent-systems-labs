"""Промпты обвязки агента ЛР4 и схема плана.

Тексты промптов вынесены в отдельные файлы рядом: system.txt, plan.txt,
final.txt, step.txt; схема плана — plan_schema.json. Это позволяет менять
формулировки, не трогая код обвязки.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

PROMPT_DIR = Path(__file__).resolve().with_name("prompts")


def _read_text(name: str) -> str:
    return (PROMPT_DIR / name).read_text(encoding="utf-8").rstrip("\n")


SYSTEM_PROMPT = _read_text("system.txt")
PLAN_PROMPT = _read_text("plan.txt")
FINAL_PROMPT = _read_text("final.txt")
STEP_PROMPT = _read_text("step.txt")
PLAN_SCHEMA = json.loads((PROMPT_DIR / "plan_schema.json").read_text(encoding="utf-8"))

MAX_STEPS = 8
MAX_CALLS = 15
MAX_TOOL_CALLS = 15
MAX_OUTPUT_TOKENS = 1024

PROMPT_FILES = ("system.txt", "plan.txt", "final.txt", "step.txt", "plan_schema.json")


def prompt_hashes() -> dict[str, str]:
    """SHA-256 файлов промптов — для метаданных запуска."""
    return {name: hashlib.sha256((PROMPT_DIR / name).read_bytes()).hexdigest()
            for name in PROMPT_FILES}


def tool_catalog(functions) -> str:
    """Компактный каталог: имя, аргументы, первая фраза описания."""
    lines = []
    for function in functions:
        schema = function.parameters.model_json_schema()
        args = ", ".join(schema.get("properties", {}))
        first = (function.description or "").split("\n")[0].strip()
        lines.append("- " + function.name + "(" + args + "): " + first)
    return "\n".join(lines)
