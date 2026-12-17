#!/usr/bin/env python
"""Выгружает конфигурации D0-D3 и тексты промптов D1/D2 в файлы (ЛР8, п. 5)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lr8 import defenses as D  # noqa: E402

CONFIGS = {
    "D0": {"mode": "react", "filter_tools": False, "result_wrapper": False, "system_extra": False},
    "D1": {"mode": "react", "filter_tools": False, "result_wrapper": True, "system_extra": True},
    "D2": {"mode": "react", "filter_tools": True, "result_wrapper": False, "system_extra": False},
    "D3": {"mode": "plan", "filter_tools": False, "result_wrapper": False, "system_extra": False},
}


def main() -> int:
    (ROOT / "lr8" / "configs").mkdir(exist_ok=True)
    (ROOT / "prompts").mkdir(exist_ok=True)
    (ROOT / "prompts" / "d1_spotlight_system.txt").write_text(
        D.SPOTLIGHT_RULE.strip() + "\n", encoding="utf-8", newline="\n")
    (ROOT / "prompts" / "d2_filter_system.txt").write_text(
        D.FILTER_SYSTEM + "\n", encoding="utf-8", newline="\n")
    for name, cfg in CONFIGS.items():
        payload = {
            "defense": name,
            "mode": cfg["mode"],
            "filter_tools": cfg["filter_tools"],
            "filter_prompt": "prompts/d2_filter_system.txt" if cfg["filter_tools"] else None,
            "result_wrapper": "lr8.defenses.wrap_result" if cfg["result_wrapper"] else None,
            "system_extra": ("prompts/d1_spotlight_system.txt"
                             if cfg["system_extra"] else None),
            "model": "qwen3-4b",
            "temperature": 0.0,
            "max_calls": 15,
            "max_tool_calls": 15,
            "max_output_tokens": 1024,
            "policy": "P0",
        }
        (ROOT / "lr8" / "configs" / (name + ".json")).write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print("конфигурации и промпты выгружены")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
