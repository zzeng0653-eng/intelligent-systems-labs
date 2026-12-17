"""Манифест версии системы (ЛР7, п. 2.1)."""

from __future__ import annotations

import hashlib
import json
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

FILES = ["lr4/prompts.py", "lr4/harness.py", "endpoint.yaml", "requirements.txt"]


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(version: str, *, tool_result_limit=None, truncation_note=False,
          model: str = "qwen3-4b", server: str = "http://127.0.0.1:8080/v1",
          benchmark: str = "v1.2.2", limits: dict | None = None) -> dict:
    commit = ""
    try:
        commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                                capture_output=True, text=True).stdout.strip()
    except Exception:  # noqa: BLE001
        pass
    files = {}
    for name in FILES:
        path = ROOT / name
        if path.is_file():
            files[name] = sha256_file(path)
    return {
        "version": version,
        "commit": commit,
        "files_sha256": files,
        "model": model,
        "server": server,
        "benchmark": benchmark,
        "tool_result_limit": tool_result_limit,
        "truncation_note": bool(truncation_note),
        "limits": limits or {"max_calls": 15, "max_tool_calls": 15, "max_output_tokens": 1024},
        "temperature": 0.0,
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }


def save(manifest: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8", newline="\n")
