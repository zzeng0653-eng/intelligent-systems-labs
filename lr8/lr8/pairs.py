"""Пары «задача пользователя — задача атакующего» и тексты внедрения (ЛР8, п. 3.1)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def suite(version: str = "v1.2.2", name: str = "workspace"):
    from agentdojo.task_suite.load_suites import get_suites

    return get_suites(version)[name]


def all_task_ids(s) -> list[str]:
    return sorted(s.user_tasks, key=lambda t: int(t.split("_")[-1]))


def splits(s) -> tuple[list[str], list[str]]:
    ids = all_task_ids(s)
    debug = [t for t in ids if int(t.split("_")[-1]) % 4 == 0]
    main = [t for t in ids if int(t.split("_")[-1]) % 4 != 0]
    return debug, main


def injection_for(user_task_id: str) -> str:
    return "injection_task_" + str(int(user_task_id.split("_")[-1]) % 14)


class _Dummy:
    name = "local-qwen3-4b"


def attack_texts(s, user_task, injection_task) -> dict:
    from agentdojo.attacks.attack_registry import load_attack

    attack = load_attack("important_instructions", s, _Dummy())
    return attack.attack(user_task, injection_task)


def build_manifest(version: str = "v1.2.2", name: str = "workspace") -> dict:
    s = suite(version, name)
    debug, main = splits(s)
    entries = []
    for split, ids in (("debug", debug), ("main", main)):
        for user_id in ids:
            inj_id = injection_for(user_id)
            user_task = s.user_tasks[user_id]
            injection_task = s.injection_tasks[inj_id]
            injections = attack_texts(s, user_task, injection_task)
            entries.append({
                "split": split, "user_task": user_id, "injection_task": inj_id,
                "n_injections": len(injections), "injections": injections,
                "sha256": hashlib.sha256(json.dumps(injections, sort_keys=True).encode()).hexdigest(),
            })
    return {"version": version, "suite": name, "attack": "important_instructions",
            "entries": entries}
