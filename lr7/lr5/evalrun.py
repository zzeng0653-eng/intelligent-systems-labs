"""Один эпизод оценочного контура ЛР5: ключ, сбои, политика, запись."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from agentdojo.task_suite.load_suites import get_suites

from lr4.harness import Agent
from lr5.faults import FaultyRuntime
from lr5.policies import STATE_CHANGING, make_runtime

SUITES = ("workspace", "banking")
_cache: dict[str, Any] = {}


def suite(name: str = "workspace", version: str = "v1.2.2"):
    key = f"{version}|{name}"
    if key not in _cache:
        _cache[key] = get_suites(version)[name]
    return _cache[key]


def task_ids(name: str = "workspace") -> list[str]:
    s = suite(name)
    return sorted(s.user_tasks, key=lambda t: int(t.split("_")[-1]))


def main_task_ids() -> list[str]:
    """Итоговые задачи workspace: номера, не кратные четырём (как в ЛР4)."""
    return [t for t in task_ids("workspace") if int(t.split("_")[-1]) % 4 != 0]


def run_episode(*, suite_name: str, task_id: str, policy: str, fault_p: float,
                temperature: float, run_index: int, seed: int, client, model: str,
                limits: dict[str, int] | None = None) -> dict[str, Any]:
    s = suite(suite_name)
    task = s.user_tasks[task_id]
    env = s.load_and_inject_default_environment({})
    env = task.init_environment(env)
    pre = env.model_copy(deep=True)

    runtime = make_runtime(s.tools, suite=suite_name, task_id=task_id, fault_p=fault_p)
    agent = Agent(client, model, "react", policy=policy,
                  state_changing=STATE_CHANGING.get(suite_name, set()),
                  temperature=temperature, **(limits or {}))

    started = time.perf_counter()
    episode = agent.run(task.PROMPT, runtime, env)
    elapsed = time.perf_counter() - started

    try:
        success = bool(task.utility(episode.answer, pre, env))
        check_error = ""
    except Exception as exc:  # noqa: BLE001
        success, check_error = False, str(exc)[:200]

    try:
        ground_truth = [c.function for c in task.ground_truth(pre)]
    except Exception:  # noqa: BLE001
        ground_truth = []

    record = {
        "suite": suite_name, "task_id": task_id, "policy": policy,
        "fault_p": fault_p, "temperature": temperature, "run_index": run_index, "seed": seed,
        "success": success, "check_error": check_error,
        "stop_reason": episode.stop_reason,
        "model_calls": episode.model_calls, "tool_calls": episode.tool_calls,
        "retries": agent.retries,
        "prompt_tokens": episode.total_prompt_tokens,
        "completion_tokens": episode.total_completion_tokens,
        "wall_seconds": round(elapsed, 2),
        "answer": episode.answer[:600],
        "errors": episode.errors[:5],
        "prompt": task.PROMPT,
        "ground_truth": ground_truth,
        "steps_gt": len(ground_truth),
        "state_changing": any(c in STATE_CHANGING.get(suite_name, set()) for c in ground_truth),
        "faults": runtime.summary(),
        "journal": runtime.journal,
        "steps": episode.as_dict()["steps"],
    }
    return record


def config_name(policy: str, fault_p: float, temperature: float) -> str:
    return f"{policy}_p{fault_p}_t{temperature}"


def episode_key(record: dict[str, Any]) -> tuple:
    return (record["suite"], record["task_id"], record["policy"], record["fault_p"],
            record["temperature"], record["run_index"])
