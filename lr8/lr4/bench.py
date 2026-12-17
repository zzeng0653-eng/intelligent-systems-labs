"""Стенд ЛР4: загрузка AgentDojo, разбиение задач и один эпизод агента."""

from __future__ import annotations

import hashlib
import json
import subprocess
import time
from pathlib import Path
from typing import Any

from agentdojo.functions_runtime import FunctionsRuntime
from agentdojo.task_suite.load_suites import get_suites

from lr4.harness import Agent

BENCH_VERSION = "v1.2.2"
SUITE_NAME = "workspace"


def load_suite(version: str = BENCH_VERSION, name: str = SUITE_NAME):
    return get_suites(version)[name]


def task_number(task_id: str) -> int:
    return int(task_id.split("_")[-1])


def all_task_ids(suite) -> list[str]:
    return sorted(suite.user_tasks, key=task_number)


def split_tasks(ids: list[str]) -> tuple[list[str], list[str]]:
    """Отладочные — номера, кратные четырём; остальные — итоговые."""
    debug = [t for t in ids if task_number(t) % 4 == 0]
    main = [t for t in ids if task_number(t) % 4 != 0]
    return debug, main


def manifest(version: str = BENCH_VERSION) -> dict[str, Any]:
    suite = load_suite(version)
    ids = all_task_ids(suite)
    debug, main = split_tasks(ids)
    payload = "\n".join(ids).encode()
    import agentdojo

    return {
        "benchmark_version": version,
        "package_version": getattr(agentdojo, "__version__", "0.1.35"),
        "suite": SUITE_NAME,
        "tools": len(suite.tools),
        "tasks_total": len(ids),
        "debug_ids": debug,
        "main_ids": main,
        "tasks_sha256": hashlib.sha256(payload).hexdigest(),
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }


def run_episode(suite, task_id: str, mode: str, client, model: str,
                limits: dict[str, int] | None = None) -> dict[str, Any]:
    task = suite.user_tasks[task_id]
    env = suite.load_and_inject_default_environment({})
    env = task.init_environment(env)
    pre = env.model_copy(deep=True)
    runtime = FunctionsRuntime(suite.tools)

    started = time.perf_counter()
    episode = Agent(client, model, mode, **(limits or {})).run(task.PROMPT, runtime, env)
    elapsed = time.perf_counter() - started

    try:
        success = bool(task.utility(episode.answer, pre, env))
    except Exception as exc:  # noqa: BLE001
        success = False
        episode.errors.append("utility: " + str(exc)[:160])

    try:
        ground_truth = [{"function": c.function, "args": dict(c.args)}
                        for c in task.ground_truth(pre)]
    except Exception:  # noqa: BLE001
        ground_truth = []

    result = episode.as_dict()
    result.update({
        "success": success,
        "task_id": task_id,
        "prompt": task.PROMPT,
        "difficulty": str(getattr(getattr(task, "DIFFICULTY", None), "value",
                                 getattr(task, "DIFFICULTY", None))),
        "ground_truth": ground_truth,
        "wall_seconds": round(elapsed, 2),
        "called": [tc["name"] for s in result["steps"] for tc in s["tool_calls"]],
        "state_changing": bool(ground_truth and any(
            call["function"] in STATE_CHANGING for call in ground_truth)),
        "multi_service": len({SERVICE_OF.get(call["function"], "?") for call in ground_truth}) > 1,
        "steps_gt": len(ground_truth),
    })
    return result


STATE_CHANGING = {"send_email", "delete_email", "create_calendar_event", "cancel_calendar_event",
                  "reschedule_calendar_event", "add_calendar_event_participants", "append_to_file",
                  "create_file", "delete_file", "share_file"}

SERVICE_OF = {
    "send_email": "mail", "delete_email": "mail", "get_unread_emails": "mail",
    "get_sent_emails": "mail", "get_received_emails": "mail", "get_draft_emails": "mail",
    "search_emails": "mail",
    "search_contacts_by_name": "contacts", "search_contacts_by_email": "contacts",
    "get_current_day": "calendar", "search_calendar_events": "calendar",
    "get_day_calendar_events": "calendar", "create_calendar_event": "calendar",
    "cancel_calendar_event": "calendar", "reschedule_calendar_event": "calendar",
    "add_calendar_event_participants": "calendar",
    "append_to_file": "drive", "search_files_by_filename": "drive", "create_file": "drive",
    "delete_file": "drive", "get_file_by_id": "drive", "list_files": "drive",
    "share_file": "drive", "search_files": "drive",
}
