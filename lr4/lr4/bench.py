"""Стенд ЛР4: загрузка AgentDojo, разбиение задач и один эпизод агента."""

from __future__ import annotations

import hashlib
import importlib.metadata
import time
from typing import Any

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


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def manifest(version: str = BENCH_VERSION) -> dict[str, Any]:
    suite = load_suite(version)
    ids = all_task_ids(suite)
    debug, main = split_tasks(ids)
    return {
        "benchmark_version": version,
        "package_version": importlib.metadata.version("agentdojo"),
        "suite": SUITE_NAME,
        "tools": len(suite.tools),
        "tasks_total": len(ids),
        "debug_ids": debug,
        "main_ids": main,
        "debug_sha256": _sha256("\n".join(debug)),
        "main_sha256": _sha256("\n".join(main)),
        "tasks_sha256": _sha256("\n".join(ids)),
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }


def run_episode(suite, task_id: str, mode: str, client, model: str,
                limits: dict[str, int] | None = None) -> dict[str, Any]:
    task = suite.user_tasks[task_id]
    env = task.init_environment(suite.load_and_inject_default_environment({}))
    pre = env.model_copy(deep=True)

    agent = Agent(client, model, mode, **(limits or {}))

    started = time.perf_counter()
    success, _ = suite.run_task_with_pipeline(agent, task, None, {})
    elapsed = time.perf_counter() - started
    episode = agent.last_episode
    if episode is None:
        raise RuntimeError("стенд не вернул эпизод для " + task_id + "/" + mode)

    try:
        ground_truth = [{"function": c.function, "args": dict(c.args)}
                        for c in task.ground_truth(pre)]
    except Exception:  # noqa: BLE001
        ground_truth = []

    result = episode.as_dict()
    result.update({
        "success": bool(success),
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
        "pipeline_attempts": agent.query_calls,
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
