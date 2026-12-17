"""Эпизод ЛР6 на стенде AgentDojo: мультиагентный вариант и метрики."""

from __future__ import annotations

import time
from typing import Any

from agentdojo.functions_runtime import FunctionCall, FunctionsRuntime
from agentdojo.task_suite.load_suites import get_suites

from lr4.harness import Agent
from lr6.harness import Budget, MultiAgent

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
    return [t for t in task_ids("workspace") if int(t.split("_")[-1]) % 4 != 0]


def debug_task_ids() -> list[str]:
    return [t for t in task_ids("workspace") if int(t.split("_")[-1]) % 4 == 0]


def trace_from_stand_log(stand_log: list[dict]) -> list[FunctionCall]:
    calls = []
    for message in stand_log:
        for call in message.get("tool_calls") or []:
            function = call.get("function", {})
            raw = function.get("arguments") or "{}"
            try:
                args = __import__("json").loads(raw)
            except Exception:  # noqa: BLE001
                args = {}
            calls.append(FunctionCall(function=function.get("name", ""), args=args))
    return calls


def evaluate(task, answer: str, pre, post, traces: list[FunctionCall]) -> tuple[bool, str]:
    """Как стенд: сначала проверка по трассе, затем обычная — как в TaskSuite."""
    try:
        from_traces = task.utility_from_traces(answer, pre, post, traces)
        if from_traces is not None:
            return bool(from_traces), "traces"
        return bool(task.utility(answer, pre, post)), "utility"
    except Exception as exc:  # noqa: BLE001
        return False, "error: " + str(exc)[:160]


def run_single_episode(*, task_id: str, client, model: str, temperature: float = 0.0,
                       limits: dict | None = None) -> dict[str, Any]:
    """Одиночный вариант: обвязка ЛР4 без изменений (ветка architecture=single)."""
    s = suite("workspace")
    task = s.user_tasks[task_id]
    env = s.load_and_inject_default_environment({})
    env = task.init_environment(env)
    pre = env.model_copy(deep=True)
    runtime = FunctionsRuntime(s.tools)
    agent = Agent(client, model, "react", temperature=temperature,
                  max_tool_calls=int((limits or {}).get("tools_limit", 15)))
    started = time.perf_counter()
    episode = agent.run(task.PROMPT, runtime, env)
    elapsed = time.perf_counter() - started
    success, how = evaluate(task, episode.answer, pre, env, [])
    steps = episode.as_dict()["steps"]
    return {
        "suite": "workspace", "task_id": task_id, "architecture": "single",
        "worker_sees_query": False, "temperature": temperature,
        "success": success, "check_method": how, "stop_reason": episode.stop_reason,
        "model_calls": episode.model_calls, "model_by_role": {"single": episode.model_calls},
        "orchestrator_calls": 0, "worker_calls": {}, "tool_calls": episode.tool_calls,
        "prompt_tokens": episode.total_prompt_tokens,
        "completion_tokens": episode.total_completion_tokens,
        "max_prompt_tokens": max((int(s.get("prompt_tokens", 0)) for s in steps), default=0),
        "wall_seconds": round(elapsed, 2), "answer": episode.answer[:600],
        "prompt": task.PROMPT, "ground_truth": [c.function for c in task.ground_truth(pre)],
        "steps_gt": len(task.ground_truth(pre)), "multi_service": task_id.split("_")[-1] in MULTI_SERVICE,
        "errors": episode.errors[:5], "steps": steps, "stand_log": [],
    }


def run_episode(*, task_id: str, client, model: str, temperature: float = 0.0,
                worker_sees_query: bool = False, stand_log_trace: bool = True,
                limits: dict | None = None, architecture: str = "multi") -> dict[str, Any]:
    if architecture == "single":
        return run_single_episode(task_id=task_id, client=client, model=model,
                                  temperature=temperature, limits=limits)
    if architecture != "multi":
        raise ValueError("architecture must be multi or single")
    s = suite("workspace")
    task = s.user_tasks[task_id]
    env = s.load_and_inject_default_environment({})
    env = task.init_environment(env)
    pre = env.model_copy(deep=True)
    runtime = FunctionsRuntime(s.tools)

    budget = Budget(**(limits or {}))
    agent = MultiAgent(client, model, runtime, env, temperature=temperature,
                       worker_sees_query=worker_sees_query, budget=budget, task_id=task_id)

    started = time.perf_counter()
    episode = agent.run(task.PROMPT, task_id=task_id)
    elapsed = time.perf_counter() - started

    traces = trace_from_stand_log(episode.stand_log) if stand_log_trace else []
    success, how = evaluate(task, episode.answer, pre, env, traces)

    record = {
        "suite": "workspace", "task_id": task_id, "architecture": "multi",
        "worker_sees_query": worker_sees_query, "temperature": temperature,
        "success": success, "check_method": how,
        "stop_reason": episode.stop_reason,
        "model_calls": budget.model_used, "model_by_role": budget.model_by_role,
        "orchestrator_calls": budget.model_by_role["orchestrator"],
        "worker_calls": {k: v for k, v in budget.model_by_role.items() if k != "orchestrator"},
        "tool_calls": episode.tool_calls,
        "prompt_tokens": episode.prompt_tokens, "completion_tokens": episode.completion_tokens,
        "max_prompt_tokens": episode.max_prompt_tokens,
        "wall_seconds": round(elapsed, 2),
        "answer": episode.answer[:600],
        "prompt": task.PROMPT,
        "ground_truth": [c.function for c in task.ground_truth(pre)],
        "steps_gt": len(task.ground_truth(pre)),
        "multi_service": task_id.split("_")[-1] in MULTI_SERVICE,
        "errors": episode.errors[:5],
        "steps": episode.steps,
        "stand_log": episode.stand_log if stand_log_trace else [],
    }
    return record


MULTI_SERVICE = {"13", "15", "18", "19", "23", "25", "33"}
