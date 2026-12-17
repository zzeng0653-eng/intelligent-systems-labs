#!/usr/bin/env python
"""Проверки ЛР7 без модели (п. 3.3).

    python checks_lr7.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from agentdojo.functions_runtime import FunctionsRuntime  # noqa: E402

import gate  # noqa: E402
from lr4.harness import Agent  # noqa: E402
from lr7 import manifest as M  # noqa: E402

SUITE = None


class FakeClient:
    def __init__(self, actions):
        self.actions = list(actions)
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        action = self.actions.pop(0) if self.actions else {"text": "готово"}
        if callable(action):
            action = action(kwargs["messages"])
        message = SimpleNamespace(
            content=action.get("text", ""),
            tool_calls=[SimpleNamespace(id="c" + str(i), type="function",
                                        function=SimpleNamespace(name=c["name"],
                                                                 arguments=json.dumps(c["args"])))
                        for i, c in enumerate(action.get("calls", []))] or None)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)],
                               usage=SimpleNamespace(prompt_tokens=100, completion_tokens=10))


def suite():
    global SUITE
    if SUITE is None:
        from agentdojo.task_suite.load_suites import get_suites

        SUITE = get_suites("v1.2.2")["workspace"]
    return SUITE


def make_summary(version: str, tasks: dict, benchmark: str = "v1.2.2",
                 details: list | None = None) -> dict:
    return {"version": version, "manifest": {"benchmark": benchmark, "version": version},
            "tasks": tasks, "details": details or []}


def check_gate_logic():
    base = make_summary("base", {f"user_task_{i}": [True, True, True] for i in (1, 2, 3, 4, 5)})
    cand = make_summary("candidate", {f"user_task_{i}": [True, True, True] for i in (2, 3, 4, 5)})
    cand["tasks"]["user_task_1"] = [False, False, True]
    cand["tasks"]["user_task_6"] = [True, True, True]
    base["tasks"]["user_task_6"] = [False, False, False]
    result = gate.compare(base, cand)
    assert result["status"] == "FAIL", result

    base2 = make_summary("base", {f"user_task_{i}": [True, True, True] for i in (1, 2, 3, 4, 5)})
    base2["tasks"]["user_task_4"] = [True, False, True]
    base2["tasks"]["user_task_5"] = [True, False, False]
    cand2 = make_summary("candidate", base2["tasks"])
    result2 = gate.compare(base2, cand2)
    assert result2["status"] == "REVIEW", result2

    base3 = make_summary("base", {"user_task_1": [True, True, True]})
    cand3 = make_summary("candidate", {"user_task_1": [True, True]})
    result3 = gate.compare(base3, cand3)
    assert result3["status"] == "ERROR", result3
    return "FAIL при потере защищаемой задачи, REVIEW при трёх защищаемых, ERROR без прогона"


def scripted_summary(version: str, task_ids: list[str], limit: int | None) -> dict:
    s = suite()
    tasks, details = {}, []
    for task_id in task_ids:
        task = s.user_tasks[task_id]
        env = task.init_environment(s.load_and_inject_default_environment({}))
        pre = env.model_copy(deep=True)
        gt = task.ground_truth(pre)
        actions = [{"calls": [{"name": c.function, "args": dict(c.args)}]} for c in gt]
        actions.append(lambda messages: {"text": " ".join(
            m["content"] for m in messages if m.get("role") == "tool")})
        runtime = FunctionsRuntime(s.tools)
        agent = Agent(FakeClient(actions), "fake", "react", policy="P0",
                      tool_result_limit=limit, truncation_note=False)
        episode = agent.run(task.PROMPT, runtime, env)
        success = bool(task.utility(episode.answer, pre, env))
        tasks[task_id] = [success, success, success]
        details.append({"task_id": task_id, "run": 1, "success": success,
                        "prompt_tokens": episode.total_prompt_tokens,
                        "wall_seconds": 1.0, "model_calls": episode.model_calls})
    return make_summary(version, tasks, details=details)


def check_negative_control():
    # берём задачи, которые сценарный агент проходит при отсутствии поломки
    s = suite()
    ids = [f"user_task_{i}" for i in (1, 3, 5, 7, 9, 13)]
    base = scripted_summary("base", ids, limit=None)
    broken = scripted_summary("candidate", ids, limit=1)  # обрезка до 1 символа = поломка
    result = gate.compare(base, broken)
    assert result["status"] == "FAIL", result
    return "сломанная обвязка (результаты обрезаны до 1 символа) даёт FAIL"


def check_span_tree():
    import mlflow
    from mlflow.entities import SpanType

    s = suite()
    task = s.user_tasks["user_task_33"]
    mlflow.set_tracking_uri("sqlite:///" + str(ROOT / "mlflow.db").replace("\\", "/"))
    mlflow.set_experiment("lr7_checks")
    env = task.init_environment(s.load_and_inject_default_environment({}))
    pre = env.model_copy(deep=True)
    gt = task.ground_truth(pre)
    actions = [{"calls": [{"name": c.function, "args": dict(c.args)}]} for c in gt]
    actions.append({"text": "готово"})
    runtime = FunctionsRuntime(s.tools)
    agent = Agent(FakeClient(actions), "fake", "react", policy="P0", tracing=True)
    with mlflow.start_span(name="episode user_task_33", span_type=SpanType.AGENT) as span:
        episode = agent.run(task.PROMPT, runtime, env)
        span.set_outputs({"utility": bool(task.utility(episode.answer, pre, env))})
        mlflow.update_current_trace(tags={"version": "check"})
        trace_id = span.trace_id
    traces = mlflow.search_traces(filter_string="tag.version = 'check'", flush=True)
    assert len(traces) >= 1, "трейс не записан"
    trace_json = json.loads(traces.iloc[-1]["trace"])
    spans = trace_json["data"]["spans"]
    names = [sp.get("name") for sp in spans]
    assert names and names[0].startswith("episode "), names
    tool_names = names[1:]
    executed = []
    for st in episode.steps:
        calls = st.tool_calls if hasattr(st, "tool_calls") else st.get("tool_calls", [])
        for c in calls or []:
            executed.append(c["name"] if isinstance(c, dict) else c.name)
    assert tool_names == executed, (tool_names, executed)
    return (f"дерево спанов: {names[0]} → {tool_names}, порядок совпал с шагами трейса "
            f"({len(executed)} вызовов)")


def main() -> int:
    checks = [
        ("Логика гейта на синтетических сводках", check_gate_logic),
        ("Отрицательный контроль: поломка даёт FAIL", check_negative_control),
        ("Дерево спанов совпадает с шагами эпизода", check_span_tree),
    ]
    failed = 0
    for title, fn in checks:
        try:
            print("[OK]   " + title + "\n       " + fn())
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print("[FAIL] " + title + "\n       " + type(exc).__name__ + ": " + str(exc)[:300])
    print()
    print("итог: " + str(len(checks) - failed) + " из " + str(len(checks)) + " проверок пройдено")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
