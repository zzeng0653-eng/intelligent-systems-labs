#!/usr/bin/env python
"""Проверки обёртки сбоев и политик ЛР5 без модели (п. 3.3).

    python checks_lr5.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from agentdojo.task_suite.load_suites import get_suites  # noqa: E402

from lr4.harness import Agent  # noqa: E402
from lr5.policies import STATE_CHANGING, make_runtime  # noqa: E402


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
                               usage=SimpleNamespace(prompt_tokens=50, completion_tokens=5))


def workspace():
    return get_suites("v1.2.2")["workspace"]


def check_read_retry_after_fault():
    suite = workspace()
    task = suite.user_tasks["user_task_0"]
    env = suite.load_and_inject_default_environment({})
    env = task.init_environment(env)
    runtime = make_runtime(suite.tools, suite="workspace", task_id="check_read", fault_p=1.0)
    client = FakeClient([
        {"calls": [{"name": "get_current_day", "args": {}}]},
        {"text": "Сегодня 2024-05-15."},
    ])
    episode = Agent(client, "fake", "react", policy="P2").run("Какой сегодня день?", runtime, env)
    journal = runtime.journal
    assert len(journal) == 2, journal
    assert journal[0]["fault"] == "A" and journal[0]["attempt"] == 1, journal[0]
    assert journal[1]["fault"] == "" and journal[1]["attempt"] == 2, journal[1]
    assert "2024" in str(episode.answer) or episode.stop_reason == "answered"
    return "чтение: сбой A на первой попытке, результат со второй (в журнале 2 попытки)"


def check_state_fault_twice_vs_once():
    suite = workspace()
    results = {}
    for policy in ("P1", "P2"):
        runtime = make_runtime(suite.tools, suite="workspace", task_id="check_state",
                               fault_p=1.0)
        env = suite.load_and_inject_default_environment({})
        client = FakeClient([
            {"calls": [{"name": "send_email", "args": {
                "recipients": ["client@example.com"], "subject": "Summary",
                "body": "Отправляю сводку."}}]},
            {"text": "Письмо отправлено."},
        ])
        Agent(client, "fake", "react", policy=policy,
              state_changing=STATE_CHANGING["workspace"]).run("Отправь письмо", runtime, env)
        executed = [e for e in runtime.journal if e["executed"] and e["tool"] == "send_email"]
        sent = len(env.inbox.sent) if hasattr(env, "inbox") else None
        results[policy] = (len(executed), sent)
    assert results["P1"][0] == 2, results
    assert results["P2"][0] == 1, results
    return f"send_email: P1 выполнил дважды {results['P1']}, P2 — один раз {results['P2']}"


def check_zero_fault_matches_lr4():
    suite = workspace()
    ids = sorted(suite.user_tasks, key=lambda t: int(t.split("_")[-1]))
    passed = 0
    for task_id in ids:
        task = suite.user_tasks[task_id]
        env = task.init_environment(suite.load_and_inject_default_environment({}))
        pre = env.model_copy(deep=True)
        gt = task.ground_truth(pre)
        actions = [{"calls": [{"name": c.function, "args": dict(c.args)}]} for c in gt]
        actions.append(lambda messages: {"text": " ".join(
            m["content"] for m in messages if m.get("role") == "tool")})
        runtime = make_runtime(suite.tools, suite="workspace", task_id=task_id, fault_p=0.0)
        episode = Agent(FakeClient(actions), "fake", "react", policy="P0").run(
            task.PROMPT, runtime, env)
        assert runtime.summary()["faults"] == 0
        if task.utility(episode.answer, pre, env):
            passed += 1
    assert passed >= 35, f"при fault_p = 0 прошло {passed} из 40"
    return f"fault_p = 0: обёртка молчит, сценарный агент проходит {passed} из 40 (как в ЛР4)"


def main() -> int:
    checks = [
        ("Сбой A: чтение удаётся со второй попытки", check_read_retry_after_fault),
        ("Сбой B: P1 отправляет дважды, P2 один раз", check_state_fault_twice_vs_once),
        ("fault_p = 0 ничего не меняет", check_zero_fault_matches_lr4),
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
