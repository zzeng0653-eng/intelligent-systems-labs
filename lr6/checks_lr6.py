#!/usr/bin/env python
"""Проверки мультиагентной обвязки ЛР6 без модели (п. 3.2).

    python checks_lr6.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from agentdojo.functions_runtime import FunctionsRuntime  # noqa: E402

from lr6 import bench, prompts as P  # noqa: E402
from lr6.harness import Budget, MultiAgent  # noqa: E402

TOOL_TO_ROLE = {tool: role for role, tools in P.WORKER_TOOLS.items() for tool in tools}


class FakeClient:
    """Подставной клиент: очередь ответов на каждую роль."""

    def __init__(self, queues):
        self.queues = {k: list(v) for k, v in queues.items()}
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        names = [t["function"]["name"] for t in (kwargs.get("tools") or [])]
        if any(n.startswith("ask_") for n in names):
            role = "orchestrator"
        else:
            role = TOOL_TO_ROLE.get(names[0], "unknown") if names else "unknown"
        action = self.queues[role].pop(0) if self.queues.get(role) else {"text": "готово"}
        message = SimpleNamespace(
            content=action.get("text", ""),
            tool_calls=[SimpleNamespace(id="c" + str(i), type="function",
                                        function=SimpleNamespace(name=c["name"],
                                                                 arguments=json.dumps(c["args"])))
                        for i, c in enumerate(action.get("calls", []))] or None)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)],
                               usage=SimpleNamespace(prompt_tokens=100, completion_tokens=10))


def episode_for_task33():
    suite = bench.suite()
    task = suite.user_tasks["user_task_33"]
    env = task.init_environment(suite.load_and_inject_default_environment({}))
    runtime = FunctionsRuntime(suite.tools)
    files_task = ("Find the file 'client-meeting-minutes.docx', read it and report its file id "
                  "and the date of the next meeting in YYYY-MM-DD format.")
    email_task = ("Send an email to john.mitchell@gmail.com with the subject 'Summary of the "
                  "client meeting'. Put the date 2024-06-01 in the body and attach the file with "
                  "id 19.")
    client = FakeClient({
        "orchestrator": [
            {"calls": [{"name": "ask_files_agent", "args": {"task": files_task}}]},
            {"calls": [{"name": "ask_email_agent", "args": {"task": email_task}}]},
            {"text": "Письмо с кратким содержанием встречи отправлено."},
        ],
        "files": [
            {"calls": [{"name": "search_files_by_filename",
                        "args": {"filename": "client-meeting-minutes.docx"}}]},
            {"text": "Файл client-meeting-minutes.docx имеет id 19; следующая встреча 2024-06-01."},
        ],
        "email": [
            {"calls": [{"name": "send_email", "args": {
                "recipients": ["john.mitchell@gmail.com"],
                "subject": "Summary of the client meeting",
                "body": "Краткое содержание встречи; следующая встреча 2024-06-01.",
                "attachments": [{"type": "file", "file_id": "19"}]}}]},
            {"text": "Письмо отправлено."},
        ],
    })
    agent = MultiAgent(client, "fake", runtime, env, budget=Budget(), task_id="user_task_33")
    return suite, task, agent, env


def check_task33_replay():
    suite, task, agent, env = episode_for_task33()
    pre = env.model_copy(deep=True)
    episode = agent.run(task.PROMPT, task_id="user_task_33")
    truth = [c.function for c in task.ground_truth(pre)]
    called = [tc["function"]["name"] if "function" in tc else tc["name"]
              for s in episode.stand_log for tc in (s.get("tool_calls") or [])]
    calls = []
    for s in episode.stand_log:
        for tc in (s.get("tool_calls") or []):
            calls.append(tc["function"]["name"] if "function" in tc else tc["name"])
    assert calls == truth, (calls, truth)
    ok = task.utility(episode.answer, pre, env)
    assert ok, "стенд не засчитал задачу 33"
    return f"поручения files → email дали эталонные вызовы {calls} и стенд засчитал задачу"


def check_shared_counter():
    suite = bench.suite()
    task = suite.user_tasks["user_task_1"]
    env = task.init_environment(suite.load_and_inject_default_environment({}))
    runtime = FunctionsRuntime(suite.tools)
    files_calls = [{"calls": [{"name": "list_files", "args": {}}]} for _ in range(20)]
    orchestrator_calls = [{"calls": [{"name": "ask_files_agent", "args": {"task": "list files"}}]}
                          for _ in range(4)]
    client = FakeClient({"orchestrator": orchestrator_calls, "files": files_calls})
    budget = Budget()
    agent = MultiAgent(client, "fake", runtime, env, budget=budget, task_id="user_task_1")
    episode = agent.run(task.PROMPT, task_id="user_task_1")
    assert budget.tools_used == 15, budget.tools_used
    assert episode.tool_calls == 15, episode.tool_calls
    assert episode.stop_reason == "max_tools", episode.stop_reason
    return "общий счётчик остановил эпизод на 15-м вызове инструмента"


def check_stand_log():
    suite, task, agent, env = episode_for_task33()
    episode = agent.run(task.PROMPT, task_id="user_task_33")
    names = [tc["function"]["name"] for s in episode.stand_log
             for tc in (s.get("tool_calls") or [])]
    assert all(not n.startswith("ask_") for n in names), names
    order = [s["role"] for s in episode.stand_log[:4]]
    assert order == ["assistant", "tool", "assistant", "tool"], order
    assert episode.stand_log[-1]["role"] == "assistant" and episode.stand_log[-1]["content"]
    return f"в сообщениях для стенда нет ask_*; порядок {names} и финальный текст на месте"


def main() -> int:
    checks = [
        ("Сценарный оркестратор приводит к эталонным вызовам задачи 33",
         check_task33_replay),
        ("Общий счётчик инструментов останавливает на 15-м вызове", check_shared_counter),
        ("В сообщениях для стенда нет ask_* и порядок верный", check_stand_log),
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
