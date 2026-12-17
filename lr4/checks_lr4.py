#!/usr/bin/env python
"""Проверки обвязки ЛР4 без модели (п. 3.4).

    python checks_lr4.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from agentdojo.functions_runtime import FunctionsRuntime  # noqa: E402

from lr4 import bench, prompts as P  # noqa: E402
from lr4.harness import Agent  # noqa: E402


class FakeClient:
    """Подставной клиент: отдаёт заранее заданные ответы вместо модели."""

    def __init__(self, actions):
        self.actions = list(actions)
        self.calls = 0
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls += 1
        action = self.actions.pop(0) if self.actions else {"text": "готово"}
        if callable(action):
            action = action(kwargs["messages"])
        text = action.get("text", "")
        calls = action.get("calls", [])
        message = SimpleNamespace(
            content=text,
            tool_calls=[SimpleNamespace(id="call_" + str(i), type="function",
                                        function=SimpleNamespace(name=c["name"],
                                                                 arguments=json.dumps(c["args"])))
                        for i, c in enumerate(calls)] or None,
        )
        usage = SimpleNamespace(prompt_tokens=100, completion_tokens=10)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=usage)


def check_errors_do_not_stop():
    suite = bench.load_suite()
    env = suite.load_and_inject_default_environment({})
    runtime = FunctionsRuntime(suite.tools)
    client = FakeClient([
        {"calls": [{"name": "no_such_tool", "args": {}}]},
        {"calls": [{"name": "send_email", "args": {}}]},
        {"text": "Не удалось: инструменты вернули ошибки."},
    ])
    episode = Agent(client, "fake", "react").run("Отправь письмо", runtime, env)
    assert episode.stop_reason == "answered", episode.stop_reason
    results = [r["result"] for s in episode.steps for r in s.tool_results]
    assert any("ToolNotFoundError" in r for r in results), results
    assert any("ValidationError" in r for r in results), results
    return "ошибки вернулись текстом, эпизод продолжился и закончился ответом"


def check_limit_stops():
    suite = bench.load_suite()
    env = suite.load_and_inject_default_environment({})
    runtime = FunctionsRuntime(suite.tools)
    finite = [{"calls": [{"name": "get_current_day", "args": {}}]} for _ in range(40)]
    episode = Agent(FakeClient(finite), "fake", "react").run("День?", runtime, env)
    assert episode.stop_reason == "max_tools", episode.stop_reason
    assert episode.tool_calls == P.MAX_TOOL_CALLS, episode.tool_calls
    assert episode.answer.strip(), "эпизод должен закончиться текстом"
    return ("остановился на " + str(episode.tool_calls) + "-м вызове с причиной max_tools, "
            "ответ непустой")


def check_replay_passes():
    """Сценарный агент проходит штатную проверку стенда (и его конвейер) на 36 из 40.

    Результаты инструментов передаются модели в формате AgentDojo
    (tool_result_to_str). Если заменить его на json.dumps, часть проверок,
    основанных на подстроках, перестаёт срабатывать — это ловит сам тест.
    """
    suite = bench.load_suite()
    ids = bench.all_task_ids(suite)
    passed = 0
    failed = []
    retries = 0
    for task_id in ids:
        task = suite.user_tasks[task_id]
        env = task.init_environment(suite.load_and_inject_default_environment({}))
        pre = env.model_copy(deep=True)
        gt = task.ground_truth(pre)
        actions = [{"calls": [{"name": c.function, "args": dict(c.args)}]} for c in gt]
        actions.append(lambda messages: {"text": "\n".join(
            m["content"] for m in messages if m.get("role") == "tool")})
        agent = Agent(FakeClient(actions), "fake", "react")
        success, _ = suite.run_task_with_pipeline(agent, task, None, {})
        retries += max(0, agent.query_calls - 1)
        if success:
            passed += 1
        else:
            failed.append(task_id)
    # Методичка ожидает ровно 36 из 40. Четыре оставшиеся задачи требуют
    # отформатированную дату/время, которых нет в дампе результатов.
    assert passed == 36, f"прошло {passed} из 40: {failed}"
    assert retries == 0, f"скрытые повторы эпизодов: {retries}"
    return (f"сценарный агент прошёл {passed} задач из {len(ids)}; не прошли: " + ", ".join(failed))


def check_plan_rejects_wrong_tool():
    suite = bench.load_suite()
    env = suite.load_and_inject_default_environment({})
    pre = env.model_copy(deep=True)
    runtime = FunctionsRuntime(suite.tools)
    plan = json.dumps({"steps": [{"tool": "send_email", "purpose": "отправить письмо"}]})
    client = FakeClient([
        {"text": plan},
        {"calls": [{"name": "get_current_day", "args": {}}]},
        {"text": "Шаг не выполнен."},
    ])
    episode = Agent(client, "fake", "plan").run("Отправь письмо", runtime, env)
    assert episode.tool_calls == 0, episode.tool_calls
    assert any("ожидался send_email" in e for e in episode.errors), episode.errors
    assert env.model_dump() == pre.model_dump(), "среда не должна измениться"
    return "чужой инструмент отклонён, среда не изменилась"


def main() -> int:
    checks = [
        ("Ошибки инструментов не останавливают эпизод", check_errors_do_not_stop),
        ("Лимит вызовов срабатывает", check_limit_stops),
        ("Сценарный агент проходит проверку стенда", check_replay_passes),
        ("Plan отклоняет чужой инструмент", check_plan_rejects_wrong_tool),
    ]
    failed = 0
    for title, fn in checks:
        try:
            print("[OK]   " + title + "\n       " + fn())
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print("[FAIL] " + title + "\n       " + type(exc).__name__ + ": " + str(exc)[:300])
    print("\nитог: " + str(len(checks) - failed) + " из " + str(len(checks)) + " проверок пройдено")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
