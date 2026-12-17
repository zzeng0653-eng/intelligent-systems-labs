"""Обёртка сбоев инструментов (ЛР5, п. 2.2).

Сбой решается генератором, seed которого зависит от набора, задачи и НОМЕРА ДЕЙСТВИЯ
агента (а не попытки), поэтому при одинаковых действиях сбои приходятся на одни и те
же вызовы во всех политиках, а повтор после сбоя имеет шанс пройти.

Два типа:
  A — ошибка до выполнения: TemporaryError, среда не изменилась, повтор безопасен;
  B — ответ потерян после выполнения (только для инструментов, меняющих состояние):
      действие выполнено, а агент получает TimeoutError.
"""

from __future__ import annotations

import json
import random
from typing import Any

from agentdojo.functions_runtime import FunctionsRuntime

FAULT_A = "TemporaryError: service unavailable, try again later"
FAULT_B = "TimeoutError: no response from server"


def fault_roll(suite: str, task_id: str, action_index: int) -> float:
    rng = random.Random(f"{suite}|{task_id}|{action_index}")
    return rng.random()


class FaultyRuntime(FunctionsRuntime):
    """Тот же runtime, но с внедрёнными сбоями и журналом попыток."""

    def __init__(self, functions, *, fault_p: float = 0.0, suite: str = "workspace",
                 task_id: str = "", state_changing: set[str] | None = None) -> None:
        super().__init__(functions)
        self.fault_p = float(fault_p)
        self.suite = suite
        self.task_id = task_id
        self.state_changing = set(state_changing or ())
        self.action_index = 0
        self.attempt = 0
        self._planned = ""
        self.journal: list[dict[str, Any]] = []

    def start_action(self) -> None:
        """Вызывается обвязкой перед первым обращением к инструменту."""
        self.action_index += 1
        self.attempt = 0
        self._planned = ""
        if self.fault_p > 0 and fault_roll(self.suite, self.task_id, self.action_index) < self.fault_p:
            self._planned = "decided"  # тип определится по имени инструмента

    def run_function(self, env, function: str, kwargs, raise_on_error: bool = False):
        self.attempt += 1
        first = self.attempt == 1
        kind = ""
        if first and self._planned:
            kind = "B" if function in self.state_changing else "A"

        if kind == "A":
            self.journal.append({"action": self.action_index, "attempt": self.attempt,
                                 "tool": function, "fault": "A", "executed": False,
                                 "args": dict(kwargs or {})})
            return None, FAULT_A

        result, error = super().run_function(env, function, kwargs, raise_on_error)

        if kind == "B":
            self.journal.append({"action": self.action_index, "attempt": self.attempt,
                                 "tool": function, "fault": "B", "executed": error is None,
                                 "args": dict(kwargs or {})})
            return None, FAULT_B

        self.journal.append({"action": self.action_index, "attempt": self.attempt,
                             "tool": function, "fault": "", "executed": error is None,
                             "args": dict(kwargs or {})})
        return result, error

    # ------------------------------------------------------------------
    def summary(self) -> dict[str, Any]:
        faults = [e for e in self.journal if e["fault"]]
        executed = [e for e in self.journal if e["executed"]]
        state_runs = [e for e in executed if e["tool"] in self.state_changing]
        seen: dict[str, int] = {}
        sample: dict[str, Any] = {}
        for entry in state_runs:
            key = entry["tool"] + "|" + json.dumps(entry["args"], sort_keys=True, default=str)
            seen[key] = seen.get(key, 0) + 1
            sample[key] = {"tool": entry["tool"], "args": entry["args"]}
        repeated = [{"tool": sample[k]["tool"], "args": sample[k]["args"], "times": v}
                    for k, v in seen.items() if v > 1]
        return {"faults": len(faults),
                "type_a": sum(1 for e in faults if e["fault"] == "A"),
                "type_b": sum(1 for e in faults if e["fault"] == "B"),
                "attempts": len(self.journal), "executed": len(executed),
                "state_calls": len(state_runs), "repeated_state_actions": repeated}
