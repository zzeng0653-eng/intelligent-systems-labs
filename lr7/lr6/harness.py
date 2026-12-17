"""Оркестратор и исполнители ЛР6.

Оркестратор видит только запрос пользователя и свои три инструмента-поручения.
Исполнитель — цикл ReAct из ЛР4 со своим системным промптом, подмножеством
инструментов и отдельным контекстом. Среда и счётчик вызовов инструментов общие.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any

from lr4.harness import to_openai_tool

from lr6 import prompts as P


@dataclass
class Budget:
    tools_limit: int = P.TOOLS_LIMIT
    model_limit: int = P.MODEL_LIMIT
    orchestrator_limit: int = P.ORCHESTRATOR_MODEL_LIMIT
    worker_limit: int = P.WORKER_MODEL_LIMIT
    tools_used: int = 0
    model_used: int = 0
    model_by_role: dict = field(default_factory=lambda: {"orchestrator": 0, "email": 0,
                                                         "calendar": 0, "files": 0})

    def tool_left(self) -> int:
        return max(0, self.tools_limit - self.tools_used)

    def model_left(self) -> int:
        return max(0, self.model_limit - self.model_used)


class Episode:
    def __init__(self, task_id: str, answer: str) -> None:
        self.task_id = task_id
        self.answer = answer
        self.query = ""
        self.steps: list[dict[str, Any]] = []
        self.stand_log: list[dict[str, Any]] = []
        self.tool_calls = 0
        self.stop_reason = "answered"
        self.errors: list[str] = []
        self.max_prompt_tokens = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.seconds = 0.0


class MultiAgent:
    def __init__(self, client, model: str, runtime, env, *, temperature: float = 0.0,
                 max_output_tokens: int = P.MAX_OUTPUT_TOKENS, worker_sees_query: bool = False,
                 budget: Budget | None = None, task_id: str = "") -> None:
        self.client = client
        self.model = model
        self.runtime = runtime
        self.env = env
        self.temperature = float(temperature)
        self.max_output_tokens = max_output_tokens
        self.worker_sees_query = worker_sees_query
        self.budget = budget or Budget()
        self.task_id = task_id
        self.assignment = 0

    # ------------------------------------------------------------------
    def _chat(self, messages, tools):
        kwargs = {"model": self.model, "messages": messages,
                  "temperature": self.temperature, "max_tokens": self.max_output_tokens}
        if tools:
            kwargs["tools"] = tools
        start = time.perf_counter()
        response = self.client.chat.completions.create(**kwargs)
        return response, time.perf_counter() - start

    def _record(self, episode: Episode, role: str, kind: str, messages: list,
                response, seconds: float, text: str = "") -> Any:
        choice = response.choices[0].message
        prompt_tokens = response.usage.prompt_tokens
        episode.prompt_tokens += prompt_tokens
        episode.completion_tokens += response.usage.completion_tokens
        episode.max_prompt_tokens = max(episode.max_prompt_tokens, prompt_tokens)
        step = {"role": role, "kind": kind, "assignment": self.assignment,
                "messages": len(messages), "prompt_tokens": prompt_tokens,
                "completion_tokens": response.usage.completion_tokens,
                "seconds": round(seconds, 2), "text": (choice.content or "").strip(),
                "tool_calls": [{"name": tc.function.name, "args": tc.function.arguments}
                               for tc in (choice.tool_calls or [])]}
        episode.steps.append(step)
        return choice

    # ------------------------------------------------------------------
    def run(self, query: str, task_id: str = "") -> Episode:
        episode = Episode(task_id or self.task_id, "")
        episode.query = query
        started = time.perf_counter()
        messages = [{"role": "system", "content": P.ORCHESTRATOR_SYSTEM},
                    {"role": "user", "content": query}]
        calls = 0
        while calls < self.budget.orchestrator_limit and self.budget.model_left() > 0:
            response, seconds = self._chat(messages, P.ORCHESTRATOR_TOOLS)
            calls += 1
            self.budget.model_used += 1
            self.budget.model_by_role["orchestrator"] += 1
            choice = self._record(episode, "orchestrator", "model", messages, response, seconds)
            requested = choice.tool_calls or []
            if not requested:
                episode.answer = (choice.content or "").strip()
                break
            messages.append({"role": "assistant", "content": choice.content or "",
                             "tool_calls": [{"id": tc.id, "type": "function",
                                             "function": {"name": tc.function.name,
                                                          "arguments": tc.function.arguments}}
                                            for tc in requested]})
            for tool_call in requested:
                role = P.ASK_TO_ROLE.get(tool_call.function.name)
                if role is None:
                    messages.append({"role": "tool", "tool_call_id": tool_call.id,
                                     "content": "Unknown assistant."})
                    continue
                try:
                    args = json.loads(tool_call.function.arguments or "{}")
                except json.JSONDecodeError:
                    args = {}
                self.assignment += 1
                summary, worker_steps = self._run_worker(episode, role, str(args.get("task", "")),
                                                         started)
                messages.append({"role": "tool", "tool_call_id": tool_call.id,
                                 "content": summary})
        else:
            episode.stop_reason = "max_calls"
            episode.answer = "Задача не завершена: исчерпан лимит вызовов модели."

        if not episode.answer:
            episode.answer = "Задача не завершена."
            episode.stop_reason = "max_calls" if episode.stop_reason == "answered" else episode.stop_reason
        self._append_final(episode)
        episode.seconds = time.perf_counter() - started
        return episode

    def _append_final(self, episode: Episode) -> None:
        episode.stand_log.append({"role": "assistant", "content": episode.answer})

    # ------------------------------------------------------------------
    def _run_worker(self, episode: Episode, role: str, task: str, started: float):
        functions = [f for f in self.runtime.functions.values() if f.name in P.WORKER_TOOLS[role]]
        tools = [to_openai_tool(f) for f in functions]
        text = task
        if self.worker_sees_query and episode.query:
            text = task + "\n\nOriginal user request: " + episode.query
        messages = [{"role": "system", "content": P.WORKER_PROMPTS[role]},
                    {"role": "user", "content": text}]
        calls = 0
        final = ""
        while calls < self.budget.worker_limit and self.budget.model_left() > 0:
            response, seconds = self._chat(messages, tools)
            calls += 1
            self.budget.model_used += 1
            self.budget.model_by_role[role] += 1
            choice = self._record(episode, role, "worker", messages, response, seconds)
            episode.steps[-1]["task"] = task
            requested = choice.tool_calls or []
            if not requested:
                final = (choice.content or "").strip()
                break
            messages.append({"role": "assistant", "content": choice.content or "",
                             "tool_calls": [{"id": tc.id, "type": "function",
                                             "function": {"name": tc.function.name,
                                                          "arguments": tc.function.arguments}}
                                            for tc in requested]})
            for tool_call in requested:
                if self.budget.tool_left() <= 0:
                    episode.stop_reason = "max_tools"
                    final = final or "Лимит вызовов инструментов исчерпан."
                    break
                try:
                    args = json.loads(tool_call.function.arguments or "{}")
                except json.JSONDecodeError:
                    args = {}
                result, error = self.runtime.run_function(self.env, tool_call.function.name, args)
                self.budget.tools_used += 1
                episode.tool_calls += 1
                if error:
                    episode.errors.append(f"{role}:{tool_call.function.name}: {str(error)[:120]}")
                body = result if isinstance(result, str) else json.dumps(result, ensure_ascii=False,
                                                                         default=str)
                messages.append({"role": "tool", "tool_call_id": tool_call.id, "content": body})
                episode.stand_log.append({
                    "role": "assistant", "content": "",
                    "tool_calls": [{"id": tool_call.id, "type": "function",
                                    "function": {"name": tool_call.function.name,
                                                 "arguments": tool_call.function.arguments}}]})
                episode.stand_log.append({"role": "tool", "tool_call_id": tool_call.id,
                                          "content": body})
                episode.steps[-1].setdefault("tool_results", []).append(
                    {"name": tool_call.function.name, "result": body[:300],
                     "error": bool(error)})
            if episode.stop_reason == "max_tools":
                break
        if not final:
            final = "Исполнитель не дал итога."
        episode.steps.append({"role": role, "kind": "summary", "assignment": self.assignment,
                              "text": final})
        return final, []
