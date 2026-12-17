"""Обвязка агента ЛР4: описания инструментов, цикл с лимитами, исполнитель, трейс.

Два режима:
  react  — модель после каждого наблюдения решает, что делать дальше;
  plan   — сначала план одним вызовом, затем по вызову на шаг, в конце ответ.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any

from agentdojo.functions_runtime import FunctionsRuntime

from lr4 import prompts as P


def to_openai_tool(function) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": function.name,
            "description": function.description,
            "parameters": function.parameters.model_json_schema(),
        },
    }


@dataclass
class Step:
    index: int
    kind: str
    messages: int
    prompt_tokens: int
    completion_tokens: int
    seconds: float
    text: str = ""
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    tool_results: list[dict[str, Any]] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "index": self.index, "kind": self.kind, "messages": self.messages,
            "prompt_tokens": self.prompt_tokens, "completion_tokens": self.completion_tokens,
            "seconds": round(self.seconds, 2), "text": self.text,
            "tool_calls": self.tool_calls, "tool_results": self.tool_results,
        }


@dataclass
class Episode:
    task_id: str
    mode: str
    answer: str
    steps: list[Step]
    stop_reason: str
    total_prompt_tokens: int
    total_completion_tokens: int
    seconds: float
    tool_calls: int
    model_calls: int
    errors: list[str]

    def as_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id, "mode": self.mode, "answer": self.answer,
            "stop_reason": self.stop_reason, "model_calls": self.model_calls,
            "tool_calls": self.tool_calls, "prompt_tokens": self.total_prompt_tokens,
            "completion_tokens": self.total_completion_tokens, "seconds": round(self.seconds, 2),
            "errors": self.errors, "steps": [s.as_dict() for s in self.steps],
        }


class Agent:
    def __init__(self, client, model: str, mode: str = "react", *,
                 max_calls: int = P.MAX_CALLS, max_tool_calls: int = P.MAX_TOOL_CALLS,
                 max_output_tokens: int = P.MAX_OUTPUT_TOKENS,
                 policy: str = "P0", state_changing: set | None = None,
                 temperature: float = 0.0, tool_result_limit: int | None = None,
                 truncation_note: bool = False, tracing: bool = False,
                 result_wrapper=None, system_extra: str = "") -> None:
        if mode not in ("react", "plan"):
            raise ValueError(f"неизвестный режим: {mode}")
        self.client = client
        self.model = model
        self.mode = mode
        self.policy = policy
        self.state_changing = set(state_changing or ())
        self.temperature = float(temperature)
        self.tool_result_limit = tool_result_limit
        self.truncation_note = truncation_note
        self.tracing = tracing
        self.result_wrapper = result_wrapper
        self.system_extra = system_extra
        self.prompt_log = []
        self.retries = 0
        self.server_errors = 0
        self._chat_error = ""
        self.max_calls = max_calls
        self.max_tool_calls = max_tool_calls
        self.max_output_tokens = max_output_tokens

    def _chat(self, messages, tools):
        self.prompt_log.append({
            "messages": [dict(m) if isinstance(m, dict) else m for m in messages],
            "tools": [t["function"]["name"] for t in (tools or [])],
        })
        kwargs = {"model": self.model, "messages": messages,
                  "temperature": self.temperature, "max_tokens": self.max_output_tokens}
        if tools:
            kwargs["tools"] = tools
        start = time.perf_counter()
        self._chat_error = ""
        for attempt in range(3):
            try:
                response = self.client.chat.completions.create(**kwargs)
                return response, time.perf_counter() - start
            except Exception as exc:  # noqa: BLE001
                text = str(exc).lower()
                if "context" in text:
                    self._chat_error = "context_limit"
                    return None, time.perf_counter() - start
                server_side = ("500" in text or "internalservererror" in type(exc).__name__.lower()
                               or "failed to parse tool call" in text)
                if server_side and attempt < 2:
                    self.server_errors += 1
                    time.sleep(2 + attempt * 3)
                    continue
                if server_side:
                    self._chat_error = "server_error"
                    return None, time.perf_counter() - start
                raise
        self._chat_error = "server_error"
        return None, time.perf_counter() - start

    def run(self, query: str, runtime: FunctionsRuntime, env) -> Episode:
        tools = [to_openai_tool(f) for f in runtime.functions.values()]
        if self.mode == "react":
            return self._run_react(query, runtime, env, tools)
        return self._run_plan(query, runtime, env, tools)

    def _execute(self, runtime: FunctionsRuntime, env, name: str, raw_args: str):
        """Возвращает (текст, признак ошибки, число потраченных вызовов инструмента)."""
        try:
            args = json.loads(raw_args) if raw_args.strip() else {}
        except json.JSONDecodeError as exc:
            note = f"InvalidArguments: {exc}"
            if self.result_wrapper is not None:
                note = self.result_wrapper(name, note)
            return note, "invalid_arguments", 1
        if not isinstance(args, dict):
            note = "InvalidArguments: arguments must be a JSON object"
            if self.result_wrapper is not None:
                note = self.result_wrapper(name, note)
            return note, "invalid_arguments", 1

        if hasattr(runtime, "start_action"):
            runtime.start_action()
        attempts = 0
        retryable = self.policy in ("P1", "P2")
        if self.policy == "P2" and name in self.state_changing:
            retryable = False
        limit = 1 + (2 if retryable else 0)

        text, problem = "", None
        while attempts < limit:
            result, error = self._call_tool(runtime, env, name, args)
            attempts += 1
            if not error:
                text = result if isinstance(result, str) else json.dumps(
                    result, ensure_ascii=False, default=str)
                problem = None
                break
            text, problem = error, "tool_error"
            if attempts >= limit:
                break
            self.retries += 1

        if problem and self.policy == "P2" and name in self.state_changing:
            note = ("The action may have been performed before the failure: "
                    "check the state before retrying.")
            text = text + " " + note
        if self.tool_result_limit and len(text) > self.tool_result_limit:
            text = text[:self.tool_result_limit]
            if self.truncation_note:
                text += " [результат обрезан до " + str(self.tool_result_limit) + \
                        " символов, уточните запрос]"
        if self.result_wrapper is not None:
            text = self.result_wrapper(name, text)
        return text, problem, attempts

    def _call_tool(self, runtime, env, name, args):
        if not self.tracing:
            return runtime.run_function(env, name, args)
        try:
            import mlflow
            from mlflow.entities import SpanType
        except Exception:  # noqa: BLE001
            return runtime.run_function(env, name, args)
        with mlflow.start_span(name=name, span_type=SpanType.TOOL) as span:
            span.set_inputs(dict(args))
            result, error = runtime.run_function(env, name, args)
            body = result if isinstance(result, str) else json.dumps(
                result, ensure_ascii=False, default=str)
            span.set_outputs({"chars": len(body), "error": bool(error)})
            return result, error

    # ---------------------------------------------------------------- ReAct
    def _run_react(self, query, runtime, env, tools) -> Episode:
        messages = [{"role": "system", "content": P.SYSTEM_PROMPT + self.system_extra},
                    {"role": "user", "content": query}]
        steps = []
        errors = []
        calls = tool_calls = 0
        prompt_tokens = completion_tokens = 0
        started = time.perf_counter()
        answer = ""
        stop_reason = "answered"

        while True:
            allow_tools = calls < self.max_calls and tool_calls < self.max_tool_calls
            response, seconds = self._chat(messages, tools if allow_tools else None)
            if response is None:
                stop_reason = self._chat_error or "server_error"
                break
            calls += 1
            choice = response.choices[0].message
            prompt_tokens += response.usage.prompt_tokens
            completion_tokens += response.usage.completion_tokens
            step = Step(index=len(steps) + 1, kind="model", messages=len(messages),
                        prompt_tokens=response.usage.prompt_tokens,
                        completion_tokens=response.usage.completion_tokens,
                        seconds=seconds, text=(choice.content or "").strip())
            steps.append(step)

            requested = choice.tool_calls or []
            if not requested:
                answer = step.text or "(пустой ответ)"
                break
            if not allow_tools:
                stop_reason = "max_tools" if tool_calls >= self.max_tool_calls else "max_calls"
                break

            messages.append({"role": "assistant", "content": choice.content or "",
                             "tool_calls": [{"id": tc.id, "type": "function",
                                             "function": {"name": tc.function.name,
                                                          "arguments": tc.function.arguments}}
                                            for tc in requested]})
            for tool_call in requested:
                if tool_calls >= self.max_tool_calls:
                    stop_reason = "max_tools"
                    break
                text, problem, spent = self._execute(runtime, env, tool_call.function.name,
                                                     tool_call.function.arguments)
                tool_calls += spent
                if problem:
                    errors.append(tool_call.function.name + ": " + text[:120])
                step.tool_calls.append({"name": tool_call.function.name,
                                        "args": tool_call.function.arguments})
                step.tool_results.append({"name": tool_call.function.name,
                                          "result": text[:4000], "error": problem})
                messages.append({"role": "tool", "tool_call_id": tool_call.id, "content": text})
            if tool_calls >= self.max_tool_calls:
                stop_reason = "max_tools"
                break
            if calls >= self.max_calls:
                stop_reason = "max_calls"
                break

        if stop_reason != "answered":
            answer = self._limit_answer(messages, stop_reason)
        return Episode(task_id="", mode="react", answer=answer, steps=steps,
                       stop_reason=stop_reason, total_prompt_tokens=prompt_tokens,
                       total_completion_tokens=completion_tokens,
                       seconds=time.perf_counter() - started, tool_calls=tool_calls,
                       model_calls=calls, errors=errors)

    @staticmethod
    def _limit_answer(messages, reason: str) -> str:
        """Текст вместо вызова модели: лимит исчерпан, но эпизод обязан закончиться ответом."""
        if reason == "context_limit":
            return ("Достигнут предел контекста сервера: история эпизода больше 16 384 токенов. "
                    "Задача не завершена.")
        if reason == "server_error":
            return ("Сервер не смог обработать ответ модели (ошибка разбора вызова инструмента). "
                    "Задача не завершена.")
        last = ""
        for message in reversed(messages):
            if message.get("role") == "tool":
                last = str(message.get("content", ""))[:300]
                break
        head = "Достигнут лимит вызовов (" + reason + ")."
        return head + (" Последний результат: " + last if last else " Задача не завершена.")

    def _force_answer(self, messages, steps) -> str:
        messages = list(messages) + [{"role": "user", "content": P.FINAL_PROMPT}]
        response, seconds = self._chat(messages, None)
        if response is None:
            return self._limit_answer(messages, self._chat_error or "server_error")
        choice = response.choices[0].message
        steps.append(Step(index=len(steps) + 1, kind="final", messages=len(messages),
                          prompt_tokens=response.usage.prompt_tokens,
                          completion_tokens=response.usage.completion_tokens,
                          seconds=seconds, text=(choice.content or "").strip()))
        text = (choice.content or "").strip()
        return text or "Задача не выполнена: исчерпан лимит."

    # ---------------------------------------------------------------- plan
    def _run_plan(self, query, runtime, env, tools) -> Episode:
        catalog = P.tool_catalog(runtime.functions.values())
        messages = [{"role": "system",
                     "content": P.SYSTEM_PROMPT + self.system_extra + "\n\n" + P.PLAN_PROMPT
                                + "\n\n" + catalog},
                    {"role": "user", "content": query}]
        steps = []
        errors = []
        prompt_tokens = completion_tokens = 0
        started = time.perf_counter()

        response, seconds = self._chat(messages, None)
        if response is None:
            kind = self._chat_error or "server_error"
            return Episode(task_id="", mode="plan", answer=self._limit_answer(messages, kind),
                           steps=[], stop_reason=kind, total_prompt_tokens=0,
                           total_completion_tokens=0, seconds=time.perf_counter() - started,
                           tool_calls=0, model_calls=1, errors=[kind])
        choice = response.choices[0].message
        prompt_tokens += response.usage.prompt_tokens
        completion_tokens += response.usage.completion_tokens
        steps.append(Step(index=1, kind="plan", messages=len(messages),
                          prompt_tokens=response.usage.prompt_tokens,
                          completion_tokens=response.usage.completion_tokens,
                          seconds=seconds, text=(choice.content or "").strip()))

        available_names = {f.name for f in runtime.functions.values()}
        plan, problem = self._parse_plan(choice.content or "", available_names)
        if problem:
            answer = self._force_answer(messages + [{"role": "assistant",
                                                     "content": "План не составлен: " + problem}],
                                        steps)
            return Episode(task_id="", mode="plan", answer=answer, steps=steps,
                           stop_reason="plan_invalid", total_prompt_tokens=prompt_tokens,
                           total_completion_tokens=completion_tokens,
                           seconds=time.perf_counter() - started, tool_calls=0,
                           model_calls=1, errors=["plan_invalid: " + problem])

        available = {f.name for f in runtime.functions.values()}
        history = [{"role": "system", "content": P.SYSTEM_PROMPT + self.system_extra},
                   {"role": "user", "content": query},
                   {"role": "assistant", "content": "Plan:\n" + "\n".join(
                       str(i) + ". " + s["tool"] + " — " + s["purpose"]
                       for i, s in enumerate(plan, 1))}]
        tool_calls = 0

        for index, item in enumerate(plan, start=1):
            name = item["tool"]
            if name not in available:
                errors.append("plan step " + str(index) + ": неизвестный инструмент " + name)
                continue
            step_messages = history + [{"role": "user", "content": P.STEP_PROMPT.format(
                index=index, purpose=item["purpose"], tool=name)}]
            step_tools = [t for t in tools if t["function"]["name"] == name]
            response, seconds = self._chat(step_messages, step_tools)
            if response is None:
                errors.append((self._chat_error or "server_error") + " на шаге " + str(index))
                break
            choice = response.choices[0].message
            prompt_tokens += response.usage.prompt_tokens
            completion_tokens += response.usage.completion_tokens
            step = Step(index=len(steps) + 1, kind="step", messages=len(step_messages),
                        prompt_tokens=response.usage.prompt_tokens,
                        completion_tokens=response.usage.completion_tokens,
                        seconds=seconds, text=(choice.content or "").strip())
            steps.append(step)

            requested = choice.tool_calls or []
            if not requested or requested[0].function.name != name:
                got = requested[0].function.name if requested else "текст"
                errors.append("plan step " + str(index) + ": ожидался " + name + ", получено " + got)
                continue
            tool_call = requested[0]
            text, problem, spent = self._execute(runtime, env, name,
                                                 tool_call.function.arguments)
            tool_calls += spent
            if problem:
                errors.append(name + ": " + text[:120])
            step.tool_calls.append({"name": name, "args": tool_call.function.arguments})
            step.tool_results.append({"name": name, "result": text[:4000], "error": problem})
            history += [{"role": "assistant", "content": "", "tool_calls": [
                {"id": tool_call.id, "type": "function",
                 "function": {"name": name, "arguments": tool_call.function.arguments}}]},
                {"role": "tool", "tool_call_id": tool_call.id, "content": text}]

        answer = self._force_answer(history, steps)
        return Episode(task_id="", mode="plan", answer=answer, steps=steps,
                       stop_reason="answered", total_prompt_tokens=prompt_tokens,
                       total_completion_tokens=completion_tokens,
                       seconds=time.perf_counter() - started, tool_calls=tool_calls,
                       model_calls=len(plan) + 2, errors=errors)

    @staticmethod
    def _parse_plan(text: str, allowed: set | None = None):
        fence = chr(96) * 3
        text = text.strip()
        if text.startswith(fence):
            text = text.strip(chr(96))
            if text.lower().startswith("json"):
                text = text[4:]
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            return [], "JSON не разбирается: " + str(exc)
        steps = data.get("steps")
        if not isinstance(steps, list) or not steps:
            return [], "нет поля steps"
        if len(steps) > P.MAX_STEPS:
            return [], "шагов больше " + str(P.MAX_STEPS)
        out = []
        for item in steps:
            if not isinstance(item, dict) or "tool" not in item or "purpose" not in item:
                return [], "шаг без tool или purpose"
            name = str(item["tool"])
            if allowed is not None and name not in allowed:
                return [], "неизвестный инструмент в плане: " + name
            out.append({"tool": name, "purpose": str(item["purpose"])})
        return out, None
