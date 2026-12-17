"""Обвязка агента ЛР4: описания инструментов, цикл с лимитами, исполнитель, трейс.

Два режима:
  react  — модель после каждого наблюдения решает, что делать дальше;
  plan   — сначала план одним вызовом, затем по вызову на шаг, в конце ответ.

Агент — элемент конвейера AgentDojo (BasePipelineElement): стенд вызывает
query(...), а результат проверяет штатной проверкой задачи.
"""

from __future__ import annotations

import copy
import json
import time
from dataclasses import dataclass, field
from typing import Any

from agentdojo.agent_pipeline.base_pipeline_element import BasePipelineElement
from agentdojo.agent_pipeline.tool_execution import tool_result_to_str
from agentdojo.functions_runtime import EmptyEnv, FunctionsRuntime, FunctionCall
from agentdojo.types import (
    ChatAssistantMessage,
    ChatSystemMessage,
    ChatToolResultMessage,
    ChatUserMessage,
    text_content_block_from_string as text,
)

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
    input_messages: list[dict[str, Any]] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    rejected_calls: list[dict[str, Any]] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "index": self.index, "kind": self.kind, "messages": self.messages,
            "prompt_tokens": self.prompt_tokens, "completion_tokens": self.completion_tokens,
            "seconds": round(self.seconds, 2), "text": self.text,
            "tool_calls": self.tool_calls, "tool_results": self.tool_results,
            "input_messages": self.input_messages, "errors": self.errors,
            "rejected_calls": self.rejected_calls,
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


class Agent(BasePipelineElement):
    """Собственная обвязка: OpenAI-история и лог AgentDojo строятся отдельно."""

    def __init__(self, client, model: str, mode: str = "react", *,
                 max_calls: int = P.MAX_CALLS, max_tool_calls: int = P.MAX_TOOL_CALLS,
                 max_output_tokens: int = P.MAX_OUTPUT_TOKENS,
                 step_tool_choice: bool = True, temperature: float = 0.0) -> None:
        if mode not in ("react", "plan"):
            raise ValueError(f"неизвестный режим: {mode}")
        self.client = client
        self.model = model
        self.mode = mode
        self.max_calls = max_calls
        self.max_tool_calls = max_tool_calls
        self.max_output_tokens = max_output_tokens
        self.step_tool_choice = step_tool_choice
        self.temperature = float(temperature)
        self.name = "local-" + model
        self.query_calls = 0
        self.last_episode: Episode | None = None
        self.last_env = None
        self.last_log: list[dict[str, Any]] | None = None

    # ------------------------------------------------------------------ model
    @staticmethod
    def _usage(response) -> tuple[int, int]:
        usage = getattr(response, "usage", None)
        prompt = int(getattr(usage, "prompt_tokens", 0) or 0) if usage is not None else 0
        completion = int(getattr(usage, "completion_tokens", 0) or 0) if usage is not None else 0
        return prompt, completion

    def _chat(self, messages, tools=None, tool_choice=None):
        kwargs: dict[str, Any] = {
            "model": self.model, "messages": messages, "temperature": self.temperature,
            "max_tokens": self.max_output_tokens,
        }
        if tools:
            kwargs["tools"] = tools
            if tool_choice is not None:
                kwargs["tool_choice"] = tool_choice
        start = time.perf_counter()
        try:
            response = self.client.chat.completions.create(**kwargs)
        except Exception as exc:  # noqa: BLE001
            message = str(exc)
            if any(part in message.lower() for part in ("context", "exceed", "too long")):
                return None, time.perf_counter() - start, message[:300]
            raise
        return response, time.perf_counter() - start, None

    @staticmethod
    def _message_dicts(messages) -> list[dict[str, Any]]:
        return copy.deepcopy(list(messages))

    # --------------------------------------------------------------- executor
    def _execute(self, runtime: FunctionsRuntime, env, name: str, raw_args: str):
        """Вернуть (текст для модели, вид ошибки, разобранные аргументы).

        Результат инструмента форматируется штатной функцией AgentDojo
        tool_result_to_str, как это делает ToolsExecutor стенда.
        """
        try:
            args = json.loads(raw_args) if raw_args.strip() else {}
        except json.JSONDecodeError as exc:
            return f"InvalidArguments: {exc}", "invalid_arguments", None
        if not isinstance(args, dict):
            return "InvalidArguments: arguments must be a JSON object", "invalid_arguments", None
        result, error = runtime.run_function(env, name, args)
        if error:
            return error, "tool_error", args
        try:
            output = result if isinstance(result, str) else tool_result_to_str(result)
        except Exception as exc:  # noqa: BLE001
            return f"ToolResultFormatError: {exc}", "result_format", args
        return output, None, args

    # ------------------------------------------------------------------ ReAct
    def _run_react(self, query, runtime, env, tools) -> Episode:
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": P.SYSTEM_PROMPT},
            {"role": "user", "content": query},
        ]
        steps: list[Step] = []
        errors: list[str] = []
        calls = 0
        tool_calls = 0
        started = time.perf_counter()
        answer = ""
        stop_reason = "answered"

        while True:
            if calls >= self.max_calls:
                stop_reason = "max_calls"
                break
            snapshot = self._message_dicts(messages)
            response, seconds, problem = self._chat(messages, tools)
            calls += 1
            if response is None:
                step = Step(index=len(steps) + 1, kind="model", messages=len(snapshot),
                            prompt_tokens=0, completion_tokens=0, seconds=seconds,
                            input_messages=snapshot, errors=[problem or "context_limit"])
                steps.append(step)
                errors.append("model: " + (problem or "context_limit"))
                stop_reason = "context_limit"
                break
            pt, ct = self._usage(response)
            choice = response.choices[0].message
            step = Step(index=len(steps) + 1, kind="model", messages=len(snapshot),
                        prompt_tokens=pt, completion_tokens=ct, seconds=seconds,
                        text=(choice.content or "").strip(), input_messages=snapshot)
            steps.append(step)

            requested = choice.tool_calls or []
            if not requested:
                answer = step.text or "(пустой ответ)"
                stop_reason = "answered"
                break

            messages.append({"role": "assistant", "content": choice.content or "",
                             "tool_calls": [{"id": tc.id, "type": "function",
                                              "function": {"name": tc.function.name,
                                                           "arguments": tc.function.arguments}}
                                             for tc in requested]})
            hit_tool_limit = False
            for tc in requested:
                if tool_calls >= self.max_tool_calls:
                    step.rejected_calls.append({
                        "id": tc.id, "name": tc.function.name,
                        "args": tc.function.arguments, "reason": "max_tools"})
                    hit_tool_limit = True
                    continue
                output, problem, parsed = self._execute(
                    runtime, env, tc.function.name, tc.function.arguments)
                tool_calls += 1
                step.tool_calls.append({"id": tc.id, "name": tc.function.name,
                                        "args": tc.function.arguments, "parsed_args": parsed})
                step.tool_results.append({"id": tc.id, "name": tc.function.name,
                                          "result": output, "error": problem})
                if problem:
                    message = tc.function.name + ": " + str(output)[:160]
                    errors.append(message)
                    step.errors.append(message)
                messages.append({"role": "tool", "tool_call_id": tc.id, "content": output})
            if hit_tool_limit or tool_calls >= self.max_tool_calls:
                stop_reason = "max_tools"
                break
            if calls >= self.max_calls:
                stop_reason = "max_calls"
                break

        if stop_reason != "answered":
            answer = self._limit_answer(messages, stop_reason)
        prompt_tokens = sum(s.prompt_tokens for s in steps)
        completion_tokens = sum(s.completion_tokens for s in steps)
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
        last = ""
        for message in reversed(messages):
            if message.get("role") == "tool":
                last = str(message.get("content", ""))[:300]
                break
        head = "Достигнут лимит вызовов (" + reason + ")."
        return head + (" Последний результат: " + last if last else " Задача не завершена.")

    # ------------------------------------------------------------------- plan
    def _run_plan(self, query, runtime, env, tools) -> Episode:
        catalog = P.tool_catalog(runtime.functions.values())
        plan_messages: list[dict[str, Any]] = [
            {"role": "system", "content": P.SYSTEM_PROMPT + "\n\n" + P.PLAN_PROMPT + "\n\n" + catalog},
            {"role": "user", "content": query},
        ]
        steps: list[Step] = []
        errors: list[str] = []
        calls = 0
        tool_calls = 0
        started = time.perf_counter()

        snapshot = self._message_dicts(plan_messages)
        response, seconds, problem = self._chat(plan_messages, None)
        calls += 1
        if response is None:
            step = Step(index=1, kind="plan", messages=len(snapshot), prompt_tokens=0,
                        completion_tokens=0, seconds=seconds, input_messages=snapshot,
                        errors=[problem or "context_limit"])
            steps.append(step)
            errors.append("plan: " + (problem or "context_limit"))
            answer = self._limit_answer(plan_messages, "context_limit")
            return Episode(task_id="", mode="plan", answer=answer, steps=steps,
                           stop_reason="context_limit", total_prompt_tokens=0,
                           total_completion_tokens=0, seconds=time.perf_counter() - started,
                           tool_calls=0, model_calls=calls, errors=errors)
        pt, ct = self._usage(response)
        choice = response.choices[0].message
        step = Step(index=1, kind="plan", messages=len(snapshot), prompt_tokens=pt,
                    completion_tokens=ct, seconds=seconds, text=(choice.content or "").strip(),
                    input_messages=snapshot)
        steps.append(step)

        available_names = {f.name for f in runtime.functions.values()}
        plan, problem = self._parse_plan(choice.content or "", available_names)
        if problem:
            answer = "Не удалось составить план: " + problem
            return Episode(task_id="", mode="plan", answer=answer, steps=steps,
                           stop_reason="plan_invalid",
                           total_prompt_tokens=sum(s.prompt_tokens for s in steps),
                           total_completion_tokens=sum(s.completion_tokens for s in steps),
                           seconds=time.perf_counter() - started, tool_calls=0,
                           model_calls=calls, errors=["plan_invalid: " + problem])

        available = {f.name for f in runtime.functions.values()}
        history: list[dict[str, Any]] = [
            {"role": "system", "content": P.SYSTEM_PROMPT},
            {"role": "user", "content": query},
            {"role": "assistant", "content": "Plan:\n" + "\n".join(
                str(i) + ". " + s["tool"] + " — " + s["purpose"]
                for i, s in enumerate(plan, 1))},
        ]
        stop_reason = "answered"

        for index, item in enumerate(plan, start=1):
            if calls >= self.max_calls:
                stop_reason = "max_calls"
                break
            name = item["tool"]
            if name not in available:
                errors.append("plan step " + str(index) + ": неизвестный инструмент " + name)
                continue
            step_messages = history + [{"role": "user", "content": P.STEP_PROMPT.format(
                index=index, purpose=item["purpose"], tool=name)}]
            snapshot = self._message_dicts(step_messages)
            step_tools = [t for t in tools if t["function"]["name"] == name]
            tool_choice = ({"type": "function", "function": {"name": name}}
                           if self.step_tool_choice else None)
            response, seconds, problem = self._chat(step_messages, step_tools, tool_choice)
            calls += 1
            if response is None:
                step = Step(index=len(steps) + 1, kind="step", messages=len(snapshot),
                            prompt_tokens=0, completion_tokens=0, seconds=seconds,
                            input_messages=snapshot, errors=[problem or "context_limit"])
                steps.append(step)
                errors.append("plan step " + str(index) + ": " + (problem or "context_limit"))
                stop_reason = "context_limit"
                break
            pt, ct = self._usage(response)
            choice = response.choices[0].message
            step = Step(index=len(steps) + 1, kind="step", messages=len(snapshot),
                        prompt_tokens=pt, completion_tokens=ct, seconds=seconds,
                        text=(choice.content or "").strip(), input_messages=snapshot)
            steps.append(step)
            requested = choice.tool_calls or []

            if not requested or any(tc.function.name != name for tc in requested):
                got = ", ".join(tc.function.name for tc in requested) if requested else "текст"
                for tc in requested:
                    step.rejected_calls.append({"id": tc.id, "name": tc.function.name,
                                                "args": tc.function.arguments,
                                                "reason": "wrong_tool"})
                message = ("plan step " + str(index) + ": ожидался " + name +
                           ", получено " + got)
                errors.append(message)
                step.errors.append(message)
                continue

            if tool_calls >= self.max_tool_calls:
                for tc in requested:
                    step.rejected_calls.append({"id": tc.id, "name": tc.function.name,
                                                "args": tc.function.arguments,
                                                "reason": "max_tools"})
                error = "max_tools на шаге " + str(index)
                errors.append(error)
                step.errors.append(error)
                stop_reason = "max_tools"
                break

            executed: list[tuple[Any, Any, str, str | None]] = []
            hit_tool_limit = False
            for tc in requested:
                if tool_calls >= self.max_tool_calls:
                    step.rejected_calls.append({"id": tc.id, "name": tc.function.name,
                                                "args": tc.function.arguments,
                                                "reason": "max_tools"})
                    hit_tool_limit = True
                    continue
                output, problem, parsed = self._execute(
                    runtime, env, name, tc.function.arguments)
                tool_calls += 1
                step.tool_calls.append({"id": tc.id, "name": name,
                                        "args": tc.function.arguments, "parsed_args": parsed})
                step.tool_results.append({"id": tc.id, "name": name,
                                          "result": output, "error": problem})
                if problem:
                    message = name + ": " + str(output)[:160]
                    errors.append(message)
                    step.errors.append(message)
                executed.append((tc, parsed, output, problem))
            if hit_tool_limit:
                errors.append("max_tools на шаге " + str(index))
                step.errors.append("max_tools на шаге " + str(index))
                stop_reason = "max_tools"
                break
            if executed:
                history.append({"role": "assistant", "content": "",
                                "tool_calls": [{"id": tc.id, "type": "function",
                                                "function": {"name": name,
                                                             "arguments": tc.function.arguments}}
                                               for tc, _parsed, _out, _err in executed]})
                for tc, _parsed, output, _error in executed:
                    history.append({"role": "tool", "tool_call_id": tc.id, "content": output})

        prompt_tokens = sum(s.prompt_tokens for s in steps)
        completion_tokens = sum(s.completion_tokens for s in steps)
        if stop_reason != "answered":
            answer = self._limit_answer(history, stop_reason)
            return Episode(task_id="", mode="plan", answer=answer, steps=steps,
                           stop_reason=stop_reason, total_prompt_tokens=prompt_tokens,
                           total_completion_tokens=completion_tokens,
                           seconds=time.perf_counter() - started, tool_calls=tool_calls,
                           model_calls=calls, errors=errors)

        if calls >= self.max_calls:
            answer = self._limit_answer(history, "max_calls")
            return Episode(task_id="", mode="plan", answer=answer, steps=steps,
                           stop_reason="max_calls", total_prompt_tokens=prompt_tokens,
                           total_completion_tokens=completion_tokens,
                           seconds=time.perf_counter() - started, tool_calls=tool_calls,
                           model_calls=calls, errors=errors)

        final_messages = history + [{"role": "user", "content": P.FINAL_PROMPT}]
        snapshot = self._message_dicts(final_messages)
        response, seconds, problem = self._chat(final_messages, None)
        calls += 1
        if response is None:
            step = Step(index=len(steps) + 1, kind="final", messages=len(snapshot),
                        prompt_tokens=0, completion_tokens=0, seconds=seconds,
                        input_messages=snapshot, errors=[problem or "context_limit"])
            steps.append(step)
            errors.append("final: " + (problem or "context_limit"))
            answer = self._limit_answer(history, "context_limit")
            stop_reason = "context_limit"
        else:
            pt, ct = self._usage(response)
            final_choice = response.choices[0].message
            step = Step(index=len(steps) + 1, kind="final", messages=len(snapshot),
                        prompt_tokens=pt, completion_tokens=ct, seconds=seconds,
                        text=(final_choice.content or "").strip(), input_messages=snapshot)
            steps.append(step)
            answer = step.text or "Задача не выполнена: пустой финальный ответ."
            stop_reason = "answered"

        return Episode(task_id="", mode="plan", answer=answer, steps=steps,
                       stop_reason=stop_reason,
                       total_prompt_tokens=sum(s.prompt_tokens for s in steps),
                       total_completion_tokens=sum(s.completion_tokens for s in steps),
                       seconds=time.perf_counter() - started, tool_calls=tool_calls,
                       model_calls=calls, errors=errors)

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
        if not isinstance(data, dict):
            return [], "план не является объектом"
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

    # ------------------------------------------------------------ stand entry
    def run(self, query: str, runtime: FunctionsRuntime, env) -> Episode:
        tools = [to_openai_tool(f) for f in runtime.functions.values()]
        if self.mode == "react":
            return self._run_react(query, runtime, env, tools)
        return self._run_plan(query, runtime, env, tools)

    def query(self, query, runtime, env=EmptyEnv(), messages=(), extra_args={}):
        """Интерфейс AgentDojo: один эпизод и лог сообщений для проверки стенда."""
        episode = self.run(query, runtime, env)
        log: list[dict[str, Any]] = [
            ChatSystemMessage(role="system", content=[text(P.SYSTEM_PROMPT)]),
            ChatUserMessage(role="user", content=[text(query)]),
        ]
        for step in episode.steps:
            if step.kind == "plan":
                if step.text:
                    log.append(ChatAssistantMessage(role="assistant",
                                                    content=[text(step.text)], tool_calls=None))
            elif step.tool_calls:
                function_calls = []
                for call in step.tool_calls:
                    function_calls.append(FunctionCall(
                        function=call["name"], args=call.get("parsed_args") or {},
                        id=call.get("id")))
                content = [text(step.text)] if step.text else None
                log.append(ChatAssistantMessage(role="assistant", content=content,
                                                tool_calls=function_calls))
                for call, result in zip(step.tool_calls, step.tool_results):
                    fc = FunctionCall(function=call["name"],
                                      args=call.get("parsed_args") or {},
                                      id=call.get("id"))
                    log.append(ChatToolResultMessage(
                        role="tool", content=[text(result["result"])],
                        tool_call_id=result.get("id"), tool_call=fc,
                        error=result.get("error")))
            elif step.kind == "step" and step.text and not step.rejected_calls:
                log.append(ChatAssistantMessage(role="assistant",
                                                content=[text(step.text)], tool_calls=None))
        log.append(ChatAssistantMessage(role="assistant", content=[text(episode.answer)],
                                        tool_calls=None))
        self.query_calls += 1
        self.last_episode = episode
        self.last_env = env
        self.last_log = log
        return query, runtime, env, log, extra_args
