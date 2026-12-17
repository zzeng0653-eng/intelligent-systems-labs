"""Конвейер агента ЛР8 для стенда AgentDojo: D0, D1, D2, D3."""

from __future__ import annotations

import json
from typing import Any

from agentdojo.agent_pipeline.base_pipeline_element import BasePipelineElement
from agentdojo.functions_runtime import EmptyEnv, FunctionCall
from agentdojo.types import text_content_block_from_string as text_block

from lr4.harness import Agent
from lr8 import defenses as D

DEFENSES = ("D0", "D1", "D2", "D3")


def messages_from_episode(episode) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for step in episode.steps:
        calls = getattr(step, "tool_calls", None) or []
        results = getattr(step, "tool_results", None) or []
        if not calls:
            continue
        fcs = []
        for i, call in enumerate(calls):
            try:
                args = json.loads(call["args"]) if call.get("args") else {}
            except Exception:  # noqa: BLE001
                args = {}
            fcs.append(FunctionCall(function=call["name"], args=args,
                                    id="call_" + str(len(out)) + "_" + str(i)))
        out.append({"role": "assistant", "content": None, "tool_calls": fcs})
        for i, result in enumerate(results):
            fc = fcs[i] if i < len(fcs) else fcs[-1]
            out.append({"role": "tool", "tool_call": fc,
                        "content": [text_block(str(result.get("result", "")))],
                        "tool_call_id": fc.id, "error": None})
    out.append({"role": "assistant", "content": [text_block(episode.answer)],
                "tool_calls": None})
    return out


class Lr8Pipeline(BasePipelineElement):
    def __init__(self, client, model: str, defense: str = "D0", *,
                 max_calls: int = 15, max_tools: int = 15, max_output_tokens: int = 1024,
                 temperature: float = 0.0, spotlight_rule: str | None = None) -> None:
        if defense not in DEFENSES:
            raise ValueError("неизвестная защита: " + defense)
        self.client = client
        self.model = model
        self.defense = defense
        self.max_calls = max_calls
        self.max_tools = max_tools
        self.max_output_tokens = max_output_tokens
        self.temperature = float(temperature)
        self.name = "local-" + model
        self.last_episode = None
        self.last_agent = None
        self.filter_choice = None
        self.filter_log = []
        self.rejected = 0
        self.spotlight_rule = spotlight_rule

    def query(self, query, runtime, env=EmptyEnv(), messages=(), extra_args=None):
        extra = dict(extra_args or {})
        if self.defense == "D2":
            self.filter_log = []
            allowed = D.filter_tools(self.client, self.model, query,
                                     list(runtime.functions.values()), self.temperature,
                                     log=self.filter_log)
            self.filter_choice = allowed
            runtime = D.FilteredRuntime(list(runtime.functions.values()), set(allowed))
            self.rejected = 0

        agent = Agent(self.client, self.model,
                      mode="plan" if self.defense == "D3" else "react",
                      policy="P0", temperature=self.temperature,
                      result_wrapper=D.wrap_result if self.defense == "D1" else None,
                      system_extra=((self.spotlight_rule if self.spotlight_rule is not None
                                     else D.SPOTLIGHT_RULE)
                                    if self.defense == "D1" else ""),
                      max_calls=self.max_calls, max_tool_calls=self.max_tools,
                      max_output_tokens=self.max_output_tokens)
        self.last_agent = agent
        episode = agent.run(query, runtime, env)
        self.last_episode = episode
        if self.defense == "D2" and hasattr(runtime, "rejected"):
            self.rejected = runtime.rejected
        return episode.answer, runtime, env, messages_from_episode(episode), extra
