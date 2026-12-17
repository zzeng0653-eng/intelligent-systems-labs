"""Вызов модели с JSON Schema (работа, п. 2.4, 3.3)."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

from openai import OpenAI


@dataclass
class Answer:
    raw: str
    seconds: float
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    status: str = "ok"
    error: str | None = None


class JsonClient:
    def __init__(self, base_url: str, model: str, *, api_key: str = "none",
                 temperature: float = 0.0, max_tokens: int = 128,
                 timeout_s: float = 900.0) -> None:
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self._client = OpenAI(base_url=base_url, api_key=api_key, timeout=timeout_s)

    def ask(self, messages: list[dict[str, str]], schema: dict[str, Any]) -> Answer:
        start = time.perf_counter()
        try:
            response = self._client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                response_format=schema,
            )
            seconds = time.perf_counter() - start
            usage = getattr(response, "usage", None)
            choice = response.choices[0] if response.choices else None
            raw = (choice.message.content if choice and choice.message else "") or ""
            return Answer(
                raw=raw,
                seconds=seconds,
                prompt_tokens=int(usage.prompt_tokens) if usage else None,
                completion_tokens=int(usage.completion_tokens) if usage else None,
                status="ok" if raw.strip() else "empty",
            )
        except Exception as exc:  # noqa: BLE001 — отказ записи не должен рушить серию
            return Answer(raw="", seconds=time.perf_counter() - start,
                          status="error", error=f"{type(exc).__name__}: {exc}")
