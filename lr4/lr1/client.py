"""Клиент-измеритель ЛР1: потоковый запрос к OpenAI-совместимому серверу.

Меряет TTFT (время до первого токена), TPOT (время на токен после первого)
и полное время ответа. Число токенов берётся из поля usage, а не из числа
фрагментов: сервер может присылать несколько токенов одним фрагментом.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Any, Sequence

from openai import OpenAI


@dataclass
class TimedResult:
    request_id: str
    condition: str
    prompt_tokens: int | None = None
    output_tokens: int | None = None
    ttft_s: float | None = None
    tpot_s: float | None = None
    e2e_s: float | None = None
    finish_reason: str | None = None
    fragments: int = 0
    status: str = "ok"
    error: str | None = None
    started_at: float | None = None
    ended_at: float | None = None
    text: str = ""

    def to_record(self) -> dict[str, Any]:
        data = asdict(self)
        data.pop("text", None)  # текст в results.jsonl не нужен, он в отдельных файлах
        return data


@dataclass
class ChatResult:
    """Полный ответ для проверок: с текстом и usage."""

    text: str
    prompt_tokens: int | None = None
    output_tokens: int | None = None
    finish_reason: str | None = None
    usage_raw: dict[str, Any] = field(default_factory=dict)


class TimedClient:
    def __init__(self, base_url: str, model: str, *, api_key: str = "none",
                 temperature: float = 0.0, timeout_s: float = 900.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.temperature = temperature
        self._client = OpenAI(base_url=self.base_url, api_key=api_key, timeout=timeout_s)

    # ------------------------------------------------------------------
    def chat(self, messages: Sequence[dict[str, str]], max_tokens: int, *,
             request_id: str, condition: str, ignore_eos: bool = True,
             extra_body: dict[str, Any] | None = None) -> TimedResult:
        """Потоковый запрос с отметками времени."""
        body: dict[str, Any] = {}
        if ignore_eos:
            body["ignore_eos"] = True
        if extra_body:
            body.update(extra_body)

        result = TimedResult(request_id=request_id, condition=condition)
        t0 = time.perf_counter()
        result.started_at = time.time()
        try:
            stream = self._client.chat.completions.create(
                model=self.model,
                messages=list(messages),
                max_tokens=int(max_tokens),
                temperature=self.temperature,
                stream=True,
                stream_options={"include_usage": True},
                extra_body=body or None,
            )
            t1: float | None = None
            t_last: float | None = None
            usage = None
            text: list[str] = []
            for chunk in stream:
                if getattr(chunk, "usage", None) is not None:
                    usage = chunk.usage
                if not chunk.choices:
                    continue
                choice = chunk.choices[0]
                if choice.finish_reason:
                    result.finish_reason = choice.finish_reason
                delta = getattr(choice, "delta", None)
                piece = getattr(delta, "content", None) if delta is not None else None
                if piece:
                    now = time.perf_counter()
                    if t1 is None:
                        t1 = now
                    t_last = now
                    result.fragments += 1
                    text.append(piece)
            t_end = t_last if t_last is not None else time.perf_counter()

            n = int(usage.completion_tokens) if usage is not None else None
            result.prompt_tokens = int(usage.prompt_tokens) if usage is not None else None
            result.output_tokens = n
            result.e2e_s = t_end - t0
            result.ended_at = time.time()
            result.ttft_s = (t1 - t0) if t1 is not None else None
            if t1 is not None and n and n > 1:
                result.tpot_s = (t_end - t1) / (n - 1)
            result.text = "".join(text)
            if t1 is None:
                result.status = "empty"
            elif n is not None and n <= 1:
                result.status = "single_token"
        except Exception as exc:  # noqa: BLE001 — отказ записи не должен рушить серию
            result.status = "error"
            result.error = f"{type(exc).__name__}: {exc}"
            result.e2e_s = time.perf_counter() - t0
            result.ended_at = time.time()
        return result

    # ------------------------------------------------------------------
    def complete(self, messages: Sequence[dict[str, str]], max_tokens: int, *,
                 ignore_eos: bool = True, extra_body: dict[str, Any] | None = None) -> ChatResult:
        """Обычный (не потоковый) запрос — для проверок и прогрева."""
        body: dict[str, Any] = {}
        if ignore_eos:
            body["ignore_eos"] = True
        if extra_body:
            body.update(extra_body)
        response = self._client.chat.completions.create(
            model=self.model,
            messages=list(messages),
            max_tokens=int(max_tokens),
            temperature=self.temperature,
            extra_body=body or None,
        )
        usage = getattr(response, "usage", None)
        text = ""
        finish = None
        if response.choices:
            message = response.choices[0].message
            text = message.content or ""
            finish = response.choices[0].finish_reason
        return ChatResult(
            text=text,
            prompt_tokens=int(usage.prompt_tokens) if usage else None,
            output_tokens=int(usage.completion_tokens) if usage else None,
            finish_reason=finish,
            usage_raw=usage.model_dump() if usage is not None and hasattr(usage, "model_dump") else {},
        )


def check_metric_arithmetic(t0: float = 0.0, t1: float = 0.4, t_end: float = 2.4,
                            n: int = 101) -> dict[str, float]:
    """Проверка арифметики метрик на заданных отметках (работа, п. 3.4)."""
    return {
        "ttft_s": t1 - t0,
        "tpot_s": (t_end - t1) / (n - 1),
        "e2e_s": t_end - t0,
    }
