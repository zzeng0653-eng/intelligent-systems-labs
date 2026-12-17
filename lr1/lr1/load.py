"""Нагрузка: несколько клиентов, каждый берёт следующий запрос из очереди.

Пропускная способность уровня — сумма выходных токенов, делённая на время от
первого отправленного до последнего полученного ответа (работа, п. 4.3).
"""

from __future__ import annotations

import asyncio
import time
from typing import Any, Sequence

from openai import AsyncOpenAI


async def _one(client: AsyncOpenAI, model: str, messages, max_tokens: int,
               request_id: str, condition: str) -> dict[str, Any]:
    t0 = time.perf_counter()
    started = time.time()
    record: dict[str, Any] = {
        "request_id": request_id, "condition": condition, "prompt_tokens": None,
        "output_tokens": None, "ttft_s": None, "tpot_s": None, "e2e_s": None,
        "finish_reason": None, "fragments": 0, "status": "ok", "error": None,
        "started_at": started, "ended_at": None,
    }
    try:
        stream = await client.chat.completions.create(
            model=model, messages=messages, max_tokens=int(max_tokens),
            temperature=0.0, stream=True, stream_options={"include_usage": True},
            extra_body={"ignore_eos": True},
        )
        t1 = t_last = None
        usage = None
        fragments = 0
        async for chunk in stream:
            if getattr(chunk, "usage", None) is not None:
                usage = chunk.usage
            if not getattr(chunk, "choices", None):
                continue
            choice = chunk.choices[0]
            if choice.finish_reason:
                record["finish_reason"] = choice.finish_reason
            delta = getattr(choice, "delta", None)
            piece = getattr(delta, "content", None) if delta is not None else None
            if piece:
                now = time.perf_counter()
                if t1 is None:
                    t1 = now
                t_last = now
                fragments += 1
        t_end = t_last if t_last is not None else time.perf_counter()
        n = int(usage.completion_tokens) if usage is not None else None
        record.update({
            "prompt_tokens": int(usage.prompt_tokens) if usage is not None else None,
            "output_tokens": n,
            "ttft_s": (t1 - t0) if t1 is not None else None,
            "e2e_s": t_end - t0,
            "fragments": fragments,
            "ended_at": time.time(),
        })
        record["tpot_s"] = (t_end - t1) / (n - 1) if (t1 is not None and n and n > 1) else None
        if t1 is None:
            record["status"] = "empty"
    except Exception as exc:  # noqa: BLE001
        record["status"] = "error"
        record["error"] = f"{type(exc).__name__}: {exc}"
        record["e2e_s"] = time.perf_counter() - t0
        record["ended_at"] = time.time()
    return record


async def _level(base_url: str, model: str, jobs: Sequence[dict[str, Any]], clients: int,
                 max_tokens: int, condition: str) -> list[dict[str, Any]]:
    queue: asyncio.Queue = asyncio.Queue()
    for job in jobs:
        queue.put_nowait(job)
    results: list[dict[str, Any]] = []

    async def worker(index: int) -> None:
        client = AsyncOpenAI(base_url=base_url, api_key="none", timeout=1800.0)
        while True:
            try:
                job = queue.get_nowait()
            except asyncio.QueueEmpty:
                return
            record = await _one(client, model, job["messages"], max_tokens,
                                job["request_id"], condition)
            results.append(record)

    await asyncio.gather(*[worker(i) for i in range(clients)])
    return results


def run_level(base_url: str, model: str, jobs: Sequence[dict[str, Any]], *,
              clients: int, max_tokens: int, condition: str) -> list[dict[str, Any]]:
    return asyncio.run(_level(base_url, model, jobs, clients, max_tokens, condition))
