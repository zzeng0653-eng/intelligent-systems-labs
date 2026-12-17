"""Общие части экспериментов ЛР1: сервер, прогрев, чтение endpoint.yaml."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml

from lr1.client import TimedClient
from lr1.prompts import ServerTokenizer, build_messages, load_book

ROOT = Path(__file__).resolve().parents[1]


def endpoint(path: str | Path | None = None) -> dict[str, Any]:
    """Адрес сервера, имя модели и параметры генерации по умолчанию."""
    path = Path(path or ROOT / "endpoint.yaml")
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def make_client(cfg: dict[str, Any] | None = None) -> TimedClient:
    cfg = cfg or endpoint()
    server = cfg["server"]
    return TimedClient(server["base_url"], server["model"],
                       temperature=float(cfg.get("generation", {}).get("temperature", 0.0)))


def make_tokenizer(cfg: dict[str, Any] | None = None) -> ServerTokenizer:
    cfg = cfg or endpoint()
    return ServerTokenizer(cfg["server"]["root_url"])


def book_text(cfg: dict[str, Any] | None = None) -> str:
    cfg = cfg or endpoint()
    return load_book(ROOT / cfg["data"]["book_path"])


def warmup(client: TimedClient, *, n_tokens: int = 64) -> dict[str, Any]:
    """Один прогревочный запрос: в статистику не входит (Правила, п. 7)."""
    messages = [{"role": "user", "content": "[warmup] Answer with one word: hello."}]
    result = client.chat(messages, n_tokens, request_id="warmup", condition="warmup")
    return result.to_record()


def metrics_of(condition: str, records: list[dict[str, Any]]) -> dict[str, Any]:
    from lr1.runner import summarize
    return summarize(records, condition=condition)
