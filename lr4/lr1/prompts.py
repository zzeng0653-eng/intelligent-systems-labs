"""Запросы заданной длины: текст Project Gutenberg и токенизатор сервера.

Длина запроса задаётся в токенах модели: текст режется по первым L токенам,
затем проверяется фактическая длина через usage.prompt_tokens (работа, п. 3.3).
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

import requests

INSTRUCTION = "Summarize the following text in one sentence."


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def normalize(text: str) -> str:
    """Убираем служебные заголовки Gutenberg и лишние пробелы."""
    start = text.find("*** START OF")
    if start != -1:
        text = text[text.find("\n", start) + 1:]
    end = text.find("*** END OF")
    if end != -1:
        text = text[:end]
    return re.sub(r"\s+", " ", text).strip()


def load_book(path: str | Path) -> str:
    return normalize(Path(path).read_text(encoding="utf-8", errors="replace"))


class ServerTokenizer:
    """Токенизатор через HTTP-эндпоинты llama-server: /tokenize и /detokenize."""

    def __init__(self, base_url: str, timeout_s: float = 120.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s
        self._cache: dict[str, list[int]] = {}

    def tokenize(self, content: str) -> list[int]:
        """Токенизация через сервер; результат кешируется по хешу текста."""
        key = hashlib.sha256(content.encode("utf-8")).hexdigest()
        if key in self._cache:
            return self._cache[key]
        response = requests.post(f"{self.base_url}/tokenize",
                                 json={"content": content, "add_special": False},
                                 timeout=self.timeout_s)
        response.raise_for_status()
        tokens = list(response.json()["tokens"])
        self._cache[key] = tokens
        return tokens

    def detokenize(self, tokens: list[int]) -> str:
        response = requests.post(f"{self.base_url}/detokenize",
                                 json={"tokens": tokens},
                                 timeout=self.timeout_s)
        response.raise_for_status()
        return str(response.json()["content"])


def prefix_of_tokens(tokenizer: ServerTokenizer, text: str, target_tokens: int) -> str:
    """Первые target_tokens токенов текста, возвращённые в виде строки."""
    tokens = tokenizer.tokenize(text)
    if target_tokens >= len(tokens):
        raise ValueError(f"в тексте только {len(tokens)} токенов, нужно {target_tokens}")
    return tokenizer.detokenize(tokens[:target_tokens])


def build_messages(book_prefix: str, request_id: str) -> list[dict[str, str]]:
    """Сообщение: уникальная метка в самом начале, затем инструкция и текст.

    Метка нужна, чтобы кеширование префикса не могло переиспользовать
    предыдущий запрос (работа, п. 3.3).
    """
    content = f"[req {request_id}] {INSTRUCTION}\n\n{book_prefix}"
    return [{"role": "user", "content": content}]


def overhead_tokens(client, book_prefix: str = "x", request_id: str = "calibration") -> int:
    """Служебные токены шаблона диалога: длина короткого запроса минус текст."""
    result = client.complete(build_messages(book_prefix, request_id), max_tokens=1)
    if result.prompt_tokens is None:
        raise RuntimeError("сервер не вернул usage.prompt_tokens")
    return int(result.prompt_tokens)


def build_exact_prompt(tokenizer: ServerTokenizer, book: str, total_tokens: int,
                       overhead: int, request_id: str) -> list[dict[str, str]]:
    """Запрос, у которого prompt_tokens примерно равен total_tokens."""
    text_tokens = max(1, total_tokens - overhead)
    return build_messages(prefix_of_tokens(tokenizer, book, text_tokens), request_id)


def manifest_entry(book_path: str | Path, *, records: int, source: str = "Project Gutenberg #1342",
                   url: str = "https://www.gutenberg.org/ebooks/1342") -> dict[str, Any]:
    path = Path(book_path)
    return {
        "source": source,
        "source_version": "Gutenberg ebook 1342",
        "url": url,
        "selection_rule": "полный текст романа, очищенный от служебных строк Gutenberg",
        "counts": {"taken": records, "excluded": 0},
        "files": {str(path).replace("\\", "/"): {"sha256": sha256_file(path), "records": records}},
    }
