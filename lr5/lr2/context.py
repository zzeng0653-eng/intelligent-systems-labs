"""Сборка контекста в бюджете токенов (работа, п. 2.3, 3.3).

Документы добавляются по рангу; предложения нумеруются исходными номерами.
Если очередной документ не помещается целиком, добавляется столько его
предложений, сколько влезает, и сборка останавливается.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

# запас: шаблон диалога и служебные токены сервера
DEFAULT_BUDGET = 2048
TEMPLATE_RESERVE = 40


@dataclass
class ContextResult:
    text: str
    tokens: int
    documents: list[dict[str, Any]] = field(default_factory=list)
    stopped_early: bool = False

    def sentences_of(self, doc_id: str) -> list[int]:
        for doc in self.documents:
            if doc["doc_id"] == doc_id:
                return list(doc["sentences"])
        return []

    @property
    def doc_ids(self) -> list[str]:
        return [doc["doc_id"] for doc in self.documents]


def render_document(doc_id: str, doc: dict[str, Any], sentences: list[int]) -> str:
    """Документ размечен так, чтобы doc_id нельзя было спутать с номером предложения."""
    lines = [f"=== Document doc_id={doc_id} ===", doc["title"]]
    for index in sentences:
        lines.append(f"[{index}] {doc['abstract'][index]}")
    return "\n".join(lines)


def build_context(retrieved: list[tuple[str, float]], corpus: dict[str, dict[str, Any]],
                  count_tokens: Callable[[str], int], *,
                  budget: int = DEFAULT_BUDGET, instruction_tokens: int = 0) -> ContextResult:
    """Собирает текст документов, укладываясь в бюджет входных токенов.

    count_tokens — функция «текст → число токенов» (обычно len(токенизатор)).
    """
    limit = max(0, budget - instruction_tokens - TEMPLATE_RESERVE)
    parts: list[str] = []
    used = 0
    documents: list[dict[str, Any]] = []
    stopped = False

    for doc_id, _score in retrieved:
        doc = corpus.get(str(doc_id))
        if doc is None:
            continue
        full = render_document(str(doc_id), doc, list(range(len(doc["abstract"]))))
        full_tokens = count_tokens(full)
        if used + full_tokens <= limit:
            parts.append(full)
            used += full_tokens
            documents.append({"doc_id": str(doc_id), "sentences": list(range(len(doc["abstract"]))),
                              "complete": True})
            continue
        # документ не влезает целиком — добавляем столько предложений, сколько войдёт
        added = []
        for index in range(len(doc["abstract"])):
            candidate = render_document(str(doc_id), doc, added + [index])
            if used + count_tokens(candidate) > limit:
                break
            added.append(index)
        if added:
            text = render_document(str(doc_id), doc, added)
            parts.append(text)
            used += count_tokens(text)
            documents.append({"doc_id": str(doc_id), "sentences": added, "complete": False})
        stopped = True
        break

    return ContextResult(text="\n\n".join(parts), tokens=used, documents=documents, stopped_early=stopped)


def oracle_context(claim: dict[str, Any], corpus: dict[str, dict[str, Any]],
                   index: int = 0) -> tuple[str, dict[str, Any]] | None:
    """Эталонное обоснование для режима oracle (только SUPPORT/CONTRADICT)."""
    from lr2.scifact import evidence_sentences, relevant_docs

    for doc_id in sorted(relevant_docs(claim)):
        doc = corpus.get(doc_id)
        if doc is None:
            continue
        lists = evidence_sentences(claim, doc_id)
        if not lists:
            continue
        sentences = lists[min(index, len(lists) - 1)]
        text = render_document(doc_id, doc, sentences)
        return text, {"doc_id": doc_id, "sentences": sentences}
    return None
