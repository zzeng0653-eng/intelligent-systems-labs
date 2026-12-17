"""Промпты трёх режимов и JSON Schema ответа (работа, п. 2.4-2.5, 3.3).

Тексты хранятся в репозитории и одинаковы для всех запусков.
"""

from __future__ import annotations

from typing import Any

ANSWER_SCHEMA: dict[str, Any] = {
    "type": "json_schema",
    "json_schema": {
        "name": "verdict",
        "strict": True,
        "schema": {
            "type": "object",
            "additionalProperties": False,
            "required": ["label", "doc_id", "sentences"],
            "properties": {
                "label": {"enum": ["SUPPORT", "CONTRADICT", "NOINFO"]},
                "doc_id": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                "sentences": {"type": "array", "items": {"type": "integer"}},
            },
        },
    },
}

LABEL_DEFINITIONS = (
    "Labels:\n"
    "- SUPPORT: the provided documents contain evidence for the claim.\n"
    "- CONTRADICT: the provided documents contain evidence against the claim.\n"
    "- NOINFO: none of the provided documents contains evidence about the claim.\n"
)

RAG_INSTRUCTION = (
    "You verify scientific claims using ONLY the documents below. "
    "Do not rely on your own knowledge. "
    "If the documents do not contain evidence, answer NOINFO.\n\n"
    + LABEL_DEFINITIONS
    + "\nEach document starts with a line '=== Document doc_id=<id> ===' and then"
    " numbers its sentences as [0], [1], ...\n"
    + "\nAnswer with a single JSON object: "
    '{"label": "SUPPORT" | "CONTRADICT" | "NOINFO", '
    '"doc_id": "<the value <id> from the line Document doc_id=<id>, or null for NOINFO>", '
    '"sentences": [<numbers of the sentences you rely on, not document ids>]}'
)

LLM_ONLY_INSTRUCTION = (
    "You verify scientific claims using your own knowledge. "
    "If you cannot decide whether the claim is true or false, answer NOINFO.\n\n"
    + LABEL_DEFINITIONS
    + "\nAnswer with a single JSON object: "
    '{"label": "SUPPORT" | "CONTRADICT" | "NOINFO", "doc_id": null, "sentences": []}'
)

ORACLE_INSTRUCTION = (
    "You verify scientific claims using the evidence below, which was selected by an expert. "
    "Decide whether the evidence supports or contradicts the claim.\n\n"
    + LABEL_DEFINITIONS
    + "\nEach document starts with a line '=== Document doc_id=<id> ===' and then"
    " numbers its sentences as [0], [1], ...\n"
    + "\nAnswer with a single JSON object: "
    '{"label": "SUPPORT" | "CONTRADICT", "doc_id": "<the value <id> from the line Document doc_id=<id>>", '
    '"sentences": [<numbers of the sentences you rely on>]}'
)


def build_messages(mode: str, claim: str, *, context: str | None = None) -> list[dict[str, str]]:
    """Сообщения для одного из трёх режимов."""
    if mode == "rag":
        if context is None:
            raise ValueError("режиму rag нужен контекст")
        content = f"{RAG_INSTRUCTION}\n\nClaim: {claim}\n\nDocuments:\n{context}"
    elif mode == "llm_only":
        content = f"{LLM_ONLY_INSTRUCTION}\n\nClaim: {claim}"
    elif mode == "oracle":
        if context is None:
            raise ValueError("режиму oracle нужно эталонное свидетельство")
        content = f"{ORACLE_INSTRUCTION}\n\nClaim: {claim}\n\nEvidence:\n{context}"
    else:
        raise ValueError(f"неизвестный режим: {mode}")
    return [{"role": "user", "content": content}]
