"""Набор SciFact: загрузка, метка утверждения, разбиение dev/holdout.

Правило метки и разбиения — из приложения к работе (ЛР2, п. 3.1).
Эталон (evidence, метки) читает только модуль оценки; поиск и модель его не видят.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

LABELS = ("SUPPORT", "CONTRADICT", "NOINFO")
PER_CLASS_DEV = 30


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_corpus(path: str | Path) -> dict[str, dict[str, Any]]:
    """doc_id -> {title, abstract: [предложения]}."""
    corpus: dict[str, dict[str, Any]] = {}
    for row in read_jsonl(path):
        corpus[str(row["doc_id"])] = {
            "title": row.get("title", ""),
            "abstract": list(row.get("abstract", [])),
        }
    return corpus


def load_claims(path: str | Path) -> list[dict[str, Any]]:
    return read_jsonl(path)


def claim_label(claim: dict[str, Any]) -> str | None:
    """Метка по разметке evidence; None — утверждение исключается."""
    evidence = claim.get("evidence") or {}
    labels = {obj.get("label") for objs in evidence.values() for obj in (objs or [])}
    if not evidence:
        return "NOINFO"
    if len(labels) == 1:
        return labels.pop()
    return None


def label_counts(claims: Iterable[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for claim in claims:
        label = claim_label(claim)
        counts[str(label)] = counts.get(str(label), 0) + 1
    return counts


def sort_key(claim_id: Any) -> str:
    return hashlib.sha256(f"scifact:{claim_id}".encode()).hexdigest()


def split_dev(claims: list[dict[str, Any]], per_class: int = PER_CLASS_DEV) -> tuple[list, list]:
    """Dev: первые per_class в каждом классе по хешу; holdout — остальные."""
    by_class: dict[str, list[Any]] = {}
    for claim in claims:
        by_class.setdefault(str(claim_label(claim)), []).append(claim["id"])
    dev, holdout = [], []
    for label in LABELS:
        ids = sorted(by_class.get(label, []), key=sort_key)
        dev.extend(ids[:per_class])
        holdout.extend(ids[per_class:])
    return dev, holdout


def claim_text(claim: dict[str, Any]) -> str:
    return str(claim["claim"])


def doc_text(doc: dict[str, Any]) -> str:
    """Текст документа для кодировщика: заголовок и аннотация."""
    return (doc["title"] + "\n" + " ".join(doc["abstract"])).strip()


def relevant_docs(claim: dict[str, Any]) -> set[str]:
    return set(str(doc_id) for doc_id in (claim.get("evidence") or {}))


def evidence_sentences(claim: dict[str, Any], doc_id: str) -> list[list[int]]:
    """Списки номеров предложений-обоснований для документа."""
    out = []
    for obj in (claim.get("evidence") or {}).get(str(doc_id), []) or []:
        sentences = [int(s) for s in obj.get("sentences", [])]
        if sentences:
            out.append(sentences)
    return out


def citation_ids(claim: dict[str, Any]) -> set[str]:
    return set(str(d) for d in (claim.get("cited_doc_ids") or []))
