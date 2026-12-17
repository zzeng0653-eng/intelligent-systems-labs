"""Метрики поиска и оценка ответов (работа, п. 2.6, 3.4).

Эталон (evidence, метки) используется только здесь: поиск, сборка контекста и
модель его не видят.
"""

from __future__ import annotations

import json
from typing import Any, Iterable

from lr2.scifact import claim_label, evidence_sentences, relevant_docs

VALID_LABELS = {"SUPPORT", "CONTRADICT", "NOINFO"}


# --------------------------------------------------------------------------
# метрики поиска
# --------------------------------------------------------------------------

def hit_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    return 1.0 if set(retrieved[:k]) & relevant else 0.0


def recall_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return 0.0
    return len(set(retrieved[:k]) & relevant) / len(relevant)


def rr_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    for rank, doc_id in enumerate(retrieved[:k], start=1):
        if doc_id in relevant:
            return 1.0 / rank
    return 0.0


def retrieval_metrics(claims: Iterable[dict[str, Any]],
                      retrieved_by_claim: dict[Any, list[str]],
                      ks: tuple[int, ...] = (1, 3, 5)) -> dict[str, Any]:
    """Средние Hit@k, Recall@k, MRR@k по Q+ (только SUPPORT и CONTRADICT)."""
    q_plus = [c for c in claims if claim_label(c) in ("SUPPORT", "CONTRADICT")]
    out: dict[str, Any] = {"q_plus": len(q_plus)}
    for k in ks:
        hits, recalls, rrs = [], [], []
        for claim in q_plus:
            retrieved = retrieved_by_claim.get(claim["id"], [])
            relevant = relevant_docs(claim)
            hits.append(hit_at_k(retrieved, relevant, k))
            recalls.append(recall_at_k(retrieved, relevant, k))
            rrs.append(rr_at_k(retrieved, relevant, k))
        out[f"hit@{k}"] = sum(hits) / len(hits) if hits else None
        out[f"recall@{k}"] = sum(recalls) / len(recalls) if recalls else None
        out[f"mrr@{k}"] = sum(rrs) / len(rrs) if rrs else None
    return out


# --------------------------------------------------------------------------
# проверка «обоснование передано»
# --------------------------------------------------------------------------

def evidence_passed(claim: dict[str, Any], passed: dict[str, list[int]]) -> bool:
    """Хотя бы один эталонный список предложений целиком попал в переданные."""
    for doc_id in relevant_docs(claim):
        doc_sentences = set(passed.get(doc_id, []))
        for required in evidence_sentences(claim, doc_id):
            if set(required) <= doc_sentences:
                return True
    return False


def passed_share(claims: Iterable[dict[str, Any]],
                 passed_by_claim: dict[Any, dict[str, list[int]]]) -> float:
    q_plus = [c for c in claims if claim_label(c) in ("SUPPORT", "CONTRADICT")]
    if not q_plus:
        return 0.0
    good = sum(1 for c in q_plus if evidence_passed(c, passed_by_claim.get(c["id"], {})))
    return good / len(q_plus)


# --------------------------------------------------------------------------
# разбор ответа
# --------------------------------------------------------------------------

def parse_answer(raw: str | None, passed: dict[str, list[int]], *,
                 require_reference: bool = True) -> tuple[dict[str, Any] | None, str]:
    """Проверяет JSON-ответ модели. Возвращает (объект или None, статус разбора).

    require_reference=False — режим LLM-only: ссылки не требуются, метка
    SUPPORT/CONTRADICT с doc_id=null допустима (работа, п. 2.5).
    """
    if not raw or not raw.strip():
        return None, "empty"
    try:
        obj = json.loads(raw)
    except json.JSONDecodeError:
        return None, "not_json"
    if not isinstance(obj, dict):
        return None, "not_object"
    extra = set(obj) - {"label", "doc_id", "sentences"}
    if extra:
        return None, f"extra_fields:{sorted(extra)}"
    if set(obj) != {"label", "doc_id", "sentences"}:
        return None, "missing_fields"
    label = obj.get("label")
    if label not in VALID_LABELS:
        return None, f"bad_label:{label}"
    sentences = obj.get("sentences")
    if not isinstance(sentences, list) or any(not isinstance(s, int) or s < 0 for s in sentences):
        return None, "bad_sentences"
    doc_id = obj.get("doc_id")
    if label == "NOINFO":
        if doc_id is not None or sentences:
            return None, "noinfo_with_reference"
        return obj, "ok"
    if not require_reference:
        if doc_id is not None and not isinstance(doc_id, str):
            return None, "bad_doc_id"
        return obj, "ok"
    if not isinstance(doc_id, str) or doc_id not in passed:
        return None, f"doc_not_passed:{doc_id}"
    allowed = set(passed.get(doc_id, []))
    if not set(sentences) <= allowed:
        return None, "sentence_not_passed"
    if not sentences:
        return None, "empty_reference"
    return obj, "ok"


# --------------------------------------------------------------------------
# оценка ответов
# --------------------------------------------------------------------------

def correct_link(claim: dict[str, Any], answer: dict[str, Any]) -> bool:
    """Метка верна и названные предложения содержат эталонное обоснование."""
    gold = claim_label(claim)
    if answer.get("label") != gold or gold not in ("SUPPORT", "CONTRADICT"):
        return False
    doc_id = str(answer.get("doc_id"))
    sentences = set(int(s) for s in answer.get("sentences", []))
    for required in evidence_sentences(claim, doc_id):
        if required and required[0] in sentences and set(required) <= sentences:
            return True
    return False


def summarize_answers(records: list[dict[str, Any]], claims: dict[Any, dict[str, Any]]) -> dict[str, Any]:
    """Accuracy, полнота по классам и доля верных ссылок."""
    total = len(records)
    correct = 0
    per_class_total: dict[str, int] = {}
    per_class_correct: dict[str, int] = {}
    links_total = 0
    links_ok = 0
    parse_status: dict[str, int] = {}
    for record in records:
        claim = claims.get(record["claim_id"])
        if claim is None:
            continue
        gold = claim_label(claim)
        per_class_total[gold] = per_class_total.get(gold, 0) + 1
        parse_status[record.get("parse_status", "?")] = parse_status.get(record.get("parse_status", "?"), 0) + 1
        answer = record.get("answer")
        if answer is None:
            # «Правила», п. 6: неразобранный ответ считается неверным и остаётся
            # в знаменателе — в том числе для доли верных ссылок.
            if gold in ("SUPPORT", "CONTRADICT"):
                links_total += 1
            continue
        if answer.get("label") == gold:
            correct += 1
            per_class_correct[gold] = per_class_correct.get(gold, 0) + 1
        if gold in ("SUPPORT", "CONTRADICT"):
            links_total += 1
            if correct_link(claim, answer):
                links_ok += 1
    return {
        "requests": total,
        "accuracy": correct / total if total else None,
        "per_class_recall": {
            label: (per_class_correct.get(label, 0) / n) if n else None
            for label, n in per_class_total.items()
        },
        "correct_link_share": (links_ok / links_total) if links_total else None,
        "correct_links": links_ok,
        "link_candidates": links_total,
        "parse_status": parse_status,
    }


def paired_transitions(before: list[dict[str, Any]], after: list[dict[str, Any]],
                       claims: dict[Any, dict[str, Any]]) -> dict[str, int]:
    """Сколько ответов исправлено и испорчено при переходе между режимами."""
    fixed = broken = same = 0
    by_id = {r["claim_id"]: r for r in after}
    for record in before:
        other = by_id.get(record["claim_id"])
        claim = claims.get(record["claim_id"])
        if other is None or claim is None:
            continue
        gold = claim_label(claim)
        ok_before = bool(record.get("answer")) and record["answer"].get("label") == gold
        ok_after = bool(other.get("answer")) and other["answer"].get("label") == gold
        if ok_before and not ok_after:
            broken += 1
        elif not ok_before and ok_after:
            fixed += 1
        else:
            same += 1
    return {"fixed": fixed, "broken": broken, "same": same}
