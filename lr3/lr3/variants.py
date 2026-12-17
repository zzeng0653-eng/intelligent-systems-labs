"""Четыре варианта поиска ЛР3: Dense, BM25, RRF и RRF + cross-encoder."""

from __future__ import annotations

from typing import Any

import numpy as np

RRF_C = 60
DEPTH = 20
TOP = 20


# --------------------------------------------------------------------------
def dense_top20(index, model_name: str, queries: list[str], top: int = TOP) -> list[list[tuple[str, float]]]:
    """Первые top документов плотного поиска (косинус, как в ЛР2)."""
    from sentence_transformers import SentenceTransformer

    from lr2.index import MODELS

    model = SentenceTransformer(model_name, device="cpu")
    prefix = MODELS.get(model_name, {}).get("query_prefix", "")
    vectors = model.encode([prefix + q for q in queries], convert_to_numpy=True,
                           normalize_embeddings=True, batch_size=32)
    out: list[list[tuple[str, float]]] = []
    for row in vectors @ index.embeddings.T:
        order = np.argsort(-row, kind="stable")
        # при равных оценках первым идёт меньший doc_id
        ranked = sorted(((index.doc_ids[i], float(row[i])) for i in order[: top * 2]),
                        key=lambda pair: (-pair[1], int(pair[0])))
        out.append(ranked[:top])
    return out


# --------------------------------------------------------------------------
def rrf(lists: list[list[str]], *, depth: int = DEPTH, c: float = RRF_C,
        top: int = TOP) -> list[tuple[str, float, list[float]]]:
    """Reciprocal Rank Fusion по позициям; возвращает (doc_id, score, вклады)."""
    scores: dict[str, float] = {}
    parts: dict[str, list[float]] = {}
    for ranked in lists:
        for rank, doc_id in enumerate(ranked[:depth], start=1):
            share = 1.0 / (c + rank)
            scores[doc_id] = scores.get(doc_id, 0.0) + share
            parts.setdefault(doc_id, []).append(share)
    ordered = sorted(scores, key=lambda d: (-scores[d], int(d)))
    return [(d, scores[d], parts.get(d, [])) for d in ordered[:top]]


def rrf_from_ranked(dense: list[tuple[str, float]], bm25: list[tuple[str, float]],
                    *, c: float = RRF_C, top: int = TOP):
    return rrf([[d for d, _ in dense], [d for d, _ in bm25]], c=c, top=top)


# --------------------------------------------------------------------------
def load_cross_encoder(name: str = "cross-encoder/ms-marco-MiniLM-L6-v2"):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(name)
    model = AutoModelForSequenceClassification.from_pretrained(name).eval()
    return tokenizer, model


def rerank(claim: str, docs: list[str], doc_ids: list[str], tokenizer, model,
           *, batch_size: int = 8, top: int = TOP) -> list[tuple[str, float]]:
    """Cross-encoder переставляет кандидатов; новых документов не добавляет."""
    import torch

    scores: list[float] = []
    with torch.no_grad():
        for start in range(0, len(docs), batch_size):
            chunk = docs[start:start + batch_size]
            batch = tokenizer([claim] * len(chunk), chunk, truncation="only_second",
                              max_length=512, padding=True, return_tensors="pt")
            logits = model(**batch).logits.squeeze(-1)
            scores.extend(float(x) for x in logits)
    pairs = list(zip(doc_ids, scores))
    pairs.sort(key=lambda pair: (-pair[1], int(pair[0])))
    return pairs[:top]


# --------------------------------------------------------------------------
def doc_text_for_ce(doc: dict[str, Any]) -> str:
    return (doc["title"] + " " + " ".join(doc["abstract"])).strip()
