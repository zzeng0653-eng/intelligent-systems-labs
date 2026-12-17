#!/usr/bin/env python
"""Последовательное измерение времени поиска на запрос (ЛР3, таблица 3).

    python scripts/measure_lr3_timing.py

Для каждого из 90 утверждений dev отдельно замеряются четыре этапа:
кодирование запроса и поиск по индексу, BM25, слияние RRF и переранжирование.
Результат — report_lr3/timing_per_query.json.
"""

from __future__ import annotations

import json
import os
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from lr2 import scifact as S  # noqa: E402
from lr2.index import DenseIndex  # noqa: E402
from lr3.bm25 import BM25, documents_from_corpus  # noqa: E402
from lr3.variants import (doc_text_for_ce, load_cross_encoder, rerank,  # noqa: E402
                          rrf_from_ranked)

MODEL = "BAAI/bge-small-en-v1.5"
CE = "cross-encoder/ms-marco-MiniLM-L6-v2"


def main() -> int:
    corpus = S.load_corpus(ROOT / "data/scifact/data/corpus.jsonl")
    claims = S.load_claims(ROOT / "data/scifact/data/claims_dev.jsonl")
    dev_ids, _ = S.split_dev(claims)
    by_id = {c["id"]: c for c in claims}
    dev = [by_id[i] for i in dev_ids]
    texts = [S.claim_text(c) for c in dev]

    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(MODEL, device="cpu")
    index = DenseIndex.load(ROOT / "data/index/bge-small-en-v1.5.npz")
    bm25 = BM25(documents_from_corpus(corpus))
    tokenizer, ce = load_cross_encoder(CE)

    # прогрев: первый вызов дороже из-за загрузки весов и кешей
    _ = model.encode([texts[0]], normalize_embeddings=True, convert_to_numpy=True)
    bm25.search(texts[0], top=20)
    rerank(texts[0], [doc_text_for_ce(corpus[d]) for d in list(corpus)[:20]],
           list(corpus)[:20], tokenizer, ce)

    dense_t, bm25_t, rrf_t, ce_t = [], [], [], []
    for text in texts:
        start = time.perf_counter()
        vector = model.encode([text], normalize_embeddings=True, convert_to_numpy=True)
        scores = index.embeddings @ vector[0]
        order = scores.argsort()[::-1][:20]
        dense_hits = [(index.doc_ids[i], float(scores[i])) for i in order]
        dense_t.append(time.perf_counter() - start)

        start = time.perf_counter()
        lexical = bm25.search(text, top=20)
        bm25_t.append(time.perf_counter() - start)

        start = time.perf_counter()
        merged = rrf_from_ranked(dense_hits, lexical)
        rrf_t.append(time.perf_counter() - start)

        ids = [d for d, _, _ in merged]
        start = time.perf_counter()
        rerank(text, [doc_text_for_ce(corpus[d]) for d in ids], ids, tokenizer, ce)
        ce_t.append(time.perf_counter() - start)

    def block(values):
        return {"median": statistics.median(values), "min": min(values), "max": max(values),
                "n": len(values)}

    out = {"dense_per_query": block(dense_t), "bm25_per_query": block(bm25_t),
           "rrf_per_query": block(rrf_t), "ce_per_query": block(ce_t),
           "note": "замеры по одному запросу, прогрев отброшен"}
    path = ROOT / "report_lr3" / "timing_per_query.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
                    newline="\n")
    for key, data in out.items():
        if isinstance(data, dict):
            print(f"{key:18s} медиана {data['median']*1000:7.1f} мс  "
                  f"({data['min']*1000:.1f}–{data['max']*1000:.1f} мс)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
