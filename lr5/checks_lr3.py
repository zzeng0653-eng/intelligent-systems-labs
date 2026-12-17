#!/usr/bin/env python
"""Проверки перед опытами ЛР3 (работа, п. 3.3).

    python checks_lr3.py [--skip-ce]

1. BM25 на трёх коротких документах — против ручного расчёта.
2. RRF на игрушечном примере: документ из обоих списков обходит первого в одном.
3. Переранжирование не меняет множество 20 кандидатов и Recall@20.
4. Первые пять результатов Dense совпадают с сохранёнными в ЛР2.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# ручной расчёт по формуле из п. 2.1: N = 3, avgdl = 10/3, k1 = 1,2, b = 0,75
HAND = {
    "beta gamma": {"1": 1.0462961803, "2": 0.4900511774, "3": 0.4900511774},
    "alpha": {"1": 0.4344571363, "2": 0.4900511774, "3": 0.0},
}
DOCS = {
    "1": "alpha beta beta gamma",
    "2": "alpha gamma delta",
    "3": "beta delta epsilon",
}


def check_bm25() -> str:
    from lr3.bm25 import BM25

    index = BM25(DOCS)
    for query, expected in HAND.items():
        for doc_id, value in expected.items():
            got = index.score(query, doc_id)
            assert abs(got - value) < 1e-9, f"{query!r} {doc_id}: {got} != {value}"
    assert index.search("zzz") == [], "запрос без совпадений должен давать пустой список"
    top = index.search("beta gamma")
    assert [d for d, _ in top] == ["1", "2", "3"], top
    return "три документа, слово дважды (beta в d1) и запрос без совпадений — совпало"


def check_rrf() -> str:
    from lr3.variants import rrf

    dense = ["10", "20", "30"]
    bm25 = ["30", "20", "40"]
    merged = rrf([dense, bm25])
    scores = {d: s for d, s, _ in merged}
    # 20 есть в обоих списках (2-е места), 10 — только первым
    assert scores["20"] > scores["10"], scores
    assert abs(scores["10"] - 1 / 61) < 1e-12, scores
    assert abs(scores["20"] - 2 / 62) < 1e-12, scores
    return f"20 (в обоих списках) = {scores['20']:.5f} > 10 (первый в одном) = {scores['10']:.5f}"


def check_rerank_keeps_candidates() -> str:
    import yaml

    from lr2 import scifact as S
    from lr2.index import DenseIndex
    from lr3.variants import doc_text_for_ce, load_cross_encoder, rerank, rrf_from_ranked

    cfg = yaml.safe_load((ROOT / "endpoint.yaml").read_text(encoding="utf-8"))
    corpus = S.load_corpus(ROOT / "data/scifact/data/corpus.jsonl")
    claims = {c["id"]: c for c in S.load_claims(ROOT / "data/scifact/data/claims_dev.jsonl")}
    dev, _ = S.split_dev(list(claims.values()))
    cid = dev[0]
    claim = claims[cid]

    index = DenseIndex.load(ROOT / "data/index/bge-small-en-v1.5.npz")
    from lr3.bm25 import BM25, documents_from_corpus

    bm25 = BM25(documents_from_corpus(corpus))
    from lr3.variants import dense_top20

    dense = dense_top20(index, "BAAI/bge-small-en-v1.5", [S.claim_text(claim)])[0]
    lexical = bm25.search(S.claim_text(claim), top=20)
    merged = rrf_from_ranked(dense, lexical)
    candidates = [d for d, _, _ in merged]

    tokenizer, model = load_cross_encoder()
    reranked = rerank(S.claim_text(claim), [doc_text_for_ce(corpus[d]) for d in candidates],
                      candidates, tokenizer, model)
    assert {d for d, _ in reranked} == set(candidates), "множество кандидатов изменилось"
    assert len(candidates) == 20 or len(candidates) == len(set(dense) | set(d for d, _ in lexical))

    relevant = S.relevant_docs(claim)
    recall_before = len(set(candidates) & relevant) / len(relevant) if relevant else 0.0
    recall_after = len({d for d, _ in reranked} & relevant) / len(relevant) if relevant else 0.0
    assert recall_before == recall_after, (recall_before, recall_after)
    return f"20 кандидатов сохранились, Recall@20 = {recall_before:.3f} до и после"


def check_dense_matches_lr2() -> str:
    from lr2 import scifact as S
    from lr2.index import DenseIndex
    from lr3.variants import dense_top20

    runs = [p for p in (ROOT / "runs").iterdir() if (p / "results.jsonl").is_file()]
    source = None
    for run in runs:
        records = [json.loads(l) for l in (run / "results.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        rag = [r for r in records if r.get("mode") == "rag" and r.get("k") == 3]
        if rag:
            source = (run, rag)
            break
    assert source is not None, "не найден прогон ЛР2 с резульtatами RAG"

    run, rag = source
    claims = {c["id"]: c for c in S.load_claims(ROOT / "data/scifact/data/claims_dev.jsonl")}
    index = DenseIndex.load(ROOT / "data/index/bge-small-en-v1.5.npz")
    sample = rag[:3]
    texts = [S.claim_text(claims[r["claim_id"]]) for r in sample]
    dense = dense_top20(index, "BAAI/bge-small-en-v1.5", texts, top=5)
    for record, got in zip(sample, dense):
        saved = [d["doc_id"] for d in record["found"]][:5]
        assert [d for d, _ in got] == saved, (record["claim_id"], [d for d, _ in got], saved)
    return f"три утверждения: топ-5 совпал с {run.name}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-ce", action="store_true")
    args = parser.parse_args(argv)
    import os
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))

    checks = [
        ("BM25 против ручного расчёта (3.3)", check_bm25),
        ("RRF на игрушечном примере (3.3)", check_rrf),
    ]
    if not args.skip_ce:
        checks.append(("Переранжирование не меняет кандидатов (3.3)", check_rerank_keeps_candidates))
    checks.append(("Dense топ-5 совпадает с ЛР2 (3.3)", check_dense_matches_lr2))

    failed = 0
    for name, fn in checks:
        try:
            print(f"[OK]   {name}\n       {fn()}")
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"[FAIL] {name}\n       {type(exc).__name__}: {exc}")
    print(f"\nитог: {len(checks) - failed} из {len(checks)} проверок пройдено")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
