#!/usr/bin/env python
"""Пересчёт объединения по рангам при константе один (вопрос к защите 7).

    python scripts/lr3_c_constant.py

Берёт сохранённые списки Dense и BM25 из поискового запуска на dev; вызовов
модели нет. Для примера — утверждение 1320: документ на втором месте у Dense,
отсутствующий у BM25. Считает его вклад, место при константах 60 и 1 и метрики
RRF на dev; пишет report_lr3/c_constant.json.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]


def latest_search() -> Path | None:
    runs = [p for p in (ROOT / "runs").iterdir()
            if "lr3_search_dev" in p.name and (p / "results.jsonl").is_file()]
    return sorted(runs, key=lambda p: p.stat().st_mtime)[-1] if runs else None


def rrf_order(dense: list[str], bm25: list[str], c: float) -> tuple[list[str], dict[str, float]]:
    scores: dict[str, float] = {}
    for ranked in (dense, bm25):
        for rank, doc in enumerate(ranked[:20], start=1):
            scores[doc] = scores.get(doc, 0.0) + 1.0 / (c + rank)
    return sorted(scores, key=lambda d: (-scores[d], int(d))), scores


def main() -> int:
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))
    from lr2 import scifact as S
    from lr2.evaluate import retrieval_metrics

    source = latest_search()
    if source is None:
        print("нет запуска lr3_search_dev", file=sys.stderr)
        return 1
    records = [json.loads(l) for l in (source / "results.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    claims = S.load_claims(ROOT / "data/scifact/data/claims_dev.jsonl")
    claim_map = {c["id"]: c for c in claims}
    dev_ids, _ = S.split_dev(claims)
    by_id = {r["claim_id"]: r for r in records}
    qp = [claim_map[i] for i in dev_ids if S.claim_label(claim_map[i]) in ("SUPPORT", "CONTRADICT")]

    def lists_for(c: float) -> dict[int, list[str]]:
        out = {}
        for cid, row in by_id.items():
            dense = [d["doc_id"] for d in row["dense"]]
            bm25 = [d["doc_id"] for d in row["bm25"]]
            out[cid] = rrf_order(dense, bm25, c)[0]
        return out

    example_id = 1320
    row = by_id[example_id]
    dense = [d["doc_id"] for d in row["dense"]]
    bm25 = [d["doc_id"] for d in row["bm25"]]
    target = dense[1]
    order60, scores60 = rrf_order(dense, bm25, 60)
    order1, scores1 = rrf_order(dense, bm25, 1)
    hypot = dict(scores60)
    hypot[target] = hypot[target] + 1.0 / (60 + 21)
    order_h = sorted(hypot, key=lambda d: (-hypot[d], int(d)))

    metrics = {}
    for c in (60, 1):
        metrics[str(c)] = retrieval_metrics(qp, lists_for(c), ks=(3, 20))

    result: dict[str, Any] = {
        "source_run": source.name,
        "example": {
            "claim_id": example_id,
            "claim": S.claim_text(claim_map[example_id]),
            "label": S.claim_label(claim_map[example_id]),
            "target": target,
            "dense_rank": 2,
            "in_bm25_top20": target in bm25,
            "score_c60": scores60[target],
            "rank_c60": order60.index(target) + 1,
            "score_if_bm25_rank_21": hypot[target],
            "rank_if_bm25_rank_21": order_h.index(target) + 1,
            "score_c1": scores1[target],
            "rank_c1": order1.index(target) + 1,
            "top3_c60": order60[:3],
            "top3_c1": order1[:3],
        },
        "dev_qplus": len(qp),
        "metrics_rrf": metrics,
    }
    out = ROOT / "report_lr3" / "c_constant.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print("пример:", json.dumps(result["example"], ensure_ascii=False))
    print("RRF c=60:", json.dumps(metrics["60"], ensure_ascii=False))
    print("RRF c=1 :", json.dumps(metrics["1"], ensure_ascii=False))
    print("записан", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
