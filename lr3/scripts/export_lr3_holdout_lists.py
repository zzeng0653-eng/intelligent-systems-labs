#!/usr/bin/env python
"""Сохраняет полные списки четырёх вариантов для holdout.

    python scripts/export_lr3_holdout_lists.py

В исходном запуске holdout для каждого утверждения сохранялись только
результаты генерации (top-3 и ответ); списки всех 20 кандидатов, вклады RRF и
оценки переранжирования не записывались. Скрипт детерминированно повторяет
поиск (без вызовов модели) и сверяет получившиеся метрики с сохранёнными в
search_metrics_holdout.json. Параметры не меняются.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
MODEL_NAME = "BAAI/bge-small-en-v1.5"
CE_NAME = "cross-encoder/ms-marco-MiniLM-L6-v2"


def latest_holdout() -> Path | None:
    runs = [p for p in (ROOT / "runs").iterdir()
            if (p / "search_metrics_holdout.json").is_file() and (p / "metrics.json").is_file()]
    return sorted(runs, key=lambda p: p.stat().st_mtime)[-1] if runs else None


def main() -> int:
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))
    import yaml

    from lr2 import scifact as S
    from lr2.evaluate import retrieval_metrics
    from lr2.index import DenseIndex
    from lr2.runner import LR2Run
    from lr3.bm25 import BM25, documents_from_corpus
    from lr3.variants import (dense_top20, doc_text_for_ce, load_cross_encoder, rerank,
                              rrf_from_ranked)

    cfg = yaml.safe_load((ROOT / "endpoint.yaml").read_text(encoding="utf-8"))
    corpus = S.load_corpus(ROOT / "data/scifact/data/corpus.jsonl")
    claims = S.load_claims(ROOT / "data/scifact/data/claims_dev.jsonl")
    by_id = {c["id"]: c for c in claims}
    _dev_ids, holdout_ids = S.split_dev(claims)
    holdout = [by_id[i] for i in holdout_ids]
    qp_h = [c for c in holdout if S.claim_label(c) in ("SUPPORT", "CONTRADICT")]
    texts = [S.claim_text(c) for c in holdout]

    selection = json.loads((ROOT / "selection.json").read_text(encoding="utf-8"))
    index = DenseIndex.load(ROOT / "data/index/bge-small-en-v1.5.npz")
    dense = dense_top20(index, MODEL_NAME, texts, top=20)
    bm25 = BM25(documents_from_corpus(corpus))
    lexical = [bm25.search(text, top=20) for text in texts]
    merged = [rrf_from_ranked(d, l) for d, l in zip(dense, lexical)]
    tokenizer, model = load_cross_encoder(CE_NAME)
    reranked = []
    for claim, candidate in zip(holdout, merged):
        ids = [doc for doc, _, _ in candidate]
        reranked.append(rerank(S.claim_text(claim),
                               [doc_text_for_ce(corpus[doc]) for doc in ids],
                               ids, tokenizer, model))

    lists = {
        "dense": {c["id"]: [d for d, _ in row] for c, row in zip(holdout, dense)},
        "bm25": {c["id"]: [d for d, _ in row] for c, row in zip(holdout, lexical)},
        "rrf": {c["id"]: [d for d, _, _ in row] for c, row in zip(holdout, merged)},
        "rrf_ce": {c["id"]: [d for d, _ in row] for c, row in zip(holdout, reranked)},
    }
    metrics = {name: retrieval_metrics(qp_h, lists[name], ks=(3, 20)) for name in lists}

    source = latest_holdout()
    comparison: dict[str, Any] = {}
    if source is not None:
        saved = json.loads((source / "search_metrics_holdout.json").read_text(encoding="utf-8"))
        same_metrics = all(
            abs(metrics[name][key] - saved[name][key]) < 1e-9
            for name in metrics for key in metrics[name]
        ) if set(saved) == set(metrics) else False
        comparison = {"source_run": source.name, "metrics_match": same_metrics}
        # сверяем и топ-3 документов с записями генерации
        records = [json.loads(line) for line in (source / "results.jsonl").read_text(encoding="utf-8").splitlines()
                   if line.strip()]
        top3_same = 0
        top3_total = 0
        for record in records:
            variant = record["variant"]
            if variant not in ("dense", "rrf_ce"):
                continue
            top3_total += 1
            if lists[variant][record["claim_id"]][:3] == [str(d) for d in record.get("docs", [])][:3]:
                top3_same += 1
        comparison["top3_same"] = top3_same
        comparison["top3_total"] = top3_total
        print("сверка с", source.name, "| метрики совпали:", same_metrics,
              "| топ-3 совпали:", top3_same, "/", top3_total)
        if not same_metrics:
            print("ВНИМАНИЕ: метрики не совпали с исходным запуском", file=sys.stderr)
            for name in metrics:
                for key in metrics[name]:
                    if abs(metrics[name][key] - saved[name][key]) > 1e-9:
                        print(f"  {name} {key}: {metrics[name][key]} != {saved[name][key]}", file=sys.stderr)
            return 1

    run = LR2Run(experiment="lr3", series="lr3_holdout_lists",
                 config={"which": "holdout_lists", "selection": selection["chosen"],
                         "selection_hash": selection["config_hash"], "claims": len(holdout),
                         "q_plus": len(qp_h), "budget": 2048, "k": 3,
                         "note": "детерминированное восстановление списков без вызовов модели",
                         "comparison": comparison},
                 model_info=cfg["model"], project_root=ROOT)
    for claim, d_row, b_row, r_row, c_row in zip(holdout, dense, lexical, merged, reranked):
        run.log({
            "claim_id": claim["id"],
            "label": S.claim_label(claim),
            "dense": [{"doc_id": d, "score": round(s, 5)} for d, s in d_row],
            "bm25": [{"doc_id": d, "score": round(s, 5)} for d, s in b_row],
            "rrf": [{"doc_id": d, "score": round(s, 6), "parts": [round(p, 6) for p in parts]}
                    for d, s, parts in r_row],
            "rrf_ce": [{"doc_id": d, "score": round(s, 5)} for d, s in c_row],
        })
    run.finish({"search_metrics_holdout": metrics, "comparison": comparison})
    print("каталог списков:", run.dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
