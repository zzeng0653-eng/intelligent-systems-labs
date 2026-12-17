#!/usr/bin/env python
"""Эксперименты ЛР2: три режима ответа и сравнение k.

    python exp_lr2.py --which index   # только индекс и поиск (без вызовов модели)
    python exp_lr2.py --which exp1    # LLM-only(90) + RAG k=3(90) + oracle(60)
    python exp_lr2.py --which exp2    # RAG k=1(90) + RAG k=5(90)

Каталог запуска — по Правилам, п. 4.2: config.yaml, metadata.json, results.jsonl,
metrics.json, плюс матрица векторов и паспорт индекса.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
MODEL_NAME = "BAAI/bge-small-en-v1.5"
INDEX_PATH = ROOT / "data" / "index" / "bge-small-en-v1.5.npz"


def load_all():
    from lr2 import scifact as S
    corpus = S.load_corpus(ROOT / "data/scifact/data/corpus.jsonl")
    claims = S.load_claims(ROOT / "data/scifact/data/claims_dev.jsonl")
    dev_ids, holdout_ids = S.split_dev(claims)
    by_id = {c["id"]: c for c in claims}
    return corpus, claims, [by_id[i] for i in dev_ids], dev_ids, holdout_ids


def get_index(corpus: dict[str, Any]):
    from lr2.index import DenseIndex
    if INDEX_PATH.is_file():
        return DenseIndex.load(INDEX_PATH)
    index = DenseIndex.build(corpus, MODEL_NAME)
    INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
    index.save(INDEX_PATH)
    return index


def retrieve(index, claims: list[dict[str, Any]], top_k: int = 5):
    from lr2.scifact import claim_text
    queries = [claim_text(c) for c in claims]
    start = time.perf_counter()
    hits = index.search(MODEL_NAME, queries, top_k=top_k)
    seconds = time.perf_counter() - start
    return {c["id"]: hits[i] for i, c in enumerate(claims)}, seconds


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--which", choices=["index", "exp1", "exp2"], default="index")
    parser.add_argument("--budget", type=int, default=2048)
    parser.add_argument("--series", default=None)
    parser.add_argument("--allow-dirty", action="store_true",
                        help="отладочный запуск на незакоммиченном коде (метка final=false)")
    args = parser.parse_args(argv)

    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))
    import yaml

    from lr2.runner import LR2Run
    from lr2 import context as C
    from lr2 import evaluate as E
    from lr2 import prompts as P
    from lr2 import scifact as S

    cfg = yaml.safe_load((ROOT / "endpoint.yaml").read_text(encoding="utf-8"))
    corpus, claims, dev, dev_ids, holdout_ids = load_all()
    index = get_index(corpus)
    retrieved, search_seconds = retrieve(index, dev)
    print(f"индекс: {index.meta['model']}, {index.meta['documents']} документов, "
          f"обрезано {index.meta['truncated_share']*100:.1f} %, поиск {search_seconds:.1f} с")

    series = args.series or {"index": "lr2_index", "exp1": "lr2_exp1_modes", "exp2": "lr2_exp2_k"}[args.which]
    config = {
        "experiment": "lr2",
        "series": series,
        "which": args.which,
        "encoder": MODEL_NAME,
        "budget_tokens": args.budget,
        "top_k": 5,
        "temperature": 0.0,
        "max_tokens": 128,
        "endpoint": cfg["server"],
        "model": cfg["model"],
        "dev_claims": len(dev),
        "dev_q_plus": sum(1 for c in dev if S.claim_label(c) in ("SUPPORT", "CONTRADICT")),
    }
    run = LR2Run(experiment="lr2", series=series, config=config,
                        model_info=cfg["model"], server_info={"kind": "llama.cpp"},
                        project_root=ROOT, final=not args.allow_dirty)
    from lr2.index import save_run_index
    save_run_index(index, run.dir, name="index")
    (run.dir / "split.json").write_text(json.dumps(
        {"dev": dev_ids, "holdout_size": len(holdout_ids)}, ensure_ascii=False) + "\n",
        encoding="utf-8", newline="\n")

    if args.which == "index":
        metrics = {
            "index": index.meta,
            "search_seconds": search_seconds,
            "retrieval": E.retrieval_metrics(dev, {c: [d for d, _ in retrieved[c]] for c in retrieved}),
            "found_documents": {str(c): [{"doc_id": d, "score": s} for d, s in retrieved[c]] for c in retrieved},
        }
        run.finish(metrics)
        print(json.dumps(metrics["retrieval"], ensure_ascii=False, indent=2))
        print("каталог:", run.dir)
        return 0

    from lr2.client import JsonClient
    client = JsonClient(cfg["server"]["base_url"], cfg["server"]["model"],
                        temperature=0.0, max_tokens=128)

    def context_for(claim: dict[str, Any], k: int) -> C.ContextResult:
        instruction_tokens = len(tokenizer.tokenize(P.RAG_INSTRUCTION + "\n\nClaim: " + S.claim_text(claim) + "\n\nDocuments:\n"))
        count = lambda text: len(tokenizer.tokenize(text))  # noqa: E731
        return C.build_context(retrieved[claim["id"]][:k], corpus, count,
                               budget=args.budget, instruction_tokens=instruction_tokens)

    from lr1.prompts import ServerTokenizer
    tokenizer = ServerTokenizer(cfg["server"]["root_url"])

    def run_mode(mode: str, k: int | None, claims_subset: list[dict[str, Any]]) -> list[dict[str, Any]]:
        records = []
        for claim in claims_subset:
            ctx = None
            if mode == "rag":
                ctx = context_for(claim, int(k))
                messages = P.build_messages("rag", S.claim_text(claim), context=ctx.text)
            elif mode == "oracle":
                pair = C.oracle_context(claim, corpus)
                if pair is None:
                    continue
                text, _meta = pair
                messages = P.build_messages("oracle", S.claim_text(claim), context=text)
            else:
                messages = P.build_messages("llm_only", S.claim_text(claim))
            answer = client.ask(messages, P.ANSWER_SCHEMA)
            if mode == "oracle":
                # в режиме oracle передан ровно один документ — эталонный
                meta = C.oracle_context(claim, corpus)
                passed = {meta[1]["doc_id"]: meta[1]["sentences"]} if meta else {}
            else:
                passed = {d["doc_id"]: d["sentences"] for d in (ctx.documents if ctx else [])}
            parsed, status = E.parse_answer(answer.raw, passed,
                                            require_reference=(mode != "llm_only"))
            record = {
                "claim_id": claim["id"],
                "mode": mode,
                "k": k,
                "found": [{"doc_id": d, "score": round(s, 5)} for d, s in retrieved[claim["id"]]],
                "passed": ctx.documents if ctx else [],
                "context_tokens": ctx.tokens if ctx else 0,
                "prompt_tokens": answer.prompt_tokens,
                "prompt": messages[0]["content"],
                "raw": answer.raw,
                "answer": parsed,
                "parse_status": status,
                "generation_s": answer.seconds,
                "status": answer.status,
                "error": answer.error,
            }
            run.log(record)
            records.append(record)
            mark = "ok" if parsed else status
            print(f"{mode:9s} k={k} claim={claim['id']:5d} prompt={answer.prompt_tokens} "
                  f"gen={answer.seconds:5.1f} с -> {mark}")
        return records

    records: list[dict[str, Any]] = []
    if args.which == "exp1":
        q_plus = [c for c in dev if S.claim_label(c) in ("SUPPORT", "CONTRADICT")]
        records += run_mode("llm_only", None, dev)
        records += run_mode("rag", 3, dev)
        records += run_mode("oracle", None, q_plus)
    else:
        records += run_mode("rag", 1, dev)
        records += run_mode("rag", 5, dev)

    by_mode: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        by_mode.setdefault(f"{record['mode']}_k{record['k']}", []).append(record)
    claim_map = {c["id"]: c for c in claims}
    metrics: dict[str, Any] = {
        "index": index.meta,
        "retrieval": E.retrieval_metrics(dev, {c: [d for d, _ in retrieved[c]] for c in retrieved}),
        "modes": {name: E.summarize_answers(recs, claim_map) for name, recs in by_mode.items()},
        "passed_share": {
            str(k): E.passed_share(dev, {c["id"]: {d["doc_id"]: d["sentences"] for d in context_for(c, k).documents}
                                         for c in dev})
            for k in (1, 3, 5)
        },
    }
    if "llm_only_kNone" in by_mode and "rag_k3" in by_mode:
        metrics["transition_llm_only_to_rag3"] = E.paired_transitions(
            by_mode["llm_only_kNone"], by_mode["rag_k3"], claim_map)
    run.finish(metrics)
    print("\nкаталог:", run.dir)
    print(json.dumps({k: v for k, v in metrics.items() if k != "index"}, ensure_ascii=False, indent=2)[:3000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
