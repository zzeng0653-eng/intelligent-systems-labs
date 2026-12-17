#!/usr/bin/env python
"""Эксперименты ЛР3: четыре варианта поиска и их влияние на ответ.

    python exp_lr3.py --which search    # dev: Dense, BM25, RRF, RRF+CE — метрики и время
    python exp_lr3.py --which gen       # dev: генерация RRF и RRF+CE (180 вызовов)
    python exp_lr3.py --which select    # правило выбора из п. 2.4 -> selection.json
    python exp_lr3.py --which holdout   # holdout: Dense и выбранный вариант (420 вызовов)
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
MODEL_NAME = "BAAI/bge-small-en-v1.5"
CE_NAME = "cross-encoder/ms-marco-MiniLM-L6-v2"


def load_all():
    from lr2 import scifact as S

    corpus = S.load_corpus(ROOT / "data/scifact/data/corpus.jsonl")
    claims = S.load_claims(ROOT / "data/scifact/data/claims_dev.jsonl")
    dev_ids, holdout_ids = S.split_dev(claims)
    by_id = {c["id"]: c for c in claims}
    return corpus, claims, by_id, dev_ids, holdout_ids


def q_plus(claims: list[dict]) -> list[dict]:
    from lr2 import scifact as S
    return [c for c in claims if S.claim_label(c) in ("SUPPORT", "CONTRADICT")]


# --------------------------------------------------------------------------
def latest_search_run() -> Path:
    runs = [p for p in (ROOT / "runs").iterdir()
            if p.is_dir() and "lr3_search_dev" in p.name and (p / "results.jsonl").is_file()]
    if not runs:
        raise SystemExit("не найден запуск поиска ЛР3")
    return sorted(runs, key=lambda p: p.stat().st_mtime)[-1]


def read_variant_lists(run_dir: Path, variants: list) -> dict:
    out = {v: {} for v in variants}
    for line in (run_dir / "results.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        for variant in variants:
            out[variant][record["claim_id"]] = [row["doc_id"] for row in record[variant]]
    return out


def load_lr2_dense() -> list:
    """Ответы Dense (k = 3) из ЛР2: модель, промпты и бюджет те же."""
    runs = [p for p in (ROOT / "runs").iterdir() if (p / "results.jsonl").is_file()]
    for run in runs:
        if "lr2_exp1_modes" not in run.name:
            continue
        records = [json.loads(l) for l in (run / "results.jsonl").read_text(encoding="utf-8").splitlines()
                   if l.strip()]
        dense = [r for r in records if r.get("mode") == "rag" and r.get("k") == 3]
        if dense:
            return dense
    return []


def metrics_for(claims: list[dict], lists: dict[Any, list[str]]) -> dict[str, Any]:
    from lr2.evaluate import retrieval_metrics
    return retrieval_metrics(claims, lists, ks=(3, 20))


def complementarity(claims: list[dict], dense: dict, bm25: dict, rrf: dict) -> dict[str, Any]:
    from lr2 import scifact as S

    out: dict[str, Any] = {}
    for depth in (3, 20):
        groups = {"both": 0, "only_dense": 0, "only_bm25": 0, "neither": 0}
        kept = {"both": 0, "only_dense": 0, "only_bm25": 0}
        for claim in claims:
            relevant = S.relevant_docs(claim)
            in_dense = bool(set(dense[claim["id"]][:depth]) & relevant)
            in_bm25 = bool(set(bm25[claim["id"]][:depth]) & relevant)
            if in_dense and in_bm25:
                key = "both"
            elif in_dense:
                key = "only_dense"
            elif in_bm25:
                key = "only_bm25"
            else:
                key = "neither"
            groups[key] += 1
            if key != "neither" and set(rrf[claim["id"]][:3]) & relevant:
                kept[key] += 1
        out[f"depth_{depth}"] = {"groups": groups, "rrf_kept_in_top3": kept}
    return out


def timings(seconds: list[float]) -> dict[str, float]:
    return {"median": statistics.median(seconds), "min": min(seconds), "max": max(seconds)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--which", choices=["search", "gen", "select", "holdout"], required=True)
    parser.add_argument("--allow-dirty", action="store_true")
    parser.add_argument("--limit", type=int, default=0, help="ограничить число утверждений (отладка)")
    parser.add_argument("--resume", default=None,
                        help="каталог прерванного запуска: продолжить с него")
    parser.add_argument("--force", action="store_true",
                        help="перезаписать selection.json (по умолчанию файл не трогается)")
    args = parser.parse_args(argv)
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))

    import yaml

    from lr2 import scifact as S
    from lr2.runner import LR2Run
    from lr3.bm25 import BM25, documents_from_corpus
    from lr3.variants import (DEPTH, doc_text_for_ce, dense_top20, load_cross_encoder,
                              rerank, rrf_from_ranked)

    cfg = yaml.safe_load((ROOT / "endpoint.yaml").read_text(encoding="utf-8"))
    corpus, claims, by_id, dev_ids, holdout_ids = load_all()

    if args.which == "search":
        dev = [by_id[i] for i in dev_ids]
        qp = q_plus(dev)
        config = {"experiment": "lr3", "which": "search", "claims": len(dev), "q_plus": len(qp),
                  "depth": DEPTH, "rrf_c": 60, "bm25": {"k1": 1.2, "b": 0.75},
                  "encoder": MODEL_NAME, "cross_encoder": CE_NAME,
                  "endpoint": cfg["server"]}
        run = LR2Run(experiment="lr3", series="lr3_search_dev", config=config,
                     model_info=cfg["model"], project_root=ROOT, final=not args.allow_dirty)

        bm25 = BM25(documents_from_corpus(corpus))
        texts = [S.claim_text(c) for c in dev]

        from lr2.index import DenseIndex
        index = DenseIndex.load(ROOT / "data/index/bge-small-en-v1.5.npz")

        t0 = time.perf_counter()
        dense = dense_top20(index, MODEL_NAME, texts)
        dense_seconds = time.perf_counter() - t0
        print(f"Dense: 90 запросов за {dense_seconds:.1f} с")

        t0 = time.perf_counter()
        lexical = [bm25.search(t, top=20) for t in texts]
        bm25_seconds = time.perf_counter() - t0
        print(f"BM25: 90 запросов за {bm25_seconds:.1f} с")

        t0 = time.perf_counter()
        merged = [rrf_from_ranked(d, l) for d, l in zip(dense, lexical)]
        rrf_seconds = time.perf_counter() - t0
        print(f"RRF: 90 запросов за {rrf_seconds:.3f} с")

        tokenizer, model = load_cross_encoder(CE_NAME)
        reranked: list[list[tuple[str, float]]] = []
        ce_times: list[float] = []
        t_all = time.perf_counter()
        for claim, cand in zip(dev, merged):
            ids = [d for d, _, _ in cand]
            start = time.perf_counter()
            reranked.append(rerank(S.claim_text(claim), [doc_text_for_ce(corpus[d]) for d in ids],
                                   ids, tokenizer, model))
            ce_times.append(time.perf_counter() - start)
        print(f"RRF + CE: 90 запросов за {time.perf_counter() - t_all:.1f} с "
              f"(медиана {statistics.median(ce_times):.2f} с)")

        lists = {
            "dense": {c["id"]: [d for d, _ in row] for c, row in zip(dev, dense)},
            "bm25": {c["id"]: [d for d, _ in row] for c, row in zip(dev, lexical)},
            "rrf": {c["id"]: [d for d, _, _ in row] for c, row in zip(dev, merged)},
            "rrf_ce": {c["id"]: [d for d, _ in row] for c, row in zip(dev, reranked)},
        }

        metrics = {
            "variants": {name: metrics_for(qp, lists[name]) for name in lists},
            "complementarity": complementarity(qp, lists["dense"], lists["bm25"], lists["rrf"]),
            "timing": {
                "dense_per_query": timings([dense_seconds / len(dev)] * len(dev)),
                "bm25_per_query": timings([bm25_seconds / len(dev)] * len(dev)),
                "rrf_per_query": timings([rrf_seconds / len(dev)] * len(dev)),
                "ce_per_query": timings(ce_times),
                "total_seconds": {"dense": dense_seconds, "bm25": bm25_seconds,
                                  "rrf": rrf_seconds, "ce": sum(ce_times)},
            },
        }

        for claim, d_row, b_row, r_row, c_row in zip(dev, dense, lexical, merged, reranked):
            run.log({
                "claim_id": claim["id"], "label": S.claim_label(claim),
                "dense": [{"doc_id": d, "score": round(s, 5)} for d, s in d_row],
                "bm25": [{"doc_id": d, "score": round(s, 5)} for d, s in b_row],
                "rrf": [{"doc_id": d, "score": round(s, 8), "parts": [round(p, 8) for p in parts]}
                        for d, s, parts in r_row],
                "rrf_ce": [{"doc_id": d, "score": round(s, 5)} for d, s in c_row],
            })

        run.finish(metrics)
        print("\nкаталог:", run.dir)
        for name, data in metrics["variants"].items():
            print(f"  {name:7s} Hit@3 {data['hit@3']:.3f}  Recall@3 {data['recall@3']:.3f}  "
                  f"MRR@3 {data['mrr@3']:.3f}  Recall@20 {data['recall@20']:.3f}")
        print(json.dumps(metrics["complementarity"], ensure_ascii=False, indent=2))
        return 0

    if args.which == "gen":
        from lr1.prompts import ServerTokenizer
        from lr2 import context as C
        from lr2 import evaluate as E
        from lr2 import prompts as P
        from lr2.client import JsonClient

        dev = [by_id[i] for i in dev_ids]
        searched = latest_search_run()
        lists = read_variant_lists(searched, ["rrf", "rrf_ce"])
        print(f"списки из {searched.name}")

        tokenizer = ServerTokenizer(cfg["server"]["root_url"])
        count = lambda text: len(tokenizer.tokenize(text))
        client = JsonClient(cfg["server"]["base_url"], cfg["server"]["model"])

        config = {"experiment": "lr3", "which": "gen", "search_run": searched.name,
                  "variants": ["rrf", "rrf_ce"], "claims": args.limit or len(dev),
                  "budget": 2048, "k": 3, "endpoint": cfg["server"]}
        run = LR2Run(experiment="lr3", series="lr3_gen_dev", config=config,
                     model_info=cfg["model"], project_root=ROOT, final=not args.allow_dirty)

        subset = dev[: args.limit] if args.limit else dev
        records = []
        try:
            for variant in ("rrf", "rrf_ce"):
                for index, claim in enumerate(subset, start=1):
                    doc_ids = lists[variant][claim["id"]][:3]
                    instruction = count(P.RAG_INSTRUCTION + "\n\nClaim: " + S.claim_text(claim)
                                        + "\n\nDocuments:\n")
                    ctx = C.build_context([(d, 0.0) for d in doc_ids], corpus, count,
                                          budget=2048, instruction_tokens=instruction)
                    passed = {d["doc_id"]: d["sentences"] for d in ctx.documents}
                    answer = client.ask(P.build_messages("rag", S.claim_text(claim), context=ctx.text),
                                        P.ANSWER_SCHEMA)
                    parsed, status = E.parse_answer(answer.raw, passed)
                    record = {"claim_id": claim["id"], "label": S.claim_label(claim),
                              "variant": variant, "docs": doc_ids, "passed": ctx.documents,
                              "context_tokens": ctx.tokens, "prompt_tokens": answer.prompt_tokens,
                              "raw": answer.raw, "answer": parsed, "parse_status": status,
                              "generation_s": round(answer.seconds, 2)}
                    run.log(record)
                    records.append(record)
                    mark = "ok" if parsed else status
                    print(f"[{variant}] {index}/{len(subset)} claim {claim['id']}: "
                          f"{answer.prompt_tokens} ток., {answer.seconds:.1f} с -> {mark}", flush=True)
        except BaseException:
            import traceback
            run.fail(traceback.format_exc())
            raise

        claim_map = {c["id"]: c for c in claims}
        by_variant = {}
        for record in records:
            by_variant.setdefault(record["variant"], []).append(record)
        metrics = {"variants": {name: E.summarize_answers(recs, claim_map)
                                for name, recs in by_variant.items()}}
        dense_records = load_lr2_dense()
        if dense_records:
            for name, recs in by_variant.items():
                metrics[f"transition_dense_to_{name}"] = E.paired_transitions(
                    dense_records, recs, claim_map)
        run.finish(metrics)
        print("\nкаталог:", run.dir)
        for name, data in metrics["variants"].items():
            print(f"  {name:7s} Accuracy {data['accuracy']:.3f}  ссылка "
                  f"{data['correct_link_share']:.3f}  разобрано "
                  f"{data['parse_status'].get('ok', 0)}/{data['requests']}")
        return 0

    if args.which == "select":
        import hashlib
        import subprocess

        target = ROOT / "selection.json"
        if target.exists() and not args.force:
            print("selection.json уже есть — это доказательство, что вариант выбран до опыта.")
            print("Перезаписывать его при демонстрации не нужно; если всё же нужно: --force")
            return 0

        searched = latest_search_run()
        metrics = json.loads((searched / "metrics.json").read_text(encoding="utf-8"))
        variants = metrics["variants"]
        best = None
        for key, title in (("bm25", "BM25"), ("rrf", "RRF"), ("rrf_ce", "RRF + CE")):
            data = variants[key]
            score = (round(data["mrr@3"], 12), round(data["recall@3"], 12))
            if best is None or score > best[0]:
                best = (score, key, title)
        config_hash = hashlib.sha256(
            json.dumps({k: variants[k] for k in ("bm25", "rrf", "rrf_ce")},
                       sort_keys=True).encode()).hexdigest()[:16]
        selection = {
            "rule": "max MRR@3 on dev among BM25, RRF, RRF+CE; tie -> max Recall@3; tie -> simpler",
            "chosen": best[1], "chosen_title": best[2],
            "dev_metrics": {k: variants[k] for k in ("dense", "bm25", "rrf", "rrf_ce")},
            "source_run": searched.name, "config_hash": config_hash,
            "commit": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                                     cwd=ROOT).stdout.strip(),
        }
        (ROOT / "selection.json").write_text(
            json.dumps(selection, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
        print(f"выбран {best[2]} ({best[1]}): MRR@3 {variants[best[1]]['mrr@3']:.3f}, "
              f"Recall@3 {variants[best[1]]['recall@3']:.3f}")
        print("selection.json записан")
        return 0

    if args.which == "holdout":
        from lr1.prompts import ServerTokenizer
        from lr2 import context as C
        from lr2 import evaluate as E
        from lr2 import prompts as P
        from lr2.client import JsonClient
        from lr2.index import DenseIndex
        from lr3.variants import (doc_text_for_ce, dense_top20, load_cross_encoder, rerank,
                                  rrf_from_ranked)

        selection = json.loads((ROOT / "selection.json").read_text(encoding="utf-8"))
        chosen = selection["chosen"]
        variant_title = selection["chosen_title"]
        print(f"выбранный вариант: {variant_title} ({chosen})")

        holdout = [by_id[i] for i in holdout_ids]
        qp_h = q_plus(holdout)
        texts = [S.claim_text(c) for c in holdout]

        bm25 = BM25(documents_from_corpus(corpus))
        index = DenseIndex.load(ROOT / "data/index/bge-small-en-v1.5.npz")
        dense = dense_top20(index, MODEL_NAME, texts)
        lexical = [bm25.search(t, top=20) for t in texts]
        merged = [rrf_from_ranked(d, l) for d, l in zip(dense, lexical)]

        tokenizer_ce, model_ce = load_cross_encoder(CE_NAME)
        reranked = []
        for claim, cand in zip(holdout, merged):
            ids = [d for d, _, _ in cand]
            reranked.append(rerank(S.claim_text(claim), [doc_text_for_ce(corpus[d]) for d in ids],
                                   ids, tokenizer_ce, model_ce))

        lists = {
            "dense": {c["id"]: [d for d, _ in row] for c, row in zip(holdout, dense)},
            "bm25": {c["id"]: [d for d, _ in row] for c, row in zip(holdout, lexical)},
            "rrf": {c["id"]: [d for d, _, _ in row] for c, row in zip(holdout, merged)},
            "rrf_ce": {c["id"]: [d for d, _ in row] for c, row in zip(holdout, reranked)},
        }
        search_metrics = {name: metrics_for(qp_h, lists[name]) for name in lists}
        print("метрики поиска на holdout (Q+ =", len(qp_h), ")")
        for name, data in search_metrics.items():
            print(f"  {name:7s} Hit@3 {data['hit@3']:.3f}  Recall@3 {data['recall@3']:.3f}  "
                  f"MRR@3 {data['mrr@3']:.3f}  Recall@20 {data['recall@20']:.3f}")

        variants_to_run = ["dense", chosen] if chosen != "dense" else ["dense"]
        tokenizer = ServerTokenizer(cfg["server"]["root_url"])
        count = lambda text: len(tokenizer.tokenize(text))
        client = JsonClient(cfg["server"]["base_url"], cfg["server"]["model"])

        config = {"experiment": "lr3", "which": "holdout", "selection": selection["chosen"],
                  "variant_title": variant_title, "claims": len(holdout), "q_plus": len(qp_h),
                  "variants": variants_to_run, "budget": 2048, "k": 3,
                  "selection_hash": selection["config_hash"], "endpoint": cfg["server"]}
        run = LR2Run(experiment="lr3", series="lr3_holdout", config=config,
                     model_info=cfg["model"], project_root=ROOT, final=not args.allow_dirty)

        records = []
        done: set = set()
        if args.resume:
            previous = Path(args.resume)
            for line in (previous / "results.jsonl").read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                old = json.loads(line)
                run.log(old)
                records.append(old)
                done.add((old["variant"], old["claim_id"]))
            print(f"продолжение с {previous.name}: уже готово {len(records)} записей")
        try:
            for variant in variants_to_run:
                for index_claim, claim in enumerate(holdout[: args.limit or None], start=1):
                    if (variant, claim["id"]) in done:
                        continue
                    doc_ids = lists[variant][claim["id"]][:3]
                    instruction = count(P.RAG_INSTRUCTION + "\n\nClaim: " + S.claim_text(claim)
                                        + "\n\nDocuments:\n")
                    ctx = C.build_context([(d, 0.0) for d in doc_ids], corpus, count,
                                          budget=2048, instruction_tokens=instruction)
                    passed = {d["doc_id"]: d["sentences"] for d in ctx.documents}
                    answer = client.ask(P.build_messages("rag", S.claim_text(claim), context=ctx.text),
                                        P.ANSWER_SCHEMA)
                    parsed, status = E.parse_answer(answer.raw, passed)
                    record = {"claim_id": claim["id"], "label": S.claim_label(claim),
                              "variant": variant, "docs": doc_ids, "passed": ctx.documents,
                              "context_tokens": ctx.tokens, "prompt_tokens": answer.prompt_tokens,
                              "raw": answer.raw, "answer": parsed, "parse_status": status,
                              "generation_s": round(answer.seconds, 2)}
                    run.log(record)
                    records.append(record)
                    mark = "ok" if parsed else status
                    print(f"[{variant}] {index_claim}/{len(holdout)} claim {claim['id']}: "
                          f"{answer.prompt_tokens} ток., {answer.seconds:.1f} с -> {mark}", flush=True)
        except BaseException:
            import traceback
            run.fail(traceback.format_exc())
            raise
        finally:
            (run.dir / "search_metrics_holdout.json").write_text(
                json.dumps(search_metrics, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8", newline="\n")

        claim_map = {c["id"]: c for c in claims}
        by_variant = {}
        for record in records:
            by_variant.setdefault(record["variant"], []).append(record)
        metrics = {"search_metrics_holdout": search_metrics,
                   "variants": {name: E.summarize_answers(recs, claim_map)
                                for name, recs in by_variant.items()}}
        if "dense" in by_variant and chosen in by_variant:
            metrics["transition_dense_to_chosen"] = E.paired_transitions(
                by_variant["dense"], by_variant[chosen], claim_map)
        run.finish(metrics)
        print("\nкаталог:", run.dir)
        for name, data in metrics["variants"].items():
            print(f"  {name:7s} Accuracy {data['accuracy']:.3f}  ссылка "
                  f"{data['correct_link_share']:.3f}  разобрано "
                  f"{data['parse_status'].get('ok', 0)}/{data['requests']}")
        return 0

    print(f"режим {args.which} ещё не реализован", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
