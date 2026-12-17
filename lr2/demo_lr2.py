#!/usr/bin/env python
"""Живая демонстрация ЛР2 на одном утверждении (около 25 секунд).

    python demo_lr2.py [--claim-id 56] [--k 3]

Показывает весь путь: запрос → поиск → сборка контекста → ответ модели по схеме
→ сверка с разметкой. Один вызов модели, поэтому годится для защиты.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--claim-id", type=int, default=None)
    parser.add_argument("--k", type=int, default=3)
    args = parser.parse_args(argv)
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))

    import yaml

    from lr1.prompts import ServerTokenizer
    from lr2 import context as C
    from lr2 import evaluate as E
    from lr2 import prompts as P
    from lr2 import scifact as S
    from lr2.client import JsonClient
    from lr2.index import DenseIndex

    cfg = yaml.safe_load((ROOT / "endpoint.yaml").read_text(encoding="utf-8"))
    corpus = S.load_corpus(ROOT / "data/scifact/data/corpus.jsonl")
    claims = {c["id"]: c for c in S.load_claims(ROOT / "data/scifact/data/claims_dev.jsonl")}
    dev, _ = S.split_dev(list(claims.values()))

    claim_id = args.claim_id or next(i for i in dev if S.claim_label(claims[i]) == "SUPPORT")
    claim = claims[claim_id]
    gold = S.claim_label(claim)

    index = DenseIndex.load(ROOT / "data/index/bge-small-en-v1.5.npz")
    tokenizer = ServerTokenizer(cfg["server"]["root_url"])
    count = lambda text: len(tokenizer.tokenize(text))

    print("=" * 70)
    print(f"Утверждение #{claim_id}: {S.claim_text(claim)}")
    print(f"Эталонная метка: {gold}")
    print("=" * 70)

    hits = index.search("BAAI/bge-small-en-v1.5", [S.claim_text(claim)], top_k=5)[0]
    print("\nНайдено (топ-5):")
    for rank, (doc_id, score) in enumerate(hits, start=1):
        mark = " <-- эталонный документ" if doc_id in S.relevant_docs(claim) else ""
        print(f"  {rank}. doc_id={doc_id}  косинус {score:.3f}{mark}")

    instruction = count(P.RAG_INSTRUCTION + "\n\nClaim: " + S.claim_text(claim) + "\n\nDocuments:\n")
    ctx = C.build_context(hits[: args.k], corpus, count, budget=2048, instruction_tokens=instruction)
    passed = {d["doc_id"]: d["sentences"] for d in ctx.documents}
    print(f"\nПередано в промпт: {len(ctx.documents)} документа(ов), {ctx.tokens} токенов контекста")
    for doc in ctx.documents:
        print(f"  doc_id={doc['doc_id']}, предложений {len(doc['sentences'])}")

    client = JsonClient(cfg["server"]["base_url"], cfg["server"]["model"])
    answer = client.ask(P.build_messages("rag", S.claim_text(claim), context=ctx.text), P.ANSWER_SCHEMA)
    parsed, status = E.parse_answer(answer.raw, passed)
    print(f"\nОтвет модели ({answer.seconds:.1f} с):")
    print("  " + (answer.raw or "").strip().replace("\n", " "))

    print("\nРазбор:")
    print(f"  статус разбора: {status}")
    if parsed is not None:
        print(f"  метка совпала с эталоном: {'да' if parsed['label'] == gold else 'нет'}")
        if gold in ("SUPPORT", "CONTRADICT"):
            print(f"  ссылка верна: {'да' if E.correct_link(claim, parsed) else 'нет'}")
        print(f"  обоснование передано целиком: {'да' if E.evidence_passed(claim, passed) else 'нет'}")

    evidence = {d: S.evidence_sentences(claim, d) for d in S.relevant_docs(claim)}
    print(f"\nЭталон: документы {sorted(evidence)}, предложения {evidence}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
