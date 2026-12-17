#!/usr/bin/env python
"""Разбор четырёх трейсов ЛР3 (п. 4.4): где появилось или потерялось обоснование.

    python traces_lr3.py
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
REPORT = ROOT / "report_lr3"


def latest(prefix: str) -> Path:
    runs = [p for p in (ROOT / "runs").iterdir() if p.is_dir() and (p / "results.jsonl").is_file()]
    return sorted([p for p in runs if prefix in p.name], key=lambda p: p.stat().st_mtime)[-1]


def read(path: Path) -> list[dict[str, Any]]:
    return [json.loads(l) for l in (path / "results.jsonl").read_text(encoding="utf-8").splitlines()
            if l.strip()]


def rank_of(doc_ids: list[str], target: str) -> int:
    return doc_ids.index(target) + 1 if target in doc_ids else 0


def main() -> int:
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))
    from lr2 import scifact as S

    corpus = S.load_corpus(ROOT / "data/scifact/data/corpus.jsonl")
    claims = {c["id"]: c for c in S.load_claims(ROOT / "data/scifact/data/claims_dev.jsonl")}
    search = latest("lr3_search_dev")
    gen = latest("lr3_gen_dev")
    lr2 = latest("lr2_exp1_modes")

    search_rows = {r["claim_id"]: r for r in read(search)}
    gen_rows: dict[tuple, dict] = {(r["variant"], r["claim_id"]): r for r in read(gen)}
    dense_rows = {r["claim_id"]: r for r in read(lr2) if r.get("mode") == "rag" and r.get("k") == 3}

    def relevant(claim_id: int) -> set[str]:
        return S.relevant_docs(claims[claim_id])

    def lists(claim_id: int) -> dict[str, list[str]]:
        row = search_rows[claim_id]
        return {"dense": [d["doc_id"] for d in row["dense"]],
                "bm25": [d["doc_id"] for d in row["bm25"]],
                "rrf": [d["doc_id"] for d in row["rrf"]],
                "rrf_ce": [d["doc_id"] for d in row["rrf_ce"]]}

    def find(predicate) -> int | None:
        for claim_id in search_rows:
            if claim_id in claims and predicate(claim_id):
                return claim_id
        return None

    def bm25_only(cid: int) -> bool:
        rel = relevant(cid)
        L = lists(cid)
        return bool(set(L["bm25"][:3]) & rel) and not set(L["dense"][:3]) & rel

    def dense_only(cid: int) -> bool:
        rel = relevant(cid)
        L = lists(cid)
        return bool(set(L["dense"][:3]) & rel) and not set(L["bm25"][:3]) & rel

    def answer_key(record: dict | None):
        if not record:
            return None
        ans = record.get("answer") or {}
        return (ans.get("label"), ans.get("doc_id"), tuple(ans.get("sentences") or []))

    def rrf_changed(cid: int) -> bool:
        L = lists(cid)
        if L["dense"][:3] == L["rrf"][:3]:
            return False
        return answer_key(dense_rows.get(cid)) != answer_key(gen_rows.get(("rrf", cid)))

    def ce_changed_answer(cid: int) -> bool:
        a = answer_key(gen_rows.get(("rrf", cid)))
        b = answer_key(gen_rows.get(("rrf_ce", cid)))
        return a is not None and b is not None and a != b

    cases = []
    used: set = set()

    def find_unused(predicate):
        for claim_id in search_rows:
            if claim_id in claims and claim_id not in used and predicate(claim_id):
                return claim_id
        return None

    for title, predicate in (
        ("BM25 нашёл то, что пропустил плотный поиск", bm25_only),
        ("Плотный поиск нашёл то, что пропустил BM25", dense_only),
        ("RRF изменил первую тройку", rrf_changed),
        ("Переранжирование изменило ответ модели", ce_changed_answer),
    ):
        cid = find_unused(predicate)
        if cid is not None:
            used.add(cid)
        if cid is None:
            print("не найден пример для:", title)
            continue
        claim = claims[cid]
        L = lists(cid)
        rel = relevant(cid)
        target = sorted(rel)[0]
        rrf_row = {d["doc_id"]: (d["score"], d["parts"]) for d in search_rows[cid]["rrf"]}
        parts = []
        parts.append(f"### {title}")
        parts.append("")
        parts.append(f"**Утверждение {cid}:** {S.claim_text(claim)}")
        parts.append("")
        parts.append(f"**Метка:** {S.claim_label(claim)}; эталонный документ {target}, "
                     f"предложения {S.evidence_sentences(claim, target)}")
        parts.append("")
        parts.append("| список | 1 | 2 | 3 | ранг эталона |")
        parts.append("|---|---|---|---|---|")
        for name in ("dense", "bm25", "rrf", "rrf_ce"):
            top = L[name][:3]
            parts.append(f"| {name} | " + " | ".join(top) + f" | {rank_of(L[name], target) or '—'} |")
        score, shares = rrf_row.get(target, (0.0, []))
        parts.append("")
        parts.append(f"**Вклад RRF для эталонного документа:** {score:.5f} "
                     f"(слагаемые: {', '.join(f'{s:.5f}' for s in shares) or 'документа нет ни в одном списке'})")
        rrf_3 = "да" if target in L["rrf"][:3] else "нет"
        ce_3 = "да" if target in L["rrf_ce"][:3] else "нет"
        parts.append(f"**В первой тройке RRF:** {rrf_3}; **после переранжирования:** {ce_3}.")
        for variant in ("rrf", "rrf_ce"):
            rec = gen_rows.get((variant, cid))
            if rec:
                answer = (rec.get("raw") or "—").strip().replace("\n", " ")
                parts.append(f"**Ответ {variant}:** {answer} (разбор: {rec.get('parse_status')})")
        parts.append("")
        cases.append("\n".join(parts))

    (REPORT / "traces.md").write_text("\n\n".join(cases) + "\n", encoding="utf-8", newline="\n")
    print("\n\n".join(cases))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
