#!/usr/bin/env python
"""Дополнительные числа ЛР2: переходы k, сравнение на 60 утверждениях,
средние размеры контекста, четыре случая и пересчёт бюджета 1024.

    python scripts/lr2_extra.py     # нужны данные, индекс и сервер /tokenize

Модель не вызывается: всё считается по сохранённым запускам. Пишет
report_lr2/extra.json, report_lr2/cases.md и report_lr2/tables/budget_1024.md.
"""

from __future__ import annotations

import json
import os
import statistics
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "report_lr2"
QPLUS_IDS = [1132, 56, 132, 756]
BUDGETS = (1024, 2048)


def read_records(run_dir: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in (run_dir / "results.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]


def latest(series: str) -> Path | None:
    candidates: list[tuple[str, Path]] = []
    for path in (ROOT / "runs").iterdir():
        meta_path = path / "metadata.json"
        results = path / "results.jsonl"
        if not meta_path.is_file() or not results.is_file() or results.stat().st_size == 0:
            continue
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("series") == series:
            candidates.append((str(meta.get("finished_at") or ""), path))
    return max(candidates, key=lambda pair: pair[0])[1] if candidates else None


def main() -> int:
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))
    import yaml
    from lr1.prompts import ServerTokenizer
    from lr2 import context as C
    from lr2 import evaluate as E
    from lr2 import prompts as P
    from lr2 import scifact as S

    corpus = S.load_corpus(ROOT / "data/scifact/data/corpus.jsonl")
    claims = S.load_claims(ROOT / "data/scifact/data/claims_dev.jsonl")
    claim_map = {c["id"]: c for c in claims}
    dev_ids, _holdout = S.split_dev(claims)
    devset = set(dev_ids)
    qplus = [c for c in claims if c["id"] in devset and S.claim_label(c) in ("SUPPORT", "CONTRADICT")]

    exp1 = latest("lr2_exp1_modes")
    exp1_rea = latest("lr2_exp1_reanalysis")
    exp2 = latest("lr2_exp2_k")
    if exp1 is None or exp1_rea is None or exp2 is None:
        print("нет нужных запусков (exp1, reanalysis, exp2)", file=sys.stderr)
        return 1

    def rag_records(run_dir: Path) -> list[dict[str, Any]]:
        out = []
        for record in read_records(run_dir):
            if record.get("mode") != "rag":
                continue
            passed = {d["doc_id"]: d["sentences"] for d in record.get("passed", [])}
            parsed, status = E.parse_answer(record.get("raw"), passed)
            clean = dict(record)
            clean["answer"] = parsed
            clean["parse_status"] = status
            out.append(clean)
        return out

    rag = {1: [r for r in rag_records(exp2) if r["k"] == 1],
           3: rag_records(exp1),
           5: [r for r in rag_records(exp2) if r["k"] == 5]}
    labels = {k: {r["claim_id"]: (r.get("answer") or {}).get("label") for r in rows} for k, rows in rag.items()}

    # --- сравнение на одних и тех же 60 утверждениях Q+
    rea_labels = {(r["mode"], r.get("k")): {
        row["claim_id"]: row.get("label") for row in read_records(exp1_rea)
        if row.get("mode") == r["mode"] and row.get("k") == r.get("k")} for r in read_records(exp1_rea)}
    llm_labels = rea_labels.get(("llm_only", None), {})
    oracle_labels = rea_labels.get(("oracle", None), {})

    def count_correct(mapping: dict[int, Any]) -> dict[str, Any]:
        good = sum(1 for c in qplus if mapping.get(c["id"]) == S.claim_label(c))
        return {"correct": good, "total": len(qplus), "accuracy": good / len(qplus)}

    qplus_cmp = {
        "llm_only": count_correct(llm_labels),
        "rag_k3": count_correct(labels[3]),
        "oracle": count_correct(oracle_labels),
    }

    # --- попарные переходы k=1 -> k=3 -> k=5 (точность и верная ссылка)
    def label_trans(a: dict[int, Any], b: dict[int, Any]) -> dict[str, int]:
        fixed = broken = same = 0
        for c in claims:
            if c["id"] not in devset:
                continue
            gold = S.claim_label(c)
            ok_a = a.get(c["id"]) == gold
            ok_b = b.get(c["id"]) == gold
            if ok_a and not ok_b:
                broken += 1
            elif not ok_a and ok_b:
                fixed += 1
            else:
                same += 1
        return {"fixed": fixed, "broken": broken, "same": same}

    def link_trans(k_a: int, k_b: int) -> dict[str, int]:
        by_a = {r["claim_id"]: r for r in rag[k_a]}
        by_b = {r["claim_id"]: r for r in rag[k_b]}
        fixed = broken = same = 0
        for c in qplus:
            a = by_a.get(c["id"])
            b = by_b.get(c["id"])
            if a is None or b is None:
                continue
            ok_a = bool(a.get("answer")) and E.correct_link(c, a["answer"])
            ok_b = bool(b.get("answer")) and E.correct_link(c, b["answer"])
            if ok_a and not ok_b:
                broken += 1
            elif not ok_a and ok_b:
                fixed += 1
            else:
                same += 1
        return {"fixed": fixed, "broken": broken, "same": same}

    transitions = {
        "k1_k3": {"accuracy": label_trans(labels[1], labels[3]), "links": link_trans(1, 3)},
        "k3_k5": {"accuracy": label_trans(labels[3], labels[5]), "links": link_trans(3, 5)},
    }

    # --- средние размеры контекста и число переданных документов
    k_stats: dict[str, Any] = {}
    for k, rows in rag.items():
        docs = [len(r.get("passed", [])) for r in rows]
        ctx_tokens = [r.get("context_tokens", 0) for r in rows]
        prompts = [r["prompt_tokens"] for r in rows if r.get("prompt_tokens")]
        gen = [r["generation_s"] for r in rows if r.get("generation_s") is not None]
        truncated = sum(1 for r in rows if any(not d.get("complete", True) for d in r.get("passed", [])))
        full5 = sum(1 for r in rows if len(r.get("passed", [])) == 5 and all(d.get("complete", True) for d in r["passed"]))
        k_stats[str(k)] = {
            "mean_documents": statistics.mean(docs),
            "mean_context_tokens": statistics.mean(ctx_tokens),
            "mean_prompt_tokens": statistics.mean(prompts),
            "median_prompt_tokens": statistics.median(prompts),
            "median_generation_s": statistics.median(gen),
            "truncated_records": truncated,
            "all_five_complete": full5,
        }

    # --- случай «найдено, но не поместилось»: должно быть 0 на Q+
    by_claim3 = {r["claim_id"]: r for r in rag[3]}
    not_fit = 0
    for c in qplus:
        r = by_claim3[c["id"]]
        found = [d["doc_id"] for d in r["found"]][:3]
        passed = {d["doc_id"]: d["sentences"] for d in r["passed"]}
        if set(found) & S.relevant_docs(c) and not E.evidence_passed(c, passed):
            not_fit += 1

    # --- четыре разобранных случая (RAG k=3)
    case_specs = [
        ("не найдено", 1132, "свидетельство не найдено"),
        ("передано, ответ неверен", 56, "свидетельство передано, но ответ неверен"),
        ("ошибка на NOINFO", 132, "ошибка на утверждении NOINFO"),
        ("метка верна, ссылка нет", 756, "метка верна, ссылка неверна"),
    ]
    cases = []
    for title, cid, stage in case_specs:
        claim = claim_map[cid]
        record = by_claim3[cid]
        gold = S.claim_label(claim)
        found = [{"doc_id": d["doc_id"], "score": round(d["score"], 5)} for d in record["found"][:3]]
        passed = [{"doc_id": d["doc_id"], "sentences": d["sentences"], "complete": d.get("complete", True)}
                  for d in record.get("passed", [])]
        answer = record.get("answer")
        # проверки, что выбранные случаи действительно иллюстрируют категорию
        if title == "не найдено":
            assert gold in ("SUPPORT", "CONTRADICT") and not (set(d["doc_id"] for d in found) & S.relevant_docs(claim))
            assert (answer or {}).get("label") == "NOINFO"
        elif title == "передано, ответ неверен":
            passed_map = {d["doc_id"]: d["sentences"] for d in record["passed"]}
            assert gold in ("SUPPORT", "CONTRADICT") and E.evidence_passed(claim, passed_map)
            assert answer is not None and answer.get("label") != gold
        elif title == "ошибка на NOINFO":
            assert gold == "NOINFO" and answer is not None and answer.get("label") in ("SUPPORT", "CONTRADICT")
        else:
            assert answer is not None and answer.get("label") == gold and not E.correct_link(claim, answer)
        cases.append({
            "case": title, "stage": stage, "claim_id": cid, "claim": S.claim_text(claim), "gold": gold,
            "found": found, "passed": passed, "raw": record.get("raw"), "parse_status": record.get("parse_status"),
            "answer": answer,
            "gold_evidence": {d: S.evidence_sentences(claim, d) for d in sorted(S.relevant_docs(claim))},
            "prompt_tokens": record.get("prompt_tokens"), "context_tokens": record.get("context_tokens"),
        })

    # --- бюджет 1024: пересчёт без вызовов модели (нужен только /tokenize)
    cfg = yaml.safe_load((ROOT / "endpoint.yaml").read_text(encoding="utf-8"))
    tokenizer = ServerTokenizer(cfg["server"]["root_url"])
    budget_rows = []
    budgets: dict[str, Any] = {}
    for budget in BUDGETS:
        good = 0
        docs_all, ctx_all = [], []
        for claim in qplus:
            record = by_claim3[claim["id"]]
            found = [(d["doc_id"], d["score"]) for d in record["found"][:3]]
            instruction = len(tokenizer.tokenize(P.RAG_INSTRUCTION + "\n\nClaim: " + S.claim_text(claim) + "\n\nDocuments:\n"))
            ctx = C.build_context(found, corpus, lambda text: len(tokenizer.tokenize(text)),
                                  budget=budget, instruction_tokens=instruction)
            passed = {d["doc_id"]: d["sentences"] for d in ctx.documents}
            if E.evidence_passed(claim, passed):
                good += 1
            docs_all.append(len(ctx.documents))
            ctx_all.append(ctx.tokens)
        budgets[str(budget)] = {
            "evidence_passed": good, "total": len(qplus), "share": good / len(qplus),
            "mean_documents": statistics.mean(docs_all), "mean_context_tokens": statistics.mean(ctx_all),
        }
        budget_rows.append([budget, good, len(qplus), f"{good / len(qplus):.3f}",
                            f"{statistics.mean(docs_all):.2f}", f"{statistics.mean(ctx_all):.1f}"])

    extra = {
        "exp1_run": exp1.name, "exp1_reanalysis": exp1_rea.name, "exp2_run": exp2.name,
        "qplus": {"n": len(qplus), **qplus_cmp},
        "transitions_k": transitions,
        "k_stats": k_stats,
        "found_but_not_fit_k3": not_fit,
        "cases": cases,
        "budget": budgets,
    }
    (REPORT / "extra.json").write_text(json.dumps(extra, ensure_ascii=False, indent=2) + "\n",
                                       encoding="utf-8", newline="\n")

    lines = ["# Четыре разобранных случая (RAG k=3, dev)", ""]
    lines.append(f"Случаев «найдено, но не поместилось» на Q+ при k=3: {not_fit} — разбираем вместо него ошибку ссылки.")
    lines.append("")
    for idx, case in enumerate(cases, start=1):
        found = ", ".join(f"{d['doc_id']} ({d['score']:.3f})" for d in case["found"])
        passed = "; ".join(f"{d['doc_id']} {d['sentences']}" for d in case["passed"]) or "—"
        ev = "; ".join(f"{d} {v}" for d, v in case["gold_evidence"].items()) or "—"
        lines.append(f"## {idx}. {case['case']}")
        lines.append(f"- Утверждение #{case['claim_id']}, метка {case['gold']}: {case['claim']}")
        lines.append(f"- Эталонное обоснование: {ev}")
        lines.append(f"- Найдено (топ-3): {found}")
        lines.append(f"- Передано: {passed}; токенов контекста {case['context_tokens']}, промпт {case['prompt_tokens']}")
        lines.append(f"- Сырой ответ: {case['raw']}")
        lines.append(f"- Этап потери: {case['stage']}")
        lines.append("")
    (REPORT / "cases.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")

    table = ["| Бюджет | Обоснование передано | Доля | Документов | Токенов контекста |",
             "|---|---|---|---|---|"]
    for row in budget_rows:
        table.append(f"| {row[0]} | {row[1]}/{row[2]} | {row[3]} | {row[4]} | {row[5]} |")
    (REPORT / "tables" / "budget_1024.md").write_text("\n".join(table) + "\n", encoding="utf-8", newline="\n")

    print("Q+ сравнение:", extra["qplus"])
    print("переходы:", json.dumps(transitions, ensure_ascii=False))
    print("k_stats:", json.dumps({k: {kk: (round(vv, 3) if isinstance(vv, float) else vv) for kk, vv in v.items()} for k, v in k_stats.items()}, ensure_ascii=False))
    print("не поместилось (k=3):", not_fit)
    print("бюджет:", json.dumps(budgets, ensure_ascii=False))
    print("записан", REPORT / "extra.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
