#!/usr/bin/env python
"""Пересчёт метрик ЛР2 по сохранённым ответам — без новых вызовов модели.

    python reanalyze_lr2.py [--which all|exp1|exp2] [--run <каталог>]

Нужен, потому что правила разбора менялись после серии: в LLM-only ссылка не
требуется, а oracle проверяет ссылку по эталонному документу. Ответы модели уже
сохранены, поэтому пересчёт не требует обращений к серверу (работа, п. 3.4).
Запускать после серий: по умолчанию пересчитываются обе — exp1 (LLM-only, RAG k=3,
oracle) и exp2 (RAG k=1, k=5).

Источник выбирается по названию серии в metadata.json, а не по времени каталога:
иначе повторный запуск взял бы каталог прошлого пересчёта (там нет сырых ответов)
или каталог индекса.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent

SOURCES = {
    "exp1": ("lr2_exp1_modes", "lr2_exp1_reanalysis"),
    "exp2": ("lr2_exp2_k", "lr2_exp2_reanalysis"),
}


def latest_run(series: str) -> Path | None:
    candidates: list[tuple[str, Path]] = []
    for path in (ROOT / "runs").iterdir():
        meta_path = path / "metadata.json"
        results = path / "results.jsonl"
        if not meta_path.is_file() or not results.is_file() or results.stat().st_size == 0:
            continue
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("series") != series:
            continue
        candidates.append((str(meta.get("finished_at") or meta.get("started_at") or ""), path))
    if not candidates:
        return None
    return max(candidates, key=lambda pair: pair[0])[1]




def process(source: Path, which: str, series: str) -> None:
    from lr2 import context as C
    from lr2 import evaluate as E
    from lr2 import scifact as S
    from lr2.runner import LR2Run

    corpus = S.load_corpus(ROOT / "data/scifact/data/corpus.jsonl")
    claims = S.load_claims(ROOT / "data/scifact/data/claims_dev.jsonl")
    claim_map = {c["id"]: c for c in claims}
    records = [json.loads(line) for line in (source / "results.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    print(f"источник: {source.name}, записей {len(records)}")

    run = LR2Run(experiment="lr2", series=series,
                 config={"which": "reanalysis", "source_run": source.name, "source_series": SOURCES[which][0],
                         "rules": {"llm_only": "без ссылки", "oracle": "ссылка по эталону",
                                   "link_denominator": "все SUPPORT и CONTRADICT, п. 6"}},
                 model_info={"name": "Qwen3-4B-Instruct-2507"}, project_root=ROOT)

    by_mode: dict[str, list[dict[str, Any]]] = {}
    reparsed: list[dict[str, Any]] = []
    for record in records:
        mode = record["mode"]
        claim = claim_map.get(record["claim_id"])
        if mode == "oracle":
            meta = C.oracle_context(claim, corpus) if claim is not None else None
            passed = {meta[1]["doc_id"]: meta[1]["sentences"]} if meta else {}
        elif mode == "rag":
            passed = {d["doc_id"]: d["sentences"] for d in record.get("passed", [])}
        else:
            passed = {}
        parsed, status = E.parse_answer(record.get("raw"), passed,
                                        require_reference=(mode != "llm_only"))
        updated = dict(record)
        updated["answer"] = parsed
        updated["parse_status"] = status
        by_mode.setdefault(f"{mode}_k{record.get('k')}", []).append(updated)
        reparsed.append({"mode": mode, "k": record.get("k"), "claim_id": record["claim_id"],
                         "parse_status": status, "label": (parsed or {}).get("label")})

    metrics: dict[str, Any] = {"source_run": source.name,
                               "modes": {name: E.summarize_answers(recs, claim_map) for name, recs in by_mode.items()}}
    if "llm_only_kNone" in by_mode and "rag_k3" in by_mode:
        metrics["transition_llm_only_to_rag3"] = E.paired_transitions(
            by_mode["llm_only_kNone"], by_mode["rag_k3"], claim_map)

    for row in reparsed:
        run.log(row)
    run.finish(metrics)

    lines = ["| Режим | Accuracy | SUPPORT | CONTRADICT | NOINFO | Верная ссылка | Разобрано |",
             "|---|---|---|---|---|---|---|"]
    for name, data in metrics["modes"].items():
        recall = data["per_class_recall"]
        link = data["correct_link_share"]
        lines.append("| {name} | {acc:.3f} | {s} | {c} | {n} | {link} | {ok}/{total} |".format(
            name=name.replace("_kNone", ""),
            acc=data["accuracy"],
            s=f"{recall.get('SUPPORT', 0):.3f}" if recall.get("SUPPORT") is not None else "—",
            c=f"{recall.get('CONTRADICT', 0):.3f}" if recall.get("CONTRADICT") is not None else "—",
            n=f"{recall.get('NOINFO', 0):.3f}" if recall.get("NOINFO") is not None else "—",
            link=f"{link:.3f}" if link is not None else "—",
            ok=data["parse_status"].get("ok", 0), total=data["requests"]))
    table = "\n".join(lines) + "\n"
    if "transition_llm_only_to_rag3" in metrics:
        tr = metrics["transition_llm_only_to_rag3"]
        table += f"\nПереход LLM-only → RAG k=3: исправлено {tr['fixed']}, испорчено {tr['broken']}, без изменений {tr['same']}.\n"
    (run.dir / "reanalysis.md").write_text(table, encoding="utf-8", newline="\n")
    print(table)
    print("каталог пересчёта:", run.dir)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--which", choices=["all", "exp1", "exp2"], default="all")
    parser.add_argument("--run", default=None, help="каталог запуска с results.jsonl (вместо --which)")
    parser.add_argument("--series", default=None)
    args = parser.parse_args(argv)
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))

    if args.run:
        source = Path(args.run)
        if not source.is_absolute():
            source = ROOT / source
        if not (source / "results.jsonl").is_file():
            print("нет results.jsonl в", source, file=sys.stderr)
            return 1
        which = "exp2" if "exp2" in source.name else "exp1"
        process(source, which, args.series or SOURCES[which][1])
        return 0

    which_list = ["exp1", "exp2"] if args.which == "all" else [args.which]
    for which in which_list:
        source = latest_run(SOURCES[which][0])
        if source is None:
            print(f"не найден запуск серии {SOURCES[which][0]}; пропускаю {which}")
            continue
        process(source, which, args.series or SOURCES[which][1])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
