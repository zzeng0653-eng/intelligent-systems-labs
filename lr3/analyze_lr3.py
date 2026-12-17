#!/usr/bin/env python
"""Таблицы, рисунки и разбор трейсов ЛР3 из сохранённых запусков.

    python analyze_lr3.py
"""

from __future__ import annotations

import json
import os
import statistics
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
REPORT = ROOT / "report_lr3"


def latest(prefix: str, exact_series: str | None = None) -> Path | None:
    """Последний запуск серии; служебные пересборки (например, *_lists) не подходят."""
    runs = [p for p in (ROOT / "runs").iterdir() if p.is_dir() and (p / "results.jsonl").is_file()]
    matched = []
    for p in runs:
        if prefix not in p.name:
            continue
        if exact_series is not None:
            meta = p / "metadata.json"
            if not meta.is_file():
                continue
            try:
                series = json.loads(meta.read_text(encoding="utf-8")).get("series")
            except json.JSONDecodeError:
                continue
            if series != exact_series:
                continue
        matched.append(p)
    return sorted(matched, key=lambda p: p.stat().st_mtime)[-1] if matched else None


def read(path: Path) -> list[dict[str, Any]]:
    return [json.loads(l) for l in (path / "results.jsonl").read_text(encoding="utf-8").splitlines()
            if l.strip()]


def md_table(headers: list[str], rows: list[list[Any]]) -> str:
    head = "| " + " | ".join(headers) + " |"
    sep = "|" + "|".join("---" for _ in headers) + "|"
    body = ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join([head, sep, *body]) + "\n"


def ru(x: float, nd: int = 3) -> str:
    return f"{x:.{nd}f}".replace(".", ",")


def setup_plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.grid": True,
                         "grid.alpha": 0.3, "axes.spines.top": False, "axes.spines.right": False,
                         "figure.dpi": 150})
    return plt


def main() -> int:
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))
    from lr2 import evaluate as E
    from lr2 import scifact as S

    plt = setup_plt()
    (REPORT / "tables").mkdir(parents=True, exist_ok=True)
    (REPORT / "figures").mkdir(parents=True, exist_ok=True)

    search = latest("lr3_search_dev", exact_series="lr3_search_dev")
    gen = latest("lr3_gen_dev", exact_series="lr3_gen_dev")
    hold = latest("lr3_holdout", exact_series="lr3_holdout")
    lr2 = latest("lr2_exp1_modes", exact_series="lr2_exp1_modes")
    if not all([search, gen, hold, lr2]):
        print("не хватает запусков", search, gen, hold, lr2, file=sys.stderr)
        return 1

    sm = json.loads((search / "metrics.json").read_text(encoding="utf-8"))
    hm = json.loads((hold / "metrics.json").read_text(encoding="utf-8"))

    claims = S.load_claims(ROOT / "data/scifact/data/claims_dev.jsonl")
    claim_map = {c["id"]: c for c in claims}
    dev_ids, hold_ids = S.split_dev(claims)
    devset, holdset = set(dev_ids), set(hold_ids)
    lr2_rows = read(lr2)
    gen_rows = read(gen)
    hold_rows = read(hold)
    dev_records = {
        "dense": [r for r in lr2_rows if r.get("mode") == "rag" and r.get("k") == 3],
        "rrf": [r for r in gen_rows if r["variant"] == "rrf"],
        "rrf_ce": [r for r in gen_rows if r["variant"] == "rrf_ce"],
    }
    hold_records = {
        "dense": [r for r in hold_rows if r["variant"] == "dense"],
        "rrf_ce": [r for r in hold_rows if r["variant"] == "rrf_ce"],
    }

    def evidence_share(records, ids):
        q = [r for r in records if r["claim_id"] in ids
             and S.claim_label(claim_map[r["claim_id"]]) in ("SUPPORT", "CONTRADICT")]
        good = 0
        for r in q:
            passed = {d["doc_id"]: d["sentences"] for d in r.get("passed", [])}
            if E.evidence_passed(claim_map[r["claim_id"]], passed):
                good += 1
        return good / len(q) if q else None

    def variant_metrics(records, ids):
        out = E.summarize_answers(records, claim_map)
        out["evidence_passed_share"] = evidence_share(records, ids)
        return out

    answers = {
        "dev": {name: variant_metrics(recs, devset) for name, recs in dev_records.items()},
        "holdout": {name: variant_metrics(recs, holdset) for name, recs in hold_records.items()},
    }

    summary: dict[str, Any] = {"search_run": search.name, "gen_run": gen.name,
                               "holdout_run": hold.name, "lr2_run": lr2.name}

    # --- таблица поиска на dev и holdout
    rows = []
    for name in ("dense", "bm25", "rrf", "rrf_ce"):
        d = sm["variants"][name]
        h = hm["search_metrics_holdout"][name]
        rows.append([name, ru(d["hit@3"]), ru(d["recall@3"]), ru(d["mrr@3"]), ru(d["recall@20"]),
                     ru(h["hit@3"]), ru(h["recall@3"]), ru(h["mrr@3"]), ru(h["recall@20"])])
    (REPORT / "tables" / "search.md").write_text(
        md_table(["Вариант", "Hit@3 dev", "Recall@3 dev", "MRR@3 dev", "Recall@20 dev",
                  "Hit@3 hold", "Recall@3 hold", "MRR@3 hold", "Recall@20 hold"], rows),
        encoding="utf-8", newline="\n")
    summary["search_table"] = rows

    # --- дополнительность методов (dev)
    comp = sm["complementarity"]
    rows = []
    for depth in ("depth_3", "depth_20"):
        g = comp[depth]["groups"]
        k = comp[depth]["rrf_kept_in_top3"]
        rows.append([depth.split("_")[1], g["both"], g["only_dense"], g["only_bm25"], g["neither"],
                     k.get("both", 0), k.get("only_dense", 0), k.get("only_bm25", 0)])
    (REPORT / "tables" / "complementarity.md").write_text(
        md_table(["Глубина", "оба", "только Dense", "только BM25", "ни один",
                  "RRF сохранил (оба)", "RRF сохранил (Dense)", "RRF сохранил (BM25)"], rows),
        encoding="utf-8", newline="\n")
    summary["complementarity"] = comp

    # --- время поиска
    measured = REPORT / "timing_per_query.json"
    t = json.loads(measured.read_text(encoding="utf-8")) if measured.exists() else sm["timing"]
    unit = 1000.0 if measured.exists() else 1.0
    digits = 3 if measured.exists() else 4
    rows = [[name, ru(t[key]["median"] * unit, digits), ru(t[key]["min"] * unit, digits),
             ru(t[key]["max"] * unit, digits)]
            for name, key in (("Dense (кодирование + поиск)", "dense_per_query"),
                              ("BM25", "bm25_per_query"), ("RRF", "rrf_per_query"),
                              ("Переранживание", "ce_per_query"))]
    unit_label = "мс" if measured.exists() else "с"
    (REPORT / "tables" / "timing.md").write_text(
        md_table(["Вариант", "медиана, " + unit_label, "минимум, " + unit_label,
                  "максимум, " + unit_label], rows),
        encoding="utf-8", newline="\n")
    summary["timing"] = rows

    # --- ответы модели на dev (пересчёт из сохранённых ответов, общие правила и знаменатели)
    labels = {"dense": "Dense (из ЛР2)", "rrf": "rrf", "rrf_ce": "rrf_ce"}

    def answer_row(name, metrics, label=None):
        rc = metrics["per_class_recall"]
        return [label or labels.get(name, name), ru(metrics["accuracy"]),
                ru(rc.get("SUPPORT", 0)), ru(rc.get("CONTRADICT", 0)), ru(rc.get("NOINFO", 0)),
                ru(metrics["correct_link_share"]), ru(metrics["evidence_passed_share"]),
                f"{metrics['parse_status'].get('ok', 0)}/{metrics['requests']}"]

    dem = answers["dev"]
    rows = [answer_row(name, dem[name]) for name in ("dense", "rrf", "rrf_ce")]
    (REPORT / "tables" / "answers_dev.md").write_text(
        md_table(["Вариант", "Accuracy", "SUPPORT", "CONTRADICT", "NOINFO", "Верная ссылка",
                  "Обоснование передано", "Разобрано"], rows),
        encoding="utf-8", newline="\n")
    summary["answers_dev"] = rows
    summary["transitions_dev"] = {
        "transition_dense_to_rrf": E.paired_transitions(dev_records["dense"], dev_records["rrf"], claim_map),
        "transition_dense_to_rrf_ce": E.paired_transitions(dev_records["dense"], dev_records["rrf_ce"], claim_map),
    }
    summary["answer_metrics_dev"] = dem

    # --- holdout: поиск и ответы рядом с dev (пересчёт из сохранённых ответов)
    ham = answers["holdout"]
    rows = [answer_row(name, ham[name], label=name) for name in ("dense", "rrf_ce")]
    (REPORT / "tables" / "answers_holdout.md").write_text(
        md_table(["Вариант", "Accuracy", "SUPPORT", "CONTRADICT", "NOINFO", "Верная ссылка",
                  "Обоснование передано", "Разобрано"], rows),
        encoding="utf-8", newline="\n")
    summary["answers_holdout"] = rows
    summary["transition_holdout"] = {
        "transition_dense_to_chosen": E.paired_transitions(hold_records["dense"], hold_records["rrf_ce"], claim_map)
    }
    summary["answer_metrics_holdout"] = ham

    # --- рисунки
    names = ["dense", "bm25", "rrf", "rrf_ce"]
    labels = ["Dense", "BM25", "RRF", "RRF+CE"]
    dev_hit = [sm["variants"][n]["hit@3"] for n in names]
    hold_hit = [hm["search_metrics_holdout"][n]["hit@3"] for n in names]
    dev_mrr = [sm["variants"][n]["mrr@3"] for n in names]
    hold_mrr = [hm["search_metrics_holdout"][n]["mrr@3"] for n in names]

    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    width = 0.2
    xs = range(len(names))
    ax.bar([x - 1.5 * width for x in xs], dev_hit, width, label="Hit@3, dev", color="#4C72B0")
    ax.bar([x - 0.5 * width for x in xs], hold_hit, width, label="Hit@3, holdout", color="#8FB3D9")
    ax.bar([x + 0.5 * width for x in xs], dev_mrr, width, label="MRR@3, dev", color="#55A868")
    ax.bar([x + 1.5 * width for x in xs], hold_mrr, width, label="MRR@3, holdout", color="#9CCB9F")
    ax.set_xticks(list(xs)); ax.set_xticklabels(labels)
    ax.set_ylim(0.6, 1.0); ax.set_ylabel("метрика")
    ax.set_title("Качество поиска: dev и отложенная часть")
    ax.legend(fontsize=7, ncol=2)
    fig.savefig(REPORT / "figures" / "search_metrics.png", bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(4.6, 2.8))
    x = range(2)
    ax.bar([i - 0.2 for i in x],
           [answers["dev"]["dense"]["accuracy"], answers["holdout"]["dense"]["accuracy"]],
           0.38, label="Dense", color="#4C72B0")
    ax.bar([i + 0.2 for i in x],
           [answers["dev"]["rrf_ce"]["accuracy"], answers["holdout"]["rrf_ce"]["accuracy"]],
           0.38, label="RRF + CE", color="#C44E52")
    ax.set_xticks(list(x)); ax.set_xticklabels(["dev", "holdout"])
    ax.set_ylim(0, 1); ax.set_ylabel("Accuracy")
    ax.set_title("Ответы модели: dev и отложенная часть")
    ax.legend(fontsize=8)
    fig.savefig(REPORT / "figures" / "answers.png", bbox_inches="tight")
    plt.close(fig)

    (REPORT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                                         encoding="utf-8", newline="\n")
    print("таблицы:", REPORT / "tables")
    print("рисунки:", REPORT / "figures")
    for name in ("search", "complementarity", "timing", "answers_dev", "answers_holdout"):
        print("\n===", name, "===")
        print((REPORT / "tables" / f"{name}.md").read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
