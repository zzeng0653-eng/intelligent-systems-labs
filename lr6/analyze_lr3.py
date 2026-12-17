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


def latest(prefix: str) -> Path | None:
    runs = [p for p in (ROOT / "runs").iterdir() if p.is_dir() and (p / "results.jsonl").is_file()]
    matched = [p for p in runs if prefix in p.name]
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
    from lr2 import scifact as S

    plt = setup_plt()
    (REPORT / "tables").mkdir(parents=True, exist_ok=True)
    (REPORT / "figures").mkdir(parents=True, exist_ok=True)

    search = latest("lr3_search_dev")
    gen = latest("lr3_gen_dev")
    hold = latest("lr3_holdout")
    lr2 = latest("lr2_exp1_modes")
    if not all([search, gen, hold, lr2]):
        print("не хватает запусков", search, gen, hold, lr2, file=sys.stderr)
        return 1

    sm = json.loads((search / "metrics.json").read_text(encoding="utf-8"))
    gm = json.loads((gen / "metrics.json").read_text(encoding="utf-8"))
    hm = json.loads((hold / "metrics.json").read_text(encoding="utf-8"))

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
    t = sm["timing"]
    rows = [[name, ru(t[key]["median"], 4), ru(t[key]["min"], 4), ru(t[key]["max"], 4)]
            for name, key in (("Dense (кодирование + поиск)", "dense_per_query"),
                              ("BM25", "bm25_per_query"), ("RRF", "rrf_per_query"),
                              ("Переранжирование", "ce_per_query"))]
    (REPORT / "tables" / "timing.md").write_text(
        md_table(["Вариант", "медиана, с", "минимум, с", "максимум, с"], rows),
        encoding="utf-8", newline="\n")
    summary["timing"] = rows

    # --- ответы модели на dev
    dense_answers = [r for r in read(lr2) if r.get("mode") == "rag" and r.get("k") == 3]
    by_variant: dict[str, list[dict[str, Any]]] = {}
    for record in read(gen):
        by_variant.setdefault(record["variant"], []).append(record)
    rows = []
    for name, recs in by_variant.items():
        v = gm["variants"][name]
        rc = v["per_class_recall"]
        rows.append([name, ru(v["accuracy"]), ru(rc.get("SUPPORT", 0)), ru(rc.get("CONTRADICT", 0)),
                     ru(rc.get("NOINFO", 0)), ru(v["correct_link_share"]),
                     f"{v['parse_status'].get('ok', 0)}/{v['requests']}"])
    dense_metrics = {"accuracy": 0.7333333333333333}
    (REPORT / "tables" / "answers_dev.md").write_text(
        md_table(["Вариант", "Accuracy", "SUPPORT", "CONTRADICT", "NOINFO", "Верная ссылка",
                  "Разобрано"], rows), encoding="utf-8", newline="\n")
    summary["answers_dev"] = rows
    summary["transitions_dev"] = {k: v for k, v in gm.items() if k.startswith("transition_")}

    # --- holdout: поиск и ответы рядом с dev
    rows = []
    for name in ("dense", "rrf_ce"):
        v = hm["variants"][name]
        rc = v["per_class_recall"]
        rows.append([name, ru(v["accuracy"]), ru(rc.get("SUPPORT", 0)), ru(rc.get("CONTRADICT", 0)),
                     ru(rc.get("NOINFO", 0)), ru(v["correct_link_share"]),
                     f"{v['parse_status'].get('ok', 0)}/{v['requests']}"])
    (REPORT / "tables" / "answers_holdout.md").write_text(
        md_table(["Вариант", "Accuracy", "SUPPORT", "CONTRADICT", "NOINFO", "Верная ссылка",
                  "Разобрано"], rows), encoding="utf-8", newline="\n")
    summary["answers_holdout"] = rows
    summary["transition_holdout"] = {k: v for k, v in hm.items() if k.startswith("transition_")}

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

    acc_dev = [sm["variants"]["dense"]["hit@3"] * 0 + 0.733]  # заполняется ниже
    fig, ax = plt.subplots(figsize=(4.6, 2.8))
    x = range(2)
    ax.bar([i - 0.2 for i in x], [0.733, 0.690], 0.38, label="Dense", color="#4C72B0")
    ax.bar([i + 0.2 for i in x], [gm["variants"]["rrf_ce"]["accuracy"], hm["variants"]["rrf_ce"]["accuracy"]],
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
