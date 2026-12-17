#!/usr/bin/env python
"""Таблицы и рисунки ЛР2: поиск, режимы, разбор ошибок по этапам.

    python analyze_lr2.py

Читает сохранённые запуски (results.jsonl + metrics.json), модели не вызывает.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
REPORT = ROOT / "report_lr2"


def read_records(run_dir: Path) -> list[dict[str, Any]]:
    path = run_dir / "results.jsonl"
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def latest(series_prefix: str) -> Path | None:
    runs = [p for p in (ROOT / "runs").iterdir() if p.is_dir() and (p / "metadata.json").is_file()]
    runs.sort(key=lambda p: p.stat().st_mtime)
    for path in reversed(runs):
        meta = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
        if str(meta.get("series", "")).startswith(series_prefix) and (path / "results.jsonl").is_file():
            return path
    return None


def md_table(headers: list[str], rows: list[list[Any]]) -> str:
    head = "| " + " | ".join(headers) + " |"
    sep = "|" + "|".join("---" for _ in headers) + "|"
    body = ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join([head, sep, *body]) + "\n"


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
    from lr2.context import build_context

    plt = setup_plt()
    (REPORT / "tables").mkdir(parents=True, exist_ok=True)
    (REPORT / "figures").mkdir(parents=True, exist_ok=True)

    corpus = S.load_corpus(ROOT / "data/scifact/data/corpus.jsonl")
    claims = S.load_claims(ROOT / "data/scifact/data/claims_dev.jsonl")
    claim_map = {c["id"]: c for c in claims}
    dev_ids, _ = S.split_dev(claims)

    exp1_modes = latest("lr2_exp1_modes")      # полные записи: found, passed, raw
    exp1_metrics = latest("lr2_exp1_reanalysis") or exp1_modes  # пересчитанные метрики
    exp1 = exp1_modes
    exp2 = latest("lr2_exp2_k")
    if exp1_modes is None or exp1_metrics is None:
        print("нет запуска experiment 1", file=sys.stderr)
        return 1

    metrics1 = json.loads((exp1_metrics / "metrics.json").read_text(encoding="utf-8"))
    summary: dict[str, Any] = {"exp1_run": exp1_modes.name, "exp1_metrics": exp1_metrics.name,
                              "exp2_run": exp2.name if exp2 else None}

    # --- таблица режимов: LLM-only и oracle из серии 1, k=1..5 из обеих серий.
    # Для k=1 и k=5 берём пересчёт reanalyze_lr2.py (одинаковые правила и
    # знаменатели), если он уже есть; иначе — метрики исходной серии.
    modes: dict[str, Any] = dict(metrics1["modes"])
    exp2_metrics_run = latest("lr2_exp2_reanalysis") or exp2
    if exp2_metrics_run is not None:
        metrics2 = json.loads((exp2_metrics_run / "metrics.json").read_text(encoding="utf-8"))
        modes.update(metrics2.get("modes", {}))
    if exp2_metrics_run is not None:
        summary["exp2_metrics"] = exp2_metrics_run.name
    order = ["llm_only_kNone", "rag_k1", "rag_k3", "rag_k5", "oracle_kNone"]
    modes = {name: modes[name] for name in order if name in modes}

    rows = []
    for name, data in modes.items():
        recall = data["per_class_recall"]
        if name == "llm_only_kNone":
            link_cell = "—"  # в LLM-only ссылки не требуются (п. 2.5)
        elif data.get("correct_link_share") is not None:
            link_cell = f"{data['correct_link_share']:.3f}"
        else:
            link_cell = "—"
        rows.append([name.replace("_kNone", "").replace("rag_k", "RAG k="),
                     f"{data['accuracy']:.3f}",
                     f"{recall.get('SUPPORT', 0):.3f}",
                     f"{recall.get('CONTRADICT', 0):.3f}",
                     f"{recall.get('NOINFO', 0):.3f}" if recall.get("NOINFO") is not None else "—",
                     link_cell,
                     f"{data['parse_status'].get('ok', 0)}/{data['requests']}"])
    summary["modes_all"] = modes
    (REPORT / "tables" / "modes.md").write_text(
        md_table(["Режим", "Accuracy", "SUPPORT", "CONTRADICT", "NOINFO", "Верная ссылка", "Разобрано"], rows),
        encoding="utf-8", newline="\n")
    summary["modes"] = rows

    tr = metrics1.get("transition_llm_only_to_rag3")
    if tr:
        (REPORT / "tables" / "transition.md").write_text(
            f"LLM-only → RAG k=3: исправлено {tr['fixed']}, испорчено {tr['broken']}, без изменений {tr['same']}.\n",
            encoding="utf-8", newline="\n")

    # --- поиск и передача по k (эти метрики лежат в запусках поиска и серии 1)
    retrieval, passed_share = None, {}
    for path in sorted((ROOT / "runs").iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
        metrics_path = path / "metrics.json"
        if not metrics_path.is_file():
            continue
        data = json.loads(metrics_path.read_text(encoding="utf-8"))
        # нужен запуск, где есть и метрики поиска, и доля переданного обоснования;
        # у индекса есть только retrieval, поэтому он не подходит
        if retrieval is None and "retrieval" in data and data.get("passed_share"):
            retrieval = data["retrieval"]
            passed_share = data["passed_share"]
            summary["retrieval_source"] = path.name
        if retrieval and passed_share:
            break
    if retrieval is None:
        print("не найдены метрики поиска", file=sys.stderr)
        return 1
    rows = []
    for k in (1, 3, 5):
        rows.append([k, f"{retrieval[f'hit@{k}']:.3f}", f"{retrieval[f'recall@{k}']:.3f}",
                     f"{retrieval[f'mrr@{k}']:.3f}",
                     f"{passed_share.get(str(k), 0):.3f}"])
    (REPORT / "tables" / "retrieval.md").write_text(
        md_table(["k", "Hit@k", "Recall@k", "MRR@k", "Обоснование передано"], rows),
        encoding="utf-8", newline="\n")
    summary["retrieval"] = rows

    # --- разбор ошибок по этапам (на Q+ для RAG k=3 и k=1/5)
    def stage_breakdown(run_dir: Path, k: int) -> dict[str, int]:
        counts = {"верно": 0, "документ не найден": 0, "обоснование не поместилось": 0,
                  "модель ошиблась": 0, "не разобрано": 0}
        for record in read_records(run_dir):
            if record.get("mode") != "rag" or record.get("k") != k:
                continue
            claim = claim_map[record["claim_id"]]
            if S.claim_label(claim) not in ("SUPPORT", "CONTRADICT"):
                continue
            found = [d["doc_id"] for d in record.get("found", [])][:k]
            passed = {d["doc_id"]: d["sentences"] for d in record.get("passed", [])}
            if not (set(found) & S.relevant_docs(claim)):
                counts["документ не найден"] += 1
            elif not E.evidence_passed(claim, passed):
                counts["обоснование не поместилось"] += 1
            elif record.get("answer") is None:
                counts["не разобрано"] += 1
            elif E.correct_link(claim, record["answer"]) or record["answer"].get("label") == S.claim_label(claim):
                counts["верно"] += 1
            else:
                counts["модель ошиблась"] += 1
        return counts

    stages = {}
    rows = []
    sources = [(3, exp1)]
    if exp2:
        sources = [(1, exp2), (3, exp1), (5, exp2)]
    for k, run_dir in sources:
        counts = stage_breakdown(run_dir, k)
        stages[f"k={k}"] = counts
        total = sum(counts.values())
        rows.append([k, counts["верно"], counts["документ не найден"],
                     counts["обоснование не поместилось"], counts["модель ошиблась"],
                     counts["не разобрано"], total])
    (REPORT / "tables" / "stages.md").write_text(
        md_table(["k", "Верно", "Документ не найден", "Обоснование не поместилось",
                  "Модель ошиблась", "Не разобрано", "Всего Q+"], rows),
        encoding="utf-8", newline="\n")
    summary["stages"] = stages

    # --- рисунки
    names = [r[0] for r in summary["modes"]]
    accs = [float(r[1]) for r in summary["modes"]]
    fig, ax = plt.subplots(figsize=(5.0, 2.8))
    bars = ax.bar(names, accs, color=["#C44E52", "#4C72B0", "#55A868"])
    for bar, value in zip(bars, accs):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 0.01, f"{value:.3f}", ha="center", fontsize=8)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Accuracy")
    ax.set_title("Точность по режимам (dev, 90 утверждений)")
    fig.savefig(REPORT / "figures" / "modes_accuracy.png", bbox_inches="tight")
    plt.close(fig)

    if len(stages) >= 2:
        ks = sorted(stages, key=lambda s: int(s.split("=")[1]))
        fig, ax = plt.subplots(figsize=(5.2, 3.0))
        bottom = [0] * len(ks)
        colors = {"верно": "#55A868", "модель ошиблась": "#C44E52",
                  "документ не найден": "#8172B3", "обоснование не поместилось": "#CCB974",
                  "не разобрано": "#999999"}
        for key in ["верно", "модель ошиблась", "документ не найден", "обоснование не поместилось", "не разобрано"]:
            values = [stages[s][key] for s in ks]
            ax.bar(ks, values, bottom=bottom, label=key, color=colors[key])
            bottom = [b + v for b, v in zip(bottom, values)]
        ax.set_ylabel("утверждений Q+ (60)")
        ax.set_title("Где теряется информация: RAG при разных k")
        ax.set_ylim(0, 66)
        ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.10), ncol=3, frameon=False)
        fig.savefig(REPORT / "figures" / "stages.png", bbox_inches="tight")
        plt.close(fig)

    (REPORT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                                         encoding="utf-8", newline="\n")
    (REPORT / "tables" / "stages.md").read_text(encoding="utf-8")
    print("режимы:")
    print((REPORT / "tables" / "modes.md").read_text(encoding="utf-8"))
    print("этапы:")
    print((REPORT / "tables" / "stages.md").read_text(encoding="utf-8"))
    print("таблицы:", REPORT / "tables")
    print("рисунки:", REPORT / "figures")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
