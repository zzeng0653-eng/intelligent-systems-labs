#!/usr/bin/env python
"""Собирает report.md из результатов, посчитанных analyze.py.

Числа здесь не набираются вручную: все значения берутся из report/summary.json,
таблицы — из report/tables/*.md. Повторный запуск пересобирает отчёт целиком:
    python analyze.py && python report.py
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPORT = ROOT / "report"
TABLES = REPORT / "tables"


def table(name: str) -> str:
    path = TABLES / name
    return path.read_text(encoding="utf-8").rstrip() + "\n"


def pct(value: float) -> str:
    return f"{value * 100:.2f}"


def signed_pp(value: float) -> str:
    return f"{value * 100:+.2f}"


def _setup():
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))


def example_records(summary: dict) -> dict[str, str]:
    """Конкретные записи, по которым видно, откуда берутся различия."""
    from lr0 import runio

    out: dict[str, str] = {}

    overlap = summary["exp1"]["overlap"]
    if overlap:
        run_a = ROOT / "runs" / overlap["run_a"]
        run_b = ROOT / "runs" / overlap["run_b"]
        pa = {r["index"]: r for r in runio.read_predictions(run_a) if r["split"] == "val"}
        pb = {r["index"]: r for r in runio.read_predictions(run_b) if r["split"] == "val"}
        pick = next((i for i in sorted(pa) if pa[i]["y_pred"] == pa[i]["y_true"]
                     and pb[i]["y_pred"] != pb[i]["y_true"]), None)
        if pick is not None:
            out["exp1_example"] = (
                f"Изображение val №{pick} (истинная цифра {pa[pick]['y_true']}): "
                f"seed {overlap['seed_a']} ответил {pa[pick]['y_pred']} — верно, "
                f"seed {overlap['seed_b']} ответил {pb[pick]['y_pred']} — ошибка. "
                f"Всего таких изображений {overlap['only_a']}, а обратных — {overlap['only_b']}."
            )

    rows = summary["exp3"]["rows"]
    worst = min(rows, key=lambda r: r["d_test"])
    best = max(rows, key=lambda r: r["fixed"])
    for label, row in (("fixed", best), ("broken", worst)):
        base_dir = ROOT / "runs" / row["base_run"]
        best_dir = ROOT / "runs" / row["best_run"]
        pb = {r["index"]: r for r in runio.read_predictions(base_dir) if r["split"] == "test"}
        ps = {r["index"]: r for r in runio.read_predictions(best_dir) if r["split"] == "test"}
        if label == "fixed":
            pick = next((i for i in sorted(pb) if pb[i]["y_pred"] != pb[i]["y_true"]
                         and ps[i]["y_pred"] == ps[i]["y_true"]), None)
        else:
            pick = next((i for i in sorted(pb) if pb[i]["y_pred"] == pb[i]["y_true"]
                         and ps[i]["y_pred"] != ps[i]["y_true"]), None)
        if pick is None:
            continue
        if label == "fixed":
            out["fixed_example"] = (
                f"seed {row['seed']}, изображение test №{pick} (истинная цифра "
                f"{pb[pick]['y_true']}): базовая конфигурация ответила {pb[pick]['y_pred']} — ошибка, "
                f"лучшая ответила {ps[pick]['y_pred']} — верно."
            )
        else:
            out["broken_example"] = (
                f"seed {row['seed']}, изображение test №{pick} (истинная цифра "
                f"{pb[pick]['y_true']}): базовая ответила {pb[pick]['y_pred']} — верно, "
                f"лучшая ответила {ps[pick]['y_pred']} — ошибка. На этом seed лучшая "
                f"конфигурация исправила {row['fixed']} изображений и испортила {row['broken']}, "
                f"поэтому Δ = {signed_pp(row['d_test'])} п.п."
            )
    return out


def main() -> int:
    _setup()
    summary = json.loads((REPORT / "summary.json").read_text(encoding="utf-8"))
    examples = example_records(summary)
    # те же примеры нужны сборщику DOCX
    (REPORT / "examples.json").write_text(
        json.dumps(list(examples.values()), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8", newline="\n")

    e1, e2, e3 = summary["exp1"], summary["exp2"], summary["exp3"]
    verdict = summary["verdict"]

    from lr0 import runio

    commits = sorted({run["meta"].get("commit") or "—" for run in runio.load_runs("runs")
                      if run["meta"].get("series") in ("base_repeat", "base_seeds", "final")})
    final_commits = sorted({run["meta"].get("commit") or "—" for run in runio.load_runs("runs")
                            if run["meta"].get("series") == "final"})

    base_test_mean = e3["base_test_mean"]
    best_test_mean = e3["best_test_mean"]
    base_val_mean = e3["base_val_mean"]
    best_val_mean = e3["best_val_mean"]

    numbers = {
        "n_runs": str(summary["runs_total"]),
        "commits": ", ".join(f"`{c[:10]}`" for c in commits),
        "final_commits": ", ".join(f"`{c[:10]}`" for c in final_commits),
        # эксперимент 1
        "e1_min": pct(e1["summary"]["min"]),
        "e1_median": pct(e1["summary"]["median"]),
        "e1_max": pct(e1["summary"]["max"]),
        "e1_range": f"{e1['summary']['range_pp']:.2f}",
        "e1_std": f"{e1['summary']['std_pp']:.2f}",
        "e1_repeat_val": pct(e1["repeat"]["val_acc"]),
        "e1_repeat_a": e1["repeat"]["run_ids"][0] if e1["repeat"]["run_ids"] else "—",
        "e1_repeat_b": e1["repeat"]["run_ids"][1] if len(e1["repeat"]["run_ids"]) > 1 else "—",
        "e1_overlap_a": str(e1["overlap"]["only_a"]) if e1["overlap"] else "—",
        "e1_overlap_b": str(e1["overlap"]["only_b"]) if e1["overlap"] else "—",
        "e1_both_wrong": str(e1["overlap"]["both_wrong"]) if e1["overlap"] else "—",
        "e1_seed_a": str(e1["overlap"]["seed_a"]) if e1["overlap"] else "—",
        "e1_seed_b": str(e1["overlap"]["seed_b"]) if e1["overlap"] else "—",
        # эксперимент 2
        "e2_n": str(e2["n_trials"]),
        "e2_complete": str(e2["states"].get("COMPLETE", 0)),
        "e2_pruned": str(e2["states"].get("PRUNED", 0)),
        "e2_fail": str(e2["states"].get("FAIL", 0)),
        "e2_epochs_full": str(e2["total_epochs"]),
        "e2_epochs_done": str(e2["executed_epochs"]),
        "e2_epochs_saved": str(e2["saved_epochs"]),
        "e2_saved_share": f"{e2['saved_share'] * 100:.1f}",
        "e2_saved_seconds": f"{e2['saved_seconds']:.1f}",
        "e2_best_trial": str(e2["best_trial"]["number"]),
        "e2_best_val": pct(e2["best_trial"]["value"]),
        "e2_top_importance": max(e2["param_importance"], key=e2["param_importance"].get)
        if e2["param_importance"] else "—",
        "e2_top_importance_value": f"{max(e2['param_importance'].values()):.2f}"
        if e2["param_importance"] else "—",
        # эксперимент 3
        "e3_median_val": signed_pp(e3["delta_val"]["median"]),
        "e3_min_val": signed_pp(e3["delta_val"]["min"]),
        "e3_max_val": signed_pp(e3["delta_val"]["max"]),
        "e3_mean_val": signed_pp(e3["delta_val"]["mean"]),
        "e3_median_test": signed_pp(e3["delta_test"]["median"]),
        "e3_min_test": signed_pp(e3["delta_test"]["min"]),
        "e3_max_test": signed_pp(e3["delta_test"]["max"]),
        "e3_mean_test": signed_pp(e3["delta_test"]["mean"]),
        "e3_fixed": str(e3["fixed"]),
        "e3_broken": str(e3["broken"]),
        "e3_net": f"{e3['net']:+d}",
        "e3_base_val_mean": pct(base_val_mean),
        "e3_best_val_mean": pct(best_val_mean),
        "e3_base_test_mean": pct(base_test_mean),
        "e3_best_test_mean": pct(best_test_mean),
        "e3_val_gap_base": f"{(base_val_mean - base_test_mean) * 100:.2f}",
        "e3_val_gap_best": f"{(best_val_mean - best_test_mean) * 100:.2f}",
        "e3_seeds": ", ".join(str(r["seed"]) for r in e3["rows"]),
        "spread_pp": f"{verdict['spread_pp']:.2f}",
        "n_positive": str(verdict["n_positive"]),
        "n_seeds": str(verdict["n_seeds"]),
        "exp1_example": examples.get("exp1_example", "—"),
        "fixed_example": examples.get("fixed_example", "—"),
        "broken_example": examples.get("broken_example", "—"),
        "tables_exp1": table("exp1_runs.md") + "\n" + table("exp1_summary.md")
        + "\nСводка по серии `base_seeds`, знаменатель — 360 изображений val.\n",
        "table_overlap": table("exp1_overlap.md"),
        "tables_exp2": table("exp2_states.md") + "\n" + table("exp2_epochs.md"),
        "tables_exp3": table("exp3_runs.md") + "\n" + table("exp3_delta.md"),
        "fig_exp1": e1["figure"],
        "fig_exp2": e2["figures"]["search"],
        "fig_exp3": e3["figure"],
    }

    template = (REPORT / "report_template.md").read_text(encoding="utf-8")
    text = template
    for key, value in numbers.items():
        text = text.replace("{{" + key + "}}", str(value))
    leftover = [ln for ln in text.splitlines() if "{{" in ln]
    if leftover:
        print("не подставлены поля: " + "; ".join(leftover[:5]), file=sys.stderr)
        return 1

    (ROOT / "report.md").write_text(text, encoding="utf-8", newline="\n")
    print(f"report.md собран: {len(text)} символов, {len(text.splitlines())} строк")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
