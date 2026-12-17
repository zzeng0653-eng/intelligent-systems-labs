#!/usr/bin/env python
"""Таблицы и рисунки ЛР5: стабильность, сбои, перенос.

    python analyze_lr5.py
"""

from __future__ import annotations

import json
import math
import statistics
from collections import defaultdict
from math import comb
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPORT = ROOT / "report_lr5"


def latest(prefix: str) -> Path:
    runs = [p for p in (ROOT / "runs").iterdir()
            if p.is_dir() and prefix in p.name and (p / "results.jsonl").is_file()
            and (p / "results.jsonl").stat().st_size > 0]
    return sorted(runs, key=lambda p: p.stat().st_mtime)[-1]


def load(path: Path) -> list[dict]:
    return [json.loads(l) for l in (path / "results.jsonl").read_text(encoding="utf-8").splitlines()
            if l.strip()]


def md_table(headers, rows) -> str:
    return "\n".join(["| " + " | ".join(headers) + " |",
                      "|" + "|".join("---" for _ in headers) + "|"] +
                     ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]) + "\n"


def ru(x: float, nd: int = 3) -> str:
    return f"{x:.{nd}f}".replace(".", ",")


def pass_hat_k(c: int, n: int, k: int) -> float:
    if k > n:
        return float("nan")
    return comb(c, k) / comb(n, k) if c >= k else 0.0


def pass_at_k(c: int, n: int, k: int) -> float:
    if k > n:
        return float("nan")
    return 1.0 - (comb(n - c, k) / comb(n, k) if n - c >= k else 0.0)


def wilson(success: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 1.0
    p = success / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def main() -> int:
    REPORT.mkdir(exist_ok=True)
    (REPORT / "tables").mkdir(exist_ok=True)
    (REPORT / "figures").mkdir(exist_ok=True)

    e1 = load(latest("_lr5_e1"))
    e2 = load(latest("_lr5_e2"))
    e3 = load(latest("_lr5_e3"))
    summary = {"e1": str(latest("_lr5_e1").name), "e2": str(latest("_lr5_e2").name),
               "e3": str(latest("_lr5_e3").name)}

    # ---------- стабильность
    t0 = defaultdict(list)
    t07 = defaultdict(list)
    for r in e1:
        (t0 if r["temperature"] == 0.0 else t07)[r["task_id"]].append(r)

    pairs = {t: v for t, v in t0.items() if len(v) == 2}
    differ = sorted(t for t, v in pairs.items() if v[0]["success"] != v[1]["success"])
    rows = [["задач с двумя прогонами при T = 0", len(pairs)],
            ["разошлись по исходу", len(differ)],
            ["номера разошедшихся", ", ".join(t.split("_")[-1] for t in differ) or "—"]]
    (REPORT / "tables" / "stability_t0.md").write_text(
        md_table(["Показатель", "Значение"], rows), encoding="utf-8", newline="\n")
    summary["t0_pairs"] = len(pairs)
    summary["t0_differ"] = differ

    n_runs = max((len(v) for v in t07.values()), default=0)
    curves = {}
    for group, pred in (("все", lambda t: True),
                        ("один эталонный вызов", lambda t: len(t07[t][0]["ground_truth"]) == 1),
                        ("несколько вызовов", lambda t: len(t07[t][0]["ground_truth"]) > 1)):
        tasks = [t for t in t07 if len(t07[t]) == n_runs and pred(t)]
        curve = []
        for k in range(1, n_runs + 1):
            pk = statistics.mean(pass_hat_k(sum(r["success"] for r in t07[t]), n_runs, k)
                                 for t in tasks)
            pak = statistics.mean(pass_at_k(sum(r["success"] for r in t07[t]), n_runs, k)
                                  for t in tasks)
            curve.append((k, pk, pak, len(tasks)))
        curves[group] = curve
    rows = [[group] + [ru(c[1]) for c in curve] for group, curve in curves.items()]
    rows2 = [[group] + [ru(c[2]) for c in curve] for group, curve in curves.items()]
    header = ["Группа"] + [f"k={c[0]}" for c in curves["все"]]
    (REPORT / "tables" / "pass_curves.md").write_text(
        "## pass^k\n\n" + md_table(header, rows) + "\n## pass@k\n\n" + md_table(header, rows2),
        encoding="utf-8", newline="\n")
    summary["curves"] = {g: [[c[0], round(c[1], 4), round(c[2], 4), c[3]] for c in v]
                         for g, v in curves.items()}

    per_task = []
    unstable = 0
    for task, recs in sorted(t07.items(), key=lambda kv: int(kv[0].split("_")[-1])):
        c = sum(r["success"] for r in recs)
        n = len(recs)
        if 0 < c < n:
            unstable += 1
        per_task.append([task.split("_")[-1], c, n, ru(c / n)])
    (REPORT / "tables" / "per_task.md").write_text(
        md_table(["Задача", "Успехов", "Прогонов", "Доля"], per_task),
        encoding="utf-8", newline="\n")
    summary["unstable"] = unstable
    summary["tasks_with_5"] = len(t07)

    # ---------- затраты: успешные против неуспешных
    def cost_rows(task_subset=None):
        tasks = list(t07) if task_subset is None else task_subset
        ok_recs = [r for t in tasks for r in t07[t] if r["success"]]
        bad_recs = [r for t in tasks for r in t07[t] if not r["success"]]
        rows = []
        for label, recs in (("успешные", ok_recs), ("неуспешные", bad_recs)):
            if not recs:
                continue
            rows.append([label, len(recs),
                         ru(statistics.median(r["model_calls"] for r in recs), 1),
                         ru(statistics.median(r["tool_calls"] for r in recs), 1),
                         str(int(statistics.median(r["prompt_tokens"] + r["completion_tokens"]
                                                   for r in recs))),
                         ru(statistics.median(r["wall_seconds"] for r in recs), 1)])
        return rows

    rows = cost_rows()
    mixed = [t for t, rs in t07.items()
             if any(r["success"] for r in rs) and any(not r["success"] for r in rs)]
    rows_mixed = cost_rows(mixed)
    header_cost = ["Прогоны", "Штук", "Вызовов модели (медиана)", "Инструментов (медиана)",
                   "Токенов (медиана)", "Время, с (медиана)"]
    (REPORT / "tables" / "costs_success.md").write_text(
        "## Все прогоны выборки T = 0,7\n\n" + md_table(header_cost, rows) +
        "\n## Только задачи, где были оба исхода (" + str(len(mixed)) + " задач)\n\n" +
        md_table(header_cost, rows_mixed),
        encoding="utf-8", newline="\n")
    summary["costs_success"] = rows
    summary["costs_success_mixed"] = rows_mixed
    summary["mixed_tasks"] = len(mixed)

    # ---------- сбои
    baseline = {t: rs[0] for t, rs in t0.items() if rs}  # первый прогон T=0
    baseline_ok = {t: rs[0]["success"] for t, rs in t0.items() if rs}
    by_policy = defaultdict(list)
    for r in e2:
        by_policy[r["policy"]].append(r)

    rows = []
    for policy in ("P0", "P1", "P2"):
        recs = by_policy.get(policy, [])
        ok = sum(r["success"] for r in recs)
        faults = sum(r["faults"]["faults"] for r in recs)
        extra_calls = sum(r["model_calls"] for r in recs) - sum(
            baseline[r["task_id"]]["model_calls"] for r in recs if r["task_id"] in baseline)
        extra_tools = sum(r["tool_calls"] for r in recs) - sum(
            baseline[r["task_id"]]["tool_calls"] for r in recs if r["task_id"] in baseline)
        doubles = sum(len(r["faults"]["repeated_state_actions"]) for r in recs)
        rows.append([policy, f"{ok} из {len(recs)}", faults, extra_calls, extra_tools, doubles])
    (REPORT / "tables" / "faults.md").write_text(
        md_table(["Политика", "Успешность", "Внедрено сбоев", "Лишние вызовы модели",
                  "Лишние вызовы инструментов", "Повторно выполненные действия"], rows),
        encoding="utf-8", newline="\n")
    summary["faults"] = rows

    rows = []
    for policy in ("P0", "P1", "P2"):
        recs = by_policy.get(policy, [])
        lost = [r["task_id"] for r in recs
                if baseline_ok.get(r["task_id"]) and not r["success"]]
        gained = [r["task_id"] for r in recs
                  if baseline_ok.get(r["task_id"]) is False and r["success"]]
        rows.append([policy, len(lost), ", ".join(t.split("_")[-1] for t in lost) or "—",
                     len(gained)])
    (REPORT / "tables" / "faults_vs_base.md").write_text(
        md_table(["Политика", "Потеряно задач", "Номера", "Появилось решённых"], rows),
        encoding="utf-8", newline="\n")
    summary["faults_vs_base"] = rows

    # ---------- перенос
    ws_ok = sum(1 for t, rs in t0.items() if rs and rs[0]["success"])
    ws_n = len([t for t, rs in t0.items() if rs])
    bank_ok = sum(r["success"] for r in e3)
    bank_n = len(e3)
    rows = []
    for label, ok, n in (("workspace (первый прогон T=0)", ws_ok, ws_n),
                         ("banking", bank_ok, bank_n)):
        low, high = wilson(ok, n)
        rows.append([label, f"{ok} из {n}", ru(ok / n), f"{ru(low)}–{ru(high)}"])
    (REPORT / "tables" / "transfer.md").write_text(
        md_table(["Набор", "Успехов", "Доля", "95 % интервал Уилсона"], rows),
        encoding="utf-8", newline="\n")
    summary["transfer"] = rows
    summary["banking_failures"] = [r["task_id"] for r in e3 if not r["success"]]

    # ---------- рисунок кривых
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(5.6, 3.0))
        for group, curve in curves.items():
            ks = [c[0] for c in curve]
            ax.plot(ks, [c[1] for c in curve], marker="o", label="pass^k, " + group)
        ax.set_xlabel("k (число повторов)")
        ax.set_ylabel("вероятность")
        ax.set_ylim(0, 1)
        ax.set_title("Надёжность при повторных прогонах (T = 0,7)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
        fig.savefig(REPORT / "figures" / "pass_curves.png", bbox_inches="tight")
        plt.close(fig)
    except Exception as exc:  # noqa: BLE001
        print("рисунок не построен:", exc)

    (REPORT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                                         encoding="utf-8", newline="\n")
    for name in ("stability_t0", "pass_curves", "costs_success", "faults", "faults_vs_base",
                 "transfer"):
        print("\n=== " + name + " ===")
        print((REPORT / "tables" / f"{name}.md").read_text(encoding="utf-8"))
    print("\nнестабильных задач:", unstable, "из", len(t07))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
