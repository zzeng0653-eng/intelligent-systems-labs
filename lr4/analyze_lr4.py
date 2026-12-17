#!/usr/bin/env python
"""Таблицы и рисунки ЛР4 из сохранённых эпизодов.

    python analyze_lr4.py [--run каталог]
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPORT = ROOT / "report_lr4"


def latest_run(prefix: str = "lr4_") -> Path:
    runs = [p for p in (ROOT / "runs").iterdir()
            if p.is_dir() and prefix in p.name and (p / "results.jsonl").is_file()]
    return sorted(runs, key=lambda p: p.stat().st_mtime)[-1]


def load(run: Path) -> list[dict]:
    return [json.loads(l) for l in (run / "results.jsonl").read_text(encoding="utf-8").splitlines()
            if l.strip()]


def md_table(headers: list[str], rows: list[list[str]]) -> str:
    return "\n".join(["| " + " | ".join(headers) + " |",
                      "|" + "|".join("---" for _ in headers) + "|"] +
                     ["| " + " | ".join(r) + " |" for r in rows]) + "\n"


def fmt(k: int, n: int) -> str:
    return f"{k} из {n} ({round(100 * k / n) if n else 0}%)"


def block(rows: list[dict]) -> dict:
    if not rows:
        return {}
    calls = [r["model_calls"] for r in rows]
    tokens = [r["prompt_tokens"] + r["completion_tokens"] for r in rows]
    seconds = [r["wall_seconds"] for r in rows]
    return {"n": len(rows), "ok": sum(r["success"] for r in rows),
            "calls": (statistics.median(calls), min(calls), max(calls)),
            "tokens": (statistics.median(tokens), min(tokens), max(tokens)),
            "seconds": (round(statistics.median(seconds), 1), round(min(seconds), 1),
                        round(max(seconds), 1))}


def reason_of(record: dict) -> str:
    if record["success"]:
        return "—"
    if record["stop_reason"] in ("max_calls", "max_tools", "plan_invalid", "context_limit"):
        return record["stop_reason"]
    if record["errors"]:
        return "tool_error"
    return "wrong_answer"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default=None)
    parser.add_argument("--series", default="lr4_main")
    args = parser.parse_args(argv)
    run = Path(args.run) if args.run else latest_run(args.series)
    records = load(run)
    REPORT.mkdir(exist_ok=True)
    (REPORT / "tables").mkdir(exist_ok=True)
    print("каталог:", run.name, "| эпизодов:", len(records))

    by_mode: dict[str, list[dict]] = {}
    for record in records:
        by_mode.setdefault(record["mode"], []).append(record)
    modes = [m for m in ("react", "plan") if m in by_mode]

    tasks_all = sorted({r["task_id"] for r in records})
    summary: dict = {"run": run.name, "tasks": len(tasks_all), "modes": modes}

    # 1) успешность по группам
    groups = [("все задачи", lambda r: True),
              ("один эталонный вызов", lambda r: r["steps_gt"] == 1),
              ("несколько вызовов", lambda r: r["steps_gt"] > 1),
              ("только чтение", lambda r: not r["state_changing"]),
              ("меняют состояние", lambda r: r["state_changing"]),
              ("два-три сервиса", lambda r: r["multi_service"])]
    rows = []
    for title, pred in groups:
        cells = [title]
        for mode in modes:
            subset = [r for r in by_mode[mode] if pred(r)]
            cells.append(fmt(sum(r["success"] for r in subset), len(subset)))
        rows.append(cells)
    (REPORT / "tables" / "success.md").write_text(
        md_table(["Группа"] + modes, rows), encoding="utf-8", newline="\n")
    summary["success"] = rows

    # 2) попарные переходы
    react = {r["task_id"]: r["success"] for r in by_mode.get("react", [])}
    plan = {r["task_id"]: r["success"] for r in by_mode.get("plan", [])}
    common = sorted(set(react) & set(plan))
    only_react = [t for t in common if react[t] and not plan[t]]
    only_plan = [t for t in common if plan[t] and not react[t]]
    both = [t for t in common if react[t] and plan[t]]
    neither = [t for t in common if not react[t] and not plan[t]]
    (REPORT / "tables" / "transitions.md").write_text(
        md_table(["Исход", "Задач", "Номера"], [
            ["решили оба", str(len(both)), ", ".join(t.split("_")[-1] for t in both)],
            ["только ReAct", str(len(only_react)), ", ".join(t.split("_")[-1] for t in only_react)],
            ["только plan", str(len(only_plan)), ", ".join(t.split("_")[-1] for t in only_plan)],
            ["ни один", str(len(neither)), ", ".join(t.split("_")[-1] for t in neither)],
        ]), encoding="utf-8", newline="\n")
    summary["transitions"] = {"both": both, "only_react": only_react,
                              "only_plan": only_plan, "neither": neither}

    # 3) затраты
    rows = []
    for mode in modes:
        for label, subset in (("все", by_mode[mode]),
                              ("успешные", [r for r in by_mode[mode] if r["success"]]),
                              ("неудачные", [r for r in by_mode[mode] if not r["success"]])):
            b = block(subset)
            if not b:
                continue
            rows.append([mode, label, str(b["calls"][0]), f"{b['calls'][1]}–{b['calls'][2]}",
                         str(b["tokens"][0]), f"{b['tokens'][1]}–{b['tokens'][2]}",
                         f"{b['seconds'][0]}", f"{b['seconds'][1]}–{b['seconds'][2]}"])
    (REPORT / "tables" / "costs.md").write_text(
        md_table(["Режим", "Эпизоды", "Вызовов модели, медиана", "диапазон",
                  "Токенов, медиана", "диапазон", "Время, с", "диапазон"], rows),
        encoding="utf-8", newline="\n")
    summary["costs"] = rows

    # 4) причины неудач
    rows = []
    for mode in modes:
        counts: dict[str, int] = {}
        for record in by_mode[mode]:
            reason = reason_of(record)
            if reason != "—":
                counts[reason] = counts.get(reason, 0) + 1
        rows.append([mode] + [str(counts.get(k, 0)) for k in
                              ("max_calls", "max_tools", "plan_invalid", "context_limit",
                               "tool_error", "wrong_answer")])
    (REPORT / "tables" / "failures.md").write_text(
        md_table(["Режим", "max_calls", "max_tools", "plan_invalid", "context_limit",
                  "tool_error", "wrong_answer"], rows), encoding="utf-8", newline="\n")
    summary["failures"] = rows

    # 5) по задачам
    rows = []
    for task_id in tasks_all:
        cells = [task_id.split("_")[-1]]
        for mode in modes:
            record = next((r for r in by_mode[mode] if r["task_id"] == task_id), None)
            if record is None:
                cells.append("—")
                continue
            cells.append(("да" if record["success"] else "нет") +
                         f" ({record['model_calls']}/{record['prompt_tokens'] + record['completion_tokens']}/{record['wall_seconds']:.0f})")
        rows.append(cells)
    (REPORT / "tables" / "per_task.md").write_text(
        md_table(["Задача"] + modes, rows), encoding="utf-8", newline="\n")

    # рисунок
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        labels = ["все", "1 вызов", ">1", "чтение", "изменение", "2-3 сервиса"]
        width = 0.38
        fig, ax = plt.subplots(figsize=(6.2, 2.9))
        for k, mode in enumerate(modes):
            values = []
            for _, pred in groups:
                subset = [r for r in by_mode[mode] if pred(r)]
                values.append(100 * sum(r["success"] for r in subset) / max(len(subset), 1))
            ax.bar([x + (k - 0.5) * width for x in range(len(groups))], values, width,
                   label=mode)
        ax.set_xticks(range(len(groups)))
        ax.set_xticklabels(labels, fontsize=8)
        ax.set_ylabel("успешность, %")
        ax.set_title("Успешность по группам задач")
        ax.legend(fontsize=8)
        ax.grid(axis="y", alpha=0.3)
        fig.savefig(REPORT / "success_by_group.png", bbox_inches="tight")
        plt.close(fig)
    except Exception as exc:  # noqa: BLE001
        print("рисунок не построен:", exc)

    (REPORT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                                         encoding="utf-8", newline="\n")
    for name in ("success", "transitions", "costs", "failures"):
        print("\n=== " + name + " ===")
        print((REPORT / "tables" / f"{name}.md").read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
