#!/usr/bin/env python
"""Таблицы и рисунки ЛР6: успешность, затраты, нагрузка на контекст, перенос."""

from __future__ import annotations

import json
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPORT = ROOT / "report_lr6"
MULTI_SERVICE = {"13", "15", "18", "19", "23", "25", "33"}


def latest(prefix: str, under: Path | None = None) -> Path:
    base = under or (ROOT / "runs")
    runs = [p for p in base.iterdir() if p.is_dir() and prefix in p.name
            and (p / "results.jsonl").is_file() and (p / "results.jsonl").stat().st_size > 0]
    return sorted(runs, key=lambda p: p.stat().st_mtime)[-1]


def latest_run(suffix: str, under: Path | None = None) -> Path:
    """Последний каталог серии с точным суффиксом (не *_single и не *_v1)."""
    base = under or (ROOT / "runs")
    runs = [p for p in base.iterdir() if p.is_dir() and p.name.endswith(suffix)
            and (p / "results.jsonl").is_file() and (p / "results.jsonl").stat().st_size > 0]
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


def max_ctx(r: dict) -> int:
    if "max_prompt_tokens" in r:
        return int(r["max_prompt_tokens"])
    steps = [s.get("prompt_tokens", 0) for s in r.get("steps", [])]
    return int(max(steps)) if steps else int(r.get("prompt_tokens", 0))


def summary_block(rows: list[dict]) -> dict:
    if not rows:
        return {}
    calls = [r["model_calls"] for r in rows]
    tokens = [r["prompt_tokens"] + r["completion_tokens"] for r in rows]
    secs = [r["wall_seconds"] for r in rows]
    ctx = [max_ctx(r) for r in rows]
    return {"n": len(rows), "ok": sum(r["success"] for r in rows),
            "calls_med": statistics.median(calls), "calls_range": (min(calls), max(calls)),
            "tokens_med": int(statistics.median(tokens) + 0.5),
            "tokens_range": (min(tokens), max(tokens)),
            "secs_med": round(statistics.median(secs), 1),
            "secs_range": (round(min(secs), 1), round(max(secs), 1)),
            "ctx_med": int(statistics.median(ctx) + 0.5), "ctx_max": max(ctx)}


def main() -> int:
    REPORT.mkdir(exist_ok=True)
    (REPORT / "tables").mkdir(exist_ok=True)
    (REPORT / "figures").mkdir(exist_ok=True)

    main_dir = latest_run("_lr6_main")
    multi = load(main_dir)
    lr5_e1 = latest("_lr5_e1", Path(r"D:\9个课设\lr5\runs"))
    single_all = load(lr5_e1)
    single = [r for r in single_all if r["temperature"] == 0.0 and r["run_index"] == 1]
    single = [r for r in single if r["task_id"].startswith("user_task_")]
    print("multi:", len(multi), "| single:", len(single))

    summary = {"main_run": str(main_dir.name),
               "single_run": str(lr5_e1.name)}

    def group(rows, pred):
        return [r for r in rows if pred(r)]

    def is_multi(r):
        return r["task_id"].split("_")[-1] in MULTI_SERVICE

    # 1. успешность по группам
    rows = []
    for label, pred in (("все задачи", lambda r: True),
                        ("два-три сервиса", is_multi),
                        ("один сервис", lambda r: not is_multi(r))):
        m = group(multi, pred)
        s = group(single, pred)
        rows.append([label, f"{sum(x['success'] for x in m)} из {len(m)}",
                     f"{sum(x['success'] for x in s)} из {len(s)}"])
    (REPORT / "tables" / "success_groups.md").write_text(
        md_table(["Группа", "Мультиагентный", "Одиночный (ЛР5)"], rows),
        encoding="utf-8", newline="\n")
    summary["success_groups"] = rows

    # 2. переходы
    m = {r["task_id"]: r["success"] for r in multi}
    s = {r["task_id"]: r["success"] for r in single}
    keys = sorted(set(m) & set(s))
    both = [t for t in keys if m[t] and s[t]]
    only_m = [t for t in keys if m[t] and not s[t]]
    only_s = [t for t in keys if s[t] and not m[t]]
    neither = [t for t in keys if not m[t] and not s[t]]
    (REPORT / "tables" / "transitions.md").write_text(
        md_table(["Исход", "Задач", "Номера"], [
            ["решили оба", len(both), ", ".join(t.split("_")[-1] for t in both)],
            ["только мультиагентный", len(only_m), ", ".join(t.split("_")[-1] for t in only_m)],
            ["только одиночный", len(only_s), ", ".join(t.split("_")[-1] for t in only_s)],
            ["ни один", len(neither), ", ".join(t.split("_")[-1] for t in neither)],
        ]), encoding="utf-8", newline="\n")
    summary["transitions"] = {"both": both, "only_multi": only_m, "only_single": only_s,
                              "neither": neither}

    # 3. затраты
    mb, sb = summary_block(multi), summary_block(single)
    rows = [
        ["вызовов модели, медиана", ru(mb["calls_med"], 1), ru(sb["calls_med"], 1),
         ru(mb["calls_med"] / sb["calls_med"], 2)],
        ["диапазон вызовов", f"{mb['calls_range'][0]}–{mb['calls_range'][1]}",
         f"{sb['calls_range'][0]}–{sb['calls_range'][1]}", "—"],
        ["токенов, медиана", f"{int(mb['tokens_med'])}", f"{int(sb['tokens_med'])}",
         ru(mb["tokens_med"] / sb["tokens_med"], 2)],
        ["диапазон токенов", f"{int(mb['tokens_range'][0])}–{int(mb['tokens_range'][1])}",
         f"{int(sb['tokens_range'][0])}–{int(sb['tokens_range'][1])}", "—"],
        ["время, с, медиана", ru(mb["secs_med"], 1), ru(sb["secs_med"], 1),
         ru(mb["secs_med"] / sb["secs_med"], 2)],
        ["диапазон времени", f"{mb['secs_range'][0]}–{mb['secs_range'][1]}",
         f"{sb['secs_range'][0]}–{sb['secs_range'][1]}", "—"],
    ]
    (REPORT / "tables" / "costs.md").write_text(
        md_table(["Показатель", "Мультиагентный", "Одиночный", "Отношение"], rows),
        encoding="utf-8", newline="\n")
    summary["costs"] = rows

    # 4. нагрузка на контекст
    rows = [["медиана наибольшего входа, токенов", f"{int(mb['ctx_med'])}", f"{int(sb['ctx_med'])}",
             ru(mb["ctx_med"] / sb["ctx_med"], 2)],
            ["максимум", f"{int(mb['ctx_max'])}", f"{int(sb['ctx_max'])}",
             ru(mb["ctx_max"] / sb["ctx_max"], 2)]]
    (REPORT / "tables" / "context.md").write_text(
        md_table(["Показатель", "Мультиагентный", "Одиночный", "Отношение"], rows),
        encoding="utf-8", newline="\n")

    # 5. вызовы по ролям
    roles = defaultdict(list)
    for r in multi:
        for role, n in r.get("model_by_role", {}).items():
            roles[role].append(n)
    rows = [[role, ru(statistics.mean(v), 2), ru(statistics.median(v), 1), max(v)]
            for role, v in roles.items()]
    (REPORT / "tables" / "roles.md").write_text(
        md_table(["Роль", "Среднее вызовов", "Медиана", "Максимум"], rows),
        encoding="utf-8", newline="\n")
    summary["roles"] = rows

    # 6. эксперимент 2: исполнитель видит полный запрос
    exp2_runs = [p for p in (ROOT / "runs").iterdir()
                 if p.name.endswith("_lr6_exp2") and (p / "results.jsonl").is_file()
                 and (p / "results.jsonl").stat().st_size > 0]
    if exp2_runs:
        exp2_dir = sorted(exp2_runs, key=lambda p: p.stat().st_mtime)[-1]
        exp2 = load(exp2_dir)
        m_by_task = {r["task_id"]: r for r in multi}
        rows = []
        for r in exp2:
            base = m_by_task.get(r["task_id"], {})
            rows.append([r["task_id"].split("_")[-1],
                         "да" if base.get("success") else "нет",
                         "да" if r["success"] else "нет",
                         f"{int(max_ctx(base))} → {int(max_ctx(r))}"])
        (REPORT / "tables" / "exp2.md").write_text(
            md_table(["Задача", "Мультиагентный (обычный)", "С полным запросом", "Нагрузка на контекст"],
                     rows), encoding="utf-8", newline="\n")
        base_rows = [m_by_task[r["task_id"]] for r in exp2 if r["task_id"] in m_by_task]
        summary["exp2"] = {
            "run": str(exp2_dir.name),
            "ok_main": sum(1 for r in exp2 if m_by_task.get(r["task_id"], {}).get("success")),
            "ok_exp2": sum(r["success"] for r in exp2),
            "n": len(exp2),
            "gained": [r["task_id"] for r in exp2
                       if r["success"] and not m_by_task.get(r["task_id"], {}).get("success")],
            "lost": [r["task_id"] for r in exp2
                     if not r["success"] and m_by_task.get(r["task_id"], {}).get("success")],
            "ctx_med_main": int(statistics.median(max_ctx(r) for r in base_rows) + 0.5),
            "ctx_med_exp2": int(statistics.median(max_ctx(r) for r in exp2) + 0.5),
            "ctx_max_main": max(max_ctx(r) for r in base_rows),
            "ctx_max_exp2": max(max_ctx(r) for r in exp2),
            "tokens_med_main": int(statistics.median(r["prompt_tokens"] + r["completion_tokens"]
                                                    for r in base_rows) + 0.5),
            "tokens_med_exp2": int(statistics.median(r["prompt_tokens"] + r["completion_tokens"]
                                                    for r in exp2) + 0.5),
        }

    (REPORT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                                         encoding="utf-8", newline="\n")
    for name in ("success_groups", "transitions", "costs", "context", "roles"):
        print("\n===", name, "===")
        print((REPORT / "tables" / f"{name}.md").read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
