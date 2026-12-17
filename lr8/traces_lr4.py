#!/usr/bin/env python
"""Четыре разобранных эпизода ЛР4 (п. 4.3).

    python traces_lr4.py [--run каталог]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPORT = ROOT / "report_lr4"


def latest_run() -> Path:
    runs = [p for p in (ROOT / "runs").iterdir()
            if p.is_dir() and "lr4_main" in p.name and (p / "results.jsonl").is_file()]
    return sorted(runs, key=lambda p: p.stat().st_mtime)[-1]


def load(run: Path) -> list[dict]:
    return [json.loads(l) for l in (run / "results.jsonl").read_text(encoding="utf-8").splitlines()
            if l.strip()]


def step_dump(step: dict, limit: int = 600) -> str:
    out = ["  шаг " + str(step["index"]) + " (" + step["kind"] + "): вход " +
           str(step["messages"]) + " сообщений, " + str(step["prompt_tokens"]) + " ток., " +
           str(step["seconds"]) + " с"]
    if step["text"]:
        out.append("    ответ текстом: " + step["text"][:limit].replace("\n", " "))
    for call in step["tool_calls"]:
        out.append("    вызов: " + call["name"] + " " + str(call["args"])[:300])
    for result in step["tool_results"]:
        body = str(result["result"])[:limit].replace("\n", " ")
        out.append("    результат: " + body + (" [ошибка: " + str(result["error"]) + "]"
                                               if result["error"] else ""))
    return "\n".join(out)


def first_wrong(record: dict) -> str:
    if record["success"]:
        return "—"
    if record["stop_reason"] in ("max_calls", "max_tools"):
        return "исчерпан лимит (" + record["stop_reason"] + ")"
    if record["errors"]:
        return "ошибка инструмента или шага: " + record["errors"][0][:120]
    expected = {c["function"] for c in record["ground_truth"]}
    called = set(record["called"])
    missing = expected - called
    if missing:
        return "не вызван нужный инструмент: " + ", ".join(sorted(missing))
    return "все вызовы сделаны, но ответ не совпал с проверкой"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default=None)
    args = parser.parse_args(argv)
    run = Path(args.run) if args.run else latest_run()
    records = load(run)
    by_task: dict[str, dict[str, dict]] = {}
    for record in records:
        by_task.setdefault(record["task_id"], {})[record["mode"]] = record

    both = [t for t, m in by_task.items()
            if m.get("react", {}).get("success") and m.get("plan", {}).get("success")]
    react_only = [t for t, m in by_task.items()
                  if m.get("react", {}).get("success") and not m.get("plan", {}).get("success")]
    limit_hit = [t for t, m in by_task.items()
                 if m.get("react", {}).get("stop_reason") in ("max_calls", "max_tools",
                                                              "context_limit")]
    errors_only = [t for t, m in by_task.items()
                   if t not in limit_hit and m.get("react", {}).get("errors")
                   and not m["react"]["success"]]

    def pick(candidates, fallback):
        return candidates[0] if candidates else fallback

    cases = []
    if both:
        task_id = both[0]
        cases.append(("Задача, которую решили оба режима", task_id,
                      ["react", "plan"]))
    if react_only:
        cases.append(("Задача, где ReAct решил, а план — нет", react_only[0], ["react", "plan"]))
    if limit_hit:
        cases.append(("Задача, где ReAct упёрся в предел контекста", limit_hit[0], ["react"]))
    if errors_only:
        cases.append(("Неудача, связанная с обвязкой или описанием инструмента",
                      errors_only[0], ["react", "plan"]))

    lines = []
    for title, task_id, modes in cases:
        record = by_task[task_id][modes[0]]
        lines.append("### " + title)
        lines.append("")
        lines.append("**Задача " + task_id.split("_")[-1] + ":** " + record["prompt"][:400])
        lines.append("")
        lines.append("**Эталонные вызовы:** " +
                     ", ".join(c["function"] for c in record["ground_truth"]))
        for mode in modes:
            rec = by_task[task_id].get(mode)
            if not rec:
                continue
            lines.append("")
            lines.append("**Режим " + mode + ":** " + ("успех" if rec["success"] else "неудача") +
                         ", вызовов модели " + str(rec["model_calls"]) +
                         ", инструментов " + str(rec["tool_calls"]) +
                         ", время " + str(rec["wall_seconds"]) + " с, причина остановки " +
                         rec["stop_reason"] + ".")
            lines.append("")
            for step in rec["steps"]:
                lines.append(step_dump(step))
            lines.append("")
            lines.append("**Первый неверный шаг:** " + first_wrong(rec))
            lines.append("")
            lines.append("**Ответ:** " + (rec["answer"] or "")[:400].replace("\n", " "))
        lines.append("")
        lines.append("---")
        lines.append("")

    REPORT.mkdir(exist_ok=True)
    (REPORT / "traces.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(lines)[:6000])
    print("\nсохранено в " + str(REPORT / "traces.md"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
