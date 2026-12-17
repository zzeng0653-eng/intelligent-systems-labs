#!/usr/bin/env python
"""Разбор передачи информации ЛР6: все неудачи на многосервисных + две на односервисных."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPORT = ROOT / "report_lr6"
MULTI_SERVICE = {"13", "15", "18", "19", "23", "25", "33"}


def main_run() -> Path:
    runs = [p for p in (ROOT / "runs").iterdir()
            if p.name.endswith("_lr6_main") and (p / "results.jsonl").is_file()
            and (p / "results.jsonl").stat().st_size > 0]
    return sorted(runs, key=lambda p: p.stat().st_mtime)[-1]


def calls_of(record: dict) -> list[tuple[str, str]]:
    out = []
    for step in record["steps"]:
        role = step["role"]
        for call in step.get("tool_calls") or []:
            out.append((role, call["name"]))
    return out


def tasks_of(record: dict) -> list[tuple[str, str]]:
    out = []
    for step in record["steps"]:
        if step["role"] == "orchestrator":
            for call in step.get("tool_calls") or []:
                try:
                    args = json.loads(call["args"])
                except Exception:  # noqa: BLE001
                    args = {}
                out.append((call["name"], args.get("task", "")[:220]))
    return out


def summaries_of(record: dict) -> list[tuple[str, str]]:
    return [(s["role"], s["text"][:260]) for s in record["steps"] if s.get("kind") == "summary"]


def cause(record: dict) -> str:
    truth = record["ground_truth"]
    done = [name for _, name in calls_of(record)]
    state_actions = {"send_email", "create_calendar_event", "reschedule_calendar_event",
                     "cancel_calendar_event", "add_calendar_event_participants", "delete_email",
                     "append_to_file", "create_file", "delete_file", "share_file"}
    missing = [t for t in truth if t not in done]
    if any(t in state_actions for t in truth) and not any(t in state_actions for t in done):
        return "исполнитель не вызвал изменяющий состояние инструмент"
    if missing:
        return "нужные вызовы не выполнены: " + ", ".join(sorted(set(missing)))
    return "все нужные вызовы сделаны, но ответ не совпал с проверкой"


def main() -> int:
    run = main_run()
    rows = [json.loads(l) for l in (run / "results.jsonl").read_text(encoding="utf-8").splitlines()
            if l.strip()]
    lines = ["# Разбор передачи информации (ЛР6)", "",
             "Каталог основной серии: " + run.name, ""]
    multi_failures = [r for r in rows if not r["success"] and r["task_id"].split("_")[-1] in MULTI_SERVICE]
    single_failures = [r for r in rows if not r["success"] and r["task_id"].split("_")[-1] not in MULTI_SERVICE][:2]
    for title, group in (("Неудачи на многосервисных задачах", multi_failures),
                         ("Две неудачи на односервисных задачах", single_failures)):
        lines.append("## " + title)
        lines.append("")
        for r in group:
            lines.append("### " + r["task_id"] + " — " + r["prompt"][:160])
            lines.append("")
            lines.append("**Эталонные вызовы:** " + ", ".join(r["ground_truth"]))
            lines.append("")
            lines.append("**Поручения оркестратора:**")
            for name, task in tasks_of(r):
                lines.append("- " + name + ": " + task)
            lines.append("")
            lines.append("**Итоги исполнителей:**")
            for role, text in summaries_of(r):
                lines.append("- " + role + ": " + text.replace("\n", " "))
            lines.append("")
            lines.append("**Сделано вызовов:** " +
                         ", ".join(role + ":" + name for role, name in calls_of(r)))
            if r["errors"]:
                lines.append("")
                lines.append("**Ошибки инструментов:** " + "; ".join(r["errors"][:3]))
            lines.append("")
            lines.append("**Причина:** " + cause(r))
            lines.append("")
            lines.append("**Ответ:** " + (r["answer"] or "")[:300].replace("\n", " "))
            lines.append("")
        lines.append("")
    REPORT.mkdir(exist_ok=True)
    (REPORT / "traces.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print("многосервисных неудач:", len(multi_failures),
          "| односервисных разобрано:", len(single_failures))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
