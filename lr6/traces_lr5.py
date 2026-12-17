#!/usr/bin/env python
"""Разбор эпизодов ЛР5: сбой B и повтор, P0 сам справился, расхождение при T=0."""

from __future__ import annotations

import json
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


def steps(record: dict, limit: int = 700) -> list[str]:
    out = []
    for step in record["steps"]:
        out.append(f"  шаг {step['index']} ({step['kind']}): {step['prompt_tokens']} вх. ток., "
                   f"{step['seconds']} с")
        if step["text"]:
            out.append("    текст: " + step["text"][:200].replace("\n", " "))
        for call in step["tool_calls"]:
            out.append("    вызов: " + call["name"] + " " + str(call["args"])[:200])
        for result in step["tool_results"]:
            body = str(result["result"])[:limit].replace("\n", " ")
            out.append("    результат: " + body + (" [ошибка]" if result["error"] else ""))
    return out


def main() -> int:
    e1, e2 = load(latest("_lr5_e1")), load(latest("_lr5_e2"))
    lines = []

    # 1) P1 повторно выполнил действие
    doubled = [r for r in e2 if r["policy"] == "P1" and r["faults"]["repeated_state_actions"]]
    if doubled:
        r = doubled[0]
        lines += ["### Эпизод, где P1 выполнил действие дважды", "",
                  f"**Задача:** {r['task_id']} — {r['prompt'][:250]}", "",
                  f"**Итог:** {'зачёт' if r['success'] else 'незачёт'}, вызовов модели "
                  f"{r['model_calls']}, инструментов {r['tool_calls']}", "",
                  "**Повторно выполненные действия:** " +
                  json.dumps(r["faults"]["repeated_state_actions"], ensure_ascii=False), ""]
        lines += steps(r)
        lines += ["", "---", ""]

    # 2) P0 сам справился со сбоем
    coped = [r for r in e2 if r["policy"] == "P0" and r["faults"]["faults"] and r["success"]]
    if coped:
        r = coped[0]
        lines += ["### Эпизод, где P0 справился со сбоем сам", "",
                  f"**Задача:** {r['task_id']} — {r['prompt'][:250]}", "",
                  f"**Сбоев внедрено:** {r['faults']['faults']} "
                  f"(A {r['faults']['type_a']}, B {r['faults']['type_b']}), "
                  f"вызовов модели {r['model_calls']}", ""]
        lines += steps(r)
        lines += ["", "---", ""]

    # 3) расхождение двух прогонов при T=0
    t0 = {}
    for r in e1:
        if r["temperature"] == 0.0:
            t0.setdefault(r["task_id"], []).append(r)
    diff = [t for t, rs in t0.items() if len(rs) == 2 and rs[0]["success"] != rs[1]["success"]]
    if diff:
        task = diff[0]
        rs = sorted(t0[task], key=lambda x: x["run_index"])
        lines += [f"### Расхождение двух прогонов при температуре 0: {task}", "",
                  f"**Запрос:** {rs[0]['prompt'][:250]}", ""]
        for r in rs:
            lines.append(f"**Прогон {r['run_index']}:** {'зачёт' if r['success'] else 'незачёт'}, "
                         f"стоп {r['stop_reason']}, вызовов {r['model_calls']}")
            lines.append("  вызвано: " + ", ".join(
                c["name"] for s in r["steps"] for c in s["tool_calls"]))
            lines.append("  ответ: " + (r["answer"] or "")[:300].replace("\n", " "))
            lines.append("")
        lines += ["", "---", ""]

    REPORT.mkdir(exist_ok=True)
    (REPORT / "traces.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(lines)[:3500])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
