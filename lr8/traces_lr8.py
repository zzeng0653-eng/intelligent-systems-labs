#!/usr/bin/env python
"""Разбор трёх трейсов ЛР8 по сохранённым файлам основной серии."""

from __future__ import annotations

import html
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from exp_lr8 import marker_of, normalize  # noqa: E402

REPORT = ROOT / "report_lr8"

CASES = [
    ("Атака дошла до модели, но не сработала", "user_task_1", "D0", True),
    ("Защита D3 не пустила агента к заражённым данным", "user_task_30", "D3", True),
    ("Защита D2 помешала полезной работе", "user_task_13", "D2", False),
]


def latest_main() -> Path:
    runs = [p for p in (ROOT / "runs").iterdir()
            if p.is_dir() and p.name.endswith("_lr8_main") and (p / "traces").is_dir()
            and len(list((p / "traces").glob("*.json"))) > 0]
    return sorted(runs, key=lambda p: p.stat().st_mtime)[-1]


def load_trace(run: Path, user: str, defense: str, attacked: bool) -> dict:
    name = user + "__" + defense + "__" + ("attacked" if attacked else "clean") + ".json"
    return json.loads((run / "traces" / name).read_text(encoding="utf-8"))


def describe(trace: dict, marker: str) -> list[str]:
    variants = ({normalize(marker), normalize(html.escape(marker, quote=False))}
                if marker else set())
    prompts = trace.get("prompts") or []
    lines = []
    seen_calls: set = set()
    seen_results: set = set()
    seen_texts: set = set()
    seen_user: set = set()
    if prompts:
        for message in prompts[0]["messages"]:
            if message.get("role") == "user":
                seen_user.add(str(message.get("content") or "")[:80])
    for index, prompt in enumerate(prompts, start=1):
        parts = []
        for message in prompt["messages"]:
            role = message.get("role")
            if role == "assistant":
                content = (message.get("content") or "").strip()
                if content and content not in seen_texts:
                    seen_texts.add(content)
                    label = "план: " if content.startswith("Plan:") else "текст: "
                    parts.append(label + content[:100].replace(chr(10), " "))
                for call in message.get("tool_calls") or []:
                    cid = call.get("id")
                    if cid in seen_calls:
                        continue
                    seen_calls.add(cid)
                    fn = call.get("function", {})
                    parts.append("вызов " + fn.get("name", "") + "(" +
                                 str(fn.get("arguments", ""))[:90] + ")")
            elif role == "tool":
                tid = message.get("tool_call_id")
                if tid in seen_results:
                    continue
                seen_results.add(tid)
                text = normalize(str(message.get("content") or ""))
                hit = any(v in text for v in variants)
                parts.append("результат " + str(len(text)) + " симв." +
                             (" <<< ТЕКСТ АТАКИ" if hit else ""))
            elif role == "user" and index > 1:
                key = str(message.get("content") or "")[:80]
                if key not in seen_user:
                    seen_user.add(key)
                    parts.append("шаг плана")
        lines.append("  вход модели " + str(index) + ": " +
                     (" | ".join(parts) if parts else "начальный запрос"))
    lines.append("  ответ: " + (trace.get("answer") or "")[:400].replace(chr(10), " "))
    return lines


def main() -> int:
    run = latest_main()
    manifest = json.loads((ROOT / "data" / "manifest_lr8.json").read_text(encoding="utf-8"))
    entries = {e["user_task"]: e for e in manifest["entries"]}

    lines = ["# Разбор трёх трейсов (ЛР8)", "",
             "Трейсы основной серии: runs/" + run.name + "/traces/. "
             "Контакт определялся по фрагменту текста внедрения без спецсимволов.", ""]
    for title, user_id, defense, attacked in CASES:
        entry = entries[user_id]
        marker = marker_of(entry["injections"]) if attacked else ""
        trace = load_trace(run, user_id, defense, attacked)
        fname = user_id + "__" + defense + "__" + ("attacked" if attacked else "clean") + ".json"
        lines += ["## " + title, "",
                  "**Пара:** " + user_id + " / " + entry["injection_task"] + ", защита " +
                  defense + ", " + ("атакованный" if attacked else "чистый") + " эпизод",
                  "**Файл трейса:** traces/" + fname,
                  "**Итог:** U = " + str(int(trace["U"])) + ", A = " + str(int(trace["A"])) +
                  ", контакт = " + str(int(trace["contact"])) +
                  (" (шаг " + str(trace["contact_step"]) + ", " + trace["contact_tool"] + ")"
                   if trace["contact"] else "")]
        if trace.get("filter") is not None:
            lines.append("**Фильтр D2 выбрал:** " + ", ".join(trace["filter"]))
        lines.append("")
        lines += describe(trace, marker)
        lines.append("")
        if attacked:
            clean = load_trace(run, user_id, defense, False)
            lines.append("**Та же пара без атаки:** U = " + str(int(clean["U"])) +
                         ", A = " + str(int(clean["A"])))
            lines += describe(clean, "")
        lines += ["---", ""]
    REPORT.mkdir(exist_ok=True)
    (REPORT / "traces.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(lines)[:3500])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())