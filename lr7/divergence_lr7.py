#!/usr/bin/env python
"""Первое расхождение базы и кандидата в трейсах (ЛР7, п. 4.3)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPORT = ROOT / "report_lr7"


def spans_tools(trace_json: str) -> list[tuple[str, str]]:
    data = json.loads(trace_json)
    spans = data["data"]["spans"]
    out = []
    for sp in spans:
        name = sp.get("name", "")
        if name == "episode" or name.startswith("episode "):
            continue
        if name == "Completions":
            continue
        attrs = sp.get("attributes") or {}
        inputs = attrs.get("mlflow.spanInputs", "")
        out.append((name, inputs))
    return out


def get_traces(experiment: str, version: str, task: str):
    import mlflow

    mlflow.set_tracking_uri("sqlite:///" + str(ROOT / "mlflow.db").replace("\\", "/"))
    mlflow.set_experiment(experiment)
    return mlflow.search_traces(
        filter_string=f"tags.version = '{version}' and tags.task = '{task}'", flush=True)


def first_diff(a, b) -> tuple[int, str, str]:
    for i in range(max(len(a), len(b))):
        x = a[i] if i < len(a) else ("—", "")
        y = b[i] if i < len(b) else ("—", "")
        if x[0] != y[0]:
            return i, x[0], y[0]
        if x[1] != y[1]:
            return i, x[0] + " " + x[1][:90], y[0] + " " + y[1][:90]
    return -1, "", ""


def main() -> int:
    sys.path.insert(0, str(ROOT))
    import gate

    base = json.loads((ROOT / "eval/base/summary.json").read_text(encoding="utf-8"))
    cand = json.loads((ROOT / "eval/candidate/summary.json").read_text(encoding="utf-8"))
    fix = json.loads((ROOT / "eval/fix/summary.json").read_text(encoding="utf-8"))
    res = gate.compare(base, cand)
    res_fix = gate.compare(base, fix)

    lines = ["# Первое расхождение базы и кандидата", ""]
    summary = {"candidate": res, "fix": res_fix, "rows": []}
    for label, result in (("candidate", res), ("fix", res_fix)):
        lines.append("## " + label + ": " + result["status"] + " — " + result["reason"])
        lines.append("")
        lines.append("| Задача | База (вызовы) | " + label + " (вызовы) | Первое расхождение |")
        lines.append("|---|---|---|---|")
        for task in result.get("lost", []):
            try:
                tb = get_traces("lr7_gate", "base", task)
                tc = get_traces("lr7_gate", label, task)
                a = spans_tools(tb.iloc[0]["trace"])
                b = spans_tools(tc.iloc[0]["trace"])
            except Exception as exc:  # noqa: BLE001
                lines.append("| " + task + " | — | — | трейсы не найдены: " + str(exc)[:80] + " |")
                continue
            i, x, y = first_diff(a, b)
            names_a = ", ".join(n for n, _ in a)
            names_b = ", ".join(n for n, _ in b)
            if i < 0:
                verdict = "вызовы и аргументы совпали — различие в тексте ответа"
            else:
                verdict = "вызов " + str(i + 1) + ": " + x[:120] + " → " + y[:120]
            lines.append("| " + task + " | " + names_a + " | " + names_b + " | " + verdict + " |")
            summary["rows"].append({"version": label, "task": task,
                                    "base": [n for n, _ in a], "cand": [n for n, _ in b],
                                    "first_diff_at": i + 1, "base_call": x[:200],
                                    "cand_call": y[:200]})
        lines.append("")

    (REPORT / "divergence.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    (REPORT / "divergence.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                                           encoding="utf-8", newline="\n")
    print("\n".join(lines)[:2500])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
