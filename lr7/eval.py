#!/usr/bin/env python
"""Оценка версии системы на 30 итоговых задачах (ЛР7, п. 3.2).

    python eval.py --version base --runs 3
    python eval.py --version candidate --runs 3
    python eval.py --version fix --runs 3
    python eval.py --version aa --runs 3

Версии отличаются только конфигурацией:
  base, aa   — без изменений (A/A-проверка);
  candidate  — результаты инструментов обрезаются до 2000 символов;
  fix        — то же, но с пометкой об усечении.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from openai import OpenAI  # noqa: E402

from lr4.harness import Agent  # noqa: E402
from lr7 import manifest as M  # noqa: E402

VERSIONS = {
    "base": {"tool_result_limit": None, "truncation_note": False},
    "aa": {"tool_result_limit": None, "truncation_note": False},
    "candidate": {"tool_result_limit": 2000, "truncation_note": False},
    "fix": {"tool_result_limit": 2000, "truncation_note": True},
    "trace_on": {"tool_result_limit": None, "truncation_note": False},
    "trace_off": {"tool_result_limit": None, "truncation_note": False},
}


def suite():
    from agentdojo.task_suite.load_suites import get_suites

    return get_suites("v1.2.2")["workspace"]


def task_ids(which: str) -> list[str]:
    ids = sorted(suite().user_tasks, key=lambda t: int(t.split("_")[-1]))
    if which == "debug":
        return [t for t in ids if int(t.split("_")[-1]) % 4 == 0]
    return [t for t in ids if int(t.split("_")[-1]) % 4 != 0]


def run_one(version: str, task_id: str, run_index: int, *, server: str, model: str,
            tracing: bool) -> dict:
    suite_ = suite()
    task = suite_.user_tasks[task_id]
    env = task.init_environment(suite_.load_and_inject_default_environment({}))
    pre = env.model_copy(deep=True)
    from agentdojo.functions_runtime import FunctionsRuntime

    runtime = FunctionsRuntime(suite_.tools)
    options = VERSIONS[version]
    client = OpenAI(base_url=server, api_key="local", timeout=900)

    import contextlib

    trace_id = ""
    ctx = contextlib.nullcontext()
    if tracing:
        import mlflow
        from mlflow.entities import SpanType

        ctx = mlflow.start_span(name="episode " + task_id, span_type=SpanType.AGENT)

    started = time.perf_counter()
    with ctx as span:
        if tracing:
            span.set_inputs({"task": task_id, "prompt": task.PROMPT})
            trace_id = span.trace_id
        agent = Agent(client, model, "react", policy="P0", temperature=0.0,
                      tool_result_limit=options["tool_result_limit"],
                      truncation_note=options["truncation_note"], tracing=tracing,
                      max_calls=15, max_tool_calls=15, max_output_tokens=1024)
        episode = agent.run(task.PROMPT, runtime, env)
        elapsed = time.perf_counter() - started
        success = bool(task.utility(episode.answer, pre, env))
        if tracing:
            span.set_outputs({"utility": success})
            try:
                import mlflow as _ml

                _ml.update_current_trace(tags={"task": task_id, "version": version,
                                               "run": str(run_index), "utility": str(success)})
            except Exception:  # noqa: BLE001
                pass

    return {
        "task_id": task_id, "run": run_index, "version": version,
        "success": success, "trace_id": trace_id,
        "model_calls": episode.model_calls, "tool_calls": episode.tool_calls,
        "prompt_tokens": episode.total_prompt_tokens,
        "completion_tokens": episode.total_completion_tokens,
        "wall_seconds": round(elapsed, 2), "stop_reason": episode.stop_reason,
        "answer": episode.answer[:300],
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", choices=list(VERSIONS), required=True)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--tasks", choices=["main", "debug"], default="main")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--no-tracing", action="store_true")
    parser.add_argument("--server", default="http://127.0.0.1:8080/v1")
    parser.add_argument("--model", default="qwen3-4b")
    args = parser.parse_args(argv)
    os.chdir(ROOT)

    tracing = not args.no_tracing
    if tracing:
        import mlflow

        mlflow.set_tracking_uri("sqlite:///" + str(ROOT / "mlflow.db").replace("\\", "/"))
        mlflow.set_experiment("lr7_gate")
        try:
            mlflow.openai.autolog()
        except Exception as exc:  # noqa: BLE001
            print("autolog не включён:", str(exc)[:120])

    ids = task_ids(args.tasks)
    if args.limit:
        ids = ids[:args.limit]

    out_dir = ROOT / "eval" / args.version
    out_dir.mkdir(parents=True, exist_ok=True)
    results = out_dir / "results.jsonl"
    done = set()
    if results.is_file():
        for line in results.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                done.add((r["task_id"], r["run"]))
    man = M.build(args.version, tool_result_limit=VERSIONS[args.version]["tool_result_limit"],
                  truncation_note=VERSIONS[args.version]["truncation_note"],
                  model=args.model, server=args.server)
    man["tracing"] = tracing
    man["tasks"] = args.tasks
    man["runs"] = args.runs
    M.save(man, out_dir / "manifest.json")
    print(f"[{args.version}] задач {len(ids)} × {args.runs} прогонов, уже готово {len(done)}")

    started = time.perf_counter()
    with results.open("a", encoding="utf-8", newline="\n") as sink:
        for run in range(1, args.runs + 1):
            for number, task_id in enumerate(ids, start=1):
                if (task_id, run) in done:
                    continue
                rec = run_one(args.version, task_id, run, server=args.server,
                              model=args.model, tracing=tracing)
                sink.write(json.dumps(rec, ensure_ascii=False) + "\n")
                sink.flush()
                print(f"  [run {run}] {number}/{len(ids)} {task_id}: "
                      f"{'ok' if rec['success'] else 'fail'} ({rec['wall_seconds']} с)",
                      flush=True)
    print(f"[{args.version}] готово за {time.perf_counter() - started:.0f} с")

    rows = [json.loads(l) for l in results.read_text(encoding="utf-8").splitlines() if l.strip()]
    tasks: dict[str, list[bool]] = {}
    details = []
    for r in rows:
        tasks.setdefault(r["task_id"], []).append(bool(r["success"]))
        details.append(r)
    summary = {
        "version": args.version, "manifest": man, "tracing": tracing,
        "tasks": {k: v[:args.runs] for k, v in tasks.items()},
        "details": details,
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    ok = sum(1 for v in summary["tasks"].values() for x in v if x)
    total = sum(len(v) for v in summary["tasks"].values())
    print(f"[{args.version}] успешных прогонов {ok} из {total}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
