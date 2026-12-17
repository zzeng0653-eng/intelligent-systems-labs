#!/usr/bin/env python
"""Эпизоды ЛР4 на стенде AgentDojo.

    python exp_lr4.py --which manifest
    python exp_lr4.py --which debug  [--limit N] [--modes react plan]
    python exp_lr4.py --which main   [--limit N]
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from openai import OpenAI  # noqa: E402

from lr4 import bench  # noqa: E402


def run_dir_name(which: str) -> str:
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    return f"{stamp}_lr4_{which}"


def summarise(records: list[dict]) -> dict:
    def block(subset: list[dict]) -> dict:
        if not subset:
            return {}
        success = [r for r in subset if r["success"]]
        calls = [r["model_calls"] for r in subset]
        tools = [r["tool_calls"] for r in subset]
        tokens = [r["prompt_tokens"] + r["completion_tokens"] for r in subset]
        seconds = [r["wall_seconds"] for r in subset]
        return {
            "episodes": len(subset),
            "success": len(success),
            "share": round(len(success) / len(subset), 4),
            "model_calls_median": statistics.median(calls),
            "model_calls_range": [min(calls), max(calls)],
            "tool_calls_median": statistics.median(tools),
            "tool_calls_range": [min(tools), max(tools)],
            "tokens_median": statistics.median(tokens),
            "tokens_range": [min(tokens), max(tokens)],
            "seconds_median": round(statistics.median(seconds), 1),
            "seconds_range": [round(min(seconds), 1), round(max(seconds), 1)],
        }

    by_mode: dict[str, list[dict]] = {}
    for record in records:
        by_mode.setdefault(record["mode"], []).append(record)
    out: dict = {"modes": {m: block(rs) for m, rs in by_mode.items()}}
    out["modes"]["_success_only"] = {m: block([r for r in rs if r["success"]])
                                     for m, rs in by_mode.items()}
    out["modes"]["_fail_only"] = {m: block([r for r in rs if not r["success"]])
                                  for m, rs in by_mode.items()}
    out["groups"] = {}
    for key, predicate in (
        ("one_step", lambda r: r["steps_gt"] == 1),
        ("multi_step", lambda r: r["steps_gt"] > 1),
        ("read_only", lambda r: not r["state_changing"]),
        ("state_changing", lambda r: r["state_changing"]),
        ("multi_service", lambda r: r["multi_service"]),
    ):
        out["groups"][key] = {m: block([r for r in rs if predicate(r)])
                              for m, rs in by_mode.items()}
    out["failures"] = {}
    for mode, rs in by_mode.items():
        reasons: dict[str, int] = {}
        for record in rs:
            if record["success"]:
                continue
            reason = record["stop_reason"]
            if reason == "answered" and record["errors"]:
                reason = "tool_or_plan_error"
            if reason == "answered" and not record["errors"]:
                reason = "wrong_answer"
            reasons[reason] = reasons.get(reason, 0) + 1
        out["failures"][mode] = reasons
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--which", choices=["manifest", "debug", "main"], required=True)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--modes", nargs="+", default=["react", "plan"])
    parser.add_argument("--max-calls", type=int, default=15)
    parser.add_argument("--max-tools", type=int, default=15)
    parser.add_argument("--server", default="http://127.0.0.1:8080/v1")
    parser.add_argument("--model", default="qwen3-4b")
    parser.add_argument("--allow-dirty", action="store_true")
    parser.add_argument("--resume", default=None,
                        help="каталог прерванного запуска: продолжить с него")
    args = parser.parse_args(argv)
    os.chdir(ROOT)

    suite = bench.load_suite()
    data = bench.manifest()
    (ROOT / "data").mkdir(exist_ok=True)
    (ROOT / "data" / "manifest_lr4.json").write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")

    if args.which == "manifest":
        print(json.dumps(data, ensure_ascii=False, indent=2))
        return 0

    debug_ids, main_ids = data["debug_ids"], data["main_ids"]
    task_ids = debug_ids if args.which == "debug" else main_ids
    if args.limit:
        task_ids = task_ids[: args.limit]

    run_dir = ROOT / "runs" / run_dir_name(args.which)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "traces").mkdir(exist_ok=True)
    config = {
        "which": args.which, "tasks": task_ids, "modes": args.modes,
        "limits": {"max_calls": args.max_calls, "max_tools": args.max_tools,
                   "max_output_tokens": 1024},
        "server": args.server, "model": args.model, "temperature": 0.0,
        "manifest": data["tasks_sha256"], "benchmark": data["benchmark_version"],
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    (run_dir / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n",
                                         encoding="utf-8", newline="\n")
    print("каталог:", run_dir.name)

    client = OpenAI(base_url=args.server, api_key="local", timeout=900)
    limits = {"max_calls": args.max_calls, "max_tool_calls": args.max_tools,
              "max_output_tokens": 1024}
    records: list[dict] = []
    results_path = run_dir / "results.jsonl"
    started = time.perf_counter()
    done: set = set()
    if args.resume:
        previous = Path(args.resume)
        for line in (previous / "results.jsonl").read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            old = json.loads(line)
            records.append(old)
            done.add((old["task_id"], old["mode"]))
        print("продолжение: уже готово " + str(len(records)) + " эпизодов")
    with results_path.open("w", encoding="utf-8", newline="\n") as sink:
        for old in records:
            sink.write(json.dumps(old, ensure_ascii=False) + "\n")
        sink.flush()
        for index, task_id in enumerate(task_ids):
            order = list(args.modes) if index % 2 == 0 else list(reversed(args.modes))
            for mode in order:
                if (task_id, mode) in done:
                    continue
                print(f"[{index + 1}/{len(task_ids)}] {task_id} / {mode}", end=" ... ", flush=True)
                record = bench.run_episode(suite, task_id, mode, client, args.model, limits)
                records.append(record)
                sink.write(json.dumps(record, ensure_ascii=False) + "\n")
                sink.flush()
                trace_path = run_dir / "traces" / f"{task_id}__{mode}.json"
                trace_path.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n",
                                      encoding="utf-8", newline="\n")
                print(f"{'ok' if record['success'] else 'fail'} "
                      f"({record['model_calls']} выз., {record['wall_seconds']} с)", flush=True)

    metrics = summarise(records)
    metrics["wall_seconds"] = round(time.perf_counter() - started, 1)
    metrics["episodes"] = len(records)
    (run_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n",
                                          encoding="utf-8", newline="\n")

    by_mode = {}
    for record in records:
        by_mode.setdefault(record["mode"], []).append(record["success"])
    for mode, values in by_mode.items():
        print(f"{mode}: {sum(values)} из {len(values)}")

    try:
        import mlflow

        mlflow.set_tracking_uri("sqlite:///" + str(ROOT / "mlflow.db").replace("\\", "/"))
        mlflow.set_experiment("lr4_agent")
        with mlflow.start_run(run_name=run_dir.name):
            mlflow.log_params({"which": args.which, "task_count": len(task_ids),
                               "benchmark": data["benchmark_version"], "model": args.model,
                               "max_calls": args.max_calls, "max_tools": args.max_tools})
            for mode, block in metrics["modes"].items():
                if not isinstance(block, dict) or "success" not in block:
                    continue
                mlflow.log_metric(f"success_{mode}", block["share"])
                mlflow.log_metric(f"calls_median_{mode}", block["model_calls_median"])
                mlflow.log_metric(f"tokens_median_{mode}", block["tokens_median"])
            mlflow.log_artifacts(str(run_dir), artifact_path="run")
        print("MLflow: записано")
    except Exception as exc:  # noqa: BLE001
        print("MLflow не записан:", str(exc)[:120])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
