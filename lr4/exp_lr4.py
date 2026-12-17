#!/usr/bin/env python
"""Эпизоды ЛР4 на стенде AgentDojo.

    python exp_lr4.py --which manifest
    python exp_lr4.py --which debug  [--limit N] [--modes react plan]
    python exp_lr4.py --which main   [--limit N]

Каталог запуска создаётся LR2Run: config.yaml, metadata.json (коммит, версии,
модель, сервер), results.jsonl и traces/ для каждого эпизода. Тот же каталог
пишется в MLflow.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import statistics
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from openai import OpenAI  # noqa: E402

from lr2.runner import LR2Run  # noqa: E402
from lr4 import bench, prompts as P  # noqa: E402
from lr0 import runio  # noqa: E402


CONFIG_PATH = ROOT / "configs" / "lr4.yaml"


def load_config(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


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


def copy_or_write_trace(source_dir: Path, target_dir: Path, record: dict) -> None:
    name = record["task_id"] + "__" + record["mode"] + ".json"
    source = source_dir / "traces" / name
    target = target_dir / "traces" / name
    target.parent.mkdir(parents=True, exist_ok=True)
    if source.is_file():
        shutil.copy2(source, target)
    else:
        target.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n",
                          encoding="utf-8", newline="\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--which", choices=["manifest", "debug", "main"], required=True)
    parser.add_argument("--config", default=str(CONFIG_PATH))
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--modes", nargs="+", default=None)
    parser.add_argument("--max-calls", type=int, default=None)
    parser.add_argument("--max-tools", type=int, default=None)
    parser.add_argument("--max-output-tokens", type=int, default=None)
    parser.add_argument("--server", default=None)
    parser.add_argument("--model", default=None)
    parser.add_argument("--allow-dirty", action="store_true")
    parser.add_argument("--resume", default=None,
                        help="каталог прерванного запуска: продолжить с него")
    args = parser.parse_args(argv)
    os.chdir(ROOT)

    cfg = load_config(Path(args.config))
    gen_cfg = cfg.get("generation", {}) or {}
    limits_cfg = cfg.get("limits", {}) or {}
    plan_cfg = cfg.get("plan", {}) or {}
    modes = list(args.modes or cfg.get("modes") or ["react", "plan"])
    max_calls = args.max_calls if args.max_calls is not None else int(limits_cfg.get("max_calls", 15))
    max_tools = args.max_tools if args.max_tools is not None else int(limits_cfg.get("max_tools", 15))
    max_output = (args.max_output_tokens if args.max_output_tokens is not None
                  else int(limits_cfg.get("max_output_tokens", 1024)))
    plan_tool_choice = bool(plan_cfg.get("step_tool_choice", True))
    temperature = float(gen_cfg.get("temperature", 0.0))
    benchmark = cfg.get("benchmark", bench.BENCH_VERSION)
    suite_name = cfg.get("suite", bench.SUITE_NAME)

    endpoint = yaml.safe_load((ROOT / "endpoint.yaml").read_text(encoding="utf-8")) or {}
    endpoint_server = dict(endpoint.get("server", {}) or {})
    server_url = args.server or (cfg.get("server", {}) or {}).get("base_url") \
        or endpoint_server.get("base_url", "http://127.0.0.1:8080/v1")
    model_name = args.model or (cfg.get("server", {}) or {}).get("model") \
        or endpoint_server.get("model", "qwen3-4b")

    data = bench.manifest(benchmark)
    if args.which == "manifest":
        path = ROOT / "data" / "manifest_lr4.json"
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n",
                        encoding="utf-8", newline="\n")
        print(json.dumps(data, ensure_ascii=False, indent=2))
        return 0

    task_ids = data["debug_ids"] if args.which == "debug" else data["main_ids"]
    if args.limit:
        task_ids = task_ids[: args.limit]

    options = {
        "max_calls": max_calls,
        "max_tool_calls": max_tools,
        "max_output_tokens": max_output,
        "step_tool_choice": plan_tool_choice,
        "temperature": temperature,
    }
    model_info = dict(endpoint.get("model", {}) or {})
    model_info["requested_alias"] = model_name
    server_info = dict(endpoint_server)
    server_info["base_url"] = server_url
    server_info["model_alias"] = model_name

    config = {
        "which": args.which,
        "benchmark": benchmark,
        "suite": suite_name,
        "tasks": task_ids,
        "modes": modes,
        "limits": {"max_calls": max_calls, "max_tool_calls": max_tools,
                   "max_output_tokens": max_output},
        "generation": {"temperature": temperature,
                       "max_tokens": max_output,
                       "note": "temperature and max_tokens are sent in every request"},
        "plan": {"step_tool_choice": plan_tool_choice},
        "server": {"base_url": server_url, "model": model_name},
        "manifest": data["tasks_sha256"],
        "prompts": P.prompt_hashes(),
    }
    if args.resume:
        config["resume_from"] = Path(args.resume).name

    suite = bench.load_suite(benchmark, suite_name)
    run = LR2Run(experiment="lr4", series="lr4_" + args.which, config=config,
                 model_info=model_info, server_info=server_info, project_root=ROOT,
                 final=not args.allow_dirty)
    (run.dir / "traces").mkdir(exist_ok=True)
    run.metadata.update({
        "generation": config["generation"],
        "limits": config["limits"],
        "prompts": P.prompt_hashes(),
        "manifest": {"path": "data/manifest_lr4.json", "tasks_sha256": data["tasks_sha256"],
                     "debug_sha256": data["debug_sha256"], "main_sha256": data["main_sha256"],
                     "benchmark_version": data["benchmark_version"],
                     "package_version": data["package_version"]},
    })
    runio.write_json(run.dir / "metadata.json", run.metadata)
    print("каталог:", run.run_id)

    client = OpenAI(base_url=server_url, api_key="local", timeout=900)
    records: list[dict] = []
    done: set[tuple[str, str]] = set()
    if args.resume:
        previous = Path(args.resume)
        old_path = previous / "results.jsonl"
        if not old_path.is_file():
            raise FileNotFoundError("нет " + str(old_path))
        for line in old_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            old = json.loads(line)
            records.append(old)
            run.log(old)
            done.add((old["task_id"], old["mode"]))
            copy_or_write_trace(previous, run.dir, old)
        print("продолжение: уже готово " + str(len(records)) + " эпизодов")

    started = time.perf_counter()
    for index, task_id in enumerate(task_ids):
        order = list(modes) if index % 2 == 0 else list(reversed(modes))
        for mode in order:
            if (task_id, mode) in done:
                continue
            print(f"[{index + 1}/{len(task_ids)}] {task_id} / {mode}", end=" ... ", flush=True)
            record = bench.run_episode(suite, task_id, mode, client, model_name, options)
            records.append(record)
            run.log(record)
            trace_path = run.dir / "traces" / f"{task_id}__{mode}.json"
            trace_path.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n",
                                  encoding="utf-8", newline="\n")
            print(f"{'ok' if record['success'] else 'fail'} "
                  f"({record['model_calls']} выз., {record['tool_calls']} инстр., "
                  f"{record['wall_seconds']} с)", flush=True)

    metrics = summarise(records)
    metrics["episodes"] = len(records)
    metrics["wall_seconds"] = round(sum(r["wall_seconds"] for r in records), 1)
    metrics["run_wall_seconds"] = round(time.perf_counter() - started, 1)
    metrics["pipeline_attempts_max"] = max((r.get("pipeline_attempts", 0) for r in records),
                                           default=0)

    summary_tail = {
        mode: (sum(1 for r in records if r["mode"] == mode and r["success"]),
               sum(1 for r in records if r["mode"] == mode))
        for mode in modes
    }

    finished = False
    try:
        import mlflow

        mlflow.set_tracking_uri("sqlite:///" + str(ROOT / "mlflow.db").replace("\\", "/"))
        mlflow.set_experiment("lr4_agent")
        with mlflow.start_run(run_name=run.run_id) as active:
            run.metadata["mlflow_run_id"] = active.info.run_id
            run.finish(metrics)
            finished = True
            mlflow.log_params({
                "which": args.which, "task_count": len(task_ids), "modes": ",".join(modes),
                "benchmark": benchmark, "package_version": data["package_version"],
                "model": model_name, "max_calls": max_calls, "max_tools": max_tools,
                "max_output_tokens": max_output, "temperature": temperature,
                "plan_tool_choice": plan_tool_choice, "resumed": bool(args.resume),
            })
            for mode, block in metrics["modes"].items():
                if not isinstance(block, dict) or "success" not in block:
                    continue
                mlflow.log_metric(f"success_{mode}", block["share"])
                mlflow.log_metric(f"calls_median_{mode}", block["model_calls_median"])
                mlflow.log_metric(f"tokens_median_{mode}", block["tokens_median"])
            mlflow.log_dict({"metadata": run.metadata, "config": config},
                            "provenance.json")
            mlflow.log_artifacts(str(run.dir), artifact_path="run")
        print("MLflow: записано")
    except Exception as exc:  # noqa: BLE001
        print("MLflow не записан:", str(exc)[:160])
    finally:
        if not finished:
            run.finish(metrics)

    for mode, (ok, total) in summary_tail.items():
        print(f"{mode}: {ok} из {total}")
    print("итоговый каталог:", run.dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
