#!/usr/bin/env python
"""Серии ЛР6: отладка, основная, эксперимент 2.

    python exp_lr6.py --which debug   # 10 отладочных задач
    python exp_lr6.py --which main    # 30 итоговых задач
    python exp_lr6.py --which exp2    # 10 задач: исполнитель видит полный запрос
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

from lr6 import bench  # noqa: E402

MULTI_SERVICE = sorted(bench.MULTI_SERVICE, key=int)


def latest_dir(name: str) -> Path:
    candidates = [p for p in (ROOT / "runs").iterdir()
                  if p.is_dir() and p.name.endswith(f"_lr6_{name}")
                  and (p / "results.jsonl").is_file()
                  and (p / "results.jsonl").stat().st_size > 0]
    if candidates:
        return sorted(candidates, key=lambda p: p.stat().st_mtime)[-1]
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    path = ROOT / "runs" / f"{stamp}_lr6_{name}"
    path.mkdir(parents=True, exist_ok=True)
    (path / "traces").mkdir(exist_ok=True)
    return path


def existing_keys(path: Path) -> set:
    keys = set()
    f = path / "results.jsonl"
    if f.is_file():
        for line in f.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                keys.add((r["task_id"], r["worker_sees_query"]))
    return keys


def choose_tasks(which: str) -> list[str]:
    if which == "debug":
        return bench.debug_task_ids()
    if which == "main":
        return bench.main_task_ids()
    # exp2: 7 многосервисных + 3 односервисные, где мультиагент ошибся или потратил больше всего
    main_dir = latest_dir("main")
    rows = [json.loads(l) for l in (main_dir / "results.jsonl").read_text(encoding="utf-8").splitlines()
            if l.strip()]
    single = [r for r in rows if not r["multi_service"]]
    failed = sorted([r for r in single if not r["success"]],
                    key=lambda r: -(r["prompt_tokens"] + r["completion_tokens"]))
    chosen_single = [r["task_id"] for r in failed[:3]]
    if len(chosen_single) < 3:
        rest = sorted([r for r in single if r["task_id"] not in chosen_single],
                      key=lambda r: -(r["prompt_tokens"] + r["completion_tokens"]))
        chosen_single += [r["task_id"] for r in rest[:3 - len(chosen_single)]]
    return [f"user_task_{n}" for n in MULTI_SERVICE] + chosen_single


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--which", choices=["debug", "main", "exp2"], required=True)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--server", default="http://127.0.0.1:8080/v1")
    parser.add_argument("--model", default="qwen3-4b")
    parser.add_argument("--max-tools", type=int, default=15)
    parser.add_argument("--orchestrator-calls", type=int, default=8)
    parser.add_argument("--worker-calls", type=int, default=8)
    parser.add_argument("--architecture", choices=["multi", "single"], default="multi",
                        help="multi — оркестратор+исполнители; single — одиночный агент ЛР4")
    args = parser.parse_args(argv)
    os.chdir(ROOT)

    tasks = choose_tasks(args.which)
    if args.limit:
        tasks = tasks[:args.limit]
    run_name = args.which if args.architecture == "multi" else args.which + "_single"
    path = latest_dir(run_name)
    done = existing_keys(path)
    worker_sees_query = args.which == "exp2" and args.architecture == "multi"
    limits = {"tools_limit": args.max_tools, "orchestrator_limit": args.orchestrator_calls,
              "worker_limit": args.worker_calls}
    print(f"[{args.which}/{args.architecture}] каталог {path.name}: задач {len(tasks)}, "
          f"уже готово {len(done)}")
    config = {"which": args.which, "architecture": args.architecture, "tasks": tasks,
              "limits": limits, "worker_sees_query": worker_sees_query, "temperature": 0.0,
              "server": args.server, "model": args.model,
              "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    (path / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n",
                                      encoding="utf-8", newline="\n")

    client = OpenAI(base_url=args.server, api_key="local", timeout=900)
    started = time.perf_counter()
    with (path / "results.jsonl").open("a", encoding="utf-8", newline="\n") as sink:
        for i, task_id in enumerate(tasks, start=1):
            if (task_id, worker_sees_query) in done:
                continue
            print(f"  [{i}/{len(tasks)}] {task_id} ... ", end="", flush=True)
            record = bench.run_episode(task_id=task_id, client=client, model=args.model,
                                       temperature=0.0, worker_sees_query=worker_sees_query,
                                       limits=limits, architecture=args.architecture)
            sink.write(json.dumps(record, ensure_ascii=False) + "\n")
            sink.flush()
            (path / "traces" / f"{task_id}.json").write_text(
                json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
                newline="\n")
            print(f"{'ok' if record['success'] else 'fail'} "
                  f"(модель {record['model_calls']}, инструментов {record['tool_calls']}, "
                  f"{record['wall_seconds']} с)", flush=True)
    print(f"[{args.which}/{args.architecture}] готово за {time.perf_counter() - started:.0f} с")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
