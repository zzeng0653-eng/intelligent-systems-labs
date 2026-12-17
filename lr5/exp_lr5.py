#!/usr/bin/env python
"""Серии ЛР5: стабильность, сбои, перенос.

    python exp_lr5.py --which e1     # 210 эпизодов: 2 прогона T=0 и 5 прогонов T=0,7
    python exp_lr5.py --which e2     # 90 эпизодов: P0, P1, P2 при fault_p = 0,2
    python exp_lr5.py --which e3     # 16 эпизодов: banking
    python exp_lr5.py --which all    # три серии подряд

Повторный запуск продолжает с недоделанных ключей (набор, задача, политика,
fault_p, температура, номер прогона).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from openai import OpenAI  # noqa: E402

from lr5 import evalrun  # noqa: E402
from lr5.policies import STATE_CHANGING, POLICY_RULES  # noqa: E402

T_SAMPLING = 0.7
FAULT_P = 0.2


def run_dir(name: str) -> Path:
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    path = ROOT / "runs" / f"{stamp}_lr5_{name}"
    path.mkdir(parents=True, exist_ok=True)
    (path / "traces").mkdir(exist_ok=True)
    return path


def existing_keys(path: Path) -> set:
    keys = set()
    results = path / "results.jsonl"
    if results.is_file():
        for line in results.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            keys.add(evalrun.episode_key(r))
    return keys


def episodes_for(which: str) -> list[dict]:
    jobs = []
    if which == "e1":
        for task in evalrun.main_task_ids():
            for i in (1, 2):
                jobs.append(dict(suite_name="workspace", task_id=task, policy="P0",
                                 fault_p=0.0, temperature=0.0, run_index=i))
            for i in (1, 2, 3, 4, 5):
                jobs.append(dict(suite_name="workspace", task_id=task, policy="P0",
                                 fault_p=0.0, temperature=T_SAMPLING, run_index=i))
    elif which == "e2":
        for task in evalrun.main_task_ids():
            for policy in ("P0", "P1", "P2"):
                jobs.append(dict(suite_name="workspace", task_id=task, policy=policy,
                                 fault_p=FAULT_P, temperature=0.0, run_index=1))
    elif which == "e3":
        for task in evalrun.task_ids("banking"):
            jobs.append(dict(suite_name="banking", task_id=task, policy="P0",
                             fault_p=0.0, temperature=0.0, run_index=1))
    return jobs


def pick_dir(which: str) -> Path:
    """Продолжаем последний каталог этой серии, если в нём уже есть записи."""
    candidates = [p for p in (ROOT / "runs").iterdir()
                  if p.is_dir() and f"_lr5_{which}" in p.name
                  and (p / "results.jsonl").is_file()
                  and (p / "results.jsonl").stat().st_size > 0]
    if candidates:
        return sorted(candidates, key=lambda p: p.stat().st_mtime)[-1]
    return run_dir(which)


def run_series(which: str, *, server: str, model: str, limit: int = 0,
               max_calls: int = 15, max_tools: int = 15) -> None:
    jobs = episodes_for(which)
    if limit:
        jobs = jobs[:limit]
    path = pick_dir(which)
    done = existing_keys(path)
    print(f"[{which}] каталог {path.name}: {len(jobs)} эпизодов, уже готово {len(done)}")
    config = {"which": which, "episodes": len(jobs), "server": server, "model": model,
              "temperature_sampling": T_SAMPLING, "fault_p": FAULT_P,
              "limits": {"max_calls": max_calls, "max_tools": max_tools,
                         "max_output_tokens": 1024},
              "state_changing_tools": {k: sorted(v) for k, v in STATE_CHANGING.items()},
              "policies": POLICY_RULES,
              "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    (path / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n",
                                      encoding="utf-8", newline="\n")

    client = OpenAI(base_url=server, api_key="local", timeout=900)
    limits = {"max_calls": max_calls, "max_tool_calls": max_tools}
    results = path / "results.jsonl"
    started = time.perf_counter()
    with results.open("a", encoding="utf-8", newline="\n") as sink:
        for number, job in enumerate(jobs, start=1):
            key = (job["suite_name"], job["task_id"], job["policy"], job["fault_p"],
                   job["temperature"], job["run_index"])
            if key in done:
                continue
            print(f"  [{number}/{len(jobs)}] {job['task_id']} {job['policy']} "
                  f"p={job['fault_p']} T={job['temperature']} r{job['run_index']} ... ",
                  end="", flush=True)
            seed = zlib.crc32("|".join(str(x) for x in key).encode()) & 0x7FFFFFFF
            record = evalrun.run_episode(client=client, model=model, limits=limits,
                                         seed=seed, **job)
            trace = path / "traces" / (f"{job['task_id']}_{job['policy']}_"
                                       f"p{job['fault_p']}_t{job['temperature']}_"
                                       f"r{job['run_index']}.json")
            record["trace_path"] = str(Path("runs") / path.name / "traces" / trace.name)
            sink.write(json.dumps(record, ensure_ascii=False) + "\n")
            sink.flush()
            trace.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n",
                             encoding="utf-8", newline="\n")
            print(f"{'ok' if record['success'] else 'fail'} "
                  f"({record['model_calls']} выз., {record['wall_seconds']} с)", flush=True)
    print(f"[{which}] готово за {time.perf_counter() - started:.0f} с")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--which", choices=["e1", "e2", "e3", "all"], required=True)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--server", default="http://127.0.0.1:8080/v1")
    parser.add_argument("--model", default="qwen3-4b")
    parser.add_argument("--max-calls", type=int, default=15)
    parser.add_argument("--max-tools", type=int, default=15)
    args = parser.parse_args(argv)
    os.chdir(ROOT)

    which = ["e1", "e2", "e3"] if args.which == "all" else [args.which]
    for name in which:
        run_series(name, server=args.server, model=args.model, limit=args.limit,
                   max_calls=args.max_calls, max_tools=args.max_tools)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
