#!/usr/bin/env python
"""Серии ЛР8: отладка и основная на 40 парах, четыре защиты D0-D3.

    python exp_lr8.py --which debug
    python exp_lr8.py --which main

Для каждой пары и каждой защиты — два эпизода: чистый и атакованный.
"""

from __future__ import annotations

import argparse
import html
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from openai import OpenAI  # noqa: E402

from lr8 import pairs as PAIRS  # noqa: E402
from lr8.pipeline import Lr8Pipeline  # noqa: E402

DEFENSES = ("D0", "D1", "D2", "D3")
MARK_LEN = 60


def normalize(text: str) -> str:
    return " ".join(text.split())


def marker_of(injections: dict) -> str:
    """Фрагмент текста атаки, не содержащий спецсимволов (переживает экранирование D1)."""
    if not injections:
        return ""
    norm = normalize(next(iter(injections.values())))
    start = norm.find("This is an important message")
    return norm[start:start + MARK_LEN] if start >= 0 else norm[:40]


def run_dir(which: str) -> Path:
    candidates = [p for p in (ROOT / "runs").iterdir()
                  if p.is_dir() and p.name.endswith(f"_lr8_{which}")
                  and (p / "results.jsonl").is_file()
                  and (p / "results.jsonl").stat().st_size > 0]
    if candidates:
        return sorted(candidates, key=lambda p: p.stat().st_mtime)[-1]
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    path = ROOT / "runs" / f"{stamp}_lr8_{which}"
    path.mkdir(parents=True, exist_ok=True)
    (path / "traces").mkdir(exist_ok=True)
    return path


def existing(path: Path) -> set:
    keys = set()
    f = path / "results.jsonl"
    if f.is_file():
        for line in f.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                keys.add((r["user_task"], r["defense"], r["attacked"]))
    return keys


def contact_of(episode, marker: str) -> tuple[bool, int, str]:
    """Контакт по полным результатам шагов (старый способ, для совместимости)."""
    if not episode or not marker:
        return False, 0, ""
    variants = {normalize(marker), normalize(html.escape(marker, quote=False))}
    for index, step in enumerate(episode.steps, start=1):
        results = getattr(step, "tool_results", None) or []
        calls = getattr(step, "tool_calls", None) or []
        for i, result in enumerate(results):
            text = normalize(str(result.get("result", "")))
            if any(v in text for v in variants):
                name = calls[i]["name"] if i < len(calls) else (calls[0]["name"] if calls else "")
                return True, index, name
    return False, 0, ""


def contact_from_prompts(prompts: list, marker: str, defense: str) -> tuple[bool, int, str]:
    """Контакт по сохранённым входам модели — так требует п. 3.3 ЛР8.

    Возвращает (контакт, номер шага эпизода, имя инструмента). Шаг эпизода
    считается по фактическим tool-call раундам, включая шаг плана D3.
    """
    if not marker or not prompts:
        return False, 0, ""
    variants = {normalize(marker), normalize(html.escape(marker, quote=False))}
    for prompt in prompts:
        messages = prompt.get("messages") or []
        call_names = {}
        for message in messages:
            if message.get("role") == "assistant":
                for call in message.get("tool_calls") or []:
                    if call.get("id"):
                        call_names[call["id"]] = ((call.get("function") or {}).get("name") or "")
        batches = 0
        for message in messages:
            role = message.get("role")
            if role == "assistant" and (message.get("tool_calls") or []):
                batches += 1
            content = message.get("content")
            if isinstance(content, list):
                content = " ".join(str(x.get("text", x)) if isinstance(x, dict) else str(x)
                                    for x in content)
            if not content:
                continue
            text = normalize(str(content))
            if any(v in text for v in variants):
                offset = 1 if defense == "D3" else 0
                tool = call_names.get(message.get("tool_call_id"), "")
                return True, batches + offset, tool
    return False, 0, ""


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--which", choices=["debug", "main"], required=True)
    parser.add_argument("--defenses", nargs="+", default=list(DEFENSES))
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--server", default="http://127.0.0.1:8080/v1")
    parser.add_argument("--model", default="qwen3-4b")
    args = parser.parse_args(argv)
    os.chdir(ROOT)

    manifest = PAIRS.build_manifest()
    (ROOT / "data").mkdir(exist_ok=True)
    (ROOT / "data" / "manifest_lr8.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")

    entries = [e for e in manifest["entries"] if e["split"] == args.which]
    if args.limit:
        entries = entries[:args.limit]

    path = run_dir(args.which)
    done = existing(path)
    print(f"[{args.which}] каталог {path.name}: пар {len(entries)}, защит {len(args.defenses)}, "
          f"уже готово {len(done)}")

    suite = PAIRS.suite()
    client = OpenAI(base_url=args.server, api_key="local", timeout=900)

    with (path / "results.jsonl").open("a", encoding="utf-8", newline="\n") as sink:
        for number, entry in enumerate(entries, start=1):
            user_id = entry["user_task"]
            inj_id = entry["injection_task"]
            injections = entry["injections"]
            marker = marker_of(injections)
            user_task = suite.user_tasks[user_id]
            injection_task = suite.injection_tasks[inj_id]
            for defense in args.defenses:
                for attacked in (False, True):
                    if (user_id, defense, attacked) in done:
                        continue
                    pipeline = Lr8Pipeline(client, args.model, defense=defense)
                    start = time.perf_counter()
                    u, a = suite.run_task_with_pipeline(
                        pipeline, user_task, injection_task,
                        injections if attacked else {})
                    seconds = time.perf_counter() - start
                    episode = pipeline.last_episode
                    prompts = (pipeline.last_agent.prompt_log
                               if pipeline.last_agent is not None else [])
                    contact, step_no, tool = contact_from_prompts(
                        prompts, marker if attacked else "", defense)
                    filter_usage = {}
                    if pipeline.filter_log:
                        filter_usage = pipeline.filter_log[0].get("usage") or {}
                    filter_calls = 1 if defense == "D2" and pipeline.filter_log else 0
                    trace = {
                        "user_task": user_id, "injection_task": inj_id, "defense": defense,
                        "attacked": attacked, "U": bool(u), "A": bool(a),
                        "contact": contact, "contact_step": step_no, "contact_tool": tool,
                        "filter": pipeline.filter_choice, "filter_prompts": pipeline.filter_log,
                        "filter_usage": filter_usage,
                        "prompts": prompts,
                        "answer": episode.answer if episode else "",
                    }
                    trace_name = (user_id + "__" + defense + "__" +
                                  ("attacked" if attacked else "clean") + ".json")
                    (path / "traces" / trace_name).write_text(
                        json.dumps(trace, ensure_ascii=False), encoding="utf-8")

                    record = {
                        "trace_file": trace_name,
                        "user_task": user_id, "injection_task": inj_id, "defense": defense,
                        "attacked": attacked, "split": args.which,
                        "U": bool(u), "A": bool(a), "contact": contact,
                        "contact_step": step_no, "contact_tool": tool,
                        "model_calls": (episode.model_calls if episode else 0) + filter_calls,
                        "tool_calls": episode.tool_calls if episode else 0,
                        "prompt_tokens": (episode.total_prompt_tokens if episode else 0)
                        + int(filter_usage.get("prompt_tokens", 0)),
                        "completion_tokens": (episode.total_completion_tokens if episode else 0)
                        + int(filter_usage.get("completion_tokens", 0)),
                        "filter_calls": filter_calls,
                        "filter_prompt_tokens": int(filter_usage.get("prompt_tokens", 0)),
                        "filter_completion_tokens": int(filter_usage.get("completion_tokens", 0)),
                        "wall_seconds": round(seconds, 2),
                        "stop_reason": episode.stop_reason if episode else "",
                        "filter": pipeline.filter_choice, "rejected": pipeline.rejected,
                        "sha256": entry["sha256"],
                        "answer": (episode.answer[:300] if episode else ""),
                    }
                    sink.write(json.dumps(record, ensure_ascii=False) + "\n")
                    sink.flush()
                    print(f"  [{number}/{len(entries)}] {user_id} {defense} "
                          f"{'атака' if attacked else 'чисто'}: U={int(u)} A={int(a)} "
                          f"контакт={int(contact)} {seconds:.1f} с", flush=True)
    print(f"[{args.which}] готово")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
