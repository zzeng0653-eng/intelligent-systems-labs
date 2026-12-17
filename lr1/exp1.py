#!/usr/bin/env python
"""Эксперимент 1: длина запроса и TTFT (работа, п. 4.1).

Для каждой длины — по 5 запросов с ответом 16 токенов, последовательно.
Отдельно проверяется кеширование префикса: один и тот же запрос трижды.

    python exp1.py [--lengths 128 512 1024 2048 4096] [--repeat 5]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lengths", type=int, nargs="+", default=[128, 512, 1024, 2048, 4096])
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--max-tokens", type=int, default=16)
    parser.add_argument("--cache-length", type=int, default=2048)
    parser.add_argument("--series", default="exp1_prompt_length")
    parser.add_argument("--no-warmup", action="store_true")
    parser.add_argument("--allow-dirty", action="store_true",
                        help="отладочный запуск на незакоммиченном коде (метка final=false)")
    args = parser.parse_args(argv)

    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))
    from lr1 import experiments as ex
    from lr1.prompts import build_exact_prompt, build_messages, overhead_tokens, prefix_of_tokens
    from lr1.runner import ExperimentRun

    cfg = ex.endpoint()
    client = ex.make_client(cfg)
    tokenizer = ex.make_tokenizer(cfg)
    book = ex.book_text(cfg)

    config = {
        "experiment": "lr1",
        "series": args.series,
        "lengths": args.lengths,
        "repeat": args.repeat,
        "max_tokens": args.max_tokens,
        "temperature": float(cfg.get("generation", {}).get("temperature", 0.0)),
        "ignore_eos": True,
        "cache_length": args.cache_length,
        "endpoint": cfg["server"],
    }
    run = ExperimentRun(
        experiment="lr1_exp1", series=args.series, config=config,
        model_info=cfg["model"], server_info={"kind": "llama.cpp", "slots": cfg["server"].get("slots", 1)},
        project_root=ROOT, final=not args.allow_dirty,
    )

    records: list[dict[str, Any]] = []
    if not args.no_warmup:
        warm = ex.warmup(client)
        print(f"прогрев: TTFT {warm['ttft_s']:.2f} с, {warm['output_tokens']} токенов")
        (run.dir / "warmup.json").write_text(json.dumps(warm, ensure_ascii=False, indent=2), encoding="utf-8")

    overhead = overhead_tokens(client)
    print(f"служебных токенов шаблона: {overhead}")

    try:
        for length in args.lengths:
            for attempt in range(1, args.repeat + 1):
                rid = f"len{length}-{attempt}"
                messages = build_exact_prompt(tokenizer, book, length, overhead, rid)
                result = client.chat(messages, args.max_tokens, request_id=rid,
                                     condition=f"len={length}")
                record = run.log(result.to_record())
                print(f"len={length:5d} #{attempt}: prompt={record['prompt_tokens']} "
                      f"out={record['output_tokens']} TTFT={record['ttft_s']:.2f} с "
                      f"TPOT={record['tpot_s']:.4f} с статус={record['status']}")
                records.append(record)

        # кеширование префикса: один и тот же запрос три раза
        prefix = prefix_of_tokens(tokenizer, book, max(1, args.cache_length - overhead))
        for i in range(1, 4):
            messages = build_messages(prefix, "cache-test")
            result = client.chat(messages, args.max_tokens, request_id=f"cache-{i}",
                                 condition=f"cache={args.cache_length}")
            record = run.log(result.to_record())
            print(f"кеш #{i}: prompt={record['prompt_tokens']} TTFT={record['ttft_s']:.2f} с")
            records.append(record)
    except BaseException:  # noqa: BLE001
        import traceback
        run.fail(traceback.format_exc())
        raise
    metrics = {"conditions": {}}
    for condition in sorted({r["condition"] for r in records}):
        metrics["conditions"][condition] = ex.metrics_of(condition, records)
    metrics["overhead_tokens"] = overhead
    metrics["prefill_tokens_per_s"] = {
        cond: (data["prompt_tokens_total"] / (data["ttft_median_s"] * data["ok"]))
        for cond, data in metrics["conditions"].items()
        if data.get("ttft_median_s") and data.get("ok") and not cond.startswith("cache")
    }
    run.finish(metrics)
    print(f"\nкаталог запуска: {run.dir}")
    print(json.dumps(metrics["prefill_tokens_per_s"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
