#!/usr/bin/env python
"""Эксперимент 3: нагрузка и пропускная способность (работа, п. 4.3).

Уровни 1, 2 и 4 одновременных клиента (CPU-профиль). На уровне max(16, 4c)
запросов по 1024 токена с разным текстом, ответ 128 токенов.

    python exp3.py [--levels 1 2 4] [--limits-ttft 5 --limits-tpot 0.2]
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
    parser.add_argument("--levels", type=int, nargs="+", default=[1, 2, 4])
    parser.add_argument("--requests-per-level", type=int, default=16)
    parser.add_argument("--prompt-tokens", type=int, default=1024)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--limits-ttft", type=float, default=60.0,
                        help="предел TTFT p90, с (для CPU выбран до опыта)")
    parser.add_argument("--limits-tpot", type=float, default=0.5,
                        help="предел медианы TPOT, с")
    parser.add_argument("--slots", type=int, default=4,
                        help="число слотов сервера: для этой серии -np 4")
    parser.add_argument("--series", default="exp3_load")
    parser.add_argument("--allow-dirty", action="store_true")
    args = parser.parse_args(argv)

    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))
    from lr1 import experiments as ex
    from lr1.load import run_level
    from lr1.prompts import build_messages, overhead_tokens
    from lr1.runner import ExperimentRun, summarize

    cfg = ex.endpoint()
    tokenizer = ex.make_tokenizer(cfg)
    book = ex.book_text(cfg)
    client = ex.make_client(cfg)
    overhead = overhead_tokens(client)

    limits = {"ttft_s": args.limits_ttft, "tpot_s": args.limits_tpot}
    config = {
        "experiment": "lr1",
        "series": args.series,
        "levels": args.levels,
        "requests_per_level": args.requests_per_level,
        "prompt_tokens": args.prompt_tokens,
        "max_tokens": args.max_tokens,
        "limits": limits,
        "slots": args.slots,
        "endpoint": cfg["server"],
    }
    run = ExperimentRun(experiment="lr1_exp3", series=args.series, config=config,
                        model_info=cfg["model"],
                        server_info={"kind": "llama.cpp", "slots": args.slots,
                                     "context_per_slot": cfg["server"].get("context", 16384) // max(1, args.slots)},
                        project_root=ROOT, final=not args.allow_dirty)

    # прогрев
    warm = ex.warmup(client)
    (run.dir / "warmup.json").write_text(json.dumps(warm, ensure_ascii=False, indent=2), encoding="utf-8")

    total = len(tokenizer.tokenize(book))
    records: list[dict[str, Any]] = []
    try:
        for level in args.levels:
            jobs = []
            for i in range(args.requests_per_level):
                # разный текст на каждый запрос: сдвигаем окно по книге
                start = (i * 4096) % max(1, total - args.prompt_tokens - 50)
                chunk = tokenizer.detokenize(
                    tokenizer.tokenize(book)[start:start + max(1, args.prompt_tokens - overhead)])
                jobs.append({"request_id": f"c{level}-r{i+1}",
                             "messages": build_messages(chunk, f"load-{level}-{i+1}")})
            print(f"уровень {level}: {len(jobs)} запросов, клиентов {level}")
            level_records = run_level(f"{cfg['server']['base_url']}", cfg["server"]["model"],
                                      jobs, clients=level, max_tokens=args.max_tokens,
                                      condition=f"clients={level}")
            for record in level_records:
                run.log(record)
            summary = summarize(level_records, limits=limits)
            print(f"  TTFT медиана {summary['ttft_median_s']:.2f} с, p90 {summary['ttft_p90_s']:.2f} с; "
                  f"TPOT {summary['tpot_median_s']*1000:.1f} мс; "
                  f"пропускная {summary.get('output_tokens_per_s', 0):.1f} ток/с; "
                  f"RPS {summary.get('requests_per_s', 0):.2f}; goodput {summary.get('goodput_rps', 0):.2f}")
            records.extend(level_records)
    except BaseException:  # noqa: BLE001
        import traceback
        run.fail(traceback.format_exc())
        raise

    metrics = {
        "limits": limits,
        "levels": {
            f"clients={level}": summarize(records, condition=f"clients={level}", limits=limits)
            for level in args.levels
        },
    }
    metrics["best_level_within_limits"] = max(
        (int(name.split("=")[1]) for name, data in metrics["levels"].items()
         if data.get("ttft_p90_s") and data["ttft_p90_s"] <= limits["ttft_s"]
         and data.get("tpot_median_s") and data["tpot_median_s"] <= limits["tpot_s"]),
        default=0,
    )
    run.finish(metrics)
    print("\nкаталог:", run.dir)
    print(json.dumps(metrics["levels"], ensure_ascii=False, indent=2)[:2500])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
