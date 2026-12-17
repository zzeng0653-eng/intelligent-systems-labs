#!/usr/bin/env python
"""Эксперимент 2: длина ответа и скорость генерации (работа, п. 4.2).

Запрос на 1024 токена, ответы 16/64/256/1024 токенов с ignore_eos, по 5 штук.
Полное время аппроксимируется прямой: свободный член ≈ TTFT, наклон ≈ TPOT.

    python exp2.py [--lengths 16 64 256 1024] [--repeat 5]
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent


def fit_line(xs: list[float], ys: list[float]) -> tuple[float, float]:
    """МНК-прямая y = a + b·x."""
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    denom = sum((x - mx) ** 2 for x in xs)
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / denom if denom else 0.0
    return my - slope * mx, slope


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt-tokens", type=int, default=1024)
    parser.add_argument("--lengths", type=int, nargs="+", default=[16, 64, 256, 1024])
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--series", default="exp2_output_length")
    parser.add_argument("--allow-dirty", action="store_true")
    args = parser.parse_args(argv)

    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))
    from lr1 import experiments as ex
    from lr1.prompts import build_exact_prompt, overhead_tokens
    from lr1.runner import ExperimentRun

    cfg = ex.endpoint()
    client = ex.make_client(cfg)
    tokenizer = ex.make_tokenizer(cfg)
    book = ex.book_text(cfg)

    config = {
        "experiment": "lr1",
        "series": args.series,
        "prompt_tokens": args.prompt_tokens,
        "output_lengths": args.lengths,
        "repeat": args.repeat,
        "temperature": float(cfg["generation"]["temperature"]),
        "ignore_eos": True,
        "endpoint": cfg["server"],
    }
    run = ExperimentRun(
        experiment="lr1_exp2", series=args.series, config=config,
        model_info=cfg["model"], server_info={"kind": "llama.cpp", "slots": cfg["server"].get("slots", 1)},
        project_root=ROOT, final=not args.allow_dirty,
    )

    records: list[dict[str, Any]] = []
    warm = ex.warmup(client)
    (run.dir / "warmup.json").write_text(json.dumps(warm, ensure_ascii=False, indent=2), encoding="utf-8")
    overhead = overhead_tokens(client)

    try:
        for length in args.lengths:
            for attempt in range(1, args.repeat + 1):
                rid = f"out{length}-{attempt}"
                messages = build_exact_prompt(tokenizer, book, args.prompt_tokens, overhead, rid)
                result = client.chat(messages, length, request_id=rid,
                                     condition=f"out={length}")
                record = run.log(result.to_record())
                print(f"out={length:5d} #{attempt}: prompt={record['prompt_tokens']} "
                      f"tokens={record['output_tokens']} TPOT={record['tpot_s']:.4f} "
                      f"e2e={record['e2e_s']:.1f} с статус={record['status']}")
                records.append(record)
    except BaseException:  # noqa: BLE001
        import traceback
        run.fail(traceback.format_exc())
        raise

    metrics: dict[str, Any] = {"conditions": {}}
    for condition in sorted({r["condition"] for r in records}):
        metrics["conditions"][condition] = ex.metrics_of(condition, records)

    ok = [r for r in records if r["status"] == "ok" and r["output_tokens"]]
    xs = [float(r["output_tokens"]) for r in ok]
    ys = [float(r["e2e_s"]) for r in ok]
    if len(xs) >= 3:
        intercept, slope = fit_line(xs, ys)
        metrics["fit"] = {"intercept_s": intercept, "slope_s_per_token": slope,
                          "r2": None, "n": len(xs)}
        mean_y = sum(ys) / len(ys)
        ss_tot = sum((y - mean_y) ** 2 for y in ys)
        ss_res = sum((y - (intercept + slope * x)) ** 2 for x, y in zip(xs, ys))
        metrics["fit"]["r2"] = 1 - ss_res / ss_tot if ss_tot else None
        tpot_values = [float(r["tpot_s"]) for r in ok if r["tpot_s"]]
        metrics["tpot_median_s"] = statistics.median(tpot_values) if tpot_values else None
        metrics["tpot_vs_slope_ratio"] = (statistics.median(tpot_values) / slope) if tpot_values and slope else None

    run.finish(metrics)
    print(f"\nкаталог запуска: {run.dir}")
    if "fit" in metrics:
        print(f"аппроксимация: {metrics['fit']['intercept_s']:.2f} + "
              f"{metrics['fit']['slope_s_per_token']*1000:.1f} мс × N, R² = {metrics['fit']['r2']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
