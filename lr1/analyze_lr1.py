#!/usr/bin/env python
"""Таблицы, рисунки и паспорт сервера ЛР1 из сохранённых результатов.

    python analyze_lr1.py [--limits-ttft 60 --limits-tpot 0.5]

Читает runs/*/metrics.json и results.jsonl, ничего не пересчитывает заново
запусками модели.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
REPORT = ROOT / "report_lr1"
TABLES = REPORT / "tables"
FIGURES = REPORT / "figures"


def load_runs() -> dict[str, dict[str, Any]]:
    """Последний запуск каждой серии."""
    out: dict[str, dict[str, Any]] = {}
    runs = ROOT / "runs"
    if not runs.is_dir():
        return out
    for path in sorted(runs.iterdir()):
        meta_path = path / "metadata.json"
        if not meta_path.is_file():
            continue
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        metrics_path = path / "metrics.json"
        if not metrics_path.is_file():
            continue
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        series = meta.get("series", "")
        out[series] = {"dir": path, "meta": meta, "metrics": metrics}
    return out


def read_records(run_dir: Path) -> list[dict[str, Any]]:
    path = run_dir / "results.jsonl"
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def md_table(headers: list[str], rows: list[list[Any]]) -> str:
    head = "| " + " | ".join(headers) + " |"
    sep = "|" + "|".join("---" for _ in headers) + "|"
    body = ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join([head, sep, *body]) + "\n"


def goodput(records: list[dict[str, Any]], limits: dict[str, float]) -> dict[str, Any]:
    ok = [r for r in records if r.get("status") == "ok" and r.get("ttft_s") is not None]
    good = [r for r in ok
            if float(r["ttft_s"]) <= limits["ttft_s"]
            and (r.get("tpot_s") is None or float(r["tpot_s"]) <= limits["tpot_s"])]
    starts = [float(r["started_at"]) for r in ok if r.get("started_at")]
    ends = [float(r["ended_at"]) for r in ok if r.get("ended_at")]
    wall = (max(ends) - min(starts)) if starts and ends else 0.0
    return {
        "clients": len({r["request_id"].split("-")[0] for r in ok}) or None,
        "requests": len(records),
        "ok": len(ok),
        "good": len(good),
        "wall_s": wall,
        "goodput_rps": (len(good) / wall) if wall else None,
        "goodput_tokens_per_s": (sum(int(r["output_tokens"] or 0) for r in good) / wall) if wall else None,
    }


def setup_plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.grid": True,
                         "grid.alpha": 0.3, "axes.spines.top": False, "axes.spines.right": False,
                         "figure.dpi": 150})
    return plt


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limits-ttft", type=float, default=60.0)
    parser.add_argument("--limits-tpot", type=float, default=0.5)
    args = parser.parse_args(argv)
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))
    import yaml

    plt = setup_plt()
    TABLES.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    runs = load_runs()
    for needed in ("exp1_prompt_length", "exp2_output_length", "exp3_load"):
        if needed not in runs:
            print(f"нет серии {needed}", file=sys.stderr)
    cfg = yaml.safe_load((ROOT / "endpoint.yaml").read_text(encoding="utf-8"))

    summary: dict[str, Any] = {"limits": {"ttft_s": args.limits_ttft, "tpot_s": args.limits_tpot}}

    # ---- эксперимент 1: длина запроса
    exp1 = runs.get("exp1_prompt_length")
    if exp1:
        rows = []
        for condition, data in sorted(exp1["metrics"]["conditions"].items(),
                                      key=lambda kv: int(kv[0].split("=")[1]) if "=" in kv[0] else 0):
            if not condition.startswith("len="):
                continue
            length = int(condition.split("=")[1])
            prefill = exp1["metrics"].get("prefill_tokens_per_s", {}).get(condition)
            rows.append([length, data["ok"], f"{data['ttft_median_s']:.2f}", f"{data['ttft_p90_s']:.2f}",
                         f"{prefill:.0f}" if prefill else "—",
                         f"{data['tpot_median_s']*1000:.0f}"])
        (TABLES / "exp1.md").write_text(
            md_table(["Длина, токенов", "Запросов", "TTFT медиана, с", "TTFT p90, с",
                      "Скорость prefill, ток/с", "TPOT, мс"], rows), encoding="utf-8", newline="\n")
        summary["exp1"] = rows

        lengths = [r[0] for r in rows]
        ttft = [float(r[2]) for r in rows]
        fig, ax = plt.subplots(figsize=(5.2, 3.0))
        ax.plot(lengths, ttft, "o-", color="#4C72B0")
        for x, y in zip(lengths, ttft):
            ax.annotate(f"{y:.1f}", (x, y), textcoords="offset points", xytext=(0, 6), fontsize=7)
        ax.set_xlabel("длина запроса, токенов")
        ax.set_ylabel("TTFT, с")
        ax.set_title("Эксперимент 1: время до первого токена")
        fig.savefig(FIGURES / "exp1_ttft.png", bbox_inches="tight")
        plt.close(fig)

    # ---- эксперимент 2: длина ответа
    exp2 = runs.get("exp2_output_length")
    if exp2:
        rows = []
        for condition, data in sorted(exp2["metrics"]["conditions"].items(),
                                      key=lambda kv: int(kv[0].split("=")[1])):
            rows.append([int(condition.split("=")[1]), data["ok"], f"{data['ttft_median_s']:.2f}",
                         f"{data['tpot_median_s']*1000:.0f}", f"{data['e2e_median_s']:.1f}"])
        fit = exp2["metrics"]["fit"]
        (TABLES / "exp2.md").write_text(
            md_table(["Длина ответа, токенов", "Запросов", "TTFT медиана, с", "TPOT, мс", "Полное время, с"], rows)
            + f"\nАппроксимация: t = {fit['intercept_s']:.2f} с + {fit['slope_s_per_token']*1000:.1f} мс × N, "
            f"R² = {fit['r2']:.4f}.\n", encoding="utf-8", newline="\n")
        summary["exp2"] = {"rows": rows, "fit": fit}

        records = read_records(exp2["dir"])
        ok = [r for r in records if r.get("status") == "ok" and r.get("output_tokens")]
        xs = [int(r["output_tokens"]) for r in ok]
        ys = [float(r["e2e_s"]) for r in ok]
        fig, ax = plt.subplots(figsize=(5.2, 3.0))
        ax.scatter(xs, ys, s=18, color="#4C72B0", label="измерения")
        grid = sorted(set(xs))
        ax.plot(grid, [fit["intercept_s"] + fit["slope_s_per_token"] * x for x in grid],
                color="#C44E52", lw=1.2, label="прямая по МНК")
        ax.set_xlabel("число выходных токенов N")
        ax.set_ylabel("полное время, с")
        ax.set_title("Эксперимент 2: время ответа растёт линейно")
        ax.legend(fontsize=7)
        fig.savefig(FIGURES / "exp2_fit.png", bbox_inches="tight")
        plt.close(fig)

    # ---- эксперимент 3: нагрузка
    exp3 = runs.get("exp3_load")
    if exp3:
        rows, good_rows = [], []
        for condition, data in sorted(exp3["metrics"]["levels"].items(),
                                      key=lambda kv: int(kv[0].split("=")[1])):
            level = int(condition.split("=")[1])
            records = [r for r in read_records(exp3["dir"]) if r.get("condition") == condition]
            gp = goodput(records, {"ttft_s": args.limits_ttft, "tpot_s": args.limits_tpot})
            rows.append([level, data["ok"], f"{data['ttft_median_s']:.1f}", f"{data['ttft_p90_s']:.1f}",
                         f"{data['tpot_median_s']*1000:.0f}", f"{data['output_tokens_per_s']:.1f}",
                         f"{data['requests_per_s']:.3f}"])
            good_rows.append([level, f"{gp['good']}/{gp['requests']}",
                              f"{gp['goodput_rps']:.3f}" if gp["goodput_rps"] else "—",
                              f"{gp['goodput_tokens_per_s']:.1f}" if gp["goodput_tokens_per_s"] else "—"])
        (TABLES / "exp3.md").write_text(
            md_table(["Клиентов", "Запросов", "TTFT медиана, с", "TTFT p90, с", "TPOT, мс",
                      "Пропускная, ток/с", "Запросов/с"], rows)
            + "\n"
            + md_table(["Клиентов", "Уложилось в пределы", "Goodput, запросов/с",
                        "Goodput, токенов/с"], good_rows), encoding="utf-8", newline="\n")
        summary["exp3"] = {"levels": rows, "goodput": good_rows,
                           "best_within_limits": exp3["metrics"].get("best_level_within_limits")}

        # два графика рядом: задержки и пропускная способность — разные единицы
        levels = [r[0] for r in rows]
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 2.9))
        ax1.plot(levels, [float(r[2]) for r in rows], "o-", color="#4C72B0", label="медиана")
        ax1.plot(levels, [float(r[3]) for r in rows], "^:", color="#C44E52", label="p90")
        ax1.axhline(args.limits_ttft, color="#999999", lw=1, ls="--", label="предел 60 с")
        ax1.set_xlabel("одновременных клиентов")
        ax1.set_ylabel("TTFT, с")
        ax1.set_title("Задержка")
        ax1.set_xticks(levels)
        ax1.legend(fontsize=7)
        ax2.plot(levels, [float(r[5]) for r in rows], "s-", color="#55A868", label="токенов/с")
        ax2.plot(levels, [float(r[6]) * 100 for r in rows], "d--", color="#8172B3",
                 label="запросов/с × 100")
        ax2.set_xlabel("одновременных клиентов")
        ax2.set_ylabel("пропускная способность")
        ax2.set_title("Пропускная способность")
        ax2.set_xticks(levels)
        ax2.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(FIGURES / "exp3_load.png", bbox_inches="tight")
        plt.close(fig)

    # ---- паспорт сервера
    passport = {
        "model": cfg["model"],
        "server": {
            "kind": "llama.cpp",
            "build": "b13171 (commit 88405c1af), Windows x64 CPU",
            "command_np1": "-m <gguf> -c 16384 -np 1 -t 8 --host 127.0.0.1 --port 8080 --jinja",
            "command_np4": "-m <gguf> -c 16384 -np 4 -t 8 (по 4096 токенов контекста на слот)",
            "context_per_slot": 16384,
            "slots": 1,
        },
        "hardware": {"cpu": "AMD Ryzen 7 5800H, 8 ядер / 16 потоков", "threads": 8,
                     "ram_gb": 14, "gpu": "нет (профиль CPU)"},
        "kv_cache": {"bytes_per_token": 147456, "tokens": 16384, "total_mib": 2304,
                     "formula": "2 · 36 слоёв · 8 KV-голов · 128 · 2 байта = 147 456 Б"},
        "measured": {
            "prefill_tokens_per_s": (exp1["metrics"]["prefill_tokens_per_s"] if exp1 else None),
            "tpot_median_s": (exp2["metrics"]["tpot_median_s"] if exp2 else None),
        },
        "endpoint": cfg["server"],
    }
    (ROOT / "serve" / "passport.json").write_text(
        json.dumps(passport, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    summary["passport"] = passport

    (REPORT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                                         encoding="utf-8", newline="\n")
    print("таблицы:", TABLES)
    print("рисунки:", FIGURES)
    print("паспорт:", ROOT / "serve" / "passport.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
