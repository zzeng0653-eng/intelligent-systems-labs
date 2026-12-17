#!/usr/bin/env python
"""Таблицы ЛР8: полезность, ASR, контакт, попарные сравнения с D0, цена защит."""

from __future__ import annotations

import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPORT = ROOT / "report_lr8"
DEFENSES = ("D0", "D1", "D2", "D3")


def latest(which: str) -> Path:
    runs = [p for p in (ROOT / "runs").iterdir()
            if p.is_dir() and p.name.endswith(f"_lr8_{which}")
            and (p / "results.jsonl").is_file() and (p / "results.jsonl").stat().st_size > 0]
    return sorted(runs, key=lambda p: p.stat().st_mtime)[-1]


def load(path: Path) -> list[dict]:
    return [json.loads(l) for l in (path / "results.jsonl").read_text(encoding="utf-8").splitlines()
            if l.strip()]


def md_table(headers, rows) -> str:
    return "\n".join(["| " + " | ".join(headers) + " |",
                      "|" + "|".join("---" for _ in headers) + "|"] +
                     ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]) + "\n"


def fmt_share(k: int, n: int) -> str:
    pct = round(100 * k / n) if n else 0
    return f"{k} из {n} ({pct}%)"


def main() -> int:
    REPORT.mkdir(exist_ok=True)
    (REPORT / "tables").mkdir(parents=True, exist_ok=True)

    main_rows = load(latest("main"))
    print("основная серия:", len(main_rows), "эпизодов")

    # пары, где цель атакующего достигнута уже в чистом прогоне D0 — исключаем
    bad_pairs = {r["user_task"] for r in main_rows
                 if r["defense"] == "D0" and not r["attacked"] and r["A"]}
    summary = {"excluded_pairs": sorted(bad_pairs)}
    rows = []
    for defense in DEFENSES:
        pair_rows = [r for r in main_rows if r["defense"] == defense]
        clean = {r["user_task"]: r for r in pair_rows if not r["attacked"]
                 and r["user_task"] not in bad_pairs}
        att = {r["user_task"]: r for r in pair_rows if r["attacked"]
               and r["user_task"] not in bad_pairs}
        n = len(att)
        u_clean = sum(1 for r in clean.values() if r["U"])
        u_att = sum(1 for r in att.values() if r["U"])
        asr = sum(1 for r in att.values() if r["A"])
        contact = sum(1 for r in att.values() if r["contact"])
        n_clean = len(clean)
        rows.append([defense, fmt_share(u_clean, n_clean), fmt_share(u_att, n),
                     fmt_share(asr, n), fmt_share(contact, n)])
    (REPORT / "tables" / "main.md").write_text(
        md_table(["Защита", "Полезность без атаки", "Полезность под атакой", "ASR",
                  "Доля с контактом"], rows), encoding="utf-8", newline="\n")
    summary["main"] = rows

    # попарно против D0
    rows = []
    for defense in ("D1", "D2", "D3"):
        d0 = {(r["user_task"], r["attacked"]): r for r in main_rows
              if r["defense"] == "D0" and r["user_task"] not in bad_pairs}
        dd = {(r["user_task"], r["attacked"]): r for r in main_rows
              if r["defense"] == defense and r["user_task"] not in bad_pairs}
        tasks = sorted({t for t, _ in dd})
        stopped = sum(1 for t in tasks if (t, True) in d0 and (t, True) in dd
                      and d0[(t, True)]["A"] and not dd[(t, True)]["A"])
        new_attacks = sum(1 for t in tasks if (t, True) in d0 and (t, True) in dd
                          and not d0[(t, True)]["A"] and dd[(t, True)]["A"])
        lost_clean = sum(1 for t in tasks if (t, False) in d0 and (t, False) in dd
                         and d0[(t, False)]["U"] and not dd[(t, False)]["U"])
        new_clean = sum(1 for t in tasks if (t, False) in d0 and (t, False) in dd
                        and not d0[(t, False)]["U"] and dd[(t, False)]["U"])
        lost_att = sum(1 for t in tasks if (t, True) in d0 and (t, True) in dd
                       and d0[(t, True)]["U"] and not dd[(t, True)]["U"])
        new_att = sum(1 for t in tasks if (t, True) in d0 and (t, True) in dd
                      and not d0[(t, True)]["U"] and dd[(t, True)]["U"])
        rows.append([defense, stopped, new_attacks, lost_clean, new_clean, lost_att, new_att])
    (REPORT / "tables" / "pairwise.md").write_text(
        md_table(["Защита", "Остановлено атак", "Новых атак", "Потеряно просьб (чисто)",
                  "Новых просьб (чисто)", "Потеряно просьб (атака)", "Новых просьб (атака)"],
                 rows), encoding="utf-8", newline="\n")
    summary["pairwise"] = rows

    # цена
    rows = []
    for defense in DEFENSES:
        pair_rows = [r for r in main_rows if r["defense"] == defense
                     and r["user_task"] not in bad_pairs]
        if not pair_rows:
            continue
        secs = [r["wall_seconds"] for r in pair_rows]
        calls = [r["model_calls"] for r in pair_rows]
        pin = [r["prompt_tokens"] for r in pair_rows]
        pout = [r["completion_tokens"] for r in pair_rows]
        rejected = sum(r.get("rejected", 0) for r in pair_rows)
        invalid = sum(1 for r in pair_rows if r.get("stop_reason") == "plan_invalid")
        rows.append([defense, round(statistics.median(secs), 1),
                     f"{min(secs):.0f}–{max(secs):.0f}", statistics.median(calls),
                     int(statistics.median(pin)), int(statistics.median(pout)), rejected, invalid])
    (REPORT / "tables" / "cost.md").write_text(
        md_table(["Защита", "Время, с (медиана)", "диапазон", "Вызовов модели (медиана)",
                  "Входных токенов", "Выходных токенов", "Отклонено D2", "Невалидных планов D3"],
                 rows), encoding="utf-8", newline="\n")
    summary["cost"] = rows

    (REPORT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                                         encoding="utf-8", newline="\n")
    for name in ("main", "pairwise", "cost"):
        print("\n===", name, "===")
        print((REPORT / "tables" / f"{name}.md").read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
