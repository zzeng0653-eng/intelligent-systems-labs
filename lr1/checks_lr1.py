#!/usr/bin/env python
"""Проверки перед опытами ЛР1 (работа, п. 3.4).

    python checks_lr1.py [--log serve/llama-np1.log] [--context 16384]

Первая проверка не требует сервера, остальные обращаются к запущенному серверу.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
KV_BYTES_PER_TOKEN = 2 * 36 * 8 * 128 * 2  # 2 · n_layer · n_kv · d_head · 2 байта = 147 456


def check_metric_arithmetic() -> str:
    from lr1.client import check_metric_arithmetic as calc
    values = calc(t0=0.0, t1=0.4, t_end=2.4, n=101)
    assert abs(values["ttft_s"] - 0.4) < 1e-9, values
    assert abs(values["tpot_s"] - 0.020) < 1e-9, values
    return "TTFT = 400 мс, TPOT = 20 мс при t0=0, t1=0,4 с, tN=2,4 с, N=101"


def check_exact_length(client) -> str:
    from lr1.prompts import build_messages
    messages = build_messages("Of the 32,441 appendix samples 16 were positive.", "check-64")
    result = client.chat(messages, 64, request_id="check-64", condition="check", ignore_eos=True)
    assert result.output_tokens == 64, f"получено {result.output_tokens} токенов, ожидалось 64"
    return f"max_tokens=64 с ignore_eos вернул ровно {result.output_tokens} токенов"


def check_repeatability(client) -> str:
    from lr1.prompts import build_messages
    messages = build_messages("The UK prevalence of vCJD is about 1 in 2000.", "check-rep")
    first = client.chat(messages, 32, request_id="rep-1", condition="check", ignore_eos=True)
    second = client.chat(messages, 32, request_id="rep-2", condition="check", ignore_eos=True)
    same = first.text == second.text
    verdict = "совпали" if same else "НЕ совпали"
    return (f"два одинаковых запроса при temperature=0: тексты {verdict} "
            f"({first.output_tokens} и {second.output_tokens} токенов)")


def check_kv_cache(log_path: Path, context: int) -> str:
    """Ёмкость KV-кеша из журнала × 144 КБ ≈ строка memory breakdown."""
    raw = log_path.read_bytes()
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        text = raw.decode("utf-16")   # PowerShell 5.1 пишет перенаправление в UTF-16
    elif raw[:3] == b"\xef\xbb\xbf":
        text = raw[3:].decode("utf-8", errors="replace")
    else:
        text = raw.decode("utf-8", errors="replace")
    lines = text.splitlines()
    start = next((i for i, line in enumerate(lines) if "memory breakdown" in line), None)
    assert start is not None, f"в журнале нет строки memory breakdown: {log_path}"
    block = " ".join(lines[start:start + 3])
    numbers = [int(n) for n in re.findall(r"\b(\d{3,5})\b", block)]
    expected_mib = context * KV_BYTES_PER_TOKEN / (1024 * 1024)
    matched = [n for n in numbers if abs(n - expected_mib) <= 2]
    assert matched, f"в строке memory breakdown нет {expected_mib:.0f} МиБ: числа {numbers}"
    return (f"{context} токенов × {KV_BYTES_PER_TOKEN} Б = {expected_mib:.0f} МиБ; "
            f"в журнале {matched[0]} МиБ — совпадает")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", default=str(ROOT / "serve" / "llama-np1.log"))
    parser.add_argument("--context", type=int, default=16384)
    args = parser.parse_args(argv)
    import os
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))
    from lr1 import experiments as ex
    client = ex.make_client()

    checks = [
        ("Арифметика метрик на заданных отметках (3.4)", lambda: check_metric_arithmetic()),
        ("Ровно 64 токена при ignore_eos (3.4)", lambda: check_exact_length(client)),
        ("Повторный запрос при temperature=0 (3.4)", lambda: check_repeatability(client)),
        ("Ёмкость KV-кеша из журнала (3.4)", lambda: check_kv_cache(Path(args.log), args.context)),
    ]
    failed = 0
    for name, fn in checks:
        try:
            print(f"[OK]   {name}\n       {fn()}")
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"[FAIL] {name}\n       {type(exc).__name__}: {exc}")
    print(f"\nитог: {len(checks) - failed} из {len(checks)} проверок пройдено")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
