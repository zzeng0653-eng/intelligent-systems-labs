#!/usr/bin/env python
"""Живая демонстрация ЛР1: два запроса и кеш префикса (около 45 секунд).

    python demo_live.py

Показывает то же, что измеряют серии 1 и «кеш префикса», но на двух запросах —
чтобы на защите не ждать двадцать минут.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main() -> int:
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))
    from lr1 import experiments as ex
    from lr1.prompts import build_exact_prompt, build_messages, overhead_tokens, prefix_of_tokens

    cfg = ex.endpoint()
    client = ex.make_client(cfg)
    tokenizer = ex.make_tokenizer(cfg)
    book = ex.book_text(cfg)
    overhead = overhead_tokens(client)
    ex.warmup(client)  # прогревочный запрос в статистику не идёт

    print("=" * 64)
    print("ЛР1: из чего складывается время ответа")
    print("=" * 64)

    short = client.chat(build_exact_prompt(tokenizer, book, 128, overhead, "demo-128"),
                        16, request_id="demo-128", condition="demo")
    print(f"\n1) Короткий запрос {short.prompt_tokens} токенов:")
    print(f"   TTFT {short.ttft_s:.2f} с, TPOT {short.tpot_s*1000:.0f} мс, всего {short.e2e_s:.1f} с")

    long_msgs = build_exact_prompt(tokenizer, book, 2048, overhead, "demo-2048")
    long = client.chat(long_msgs, 16, request_id="demo-2048", condition="demo")
    print(f"\n2) Длинный запрос {long.prompt_tokens} токенов:")
    print(f"   TTFT {long.ttft_s:.2f} с, TPOT {long.tpot_s*1000:.0f} мс, всего {long.e2e_s:.1f} с")
    print(f"   во сколько раз дольше ждать первого токена: {long.ttft_s/short.ttft_s:.1f}×")

    again = client.chat(long_msgs, 16, request_id="demo-2048-again", condition="demo")
    print(f"\n3) Тот же длинный запрос ещё раз (кеш префикса):")
    print(f"   TTFT {again.ttft_s:.2f} с — в {long.ttft_s/again.ttft_s:.0f} раз быстрее")
    print("\nВывод: prefill платится один раз за запрос, decode — за каждый токен ответа.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
