#!/usr/bin/env python
"""Проверки перед опытами ЛР2 (работа, п. 3.4).

    python checks_lr2.py [--no-encoder]

Первые три не требуют модели; четвёртая (близость векторов) поднимает
кодировщик и по умолчанию тоже выполняется; --no-encoder её пропускает.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def check_retrieval_metrics() -> str:
    from lr2.evaluate import hit_at_k, recall_at_k, rr_at_k
    retrieved = ["a", "b", "c"]
    relevant = {"c", "z"}  # два релевантных, один найден на третьем месте
    assert hit_at_k(retrieved, {"c", "z"}, 3) == 1.0, "Hit@3 должен быть 1"
    assert abs(recall_at_k(retrieved, relevant, 3) - 0.5) < 1e-9, "Recall@3 должен быть 0,5"
    assert abs(rr_at_k(["a", "b", "c"], {"c"}, 3) - 1 / 3) < 1e-9, "RR@3 должен быть 1/3"
    assert hit_at_k(retrieved, relevant, 1) == 0.0
    assert recall_at_k(retrieved, relevant, 1) == 0.0
    assert rr_at_k(retrieved, relevant, 1) == 0.0
    return "Hit@3=1, Recall@3=0,5, RR@3=1/3; при k=1 все нули"


def check_evidence_passed() -> str:
    from lr2.evaluate import evidence_passed
    claim = {"id": 1, "claim": "x", "evidence": {"42": [{"label": "SUPPORT", "sentences": [2, 3]}]}}
    assert evidence_passed(claim, {"42": [2, 3, 5]}) is True
    assert evidence_passed(claim, {"42": [2]}) is False, "убрали одно предложение — не передано"
    assert evidence_passed(claim, {"43": [2, 3]}) is False, "другой документ"
    return "удаление одного предложения обоснования ловится"


def check_parse_answer() -> str:
    from lr2.evaluate import parse_answer
    passed = {"42": [0, 1, 2]}
    ok, status = parse_answer('{"label": "SUPPORT", "doc_id": "42", "sentences": [1]}', passed)
    assert ok is not None and status == "ok", status
    bad_cases = {
        "неизвестная метка": ('{"label": "MAYBE", "doc_id": null, "sentences": []}', "bad_label"),
        "лишнее поле": ('{"label": "NOINFO", "doc_id": null, "sentences": [], "why": "x"}', "extra_fields"),
        "непереданный документ": ('{"label": "SUPPORT", "doc_id": "77", "sentences": [0]}', "doc_not_passed"),
        "непереданное предложение": ('{"label": "SUPPORT", "doc_id": "42", "sentences": [9]}', "sentence_not_passed"),
        "NOINFO со ссылкой": ('{"label": "NOINFO", "doc_id": "42", "sentences": [0]}', "noinfo_with_reference"),
        "не JSON": ("I think it is SUPPORT", "not_json"),
    }
    for name, (raw, prefix) in bad_cases.items():
        obj, status = parse_answer(raw, passed)
        assert obj is None, f"{name}: должен быть отклонён"
        assert status.startswith(prefix), f"{name}: статус {status}, ожидался {prefix}*"
    return "принят верный ответ, отклонены: " + ", ".join(bad_cases)


def check_vector_similarity() -> str:
    from lr2.index import MODELS
    from sentence_transformers import SentenceTransformer
    import numpy as np

    model_name = "BAAI/bge-small-en-v1.5"
    model = SentenceTransformer(model_name, device="cpu")
    prefix = MODELS[model_name]["query_prefix"]
    text = "Of the 32,441 appendix samples 16 were positive for abnormal PrP."
    q = model.encode([prefix + text], normalize_embeddings=True, convert_to_numpy=True)[0]
    d = model.encode([text], normalize_embeddings=True, convert_to_numpy=True)[0]
    cosine = float(np.dot(q, d))
    # без инструкции тот же текст кодируется одинаково: косинус ровно 1
    plain = float(np.dot(model.encode([text], normalize_embeddings=True, convert_to_numpy=True)[0], d))
    # у BGE инструкция запроса сдвигает вектор, поэтому с ней косинус около 0,95
    assert cosine > 0.9, f"косинус с инструкцией {cosine:.4f}"
    assert plain > 0.9999, f"косинус без инструкции {plain:.6f}"
    return f"косинус с инструкцией запроса = {cosine:.4f}, без инструкции = {plain:.4f}"


CHECKS = [
    ("Метрики поиска на известном примере (3.4)", check_retrieval_metrics),
    ("Проверка «обоснование передано» (3.4)", check_evidence_passed),
    ("Разбор ответа отклоняет плохие ответы (3.4)", check_parse_answer),
]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--with-encoder", action="store_true",
                        help="оставлен для совместимости: кодировщик теперь проверяется по умолчанию")
    parser.add_argument("--no-encoder", action="store_true", help="пропустить проверку кодировщика")
    args = parser.parse_args(argv)
    import os
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))
    failed = 0
    checks = list(CHECKS)
    if not args.no_encoder:
        checks.append(("Близость векторов запроса и документа (3.4)", check_vector_similarity))
    for name, fn in checks:
        try:
            detail = fn()
            print(f"[OK]   {name}\n       {detail}")
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"[FAIL] {name}\n       {type(exc).__name__}: {exc}")
    print(f"\nитог: {len(checks) - failed} из {len(checks)} проверок пройдено")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
