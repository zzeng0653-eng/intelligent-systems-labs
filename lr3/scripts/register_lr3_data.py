#!/usr/bin/env python
"""Регистрирует SciFact и паспорт индекса в манифесте данных ЛР3.

    python scripts/register_lr3_data.py

Проверяет SHA-256 официального архива, считает SHA-256 файлов, фиксирует
разбиение dev/holdout (оба списка) и паспорт индекса. Записи ЛР0 и ЛР1 не
меняются.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "data/scifact/data.tar.gz"
ARCHIVE_SHA = "11c621288d41ac144d29b13b0f8503b3820b7d6e8b1f6ff24dff335c196d76be"
ARCHIVE_URL = "https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz"
DATA = ROOT / "data/scifact/data"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))
    from lr2 import scifact as S

    if not ARCHIVE.is_file():
        print(f"нет архива {ARCHIVE}", file=sys.stderr)
        return 1
    archive_sha = sha256(ARCHIVE)
    if archive_sha != ARCHIVE_SHA:
        print(f"SHA-256 архива не совпал с приложением: {archive_sha}", file=sys.stderr)
        return 1

    corpus = S.load_corpus(DATA / "corpus.jsonl")
    claims = S.load_claims(DATA / "claims_dev.jsonl")
    claims_train = S.load_claims(DATA / "claims_train.jsonl")
    dev_ids, holdout_ids = S.split_dev(claims)
    by_id = {c["id"]: c for c in claims}
    labels_dev = S.label_counts([by_id[i] for i in dev_ids])
    labels_holdout = S.label_counts([by_id[i] for i in holdout_ids])
    labels_all = S.label_counts(claims)

    files = {}
    for name, records in (("corpus.jsonl", len(corpus)), ("claims_dev.jsonl", len(claims)),
                          ("claims_train.jsonl", len(claims_train))):
        path = DATA / name
        files[f"data/scifact/data/{name}"] = {"records": records, "sha256": sha256(path)}
    files["data/scifact/data.tar.gz"] = {"records": 1, "sha256": archive_sha}

    entry = {
        "source": "Allen Institute for AI. SciFact (EMNLP 2020)",
        "source_version": "release/latest (data.tar.gz)",
        "url": ARCHIVE_URL,
        "selection_rule": ("официальный релиз; взяты corpus.jsonl, claims_train.jsonl, "
                           "claims_dev.jsonl; служебные файлы macOS (._) пропущены"),
        "counts": {
            "in_source": len(claims),
            "taken": len(claims),
            "excluded": sum(1 for c in claims if S.claim_label(c) is None),
            "excluded_reason": "утверждения с обеими метками (SUPPORT и CONTRADICT); таких нет",
            "corpus_documents": len(corpus),
            "claims_train": len(claims_train),
        },
        "labels": labels_all,
        "files": files,
        "split": {
            "rule": ("внутри класса утверждения упорядочены по SHA-256 строки scifact:<id>; "
                     "первые 30 — dev, остальные — holdout; сделано до любых опытов"),
            "per_class_dev": S.PER_CLASS_DEV,
            "sizes": {"dev": len(dev_ids), "holdout": len(holdout_ids)},
            "labels_dev": labels_dev,
            "labels_holdout": labels_holdout,
            "dev_id": dev_ids,
            "holdout_id": holdout_ids,
        },
    }

    manifest_path = ROOT / "data/manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["datasets"]["scifact"] = entry

    index_meta_path = ROOT / "data/index/bge-small-en-v1.5.meta.json"
    if index_meta_path.is_file():
        meta = json.loads(index_meta_path.read_text(encoding="utf-8"))
        meta["matrix_file"] = "data/index/bge-small-en-v1.5.npz"
        meta["matrix_file_sha256"] = sha256(ROOT / meta["matrix_file"])
        manifest["indices"] = {"lr2_bge_small_en_v1_5": meta}

    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8", newline="\n")
    print("SciFact в манифесте: архив", archive_sha[:12], "| dev", len(dev_ids), "| holdout", len(holdout_ids))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
