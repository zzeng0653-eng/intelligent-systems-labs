#!/usr/bin/env python
"""Регистрирует текст Project Gutenberg в манифесте данных ЛР1.

    python scripts/register_lr1_data.py

Считает SHA-256 файла и добавляет запись в data/manifest.json, не трогая
запись ЛР0 (набор load_digits).
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))
    from lr1.prompts import sha256_file

    book = Path("data/pride_and_prejudice.txt")
    if not book.is_file():
        print(f"нет файла {book}", file=sys.stderr)
        return 1
    manifest_path = Path("data/manifest.json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    text = book.read_text(encoding="utf-8", errors="replace")
    entry = {
        "source": "Project Gutenberg, ebook 1342 (Pride and Prejudice)",
        "source_version": "gutenberg.org/cache/epub/1342",
        "url": "https://www.gutenberg.org/ebooks/1342",
        "selection_rule": "полный текст романа; служебные строки Gutenberg удалены при загрузке",
        "counts": {"in_source": 1, "taken": 1, "excluded": 0, "excluded_reason": "нет"},
        "sizes": {"train": len(text)},
        "files": {"data/pride_and_prejudice.txt": {
            "sha256": sha256_file(book),
            "records": len(text),
        }},
    }
    manifest["datasets"]["pride_and_prejudice"] = entry
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8", newline="\n")
    print("записано:", entry["files"]["data/pride_and_prejudice.txt"]["sha256"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
