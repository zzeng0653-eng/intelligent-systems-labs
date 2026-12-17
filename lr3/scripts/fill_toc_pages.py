#!/usr/bin/env python
"""Проставляет номера страниц в оглавлении report_lr0.docx.

Номера страниц зависят от вёрстки, поэтому их нельзя вычислить до сборки документа:
скрипт берёт PDF-сборку, находит страницу каждого заголовка и записывает
report/toc_pages.json, после чего сборщик пересобирает DOCX с этими номерами.

    python scripts/fill_toc_pages.py path/to/report_lr0.pdf
"""

from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load_spec() -> list[tuple[int, str]]:
    spec = importlib.util.spec_from_file_location("builder", ROOT / "scripts" / "build_report_docx.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.TOC_SPEC


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print("укажите путь к PDF", file=sys.stderr)
        return 2
    import pymupdf

    pdf = Path(argv[1])
    document = pymupdf.open(str(pdf))
    pages = [normalize(page.get_text()) for page in document]
    spec = load_spec()

    result: dict[str, str] = {}
    missing: list[str] = []
    start = 2  # страница 1 — титул, 2 — оглавление; заголовки ищем после них
    for _, title in spec:
        target = normalize(title)
        for number in range(start, len(pages)):
            if target in pages[number]:
                result[title] = str(number + 1)
                start = number
                break
        else:
            missing.append(title)

    out = ROOT / "report" / "toc_pages.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n",
                   encoding="utf-8", newline="\n")
    print(f"найдено {len(result)} из {len(spec)}; страниц в PDF: {len(pages)}")
    if missing:
        print("не найдены: " + "; ".join(missing[:5]), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
