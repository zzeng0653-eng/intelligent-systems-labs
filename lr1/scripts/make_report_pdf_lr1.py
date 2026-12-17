#!/usr/bin/env python
"""Собирает report_lr1.pdf из report_lr1.md (нужен Microsoft Edge).

    python scripts/make_report_pdf_lr1.py

Markdown — основной формат отчёта; PDF только для удобства сдачи. Скрипт делает
HTML с печатными стилями и печатает его в PDF через headless Edge.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

MIN_PDF_BYTES = 10_000

ROOT = Path(__file__).resolve().parents[1]

EDGE_CANDIDATES = (
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
)

CSS = """
@page { size: A4; margin: 12mm 12mm 11mm 12mm; }
body { font-family: "Segoe UI", "DejaVu Sans", Arial, sans-serif; font-size: 9pt;
       line-height: 1.25; color: #111; }
h1 { font-size: 13.5pt; margin: 0 0 5px 0; }
h2 { font-size: 11pt; margin: 9px 0 4px 0; border-bottom: 1px solid #ddd; }
h3 { font-size: 9.8pt; margin: 7px 0 3px 0; }
p { margin: 3px 0; text-align: justify; }
ul { margin: 2px 0; padding-left: 16px; }
li { margin: 1px 0; }
table { border-collapse: collapse; width: 100%; font-size: 7.8pt; margin: 4px 0; }
th, td { border: 1px solid #bbb; padding: 1.5px 4px; text-align: left; vertical-align: top; }
th { background: #f0f2f5; }
code { background: #f3f4f6; padding: 0 2px; border-radius: 2px;
       font-family: Consolas, "DejaVu Sans Mono", monospace; font-size: 8.1pt; }
pre { background: #f7f7f9; border: 1px solid #e3e3e6; padding: 4px 6px;
      font-size: 7.4pt; line-height: 1.2; overflow-x: hidden; margin: 3px 0; }
pre code { background: none; }
img { max-width: 72%; display: block; margin: 2px auto 1px auto; }
"""


def find_edge() -> str:
    for candidate in EDGE_CANDIDATES:
        if Path(candidate).is_file():
            return candidate
    found = shutil.which("msedge")
    if found:
        return found
    raise SystemExit("Microsoft Edge не найден — PDF не собрать, отчёт остаётся в report.md")


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:]
    os.chdir(ROOT)
    import markdown

    source = (ROOT / "report_lr1.md").read_text(encoding="utf-8")
    body = markdown.markdown(source, extensions=["tables", "fenced_code", "sane_lists"])
    html = (
        "<!DOCTYPE html><html lang=\"ru\"><head><meta charset=\"utf-8\">"
        f"<title>ЛР1</title><style>{CSS}</style></head><body>{body}</body></html>"
    )

    # HTML кладём в корень: пути к рисункам в отчёте относительны корня репозитория.
    with tempfile.NamedTemporaryFile("w", suffix=".html", dir=ROOT, delete=False,
                                     encoding="utf-8") as fh:
        fh.write(html)
        html_path = Path(fh.name)

    build_path = ROOT / "report.build.pdf"
    build_path.unlink(missing_ok=True)
    try:
        proc = subprocess.run(
            [find_edge(), "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
             f"--print-to-pdf={build_path}", html_path.as_uri()],
            capture_output=True, text=True, timeout=180,
        )
        if proc.returncode != 0 or not build_path.is_file() or build_path.stat().st_size < MIN_PDF_BYTES:
            print("Edge не собрал PDF: " + (proc.stderr or proc.stdout)[-800:], file=sys.stderr)
            build_path.unlink(missing_ok=True)
            return 1
    finally:
        html_path.unlink(missing_ok=True)

    # Замена через отдельный шаг: если report.pdf открыт на просмотр, Edge пишет
    # «успешно» в занятый файл молча, и отчёт остаётся старым. Поэтому сначала
    # собираем рядом, затем меняем и честно сообщаем, если файл занят.
    pdf_path = ROOT / (args[0] if args else "report_lr1.pdf")
    try:
        os.replace(build_path, pdf_path)
    except OSError as exc:
        build_path.unlink(missing_ok=True)
        print(f"report.pdf не заменён: файл занят другим процессом ({exc}). "
              "Закройте просмотр PDF и запустите скрипт снова.", file=sys.stderr)
        return 1

    print(f"report.pdf: {pdf_path.stat().st_size / 1024:.0f} КБ")
    try:
        from pypdf import PdfReader

        print(f"страниц: {len(PdfReader(str(pdf_path)).pages)}")
    except Exception:  # noqa: BLE001
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
