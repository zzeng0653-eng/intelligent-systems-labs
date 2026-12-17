#!/usr/bin/env python
"""Отчёт ЛР2 в оформлении образца: титульный лист и четыре страницы.

    python scripts/build_report_lr2_docx.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import build_report_docx as B  # noqa: E402
from docx import Document  # noqa: E402
from docx.enum.text import WD_ALIGN_PARAGRAPH  # noqa: E402
from docx.shared import Cm, Pt  # noqa: E402

WORK_NO = "2"
THEME = "Базовый RAG: поиск свидетельств для проверки научных утверждений"


def ru(text) -> str:
    return str(text).replace(".", ",")


def h1s(doc, text: str):
    p = doc.add_paragraph(text, style="Heading 1")
    p.paragraph_format.page_break_before = False
    p.paragraph_format.space_before = Pt(8)
    p.paragraph_format.space_after = Pt(4)
    return p


def title_page(doc) -> None:
    header = ROOT / "report" / "assets" / "tpu_header.png"
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = Cm(0)
    p.paragraph_format.space_after = Pt(10)
    p.add_run().add_picture(str(header), width=Cm(15.4))

    for label, value in (
        ("Школа: ", "Инженерная школа информационных технологий и робототехники"),
        ("Направление подготовки: ", "09.04.01 Информатика и вычислительная техника"),
        ("Отделение школы (НОЦ): ", "Отделение информационных технологий"),
    ):
        q = doc.add_paragraph()
        q.alignment = WD_ALIGN_PARAGRAPH.LEFT
        q.paragraph_format.first_line_indent = Cm(0)
        q.add_run(label)
        q.add_run(value).bold = True

    for _ in range(4):
        B.para(doc, "", indent=False)

    q = doc.add_paragraph(); q.alignment = WD_ALIGN_PARAGRAPH.CENTER
    q.paragraph_format.first_line_indent = Cm(0)
    run = q.add_run(f"Отчёт по лабораторной работе № {WORK_NO}"); run.bold = True; run.font.size = Pt(15)

    q = doc.add_paragraph(); q.alignment = WD_ALIGN_PARAGRAPH.CENTER
    q.paragraph_format.first_line_indent = Cm(0)
    q.add_run("по дисциплине")

    q = doc.add_paragraph(); q.alignment = WD_ALIGN_PARAGRAPH.CENTER
    q.paragraph_format.first_line_indent = Cm(0)
    run = q.add_run("Интеллектуальные системы"); run.bold = True; run.font.size = Pt(13)

    for _ in range(2):
        B.para(doc, "", indent=False)

    t = doc.add_table(rows=2, cols=1)
    t.style = "Table Grid"; t.alignment = 1
    B._cell(t.rows[0].cells[0], "Тема задания", bold=False, align=WD_ALIGN_PARAGRAPH.CENTER)
    B._cell(t.rows[1].cells[0], THEME, bold=True, align=WD_ALIGN_PARAGRAPH.CENTER)

    for _ in range(3):
        B.para(doc, "", indent=False)

    B.para(doc, "Студент", indent=False)
    t = doc.add_table(rows=2, cols=4)
    t.style = "Table Grid"; t.alignment = 1
    student = ("8ВМ62", "Цзэн Чжицян", "", "")
    for j, text in enumerate(("Группа", "ФИО", "Подпись", "Дата")):
        B._cell(t.rows[0].cells[j], text, bold=True, align=WD_ALIGN_PARAGRAPH.CENTER)
        B._cell(t.rows[1].cells[j], student[j], bold=False, align=WD_ALIGN_PARAGRAPH.CENTER)

    for _ in range(3):
        B.para(doc, "", indent=False)

    B.para(doc, "Преподаватель", indent=False)
    t = doc.add_table(rows=2, cols=5)
    t.style = "Table Grid"; t.alignment = 1
    # преподаватель заполняется вручную: ФИО и звание в отчёте не печатаются
    teacher = ("", "", "", "", "")
    for j, text in enumerate(("Должность", "ФИО", "Ученая степень, звание", "Подпись", "Дата")):
        B._cell(t.rows[0].cells[j], text, bold=True, align=WD_ALIGN_PARAGRAPH.CENTER)
        B._cell(t.rows[1].cells[j], teacher[j], bold=False, align=WD_ALIGN_PARAGRAPH.CENTER)

    for _ in range(5):
        B.para(doc, "", indent=False)

    q = doc.add_paragraph(); q.alignment = WD_ALIGN_PARAGRAPH.CENTER
    q.paragraph_format.first_line_indent = Cm(0)
    q.add_run("Томск – 2026 г.")


def build() -> Path:
    summary = json.loads((ROOT / "report_lr2" / "summary.json").read_text(encoding="utf-8"))
    modes = summary["modes"]
    retrieval = summary["retrieval"]
    stages = summary["stages"]

    doc = Document()
    B.setup_styles(doc)
    B.setup_section(doc)
    title_page(doc)

    p = doc.add_paragraph()
    p.paragraph_format.page_break_before = True
    p.paragraph_format.space_after = Pt(0)

    h1s(doc, "1. Вопрос, данные и разбиение")
    B.para(doc, "Главный вопрос: помогает ли поиск по коллекции научных аннотаций проверять "
                "утверждения — и на каком этапе теряется нужная информация? Система собрана на наборе "
                "SciFact; модель та же, что в ЛР1 (Qwen3-4B-Instruct-2507 на CPU), кодировщик — "
                "bge-small-en-v1.5. Всего 420 вызовов модели: 240 в первой серии и 180 во второй.")

    B.table(doc, "Таблица 1 – Данные и разбиение",
            ["Показатель", "Значение"],
            [["Аннотаций в корпусе", "5183"],
             ["Утверждений в claims_dev", "300 (124 SUPPORT, 64 CONTRADICT, 112 NOINFO)"],
             ["Dev (по 30 на класс)", "90"],
             ["Holdout (не использован)", "210 (94 SUPPORT, 34 CONTRADICT, 82 NOINFO)"],
             ["Q+ — где есть что искать", "60"],
             ["SHA-256 архива SciFact", "11c62128…96d76be (совпал с приложением)"]],
            widths=[5.2, 10.8], align_left_cols={0, 1})

    B.para(doc, "Метка выводится из evidence: пусто — NOINFO, иначе метка обоснований. Разбиение "
                "сделано до любых опытов: внутри класса утверждения упорядочены по SHA-256 строки "
                "scifact:<id>, первые 30 идут в dev. Эталон читает только модуль оценки — поиск, "
                "сборка контекста и модель его не видят.")

    h1s(doc, "2. Индекс и качество поиска")
    B.para(doc, "Кодировщик bge-small-en-v1.5: 384 измерения, предел входа 512 токенов, обрезано "
                "8,8 % аннотаций (в методичке 9 % — расхождение из-за токенизатора). Матрица "
                "5183 × 384 занимает 7,4 МБ, поиск — перебор по всем строкам. Паспорт индекса "
                "с моделью, размерностью и хешем матрицы лежит рядом с ней в каталоге запуска.")

    B.table(doc, "Таблица 2 – Качество поиска на 60 утверждениях Q+",
            ["k", "Hit@k", "Recall@k", "MRR@k", "Обоснование передано"],
            [[str(r[0]), ru(r[1]), ru(r[2]), ru(r[3]), ru(r[4])] for r in retrieval],
            widths=[2.0, 3.4, 3.4, 3.4, 4.0])

    B.para(doc, "Последняя колонка в точности равна Hit@k: при бюджете 2048 токенов найденное "
                "обоснование ни разу не было вытеснено из контекста. То есть бюджет на этом наборе "
                "не был ограничением — сборка останавливалась только после того, как нужный документ "
                "уже вошёл целиком.")

    h1s(doc, "3. Три режима ответа")
    rows = [[ru(x) for x in row] for row in modes]
    B.table(doc, "Таблица 3 – Точность по режимам, dev (90 утверждений)",
            ["Режим", "Accuracy", "SUPPORT", "CONTRADICT", "NOINFO", "Верная ссылка", "Разобрано"],
            rows, widths=[2.8, 2.2, 2.2, 2.4, 2.0, 2.6, 2.2])

    B.figure(doc, ROOT / "report_lr2" / "figures" / "modes_accuracy.png",
             "Рисунок 1 – Точность по режимам", width_cm=11.5)

    B.para(doc, "Без поиска модель отвечает почти всегда NOINFO (0,433), что ожидаемо для узких "
                "медицинских утверждений. Поиск даёт +30 п.п.: поштучно исправлено 32 утверждения, "
                "испорчено 5. Oracle показывает потолок — 0,833, причём CONTRADICT даётся модели "
                "тяжелее SUPPORT (0,700 против 0,967): опровержение требует увидеть, что данные "
                "противоречат утверждению, а не просто похожи.")

    h1s(doc, "4. Сколько документов брать: k = 1, 3, 5")
    B.para(doc, "Рост Accuracy от k = 1 к k = 5 всего +4,4 п.п., и он неравномерный: SUPPORT растёт "
                "(0,700 → 0,800), а NOINFO падает (0,767 → 0,700) — чем больше документов, тем охотнее "
                "модель находит подтверждение там, где его нет. Промпт при этом растёт с 528 до 1944 "
                "токенов, а время генерации — с 10 до 41 с на вызов.")

    stage_rows = []
    for key in ("k=1", "k=3", "k=5"):
        data = stages[key]
        stage_rows.append([key.split("=")[1], str(data["верно"]), str(data["документ не найден"]),
                           str(data["обоснование не поместилось"]), str(data["модель ошиблась"]),
                           str(data["не разобрано"])])
    B.table(doc, "Таблица 4 – Где теряется информация: 60 утверждений Q+",
            ["k", "Верно", "Документ не найден", "Обоснование не поместилось", "Модель ошиблась",
             "Не разобрано"],
            stage_rows, widths=[1.6, 2.2, 3.4, 3.8, 3.2, 3.0])

    B.figure(doc, ROOT / "report_lr2" / "figures" / "stages.png",
             "Рисунок 2 – Распределение исходов по этапам при k = 1, 3, 5", width_cm=12.0)

    B.para(doc, "Три вывода. Первое: бюджет контекста не виноват ни разу — «обоснование не "
                "поместилось» равно нулю при всех k. Второе: главная потеря — поиск, при k = 1 "
                "документ не найден у 20 утверждений из 60, при k = 5 — у 7. Третье: с ростом k "
                "растут ошибки модели (7 → 10 → 11): больше контекста — больше поводов прочитать "
                "его неправильно, поэтому выигрыш в поиске частично съедается проигрышем в чтении.")

    h1s(doc, "5. Вопросы к защите, выводы и кодогенерация")
    for text in (
        "Модель ответила NOINFO там, где есть SUPPORT: если документа нет в found — виноват поиск; "
        "если он в found, но его предложений нет в passed — виноват бюджет; если обоснование в passed, "
        "а ответ NOINFO — виновата модель. Второй случай в наших данных не встретился.",
        "Два релевантных документа, один найден третьим: Hit@3 = 1, Recall@3 = 0,5, RR@3 = 1/3; "
        "при k = 1 все три равны нулю.",
        "Метка верна, а ссылка нет: Accuracy считает такой ответ верным, «верная ссылка» — нет; "
        "отсюда разрыв 0,733 против 0,534 при k = 3.",
    ):
        B.bullet(doc, text)

    B.para(doc, "Выводы. Базовый RAG даёт 0,733 против 0,433 у модели без поиска; потолок, который "
                "показывает oracle, — 0,833. Информация теряется в двух местах: поиск не находит "
                "документ и модель ошибается, когда свидетельство уже перед ней. Бюджет контекста "
                "на этом наборе не был ограничением.")

    B.para(doc, "Границы: один кодировщик, один сервер на CPU, k ≤ 5; holdout из 210 утверждений "
                "не тронут — он для ЛР3; ответы получены при температуре 0 с ограничением схемы JSON, "
                "повторы не усреднялись.")

    B.para(doc, "Кодогенерация: клиент, сборка контекста, разбор ответа, метрики и сборка отчёта "
                "написаны с помощью ассистента на основе языковой модели. Проверено четырьмя "
                "проверками п. 3.4, пересчётом метрик из сохранённых ответов без новых вызовов "
                "(reanalyze_lr2.py) и ручной сверкой разбора на плохих ответах.")

    h1s(doc, "Приложение А. Как воспроизвести")
    B.para(doc, "Нужны сервер модели из ЛР1 и данные SciFact; порядок такой:")
    B.code_block(doc, "python exp_lr2.py --which index\\n"
                      "python exp_lr2.py --which exp1\\n"
                      "python exp_lr2.py --which exp2\\n"
                      "python reanalyze_lr2.py\\n"
                      "python analyze_lr2.py\\n"
                      "python scripts/make_report_pdf_lr2.py")
    B.para(doc, "Индекс строится один раз (около десяти минут на CPU) и сохраняется в data/index; "
                "каталоги запусков содержат config.yaml, metadata.json, results.jsonl с полным "
                "промптом и разобранным ответом, матрицу векторов и паспорт индекса.")

    out = ROOT / "report_lr2.docx"
    doc.core_properties.title = "ЛР2. Базовый RAG: поиск свидетельств"
    doc.save(out)
    print(f"собран {out.name}: {out.stat().st_size / 1024:.0f} КБ")
    return out


if __name__ == "__main__":
    build()
