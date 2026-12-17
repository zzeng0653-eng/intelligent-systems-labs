#!/usr/bin/env python
"""Отчёт ЛР2 в оформлении образца: титульный лист и три страницы.

    python scripts/build_report_lr2_docx.py

Содержание по п. 5 работы: прогноз; таблица эксперимента 1 с попарными
переходами и блоком oracle; таблица по k; четыре разобранных случая; выводы;
кодогенерация. Числа берутся из report_lr2/summary.json и report_lr2/extra.json.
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
    teacher = ("", "", "", "", "")
    for j, text in enumerate(("Должность", "ФИО", "Ученая степень, звание", "Подпись", "Дата")):
        B._cell(t.rows[0].cells[j], text, bold=True, align=WD_ALIGN_PARAGRAPH.CENTER)
        B._cell(t.rows[1].cells[j], teacher[j], bold=False, align=WD_ALIGN_PARAGRAPH.CENTER)

    for _ in range(5):
        B.para(doc, "", indent=False)

    q = doc.add_paragraph(); q.alignment = WD_ALIGN_PARAGRAPH.CENTER
    q.paragraph_format.first_line_indent = Cm(0)
    q.add_run("Томск – 2026 г.")


def case_line(case: dict) -> str:
    found = ", ".join(f"{d['doc_id']} ({ru(f'{d['score']:.3f}')})" for d in case["found"])
    passed = ", ".join(f"{d['doc_id']} [{d['sentences'][0]}–{d['sentences'][-1]}]"
                       if len(d["sentences"]) > 1 else f"{d['doc_id']} [{d['sentences'][0]}]"
                       for d in case["passed"])
    return (f"{case['claim_id']} ({case['gold']}): «{case['claim']}». "
            f"Найдено (топ-3): {found}. Передано: {passed}. "
            f"Сырой ответ: {case['raw'].strip().replace(chr(10), ' ')}. Этап — {case['stage']}.")


def build() -> Path:
    summary = json.loads((ROOT / "report_lr2" / "summary.json").read_text(encoding="utf-8"))
    extra = json.loads((ROOT / "report_lr2" / "extra.json").read_text(encoding="utf-8"))
    modes = summary["modes"]
    retrieval = summary["retrieval"]
    stages = summary["stages"]
    k_stats = extra["k_stats"]
    transitions = extra["transitions_k"]
    qplus = extra["qplus"]

    doc = Document()
    B.setup_styles(doc)
    B.setup_section(doc)
    title_page(doc)

    p = doc.add_paragraph()
    p.paragraph_format.page_break_before = True
    p.paragraph_format.space_after = Pt(0)

    h1s(doc, "1. Вопрос, данные, индекс и прогноз")
    B.para(doc, "Главный вопрос: помогает ли поиск по коллекции научных аннотаций проверять "
                "утверждения — и на каком этапе теряется нужная информация? Система собрана на наборе "
                "SciFact; модель та же, что в ЛР1 (Qwen3-4B-Instruct-2507 на CPU, llama.cpp), "
                "кодировщик — bge-small-en-v1.5. Всего 420 вызовов модели: 240 в первой серии "
                "и 180 во второй.")

    B.table(doc, "Таблица 1 – Данные, разбиение и индекс",
            ["Показатель", "Значение"],
            [["Аннотаций в корпусе", "5183"],
             ["Утверждений в claims_dev", "300 (124 SUPPORT, 64 CONTRADICT, 112 NOINFO)"],
             ["Dev (по 30 на класс) / holdout", "90 / 210 (94 SUPPORT, 34 CONTRADICT, 82 NOINFO)"],
             ["Q+ — где есть что искать", "60"],
             ["SHA-256 архива SciFact", "11c62128…96d76be (совпал с приложением)"],
             ["Кодировщик", "bge-small-en-v1.5, ревизия 5c38ec7c…, 384, предел 512, обрезано 8,8 %"],
             ["Индекс", "5183 × 384, файл 7,4 МБ; поиск — перебор по строкам"]],
            widths=[4.6, 11.4], align_left_cols={0, 1})

    B.para(doc, "Метка выводится из evidence: пусто — NOINFO, иначе метка обоснований; утверждений "
                "с обеими метками нет. Разбиение сделано до любых опытов: внутри класса утверждения "
                "упорядочены по SHA-256 строки scifact:<id>, первые 30 идут в dev; holdout не тронут. "
                "Эталон (метки, evidence) читает только модуль оценки — поиск, сборка контекста и "
                "модель его не видят. Промпты по-английски, ответ — один JSON-объект по схеме "
                "response_format, температура 0, не более 128 токенов; бюджет контекста — 2048 входных "
                "токенов по токенизатору сервера.")

    B.table(doc, "Таблица 2 – Прогноз и результат",
            ["Показатель", "Прогноз", "Факт"],
            [["LLM-only по классам", "ошибки чаще на SUPPORT и CONTRADICT, лучше на NOINFO",
              "recall 0,267 / 0,400 / 0,633; Accuracy 0,433"],
             ["RAG k=3", "исправит большинство ошибок, часть NOINFO испортит",
              "Accuracy 0,733: исправлено 32, испорчено 5; NOINFO 0,767"],
             ["k = 1 → 3 → 5", "Hit и Recall растут, Accuracy — слабо; NOINFO падает",
              "Hit 0,667 → 0,850 → 0,883; Accuracy 0,700 → 0,733 → 0,744; NOINFO 0,767 → 0,700"],
             ["Oracle", "выше RAG; CONTRADICT труднее SUPPORT",
              "0,833; SUPPORT 0,967, CONTRADICT 0,700"],
             ["Бюджет 2048", "при k=5 часть документов не влезет, обоснование начнёт теряться",
              "обрезка есть (у 38 из 90 при k=5), но обоснование не потеряно: доля = Hit@k"]],
            widths=[2.8, 6.4, 6.8], align_left_cols={1, 2})

    B.para(doc, "Оговорка: в истории репозитория прогноз ЛР2 до серий не зафиксирован; таблица "
                "восстановлена по постановке (forecast_lr2.md) и помечена как восстановленная.", size=9,
           indent=False)

    h1s(doc, "2. Эксперимент 1: без поиска, с поиском и с эталоном")
    mode_rows = []
    for row in modes:
        name = {"llm_only": "LLM-only", "oracle": "Oracle"}.get(row[0], row[0])
        mode_rows.append([name] + [ru(x) for x in row[1:]])
    B.table(doc, "Таблица 3 – Точность по режимам (dev, 90 утверждений; ссылки — на 60 Q+)",
            ["Режим", "Accuracy", "SUPPORT", "CONTRADICT", "NOINFO", "Верная ссылка", "Разобрано"],
            mode_rows, widths=[2.6, 2.1, 2.1, 2.3, 1.9, 2.5, 2.2])

    B.para(doc, "Без поиска модель отвечает NOINFO в 57 случаях из 90 и даёт 0,433. RAG при k=3 "
                "поднимает Accuracy до 0,733 (+30 п.п.): 32 утверждения исправлено, 5 испорчено. "
                "Oracle — потолок 0,833; CONTRADICT труднее SUPPORT (0,700 против 0,967).")

    B.table(doc, "Таблица 4 – Попарные переходы и сравнение с oracle на одних 60 утверждениях",
            ["Проверка", "Результат"],
            [["Переход LLM-only → RAG k=3 (90 утверждений)",
              "исправлено 32, испорчено 5, без изменений 53"],
             ["Accuracy на Q+ (60): LLM-only / RAG k=3 / oracle",
              f"0,333 / 0,717 / 0,833 ({qplus['llm_only']['correct']} / {qplus['rag_k3']['correct']} / {qplus['oracle']['correct']} из 60)"],
             ["Верная ссылка на Q+ (60): RAG k=3 / oracle", "0,517 / 0,800"]],
            widths=[7.4, 8.6], align_left_cols={0, 1})

    B.para(doc, "Oracle на 60 нельзя сравнивать с общей Accuracy RAG на 90: множества разные, для "
                "NOINFO эталонного текста нет. На одних 60 разрыв RAG к oracle — 11,7 п.п. "
                "(0,717 против 0,833); это цена поиска и сборки контекста.")

    h1s(doc, "3. Эксперимент 2: сколько документов передавать (k = 1, 3, 5)")
    k_rows = []
    for row in retrieval:
        k = str(row[0])
        mode = next(m for m in modes if m[0] == f"RAG k={k}")
        stats = k_stats[k]
        k_rows.append([k, ru(row[1]), ru(row[2]), ru(row[3]), ru(row[4]), ru(mode[1]), ru(mode[5]),
                       ru(f"{stats['mean_documents']:.1f}"), ru(f"{stats['mean_context_tokens']:.0f}")])
    B.table(doc, "Таблица 5 – Поиск, ответы и размер контекста при k = 1, 3, 5",
            ["k", "Hit@k", "Recall@k", "MRR@k", "Обоснование передано", "Accuracy", "Верная ссылка",
             "Ср. документов", "Ср. токенов контекста"],
            k_rows, widths=[0.8, 1.6, 1.9, 1.6, 2.5, 1.7, 1.7, 1.8, 2.0])

    tr = transitions
    B.para(doc, "Hit@k и Recall@k растут, но добавка k = 3 → 5 мала: Recall +4,3 п.п. Попарно по "
                "90 утверждениям: k = 1 → 3 исправлено 10 и испорчено 7 ответов, k = 3 → 5 — "
                "исправлено 4 и испорчено 3; по верным ссылкам на 60 — 9/7 и 6/3. Accuracy растёт "
                "всего с 0,700 до 0,744 (+4,4 п.п.), а NOINFO падает с 0,767 до 0,700: лишние "
                "документы подталкивают к SUPPORT. Медиана промпта — 528 → 1270 → 1944 токена, "
                "медиана генерации — 10 → 22 → 41 с. Полностью все пять документов вошли лишь у 47 "
                "из 90; у 38 последний документ обрезан бюджетом, но обоснование при этом не "
                "терялось — доля переданного обоснования равна Hit@k. У 8 из 90 промпт при k = 5 "
                "не изменился: уже при k = 3 контекст упирался в 2048.")

    h1s(doc, "4. Четыре разобранных случая (RAG k = 3)")
    B.para(doc, "Случая «найдено, но не поместилось» на Q+ нет ни разу: доля переданного "
                "обоснования совпадает с Hit@k. Поэтому вместо него разобран ещё один частый "
                "случай — метка верна, а ссылка нет. Для каждого случая: утверждение и метка, "
                "топ-3 поиска с косинусами, переданные предложения, сырой ответ и этап потери.")
    labels = ["1. Не найдено", "2. Передано, но ответ неверен", "3. Ошибка на NOINFO",
              "4. Метка верна, ссылка нет"]
    for lead, case in zip(labels, extra["cases"]):
        B.bullet(doc, f"{lead}. {case_line(case)}")

    h1s(doc, "5. Выводы, границы и кодогенерация")
    B.para(doc, "Базовый RAG на SciFact даёт 0,733 против 0,433 без поиска и 0,833 у oracle. "
                "Информация теряется в двух местах: поиск не находит документ (9 из 60 при k = 3) "
                "и модель ошибается, когда свидетельство уже перед ней (10 из 60). Бюджет контекста "
                "на этом наборе не был ограничением: при k = 5 он обрезает документы, но не "
                "обоснование. Верная ссылка отстаёт от Accuracy (0,517 против 0,733): метка может "
                "быть верной при неверной ссылке. Для ЛР3 главный резерв — улучшение поиска; holdout "
                "из 210 утверждений не тронут.")
    B.para(doc, "Границы: один кодировщик (bge-small), один сервер на CPU, k ≤ 5, по одному вызову "
                "на утверждение; ответы при температуре 0 со схемой JSON, повторы не усреднялись. "
                "Пересчёт бюджета 1024 без новых вызовов даёт долю переданного обоснования 47/60 = "
                "0,783 против 0,850 при 2048. Прогноз ЛР2 восстановлен по постановке после серий "
                "(forecast_lr2.md).")
    B.para(doc, "Кодогенерация: клиент, сборка контекста, разбор ответа, метрики и сборка отчёта "
                "написаны с помощью ассистента на основе языковой модели. Проверено четырьмя "
                "проверками п. 3.4 (включая косинус одного текста как запроса и как документа: "
                "1,000 без инструкции и 0,949 с инструкцией bge), пересчётом всех метрик из "
                "сохранённых ответов без новых вызовов (reanalyze_lr2.py), повторной сверкой "
                "переходов и бюджета (scripts/lr2_extra.py) и ручной сверкой разбора на плохих ответах.")

    out = ROOT / "report_lr2.docx"
    doc.core_properties.title = "ЛР2. Базовый RAG: поиск свидетельств"
    doc.save(out)
    print(f"собран {out.name}: {out.stat().st_size / 1024:.0f} КБ")
    return out


if __name__ == "__main__":
    build()
