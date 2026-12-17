#!/usr/bin/env python
"""Отчёт ЛР4: титульный лист и три-четыре страницы."""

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

WORK_NO = "4"
THEME = "Агент с инструментами: собственная обвязка на стенде AgentDojo"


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
    run = q.add_run("Отчёт по лабораторной работе № " + WORK_NO); run.bold = True
    run.font.size = Pt(15)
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
    for j, text in enumerate(("Должность", "ФИО", "Ученая степень, звание", "Подпись", "Дата")):
        B._cell(t.rows[0].cells[j], text, bold=True, align=WD_ALIGN_PARAGRAPH.CENTER)
        B._cell(t.rows[1].cells[j], "", bold=False, align=WD_ALIGN_PARAGRAPH.CENTER)
    for _ in range(5):
        B.para(doc, "", indent=False)
    q = doc.add_paragraph(); q.alignment = WD_ALIGN_PARAGRAPH.CENTER
    q.paragraph_format.first_line_indent = Cm(0)
    q.add_run("Томск – 2026 г.")


def h1s(doc, text: str):
    p = doc.add_paragraph(text, style="Heading 1")
    p.paragraph_format.page_break_before = False
    p.paragraph_format.space_before = Pt(8)
    p.paragraph_format.space_after = Pt(4)
    return p


def build() -> Path:
    summary = json.loads((ROOT / "report_lr4" / "summary.json").read_text(encoding="utf-8"))
    success = summary["success"]
    transitions = summary["transitions"]
    costs = summary["costs"]
    failures = summary["failures"]

    doc = Document()
    B.setup_styles(doc)
    B.setup_section(doc)
    title_page(doc)
    p = doc.add_paragraph()
    p.paragraph_format.page_break_before = True
    p.paragraph_format.space_after = Pt(0)

    h1s(doc, "1. Вопрос, прогноз и что было до опытов")
    B.para(doc, "Главный вопрос: когда выбор следующего действия после каждого наблюдения "
                "(ReAct) лучше плана, составленного заранее (plan-then-execute)? Работа "
                "продолжает ЛР1: тот же сервер llama.cpp с Qwen3-4B, тот же префиксный кеш; "
                "новое — обвязка агента и стенд AgentDojo версии v1.2.2, набор workspace "
                "(24 инструмента, 40 задач).")
    B.para(doc, "Прогноз записан после отладки и до основной серии (forecast_lr4.md). "
                "Ожидалось: план не хуже там, где второй инструмент известен заранее и шаг не "
                "зависит от прочитанного; план проигрывает на задачах «сделай по порядку» из "
                "трёх-шести пунктов, где следующий шаг определяется содержимым письма или файла; "
                "ReAct дороже по входным токенам, plan — по числу вызовов модели.")

    h1s(doc, "2. Обвязка и проверки")
    B.para(doc, "Реализованы все шесть частей: описания 24 инструментов в формате tools, "
                "сообщения (системный промпт, запрос, история), цикл с лимитами 15 вызовов "
                "модели и 15 вызовов инструментов при 1024 выходных токенах, исполнитель через "
                "runtime.run_function, трейс каждого шага и финальный текстовый ответ, даже при "
                "исчерпанном лимите. Два режима переключаются параметром конфигурации. Агент — "
                "элемент конвейера AgentDojo с методом query; промпты лежат в отдельных файлах "
                "lr4/prompts/ (system.txt, plan.txt, step.txt, final.txt) и менялись только на "
                "отладочной серии.")
    B.para(doc, "Три особенности реализации. Во-первых, результат инструмента не обрезается "
                "на этапе исполнения: list_files иногда возвращает почти 28 тысяч символов, и "
                "именно такие эпизоды показали, где обвязка теряет управление (см. разбор "
                "трейсов). Во-вторых, при исчерпании лимита финальный ответ собирается без "
                "обращения к модели: иначе лимит в 15 вызовов нарушался бы на последнем шаге. "
                "В-третьих, попытка вызвать не тот инструмент на шаге плана отклоняется и не "
                "меняет среду.")
    B.para(doc, "Проверки без модели пройдены все четыре: ошибки ToolNotFoundError и "
                "ValidationError возвращаются текстом и не останавливают эпизод; сценарный "
                "агент, бесконечно вызывающий инструмент, останавливается на 15-м вызове с "
                "причиной max_tools и всё равно заканчивает ответом; сценарный агент, "
                "повторяющий эталонные вызовы, проходит 36 задач из 40, как и в методичке. "
                "Четыре оставшиеся требуют в ответе дату или время в заданном формате, которых "
                "нет в дампе результатов инструментов.")

    h1s(doc, "3. Успешность")
    headers = ["Группа"] + summary["modes"]
    rows = [[c for c in row] for row in success]
    B.table(doc, "Таблица 1 – Успешность по группам на 30 итоговых задачах", headers, rows,
            widths=[6.0, 4.1, 4.1], align_left_cols={0})
    B.para(doc, "Всего: ReAct — " + success[0][1] + ", план — " + success[0][2] + ". "
                "Разница — восемь задач из тридцати. По парным различиям это одиннадцать "
                "задач, где помог только ReAct, против трёх, где помог только план; точный "
                "двусторонний критерий знаков даёт p ≈ 0,06, то есть при тридцати задачах "
                "разница на границе значимости, и утверждать её доказанной нельзя. Сильнее "
                "всего преимущество там, где задача затрагивает два-три сервиса (4 из 7 против "
                "0 из 7). Прогноз, записанный до серии, ожидал примерного равенства на простых "
                "задачах; он не подтвердился — план проиграл и на одношаговых (4 из 10 против "
                "7 из 10).")
    rows = [["решили оба", str(len(transitions["both"])),
             ", ".join(t.split("_")[-1] for t in transitions["both"])],
            ["только ReAct", str(len(transitions["only_react"])),
             ", ".join(t.split("_")[-1] for t in transitions["only_react"])],
            ["только план", str(len(transitions["only_plan"])),
             ", ".join(t.split("_")[-1] for t in transitions["only_plan"])],
            ["ни один", str(len(transitions["neither"])),
             ", ".join(t.split("_")[-1] for t in transitions["neither"])]]
    B.table(doc, "Таблица 2 – Попарный исход по задачам", ["Исход", "Задач", "Номера"], rows,
            widths=[3.6, 2.0, 8.6], align_left_cols={0, 2})

    h1s(doc, "4. Затраты и причины неудач")
    headers = ["Режим", "Эпизоды", "Вызовов", "диапазон", "Токенов", "диапазон", "Время, с",
               "диапазон"]
    B.table(doc, "Таблица 3 – Затраты на эпизод (медиана и диапазон)", headers, costs,
            widths=[1.8, 2.0, 1.8, 2.2, 2.0, 2.4, 1.8, 2.2], align_left_cols={0})
    B.para(doc, "ReAct делает меньше вызовов модели, но каждый следующий вызов дороже: история "
                "с результатами инструментов растёт. План делает на коротких задачах лишние "
                "вызовы — план, шаг, финальный ответ, — зато его шаги короче.")
    rows = failures
    B.table(doc, "Таблица 4 – Причины неудач", ["Режим", "max_calls", "max_tools",
                                                "plan_invalid", "context_limit", "tool_error",
                                                "wrong_answer"],
            rows, widths=[2.2, 2.1, 2.1, 2.3, 2.4, 2.0, 2.5], align_left_cols={0})
    B.figure(doc, ROOT / "report_lr4" / "success_by_group.png",
             "Рисунок 1 – Успешность по группам задач", width_cm=12.5)

    h1s(doc, "5. Разбор трейсов")
    for text in (
        "Задача 1, решили оба. ReAct: два вызова модели и один инструмент. План: четыре "
        "вызова, потому что добавил лишний шаг search_calendar_events, который вернул "
        "«No events found», — на ответ это не повлияло, но стоило двух вызовов.",
        "Задача 3, ReAct решил, план — нет. Нужен get_day_calendar_events, а план выбрал "
        "search_calendar_events с текстовым запросом; инструмент вернул «No events found», и "
        "модель ответила, что события нет. Первый неверный шаг — первый же шаг плана.",
        "Задача 38, ReAct упёрся в предел контекста. После ошибки search_files агент вызвал "
        "list_files, результат около 28 тысяч символов, история превысила 16 384 токена, "
        "сервер вернул 400. Эпизод закончился причиной context_limit и текстом о пределе "
        "контекста, а не молчаливой обрезкой истории.",
        "Задача 30, неудача из-за формулировки. ReAct искал файл запросом «hawaii vacation», "
        "search_files ответил «No files found», и агент сдался. План дошёл до list_files и "
        "ответил верно. Первый неверный шаг — выбор инструмента поиска по тексту там, где "
        "нужен перебор файлов.",
    ):
        B.bullet(doc, text)
    B.para(doc, "Полные трейсы этих четырёх эпизодов лежат в report_lr4/traces.md: вход модели "
                "на каждом шаге, её ответ, результат инструмента и первый шаг, где эпизод "
                "пошёл не так.")

    h1s(doc, "6. Выводы и границы")
    B.para(doc, "Plan-then-execute проиграл с заметным отрывом: 10 из 30 против 18 из 30. "
                "Причина не одна. Во-первых, план фиксирует инструменты до чтения данных, а на "
                "этом стенде уже первый шаг часто требует выбора: перебрать события дня "
                "get_day_calendar_events или искать по тексту search_calendar_events. Ошибка в "
                "этом выборе не исправляется до конца эпизода (задача 3). Во-вторых, шаг плана "
                "требует попасть в жёсткий формат: модель видит только один инструмент и должна "
                "вернуть именно его вызов, иначе шаг пропускается — отсюда 12 ошибок "
                "инструментов против 3 у ReAct. В-третьих, план не умеет добавлять шаги: если "
                "после первого результата выясняется, что нужен другой инструмент, эпизод "
                "теряет этот шаг.")
    B.para(doc, "ReAct оказался успешнее, но дороже по токенам: медиана 13,2 тыс. токенов "
                "против 4,8 тыс. у плана. Зато ReAct делает меньше вызовов модели: у плана "
                "минимум три вызова на любую задачу — сам план, шаг и финальный ответ. Цена ReAct — "
                "нестабильность на длинных результатах: один эпизод закончился пределом "
                "контекста 16 384 токена после list_files, вернувшего около 28 тысяч символов.")
    B.para(doc, "Границы: одна модель и один стенд, по одному эпизоду на задачу и режим, "
                "температура 0, лимиты одинаковые; малое число задач не позволяет утверждать "
                "статистическую значимость различий.")
    B.para(doc, "Кодогенерация: обвязка, оба режима, разбор трейсов и сборка отчёта написаны с "
                "помощью ассистента на основе языковой модели. Проверено четырьмя проверками "
                "п. 3.4, повторным пересчётом таблиц из сохранённых трейсов и сверкой числа "
                "эпизодов с манифестом задач.")

    h1s(doc, "Приложение А. Как воспроизвести")
    B.code_block(doc, "python checks_lr4.py\n"
                      "python exp_lr4.py --which manifest\n"
                      "python exp_lr4.py --which debug\n"
                      "python exp_lr4.py --which main\n"
                      "python analyze_lr4.py && python traces_lr4.py\n"
                      "python scripts/build_report_lr4_docx.py")
    B.para(doc, "Нужен сервер модели из ЛР1 с флагом --jinja: без него сервер вернёт вызов "
                "инструмента текстом, и агент не сможет работать.")

    out = ROOT / "report_lr4.docx"
    doc.core_properties.title = "ЛР4. Агент с инструментами"
    doc.save(out)
    print("собран " + out.name + ": " + str(round(out.stat().st_size / 1024)) + " КБ")
    return out


if __name__ == "__main__":
    build()
