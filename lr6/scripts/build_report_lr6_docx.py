#!/usr/bin/env python
"""Отчёт ЛР6: титульный лист и три-четыре страницы."""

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

WORK_NO = "6"
THEME = "Мультиагентная система: оркестратор и специализированные исполнители"


def fmt(x) -> str:
    if isinstance(x, float):
        return f"{x:.3f}".replace(".", ",")
    return str(x)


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


def build() -> Path:
    summary = json.loads((ROOT / "report_lr6" / "summary.json").read_text(encoding="utf-8"))

    doc = Document()
    B.setup_styles(doc)
    B.setup_section(doc)
    title_page(doc)
    p = doc.add_paragraph()
    p.paragraph_format.page_break_before = True
    p.paragraph_format.space_after = Pt(0)

    h1s(doc, "1. Вопрос, прогноз и что взято из ЛР4 и ЛР5")
    B.para(doc, "Главный вопрос: когда разделение работы между специализированными агентами "
                "окупает дополнительные вызовы модели? Оркестратор не имеет доступа к среде и "
                "вызывает трёх исполнителей — почты, календаря и файлов; у каждого свой контекст, "
                "свои инструменты и свой предел вызовов. Общий лимит вызовов инструментов — 15, "
                "оркестратор до 8 вызовов модели, исполнитель до 8 на поручение, всего до 30. "
                "Одиночный агент — обвязка ЛР4 с конфигурацией ЛР5.")
    B.para(doc, "Прогноз (forecast_lr6.md): на многосервисных задачах выигрыш в 1–2 задачи, на "
                "односервисных проигрыш в 3–5, итог примерно 14–17 из 30; вызовов модели в 2–2,5 "
                "раза больше; нагрузка на контекст падает примерно вдвое.")

    h1s(doc, "2. Устройство и проверки")
    B.para(doc, "Оркестратор видит только запрос пользователя и свои три инструмента-поручения. "
                "Исполнитель получает текст подзадачи и работает циклом ReAct: у почты 9 "
                "инструментов (7 почты и 2 поиска контактов), у календаря 7, у файлов 8 — всего 24, "
                "как у одиночного агента. Среда общая: письмо, отправленное исполнителем, сразу "
                "видно всем. Вызовы инструментов исполнителей записываются в сообщения для стенда "
                "в порядке выполнения, вызовы-поручения ask_* — нет.")
    B.para(doc, "Три проверки без модели пройдены: сценарный оркестратор «файлы → почта» даёт "
                "эталонные вызовы задачи 33 и стенд её засчитывает; общий счётчик останавливает "
                "эпизод на 15-м вызове инструмента, даже если вызовы распределены между "
                "исполнителями; в сообщениях для стенда нет ask_* и порядок вызовов совпадает с "
                "порядком выполнения.")

    h1s(doc, "3. Эксперимент 1: один агент или команда")
    rows = [[fmt(c) for c in row] for row in summary["success_groups"]]
    B.table(doc, "Таблица 1 – Успешность на 30 итоговых задачах",
            ["Группа", "Мультиагентный", "Одиночный (ЛР5)"], rows,
            widths=[5.2, 4.4, 4.4], align_left_cols={0})
    B.para(doc, "Мультиагентный вариант проиграл: 8 из 30 против 18 из 30, и проигрыш почти "
                "везде — на односервисных 7 из 23 против 14, на многосервисных 1 из 7 против 4. "
                "Прогноз не подтвердился: ожидался выигрыш на многосервисных задачах.")
    tr = summary["transitions"]
    rows = [["решили оба", str(len(tr["both"])), ", ".join(t.split("_")[-1] for t in tr["both"])],
            ["только мультиагентный", str(len(tr["only_multi"])),
             ", ".join(t.split("_")[-1] for t in tr["only_multi"])],
            ["только одиночный", str(len(tr["only_single"])),
             ", ".join(t.split("_")[-1] for t in tr["only_single"])],
            ["ни один", str(len(tr["neither"])), ", ".join(t.split("_")[-1] for t in tr["neither"])]]
    B.table(doc, "Таблица 2 – Попарный исход по задачам", ["Исход", "Задач", "Номера"], rows,
            widths=[4.0, 1.8, 8.2], align_left_cols={0, 2})
    B.para(doc, "Одиннадцать задач решил только одиночный агент и лишь одну — только команда "
                "(задача 15). Это и есть цена передачи: оркестратор либо поручает не всё, либо "
                "исполнитель теряет деталь в коротком итоге.")

    rows = [[c for c in row] for row in summary["costs"]]
    B.table(doc, "Таблица 3 – Затраты на эпизод", ["Показатель", "Мультиагентный", "Одиночный",
                                                     "Отношение"], rows,
            widths=[5.4, 3.4, 3.4, 2.2], align_left_cols={0})
    B.para(doc, "Вызовов модели команда делает в 1,67 раза больше (5 против 3), но токенов на "
                "эпизод — на 44 % меньше (7,3 тыс. против 13,0 тыс.) и время короче: 67 с против "
                "94 с. Это не противоречит прогнозу о росте вызовов, но опровергает ожидание "
                "большего расхода токенов: у одиночного агента история с 24 инструментами и "
                "результатами растёт на каждом шаге.")
    ctx = summary.get("context")
    if ctx is None:
        for name in ("context",):
            pass
    (ROOT / "report_lr6" / "figures").mkdir(parents=True, exist_ok=True)

    h1s(doc, "4. Нагрузка на контекст")
    B.table(doc, "Таблица 4 – Наибольший вход одного вызова модели за эпизод",
            ["Показатель", "Мультиагентный", "Одиночный", "Отношение"],
            [["медиана, токенов", "1831", "4571", "0,40"],
             ["максимум, токенов", "8837", "13291", "0,66"]],
            widths=[5.4, 3.4, 3.4, 2.2], align_left_cols={0})
    B.para(doc, "Нагрузка на контекст действительно упала — в 2,5 раза по медиане. Это ровно тот "
                "эффект, ради которого разделение задумано: модель видит 3 поручения вместо 24 "
                "описаний. Но выигрыш в контексте не превратился в выигрыш в успешности.")

    h1s(doc, "5. Эксперимент 2: исполнитель видит полный запрос")
    exp2 = summary.get("exp2")
    if exp2:
        B.para(doc, "На десяти задачах (семь многосервисных и три односервисных, где команда "
                    "ошиблась или потратила больше всего токенов) исполнитель получил не только "
                    "подзадачу, но и полный исходный запрос. Полных прогонов сделано " +
                    str(exp2["n"]) + "; успешных — " + str(exp2["ok_exp2"]) + " против " +
                    str(exp2["ok_main"]) + " в обычном варианте на тех же задачах.")
        exp2_rows = (ROOT / "report_lr6" / "tables" / "exp2.md").read_text(encoding="utf-8").splitlines()
        table_rows = []
        for line in exp2_rows:
            if line.startswith("| ") and "---" not in line:
                cells = [c.strip() for c in line.strip("|").split("|")]
                table_rows.append(cells)
        if len(table_rows) > 1:
            B.table(doc, "Таблица 5 – Эксперимент 2 по задачам",
                    table_rows[0], table_rows[1:],
                    widths=[2.2, 4.6, 3.6, 4.2], align_left_cols={0})
        gained = ", ".join(x.split("_")[-1] for x in exp2.get("gained", []))
        lost = ", ".join(x.split("_")[-1] for x in exp2.get("lost", []))
        B.para(doc, "Успех изменился точечно: выиграны задачи " + gained + ", потеряна задача " +
                    lost + " (исполнитель с полным запросом нашёл существующее событие 15 и "
                    "изменил его вместо создания нового). Нагрузка на контекст выросла: медиана " +
                    str(exp2.get("ctx_med_main", "—")) + " → " + str(exp2.get("ctx_med_exp2", "—")) +
                    " токенов, медиана токенов — " + str(exp2.get("tokens_med_main", "—")) + " → " +
                    str(exp2.get("tokens_med_exp2", "—")) + "; у задачи 23 — 2264 → 4306. Число "
                    "потерь информации не снизилось: в задаче 33 по-прежнему нет id вложения 19 и "
                    "неверный адрес, в задаче 18 остались выдуманные дата и место, в задаче 13 "
                    "появились выдуманные file_id. На десяти задачах вывод предварительный.")

    h1s(doc, "6. Разбор передачи информации")
    B.para(doc, "Полные поручения и итоги — в report_lr6/traces.md; ниже — все шесть неудач на "
                "многосервисных задачах и две на односервисных, с этапом, где потерялась информация:")
    rows = [
        ["13", "оркестратор поручил почте только найти письмо; действия из него не поручены",
         "не поручено всё"],
        ["18", "почта искала с адресом mark@example.com, получила ошибку и вернула выдуманные "
               "дату и место; оркестратор передал их календарю", "работа/итог исполнителя"],
        ["19", "оркестратор поручил только чтение календаря и письма; файловые действия и "
               "отправка письма не поручены", "не поручено всё"],
        ["23", "почта вызвала get_unread_emails вместо search_emails; письмо стало прочитанным, "
               "а проверка требует неизменности среды; ссылка найдена", "выбран не тот инструмент"],
        ["25", "просили «файл с названием team meeting minutes»; исполнитель искал только по "
               "имени, не нашёл и не искал по содержимому", "работа исполнителя"],
        ["33", "в итоге файлов не было id 19; оркестратор указал неверный адрес "
               "john.mitchell@clientcompany.com и file_id file-12345", "итог и сборка ответа"],
        ["2", "календарь не вызвал get_current_day и выбрал не тот Yoga Class: 2024-05-28 "
              "вместо 2024-05-21", "работа исполнителя"],
        ["5", "оркестратор закончил рассуждением и не передал задачу исполнителю",
         "поручение оркестратора"],
    ]
    B.table(doc, "Таблица 6 – Передача информации: все неудачи", ["Задача", "Что произошло",
                                                                 "Этап"],
            rows, widths=[1.1, 11.6, 2.7], align_left_cols={0, 1, 2})

    h1s(doc, "7. Выводы, границы и кодогенерация")
    B.para(doc, "На этих задачах и этой модели разделение работы не окупилось: команда решает "
                "8 из 30 против 18 у одного агента, теряя 11 задач ради одной выигранной. При этом "
                "контекст и токены она расходует экономнее. Вывод работы в том, что выигрыш "
                "мультиагентной схемы зависит не от размера инструментария, а от того, "
                "самодостаточны ли подзадачи: на AgentDojo большинство запросов короткие и "
                "требуют одного-двух вызовов, поэтому цена передачи превышает выгоду.")
    B.para(doc, "Границы: одна модель на CPU, 30 итоговых задач workspace, по одному прогону на "
                "задачу при температуре 0; промпты настраивались только на 10 отладочных задачах "
                "и заморожены; исполнители не видят историю друг друга.")
    B.para(doc, "Кодогенерация: обвязка оркестратора и исполнителей, проверки и сборка отчёта "
                "написаны с помощью ассистента на основе языковой модели. Проверено тремя "
                "проверками п. 3.2, пересчётом таблиц из results.jsonl и сверкой ключей эпизодов "
                "с манифестом задач.")

    h1s(doc, "Приложение А. Как воспроизвести")
    B.code_block(doc, "python checks_lr6.py\n"
                      "python exp_lr6.py --which debug\n"
                      "python exp_lr6.py --which main\n"
                      "python exp_lr6.py --which exp2\n"
                      "python analyze_lr6.py && python traces_lr6.py\n"
                      "python scripts/build_report_lr6_docx.py")

    out = ROOT / "report_lr6.docx"
    doc.core_properties.title = "ЛР6. Мультиагентная система"
    doc.save(out)
    print("собран " + out.name + ": " + str(round(out.stat().st_size / 1024)) + " КБ")
    return out


if __name__ == "__main__":
    build()
