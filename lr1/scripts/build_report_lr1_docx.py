#!/usr/bin/env python
"""Отчёт ЛР1 в оформлении образца: титульный лист и четыре страницы.

    python scripts/build_report_lr1_docx.py

Оформление берётся из каркаса ЛР0 (шрифты, поля, таблицы), титульный лист —
из образца: шапка ТПУ, данные студента и преподавателя.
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

WORK_NO = "1"
THEME = "Инференс и развёртывание языковой модели: время ответа и нагрузка"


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
    t.style = "Table Grid"
    t.alignment = 1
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
    summary = json.loads((ROOT / "report_lr1" / "summary.json").read_text(encoding="utf-8"))
    exp1, exp2, exp3 = summary["exp1"], summary["exp2"], summary["exp3"]

    doc = Document()
    B.setup_styles(doc)
    B.setup_section(doc)
    title_page(doc)

    p = doc.add_paragraph()
    p.paragraph_format.page_break_before = True
    p.paragraph_format.space_after = Pt(0)

    h1s(doc, "1. Вопрос, прогноз и результат")
    B.para(doc, "Главный вопрос: из чего складывается время ответа языковой модели и как оно "
                "меняется, когда пользователей становится много? Измерения сделаны на собственном "
                "сервере llama.cpp с моделью Qwen3-4B-Instruct-2507 (Q4_K_M) на CPU: Ryzen 7 5800H, "
                "8 ядер, 14 ГБ, без GPU. Всего 96 запросов в трёх сериях.")

    B.table(doc, "Таблица 1 – Прогноз перед опытами и полученный результат",
            ["Показатель", "Прогноз", "Факт"],
            [["Зависимость TTFT от длины", "линейная, ≈18 мс/токен", "17,4–19,0; на 4096 — 23,1"],
             ["TPOT", "110–150 мс", "115–135 мс"],
             ["Пределы для CPU", "TTFT p90 ≤ 60 с, TPOT ≤ 0,5 с", "приняты те же"],
             ["Кто укладывается в пределы", "1 и 2 клиента", "16/16, 16/16, 0/16"],
             ["Рост пропускной способности", "не более 1,5×", "3,5 → 4,6 ток/с (1,31×)"]],
            widths=[5.6, 5.4, 5.4], align_left_cols={0})

    B.para(doc, "Прогноз подтвердился во всех пунктах. Оговорка: строка про TTFT записана после "
                "первой серии (см. forecast_lr1.md), для TPOT и нагрузки прогноз сделан до опытов.")

    h1s(doc, "2. Сервер и паспорт")
    B.para(doc, "Модель в формате GGUF Q4_K_M, 2,33 ГБ, SHA-256 файла 2fde00ce…464e; сервер llama.cpp "
                "сборки b13171. Контекст задан явно (16 384 токена), иначе сервер возьмёт максимум "
                "модели; температура и ignore_eos передаются в каждом запросе.")

    B.table(doc, "Таблица 2 – Паспорт сервера",
            ["Параметр", "Значение"],
            [["Модель", "Qwen3-4B-Instruct-2507, Q4_K_M, 36 слоёв, 8 KV-голов, head_dim 128"],
             ["Сервер", "llama.cpp b13171 (commit 88405c1af), Windows x64 CPU"],
             ["Команда", "llama-server -m <gguf> -c 16384 -np 1 -t 8 --jinja"],
             ["KV-кеш", "144 КБ на токен; 16 384 токена = 2304 МиБ (сверено с журналом)"],
             ["Железо", "Ryzen 7 5800H, 8 ядер / 16 потоков, 14 ГБ ОЗУ, GPU нет"]],
            widths=[3.6, 12.4], align_left_cols={0, 1})

    B.para(doc, "Память весов: файл Q4_K_M весит 2,33 ГБ; при 4 млрд параметров это около "
                "4,7 бита на параметр. Вместе с KV-кешем на 16 384 токена (2304 МиБ) модель "
                "занимает около 4,6 ГБ памяти.")

    h1s(doc, "3. Эксперимент 1: длина запроса и TTFT")
    def ru(text) -> str:
        return str(text).replace(".", ",")

    rows = [[str(r[0]), ru(r[2]), ru(r[3]), ru(r[4]), ru(r[5])] for r in exp1]
    B.table(doc, "Таблица 3 – TTFT и скорость prefill по длине запроса (по 5 запросов)",
            ["Длина, токенов", "TTFT медиана, с", "TTFT p90, с", "prefill, ток/с", "TPOT, мс"],
            rows, widths=[3.4, 3.4, 3.2, 3.2, 2.8])

    B.figure(doc, ROOT / "report_lr1" / "figures" / "exp1_ttft.png",
             "Рисунок 1 – Время до первого токена в зависимости от длины запроса", width_cm=8.6)

    B.para(doc, "Скорость prefill держится около 55 ток/с и падает до 43 на 4096: внимание растёт "
                "как O(L²). Отсюда же рост TPOT на длинном запросе: на каждом шаге читается уже "
                "четырёхтысячный KV-кеш.")

    B.para(doc, "Один замер серии — первый запрос длины 128 — получил TTFT 0,12 с: сработал кеш "
                "префикса от предыдущего прогона с тем же request_id (len128-1). Медиана по пяти "
                "замерам от этого почти не меняется (2,27 с; без него 2,32 с), и вывод о линейном "
                "росте TTFT на нём не держится.")

    B.table(doc, "Таблица 4 – Кеш префикса: один и тот же запрос на 2048 токенов трижды",
            ["Попытка", "TTFT, с", "Комментарий"],
            [["1", "45,35", "префикс считается заново"],
             ["2", "0,14", "префикс взят из кеша"],
             ["3", "0,14", "то же"]],
            widths=[2.6, 3.0, 10.4], align_left_cols={2})

    B.para(doc, "Со второго раза TTFT меньше в 320 раз: платить приходится только за новые токены. "
                "Именно на это опирается агент из ЛР4 — системная инструкция и описания инструментов "
                "не пересчитываются на каждом шаге.")

    h1s(doc, "4. Эксперимент 2: длина ответа и скорость генерации")
    rows = [[str(r[0]), ru(r[2]), ru(r[3]), ru(r[4])] for r in exp2["rows"]]
    B.table(doc, "Таблица 5 – Время ответа при разной длине генерации (prompt 1024 токена)",
            ["Длина ответа, токенов", "TTFT, с", "TPOT, мс", "Полное время, с"],
            rows, widths=[5.0, 3.8, 3.6, 3.6])

    B.figure(doc, ROOT / "report_lr1" / "figures" / "exp2_fit.png",
             "Рисунок 2 – Полное время ответа от числа выходных токенов", width_cm=8.6)

    fit = exp2["fit"]
    B.para(doc, f"Аппроксимация по 20 точкам: t = {ru(f'{fit['intercept_s']:.2f}')} с + "
                f"{ru(f'{fit['slope_s_per_token'] * 1000:.1f}')} мс × N, "
                f"R² = {ru(f'{fit['r2']:.3f}')}. Свободный член совпадает с TTFT, наклон — с медианой TPOT. Нижняя граница "
                "по полосе памяти (2,33 ГБ / ~40 ГБ/с ≈ 58 мс) не достигается: TPOT хуже в 2–2,4 раза, "
                "потому что на каждом шаге читается ещё и KV-кеш.")

    h1s(doc, "5. Эксперимент 3: нагрузка")
    rows = [[str(r[0]), str(r[1])] + [ru(x) for x in r[2:]] for r in exp3["levels"]]
    B.table(doc, "Таблица 6 – Уровни нагрузки (1024 токена запрос, 128 ответ, -np 4)",
            ["Клиентов", "Запросов", "TTFT мед., с", "TTFT p90, с", "TPOT, мс", "ток/с", "запросов/с"],
            rows, widths=[2.2, 2.4, 2.6, 2.6, 2.2, 2.0, 2.4])

    B.figure(doc, ROOT / "report_lr1" / "figures" / "exp3_load.png",
             "Рисунок 3 – Задержка и пропускная способность при 1, 2 и 4 клиентах", width_cm=14.0)

    B.para(doc, "Пределы выбраны до опыта: TTFT p90 ≤ 60 с и медиана TPOT ≤ 0,5 с — режим фонового "
                "помощника, потому что один запрос на 1024 токена стоит ≈20 с до первого токена. "
                "Один и два клиента укладываются, четыре — нет (81,2 с). Пропускная способность "
                "выросла всего в 1,31 раза: узкое место — полоса памяти. TTFT почти равен времени "
                "одиночного запроса, умноженному на число клиентов: prefill последовательный. "
                "KV-кеша хватает на 14 таких запросов, значит очередь не из-за кеша.")

    h1s(doc, "6. Проверки, выводы и границы")
    for text in (
        "арифметика метрик: t0 = 0, t1 = 0,4 с, tN = 2,4 с, N = 101 → TTFT 400 мс, TPOT 20 мс;",
        "max_tokens = 64 с ignore_eos возвращает ровно 64 токена;",
        "два одинаковых запроса при температуре 0 сравнены: в этом прогоне тексты совпали; жадное "
        "декодирование не гарантирует побитового совпадения, и повторный прогон может дать расхождение;",
        "ёмкость KV-кеша 2304 МиБ совпала со строкой журнала запуска.",
    ):
        B.bullet(doc, text)

    B.para(doc, "Выводы. Время ответа раскладывается на две части: prefill ≈18 мс на токен запроса "
                "и decode ≈137 мс на токен ответа. TTFT растёт линейно по длине запроса (на 4096 — "
                "с квадратичной поправкой), TPOT от длины ответа почти не зависит, но растёт с длиной "
                "контекста. При нагрузке TTFT линейно растёт по числу клиентов, TPOT — из-за "
                "конкуренции за полосу памяти; предельная нагрузка на этом оборудовании — два клиента.")

    B.para(doc, "Границы: измерения на CPU без GPU, числа не переносятся на T4; модель квантована "
                "в Q4_K_M; серия 1 идёт с одним слотом, серия 3 — с четырьмя, поэтому TTFT на четырёх "
                "клиентах отражает и очередь, и разделение контекста.")

    B.para(doc, "Что это значит для ЛР2–ЛР8. Во всех следующих работах тот же сервер с одним "
                "слотом: запросы идут последовательно, поэтому серия из десятков задач занимает "
                "часы. Агент из ЛР4 в каждом вызове заново отправляет системную инструкцию и "
                "описания двадцати четырёх инструментов — это несколько тысяч токенов; кеш префикса "
                "ускоряет их повторную обработку в триста двадцать раз, и без него каждый шаг "
                "агента стоил бы десятки секунд.")

    B.para(doc, "Кодогенерация: клиент-измеритель, генератор запросов и сборка отчёта написаны "
                "с помощью ассистента на основе языковой модели. Проверено четырьмя проверками п. 3.4, "
                "пересчётом всех таблиц из results.jsonl и ручной сверкой чисел с summary.json.")

    h1s(doc, "Приложение А. Как воспроизвести")
    B.para(doc, "Сервер запускается отдельной командой, затем три серии и сборка сводок; перед "
                "итоговыми запусками рабочее дерево должно быть чистым.")
    B.code_block(doc, "llama-server -m <gguf> -c 16384 -np 1 -t 8 --jinja --alias qwen3-4b\n"
                      "python checks_lr1.py\n"
                      "python exp1.py\n"
                      "python exp2.py\n"
                      "llama-server ... -np 4      # перед экспериментом 3\n"
                      "python exp3.py --slots 4\n"
                      "python analyze_lr1.py && python scripts/make_report_pdf_lr1.py")
    B.para(doc, "Сводки лежат в MLflow: mlflow ui --backend-store-uri sqlite:///mlflow.db. "
                "Каждый запуск сохраняет config.yaml, metadata.json, results.jsonl и metrics.json; "
                "числа отчёта пересчитываются из results.jsonl скриптом analyze_lr1.py.")

    out = ROOT / "report_lr1.docx"
    doc.core_properties.title = "ЛР1. Инференс и развёртывание языковой модели"
    doc.save(out)
    print(f"собран {out.name}: {out.stat().st_size / 1024:.0f} КБ")
    return out


if __name__ == "__main__":
    build()
