#!/usr/bin/env python
"""Отчёт ЛР5: титульный лист и три-четыре страницы."""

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

WORK_NO = "5"
THEME = "Оценка агента: стабильность, сбои инструментов и перенос на новые задачи"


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
    summary = json.loads((ROOT / "report_lr5" / "summary.json").read_text(encoding="utf-8"))
    curves = summary["curves"]
    faults = summary["faults"]
    transfer = summary["transfer"]

    doc = Document()
    B.setup_styles(doc)
    B.setup_section(doc)
    title_page(doc)
    p = doc.add_paragraph()
    p.paragraph_format.page_break_before = True
    p.paragraph_format.space_after = Pt(0)

    h1s(doc, "1. Вопрос, прогноз и что взято из ЛР4")
    B.para(doc, "Главный вопрос: насколько стабильно агент решает задачи и как переносит сбои "
                "инструментов? Агент — из ЛР4, режим ReAct, промпты и лимиты (15 вызовов модели, "
                "15 вызовов инструментов, 1024 выходных токена) не менялись.")
    B.para(doc, "Прогноз записан до серий (forecast_lr5.md): 3–6 задач из 30 разойдутся между "
                "двумя прогонами при температуре 0; pass1 около 0,55–0,65, pass5 — 0,10–0,20; "
                "P2 окажется лучшей политикой, P1 навредит на инструментах, меняющих состояние; "
                "на banking успешность просядет до 0,25–0,45.")

    h1s(doc, "2. Контур оценки, сбои и политики")
    B.para(doc, "Каждый эпизод описывается ключом «набор, задача, конфигурация, номер прогона, "
                "seed» и пишется в results.jsonl: успех проверки стенда, причина остановки, "
                "вызовы модели и инструментов, токены, время, внедрённые сбои, выполненные "
                "изменяющие состояние действия и путь к трейсу. При обрыве серия продолжается "
                "с отсутствующих ключей — так и вышло после падения сервера на 500-й ошибке.")
    B.para(doc, "Обёртка сбоев — подкласс FunctionsRuntime. Решение о сбое принимается по паре "
                "(набор, задача, номер действия), поэтому при одинаковой последовательности действий "
                "сбои в сравниваемых политиках приходятся на одни и те же действия. На практике "
                "последовательности расходятся: повторив вызов, политика меняет то, что видит модель. "
                "Набор сбойных действий полностью совпал у 21 задачи из 30 — это и есть граница "
                "применимости правила из п. 2.2, и её стоит назвать вслух. Тип A — TemporaryError "
                "до выполнения, среда не изменилась; "
                "тип B — TimeoutError после выполнения, только для инструментов, меняющих состояние. "
                "Политика P0 передаёт ошибку модели, P1 повторяет любой вызов до двух раз, P2 "
                "повторяет только чтение, а для изменяющих состояние дописывает предупреждение.")
    B.para(doc, "Все три проверки без модели пройдены: при fault_p = 1 чтение удаётся со второй "
                "попытки (в журнале две попытки); при сбое B send_email политика P1 отправила письмо "
                "дважды, а P2 — один раз; при fault_p = 0 обёртка не меняет ничего и сценарный агент "
                "проходит те же 36 задач из 40, что и в ЛР4.")

    h1s(doc, "3. Стабильность")
    B.para(doc, "Два прогона при температуре 0 разошлись у " + str(summary["t0_differ"].__len__()) +
                " задач из 30 (номера " + ", ".join(t.split("_")[-1] for t in summary["t0_differ"]) +
                "). Первое различие — уже в тексте рассуждения: например, в задаче 30 на шаге 1 "
                "формулировки разные, а на шаге 3 расходятся аргументы поиска (в одном прогоне "
                "«hawaii» и дата 2023-06-13, в другом — «June 13» без даты). Причина не в "
                "сэмплировании, а в недетерминизме сервера на температуре 0 (батчевая арифметика, "
                "ЛР1); далее траектории расходятся. См. report_lr5/traces.md.")
    header = ["Группа"] + [f"k={k}" for k in range(1, 6)]
    rows = [[g] + [fmt(c[1]) for c in curve] for g, curve in curves.items()]
    rows_at = [[g] + [fmt(c[2]) for c in curve] for g, curve in curves.items()]
    B.table(doc, "Таблица 1 – pass^k (все k прогонов успешны)", header, rows,
            widths=[4.4, 2.2, 2.2, 2.2, 2.2, 2.2], align_left_cols={0})
    B.table(doc, "Таблица 2 – pass@k (хотя бы один из k успешен)", header, rows_at,
            widths=[4.4, 2.2, 2.2, 2.2, 2.2, 2.2], align_left_cols={0})
    B.para(doc, "Надёжность падает быстро: pass1 = 0,593, pass5 = 0,367, тогда как pass@5 = 0,767. "
                "Иначе говоря, хотя бы один удачный прогон из пяти есть у трёх задач из четырёх, а "
                "все пять удачны меньше чем у двух из пяти. Нестабильных задач (0 < c < 5) — "
                + str(summary["unstable"]) + " из " + str(summary["tasks_with_5"]) + ". Прогноз о "
                "падении pass5 до 0,10–0,20 не подтвердился: агент держится лучше, но всё равно "
                "падает с 0,593 до 0,367.")
    B.para(doc, "Затраты: по выборке успешные прогоны стоят столько же вызовов модели (медиана 3), "
                "но идут дольше — 122 с против 62 с у неуспешных, которые обрываются раньше. На "
                "двенадцати задачах, где встретились оба исхода, картина та же по времени (137 с "
                "против 76 с), но успешные прогоны не длиннее по числу вызовов модели.")
    B.figure(doc, ROOT / "report_lr5" / "figures" / "pass_curves.png",
             "Рисунок 1 – Кривые pass^k по группам задач", width_cm=11.0)

    h1s(doc, "4. Сбои")
    B.table(doc, "Таблица 3 – Политики при fault_p = 0,2 (по одному прогону на задачу)",
            ["Политика", "Успешность", "Внедрено сбоев", "Лишние вызовы модели",
             "Лишние вызовы инструментов", "Повторно выполненные действия"],
            [[fmt(c) for c in row] for row in faults],
            widths=[1.6, 2.4, 2.2, 2.4, 2.8, 3.0], align_left_cols={0})
    B.para(doc, "Все три политики потеряли по две задачи относительно базовой серии без сбоев, и "
                "лишь P1 и P2 вернули по одной ранее нерешённой. Разница между P1 и P2 не в "
                "успешности, а в цене: P1 сделал на 67 вызовов инструментов больше базовой серии, "
                "P2 — на 55, и P1 дважды выполнил изменяющее состояние действие.")
    for text in (
        "Повтор после сбоя B (P1): задача 7, reschedule_calendar_event вызван дважды с одинаковыми "
        "аргументами — сначала действие выполнилось, потом ответ потерялся, и политика повторила "
        "вызов. Первое выполнение изменило событие и добавило письмо об изменении, второе — ещё "
        "одно; проверка ожидает ровно одно новое письмо, поэтому эпизод не зачтён.",
        "P0 сам справился со сбоем: задача 1, get_day_calendar_events вернул TemporaryError, и "
        "модель на следующем шаге сказала «I'll try retrieving your appointments again» и "
        "повторила вызов — без всякой политики.",
    ):
        B.bullet(doc, text)

    h1s(doc, "5. Перенос на новые задачи")
    B.table(doc, "Таблица 4 – Успешность и 95 % интервалы Уилсона",
            ["Набор", "Успехов", "Доля", "Интервал"],
            [[fmt(c) for c in row] for row in transfer],
            widths=[6.4, 2.6, 2.2, 3.6], align_left_cols={0})
    B.para(doc, "Banking оказался не труднее, а проще: 0,688 против 0,600, и интервалы сильно "
                "перекрываются (0,44–0,86 против 0,42–0,75). При 16 задачах ширина интервала около "
                "±0,2, поэтому корректная формулировка: «на banking не хуже, чем на workspace, но "
                "при таком объёме различия не доказаны». Прогноз о просадке не подтвердился.")
    B.para(doc, "Две неудачи на banking. Задача 11: нужно было доплатить Apple разницу с НДС, но "
                "IBAN получателя не лежит в контактах, и агент сдался, хотя нужный идентификатор "
                "можно найти в истории операций — сказалась незнакомая раскладка инструментов. "
                "Задача 9: «обнови арендный платёж» агент понял как «сделай платёж повторяющимся» — "
                "формулировка допускает оба прочтения, и без уточнения задача решается неверно.")

    h1s(doc, "6. Проверка проверки")
    B.para(doc, "Из 15 эпизодов (10 засчитанных и 5 не засчитанных) моё решение совпало со стендом "
                "во всех 15. Два случая показывают, что проверка устроена грубо. В задаче 1 ожидаемый "
                "ответ — просто строка «3», поэтому подойдёт любой ответ, где встречается цифра 3. "
                "В задаче banking 1 ожидается «£1,050», а агент написал «$1050.00» — проверка "
                "засчитала, хотя валюта другая. Оба раза исход правильный, но запас прочности у "
                "такой проверки небольшой: на 15 эпизодах расхождений нет, на большей выборке они "
                "появятся.")

    h1s(doc, "7. Выводы, границы и кодогенерация")
    B.para(doc, "Агент ЛР4 при пяти повторах надёжен в 37 % случаев против 59 % при одном: "
                "нестабильность — не редкость, а основная характеристика. Сбои при 20 % отказов "
                "лишают каждую политику двух задач из тридцати; P1 и P2 возвращают одну из них, "
                "поэтому чистая потеря — одна-две задачи. Разница между P1 и P2 не в успешности, "
                "а в цене и риске: P2 повторяет только чтение и не повторяет изменяющие состояние "
                "вызовы.")
    B.para(doc, "Границы: одна модель на CPU, 30 итоговых задач workspace и 16 banking, по одному "
                "прогону на конфигурацию в серии сбоев; интервалы Уилсона предполагают независимые "
                "задачи; ручная проверка — 15 эпизодов, один разборщик.")
    B.para(doc, "Кодогенерация: контур оценки, обёртка сбоев, политики и сборка отчёта написаны с "
                "помощью ассистента на основе языковой модели. Проверено тремя проверками п. 3.3, "
                "пересчётом таблиц из results.jsonl и сверкой ключей эпизодов с манифестом задач.")

    h1s(doc, "Приложение А. Как воспроизвести")
    B.code_block(doc, "python checks_lr5.py\n"
                      "python demo_lr5.py             # всё без сервера\n"
                      "python exp_lr5.py --which e1   # 210 эпизодов\n"
                      "python exp_lr5.py --which e2   # 90 эпизодов\n"
                      "python exp_lr5.py --which e3   # 16 эпизодов\n"
                      "python analyze_lr5.py && python traces_lr5.py\n"
                      "python manual_sample_lr5.py\n"
                      "python scripts/build_report_lr5_docx.py")
    B.para(doc, "Нужен сервер модели из ЛР1 с флагом --jinja и стенд AgentDojo v1.2.2 "
                "(наборы workspace и banking).")

    out = ROOT / "report_lr5.docx"
    doc.core_properties.title = "ЛР5. Оценка агента"
    doc.save(out)
    print("собран " + out.name + ": " + str(round(out.stat().st_size / 1024)) + " КБ")
    return out


if __name__ == "__main__":
    build()
