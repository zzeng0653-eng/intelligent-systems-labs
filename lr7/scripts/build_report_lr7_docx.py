#!/usr/bin/env python
"""Отчёт ЛР7: титульный лист и три-четыре страницы."""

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

WORK_NO = "7"
THEME = "Наблюдаемость и регрессия: трейсинг и регрессионный гейт в CI"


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
    summary = json.loads((ROOT / "report_lr7" / "summary.json").read_text(encoding="utf-8"))
    divergence = json.loads((ROOT / "report_lr7" / "divergence.json").read_text(encoding="utf-8"))

    doc = Document()
    B.setup_styles(doc)
    B.setup_section(doc)
    title_page(doc)
    p = doc.add_paragraph()
    p.paragraph_format.page_break_before = True
    p.paragraph_format.space_after = Pt(0)

    h1s(doc, "1. Вопрос, версия системы и прогноз")
    B.para(doc, "Главный вопрос: как заметить, что изменение сломало задачи, которые система раньше "
                "решала, и найти место поломки? Агент — из ЛР4 в режиме ReAct с конфигурацией ЛР5; "
                "стенд AgentDojo v1.2.2, workspace, 30 итоговых задач, температура 0.")
    B.para(doc, "Версия системы описывается манифестом: коммит, SHA-256 промптов, обвязки, "
                "конфигурации, модель и сервер, версия стенда (lr7/manifest.py). Сводка каждой оценки "
                "ссылается на свой манифест.")
    B.para(doc, "Прогноз (forecast_lr7.md): обрезка результатов инструментов до 2000 символов "
                "потеряет 2–4 защищаемые задачи и даст FAIL; A/A-проверка пройдёт (PASS); цена "
                "трейсинга — единицы процентов, исходы и токены совпадут; исправление с пометкой "
                "вернёт часть потерянных задач.")

    h1s(doc, "2. Трейсинг, проверки и CI")
    B.para(doc, "Трейсы пишутся в MLflow 3 (mlflow.db): спан эпизода типа AGENT с входами и "
                "выходом, вызовы модели через mlflow.openai.autolog(), спаны инструментов типа TOOL "
                "с именем, аргументами, длиной результата и признаком ошибки. Теги трейса — задача, "
                "версия, номер прогона, итог проверки стенда; поиск — mlflow.search_traces(...). "
                "Токены в таблицах — сумма входных и выходных токенов эпизода.")
    B.para(doc, "Три проверки без модели пройдены. Логика гейта на синтетических сводках: потеря "
                "защищаемой задачи при появлении новой решённой даёт FAIL, три защищаемые задачи — "
                "REVIEW, нехватка прогона — ERROR. Отрицательный контроль: обрезка результатов до "
                "одного символа (заведомая поломка) даёт FAIL на задачах, которые сценарный агент "
                "проходил. Дерево спанов эпизода совпадает с последовательностью шагов трейса "
                "ЛР4: спаны TOOL идут в том же порядке.")
    B.para(doc, "В репозитории лежит конфигурация CI (.github/workflows/regression.yml): установка "
                "зависимостей, проверки без модели и запуск gate.py на сводках base и candidate с "
                "публикацией отчёта. Оценка с моделью в CI не запускается — для неё нужен сервер "
                "модели; сводки коммитятся в репозиторий.")
    tc = summary.get("tracing_cost") or []
    if tc:
        rows = [[str(c) for c in row] for row in tc]
        B.table(doc, "Таблица 1 – Цена трейсинга на 10 отладочных задачах",
                ["Показатель", "С трейсингом", "Без трейсинга", "Отношение"], rows,
                widths=[5.4, 3.2, 3.2, 2.4], align_left_cols={0})
        B.para(doc, "Трейсинг обошёлся без измеримой цены: медиана времени 44,7 против 45,5 с, "
                    "токены и исходы всех десяти прогонов совпали — поведение агента не изменилось.")

    h1s(doc, "3. A/A-проверка и изменение")
    gates = summary.get("gates") or []
    if gates:
        B.table(doc, "Таблица 2 – Статусы гейта", ["Сравнение", "Статус", "Причина", "Потеряно",
                                                    "Новые"], [[str(c) for c in row] for row in gates],
                widths=[2.6, 1.6, 4.6, 2.0, 1.4], align_left_cols={0, 2})
    versions = summary.get("versions_table") or []
    if versions:
        B.table(doc, "Таблица 3 – Версии системы", ["Версия", "Успешность", "Защищаемых",
                                                     "Время, с", "Токенов", "Вызовов модели"],
                [[str(c) for c in row] for row in versions],
                widths=[2.0, 2.2, 2.2, 1.8, 1.8, 2.0], align_left_cols={0})

    B.para(doc, "A/A-проверка: та же версия, прогнанная ещё три раза, дала PASS — потерь нет. "
                "База решила 54 из 90 прогонов и определила 18 защищаемых задач (все три прогона "
                "успешны); повторная серия совпала с ней по задачам и по числу успехов, значит "
                "ложной тревоги на этом объёме гейт не дал. Важная граница: во всех трёх прогонах "
                "каждой задачи исходы совпали — случайных одиночных неудач в данных нет, поэтому "
                "правило большинства здесь не проверялось на шуме.")
    B.para(doc, "Кандидат (обрезка результатов до 2000 символов) получил FAIL: потеряны три "
                "защищаемые задачи (25, 26, 35), одна новая решена (34). Улучшения не компенсируют "
                "потерь, и это правило записано в гейте.")
    B.para(doc, "Исправление (та же обрезка с пометкой «результат обрезан, уточните запрос») "
                "регрессию не убрало: FAIL, потеряно уже четыре задачи (25, 26, 27, 35). В задаче "
                "25 пометка заставила модель искать файл по содержимому, а в задаче 35 — удалить "
                "файл с неверным идентификатором (0 вместо 11).")

    h1s(doc, "4. Первые расхождения")
    B.para(doc, "Для каждой потерянной задачи сравнены спаны базы и кандидата (report_lr7/"
                "divergence.md):")
    for row in divergence.get("rows", []):
        if row["version"] != "candidate":
            continue
        task = row["task"].split("_")[-1]
        if row["first_diff_at"] > 0:
            text = ("Задача " + task + ": первое расхождение на вызове " + str(row["first_diff_at"]) +
                    " — база: " + str(row["base_call"])[:90] + ", кандидат: " +
                    str(row["cand_call"])[:90] + ".")
        else:
            text = ("Задача " + task + ": вызовы и аргументы совпали, различие в тексте ответа — "
                    "модель получила обрезанный результат и иначе его пересказала.")
        B.bullet(doc, text)
    B.para(doc, "Все три потерянные задачи связаны с list_files: этот инструмент возвращает длинный "
                "список, обрезка до 2000 символов отрезает часть файлов, и агент либо уходит искать "
                "файл другим способом, либо выбирает неверный идентификатор.")

    h1s(doc, "5. Выводы, границы и кодогенерация")
    B.para(doc, "Гейт работает: он пропустил A/A, поймал реальное изменение и не дал себя обмануть "
                "исправлением, которое сохранило экономию токенов, но не вернуло защищаемые задачи "
                "и добавило потерю задачи 27. Цена трейсинга в пределах шума. Порог большинства "
                "(2 из 3) и порог роста затрат на 25 % взяты из методички и не настраивались по "
                "результатам.")
    B.para(doc, "Границы: одна модель, 30 задач, три прогона на версию, обрезка до 2000 символов — "
                "единственное изменение; A/A-проверка на этом объёме не гарантирует отсутствие "
                "ложных тревог в серии из многих запусков.")
    B.para(doc, "Кодогенерация: трейсинг, eval.py, gate.py, тесты, конфигурация CI и текст отчёта "
                "подготовлены с помощью ассистента на основе языковой модели. Проверено тремя "
                "проверками п. 3.3, повторным пересчётом статусов и сверкой спанов с шагами.")

    h1s(doc, "Приложение А. Как воспроизвести")
    B.code_block(doc, "python checks_lr7.py\n"
                      "python eval.py --version base --runs 3\n"
                      "python eval.py --version aa --runs 3\n"
                      "python eval.py --version candidate --runs 3\n"
                      "python eval.py --version fix --runs 3\n"
                      "python gate.py eval/base/summary.json eval/candidate/summary.json "
                      "--report gate_report.md\n"
                      "python analyze_lr7.py && python divergence_lr7.py\n"
                      "python scripts/build_report_lr7_docx.py")

    out = ROOT / "report_lr7.docx"
    doc.core_properties.title = "ЛР7. Наблюдаемость и регрессия"
    doc.save(out)
    print("собран " + out.name + ": " + str(round(out.stat().st_size / 1024)) + " КБ")
    return out


if __name__ == "__main__":
    build()
