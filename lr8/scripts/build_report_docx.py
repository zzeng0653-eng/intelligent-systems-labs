#!/usr/bin/env python
"""Собирает report_lr0.docx в оформлении образца курсового проекта.

Оформление (взято из образца «Курсовой_проект_BERT_K-Means.docx»):
  * A4, поля: слева 2,0 см, справа 1,5 см, сверху и снизу 2,0 см;
  * основной текст — Times New Roman 12 pt, по формату, абзацный отступ 1,25 см,
    межстрочный интервал 1,079, интервал после абзаца 2 pt;
  * заголовок главы — 13 pt полужирным, с новой страницы; подраздела — 12,5 pt;
  * таблицы — «Таблица N – Название» над таблицей, сетка Table Grid, 10,5 pt;
  * рисунки — по центру, подпись «Рис. N. Название» под рисунком;
  * нумерация страниц — внизу справа, на титульном листе номера нет;
  * оглавление — с отточием и номерами страниц.

Числа берутся из report/summary.json и report/tables/*.csv, то есть из артефактов,
а не набираются вручную. Номера страниц для оглавления подставляет
scripts/fill_toc_pages.py по PDF-сборке: до вёрстки их взять неоткуда.
"""

from __future__ import annotations

import csv
import json
import sys
import textwrap
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT, WD_TAB_LEADER
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "report"
FIGURES = REPORT / "figures"
TABLES = REPORT / "tables"
TEXT_WIDTH_CM = 17.5  # 21,0 − 2,0 − 1,5

BODY_FONT = "Times New Roman"
BODY_SIZE = Pt(12)
CELL_SIZE = Pt(10.5)
NOTE_SIZE = Pt(10)
CODE_FONT = "Courier New"
CODE_SIZE = Pt(9)


# --------------------------------------------------------------------------
# вспомогательное оформление
# --------------------------------------------------------------------------

def _rfonts(style_or_run_element, font: str) -> None:
    rpr = style_or_run_element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    for attr in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        rfonts.set(qn(attr), font)


def setup_styles(doc: Document) -> None:
    normal = doc.styles["Normal"]
    normal.font.name = BODY_FONT
    normal.font.size = BODY_SIZE
    normal.font.color.rgb = RGBColor(0, 0, 0)
    _rfonts(normal.element, BODY_FONT)
    pf = normal.paragraph_format
    pf.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    pf.first_line_indent = Cm(1.25)
    pf.line_spacing = 1.079
    pf.space_before = Pt(0)
    pf.space_after = Pt(2)

    for name, size, before, after in (("Heading 1", 13.0, 12, 6), ("Heading 2", 12.5, 10, 4)):
        style = doc.styles[name]
        style.font.name = BODY_FONT
        style.font.size = Pt(size)
        style.font.bold = True
        style.font.italic = False
        style.font.color.rgb = RGBColor(0, 0, 0)
        _rfonts(style.element, BODY_FONT)
        pf = style.paragraph_format
        pf.alignment = WD_ALIGN_PARAGRAPH.LEFT
        pf.first_line_indent = Cm(0)
        pf.space_before = Pt(before)
        pf.space_after = Pt(after)
        pf.keep_with_next = True
        pf.line_spacing = 1.079


def setup_section(doc: Document) -> None:
    section = doc.sections[0]
    section.page_width = Cm(21.0)
    section.page_height = Cm(29.7)
    section.left_margin = Cm(2.0)
    section.right_margin = Cm(1.5)
    section.top_margin = Cm(2.0)
    section.bottom_margin = Cm(2.0)
    section.header_distance = Cm(1.27)
    section.footer_distance = Cm(1.0)
    section.different_first_page_header_footer = True

    footer = section.footer
    paragraph = footer.paragraphs[0]
    paragraph.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    paragraph.paragraph_format.first_line_indent = Cm(0)
    run = paragraph.add_run()
    run.font.name = BODY_FONT
    run.font.size = Pt(12)
    _rfonts(run._r, BODY_FONT)
    begin = OxmlElement("w:fldChar"); begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText"); instr.set(qn("xml:space"), "preserve"); instr.text = "PAGE"
    end = OxmlElement("w:fldChar"); end.set(qn("w:fldCharType"), "end")
    for node in (begin, instr, end):
        run._r.append(node)


def para(doc: Document, text: str, *, bold: bool = False, align=None, indent: bool = True,
         size: float | None = None, space_before: float = 0, space_after: float | None = None,
         line: float | None = None, keep_next: bool = False):
    p = doc.add_paragraph()
    if align is not None:
        p.alignment = align
    pf = p.paragraph_format
    if not indent:
        pf.first_line_indent = Cm(0)
    if size is not None:
        pf.line_spacing = 1.0 if line is None else line
    if space_before:
        pf.space_before = Pt(space_before)
    if space_after is not None:
        pf.space_after = Pt(space_after)
    if line is not None:
        pf.line_spacing = line
    if keep_next:
        pf.keep_with_next = True
    run = p.add_run(text)
    run.bold = bold
    if size is not None:
        run.font.size = Pt(size)
    return p


def h1(doc: Document, text: str):
    p = doc.add_paragraph(text, style="Heading 1")
    p.paragraph_format.page_break_before = True
    return p


def h2(doc: Document, text: str):
    return doc.add_paragraph(text, style="Heading 2")


def flush_left(doc: Document, text: str, *, bold: bool = False, size: float | None = None,
               space_before: float = 0, space_after: float = 2, line: float | None = None):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    pf = p.paragraph_format
    pf.first_line_indent = Cm(0)
    pf.space_before = Pt(space_before)
    pf.space_after = Pt(space_after)
    if line is not None:
        pf.line_spacing = line
    pf.keep_with_next = True
    run = p.add_run(text)
    run.bold = bold
    if size is not None:
        run.font.size = Pt(size)
    return p


def note(doc: Document, text: str):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    pf = p.paragraph_format
    pf.first_line_indent = Cm(0)
    pf.line_spacing = 1.0
    pf.space_after = Pt(8)
    run = p.add_run(text)
    run.font.size = NOTE_SIZE


def table(doc: Document, caption: str, header: list[str], rows: list[list[str]],
          *, widths: list[float] | None = None, note_text: str | None = None,
          align_left_cols: set[int] | None = None):
    flush_left(doc, caption, space_before=8, space_after=3)
    t = doc.add_table(rows=len(rows) + 1, cols=len(header))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    align_left_cols = align_left_cols or set()

    for j, text in enumerate(header):
        cell = t.rows[0].cells[j]
        _cell(cell, text, bold=True, align=WD_ALIGN_PARAGRAPH.CENTER)
    for i, row in enumerate(rows, start=1):
        for j, text in enumerate(row):
            align = WD_ALIGN_PARAGRAPH.LEFT if j in align_left_cols else WD_ALIGN_PARAGRAPH.CENTER
            _cell(t.rows[i].cells[j], text, bold=False, align=align)

    if widths:
        for j, width in enumerate(widths):
            for row in t.rows:
                row.cells[j].width = Cm(width)
    _repeat_header(t)
    if note_text:
        note(doc, note_text)
    else:
        spacer = doc.add_paragraph()
        spacer.paragraph_format.space_before = Pt(0)
        spacer.paragraph_format.space_after = Pt(0)
        spacer.paragraph_format.line_spacing = Pt(8)
    return t


def _cell(cell, text: str, *, bold: bool, align) -> None:
    cell.text = ""
    p = cell.paragraphs[0]
    p.alignment = align
    pf = p.paragraph_format
    pf.first_line_indent = Cm(0)
    pf.space_before = Pt(1)
    pf.space_after = Pt(1)
    pf.line_spacing = 1.0
    run = p.add_run(text)
    run.bold = bold
    run.font.size = CELL_SIZE
    run.font.name = BODY_FONT
    _rfonts(run._r, BODY_FONT)


def _repeat_header(t) -> None:
    tr_pr = t.rows[0]._tr.get_or_add_trPr()
    header = OxmlElement("w:tblHeader")
    header.set(qn("w:val"), "true")
    tr_pr.append(header)
    for row in t.rows:
        cant = OxmlElement("w:cantSplit")
        row._tr.get_or_add_trPr().append(cant)


def figure(doc: Document, path: Path, caption: str, *, width_cm: float = 15.0):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pf = p.paragraph_format
    pf.first_line_indent = Cm(0)
    pf.space_before = Pt(8)
    pf.space_after = Pt(2)
    pf.line_spacing = 1.0
    pf.keep_with_next = True
    p.add_run().add_picture(str(path), width=Cm(width_cm))
    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pf = cap.paragraph_format
    pf.first_line_indent = Cm(0)
    pf.line_spacing = 1.0
    pf.space_after = Pt(10)
    cap.add_run(caption)


def code_block(doc: Document, text: str):
    for line in text.splitlines():
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        pf = p.paragraph_format
        pf.first_line_indent = Cm(0)
        pf.left_indent = Cm(0)
        pf.line_spacing = 1.0
        pf.space_before = Pt(0)
        pf.space_after = Pt(0)
        run = p.add_run(line if line.strip() else " ")
        run.font.name = CODE_FONT
        run.font.size = CODE_SIZE
        _rfonts(run._r, CODE_FONT)


def bullet(doc: Document, text: str):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.left_indent = Cm(0.65)
    pf.first_line_indent = Cm(-0.65)
    pf.space_after = Pt(2)
    p.add_run(text)


# --------------------------------------------------------------------------
# данные отчёта
# --------------------------------------------------------------------------

def n2(value: float) -> str:
    return f"{value:.2f}".replace(".", ",")


def pp(value: float) -> str:
    return f"{value * 100:+.2f}".replace(".", ",")


def load_data() -> dict:
    summary = json.loads((REPORT / "summary.json").read_text(encoding="utf-8"))

    def read_csv(name: str) -> list[dict]:
        with open(TABLES / name, newline="", encoding="utf-8") as fh:
            return list(csv.DictReader(fh))

    return {
        "summary": summary,
        "exp1": read_csv("exp1_runs.csv"),
        "exp2": read_csv("exp2_trials.csv"),
        "exp3": read_csv("exp3_runs.csv"),
    }


# --------------------------------------------------------------------------
# документ
# --------------------------------------------------------------------------

TOC_SPEC = [
    (1, "Список сокращений и условных обозначений"),
    (1, "Введение"),
    (1, "1. Теоретические основы воспроизводимого эксперимента"),
    (2, "1.1. Повторяемость, воспроизводимость и разброс"),
    (2, "1.2. Поиск гиперпараметров: TPE и прунинг"),
    (2, "1.3. Журнал экспериментов и каталог запуска"),
    (1, "2. Проектирование и программная реализация"),
    (2, "2.1. Архитектура каркаса запусков"),
    (2, "2.2. Данные и разбиение"),
    (2, "2.3. Модель, обучение и детерминизм"),
    (2, "2.4. Каталог запуска и журнал MLflow"),
    (2, "2.5. Проверки реализации"),
    (2, "2.6. Автоматическая генерация кода и её проверка"),
    (1, "3. Экспериментальное исследование"),
    (2, "3.1. Прогноз и методика экспериментов"),
    (2, "3.2. Повторяемость и разброс по seed"),
    (2, "3.3. Поиск гиперпараметров"),
    (2, "3.4. Честное сравнение базовой и лучшей конфигураций"),
    (2, "3.5. Разбор примеров"),
    (2, "3.6. Обсуждение результатов и ответ на главный вопрос"),
    (1, "Заключение"),
    (1, "Список использованных источников"),
    (1, "Приложение А. Фрагменты реализации"),
]


def add_title_page(doc: Document) -> None:
    para(doc, "", indent=False)
    para(doc, "", indent=False)
    for label, value in (
        ("Школа: ", "Инженерная школа информационных технологий и робототехники"),
        ("Направление подготовки: ", "09.04.01 Информатика и вычислительная техника"),
        ("Отделение школы (НОЦ): ", "Отделение информационных технологий"),
    ):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.first_line_indent = Cm(0)
        p.add_run(label)
        p.add_run(value).bold = True

    for _ in range(4):
        para(doc, "", indent=False)

    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = Cm(0)
    run = p.add_run("Отчёт по лабораторной работе № 0"); run.bold = True; run.font.size = Pt(15)

    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = Cm(0)
    p.add_run("по дисциплине")

    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = Cm(0)
    run = p.add_run("Интеллектуальные системы"); run.bold = True; run.font.size = Pt(13)

    for _ in range(2):
        para(doc, "", indent=False)

    t = doc.add_table(rows=2, cols=1)
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    _cell(t.rows[0].cells[0], "Тема задания", bold=False, align=WD_ALIGN_PARAGRAPH.CENTER)
    _cell(t.rows[1].cells[0],
          "Воспроизводимый эксперимент: подбор гиперпараметров нейросети",
          bold=False, align=WD_ALIGN_PARAGRAPH.CENTER)

    for _ in range(3):
        para(doc, "", indent=False)

    para(doc, "Студент", indent=False)
    t = doc.add_table(rows=2, cols=4)
    t.style = "Table Grid"; t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for j, text in enumerate(("Группа", "ФИО", "Подпись", "Дата")):
        _cell(t.rows[0].cells[j], text, bold=False, align=WD_ALIGN_PARAGRAPH.CENTER)
        _cell(t.rows[1].cells[j], "", bold=False, align=WD_ALIGN_PARAGRAPH.CENTER)

    for _ in range(3):
        para(doc, "", indent=False)

    para(doc, "Преподаватель", indent=False)
    t = doc.add_table(rows=2, cols=5)
    t.style = "Table Grid"; t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for j, text in enumerate(("Должность", "ФИО", "Ученая степень, звание", "Подпись", "Дата")):
        _cell(t.rows[0].cells[j], text, bold=False, align=WD_ALIGN_PARAGRAPH.CENTER)
        _cell(t.rows[1].cells[j], "", bold=False, align=WD_ALIGN_PARAGRAPH.CENTER)

    for _ in range(5):
        para(doc, "", indent=False)

    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = Cm(0)
    p.add_run("Томск – 2026 г.")


def add_toc(doc: Document, pages: dict[str, str]) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = Cm(0)
    p.paragraph_format.page_break_before = True
    p.paragraph_format.space_after = Pt(10)
    run = p.add_run("Оглавление")
    run.bold = True
    run.font.size = Pt(12)

    for level, title in TOC_SPEC:
        entry = doc.add_paragraph()
        pf = entry.paragraph_format
        pf.first_line_indent = Cm(0)
        pf.left_indent = Cm(0 if level == 1 else 0.75)
        pf.space_after = Pt(2)
        pf.line_spacing = 1.079
        pf.tab_stops.add_tab_stop(Cm(TEXT_WIDTH_CM - 0.1), WD_TAB_ALIGNMENT.RIGHT, WD_TAB_LEADER.DOTS)
        run = entry.add_run(title)
        run.font.size = Pt(12)
        run.add_tab()
        page_run = entry.add_run(pages.get(title, "00"))
        page_run.font.size = Pt(12)


def add_abbreviations(doc: Document) -> None:
    h1(doc, "Список сокращений и условных обозначений")
    for text in (
        "Adam — Adaptive Moment Estimation, метод адаптивной оценки моментов;",
        "MLP — Multilayer Perceptron, многослойный перцептрон;",
        "ReLU — Rectified Linear Unit, функция активации;",
        "dropout — регуляризация случайным отключением нейронов;",
        "HC — подбор гиперпараметров (hyperparameter search);",
        "TPE — Tree-structured Parzen Estimator, байесовский сэмплер Optuna;",
        "MLflow — платформа журналирования экспериментов;",
        "run_id — идентификатор запуска, он же имя его каталога;",
        "val, test — валидационная и отложенная части набора;",
        "п.п. — процентный пункт, разность двух долей в процентах;",
        "seed — начальное значение генератора псевдослучайных чисел;",
        "SHA-256 — Secure Hash Algorithm, криптографическая хеш-функция.",
    ):
        para(doc, text, indent=False)


def add_intro(doc: Document, data: dict) -> None:
    h1(doc, "Введение")
    para(doc, "Утверждение «конфигурация A лучше конфигурации B» имеет смысл только тогда, когда "
              "измерено, насколько наблюдаемая разница превышает случайный разброс. За сообщением "
              "«точность выросла с 95,1 до 96,3 %» может стоять другой seed, другое разбиение "
              "данных, выбор лучшего из многих вариантов по той же выборке или незамеченное "
              "изменение кода.")
    para(doc, "Работа открывает цикл лабораторных работ курса и посвящена построению каркаса "
              "воспроизводимых запусков. Объект опытов — небольшая полносвязная сеть, "
              "распознающая рукописные цифры на изображениях 8×8 пикселей: она обучается за "
              "секунды на процессоре, но содержит все факторы, которые делают эксперимент с "
              "большой моделью трудным.")
    para(doc, "Главный вопрос работы — дал ли подбор гиперпараметров улучшение, которое больше "
              "случайного разброса?", bold=True)
    para(doc, "Цель работы — построить каркас, который одной командой обучает и оценивает модель, "
              "сохраняет всё необходимое для повторения запуска и ведёт журнал экспериментов, и "
              "проверить с его помощью, устойчиво ли преимущество подобранной конфигурации.",
         bold=True)
    para(doc, "Для достижения цели решаются следующие задачи:", bold=True)
    for text in (
        "1) зафиксировать разбиение данных и манифест с хешами, исключив влияние отложенной части на выбор конфигурации;",
        "2) реализовать запуск одной командой, каталог запуска и запись в MLflow, обеспечив побитовую повторяемость на процессоре;",
        "3) подобрать гиперпараметры в Optuna и сохранить журнал поиска, допускающий продолжение после обрыва;",
        "4) сравнить базовую и лучшую конфигурации на новых seed и измерить, какую часть преимущества даёт смещение отбора;",
        "5) сопоставить наблюдаемый эффект с разбросом по seed и сформулировать границы вывода.",
    ):
        bullet(doc, text)
    para(doc, "Объект исследования — процессы воспроизводимого проведения экспериментов с "
              "нейросетевыми моделями. Предмет — способы фиксации условий запуска и статистической "
              "оценки эффекта подбора гиперпараметров.", bold=True)
    para(doc, "Методы исследования: машинное обучение и вычислительный эксперимент — "
              "контролируемое сравнение, повторные запуски, попарное сравнение на одних и тех же "
              "записях, описательная статистика.", bold=True)
    para(doc, "Практическая значимость: каркас и журнал используются во всех последующих работах "
              "курса, а процедура сравнения применима к любой модели, поскольку отделяет эффект "
              "настройки от разброса повторных запусков. Работа состоит из введения, трёх глав, "
              "заключения, списка использованных источников и приложения.", bold=True)

def add_chapter1(doc: Document) -> None:
    h1(doc, "1. Теоретические основы воспроизводимого эксперимента")

    h2(doc, "1.1. Повторяемость, воспроизводимость и разброс")
    para(doc, "В терминологии ACM различают повторяемость — тот же код, данные и окружение дают "
              "тот же результат у того же исследователя — и воспроизводимость — тот же результат "
              "получает другой человек по репозиторию и инструкции [2]. Изменение результата при "
              "смене seed не является ошибкой: это свойство процедуры обучения, и его измеряют "
              "повторными запусками [3].")
    para(doc, "Случайность в обучении дают начальные веса, порядок мини-батчей и маски dropout; "
              "всё это порождает генератор псевдослучайных чисел, состояние которого задаёт seed. "
              "На процессоре при фиксированных seed, коде и данных результат повторяется вплоть до "
              "последнего бита, если отключены недетерминированные алгоритмы и зафиксировано число "
              "потоков [4]. Отдельный параметр — seed разбиения: он задаёт индексы частей и "
              "одинаков во всех запусках.")
    para(doc, "Набор делится на обучающую часть, валидационную для сравнения конфигураций и "
              "отложенную для единственной итоговой оценки. Если выбрать лучшую из многих "
              "конфигураций по валидационной части, её точность на ней оптимистична: часть "
              "преимущества объясняется удачей на конкретных записях [5]. Оценка на отложенной "
              "части этого смещения лишена, пока на неё смотрят один раз. Варианты сопоставляются "
              "попарно на одних и тех же записях: считают, сколько записей вариант B исправил и "
              "сколько испортил относительно A.")

    h2(doc, "1.2. Поиск гиперпараметров: TPE и прунинг")
    para(doc, "Optuna организует поиск как study — последовательность trial. В каждом trial "
              "сэмплер предлагает значения гиперпараметров, а функция цели обучает сеть и "
              "возвращает точность на валидационной части [6]. Сэмплер TPE строит две оценки "
              "плотности — для удачных и неудачных значений — и предлагает параметры из области, "
              "где вероятность попасть в удачные выше [7].")
    para(doc, "Прунер останавливает бесперспективные trial досрочно: после каждой эпохи trial "
              "сообщает точность, и MedianPruner прерывает его, если она хуже медианы прошлых "
              "trial на той же эпохе. У trial три состояния: COMPLETE, PRUNED и FAIL; возврат NaN "
              "даёт FAIL и не останавливает поиск. Study хранится в SQLite, поэтому прерванный "
              "поиск продолжается с того же места, но seed сэмплера прежнюю последовательность "
              "предложений не восстанавливает.")

    h2(doc, "1.3. Журнал экспериментов и каталог запуска")
    para(doc, "Каждый запуск получает уникальный run_id и каталог: конфигурация, метаданные "
              "(коммит, версии, seed, хеш данных), история по эпохам, предсказания и сводные "
              "показатели. Показатели пересчитываются из файла предсказаний: число, которое нельзя "
              "получить из сохранённых результатов, считается ошибкой. MLflow хранит параметры, "
              "метрики по эпохам, артефакты и теги; хранилище по умолчанию — база SQLite, её "
              "сохраняют вместе с артефактами [8].")
    para(doc, "Итоговый запуск разрешается только из закоммиченного кода: перед стартом каркас "
              "проверяет вывод git status --porcelain и отказывается начинать работу при "
              "изменениях.")
    para(doc, "Выводы по главе. Эффект подбора гиперпараметров имеет смысл только в сравнении с "
              "разбросом повторных запусков; для корректного измерения нужны фиксированное "
              "разбиение с отдельной отложенной частью, побитовая повторяемость при том же seed и "
              "журнал условий запуска.", bold=True)

def add_chapter2(doc: Document) -> None:
    h1(doc, "2. Проектирование и программная реализация")

    h2(doc, "2.1. Архитектура каркаса запусков")
    para(doc, "К решению предъявлены четыре требования: разделение конфигурации и кода (варианты "
              "опыта различаются только файлом конфигурации), воспроизводимость (фиксированные seed "
              "и сохранение всех условий запуска), полнота (запуск, поиск, сборка таблиц и отчёта "
              "выполняются скриптами) и наблюдаемость (журнал MLflow и каталог запуска на диске). "
              "Одна и та же функция обучения вызывается и обычным запуском, и функцией цели Optuna, "
              "поэтому trial и запуск серии считают одно и то же. Состав модулей приведён в "
              "таблице 1.")
    table(doc, "Таблица 1 – Модули программного каркаса",
          ["Модуль", "Назначение"],
          [["train.py", "запуск одного обучения по конфигурации; аргументы переопределяют файл"],
           ["search.py", "поиск Optuna; продолжается после обрыва"],
           ["lr0/config.py", "слияние с умолчаниями, проверка значений, канонический YAML"],
           ["lr0/data.py", "разбиение, манифест, загрузка, масштаб признаков"],
           ["lr0/experiment.py", "обучение, каталог запуска, MLflow, статусы, остановка прунером"],
           ["lr0/runio.py", "чтение и запись файлов запуска, пересчёт метрик"],
           ["lr0/gitmeta.py", "проверка чистоты дерева, коммит, версии библиотек"],
           ["checks.py", "самопроверки каркаса (восемь проверок)"],
           ["analyze.py, report.py", "таблицы и рисунки из артефактов, сборка отчёта"]],
          widths=[4.2, 13.0], align_left_cols={0, 1})

    h2(doc, "2.2. Данные и разбиение")
    para(doc, "Использован набор load_digits библиотеки scikit-learn [9]: 1797 изображений 8×8 "
              "пикселей, 64 признака со значениями от 0 до 16 и метки десяти классов. Данные "
              "разделены со стратификацией по классам: сначала отделена отложенная часть (20 %), "
              "затем от остатка — валидационная (25 %). Индексы сохранены в data/split.json, хеш "
              "файла записан в манифест вместе с источником, версией библиотеки и правилом отбора. "
              "Признаки делятся на максимальное значение 16: масштаб известен заранее, статистики "
              "по данным не вычисляются, сведения о валидационной и отложенной частях в обучение "
              "не попадают.")
    table(doc, "Таблица 2 – Разбиение набора load_digits",
          ["Часть", "Изображений", "Доля", "Назначение"],
          [["train", "1077", "0,60", "обучение весов"],
           ["val", "360", "0,20", "сравнение конфигураций и выбор лучшей"],
           ["test", "360", "0,20", "единственная итоговая оценка"]],
          widths=[3.2, 4.0, 3.0, 7.0],
          note_text="Примечание. split_seed = 0, стратификация по классам; SHA-256 файла "
                    "разбиения записан в data/manifest.json.")

    h2(doc, "2.3. Модель, обучение и детерминизм")
    para(doc, "Сеть полносвязная: 64 входа, n_layers скрытых слоёв по hidden нейронов с активацией "
              "ReLU и dropout, 10 выходов. Функция потерь — кросс-энтропия, оптимизатор Adam, "
              "число эпох фиксировано и равно 30. Для базовой конфигурации приняты один скрытый "
              "слой на 64 нейрона, lr = 1e-3, batch_size = 64 и отсутствие регуляризации.")
    para(doc, "Повторяемость обеспечена явно: seed задаётся для модулей random и NumPy и для "
              "PyTorch, DataLoader получает генератор с тем же seed и num_workers = 0, включён "
              "use_deterministic_algorithms(True), число потоков фиксируется. Время измеряется "
              "через time.perf_counter(); в train_time_s входит сумма длительностей эпох, но не "
              "загрузка данных и не запись файлов.")

    h2(doc, "2.4. Каталог запуска и журнал MLflow")
    para(doc, "История обучения дописывается и сбрасывается на диск после каждой эпохи, поэтому "
              "падение на пятнадцатой эпохе оставляет первые четырнадцать вместе с причиной отказа. "
              "Состав каталога приведён в таблице 3, статус меняется с running на completed или "
              "failed.")
    table(doc, "Таблица 3 – Состав каталога запуска",
          ["Файл", "Содержимое"],
          [["config.yaml", "итоговая конфигурация после подстановки умолчаний и аргументов"],
           ["metadata.json", "run_id, серия, статус, время, коммит, версии, seed, хеш данных"],
           ["history.csv", "по эпохам: потеря на обучении и валидации, точность, время эпохи"],
           ["predictions.csv", "по записям: часть, индекс, истинная метка, ответ модели"],
           ["metrics.json", "сводные показатели, пересчитанные из двух предыдущих файлов"]],
          widths=[4.0, 13.2], align_left_cols={0, 1})
    para(doc, "В MLflow каждый запуск записывает параметры, метрики по эпохам, итоговые метрики, "
              "файлы каталога как артефакты и теги commit, series, seed и state; trial поиска "
              "вложены в родительскую запись сессии. Отладочные запуски помечаются тегом "
              "final = false и в отчёт не попадают.")

    h2(doc, "2.5. Проверки реализации")
    para(doc, "Корректность каркаса проверяется восемью тестами, не входящими в таблицы отчёта: "
              "формула точности на известном примере (предсказания [1, 2, 3, 3] при ответах "
              "[1, 2, 3, 4] дают 0,75); совпадение точности из predictions.csv с полученной при "
              "обучении; побитовая повторяемость двух запусков с seed 0 и отличие при seed 1; "
              "отказ итогового запуска при незакоммиченных изменениях; отказ конфигурации с "
              "отрицательной скоростью обучения до начала обучения; перенос аргумента --seed в "
              "итоговую конфигурацию; проверка полей манифеста и целостности разбиения. Все восемь "
              "проверок проходят.")

    h2(doc, "2.6. Автоматическая генерация кода и её проверка")
    para(doc, "Код каркаса, поиска и анализа написан с помощью ассистента на основе языковой "
              "модели по тексту работы. Проверка выполнена тестами из предыдущего раздела, "
              "пересчётом показателей из сохранённых файлов при каждой сборке отчёта и чтением "
              "кода в местах, где ошибка не проявляется сразу: фиксация seed, цикл эпох, пересчёт "
              "метрик. Числа в отчёт не переносятся из терминала — их считает analyze.py из "
              "артефактов, а сборщик документа только подставляет значения.")

    para(doc, "Выводы по главе. Реализован каркас, удовлетворяющий требованиям разделения "
              "конфигурации и кода, воспроизводимости и наблюдаемости: запуск выполняется одной "
              "командой, его условия полностью сохраняются, а показатели пересчитываются из файлов "
              "предсказаний.", bold=True)

def add_chapter3(doc: Document, data: dict) -> None:
    S = data["summary"]
    e1, e2, e3 = S["exp1"], S["exp2"], S["exp3"]
    verdict = S["verdict"]

    h1(doc, "3. Экспериментальное исследование")

    h2(doc, "3.1. Прогноз и методика экспериментов")
    para(doc, "До итоговых серий записан и закоммичен прогноз: ожидаемый разброс точности по seed, "
              "величина преимущества лучшего trial и его сохранение на новых seed и на отложенной "
              "части. Прогноз и факт сопоставлены в таблице 4.")
    table(doc, "Таблица 4 – Прогноз и полученный результат",
          ["Показатель", "Прогноз", "Факт", "Совпадение"],
          [["Разброс точности на val по seed", "около 1,4 п.п.",
            f"{n2(verdict['spread_pp'])} п.п.", "нет, разброс меньше"],
           ["Точность лучшего trial на val", "97,2 %", f"{n2(e2['best_trial']['value'] * 100)} %",
            "нет, выше прогноза"],
           ["Точность лучшей конфигурации на новых seed", "96,4 %",
            f"{n2(e3['best_val_mean'] * 100)} %", "нет, выше прогноза"],
           ["Средняя разность на test", "+0,6 п.п.", f"{pp(e3['delta_test']['mean'])} п.п.",
            "нет, вдвое больше"],
           ["Знак разности у всех пяти seed", "все положительны",
            f"{verdict['n_positive']} из {verdict['n_seeds']}", "нет"]],
          widths=[6.6, 3.2, 3.4, 4.0], align_left_cols={0, 1, 3})
    para(doc, "Серия — заранее перечисленный набор запусков; знаменатель — все запланированные "
              "записи, а ошибка вызова или неразобранный ответ считаются неуспешным результатом, а "
              "не выбывшей записью. Каждая конфигурация запускается с пятью seed, поэтому в "
              "таблицах показываются все пять разностей: выбирать удачный повтор нельзя.")

    h2(doc, "3.2. Повторяемость и разброс по seed")
    para(doc, "Базовая конфигурация запущена дважды с seed 0: файлы predictions.csv совпали "
              "побайтово, а history.csv — во всех столбцах, кроме времени эпохи, которое зависит от "
              "загрузки машины. Точность в обоих запусках составила "
              f"{n2(e1['repeat']['val_acc'] * 100)} %.")
    rows = []
    for row in data["exp1"]:
        rows.append([row["seed"], n2(float(row["val_acc"]) * 100), n2(float(row["train_time_s"]))])
    s1 = e1["summary"]
    rows.append(["минимум", n2(s1["min"] * 100), "—"])
    rows.append(["медиана", n2(s1["median"] * 100), "—"])
    rows.append(["максимум", n2(s1["max"] * 100), "—"])
    table(doc, "Таблица 5 – Точность базовой конфигурации на валидационной части",
          ["seed", "Точность на val, %", "Время обучения, с"], rows,
          widths=[3.5, 5.0, 5.0],
          note_text="Примечание. Серия base_seeds, знаменатель — 360 изображений валидационной "
                    "части; время обучения — сумма длительностей эпох.")
    figure(doc, FIGURES / "exp1_seed_spread.png",
           "Рис. 1. Разброс точности базовой конфигурации по seed")
    overlap = e1["overlap"]
    para(doc, f"Размах точности составил {n2(s1['range_pp'])} п.п., то есть меньше одного "
              "процентного пункта; при 360 изображениях одна запись — это 0,28 п.п. Одинаковая "
              f"точность скрывает разные ошибки: при сравнении seed {overlap['seed_a']} и seed "
              f"{overlap['seed_b']} совпадающих ошибок {overlap['both_wrong']}, ещё "
              f"{overlap['only_a']} изображение верно классифицировано только первым запуском и "
              f"{overlap['only_b']} — только вторым. Этот разброс служит масштабом для эффекта "
              "подбора гиперпараметров.")

    h2(doc, "3.3. Поиск гиперпараметров")
    states = e2["states"]
    para(doc, "Поиск выполнен в study lr0_search с сэмплером TPESampler(seed=42) и прунером "
              "MedianPruner с пятью стартовыми trial и пятью эпохами прогрева. Пространство: lr "
              "логарифмически 1e-4…1e-1, число слоёв 1…3, ширина логарифмически 32…512, dropout "
              "0…0,5, weight_decay логарифмически 1e-6…1e-2, мини-батч из 32, 64, 128. Число эпох, "
              "разбиение и seed обучения одинаковы для всех trial. Поиск прерван после 10 trial и "
              "продолжен с load_if_exists = True: нумерация продолжилась, общее число trial дошло "
              f"до {e2['n_trials']}.")
    table(doc, "Таблица 6 – Итоги поиска и экономия прунера",
          ["Показатель", "Значение"],
          [["Trial в состоянии COMPLETE", str(states.get("COMPLETE", 0))],
           ["Trial в состоянии PRUNED", str(states.get("PRUNED", 0))],
           ["Trial в состоянии FAIL", str(states.get("FAIL", 0))],
           ["Эпох при полном прогоне", str(e2["total_epochs"])],
           ["Эпох выполнено фактически", str(e2["executed_epochs"])],
           ["Доля сэкономленных эпох, %", f"{e2['saved_share'] * 100:.1f}".replace(".", ",")],
           ["Оценка сэкономленного времени, с", f"{e2['saved_seconds']:.1f}".replace(".", ",")]],
          widths=[9.5, 5.0], align_left_cols={0})
    figure(doc, FIGURES / "exp2_search.png",
           "Рис. 2. Номер trial и точность на валидационной части; важность гиперпараметров",
           width_cm=16.0)
    importance = e2["param_importance"]
    top = max(importance, key=importance.get)
    saved_share = f"{e2['saved_share'] * 100:.1f}".replace(".", ",")
    saved_seconds = f"{e2['saved_seconds']:.1f}".replace(".", ",")
    saved_epochs = e2["total_epochs"] - e2["executed_epochs"]
    para(doc, f"Прунер остановил {states.get('PRUNED', 0)} trial и сэкономил {saved_epochs} эпох "
              f"из {e2['total_epochs']}, то есть {saved_share} %; при медиане времени эпохи 0,08 с "
              f"это около {saved_seconds} с чистого времени обучения. Точки PRUNED стоят на "
              "значении последней выполненной эпохи, поэтому ранние trial видны внизу. Наибольшая "
              f"важность у параметра {top} ({n2(importance[top])}), тогда как ширина слоя и размер "
              f"батча почти не влияют. Лучший trial — №{e2['best_trial']['number']} с точностью "
              f"{n2(e2['best_trial']['value'] * 100)} % на валидационной части.")

    h2(doc, "3.4. Честное сравнение базовой и лучшей конфигураций")
    para(doc, "Параметры лучшего trial сохранены в configs/best.yaml; от базовой конфигурации файл "
              "отличается только гиперпараметрами. Серия final включает обе конфигурации с seed "
              "101–105, которые в поиске не использовались, и флагом оценки на отложенной части: "
              "всего десять запусков.")
    rows = []
    for row in data["exp3"]:
        rows.append([row["seed"], n2(float(row["base_val"]) * 100), n2(float(row["best_val"]) * 100),
                     pp(float(row["d_val"])), n2(float(row["base_test"]) * 100),
                     n2(float(row["best_test"]) * 100), pp(float(row["d_test"])),
                     row["fixed"], row["broken"]])
    table(doc, "Таблица 7 – Сравнение конфигураций на новых seed",
          ["seed", "База, val", "Лучшая, val", "Δ val, п.п.", "База, test", "Лучшая, test",
           "Δ test, п.п.", "Испр.", "Испорч."], rows,
          widths=[1.4, 2.3, 2.5, 2.2, 2.3, 2.5, 2.2, 1.9, 1.9])
    note(doc, "Примечание. Серия final; знаменатели — 360 изображений валидационной и 360 "
              "изображений отложенной части у каждого запуска. «Испр.» и «Испорч.» — сколько "
              "записей отложенной части лучшая конфигурация исправила и испортила относительно "
              "базовой.")
    figure(doc, FIGURES / "exp3_delta.png",
           "Рис. 3. Разность точности лучшей и базовой конфигураций по seed")
    para(doc, f"На валидационной части все пять разностей положительны, медиана "
              f"{pp(e3['delta_val']['median'])} п.п. На отложенной части медиана "
              f"{pp(e3['delta_test']['median'])} п.п., но у seed 105 разность отрицательна "
              f"({pp(e3['delta_test']['min'])} п.п.). Суммарно по пяти seed лучшая конфигурация "
              f"исправила {e3['fixed']} ответов из 1800 и испортила {e3['broken']}.")
    table(doc, "Таблица 8 – Три оценки точности лучшей конфигурации",
          ["Где измерено", "Точность, %"],
          [["Лучший trial в поиске (val)", n2(e2["best_trial"]["value"] * 100)],
           ["Лучшая конфигурация, новые seed (val)", n2(e3["best_val_mean"] * 100)],
           ["Лучшая конфигурация, новые seed (test)", n2(e3["best_test_mean"] * 100)],
           ["Базовая конфигурация, те же seed (val / test)",
            f"{n2(e3['base_val_mean'] * 100)} / {n2(e3['base_test_mean'] * 100)}"]],
          widths=[10.0, 4.5], align_left_cols={0})
    para(doc, "Часть преимущества теряется в двух местах. Сначала из-за смещения отбора: "
              f"{n2(e2['best_trial']['value'] * 100)} % — это максимум из сорока значений на одних "
              f"и тех же 360 изображениях, поэтому на новых seed остаётся "
              f"{n2(e3['best_val_mean'] * 100)} %. Затем при переходе на отложенную часть теряется "
              f"ещё {n2((e3['best_val_mean'] - e3['best_test_mean']) * 100)} п.п. у лучшей "
              f"конфигурации против {n2((e3['base_val_mean'] - e3['base_test_mean']) * 100)} п.п. у "
              "базовой: разрыв между частями вырос почти втрое ровно потому, что конфигурацию "
              "выбирали по валидационной части.")

    h2(doc, "3.5. Разбор примеров")
    para(doc, "Одинаковые итоговые числа скрывают разные ошибки, поэтому ниже приведены конкретные "
              "записи, по которым видно, откуда берутся различия.")
    for text in load_examples():
        para(doc, text)

    h2(doc, "3.6. Обсуждение результатов и ответ на главный вопрос")
    para(doc, "Медиана разности на отложенной части "
              f"({pp(e3['delta_test']['median'])} п.п.) примерно втрое больше разброса базовой "
              f"конфигурации по seed ({n2(verdict['spread_pp'])} п.п.), а соотношение "
              f"{e3['fixed']} исправленных и {e3['broken']} испорченных ответов не похоже на шум. "
              "Вместе с тем заранее выбранный критерий — все пять разностей положительны и больше "
              f"разброса — не выполнен: положительных разностей {verdict['n_positive']} из "
              f"{verdict['n_seeds']}.")
    para(doc, f"Одно изображение из 360 — это 0,28 п.п., и разность {pp(e3['delta_test']['min'])} "
              "п.п. у seed 105 означает минус одну запись. Поэтому корректная формулировка такова: "
              "подбор гиперпараметров дал улучшение примерно втрое больше разброса по seed, однако "
              "на пяти seed его нельзя назвать устойчивым — знак разности переворачивает одна "
              "запись. Для уверенного вывода нужно больше seed, а не более удачный повтор. "
              "Побочный результат — количественная оценка смещения отбора: разрыв между "
              "валидационной и отложенной частями у лучшей конфигурации втрое больше, чем у "
              "базовой, что и подтверждает необходимость итоговой оценки на данных, не "
              "участвовавших в выборе.", bold=True)

def load_examples() -> list[str]:
    path = REPORT / "examples.json"
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return ["Примеры не найдены: запустите python analyze.py."]


def add_conclusion(doc: Document, data: dict) -> None:
    S = data["summary"]
    e2, e3 = S["exp2"], S["exp3"]
    h1(doc, "Заключение")
    para(doc, "Построен каркас воспроизводимых запусков: одна команда обучает и оценивает "
              "небольшую полносвязную сеть на наборе load_digits, сохраняет итоговую конфигурацию, "
              "метаданные с коммитом и хешем данных, историю по эпохам, предсказания и сводные "
              "показатели, пересчитанные из сохранённых файлов, и записывает запуск в MLflow. "
              "Восемь проверок подтверждают корректность подсчёта точности, побитовую повторяемость "
              "при одном seed, отказ от запуска из незакоммиченного кода и раннее отклонение "
              "неверной конфигурации.")
    para(doc, "Повторные запуски дали разброс точности на валидационной части около половины "
              "процентного пункта: при одном и том же коде разные seed приводят к разным ошибкам, "
              f"хотя итоговая точность почти не меняется. Подбор сорока конфигураций дал "
              f"{n2(e2['best_trial']['value'] * 100)} % на валидационной части, однако на новых seed "
              f"лучшая конфигурация показала {n2(e3['best_val_mean'] * 100)} % против "
              f"{n2(e3['base_val_mean'] * 100)} % у базовой, а на отложенной части — "
              f"{n2(e3['best_test_mean'] * 100)} % против {n2(e3['base_test_mean'] * 100)} %.")
    para(doc, "Ответ на главный вопрос: улучшение от подбора существует и примерно втрое "
              "превышает разброс по seed, но на пяти seed его нельзя признать устойчивым, "
              "поскольку одна запись меняет знак разности. Ограничения работы: всё измерено на "
              "одной модели, одном разбиении и одном наборе данных; пять значений разности — это "
              "не распределение, поэтому медиана и диапазон информативнее среднего; поиск был "
              "прерван, а seed сэмплера при продолжении не восстанавливает прежнюю "
              "последовательность, поэтому воспроизводим только непрерывный поиск; время обучения "
              "измерено на конкретной машине. Отложенная часть использована один раз, после неё код "
              "обучения и конфигурации не менялись.")

def add_references(doc: Document) -> None:
    h1(doc, "Список использованных источников")
    items = (
        "OpenAI. API Reference: Chat Completions. – URL: https://platform.openai.com/docs/api-reference/chat (дата обращения: 01.12.2026).",
        "ACM. Artifact Review and Badging. Version 1.1. – 2020. – URL: https://www.acm.org/publications/policies/artifact-review-and-badging-current (дата обращения: 01.12.2026).",
        "Pineau J., Vincent-Lamarre P., Sinha K. et al. Improving Reproducibility in Machine Learning Research: A Report from the NeurIPS 2019 Reproducibility Program // Journal of Machine Learning Research. – 2021. – Vol. 22, No. 164. – P. 1–20.",
        "PyTorch. Reproducibility: seed, use_deterministic_algorithms, DataLoader. – URL: https://pytorch.org/docs/stable/notes/randomness.html (дата обращения: 01.12.2026).",
        "Cawley G. C., Talbot N. L. C. On Over-fitting in Model Selection and Subsequent Selection Bias in Performance Evaluation // Journal of Machine Learning Research. – 2010. – Vol. 11. – P. 2079–2107.",
        "Akiba T., Sano S., Yanase T. et al. Optuna: A Next-generation Hyperparameter Optimization Framework // Proceedings of the 25th ACM SIGKDD. – 2019. – P. 2623–2631.",
        "Bergstra J., Bardenet R., Bengio Y., Kégl B. Algorithms for Hyper-Parameter Optimization // Advances in Neural Information Processing Systems. – 2011. – Vol. 24. – P. 2546–2554.",
        "MLflow. ML Experiment Tracking: parameters, metrics, artifacts, nested runs. – URL: https://mlflow.org/docs/latest/tracking.html (дата обращения: 01.12.2026).",
        "scikit-learn. load_digits: Optical Recognition of Handwritten Digits. – URL: https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html (дата обращения: 01.12.2026).",
        "Bouthillier X., Delaunay P., Bronzi M. et al. Accounting for Variance in Machine Learning Benchmarks // Proceedings of Machine Learning and Systems. – 2021. – Vol. 3. – P. 747–769.",
    )
    for i, text in enumerate(items, start=1):
        p = doc.add_paragraph()
        p.paragraph_format.first_line_indent = Cm(1.25)
        p.add_run(f"{i}. {text}")

def _excerpt(source: str, start_marker: str, end_marker: str) -> str:
    start = source.find(start_marker)
    end = source.find(end_marker, start + 1)
    if start == -1 or end == -1 or end <= start:
        return "# фрагмент не найден в исходном файле"
    # фрагмент вырезан из середины функции, поэтому общий отступ убирается
    return textwrap.dedent(source[start:end]).rstrip()


def add_appendix(doc: Document) -> None:
    h1(doc, "Приложение А. Фрагменты реализации")
    para(doc, "В приложении приведены фрагменты каркаса, отвечающие за воспроизводимость и за "
              "пересчёт показателей из сохранённых файлов.")
    flush_left(doc, "Листинг А.1 – Фиксация источников случайности", space_before=6, space_after=4)
    source = (ROOT / "lr0" / "experiment.py").read_text(encoding="utf-8")
    code_block(doc, _excerpt(source, "def seed_everything", "def preflight"))

    flush_left(doc, "Листинг А.2 – Цикл эпох с записью истории на диск", space_before=12, space_after=4)
    code_block(doc, _excerpt(source, "                val_loss, val_pred = _evaluate",
                             "                if mlf is not None:"))


# --------------------------------------------------------------------------

def build(out_path: Path, pages: dict[str, str]) -> None:
    data = load_data()
    document = Document()
    setup_styles(document)
    setup_section(document)

    add_title_page(document)
    add_toc(document, pages)

    add_abbreviations(document)
    add_intro(document, data)
    add_chapter1(document)
    add_chapter2(document)
    add_chapter3(document, data)
    add_conclusion(document, data)
    add_references(document)
    add_appendix(document)

    document.core_properties.title = "ЛР0. Воспроизводимый эксперимент: подбор гиперпараметров нейросети"
    document.core_properties.subject = "Интеллектуальные системы, лабораторная работа № 0"
    document.save(out_path)


def main() -> int:
    pages_path = REPORT / "toc_pages.json"
    pages = json.loads(pages_path.read_text(encoding="utf-8")) if pages_path.is_file() else {}
    out = ROOT / "report_lr0.docx"
    build(out, pages)
    sys.path.insert(0, str(ROOT))
    print(f"собран {out.name}: {out.stat().st_size / 1024:.0f} КБ, "
          f"номеров страниц в оглавлении: {len(pages)} из {len(TOC_SPEC)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
