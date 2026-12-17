#!/usr/bin/env python
"""Отчёт ЛР3 в оформлении образца: титульный лист и четыре страницы."""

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

WORK_NO = "3"
THEME = "Улучшение поиска в RAG: BM25, объединение выдач и переранжирование"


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


def build() -> Path:
    summary = json.loads((ROOT / "report_lr3" / "summary.json").read_text(encoding="utf-8"))
    search_rows = summary["search_table"]
    comp = summary["complementarity"]
    timing = summary["timing"]
    dev_answers = summary["answers_dev"]
    hold_answers = summary["answers_holdout"]
    tr_dev = summary["transitions_dev"]
    tr_hold = summary["transition_holdout"]

    doc = Document()
    B.setup_styles(doc)
    B.setup_section(doc)
    title_page(doc)
    p = doc.add_paragraph()
    p.paragraph_format.page_break_before = True
    p.paragraph_format.space_after = Pt(0)

    h1s(doc, "1. Вопрос, прогноз и правило выбора")
    B.para(doc, "Главный вопрос: какие ошибки плотного поиска исправляют лексический поиск BM25, "
                "объединение выдач и переранжирование — и доходит ли улучшение поиска до ответа модели? "
                "Работа продолжает ЛР2: корпус, разбиение, промпты, схема JSON и бюджет контекста "
                "2048 токенов взяты оттуда без изменений, меняется только то, какие три документа "
                "получает сборщик контекста.")
    B.para(doc, "Прогноз записан до опытов (forecast_lr3.md): BM25 должен выигрывать там, где решает "
                "редкий точный токен — аббревиатуры, гены, числа; RRF даст небольшой прирост за счёт "
                "согласия методов; переранжирование поднимет MRR@3, но не изменит Recall@20, потому что "
                "переставляет те же двадцать кандидатов; до ответа улучшение дойдёт слабо.")
    B.para(doc, "Правило выбора зафиксировано заранее: из BM25, RRF и RRF + CE выбирается вариант с "
                "наибольшим MRR@3 на dev, при равенстве — с наибольшим Recall@3, затем более простой. "
                "Плотный поиск в выборе не участвует: он база для сравнения на отложенной части. "
                "Выбран RRF + CE (MRR@3 = 0,797); запись сохранена в selection.json до запуска на holdout.")

    h1s(doc, "2. Четыре варианта и проверки")
    B.para(doc, "Dense — индекс ЛР2, но сохранены первые двадцать документов; BM25 — своя реализация "
                "по формуле из методички (k1 = 1,2, b = 0,75, IDF по варианту Lucene, токенизация — "
                "нижний регистр и последовательности латинских букв и цифр); RRF — объединение двух "
                "списков по позициям с константой 60; RRF + CE — cross-encoder ms-marco-MiniLM-L6-v2 "
                "переставляет те же двадцать кандидатов. При равных оценках первым идёт меньший doc_id.")
    B.para(doc, "Проверки п. 3.3 пройдены все четыре: BM25 на трёх коротких документах совпал с ручным "
                "расчётом, включая слово, встречающееся дважды, и запрос без совпадений; RRF на "
                "игрушечном примере поднял документ, найденный обоими методами; переранжирование не "
                "изменило множество кандидатов и Recall@20; первые пять результатов Dense совпали с "
                "сохранёнными в ЛР2.")

    h1s(doc, "3. Эксперимент 1: качество поиска и дополнительность")
    rows = [[r[0], r[1], r[2], r[3], r[4]] for r in search_rows]
    B.table(doc, "Таблица 1 – Поиск на dev (60 утверждений Q+)",
            ["Вариант", "Hit@3", "Recall@3", "MRR@3", "Recall@20"], rows,
            widths=[3.4, 2.8, 3.0, 2.8, 3.0], align_left_cols={0})
    B.para(doc, "Плотный поиск остаётся сильным: MRR@3 = 0,753. BM25 слабее по всем метрикам, но "
                "выигрывает на части утверждений. RRF поднял Hit@3 до 0,867, а MRR@3 даже снизил до "
                "0,747 — согласие методов помогает попасть в тройку, но не всегда ставит нужный документ "
                "выше. Переранжирование дало лучший MRR@3 = 0,797 при том же Recall@20 = 0,957.")
    def comp_row(depth: str) -> list[str]:
        block = comp[f"depth_{depth}"]
        cells = [depth] + [block["groups"][k] for k in ("both", "only_dense", "only_bm25", "neither")]
        cells += [block["rrf_kept_in_top3"].get(k, 0) for k in ("both", "only_dense", "only_bm25")]
        return [str(x) for x in cells]

    rows = [comp_row("3"), comp_row("20")]
    B.table(doc, "Таблица 2 – Дополнительность методов на dev",
            ["Глубина", "оба", "только Dense", "только BM25", "ни один", "RRF: оба", "RRF: Dense",
             "RRF: BM25"], rows, widths=[2.0, 1.6, 2.6, 2.4, 1.8, 2.0, 2.2, 2.2])
    B.para(doc, "На глубине 3 оба метода нашли обоснование у 44 утверждений, только Dense — у 7, "
                "только BM25 — у 3, ни один — у 6. RRF сохранил все три находки BM25, но только четыре "
                "из семи находок Dense: объединение поощряет согласие и теряет то, что нашёл один метод. "
                "На глубине 20 картина обратная: у 57 утверждений обоснование есть в обоих списках и "
                "лишь у одного — ни в одном.")
    rows = [[t[0], t[1], t[2], t[3]] for t in timing]
    B.table(doc, "Таблица 3 – Время поиска на запрос (медиана и диапазон по 90 запросам), мс",
            ["Вариант", "медиана", "минимум", "максимум"], rows,
            widths=[7.0, 3.2, 3.2, 3.2], align_left_cols={0})
    B.para(doc, "Переранжирование дороже самого поиска в десятки раз: 1,5 с против 27 мс у Dense "
                "и 56 мс у BM25. Именно поэтому его применяют вторым этапом и только к двадцати "
                "кандидатам. Каждый этап замерен по одному запросу после прогрева "
                "(scripts/measure_lr3_timing.py): загрузка модели в замер не входит, а время серии "
                "не делится на число запросов.")

    h1s(doc, "4. Эксперимент 2: переранжирование и ответы модели")
    rows = dev_answers
    B.table(doc, "Таблица 4 – Ответы модели на dev (90 утверждений; 180 вызовов RRF и RRF + CE)",
            ["Вариант", "Accuracy", "SUPPORT", "CONTRADICT", "NOINFO", "Верная ссылка",
             "Обоснование передано", "Разобрано"],
            rows, widths=[3.2, 1.8, 1.8, 1.9, 1.7, 2.0, 2.2, 1.8], align_left_cols={0})
    B.para(doc, "Лучший поиск не дал лучших ответов. RRF поднял Accuracy с 0,733 до 0,778, а RRF + CE "
                "снизил до 0,756, хотя именно у него лучший MRR@3. Доля переданного обоснования на dev: "
                "0,850 у Dense, 0,867 у RRF и RRF + CE. Поштучно: RRF исправил 8 ответов и испортил 4, "
                "RRF + CE исправил 8 и испортил 6. Причина в том, что модель отвечает по первым трём "
                "документам, а не по всему списку: перестановки на четвёртом-двадцатом местах её не "
                "касаются. Верная ссылка считается по всем 60 утверждениям SUPPORT и CONTRADICT; "
                "неразобранный ответ входит в знаменатель как неверный, поэтому у Dense из ЛР2 "
                "разобрано 88 из 90.")

    B.figure(doc, ROOT / "report_lr3" / "figures" / "answers.png",
             "Рисунок 1 – Точность ответов: dev и отложенная часть", width_cm=10.5)

    h1s(doc, "5. Эксперимент 3: проверка на отложенной части")
    rows = [[r[0], r[5], r[6], r[7], r[8]] for r in search_rows]
    B.table(doc, "Таблица 5 – Поиск на holdout (128 утверждений Q+)",
            ["Вариант", "Hit@3", "Recall@3", "MRR@3", "Recall@20"], rows,
            widths=[3.4, 2.8, 3.0, 2.8, 3.0], align_left_cols={0})
    rows = hold_answers
    B.table(doc, "Таблица 6 – Ответы модели на holdout (210 утверждений; 420 вызовов)",
            ["Вариант", "Accuracy", "SUPPORT", "CONTRADICT", "NOINFO", "Верная ссылка",
             "Обоснование передано", "Разобрано"],
            rows, widths=[3.2, 1.8, 1.8, 1.9, 1.7, 2.0, 2.2, 1.8], align_left_cols={0})
    B.para(doc, "На отложенной части преимущество RRF + CE выросло по поиску: Hit@3 = 0,953 против "
                "0,898 у Dense, Recall@3 = 0,930 против 0,891. По MRR@3 разрыв, наоборот, сжался: "
                "0,868 против 0,861, тогда как на dev было 0,797 против 0,753. Это ожидаемо: вариант "
                "выбирался по dev, и часть преимущества была оптимизмом выбора.")
    B.para(doc, "Ответы на holdout: 0,686 у RRF + CE против 0,690 у Dense — разница в пределах одного "
                "ответа из двухсот десяти. Поштучно исправлено 9, испорчено 10. Зато RRF + CE лучше "
                "на SUPPORT (0,830 против 0,787), по доле верных ссылок (0,609 против 0,586) и по доле "
                "переданного обоснования (0,953 против 0,898), но хуже на NOINFO (0,549 против 0,610): "
                "больше найденных документов — охотнее модель называет метку вместо отказа. В этой "
                "таблице 420 вызовов: Dense и выбранный вариант на всех 210 утверждениях.")

    B.figure(doc, ROOT / "report_lr3" / "figures" / "search_metrics.png",
             "Рисунок 2 – Метрики поиска: dev и отложенная часть", width_cm=13.0)

    h1s(doc, "6. Разбор трейсов, выводы и границы")
    for text in (
        "BM25 нашёл то, что пропустил Dense: утверждение 1274 (SUPPORT). Эталонный документ 4406819: "
        "у Dense ранг 4, у BM25 — 2; вклад RRF 0,03175 (0,01562 + 0,01613); в списке RRF он 3-й, "
        "после переранжирования — 1-й. Переданы RRF: 27731651 [0–5], 7481159 [0–8], 4406819 [0–7]; "
        "RRF + CE: 4406819 [0–7], 27731651 [0–5], 7481159 [0–8]. Ответы: RRF — SUPPORT, 4406819 [5] "
        "(ссылка неверна); RRF + CE — SUPPORT, 4406819 [4, 5, 7] (ссылка верна). В топ-3 Dense эталона "
        "не было; RRF вернул его в контекст, переранжирование подняло на первое место.",
        "Dense нашёл то, что пропустил BM25: утверждение 756 (SUPPORT). Эталонный документ 2831620: "
        "у Dense ранг 3, у BM25 — 10; вклад RRF 0,03016 (0,01587 + 0,01429); в RRF он 4-й, после "
        "переранжирования — тоже 4-й. Переданы RRF: 17919731 [0–3], 27134527 [0–4], 8646760 [0–9]; "
        "RRF + CE: 27134527 [0–4], 17919731 [0–3], 25901598 [0–5]. Ответы Dense, RRF и RRF + CE — "
        "SUPPORT, 27134527 [0, 1, 4]: метка верна, а эталонный документ в контекст RRF уже не попал; "
        "потеря на этапе слияния.",
        "RRF изменил первую тройку: утверждение 314 (SUPPORT). Третий документ: Dense — 34498325, "
        "BM25 — 24896957, RRF — 25787749, RRF + CE — 22703082. Эталонный документ 4347374 в топ-3 "
        "не попал (лучший ранг — 5-й у BM25), его вклад RRF 0,01538 (только BM25). Ответы: Dense — "
        "SUPPORT, 2638387 [4, 5, 6]; RRF — SUPPORT, 2638387 [4, 6]; RRF + CE — SUPPORT, 2638387 [4]. "
        "Изменились переданные документы и предложения; эталон так и не найден.",
        "Переранжирование изменило ответ: утверждение 636 (SUPPORT). Эталонный документ 24294572: у "
        "Dense ранг 1, у BM25 — 3; вклад RRF 0,03227 (0,01639 + 0,01587); в RRF он 2-й, после "
        "переранжирования — 1-й. Ответы: RRF — CONTRADICT, 24294572 [3, 4, 5, 6, 7]; RRF + CE — "
        "CONTRADICT, 24294572 [4, 5, 6, 7]. Эталон был в контексте в обоих случаях, метка неверна "
        "в обоих; переранжирование убрало предложение 3 — изменилось чтение, а не поиск.",
    ):
        B.bullet(doc, text)
    B.para(doc, "Выводы. BM25 сам по себе слабее плотного поиска (MRR@3 = 0,700 против 0,753), но "
                "дополняет его: на глубине 3 у трёх утверждений он единственный нашёл обоснование. RRF "
                "поднимает Hit@3, но не MRR@3 и теряет часть находок одного метода. Переранжирование "
                "лучше всех по метрикам поиска (MRR@3 = 0,797 на dev, Hit@3 = 0,953 на holdout), однако "
                "до ответов модели это почти не доходит: на holdout разница в Accuracy — четыре "
                "тысячных в пользу Dense при исправленных девяти и испорченных десяти ответах.")
    B.para(doc, "Границы: один кодировщик и один cross-encoder, обученный на MS MARCO, а не на "
                "биомедицинских текстах; бюджет контекста и промпты не менялись. Holdout использован "
                "для итоговой проверки один раз; первый запуск прервался падением сервера после 138 "
                "утверждений Dense и был продолжен с --resume (исходный каталог сохранён, в таблицах — "
                "полный запуск из 420 вызовов); параметры после просмотра результатов не менялись. "
                "Списки всех четырёх вариантов для holdout в исходном запуске не сохранялись; они "
                "восстановлены детерминированным повтором поиска без вызовов модели и сверены с "
                "сохранёнными метриками — совпали.")
    B.para(doc, "Кодогенерация: реализация BM25, RRF и переранжирования, разбор трейсов и сборка "
                "отчёта написаны с помощью ассистента на основе языковой модели. Проверено четырьмя "
                "проверками п. 3.3, пересчётом всех таблиц из сохранённых списков и ответов, а также "
                "сверкой первых пяти результатов Dense с ЛР2 на всех девяноста утверждениях.")

    h1s(doc, "Приложение А. Как воспроизвести")
    B.para(doc, "Нужны сервер модели и данные ЛР2; порядок такой:")
    B.code_block(doc, "python checks_lr3.py\n"
                      "python exp_lr3.py --which search\n"
                      "python exp_lr3.py --which gen\n"
                      "python exp_lr3.py --which select\n"
                      "python exp_lr3.py --which holdout\n"
                      "python scripts/export_lr3_holdout_lists.py\n"
                      "python analyze_lr3.py && python traces_lr3.py\n"
                      "python scripts/measure_lr3_timing.py\n"
                      "python scripts/build_report_lr3_docx.py")
    B.para(doc, "Списки всех четырёх вариантов сохранены для каждого утверждения вместе с оценками и "
                "вкладами RRF; ответы модели — вместе с переданными документами и предложениями.")

    out = ROOT / "report_lr3.docx"
    doc.core_properties.title = "ЛР3. Улучшение поиска в RAG"
    doc.save(out)
    print(f"собран {out.name}: {out.stat().st_size / 1024:.0f} КБ")
    return out


if __name__ == "__main__":
    build()
