# ЛР1. Инференс и развёртывание языковой модели

Репозиторий вырос из ЛР0: каркас запусков (`lr0/`), проверка чистого дерева, каталоги
запусков по Правилам п. 4.2 и `forecast` перед опытами — те же. ЛР1 добавляет сервер
модели, измеритель задержек и три серии экспериментов.

**Главный вопрос:** из чего складывается время ответа языковой модели и как оно меняется,
когда пользователей становится много?

Отчёт: `report_lr1.docx` и `report_lr1.pdf` (титульный лист + 4 страницы, сборка
`scripts/build_report_lr1_docx.py`); полный текст — `report_lr1.md`. Прогноз —
`forecast_lr1.md`.
Паспорт сервера — `serve/passport.json`, команды запуска — `serve/README.md`,
подключение для следующих работ — `endpoint.yaml`.

## Что добавлено к ЛР0

| Файл | Назначение |
|---|---|
| `lr1/client.py` | клиент-измеритель: TTFT, TPOT, полное время, число токенов из usage |
| `lr1/prompts.py` | текст Gutenberg → запрос заданной длины в токенах, уникальная метка |
| `lr1/runner.py` | каталог запуска ЛР1: config.yaml, metadata.json, results.jsonl, metrics.json |
| `lr1/experiments.py` | общие части: endpoint.yaml, прогрев, сводки |
| `lr1/load.py` | нагрузка на asyncio: несколько клиентов из общей очереди |
| `exp1.py` | длина запроса и TTFT + кеш префикса |
| `exp2.py` | длина ответа и TPOT, аппроксимация прямой |
| `exp3.py` | нагрузка 1/2/4 клиента, пропускная способность и goodput |
| `checks_lr1.py` | четыре проверки п. 3.4 (арифметика метрик, 64 токена, повтор, KV-кеш) |
| `analyze_lr1.py` | таблицы, рисунки и паспорт сервера из сохранённых запусков |

## Как запустить

```bash
# 1) сервер (в отдельном терминале, см. serve/README.md)
llama-server -m <gguf> -c 16384 -np 1 -t 8 --host 127.0.0.1 --port 8080 --jinja --alias qwen3-4b

# 2) проверки и серии
python checks_lr1.py
python exp1.py            # 28 записей
python exp2.py            # 20 записей
# перезапустить сервер с -np 4
python exp3.py --slots 4  # 48 записей

# 3) сводки и отчёт
python analyze_lr1.py
python scripts/make_report_pdf_lr1.py

# 4) журнал MLflow (Правила, п. 4)
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```

Флажок `--allow-dirty` у `exp1.py`, `exp2.py` и `exp3.py` делает отладочный
прогон (`final=false`): в сводки такие запуски не попадают.

---

# ЛР0. Воспроизводимый эксперимент: подбор гиперпараметров нейросети


Каркас запусков для курса «Интеллектуальные системы». Одна команда обучает и оценивает
небольшую полносвязную сеть на `load_digits`, сохраняет всё нужное для повторения
запуска и пишет результаты в MLflow. Поверх каркаса — поиск гиперпараметров в Optuna
и честное сравнение «базовая конфигурация против лучшей» с поправкой на разброс по seed.

**Главный вопрос работы:** дал ли подбор гиперпараметров улучшение, которое больше
случайного разброса?

## Установка

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows;  Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements.txt
```

Нужен Python 3.10+ и Git (каркас проверяет чистоту рабочего дерева, Правила п. 4.3).
Всё считается на CPU, GPU не требуется.

## Данные

```bash
python scripts/build_data.py
```

Строит `data/split.json` (1077 / 360 / 360; `split_seed = 0`) и `data/manifest.json`
с источником, правилом отбора, размерами частей и SHA-256. Разбиение фиксировано
в репозитории: все запуски идут на одних и тех же индексах.

## Работа в PyCharm

Проект открывается как обычный каталог: **File → Open** → `lr0`.
Интерпретатор: **Settings → Project → Python Interpreter → Add → Existing** →
`lr0\.venv\Scripts\python.exe` (не создавайте новый venv, иначе придётся ставить
зависимости заново). Рабочий каталог у конфигураций запуска — корень проекта;
скрипты сами переходят в него, поэтому можно запускать и из другой папки.

Быстрее всего — терминал PyCharm (**Alt+F12**): в нём работают те же команды, что
в инструкции ниже. Окно **Git** показывает историю коммитов и статус дерева.
Служебный каталог `.idea/` в `.gitignore`, поэтому открытие проекта не делает
дерево грязным и не мешает итоговым запускам.

## Один запуск

```bash
python train.py --config configs/base.yaml                  # итоговый запуск
python train.py --config configs/base.yaml --seed 3 --eval-test
python train.py --config configs/base.yaml --allow-dirty     # отладочный запуск
```

Аргументы командной строки переопределяют файл; в `runs/<run_id>/config.yaml`
попадает итоговая конфигурация. Без `--allow-dirty` запуск отказывается начинаться,
если `git status --porcelain` не пуст. `--eval-test` добавляет оценку на отложенной
части test — только для итоговых запусков.

## Серии экспериментов

Все команды выполняются из корня репозитория; каждая серия — отдельный набор запусков.
Перед итоговой серией код должен быть закоммичен.

```bash
# Эксперимент 1: повторяемость (два запуска с seed 0) и разброс по seed 1..5
python scripts/run_series.py --configs configs/base.yaml --seeds 0 --series base_repeat
python scripts/run_series.py --configs configs/base.yaml --seeds 0 --series base_repeat
python scripts/run_series.py --configs configs/base.yaml --seeds 1-5 --series base_seeds

# Эксперимент 2: поиск гиперпараметров, 40 trial; первый заход можно прервать
python search.py --n-trials 10
python search.py --n-trials 40

# Эксперимент 3: честное сравнение, seed 101..105 (в поиске не использовались)
python scripts/run_series.py --configs configs/base.yaml configs/best.yaml \
    --seeds 101-105 --series final --eval-test
```

`configs/best.yaml` создаётся из лучшего trial:

```bash
python scripts/make_best_config.py            # читает optuna.db, пишет configs/best.yaml
```

## Таблицы и отчёт

```bash
python checks.py                # проверки реализации, п. 3.4 (в отчёт не входят)
python analyze.py               # таблицы и рисунки из runs/ и optuna.db -> report/
python report.py                # собирает report.md из посчитанных таблиц
python scripts/make_report_pdf.py   # report_lr0.pdf через headless Edge (нужен markdown)
```

Отчёт в оформлении образца курсового проекта собирается отдельно:

```bash
python scripts/build_report_docx.py            # report_lr0.docx
# номера страниц в оглавлении зависят от вёрстки, поэтому их подставляет
# отдельный шаг по PDF-сборке; после него документ собирается заново
python scripts/fill_toc_pages.py report_lr0.pdf
python scripts/build_report_docx.py
```

Оформление взято из образца: A4 с полями 2/1,5/2/2 см, Times New Roman 12 pt,
выключка по формату, абзацный отступ 1,25 см, межстрочный 1,079; заголовок главы
13 pt полужирным с новой страницы, подраздела — 12,5 pt; таблицы «Таблица N – …»
с сеткой 10,5 pt; рисунки с подписью «Рис. N. …» по центру; номера страниц внизу
справа, на титульном листе номера нет; оглавление с отточием.

Числа в отчёте не набираются руками: `report.py` подставляет значения, которые
`analyze.py` пересчитал из `runs/*/predictions.csv`, `runs/*/history.csv` и `optuna.db`.
Текст отчёта — шаблон `report/report_template.md` с подстановками `{{имя}}`;
если какая-то подстановка не заполнена, `report.py` завершится с ошибкой.

## Что где лежит

| Путь | Что это |
|---|---|
| `train.py` | запуск одного обучения по конфигурации |
| `search.py` | поиск Optuna, продолжается после обрыва |
| `checks.py` | самопроверки каркаса (п. 3.4) |
| `analyze.py`, `report.py` | таблицы, рисунки и сборка отчёта |
| `lr0/config.py` | слияние с умолчаниями, проверка, канонический YAML |
| `lr0/data.py` | разбиение, манифест, загрузка, масштаб признаков |
| `lr0/experiment.py` | обучение, каталог запуска, MLflow, статусы |
| `lr0/runio.py` | чтение/запись файлов запуска, пересчёт метрик |
| `lr0/gitmeta.py` | проверка чистоты дерева, коммит, версии |
| `configs/` | `base.yaml`, `best.yaml`, пространство поиска |
| `data/` | `split.json` и `manifest.json` |
| `forecast.md` | прогноз, записанный до экспериментов |
| `report.md` | отчёт (2–3 страницы) |
| `report_lr0.docx` | тот же отчёт в оформлении образца курсового проекта |
| `scripts/build_report_docx.py` | сборка `report_lr0.docx` из артефактов |
| `scripts/fill_toc_pages.py` | номера страниц для оглавления по PDF-сборке |

## Каталог запуска

`runs/<run_id>/` — `config.yaml`, `metadata.json`, `history.csv` (дописывается по эпохам),
`predictions.csv`, `metrics.json`; при ошибке — `error.txt` с трейсбеком, уже записанные
файлы сохраняются. `metrics.json` пересчитывается из `predictions.csv` и `history.csv`,
а не берётся из памяти.

## Журнал

MLflow пишет в `mlflow.db` (SQLite) и `mlartifacts/<mlflow_run_id>/`; Optuna — в `optuna.db`.
Запуски, `mlflow.db`, `mlartifacts/`, `optuna.db` в репозиторий не входят (см. `.gitignore`).

В журнале лежат не только итоговые запуски: по одному каталогу `runs/` на запуск
(57 штук), две родительские записи сессий поиска (до и после перерыва) и отладочные
записи с тегом `final=false`. В отчёт и в выгрузку попадают только итоговые.

```bash
python -c "import mlflow; mlflow.set_tracking_uri('sqlite:///mlflow.db'); mlflow.set_experiment('lr0'); print(mlflow.search_runs().to_csv('runs_index.csv', index=False))"
```

Готовая выгрузка журнала лежит в `report/tables/mlflow_runs.csv` (её делает `analyze.py`).

## Результаты, полученные в этой работе

| Серия | Запусков | Что показывает |
|---|---|---|
| `base_repeat` | 2 | два запуска с seed 0 совпали побайтово |
| `base_seeds` | 5 | val 95.56–96.11%, размах 0.56 п.п. |
| `search` | 40 trial | 22 COMPLETE, 18 PRUNED; лучший trial 11 — 98.06% |
| `final` | 10 | лучшая конфигурация +1.94 п.п. на val и +1.67 п.п. на test (медиана) |

Подробности и разбор по ЛР0 — в `report.md` (полный текст); сданный отчёт ЛР0 —
`report_lr0.docx` и `report_lr0.pdf`.

## Артефакты для сдачи

Каталоги `runs/` (три серии ЛР1; запуски ЛР0 лежат в `lr0/runs`), `optuna.db`,
`mlflow.db` и `mlartifacts/` в репозиторий не входят — они собираются в архив рядом
с репозиторием. Отчёт ЛР1, таблицы и рисунки лежат в репозитории.

## Воспроизводимость

Сидятся `random`, NumPy и PyTorch; DataLoader получает генератор с тем же seed,
`num_workers=0`; включён `torch.use_deterministic_algorithms(True)`, число потоков
зафиксировано (`runtime.num_threads`). Два запуска с одним seed дают одинаковые
`predictions.csv` и одинаковую `history.csv` **кроме столбца `epoch_time_s`** — время
эпохи зависит от машины и по определению не воспроизводится; `checks.py` сравнивает
все остальные столбцы и файл предсказаний целиком.

Значение trial, которое Optuna сохраняет как результат, — это `val_acc` последней
эпохи из `history.csv` (10 знаков после запятой). Оно может отличаться от `val_acc`
в `metrics.json` примерно на 1e-10: это формат файла, а не расхождение обучения.
Проверка: повторный запуск `configs/best.yaml` с seed 0 даёт те же 353 из 360 на val,
что и trial 11, — и 30 эпох истории.
