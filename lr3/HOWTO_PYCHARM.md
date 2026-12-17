# ЛР3 в PyCharm: как запускать

Проект: `D:\9个课设\lr3`. Окружение уже готово: `.venv` — ссылка на рабочее окружение ЛР0 (Python 3.14.4, torch 2.15, sentence-transformers, openai, mlflow).

## 1. Открыть проект

File → Open → `D:\9个课设\lr3` → Trust Project.

## 2. Интерпретатор

Если PyCharm предложит «создать venv» — **отказаться**: он создаёт окружение на Python 3.15, в котором не ставится pip.

Settings → Project: lr3 → Python Interpreter → Add Interpreter → Add Local Interpreter → **Select existing** → указать:

`D:\9个课设\lr0\.venv\Scripts\python.exe`

Подпись «Python 3.14 (lr0)». Проверка: в терминале PyCharm

```powershell
python -c "import sys, torch; print(sys.version.split()[0], torch.__version__)"
```

должно напечатать `3.14.4 2.15.0+cpu`.

## 3. Какие файлы что требуют

| Файл | Параметры | Нужен сервер | Время |
|---|---|---|---|
| checks_lr3.py | нет | нет | ~30 с (первый раз скачивает cross-encoder) |
| exp_lr3.py | `--which search` | нет | ~4 мин |
| exp_lr3.py | `--which gen` | **да** | ~2 ч 47 мин (180 вызовов) |
| exp_lr3.py | `--which select` | нет | 1 с |
| exp_lr3.py | `--which holdout` | **да** | ~2 ч 5 мин (420 вызовов; при обрыве — с `--resume`) |
| analyze_lr3.py | нет | нет | 5 с |
| traces_lr3.py | нет | нет | 5 с |
| scripts/build_report_lr3_docx.py | нет | нет | 5 с |

Все запуски уже сделаны: результаты лежат в `runs/`, отчёт — в `report_lr3.docx`.

## 4. Настроить Run-конфигурацию

Run → Edit Configurations… → **+** → Python:

- **Script path**: `D:\9个课设\lr3\exp_lr3.py`
- **Parameters**: `--which search`
- **Working directory**: `D:\9个课设\lr3`
- **Python interpreter**: `lr0\.venv\Scripts\python.exe`

OK → Run. Для других этапов меняется только поле Parameters.

## 5. Проверка сервера (для gen и holdout)

Сервер модели должен отвечать: открыть в браузере `http://127.0.0.1:8080/props` — если отвечает, сервер жив. Если нет:

```powershell
cd D:\9个课设
.\tools\llama\llama-server.exe -m .\models\Qwen_Qwen3-4B-Instruct-2507-Q4_K_M.gguf -c 16384 -np 1 -t 8 --host 127.0.0.1 --port 8080 --jinja --alias qwen3-4b
```

запускать в своём терминале, окно не закрывать.

## 6. Что показать за две минуты

1. `checks_lr3.py` — четыре проверки (BM25 против ручного расчёта, RRF на игрушечном примере, переранжирование не меняет кандидатов, Dense совпадает с ЛР2).
2. `demo_lr3.py` — одной кнопкой: проверки, таблицы и трейсы (около полминуты, без сервера).
3. `traces_lr3.py` — четыре разобранных случая с рангами и вкладами RRF.

## 7. Частые ошибки

| Сообщение | Причина | Что делать |
|---|---|---|
| `error: the following arguments are required: --which` | запуск без параметров | добавить `--which search` в Run-конфигурацию |
| `Есть незакоммиченные изменения` | правки в коде | закоммитить или добавить `--allow-dirty` |
| `Connection error` / `APIConnectionError` | сервер не поднят | шаг 5 |
| Ошибка `pip` при создании venv | PyCharm взял Python 3.15 | шаг 2, выбрать существующее окружение |
