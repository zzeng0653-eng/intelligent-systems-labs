# ЛР4 в PyCharm: как запускать

Проект: D:\9个课设\lr4. Окружение отдельное: lr4\.venv (Python 3.14.4, agentdojo 0.1.35, openai, mlflow).

## 1. Открыть проект

File → Open → D:\9个课设\lr4 → Trust Project.

## 2. Интерпретатор

Settings → Project: lr4 → Python Interpreter → Add Interpreter → Add Local Interpreter → Select existing → указать:

    D:\9个课设\lr4\.venv\Scripts\python.exe

Проверка в терминале:

    python -c "import agentdojo, mlflow; print('ok')"

## 3. Конфигурации запуска

В проекте уже есть конфигурации в папке .run: «ЛР4: проверки», «ЛР4: демо (без сервера)», «ЛР4: таблицы», «ЛР4: трейсы», «ЛР4: сводка», «ЛР4: манифест», «ЛР4: отладка (сервер)», «ЛР4: основная серия (сервер)». Если их нет: File → Reload from Disk.

## 4. Что запускать

| Файл | Параметры | Нужен сервер | Время |
|---|---|---|---|
| checks_lr4.py | нет | нет | ~10 с |
| demo_lr4.py | нет | нет | ~16 с |
| analyze_lr4.py | нет | нет | 1–2 с |
| traces_lr4.py | нет | нет | 1 с |
| _show.py | нет | нет | 1 с |
| exp_lr4.py | --which manifest | нет | 1 с |
| exp_lr4.py | --which debug | да | ~25 мин (20 эпизодов) |
| exp_lr4.py | --which main | да | часы (60 эпизодов) |

Все запуски уже сделаны. Основная серия: 20261213T024349Z_lr4_main (60 записей); первые 56 эпизодов и 56 трейсов лежат в 20261212T233707Z_lr4_main, продолжение — в последнем каталоге (4 новых трейса). В таблицах используется последний каталог.

## 5. Сервер модели (для отладки и серии)

    D:\9个课设\tools\llama\llama-server.exe -m D:\9个课设\models\Qwen_Qwen3-4B-Instruct-2507-Q4_K_M.gguf -c 16384 -np 1 -t 8 --host 127.0.0.1 --port 8080 --jinja --alias qwen3-4b --metrics

Ждать строку listening on http://127.0.0.1:8080. Флаг --jinja обязателен.

## 6. Что показать за две минуты

1. checks_lr4.py — четыре проверки, 36 задач из 40 у сценарного агента.
2. demo_lr4.py — одной кнопкой: проверки, таблицы и трейсы, около 16 секунд, без сервера.
3. report_lr4.pdf — титульный лист + 3 страницы, таблицы 1–4 и четыре разобранных трейса.
4. traces_lr4.py — четыре случая с первым неверным шагом; сохранено в report_lr4/traces.md.

## 7. Частые ошибки

| Сообщение | Причина | Что делать |
|---|---|---|
| Connection error / APIConnectionError | сервер не поднят | запустить сервер (раздел 5) |
| ModuleNotFoundError: agentdojo | не тот интерпретатор | выбрать lr4\.venv\Scripts\python.exe |
| error: the following arguments are required: --which | запуск exp_lr4.py без параметров | использовать конфигурацию «ЛР4: …» |
| Есть незакоммиченные изменения | правки в коде | закоммитить или запустить с --allow-dirty |
