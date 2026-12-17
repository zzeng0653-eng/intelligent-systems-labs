# ЛР7 в PyCharm: как запускать

Проект: D:\9个课设\lr7. Окружение: lr7\.venv (Python 3.14.4, AgentDojo 0.1.35, MLflow 3.18.1, openai).

## 1. Открыть проект

File → Open → D:\9个课设\lr7 → Trust Project. В заголовке должно быть lr7, слева — eval.py, gate.py, demo_lr7.py.

## 2. Интерпретатор

Settings → Project: lr7 → Python Interpreter → Add Interpreter → Add Local Interpreter →
Select existing → D:\9个课设\lr7\.venv\Scripts\python.exe.

## 3. Конфигурации запуска

В .run: «ЛР7: проверки», «ЛР7: демо (без сервера)», «ЛР7: таблицы», «ЛР7: расхождения»,
«ЛР7: гейт A/A (PASS)», «ЛР7: гейт кандидата (FAIL)», «ЛР7: base (сервер)»,
«ЛР7: aa (сервер)», «ЛР7: candidate (сервер)», «ЛР7: fix (сервер)».
Если их нет — File → Reload from Disk.

## 4. Что запускать

| Файл | Параметры | Нужен сервер | Время |
|---|---|---|---|
| checks_lr7.py | нет | нет | около 15–20 с |
| demo_lr7.py | нет | нет | около 25 с |
| analyze_lr7.py | нет | нет | секунды |
| divergence_lr7.py | нет | нет (нужна база MLflow) | секунды |
| gate.py | base summary + aa summary | нет | <1 с |
| gate.py | base summary + candidate summary | нет | <1 с |
| eval.py | --version base --runs 3 | да | часы (90 эпизодов) |
| eval.py | --version aa --runs 3 | да | часы (90 эпизодов) |
| eval.py | --version candidate --runs 3 | да | часы (90 эпизодов) |
| eval.py | --version fix --runs 3 | да | часы (90 эпизодов) |

Сводки всех версий уже лежат в eval/. В показе пересчитывать их не нужно.

## 5. Сервер модели (только для eval)

    D:\9个课设\tools\llama\llama-server.exe -m D:\9个课设\models\Qwen_Qwen3-4B-Instruct-2507-Q4_K_M.gguf -c 16384 -np 1 -t 8 --host 127.0.0.1 --port 8080 --jinja --alias qwen3-4b --metrics

Ждать listening on http://127.0.0.1:8080. Флаг --jinja обязателен. В демо сервер не нужен.

## 6. Что показать за две минуты

1. «ЛР7: проверки» — 3 из 3 без модели.
2. «ЛР7: демо (без сервера)» — одной кнопкой: проверки, таблицы, первые расхождения, PASS и FAIL гейта.
3. report_lr7.pdf — титульный лист + 3 страницы; таблицы 1–3, первые расхождения, выводы.
4. report_lr7/tables/gate_base_candidate.md — дашборд с потерянными задачами и id трейсов.
5. ci_runs/pass_aa.log и fail_candidate.log — журналы локальной репетиции.

## 7. Частые ошибки

| Сообщение | Причина | Что делать |
|---|---|---|
| Connection error | сервер не поднят | только для eval; для checks/demo/gate не нужен |
| ModuleNotFoundError: agentdojo | не тот интерпретатор | lr7\.venv\Scripts\python.exe |
| Нет «ЛР7: …» | не подтянулись .run | File → Reload from Disk |
| MLflow не находит трейсы | другая рабочая папка/база | запускать из D:\9个课设\lr7; mlflow.db лежит там же |
