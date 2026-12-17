# Как запускать ЛР1 из PyCharm

Коротко: проект открывается как обычный Python-проект, но **интерпретатор надо взять
из ЛР0** — своего окружения у ЛР1 нет.

## 1. Открыть проект

**File → Open** → выбрать `D:\9个课设\lr1` (именно корень, не `lr1\lr1`) → **Trust Project**.

Проверка: в дереве слева видно `exp1.py`, `checks_lr1.py`, папки `lr1`, `serve`, `runs`.

## 2. Указать интерпретатор (без этого import openai упадёт)

**File → Settings → Project: lr1 → Python Interpreter → Add Interpreter → Add Local Interpreter**
→ вкладка **Existing** → путь:

```
D:\9个课设\lr0\.venv\Scripts\python.exe
```

Должно появиться имя **Python 3.14 (lr0)** в правом нижнем углу окна.

Проверка в терминале PyCharm (**Alt+F12**):

```powershell
(.venv) PS D:\9个课设\lr1> python -c "import openai, mlflow, matplotlib; print('ok')"
```

## 3. Запустить сервер модели (отдельное окно терминала)

```powershell
D:\9个课设\tools\llama\llama-server.exe -m D:\9个课设\models\Qwen_Qwen3-4B-Instruct-2507-Q4_K_M.gguf -c 16384 -np 1 -t 8 --host 127.0.0.1 --port 8080 --jinja --alias qwen3-4b --metrics
```

Ждать строку `listening on http://127.0.0.1:8080`. Это окно не закрывать.

## 4. Запустить скрипт

Три способа, любой:

| Способ | Как |
|---|---|
| из дерева | правый клик по `exp1.py` → **Run 'exp1'** |
| с клавиатуры | открыть файл → **Ctrl+Shift+F10** |
| через конфигурацию | **Run → Edit Configurations → + → Python** → Script path: `exp1.py`, Parameters: `--allow-dirty`, Working directory: корень проекта |

**Рабочий каталог можно не менять** — скрипты сами делают `os.chdir` в корень проекта.

## 5. Порядок и время

| Скрипт | Нужен сервер | Время | Что даёт |
|---|---|---|---|
| `checks_lr1.py` | `-np 1` | ~1 мин | 4 из 4 проверки |
| `exp1.py` | `-np 1` | ~20 мин | 28 записей: TTFT по длинам + кеш |
| `exp2.py` | `-np 1` | ~22 мин | 20 записей: TPOT |
| `exp3.py --slots 4` | **`-np 4`** | ~20 мин | 48 записей: нагрузка |
| `analyze_lr1.py` | не нужен | 10 с | таблицы, рисунки, паспорт |
| `scripts/make_report_pdf_lr1.py` | не нужен | 15 с | PDF |

## 6. Частые ошибки

| Сообщение | Причина | Что делать |
|---|---|---|
| `ModuleNotFoundError: openai` | выбран не тот интерпретатор | шаг 2 |
| `Есть незакоммиченные изменения` | git-дерево грязное | добавить `--allow-dirty` в Parameters |
| `Connection error` / `APIConnectionError` | сервер не запущен | шаг 3 |
| exp3 даёт странные числа | сервер с `-np 1` | перезапустить с `-np 4` |
| `DirtyTreeError` после правки файлов | то же | `git checkout -- .` или `--allow-dirty` |

## 7. Тот же порядок для ЛР2

Проект `D:\9个课设\lr2`, интерпретатор тот же, сервер тот же.
Скрипты: `checks_lr2.py`, `exp_lr2.py --which index|exp1|exp2`,
`reanalyze_lr2.py`, `analyze_lr2.py`, `scripts/make_report_pdf_lr2.py`.
Первый запуск `--which index` идёт ~10 минут (кодирование 5183 аннотаций на CPU).
