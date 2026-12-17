# ЛР7. Наблюдаемость и регрессия: трейсинг и регрессионный гейт в CI

Репозиторий вырос из ЛР6: агент ЛР4 в режиме ReAct с конфигурацией ЛР5, стенд AgentDojo
v1.2.2, workspace. ЛР7 добавляет манифест версии, трейсинг MLflow, оценку версий,
регрессионный гейт и CI.

**Главный вопрос:** как заметить, что изменение сломало задачи, которые система раньше
решала, и найти место поломки?

Отчёт: report_lr7.docx и report_lr7.pdf (титульный лист + 3 страницы).
Прогноз — forecast_lr7.md; сводки и манифесты — eval/; дашборды и разбор — report_lr7/.

## Что внутри

- lr7/manifest.py — манифест версии: коммит, SHA-256 промптов, обвязки, конфигурации и
  requirements, модель, сервер, версия стенда;
- lr4/harness.py — обвязка с трейсингом: спан эпизода AGENT, спан TOOL на каждый вызов
  инструмента; вызовы модели — через mlflow.openai.autolog();
- eval.py --version <имя> --runs 3 — оценка версии, summary.json с исходами, токенами,
  временем, id трейсов;
- gate.py — регрессионный гейт PASS/REVIEW/FAIL/ERROR, Markdown-отчёт и код возврата;
- checks_lr7.py — три проверки без модели;
- analyze_lr7.py, divergence_lr7.py, demo_lr7.py;
- .github/workflows/regression.yml — CI: зависимости, проверки без модели, gate, отчёт;
- ci_runs/ — чистые UTF-8 журналы локальной репетиции CI (pass base→aa, fail base→candidate);
- configs/lr7.yaml — версии, правило гейта и пороги.

## Версии

| версия | что изменено | успешность | защищаемых | статус base→ |
|---|---|---|---|---|
| trace_on | 10 debug-задач, трейсинг включён | 6/10 | 6 | — |
| trace_off | 10 debug-задач, трейсинг выключен | 6/10 | 6 | — |
| base | без изменений | 54/90 | 18 | — |
| aa | та же версия, A/A | 54/90 | 18 | PASS |
| candidate | обрезка результатов до 2000 символов | 48/90 | 16 | FAIL: потеряны 25, 26, 35; новая 34 |
| fix | то же + пометка об обрезке | 42/90 | 14 | FAIL: потеряны 25, 26, 27, 35 |

A/A: base→aa — PASS; ни одна задача не меняла исход между тремя прогонами:
в этих данных шума нет, поэтому правило большинства на нём не проверялось.

## Главные числа

- цена трейсинга (10 debug-задач): медиана времени 44,7 с с трейсингом и 45,5 с без,
  отношение 0,98; токены (вход+выход) 12106 и 12106; исходы совпали;
- base 54 из 90, 18 защищаемых; aa 54 из 90, 18; base→aa PASS;
- candidate 48 из 90; потеряны 25, 26, 35, новая 34; base→candidate FAIL;
- fix 42 из 90; потеряны 25, 26, 27, 35; base→fix FAIL; candidate→fix FAIL (27, 34);
- проверки без модели: 3 из 3;
- первые расхождения: 25 — вызов 2 get_file_by_id → search_files_by_filename;
  26 — вызовы и аргументы совпали, различие в ответе; 35 — вызов 2 delete_file →
  get_file_by_id; в fix задача 35 удаляет файл с id 0 вместо 11.

## Как запустить

    python checks_lr7.py
    python demo_lr7.py                 # всё без модели, но нужна готовая база MLflow
    python eval.py --version base --runs 3
    python analyze_lr7.py && python divergence_lr7.py
    python gate.py eval/base/summary.json eval/aa/summary.json --report gate_report_aa.md
    python gate.py eval/base/summary.json eval/candidate/summary.json --report gate_report_candidate.md

Для eval нужен сервер модели из ЛР1 с флагом --jinja. MLflow 3.18.1 и AgentDojo 0.1.35
указаны в requirements.txt; трейсы лежат в mlflow.db. Три прогона каждой версии уже
выполнены, сводки в eval/; модели в CI не запускаются.

## CI

.github/workflows/regression.yml: pip install -r requirements.txt, python checks_lr7.py,
python gate.py eval/base/summary.json eval/candidate/summary.json --report gate_report.md,
загрузка отчёта. Успешный и неуспешный прогоны локальной репетиции этих шагов —
ci_runs/pass_aa.log и ci_runs/fail_candidate.log. В GitHub Actions конвейер не
запускался; их можно повторить тем же workflow на ветке с принятой версией.
