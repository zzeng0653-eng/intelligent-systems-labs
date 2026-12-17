# Сервер модели ЛР1: команды запуска и журналы

Модель: **Qwen3-4B-Instruct-2507 Q4_K_M** (2,33 ГБ),
SHA-256 `2fde00ce69dd4899c70d020845e2638353015bba0fdf161b3eb965f2bca4464e`.

Сервер: **llama.cpp b13171** (commit 88405c1af), сборка под Windows x64 CPU.
Исполняемый файл в репозиторий не входит (24 МБ): `llama-b13171-bin-win-cpu-x64.zip`
с https://github.com/ggml-org/llama.cpp/releases/tag/b13171.

## Запуск для экспериментов 1 и 2 (один слот)

```
llama-server.exe -m ..\models\Qwen_Qwen3-4B-Instruct-2507-Q4_K_M.gguf -c 16384 -np 1 -t 8 --host 127.0.0.1 --port 8080 --jinja --alias qwen3-4b --metrics
```

## Запуск для эксперимента 3 (четыре слота)

```
llama-server.exe -m ..\models\Qwen_Qwen3-4B-Instruct-2507-Q4_K_M.gguf -c 16384 -np 4 -t 8 --host 127.0.0.1 --port 8080 --jinja --alias qwen3-4b --metrics
```

При `-np 4` контекст делится между слотами: по 4096 токенов на слот (проверяется
запросом `/props`, поле `default_generation_settings.n_ctx`).

## Журналы

| Файл | Что внутри |
|---|---|
| `serve/llama-np1.log` | запуск с одним слотом, `-lv 4`: метаданные GGUF, память, KV-кеш |
| `serve/llama-np4.log` | запуск с четырьмя слотами (эксперимент 3) |
| `serve/exp1.log`, `exp2.log`, `exp3.log` | вывод серий |

Журналы llama.cpp записаны в UTF-16 (перенаправление PowerShell 5.1), поэтому
читаются как `Get-Content` или `open(..., encoding="utf-16")`.

## Что взять из журнала для паспорта

Строка `memory breakdown [MiB] … 3094 = 692 + 2304 + 98` — 2304 МиБ это KV-кеш:
16 384 токена × 147 456 Б = 2304 МиБ (144 КБ на токен при 36 слоях, 8 KV-головах и
голове размерности 128 в FP16).

## Проверка, что сервер жив

```
curl http://127.0.0.1:8080/v1/models
curl http://127.0.0.1:8080/props
```
