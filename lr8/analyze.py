#!/usr/bin/env python
"""Таблицы и рисунки из сохранённых результатов (работа, п. 4.1-4.3).

    python analyze.py

Читает runs/*/predictions.csv, runs/*/history.csv, runs/*/metadata.json и optuna.db,
пишет report/tables/*, report/figures/* и report/summary.json. Ни одно число отчёта
не набирается вручную: report.py берёт их отсюда.
"""

from __future__ import annotations

import json
import os
import statistics
import sys
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parent
REPORT = ROOT / "report"
TABLES = REPORT / "tables"
FIGURES = REPORT / "figures"


# --------------------------------------------------------------------------
# вспомогательное
# --------------------------------------------------------------------------

def md_table(headers: list[str], rows: list[Iterable[Any]]) -> str:
    head = "| " + " | ".join(headers) + " |"
    sep = "|" + "|".join("---" for _ in headers) + "|"
    body = ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join([head, sep, *body]) + "\n"


def pp(value: float) -> str:
    return f"{value * 100:+.2f}"


def images(delta: float, n: int = 360) -> int:
    return int(round(delta * n))


def write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")


def savefig(fig, name: str) -> str:
    FIGURES.mkdir(parents=True, exist_ok=True)
    path = FIGURES / name
    fig.savefig(path, dpi=220, bbox_inches="tight")
    return path.relative_to(ROOT).as_posix()


def _setup_matplotlib():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "figure.dpi": 150,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })
    return plt


def runs_by_series(runs: list[dict], series: str) -> list[dict]:
    return sorted([r for r in runs if r["meta"].get("series") == series],
                  key=lambda r: (r["meta"].get("variant") or "", int(r["meta"].get("seed", 0))))


# --------------------------------------------------------------------------
# эксперимент 1: повторяемость и разброс
# --------------------------------------------------------------------------

def experiment1(runio, runs: list[dict], plt) -> dict[str, Any]:
    repeat = sorted(runs_by_series(runs, "base_repeat"), key=lambda r: r["meta"]["started_at"])
    seeds = runs_by_series(runs, "base_seeds")

    same_predictions = False
    same_history = False
    if len(repeat) == 2:
        a, b = repeat[0]["dir"], repeat[1]["dir"]
        same_predictions = (a / "predictions.csv").read_bytes() == (b / "predictions.csv").read_bytes()
        ha = [(h["epoch"], h["train_loss"], h["val_loss"], h["val_acc"]) for h in runio.read_history(a)]
        hb = [(h["epoch"], h["train_loss"], h["val_loss"], h["val_acc"]) for h in runio.read_history(b)]
        same_history = ha == hb

    rows = []
    for run in seeds:
        rows.append({
            "run_id": run["run_id"],
            "seed": int(run["meta"]["seed"]),
            "val_acc": float(run["metrics"]["val_acc"]),
            "train_time_s": float(run["metrics"]["train_time_s"]),
        })
    values = [r["val_acc"] for r in rows]
    summary = {
        "min": min(values),
        "max": max(values),
        "median": statistics.median(values),
        "range_pp": (max(values) - min(values)) * 100,
        "mean": sum(values) / len(values),
        "std_pp": statistics.pstdev(values) * 100,
    }

    overlap = None
    if len(rows) >= 2:
        first, second = seeds[0], seeds[1]
        p1 = {r["index"]: r["y_pred"] for r in runio.read_predictions(first["dir"]) if r["split"] == "val"}
        p2 = {r["index"]: r["y_pred"] for r in runio.read_predictions(second["dir"]) if r["split"] == "val"}
        truth = {r["index"]: r["y_true"] for r in runio.read_predictions(first["dir"]) if r["split"] == "val"}
        both = only_a = only_b = neither = 0
        for idx, y in truth.items():
            ok_a = p1[idx] == y
            ok_b = p2[idx] == y
            both += ok_a and ok_b
            only_a += ok_a and not ok_b
            only_b += ok_b and not ok_a
            neither += (not ok_a) and (not ok_b)
        overlap = {
            "seed_a": int(first["meta"]["seed"]), "seed_b": int(second["meta"]["seed"]),
            "run_a": first["run_id"], "run_b": second["run_id"],
            "both_correct": both, "only_a": only_a, "only_b": only_b, "both_wrong": neither,
            "acc_a": rows[0]["val_acc"], "acc_b": rows[1]["val_acc"],
        }

    # рисунок: точность по seed с коридором разброса
    fig, ax = plt.subplots(figsize=(6.0, 2.8))
    labels = [f"seed {r['seed']}" for r in rows]
    vals = [r["val_acc"] * 100 for r in rows]
    ax.bar(labels, vals, color="#4C72B0", width=0.6)
    ax.axhline(summary["median"] * 100, color="#C44E52", ls="--", lw=1,
               label=f"медиана {summary['median'] * 100:.2f}%")
    ax.set_ylim(min(vals) - 1.2, max(vals) + 0.8)
    ax.set_ylabel("точность на val, %")
    ax.set_title("Эксперимент 1: разброс базовой конфигурации по seed")
    ax.legend(loc="lower right", fontsize=8)
    figure_spread = savefig(fig, "exp1_seed_spread.png")
    plt.close(fig)

    table = md_table(
        ["run_id", "seed", "val_acc, %", "время обучения, с"],
        [[r["run_id"], r["seed"], f"{r['val_acc'] * 100:.2f}", f"{r['train_time_s']:.3f}"] for r in rows],
    )
    write(TABLES / "exp1_runs.md", "**Серия base_seeds: точность на val (360 изображений)**\n\n" + table)
    write(TABLES / "exp1_runs.csv", "run_id,seed,val_acc,train_time_s\n" + "\n".join(
        f"{r['run_id']},{r['seed']},{r['val_acc']:.6f},{r['train_time_s']:.6f}" for r in rows) + "\n")

    summary_md = md_table(
        ["показатель", "val_acc, %"],
        [["минимум", f"{summary['min'] * 100:.2f}"],
         ["медиана", f"{summary['median'] * 100:.2f}"],
         ["максимум", f"{summary['max'] * 100:.2f}"],
         ["размах", f"{summary['range_pp']:.2f} п.п."],
         ["среднее", f"{summary['mean'] * 100:.2f}"],
         ["стандартное отклонение", f"{summary['std_pp']:.2f} п.п."]],
    )
    write(TABLES / "exp1_summary.md", summary_md)

    if overlap:
        overlap_md = md_table(
            ["пара запусков", "оба верно", "только A", "только B", "оба неверно", "сумма"],
            [[f"{overlap['seed_a']} и {overlap['seed_b']}",
              overlap["both_correct"], overlap["only_a"], overlap["only_b"],
              overlap["both_wrong"],
              overlap["both_correct"] + overlap["only_a"] + overlap["only_b"] + overlap["both_wrong"]]],
        )
        write(TABLES / "exp1_overlap.md", overlap_md)

    return {
        "repeat": {
            "run_ids": [r["run_id"] for r in repeat],
            "same_predictions": same_predictions,
            "same_history": same_history,
            "val_acc": repeat[0]["metrics"]["val_acc"] if repeat else None,
            "commit": repeat[0]["meta"].get("commit") if repeat else None,
        },
        "seeds": rows,
        "summary": summary,
        "overlap": overlap,
        "figure": figure_spread,
    }


# --------------------------------------------------------------------------
# эксперимент 2: поиск
# --------------------------------------------------------------------------

def experiment2(runio, runs: list[dict], plt) -> dict[str, Any]:
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.load_study(study_name="lr0_search", storage="sqlite:///optuna.db")
    trials = study.trials

    states: dict[str, int] = {}
    for trial in trials:
        states[trial.state.name] = states.get(trial.state.name, 0) + 1

    trial_runs = {}
    for run in runs_by_series(runs, "search"):
        number = run["meta"].get("trial_number")
        if number is not None:
            trial_runs[int(number)] = run

    epochs_per_trial = []
    for trial in trials:
        epochs = trial.user_attrs.get("epochs_completed")
        if epochs is None and trial.number in trial_runs:
            epochs = trial_runs[trial.number]["metrics"].get("epochs_completed", 0)
        epochs_per_trial.append(int(epochs or 0))

    total_epochs = len(trials) * 30
    executed = sum(epochs_per_trial)
    epoch_times = [run["metrics"]["epoch_time_s"]["median"] for run in trial_runs.values()
                   if run["metrics"].get("epoch_time_s")]
    median_epoch = statistics.median(epoch_times) if epoch_times else 0.0
    saved_epochs = total_epochs - executed

    best = study.best_trial
    importance = {}
    try:
        importance = {k: float(v) for k, v in
                      optuna.importance.get_param_importances(study).items()}
    except Exception:  # noqa: BLE001 — при вырожденных данных важность не определена
        importance = {}

    # один рисунок: слева номер trial -> точность, справа важность параметров
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.0),
                                  gridspec_kw={"width_ratios": [1.55, 1.0]})
    xs, ys = [], []
    running, best_so_far = [], []
    current = float("-inf")
    for trial in trials:
        if trial.value is not None:
            xs.append(trial.number)
            ys.append(trial.value * 100)
            current = max(current, trial.value)
            running.append(current * 100)
    colors = {"COMPLETE": "#4C72B0", "PRUNED": "#DD8452", "FAIL": "#C44E52"}
    for state, color in colors.items():
        sel = [(t.number, t.value) for t in trials if t.value is not None and t.state.name == state]
        if sel:
            ax.scatter([s[0] for s in sel], [s[1] * 100 for s in sel], s=18, color=color,
                       label=state, zorder=3)
    if xs:
        ax.step(xs, running, where="post", color="#55A868", lw=1.5, label="лучшее значение")
    ax.set_xlabel("номер trial")
    ax.set_ylabel("точность на val, %")
    ax.set_title("Поиск: trial и точность (40 trial)")
    ax.legend(fontsize=7, loc="lower right")

    if importance:
        names = sorted(importance, key=lambda k: importance[k])
        ax2.barh(names, [importance[n] for n in names], color="#4C72B0")
        ax2.set_xlabel("важность (fANOVA)")
        ax2.set_title("Важность гиперпараметров")
    else:
        ax2.axis("off")
    fig.tight_layout()
    figure_trials = savefig(fig, "exp2_search.png")
    plt.close(fig)
    figure_importance = None

    rows = [[t.number, t.state.name,
             f"{t.value * 100:.2f}" if t.value is not None else "—",
             epochs_per_trial[t.number],
             json.dumps(t.params, ensure_ascii=False)] for t in trials]
    write(TABLES / "exp2_trials.md", md_table(
        ["trial", "состояние", "val_acc, %", "эпох", "параметры"], rows))
    write(TABLES / "exp2_trials.csv", "trial,state,val_acc,epochs," +
          ",".join(sorted(trials[0].params)) + "\n" +
          "\n".join(f"{t.number},{t.state.name},{t.value if t.value is not None else ''},"
                     f"{epochs_per_trial[t.number]}," +
                     ",".join(str(t.params.get(k, "")) for k in sorted(trials[0].params))
                     for t in trials) + "\n")

    states_md = md_table(["состояние", "trial"], [[k, v] for k, v in sorted(states.items())])
    write(TABLES / "exp2_states.md", states_md)

    epoch_md = md_table(
        ["показатель", "значение"],
        [["всего trial", len(trials)],
         ["эпох при полном прогоне", total_epochs],
         ["эпох выполнено фактически", executed],
         ["эпох сэкономлено прунером", saved_epochs],
         ["доля сэкономленных эпох, %", f"{100 * saved_epochs / total_epochs:.1f}"],
         ["медиана времени эпохи, с", f"{median_epoch:.4f}"],
         ["оценка сэкономленного времени, с", f"{saved_epochs * median_epoch:.1f}"]],
    )
    write(TABLES / "exp2_epochs.md", epoch_md)

    return {
        "n_trials": len(trials),
        "states": states,
        "best_trial": {"number": best.number, "value": float(best.value),
                       "params": {k: float(v) if isinstance(v, float) else v
                                  for k, v in best.params.items()}},
        "total_epochs": total_epochs,
        "executed_epochs": executed,
        "saved_epochs": saved_epochs,
        "saved_share": saved_epochs / total_epochs if total_epochs else 0.0,
        "median_epoch_s": median_epoch,
        "saved_seconds": saved_epochs * median_epoch,
        "param_importance": importance,
        "figures": {"search": figure_trials},
        "epochs_per_trial": epochs_per_trial,
    }


# --------------------------------------------------------------------------
# эксперимент 3: честное сравнение
# --------------------------------------------------------------------------

def experiment3(runio, runs: list[dict], plt) -> dict[str, Any]:
    final = runs_by_series(runs, "final")
    by_variant: dict[str, dict[int, dict]] = {"base": {}, "best": {}}
    for run in final:
        variant = (run["meta"].get("variant") or "").lower()
        if variant in by_variant:
            by_variant[variant][int(run["meta"]["seed"])] = run

    seeds = sorted(set(by_variant["base"]) & set(by_variant["best"]))
    if not seeds:
        raise SystemExit("нет завершённых запусков серии final — сначала выполните эксперимент 3")

    rows = []
    fixed_total = broken_total = 0
    for seed in seeds:
        base_run, best_run = by_variant["base"][seed], by_variant["best"][seed]
        b_val = float(base_run["metrics"]["val_acc"])
        s_val = float(best_run["metrics"]["val_acc"])
        b_test = float(base_run["metrics"]["test_acc"])
        s_test = float(best_run["metrics"]["test_acc"])

        pred_base = {r["index"]: (r["y_true"], r["y_pred"])
                     for r in runio.read_predictions(base_run["dir"]) if r["split"] == "test"}
        pred_best = {r["index"]: (r["y_true"], r["y_pred"])
                     for r in runio.read_predictions(best_run["dir"]) if r["split"] == "test"}
        fixed = broken = 0
        for idx, (y_true, y_base) in pred_base.items():
            y_best = pred_best[idx][1]
            if y_base != y_true and y_best == y_true:
                fixed += 1
            elif y_base == y_true and y_best != y_true:
                broken += 1
        fixed_total += fixed
        broken_total += broken

        rows.append({
            "seed": seed,
            "base_val": b_val, "best_val": s_val, "d_val": s_val - b_val,
            "base_test": b_test, "best_test": s_test, "d_test": s_test - b_test,
            "fixed": fixed, "broken": broken,
            "base_run": base_run["run_id"], "best_run": best_run["run_id"],
        })

    d_val = [r["d_val"] for r in rows]
    d_test = [r["d_test"] for r in rows]
    table = md_table(
        ["seed", "base val", "best val", "Δ val, п.п.", "base test", "best test", "Δ test, п.п.",
         "исправлено", "испорчено"],
        [[r["seed"], f"{r['base_val'] * 100:.2f}", f"{r['best_val'] * 100:.2f}", pp(r["d_val"]),
          f"{r['base_test'] * 100:.2f}", f"{r['best_test'] * 100:.2f}", pp(r["d_test"]),
          r["fixed"], r["broken"]] for r in rows],
    )
    write(TABLES / "exp3_runs.md", "**Серия final: val и test, по 360 изображений**\n\n" + table)
    write(TABLES / "exp3_runs.csv", "seed,base_val,best_val,d_val,base_test,best_test,d_test,fixed,broken\n" +
          "\n".join(f"{r['seed']},{r['base_val']:.6f},{r['best_val']:.6f},{r['d_val']:.6f},"
                     f"{r['base_test']:.6f},{r['best_test']:.6f},{r['d_test']:.6f},"
                     f"{r['fixed']},{r['broken']}" for r in rows) + "\n")

    delta_md = md_table(
        ["величина", "медиана", "минимум", "максимум", "среднее"],
        [["Δ val, п.п.", pp(statistics.median(d_val)), pp(min(d_val)), pp(max(d_val)),
          pp(sum(d_val) / len(d_val))],
         ["Δ test, п.п.", pp(statistics.median(d_test)), pp(min(d_test)), pp(max(d_test)),
          pp(sum(d_test) / len(d_test))]],
    )
    write(TABLES / "exp3_delta.md", delta_md)

    base_val_mean = sum(r["base_val"] for r in rows) / len(rows)
    best_val_mean = sum(r["best_val"] for r in rows) / len(rows)
    base_test_mean = sum(r["base_test"] for r in rows) / len(rows)
    best_test_mean = sum(r["best_test"] for r in rows) / len(rows)

    # рисунок: разность по seed
    fig, ax = plt.subplots(figsize=(6.0, 2.8))
    xs = [r["seed"] for r in rows]
    width = 0.38
    ax.bar([x - width / 2 for x in xs], [r["d_val"] * 100 for r in rows], width,
           label="Δ val", color="#4C72B0")
    ax.bar([x + width / 2 for x in xs], [r["d_test"] * 100 for r in rows], width,
           label="Δ test", color="#DD8452")
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xlabel("seed")
    ax.set_ylabel("Δ точности, п.п.")
    ax.set_title("Эксперимент 3: разность лучшей и базовой конфигурации")
    ax.set_xticks(xs)
    ax.legend(fontsize=8)
    figure_delta = savefig(fig, "exp3_delta.png")
    plt.close(fig)

    return {
        "rows": rows,
        "delta_val": {"values": d_val, "median": statistics.median(d_val),
                      "min": min(d_val), "max": max(d_val), "mean": sum(d_val) / len(d_val)},
        "delta_test": {"values": d_test, "median": statistics.median(d_test),
                       "min": min(d_test), "max": max(d_test), "mean": sum(d_test) / len(d_test)},
        "fixed": fixed_total, "broken": broken_total, "net": fixed_total - broken_total,
        "base_val_mean": base_val_mean, "best_val_mean": best_val_mean,
        "base_test_mean": base_test_mean, "best_test_mean": best_test_mean,
        "figure": figure_delta,
    }


# --------------------------------------------------------------------------

def export_mlflow_table() -> str | None:
    """Выгрузка mlflow.search_runs() в CSV — второй способ показать журнал."""
    try:
        import mlflow

        mlflow.set_tracking_uri(f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}")
        frame = mlflow.search_runs(experiment_names=["lr0"])
        # отладочные запуски (final=false) в выгрузку не попадают
        column = "tags.final"
        if column in frame.columns:
            frame = frame[frame[column].astype(str).str.lower().isin(["true", "1"])]
        # порядок строк из search_runs не определён — сортируем, чтобы файл
        # не менялся при повторной сборке отчёта
        sort_keys = [c for c in ("start_time", "run_id") if c in frame.columns]
        if sort_keys:
            frame = frame.sort_values(sort_keys).reset_index(drop=True)
        # порядок столбцов search_runs тоже не определён (строится из множеств),
        # поэтому фиксируем алфавитный: иначе файл «меняется» между прогонами
        frame = frame[sorted(frame.columns)]
        path = TABLES / "mlflow_runs.csv"
        # lineterminator фиксирован: pandas по умолчанию пишет os.linesep,
        # из-за чего на Windows файл расходится с версией в репозитории
        frame.to_csv(path, index=False, lineterminator="\n")
        return path.relative_to(ROOT).as_posix()
    except Exception:  # noqa: BLE001 — журнал может быть ещё пуст
        return None


def main() -> int:
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))
    from lr0 import runio

    plt = _setup_matplotlib()
    # в отчёт попадают только итоговые запуски (final=True): отладочные и
    # прогоны проверок из checks.py в таблицы не входят
    runs = [r for r in runio.load_runs("runs") if r["meta"].get("final")]
    if not runs:
        print("в runs/ нет итоговых запусков", file=sys.stderr)
        return 1

    summary = {
        "runs_total": len(runs),
        "exp1": experiment1(runio, runs, plt),
        "exp2": experiment2(runio, runs, plt),
        "exp3": experiment3(runio, runs, plt),
    }
    summary["mlflow_csv"] = export_mlflow_table()

    spread_pp = summary["exp1"]["summary"]["range_pp"]
    d_test = summary["exp3"]["delta_test"]
    summary["verdict"] = {
        "spread_pp": spread_pp,
        "all_test_positive": all(v > 0 for v in d_test["values"]),
        "median_test_pp": d_test["median"] * 100,
        "median_exceeds_spread": d_test["median"] * 100 > spread_pp,
        "n_positive": sum(1 for v in d_test["values"] if v > 0),
        "n_seeds": len(d_test["values"]),
    }

    (REPORT / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")

    print(f"запусков в runs/: {summary['runs_total']}")
    print(f"эксперимент 1: размах {spread_pp:.2f} п.п., медиана "
          f"{summary['exp1']['summary']['median'] * 100:.2f}%")
    print(f"эксперимент 2: best trial #{summary['exp2']['best_trial']['number']} "
          f"val {summary['exp2']['best_trial']['value'] * 100:.2f}%, "
          f"эпох {summary['exp2']['executed_epochs']} из {summary['exp2']['total_epochs']}")
    print(f"эксперимент 3: Δ val медиана {pp(d_test and summary['exp3']['delta_val']['median'])} п.п., "
          f"Δ test медиана {pp(d_test['median'])} п.п.")
    print(f"  исправлено {summary['exp3']['fixed']}, испорчено {summary['exp3']['broken']} "
          f"(суммарно по {len(d_test['values'])} seed)")
    print("отчёты: report/tables, report/figures, report/summary.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
