"""Lectura i gràfics dels resultats guardats per als quaderns Marimo."""

import csv
import json
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

import numpy as np
from matplotlib.dates import DateFormatter
from matplotlib.figure import Figure

OUTPUT = Path(__file__).resolve().parents[1] / "outputs"
EXPERIMENTS = {"E0": OUTPUT / "experiment_0", "E1": OUTPUT / "experiment_1", "E2": OUTPUT / "experiment_2"}
COLORS = {"E0": "#8064a2", "E1": "#21658c", "E2": "#ba5528", "Observat": "#26302e"}


def rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        yield from csv.DictReader(stream)


def selections(experiment):
    folder = EXPERIMENTS[experiment]
    if experiment == "E2":
        saved = json.loads((folder / "seleccio.json").read_text())
        return " · ".join(saved["total"]), {i: " · ".join(pair) for i, pair in saved["productes"].items()}
    winner = json.loads((folder / "selection.json").read_text())["winner"]["name"]
    items = json.loads((folder / "productes/selection.json").read_text())["per_product"]
    return winner, items


def total_blocks(experiment):
    blocks = defaultdict(dict)
    for row in rows(EXPERIMENTS[experiment] / "validacio_blocs.csv"):
        if experiment == "E2":
            if row["nivell"] != "total":
                continue
            name = f"{row['variant']} · {row['model']}"
            day = row["inici"]
        else:
            name, day = row["model"], row["test_start"]
        blocks[name][day] = float(row["mae"])
    return blocks


def series(experiment, phase, products=False):
    """Sèries seleccionades, indexades per producte (o CA_2) i data ISO."""
    folder = EXPERIMENTS[experiment]
    result = defaultdict(dict)
    if experiment == "E2":
        scope = "productes" if products else "total"
        for r in rows(folder / f"{phase}_{scope}.csv"):
            real = float(r["observat"]) if phase == "test" else None
            result[r["serie"]][r["data"]] = (real, float(r["prediccio"]))
    else:
        winner, choices = selections(experiment)
        filename = "prediccions_test.csv" if phase == "test" else "previsio_28_dies.csv"
        for r in rows((folder / "productes" if products else folder) / filename):
            item = r["item_id"] if products else "CA_2"
            if r["model"] == (choices[item] if products else winner):
                real = float(r["actual"]) if phase == "test" else None
                result[item][r["date"]] = (real, float(r["prediction"]))
    return dict(result)


def scores(points):
    actual, predicted = np.array(list(points.values())).T
    error = predicted - actual
    return {"MAE": float(np.abs(error).mean()), "RMSE": float(np.sqrt(np.mean(error**2))),
            "Biaix": float(error.mean()),
            "WAPE (%)": float(100 * np.abs(error).sum() / actual.sum()) if actual.sum() else None}


def values(points, index):
    return {day: pair[index] for day, pair in points.items()}


def timeline(lines, ylabel, title=None, zero=False):
    fig = Figure(figsize=(9, 3.4), layout="constrained")
    ax = fig.subplots()
    for name, points in lines.items():
        dates = sorted(points)
        ax.plot([date.fromisoformat(day) for day in dates], [points[day] for day in dates],
                label=name, color=COLORS.get(name), marker=".", linewidth=1.6)
    if zero:
        ax.axhline(0, color="0.5", linewidth=0.8)
    ax.xaxis.set_major_formatter(DateFormatter("%d/%m"))
    ax.set_ylabel(ylabel)
    ax.set_title(title or "")
    ax.grid(axis="y", alpha=0.2)
    ax.legend(ncols=min(4, len(lines)), frameon=False)
    return fig


def product_test_summary(experiment):
    folder = EXPERIMENTS[experiment]
    if experiment == "E2":
        r = next(r for r in rows(folder / "metriques_test.csv") if r["nivell"] == "productes")
        return float(r["mae"]), float(r["mae_total"]), float(r["wape_pct"])
    r = next(r for r in rows(folder / "productes/comparacio_nivells.csv")
             if r["model"] == "seleccio_per_producte")
    return float(r["product_mae_mean"]), float(r["store_mae"]), float(r["product_wape_pct"])


def product_validation(experiment):
    folder = EXPERIMENTS[experiment]
    if experiment == "E2":
        return [{"Variant": r["variant"], "Model": r["model"], "MAE": float(r["mae_e2"])}
                for r in rows(folder / "comparacio_e1_e2.csv") if r["nivell"] == "productes"]
    return [{"Model": r["model"], "MAE": float(r["cv_mae_mean"])}
            for r in rows(folder / "productes/comparacio_models.csv")]


def product_panel(mo, item, choice, test, future):
    metrics = scores(test)
    return mo.vstack([
        mo.md(f"### {item}\n\nMètode seleccionat: **{choice}**."),
        mo.ui.table([metrics], selection=None),
        timeline({"Observat": values(test, 0), "Predit": values(test, 1)}, "Unitats/dia", "Test"),
        timeline({"Previsió": values(future, 1)}, "Unitats/dia", "Següents 28 dies"),
    ])


def selection_counts(choices):
    return [{"Selecció": name, "Productes": n} for name, n in Counter(choices.values()).most_common()]
