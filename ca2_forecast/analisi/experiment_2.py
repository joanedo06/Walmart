"""Resultats, selectors i figures compartits pels quaderns de l’experiment 2."""

import json

import marimo as mo
import numpy as np

from ca2_forecast.analisi.lectura import product_detail, table
from ca2_forecast.reporting import plt


def show_model(name):
    variant = name.removeprefix("total_directe:").removeprefix("total_suma:").split(" · ", 1)[0]
    return variant not in {"esdeveniments", "conjunt"}


def model_label(name):
    return name if show_model(name) else "Variant no mostrada"


def show_feature(name):
    return not name.startswith("event_") and name not in {
        "has_event", "dies_des_esdeveniment", "dies_fins_esdeveniment",
        "christmas", "thanksgiving", "easter", "super_bowl",
    }


def read_results(output_dir):
    manifest = json.loads((output_dir / "manifest.json").read_text())
    cv_scores = [row for row in table(output_dir / "validacio.csv") if show_model(row["model"])]
    test_scores = [row for row in table(output_dir / "metriques.csv") if show_model(row["model"])]
    test_rows = table(output_dir / "test.csv")
    forecast_rows = table(output_dir / "previsio.csv")
    importance_rows = [row for row in table(output_dir / "importancies/total.csv") if show_feature(row["variable"])]
    return manifest, cv_scores, test_scores, test_rows, forecast_rows, importance_rows


def product_selectors(products_summary):
    options = [row["item_id"] for row in products_summary]
    default_item = "FOODS_3_714" if "FOODS_3_714" in options else options[0]
    default_comparison = "FOODS_3_723" if "FOODS_3_723" in options else options[0]
    product = mo.ui.dropdown(options=options, value=default_item, searchable=True, full_width=True,
                             label="Primer producte")
    comparison = mo.ui.dropdown(options=options, value=default_comparison, searchable=True,
                                full_width=True, label="Segon producte")
    return product, comparison


def diagnostic_selectors(summary):
    candidates = [key.removeprefix("cv_mae_") for key in summary
                  if key.startswith("cv_mae_") and " · " in key and show_model(key.removeprefix("cv_mae_"))]
    default = summary["selected_model"]
    if default not in candidates:
        default = min(candidates, key=lambda model: summary[f"cv_mae_{model}"])
    model = mo.ui.dropdown(options=candidates, value=default, label="Model supervisat per inspeccionar")
    relative = mo.ui.checkbox(value=False, label="Mostrar importància relativa (% del MAE original)")
    return model, relative


def product_importance_details(output_dir, item_ids, model, summaries_by_item, manifest):
    details = []
    for item in dict.fromkeys(item_ids):
        detail = product_detail(output_dir, summaries_by_item[item], model, manifest)
        detail["importance"][model] = [row for row in detail["importance"][model] if show_feature(row["feature"])]
        details.append(detail)
    return details


def figura_importancia_total(importance_rows):
    labels = {
        "same_weekday_mean_4_shift28": "Mitjana dels retards de 28, 35, 42 i 49 dies",
        "mean_28_shift28": "Mitjana mòbil de 28 dies (retard de 28 dies)",
        "mean_56_shift28": "Mitjana mòbil de 56 dies (retard de 28 dies)",
        "lag_28": "Vendes de fa 28 dies",
        "lag_56": "Vendes de fa 56 dies",
        "lag_364": "Vendes de fa 364 dies",
        "lag_371": "Vendes de fa 371 dies",
        "zero_fraction_56_shift28": "Proporció de dies sense venda (56 dies)",
        "std_56_shift28": "Desviació de les vendes (56 dies)",
        "canvi_mitjana_28_dies": "Canvi de la mitjana de vendes entre blocs de 28 dies",
        "ultim_preu": "Darrer preu conegut",
        "preu_relatiu": "Darrer preu respecte de la mediana històrica",
        "canvi_setmanal_pct": "Canvi setmanal del preu (%)",
        "preu_desconegut": "Indicador de preu desconegut",
        "preu_previ_desconegut": "Indicador de preu anterior desconegut",
    }
    ranked = sorted(
        (row for row in importance_rows if not row["variable"].startswith("weekday_")),
        key=lambda row: float(row["augment_mae"]),
        reverse=True,
    )
    rows = [
        {"Variable": labels.get(row["variable"], row["variable"]),
         "Augment del MAE (unitats/dia)": round(float(row["augment_mae"]), 2),
         "Desviació entre permutacions": round(float(row["desviacio"]), 2)}
        for row in ranked
    ]
    top = ranked[:7]
    effects = [float(row["augment_mae"]) for row in top]
    deviations = [float(row["desviacio"]) for row in top]
    fig, ax = plt.subplots(figsize=(8, 2.8), layout="constrained")
    bars = ax.barh([row["Variable"] for row in rows[:len(top)]], effects, xerr=deviations, capsize=3, color="#26837d")
    ax.bar_label(bars, labels=[f"{effect:.2f}".replace(".", ",") for effect in effects], padding=4)
    ax.margins(x=0.16)
    ax.invert_yaxis()
    ax.set_xlabel("Augment del MAE del total (unitats/dia)")
    return fig, rows


def figura_reduccio_total(scores, dies):
    changes = [dies * float(row["improvement_eur_day"]) for row in scores]
    fig, ax = plt.subplots(figsize=(10, 6), layout="constrained")
    ax.barh([row["model"] for row in scores], changes,
            color=["#26837d" if value >= 0 else "#bd593c" for value in changes])
    ax.axvline(0, color="#333333", linewidth=1)
    ax.invert_yaxis()
    ax.set_xlabel(f"Reducció de l’error acumulat en {dies} dies respecte de repetir la setmana anterior (€)")
    return fig


def rank_product_gains(scores):
    return sorted((row for row in scores if row["reduccio_eur"]),
                  key=lambda row: float(row["reduccio_eur"]), reverse=True)


def figura_canvis_per_producte(ranked, dies):
    changes = np.array([float(row["reduccio_eur"]) for row in ranked])
    end = max(10, float(np.abs(changes).max()))
    bins = np.linspace(0, end, 26)
    fig, axes = plt.subplots(2, 1, figsize=(9, 8), layout="constrained")
    axes[0].hist(changes[changes < 0], bins=-bins[::-1], color="#b6533c", label="Augment de l’error")
    axes[0].hist(changes[changes > 0], bins=bins, color="#26837d", label="Reducció de l’error")
    axes[0].axvline(0, color="#333333", linewidth=1)
    axes[0].set(title="Distribució de l’error evitat o afegit per producte",
                xlabel=f"Reducció acumulada de l’error en {dies} dies (€)",
                ylabel="Nombre de productes (escala logarítmica)", yscale="log")
    axes[0].yaxis.set_major_formatter(lambda value, _: f"{value:,.0f}".replace(",", "."))
    axes[0].legend()

    top = [row for row in ranked[:6] if float(row["reduccio_eur"]) > 0]
    bottom = [row for row in ranked[-6:] if float(row["reduccio_eur"]) < 0]
    extremes = top + bottom
    values = [float(row["reduccio_eur"]) for row in extremes]
    bars = axes[1].barh([row["producte"] for row in extremes], values,
                        color=["#26837d" if value > 0 else "#b6533c" for value in values])
    axes[1].bar_label(bars, labels=[f"{value:+.0f} €" for value in values], padding=4)
    axes[1].axvline(0, color="#333333", linewidth=1)
    axes[1].invert_yaxis()
    axes[1].margins(x=0.16)
    axes[1].set(title="Productes amb més canvi en euros", xlabel="Reducció de l’error (€)")
    return fig, changes
