"""Lectura de les sèries i importàncies que mostren els selectors de Marimo."""

import csv
from functools import lru_cache

import numpy as np


def table(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return [dict(row) for row in csv.DictReader(stream)]


def product_summary(folder):
    records = table(folder / "resum_productes.csv")
    for row in records:
        for key in row:
            if key.startswith(("mean_", "zero_", "cv_mae_", "test_mae_", "test_wape_")):
                value = float(row[key])
                row[key] = value if np.isfinite(value) else None
    return records


@lru_cache(maxsize=3)
def arrays(path):
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def product_detail(folder, summary, model, manifest):
    bundle = arrays(folder / "productes.npz")
    i = bundle["items"].searchsorted(summary["item_id"])
    selected = summary["selected_model"]
    candidates = [key[5:] for key in bundle if key.startswith("test:")]
    metrics = []
    for name in candidates:
        row = {"model": name}
        for key in ("mae", "rmse", "wape_pct", "mase7", "bias"):
            value = bundle[f"{key}:{name}"][i]
            row[key] = float(value) if np.isfinite(value) else None
        metrics.append(row)
    local = arrays(folder / "importancies" / f"{model}.npz")
    if local["items"][i] != summary["item_id"]:
        raise ValueError("L’ordre dels productes dels dos fitxers no coincideix.")
    base = local["base"][i]
    importance = [
        dict(feature=str(name), mae_increase=float(value), std=float(std),
             mae_increase_pct=float(100*value/base) if base else None)
        for name, value, std in zip(local["features"], local["mean"][i], local["std"][i], strict=True)
    ]
    return dict(summary=summary, test_dates=manifest["test_dates"], test_actual=bundle["actual"][i],
                test_predictions={m: bundle["test:"+m][i] for m in candidates},
                forecast_dates=manifest["forecast_dates"], forecast_predictions={selected: bundle["forecast"][i]},
                test_metrics=metrics, cv_metrics=[dict(model=m, mae=bundle["cv:"+m][i]) for m in candidates],
                importance={model: importance})
