"""Boosting per producte amb ajust setmanal per departament."""

import csv
from functools import lru_cache

import numpy as np

from .. import HORIZON
from ..modeling import rolling_origins
from ..product_models import product_model
from ..reporting import write_csv
from .design import PRODUCT_DIRECT_VARIANTS, RECENT_VARIANT


def adjust_weekdays(predictions, history, departments):
    """Acosta la mediana prevista de cada dia de la setmana a la mediana observada."""
    adjusted = predictions.copy()
    recent = history[:, -HORIZON:]
    for department in np.unique(departments):
        items = departments == department
        observed = recent[items].sum(axis=0).reshape(4, 7)
        predicted = predictions[items].sum(axis=0).reshape(4, 7)
        typical = np.median(predicted, axis=0)
        ratio = np.divide(np.median(observed, axis=0), typical,
                          out=np.ones(7), where=typical > 0)
        # La mediana ajustada és la mitjana geomètrica de les dues medianes.
        adjusted[items] *= np.tile(np.sqrt(ratio), 4)
    return adjusted


WEEKLY_VARIANTS = ("esdeveniments", "tendencia", "preus", "conjunt", "tendencia_preus")
PRODUCT_VARIANTS = (*PRODUCT_DIRECT_VARIANTS, RECENT_VARIANT)


def round_product_weeks(predictions):
    """Arrodoneix els dies i conserva el volum setmanal arrodonit de cada producte."""
    weeks = predictions.reshape(-1, 7)
    whole = np.floor(weeks)
    extras = np.rint(weeks.sum(axis=1)) - whole.sum(axis=1)
    order = np.argsort(whole - weeks, axis=1, kind="stable")
    rows = np.arange(len(weeks))[:, None]
    whole[rows, order] += np.arange(7) < extras[:, None]
    return whole.reshape(predictions.shape)


def adjust_weekly_predictions(raw, history, departments, variant):
    adjusted = adjust_weekdays(raw, history, departments)
    return round_product_weeks(adjusted) if variant == RECENT_VARIANT else adjusted


def fit_weekly_model(design, cutoff, seed, variant):
    train, labels = design.product_sample(cutoff, seed, samples_per_product=96, recent=variant == RECENT_VARIANT)
    return product_model("boosting_global").fit(train.matrix(variant), labels)


@lru_cache(maxsize=len(set(WEEKLY_VARIANTS + PRODUCT_VARIANTS)))
def weekly_predictions(design, cutoff, seed, variant):
    model = fit_weekly_model(design, cutoff, seed, variant)
    future = design.product_future(cutoff, recent=variant == RECENT_VARIANT)
    raw = model.predict(future.matrix(variant)).reshape(-1, HORIZON)
    return adjust_weekly_predictions(raw, design.sales[:, :cutoff], design.product_base.departments, variant)


def run_weekday_boosting(design, data, out):
    origins = rolling_origins(data.validation_length, 12)
    daily, metrics = [], []
    departments = design.product_base.departments
    errors_by_item = {}
    for index, cutoff in enumerate([*origins, data.validation_length, len(design.total)]):
        phase = "validacio" if cutoff < data.validation_length else (
            "test" if cutoff == data.validation_length else "previsio")
        seed = 43 + index if phase == "validacio" else 42
        dates = [row["date"] for row in data.calendar[cutoff:cutoff + HORIZON]]
        future = design.product_future(cutoff).matrix("preus")
        candidates = {}
        for size in (32, 96):
            train, y = design.product_sample(cutoff, seed, samples_per_product=size)
            model = product_model("boosting_global").fit(train.matrix("preus"), y)
            candidates[f"boosting_{size}"] = model.predict(future).reshape(-1, HORIZON)
        adjusted = adjust_weekdays(candidates["boosting_96"], design.sales[:, :cutoff], departments)
        candidates["boosting_setmanal"] = adjusted
        totals = {name: values.sum(axis=0) for name, values in candidates.items()}
        for h, date in enumerate(dates):
            daily.append(dict(fase=phase, inici=dates[0], data=date,
                              observat=design.total[cutoff + h] if phase != "previsio" else "",
                              **{name: values[h] for name, values in totals.items()}))
        if phase == "previsio":
            with (out / "previsio_productes.csv").open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(["serie", "data", "prediccio"])
                for item, values in zip(design.items, adjusted, strict=True):
                    writer.writerows((item, date, value) for date, value in zip(dates, values, strict=True))
        else:
            actual = design.sales[:, cutoff:cutoff + HORIZON]
            for name, values in candidates.items():
                error = values - actual
                total_error = error.sum(axis=0)
                actual_total = actual.sum(axis=0)
                history_total = design.total[:cutoff]
                scale = np.mean(np.abs(history_total[7:] - history_total[:-7]))
                if phase == "validacio":
                    if name not in errors_by_item:
                        errors_by_item[name] = np.zeros(len(design.items))
                    errors_by_item[name] += np.abs(error).mean(axis=1) / len(origins)
                metrics.append(dict(fase=phase, inici=dates[0], model=name,
                                    mae_total=np.abs(total_error).mean(),
                                    rmse_total=np.sqrt(np.mean(total_error ** 2)),
                                    wape_pct_total=100 * np.abs(total_error).sum() / actual_total.sum(),
                                    mase7_total=np.abs(total_error).mean() / scale,
                                    biaix_total=total_error.mean(),
                                    mae_producte=np.abs(error).mean()))
    write_csv(out / "total_diari.csv", daily)
    write_csv(out / "metriques_blocs.csv", metrics)
    ranking = np.argsort(-errors_by_item["boosting_32"])
    write_csv(out / "mae_validacio_productes.csv", [
        dict(serie=design.items[i], departament=departments[i],
             **{name: errors[i] for name, errors in errors_by_item.items()})
        for i in ranking
    ])
