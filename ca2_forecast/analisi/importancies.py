"""Permutacions dins de cada producte al darrer bloc de validació."""

import numpy as np
from sklearn.inspection import permutation_importance
from threadpoolctl import threadpool_limits

from .. import HORIZON
from ..experiment_2.design import Design
from ..features import WARMUP, make_features
from ..modeling import CANDIDATES, build_model
from ..experiment_0.original_features import OriginalEncoder, OriginalProductFeatures
from ..product_models import LEARNED_MODELS, product_model, within_product_importance
from ..reporting import write_csv


EXTRA_NAMES = {
    "esdeveniments": ["dies_des_esdeveniment", "dies_fins_esdeveniment"],
    "tendencia": ["canvi_mitjana_28_dies"],
    "preus": ["ultim_preu", "preu_relatiu", "canvi_setmanal_pct", "preu_desconegut", "preu_previ_desconegut"],
}


def extra_names(variant):
    if variant == "conjunt":
        return [name for group in EXTRA_NAMES.values() for name in group]
    return EXTRA_NAMES[variant]


def product_matrices(experiment, data, data_dir, sales, items, cutoff):
    if experiment == 0:
        departments = [data.sales.item_departments[item] for item in items]
        builder = OriginalProductFeatures(sales, data.calendar, departments)
        raw, labels = builder.training_sample(cutoff, 32, 54)
        encoder = OriginalEncoder(products=True)
        train = encoder.fit_transform(raw, dtype=np.float32)
        future = encoder.transform(builder.forecast_matrix(cutoff), dtype=np.float32)
        yield "", train, labels, future, encoder.names
    else:
        design = Design(data, data_dir / "sell_prices.csv")
        train, labels = design.product_sample(cutoff, 54)
        future = design.product_future(cutoff)
        for variant in [*train.extras, "conjunt"]:
            names = design.product_base.names + extra_names(variant)
            yield variant, train.matrix(variant), labels, future.matrix(variant), names


def write_importance(experiment, data, data_dir, out, winner):
    out.mkdir(parents=True, exist_ok=True)
    cutoff = data.validation_length - HORIZON
    items = sorted(data.sales.items)
    sales = np.stack([data.sales.items[item] for item in items]).astype(np.float32)
    actual = sales[:, cutoff:cutoff + HORIZON]
    with threadpool_limits(limits=4):
        for variant, train, labels, future, names in product_matrices(experiment, data, data_dir, sales, items, cutoff):
            for name in LEARNED_MODELS:
                key = f"{variant} · {name}" if variant else name
                print(f"E{experiment} · permutacions {key}", flush=True)
                model = product_model(name).fit(train, labels)
                means, std = within_product_importance(model, future, actual, seed=42)
                base = np.abs(np.maximum(model.predict(future), 0).reshape(actual.shape) - actual).mean(axis=1)
                np.savez_compressed(out / f"{key}.npz", items=items, features=names, mean=means,
                                    std=std, base=base)
        # A E0 guanya una referència sense predictors ajustats.
        total_rows = []
        if experiment == 2 and winner[0] != "referencia":
            variant, name = winner
            design = Design(data, data_dir / "sell_prices.csv")
            train = design.total_rows(np.arange(WARMUP, cutoff), cutoff).matrix(variant)
            future = design.total_rows(np.arange(cutoff, cutoff + HORIZON), cutoff).matrix(variant)
            model = build_model(next(c for c in CANDIDATES if c.name == name))
            model.fit(train, design.total[WARMUP:cutoff])
            result = permutation_importance(model, future, design.total[cutoff:cutoff + HORIZON],
                                           scoring="neg_mean_absolute_error", n_repeats=10, random_state=42)
            _, names = make_features(design.total, data.calendar, [cutoff])
            added = extra_names(variant) if variant != "conjunt" else EXTRA_NAMES["esdeveniments"] + EXTRA_NAMES["tendencia"]
            total_rows = sorted([dict(variable=n, augment_mae=m, desviacio=s) for n, m, s in
                                 zip(names + added, result.importances_mean, result.importances_std, strict=True)],
                                key=lambda row: row["augment_mae"], reverse=True)
        write_csv(out / "total.csv", total_rows)
