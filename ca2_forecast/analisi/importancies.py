"""Permutacions dins de cada producte al darrer bloc de validació."""

import numpy as np
from sklearn.inspection import permutation_importance
from threadpoolctl import threadpool_limits

from .. import HORIZON
from ..experiment_2.design import RECENT_NAMES, RECENT_VARIANT, Design, feature_groups
from ..experiment_2.boosting_setmanal import adjust_weekly_predictions, fit_weekly_model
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
    if variant == RECENT_VARIANT:
        return EXTRA_NAMES["tendencia"] + RECENT_NAMES
    return [name for group in feature_groups(variant, EXTRA_NAMES) for name in EXTRA_NAMES[group]]


def product_matrices(experiment, data, data_dir, sales, items, cutoff, variants):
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
        for variant in variants:
            names = design.product_base.names + extra_names(variant)
            yield variant, train.matrix(variant), labels, future.matrix(variant), names


def weekly_importance(design, cutoff, out, variant, *, save_products=True):
    """Permuta els predictors i torna a aplicar l'ajust abans de puntuar productes i botiga."""
    model = fit_weekly_model(design, cutoff, 54, variant)
    x = design.product_future(cutoff, recent=variant == RECENT_VARIANT).matrix(variant)
    actual = design.sales[:, cutoff:cutoff + HORIZON]
    history = design.sales[:, :cutoff]
    names = design.product_base.names + extra_names(variant)

    def errors(matrix):
        raw = model.predict(matrix).reshape(actual.shape)
        return adjust_weekly_predictions(raw, history, design.product_base.departments, variant) - actual

    original = errors(x)
    base = np.abs(original).mean(axis=1)
    store_base = np.abs(original.sum(axis=0)).mean()
    means = np.zeros((len(base), len(names)))
    std = np.zeros_like(means)
    store = []
    rng = np.random.default_rng(42)
    changed = x.copy()
    for j, name in enumerate(names):
        values = x[:, j].reshape(actual.shape)
        effects = []
        store_effects = []
        if np.any(values != values[:, :1]):
            for _ in range(3):
                order = rng.random(actual.shape).argsort(axis=1)
                changed[:, j] = np.take_along_axis(values, order, axis=1).ravel()
                error = errors(changed)
                effects.append(np.abs(error).mean(axis=1) - base)
                store_effects.append(np.abs(error.sum(axis=0)).mean() - store_base)
            changed[:, j] = x[:, j]
            means[:, j], std[:, j] = np.mean(effects, axis=0), np.std(effects, axis=0)
        store.append(dict(variable=name, augment_mae=np.mean(store_effects or [0]),
                          desviacio=np.std(store_effects or [0])))
    if save_products:
        np.savez_compressed(out / f"{variant} · boosting_setmanal.npz", items=design.items,
                            features=names, mean=means, std=std, base=base)
    return sorted(store, key=lambda row: row["augment_mae"], reverse=True)


def write_importance(experiment, data, data_dir, out, winner, *, product_variants=(), weekly_variants=()):
    out.mkdir(parents=True, exist_ok=True)
    cutoff = data.validation_length - HORIZON
    items = sorted(data.sales.items)
    sales = np.stack([data.sales.items[item] for item in items]).astype(np.float32)
    actual = sales[:, cutoff:cutoff + HORIZON]
    with threadpool_limits(limits=4):
        for variant, train, labels, future, names in product_matrices(
            experiment, data, data_dir, sales, items, cutoff, product_variants,
        ):
            for name in LEARNED_MODELS:
                if experiment == 2 and name == "boosting_global":
                    continue
                key = f"{variant} · {name}" if variant else name
                print(f"E{experiment} · permutacions {key}", flush=True)
                model = product_model(name).fit(train, labels)
                means, std = within_product_importance(model, future, actual, seed=42)
                base = np.abs(np.maximum(model.predict(future), 0).reshape(actual.shape) - actual).mean(axis=1)
                np.savez_compressed(out / f"{key}.npz", items=items, features=names, mean=means,
                                    std=std, base=base)
        # A E0 guanya una referència sense predictors ajustats.
        total_rows = []
        if experiment == 2:
            design = Design(data, data_dir / "sell_prices.csv")
            variants = dict.fromkeys(weekly_variants)
            if winner[1] == "boosting_setmanal":
                variants[winner[0]] = None
            for variant in variants:
                weekly_rows = weekly_importance(design, cutoff, out, variant, save_products=variant in weekly_variants)
                if tuple(winner) == (variant, "boosting_setmanal"):
                    total_rows = weekly_rows
        if experiment == 2 and winner[0] != "referencia" and winner[1] != "boosting_setmanal":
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
