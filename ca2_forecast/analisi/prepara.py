"""Prepara les taules i figures dels quaderns a partir de cada execució."""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .. import HORIZON
from ..data import load_dataset
from ..modeling import metrics, rolling_origins
from ..notebook_results import rows
from ..product_models import per_product_metrics
from ..reporting import create_figures, plt, write_csv
from .importancies import write_importance


def method(label):
    return label.removeprefix("referencia · ")


def read_arrays(path):
    with np.load(path, allow_pickle=False) as archive:
        return {name: archive[name] for name in archive.files}


def numeric_predictions(path):
    return [dict(r, actual=float(r["actual"]), prediction=float(r["prediction"]), horizon=int(r["horizon"]))
            for r in rows(path)]


def total_results(experiment, folder, data, winner):
    if experiment == 0:
        ranking = [{k: (v if k in ("model", "family") else float(v)) for k, v in r.items()}
                   for r in rows(folder / "comparacio_models.csv")]
        return (ranking, numeric_predictions(folder / "prediccions_validacio.csv"),
                numeric_predictions(folder / "prediccions_test.csv"),
                list(rows(folder / "previsio_28_dies.csv")))

    analysis = folder / "analisi"
    cv, ranking, test = [], [], []
    sales = data.sales.totals
    origins = rolling_origins(data.validation_length, 12)
    for label, matrix in read_arrays(analysis / "validacio_total.npz").items():
        name = method(label)
        folds = []
        for cutoff, prediction in zip(origins, matrix, strict=True):
            actual = sales[cutoff:cutoff + HORIZON]
            folds.append(metrics(actual, prediction, sales[:cutoff]))
            if name == winner:
                cv.extend(dict(model=name, horizon=h+1, actual=y, prediction=p)
                          for h, (y, p) in enumerate(zip(actual, prediction)))
        ranking.append({"model": name, **{k + "_mean": np.mean([f[k] for f in folds]) for k in folds[0]},
                        "mae_std": np.std([f["mae"] for f in folds], ddof=1)})
    ranking.sort(key=lambda r: r["mae_mean"])
    # Al test mostrem les dues referències, el millor Ridge i Random Forest i tots els boostings setmanals.
    best = {"setmana_anterior", "mitjana_4_setmanes"}
    for family in ("ridge_", "random_forest_"):
        best.add(next(r["model"] for r in ranking if r["model"].split(" · ")[-1].startswith(family)))
    best.update(r["model"] for r in ranking if r["model"].endswith(" · boosting_setmanal"))
    for label, matrix in read_arrays(analysis / "test_total.npz").items():
        name = method(label)
        if name in best:
            for h, prediction in enumerate(matrix[0]):
                c = data.validation_length + h
                test.append(dict(model=name, date=data.calendar[c]["date"], prediction=prediction,
                                 actual=sales[c], horizon=h+1))
    future = [dict(date=r["data"], model=winner, horizon=h+1, prediction=float(r["prediccio"]))
              for h, r in enumerate(rows(folder / "previsio_total.csv"))]
    return ranking, cv, test, future


def product_arrays(experiment, folder, items):
    index = {item: i for i, item in enumerate(items)}
    if experiment == 0:
        path = folder / "productes"
        cv, test = {}, {}
        for r in rows(path / "validacio_blocs.csv"):
            name = r["model"]
            if name not in cv:
                cv[name] = np.zeros(len(items))
            cv[name][index[r["item_id"]]] += float(r["mae"]) / 12
        for r in rows(path / "prediccions_test.csv"):
            name = r["model"]
            if name not in test:
                test[name] = np.full((len(items), HORIZON), np.nan)
            test[name][index[r["item_id"]], int(r["horizon"])-1] = float(r["prediction"])
        return cv, test
    path = folder / "analisi"
    cv = read_arrays(path / "mae_validacio_productes.npz")
    np.testing.assert_array_equal(cv.pop("items"), items)
    return ({method(k): v for k, v in cv.items()},
            {method(k): v for k, v in read_arrays(path / "test_productes.npz").items()})


def daily_sell_prices_eur(data_dir, items, weeks):
    week_index = {week: i for i, week in enumerate(dict.fromkeys(weeks))}
    item_index = {item: i for i, item in enumerate(items)}
    prices = np.full((len(items), len(week_index)), np.nan)
    for row in rows(data_dir / "sell_prices.csv"):
        if row["store_id"] == "CA_2" and row["wm_yr_wk"] in week_index:
            prices[item_index[row["item_id"]], week_index[row["wm_yr_wk"]]] = float(row["sell_price"])
    # BCE, 20/05/2016: 1 EUR = 1,1219 USD.
    return prices[:, [week_index[week] for week in weeks]] / 1.1219


def write_revenue_errors(out, actual, euros, phase):
    """Valora els errors del total diari al preu ponderat de les vendes del període."""
    priced = np.isfinite(euros)
    covered = int(priced.sum())
    if not covered or np.any((actual > 0) & ~priced):
        raise ValueError("Falten preus per valorar vendes observades.")
    total_units = actual.sum(axis=0)
    if total_units.sum() == 0:
        raise ValueError("No hi ha unitats venudes per ponderar el preu.")
    weighted_price = np.nansum(actual * euros) / total_units.sum()
    scores = {}
    for model, blocks in read_arrays(out / f"{phase}_total.npz").items():
        if blocks.shape != (actual.shape[1] // HORIZON, HORIZON) or not np.isfinite(blocks).all():
            raise ValueError(f"Predicció total incompleta: {model}")
        scores[method(model)] = float(np.abs(blocks.ravel() - total_units).mean() * weighted_price)
    baseline = scores["setmana_anterior"]
    filename = "error_ingressos.csv" if phase == "test" else "error_ingressos_validacio.csv"
    write_csv(out / filename, [
        dict(model=model, mae_eur_day=score, improvement_eur_day=baseline-score,
             improvement_pct=100*(1-score/baseline) if baseline else None,
             weighted_price_eur=weighted_price, priced_item_days=covered, total_item_days=actual.size)
        for model, score in sorted(scores.items(), key=lambda entry: entry[1])
    ])


def write_product_revenue_errors(out, items, selected, actual, prediction, baseline, euros):
    """Valora l'error absolut de cada producte amb el seu preu del dia."""
    priced_days = np.isfinite(euros).sum(axis=1)
    baseline_error = np.nansum(np.abs(baseline - actual) * euros, axis=1)
    selected_error = np.nansum(np.abs(prediction - actual) * euros, axis=1)
    scores = []
    for i, item in enumerate(items):
        covered = int(priced_days[i])
        scores.append(dict(
            producte=item, model=selected[item], dies_amb_preu=covered, dies_test=actual.shape[1],
            error_setmana_anterior_eur=baseline_error[i] if covered else None,
            error_model_eur=selected_error[i] if covered else None,
            reduccio_eur=baseline_error[i] - selected_error[i] if covered else None,
        ))
    write_csv(out / "error_ingressos_productes.csv", scores)


def product_report(experiment, folder, data, selected, total_scores, out, data_dir):
    items = sorted(selected)
    index = {item: i for i, item in enumerate(items)}
    sales = np.stack([data.sales.items[item] for item in items])
    n = data.validation_length
    history, actual = sales[:, :n], sales[:, n:]
    cv, test = product_arrays(experiment, folder, items)
    picked = np.stack([test[selected[item]][i] for i, item in enumerate(items)])
    future = np.full(actual.shape, np.nan)
    if experiment == 0:
        for r in rows(folder / "productes/previsio_28_dies.csv"):
            future[index[r["item_id"]], int(r["horizon"])-1] = float(r["prediction"])
    else:
        days = {r["date"]: h for h, r in enumerate(data.calendar[n+HORIZON:n+2*HORIZON])}
        for r in rows(folder / "previsio_productes.csv"):
            future[index[r["serie"]], days[r["data"]]] = float(r["prediccio"])
    if not np.isfinite(future).all() or not all(np.isfinite(x).all() for x in test.values()):
        raise ValueError("Falten prediccions per producte")

    bundle = dict(items=items, actual=actual, forecast=future)
    levels = []
    for name, predictions in {**test, "seleccio_per_producte": picked}.items():
        m = per_product_metrics(actual, predictions, history)
        error = predictions - actual
        levels.append(dict(model=name, product_mae_mean=m["mae"].mean(),
                           product_wape_pct=100*np.abs(error).sum()/actual.sum(),
                           store_mae=np.abs(error.sum(axis=0)).mean(),
                           store_wape_pct=100*np.abs(error.sum(axis=0)).sum()/actual.sum()))
        if name in test:
            bundle["test:" + name] = predictions
            for key, array in m.items():
                bundle[key + ":" + name] = array
            bundle["cv:" + name] = cv[name]
    for r in total_scores:
        weekly = r["model"].endswith(" · boosting_setmanal")
        if weekly and r["model"] in test:
            continue  # La fila del model per productes ja inclou el seu total.
        prefix = "total_suma:" if weekly else "total_directe:"
        levels.append(dict(model=prefix + r["model"], product_mae_mean=None,
                           product_wape_pct=None, store_mae=r["mae"], store_wape_pct=r["wape_pct"]))
    np.savez_compressed(out / "productes.npz", **bundle)
    write_csv(out / "nivells.csv", levels)
    means, zeros = history.mean(axis=1), (history == 0).mean(axis=1)
    summary = []
    for i, item in enumerate(items):
        name = selected[item]
        summary.append(dict(item_id=item, category=data.sales.item_categories[item],
                            department=data.sales.item_departments[item], selected_model=name,
                            mean_units_development=means[i], zero_fraction_development=zeros[i],
                            cv_mae_selected=cv[name][i], test_mae_selected=bundle["mae:"+name][i],
                            test_wape_pct_selected=bundle["wape_pct:"+name][i],
                            **{"cv_mae_"+key: v[i] for key, v in cv.items()}))
    write_csv(out / "resum_productes.csv", summary)
    if experiment == 2:
        weeks = [r["wm_yr_wk"] for r in data.calendar[n:n + HORIZON]]
        euros = daily_sell_prices_eur(data_dir, items, weeks)
        write_revenue_errors(out, actual, euros, "test")
        write_product_revenue_errors(out, items, selected, actual, picked, test["setmana_anterior"], euros)
        first = rolling_origins(n, 12)[0]
        weeks_cv = [r["wm_yr_wk"] for r in data.calendar[first:n]]
        write_revenue_errors(out, sales[:, first:n], daily_sell_prices_eur(data_dir, items, weeks_cv), "validacio")
        plot_product_selection(summary, out)
        return
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    names, counts = np.unique(list(selected.values()), return_counts=True)
    axes[0].barh(names, counts, color="#26837d")
    axes[0].set(title="Selecció en validació", xlabel="Nombre de productes")
    axes[1].scatter(means, np.abs(picked-actual).mean(axis=1), s=8, alpha=0.35, color="#26837d")
    axes[1].set(xscale="symlog", yscale="symlog", title="Error del mètode seleccionat",
                xlabel="Mitjana en desenvolupament (unitats/dia)", ylabel="MAE al test (unitats/dia)")
    fig.savefig(out / "figures/comparacio_productes.png", dpi=140)
    plt.close(fig)


def plot_product_selection(summary, out):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    families = {
        "ridge_global": "Ridge",
        "boosting_setmanal": "Boosting setmanal",
        "random_forest_global": "Random Forest",
        "mitjana_4_setmanes": "Mitjana de 4 setmanes",
        "setmana_anterior": "Setmana anterior",
    }
    names, counts = np.unique(
        [families[r["selected_model"].split(" · ")[-1]] for r in summary], return_counts=True
    )
    order = np.argsort(counts)
    bars = axes[0].barh(names[order], counts[order], color="#26837d")
    axes[0].bar_label(bars, labels=[f"{n:,}".replace(",", ".") for n in counts[order]], padding=4)
    axes[0].margins(x=0.16)
    axes[0].set(title="Model triat per producte en validació", xlabel="Nombre de productes")
    axes[1].scatter([float(r["mean_units_development"]) for r in summary],
                    [float(r["test_mae_selected"]) for r in summary], s=8, alpha=0.35, color="#26837d")
    axes[1].set(xscale="symlog", yscale="symlog", title="Error del mètode seleccionat",
                xlabel="Mitjana en desenvolupament (unitats/dia)", ylabel="MAE al test (unitats/dia)")
    fig.savefig(out / "figures/comparacio_productes.png", dpi=140)
    plt.close(fig)


def add_feature_summary(out):
    """Afegeix la variable principal del millor model supervisat de cada producte."""
    summary = list(rows(out / "resum_productes.csv"))
    best = [None] * len(summary)
    lowest = np.full(len(summary), np.inf)
    for path in sorted((out / "importancies").glob("*.npz")):
        name = path.stem
        column = "cv_mae_" + name
        if column not in summary[0]:
            continue
        scores = np.array([float(r[column]) for r in summary])
        take = scores < lowest
        with np.load(path, allow_pickle=False) as local:
            np.testing.assert_array_equal(local["items"], [r["item_id"] for r in summary])
            features = local["features"][local["mean"].argmax(axis=1)]
        for i in np.flatnonzero(take):
            best[i] = (name, str(features[i]))
        lowest[take] = scores[take]
    for i, row in enumerate(summary):
        row["best_learned_model"], row["top_feature_learned"] = best[i]
    write_csv(out / "resum_productes.csv", summary)


def prepare(experiment, folder, data_dir, *, permutations=True):
    data = load_dataset(data_dir)
    out = folder / "analisi"
    out.mkdir(exist_ok=True)
    if experiment == 0:
        winner = json.loads((folder / "selection.json").read_text())["winner"]["name"]
        selected = json.loads((folder / "productes/selection.json").read_text())["per_product"]
        pair = None
    else:
        saved = json.loads((folder / "seleccio.json").read_text())
        pair = saved["total"]
        winner = method(" · ".join(pair))
        selected = {i: method(" · ".join(k)) for i, k in saved["productes"].items()}
    ranking, cv, test, forecast = total_results(experiment, folder, data, winner)
    grouped = defaultdict(list)
    for r in test:
        grouped[r["model"]].append(r["prediction"])
    n = data.validation_length
    total_scores = [{"model": name, **metrics(data.sales.totals[n:], np.array(predictions), data.sales.totals[:n])}
                    for name, predictions in grouped.items()]
    create_figures(data, ranking, cv, test, forecast, winner, out)
    if experiment == 2:
        first = n - len(cv)
        write_csv(out / "validacio_diaria.csv", [
            dict(date=data.calendar[first + i]["date"], **r) for i, r in enumerate(cv)
        ])
    write_csv(out / "validacio.csv", ranking)
    write_csv(out / "test.csv", test)
    write_csv(out / "metriques.csv", total_scores)
    write_csv(out / "previsio.csv", forecast)
    product_report(experiment, folder, data, selected, total_scores, out, data_dir)
    if permutations:
        options = {}
        if experiment == 2:
            with np.load(out / "test_productes.npz") as test_products:
                candidates = [key.split(" · ", 1) for key in test_products.files]
            options["product_variants"] = tuple(dict.fromkeys(
                variant for variant, name in candidates if name in ("ridge_global", "random_forest_global")
            ))
            options["weekly_variants"] = tuple(variant for variant, name in candidates if name == "boosting_setmanal")
        write_importance(experiment, data, data_dir, out / "importancies", pair, **options)
    add_feature_summary(out)
    dates = [r["date"] for r in data.calendar]
    manifest = dict(quality=data.quality, folds=12, winner=winner, test_dates=dates[n:n+HORIZON],
                    forecast_dates=dates[n+HORIZON:n+2*HORIZON], importance_dates=[dates[n-HORIZON], dates[n-1]])
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))


def reproduce(experiment, root):
    """Executa el mateix pipeline en una carpeta nova i obre aquella execució."""
    import subprocess
    import sys
    from tempfile import mkdtemp

    repeats = root / "outputs" / f"experiment_{experiment}" / "repeticions"
    repeats.mkdir(parents=True, exist_ok=True)
    folder = Path(mkdtemp(prefix="execucio_", dir=repeats)) / "resultats"
    subprocess.run([sys.executable, str(root / "scripts" / f"experiment_{experiment}.py"), "--output-dir", str(folder)], check=True)
    prepare(experiment, folder, root / "dades" / "m5-forecasting-accuracy")
    return folder
