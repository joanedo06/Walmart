"""Experiment separat de calendari original: python -m ca2_forecast.experiment_0."""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass
from hashlib import sha256
import importlib.metadata
import json
from pathlib import Path
import time

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from .. import HORIZON
from ..data import load_dataset
from ..features import WARMUP
from ..modeling import CANDIDATES, baseline_predict, build_model, metrics, rolling_origins
from .original_features import (
    CALENDAR_COLUMNS, CATEGORICAL_COLUMNS, NUMERIC_COLUMNS,
    OriginalEncoder, OriginalProductFeatures, calendar_rows,
)
from ..product_models import LEARNED_MODELS, PRODUCT_MODELS, per_product_metrics, product_baselines, product_model
from ..reporting import write_csv

ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Experiment0Config:
    experiment: int
    folds: int
    horizon: int
    warmup: int
    samples_per_product: int
    seed: int
    calendar_columns: tuple[str, ...]
    categorical_columns: tuple[str, ...]
    numeric_columns: tuple[str, ...]
    product_extra_columns: tuple[str, ...]
    model_parameters: str
    selection_metric: str
    reference_output_dir: str
    output_dir: str

    @classmethod
    def load(cls, path: Path):
        values = json.loads(path.read_text())
        for name in ("calendar_columns", "categorical_columns", "numeric_columns", "product_extra_columns"):
            values[name] = tuple(values[name])
        config = cls(**values)
        if (config.experiment, config.folds, config.horizon, config.warmup, config.seed) != (0, 12, HORIZON, WARMUP, 42):
            raise ValueError("E0 ha de conservar els 12 blocs, horitzó, warmup i llavor d'E1")
        if (config.calendar_columns != CALENDAR_COLUMNS or config.categorical_columns != CATEGORICAL_COLUMNS
                or config.numeric_columns != NUMERIC_COLUMNS or config.product_extra_columns != ("dept_id",)):
            raise ValueError("E0 només admet les columnes originals declarades, sense preus")
        if config.model_parameters != "reuse_experiment_1_factories" or config.selection_metric != "mean_validation_mae":
            raise ValueError("Cal conservar les factories i el criteri de selecció d'E1")
        return config


def fingerprint(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_csv(path):
    with Path(path).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def prepare_output(output: Path, reference: Path):
    """Rebutja qualsevol destinació que pugui sobreescriure una execució."""
    output, reference = output.resolve(), reference.resolve()
    if output == reference or reference.is_relative_to(output):
        raise ValueError("La destinació no pot ser la carpeta d'E1 ni un ancestre seu")
    if output.is_relative_to(reference):
        legacy_run = reference.name == "outputs" and output.relative_to(reference).parts[0].startswith("experiment_0")
        if not legacy_run:
            raise ValueError("La destinació no pot estar dins dels resultats d’E1")
    output.mkdir(parents=True, exist_ok=False)


def verify_preservation(before):
    changed = [str(path) for path, expected in before.items() if not path.is_file() or fingerprint(path) != expected]
    if changed:
        raise RuntimeError(f"Han canviat fitxers protegits d'E1: {changed}")


def model_parameters(model):
    if hasattr(model, "named_steps"):
        return {name: step.get_params(deep=False) for name, step in model.named_steps.items()}
    return model.get_params(deep=False)


def check_reference(data, data_dir, reference, config):
    aggregate = json.loads((reference / "manifest.json").read_text())
    products = json.loads((reference / "productes/manifest.json").read_text())
    if aggregate["folds"] != config.folds or products["folds"] != config.folds:
        raise ValueError("Els resultats d'E1 no tenen els mateixos 12 blocs")
    if (aggregate["seed"] != config.seed or products["seed"] != config.seed
            or products["samples_per_product_per_fold"] != config.samples_per_product
            or aggregate["supervised_warmup"] != config.warmup):
        raise ValueError("Les files o les llavors configurades no coincideixen amb E1")
    if aggregate["selection"]["candidates"] != [asdict(candidate) for candidate in CANDIDATES]:
        raise ValueError("Els candidats del total han canviat respecte dels resultats d'E1")
    for name, expected in aggregate["input_sha256"].items():
        if fingerprint(data_dir / name) != expected:
            raise ValueError(f"Les dades {name} no coincideixen amb l'execució d'E1")
    for name in ("data.py", "features.py", "modeling.py", "product_features.py", "product_models.py"):
        if fingerprint(Path(__file__).resolve().parents[1] / name) != products["source_sha256"][name]:
            raise ValueError(f"{name} ha canviat respecte dels resultats d'E1")
    for name in LEARNED_MODELS:
        parameters = product_model(name).get_params(deep=False)
        if name == "ridge_global":
            parameters = {"alpha": product_model(name).named_steps["ridge"].alpha, "standardized": True}
        if parameters != products["model_parameters"][name]:
            raise ValueError(f"Els paràmetres de {name} no coincideixen amb E1")
    if data.quality != aggregate["quality"] or data.quality != products["quality"]:
        raise ValueError("El subconjunt de dades no coincideix amb E1")
    return aggregate, products


def original_fit_predict(candidate, history, calendar):
    cutoff = len(history)
    if candidate.family == "baseline":
        return baseline_predict(candidate.name, history), None, None
    encoder = OriginalEncoder()
    x_train = encoder.fit_transform(calendar_rows(calendar, range(WARMUP, cutoff)))
    x_future = encoder.transform(calendar_rows(calendar, range(cutoff, cutoff + HORIZON)))
    model = build_model(candidate)
    model.fit(x_train, history[WARMUP:])
    return np.maximum(model.predict(x_future), 0), model, encoder


def prediction_rows(calendar, cutoff, actual, predicted, name, fold):
    return [{"fold": fold, "model": name, "origin_date": calendar[cutoff - 1]["date"],
             "date": calendar[cutoff + h]["date"], "horizon": h + 1,
             "actual": int(actual[h]), "prediction": float(predicted[h])} for h in range(HORIZON)]


def summarize_aggregate(fold_metrics):
    summary = []
    for candidate in CANDIDATES:
        rows = [row for row in fold_metrics if row["model"] == candidate.name]
        record = {"model": candidate.name, "family": candidate.family}
        for metric in ("mae", "rmse", "wape_pct", "mase7", "bias"):
            record[f"{metric}_mean"] = float(np.mean([row[metric] for row in rows]))
        record["mae_std"] = float(np.std([row["mae"] for row in rows], ddof=1))
        summary.append(record)
    return sorted(summary, key=lambda row: row["mae_mean"])


def finite_records(items, name, values, **extra):
    return [{"item_id": item, "model": name, **extra,
             **{key: float(array[i]) if np.isfinite(array[i]) else None for key, array in values.items()}}
            for i, item in enumerate(items)]


def reference_scores(reference, origins, calendar, items):
    """Comprova tots els orígens i productes, no només les mitjanes publicades."""
    aggregate = np.full((len(origins), len(CANDIDATES)), np.nan)
    products = np.full((len(origins), len(items), len(PRODUCT_MODELS)), np.nan)
    item_index = {item: i for i, item in enumerate(items)}
    aggregate_index = {candidate.name: i for i, candidate in enumerate(CANDIDATES)}
    product_index = {name: i for i, name in enumerate(PRODUCT_MODELS)}
    for path, cube, model_index in [
        (reference / "validacio_blocs.csv", aggregate, aggregate_index),
        (reference / "productes/validacio_blocs.csv", products, product_index),
    ]:
        with path.open(newline="", encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                fold = int(row["fold"]) - 1
                cutoff = origins[fold]
                expected = (calendar[cutoff - 1]["date"], calendar[cutoff]["date"], calendar[cutoff + HORIZON - 1]["date"])
                if tuple(row[key] for key in ("train_end", "test_start", "test_end")) != expected:
                    raise ValueError(f"Blocs diferents a {path}")
                key = ((fold, item_index[row["item_id"]], model_index[row["model"]])
                       if cube.ndim == 3 else (fold, model_index[row["model"]]))
                if np.isfinite(cube[key]):
                    raise ValueError(f"Files duplicades a {path}")
                cube[key] = float(row["mae"])
        if not np.isfinite(cube).all():
            raise ValueError(f"Resultats incomplets a {path}")
    return aggregate, products


def run(config_path: Path, data_dir: Path, output_dir: Path | None = None):
    started = time.monotonic()
    config = Experiment0Config.load(config_path)
    reference = (ROOT / config.reference_output_dir).resolve()
    # Les configuracions guardades abans de separar les tres carpetes apunten a outputs/.
    if config.reference_output_dir == "outputs" and not (reference / "manifest.json").is_file():
        reference = reference / "experiment_1"
    out = (output_dir or ROOT / config.output_dir).resolve()
    # Captura els fitxers existents: cap etapa crida run() ni run_products() d'E1.
    comparison_dir = reference if out == (ROOT / config.output_dir).resolve() else out
    comparison_files = {comparison_dir / "comparacio_experiments.csv", comparison_dir / "comparacio_families.csv"}
    protected = {p: fingerprint(p) for p in reference.rglob("*") if p.is_file() and p not in comparison_files}
    protected.update({p: fingerprint(p) for p in (ROOT / "ca2_forecast").rglob("*.py")})
    print("E0: comprovant dades i compatibilitat amb l'experiment 1…", flush=True)
    data = load_dataset(data_dir)
    _, product_manifest = check_reference(data, data_dir, reference, config)
    n = data.validation_length
    items = sorted(data.sales.items)
    sales = np.stack([data.sales.items[item] for item in items]).astype(np.float32)
    if sha256(sales.tobytes()).hexdigest() != product_manifest["input_sales_sha256"]:
        raise ValueError("L'ordre o l'històric dels productes no coincideix amb E1")
    departments = [data.sales.item_departments[item] for item in items]
    builder = OriginalProductFeatures(sales, data.calendar, departments)
    origins = rolling_origins(n, config.folds)
    reference_total, reference_products = reference_scores(reference, origins, data.calendar, items)
    prepare_output(out, reference)
    products_out = out / "productes"
    products_out.mkdir()
    (out / "config.json").write_text(json.dumps(asdict(config), indent=2, ensure_ascii=False))
    fold_metrics, predictions, audits, encodings = [], [], [], []
    product_mae = np.zeros_like(reference_products)
    product_volume, product_absolute = 0.0, np.zeros(len(PRODUCT_MODELS))

    with threadpool_limits(limits=4), (products_out / "validacio_blocs.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = None
        for fold, cutoff in enumerate(origins, 1):
            print(f"E0 — validació {fold}/{config.folds}: {data.calendar[cutoff]['date']}", flush=True)
            dates = {"train_end": data.calendar[cutoff - 1]["date"], "test_start": data.calendar[cutoff]["date"],
                     "test_end": data.calendar[cutoff + HORIZON - 1]["date"]}
            history, actual = data.sales.totals[:cutoff], data.sales.totals[cutoff:cutoff + HORIZON]
            for candidate in CANDIDATES:
                predicted, _, encoder = original_fit_predict(candidate, history, data.calendar)
                fold_metrics.append({"fold": fold, "model": candidate.name, **dates, **metrics(actual, predicted, history)})
                predictions.extend(prediction_rows(data.calendar, cutoff, actual, predicted, candidate.name, fold))
                if encoder is not None and candidate.name == "ridge_1":
                    encodings.append({"scope": "total", "fold": fold, "features": encoder.names})

            seed = config.seed + fold
            # Mètode heretat sense canvis: mateix RNG, ordre, dies i etiquetes que E1.
            raw_train, labels = builder.training_sample(cutoff, config.samples_per_product, seed)
            encoder = OriginalEncoder(products=True)
            x_train = encoder.fit_transform(raw_train, dtype=np.float32)
            x_future = encoder.transform(builder.forecast_matrix(cutoff), dtype=np.float32)
            encodings.append({"scope": "products", "fold": fold, "features": encoder.names})
            product_actual = sales[:, cutoff:cutoff + HORIZON]
            product_history = sales[:, :cutoff]
            product_volume += float(product_actual.sum())
            product_predictions = product_baselines(product_history)
            for name in LEARNED_MODELS:
                model = product_model(name)
                model.fit(x_train, labels)
                product_predictions[name] = np.maximum(model.predict(x_future), 0).reshape(len(items), HORIZON)
            for j, name in enumerate(PRODUCT_MODELS):
                values = per_product_metrics(product_actual, product_predictions[name], product_history)
                product_mae[fold - 1, :, j] = values["mae"]
                product_absolute[j] += float(np.abs(product_predictions[name] - product_actual).sum())
                rows = finite_records(items, name, values, fold=fold, **dates)
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                    writer.writeheader()
                writer.writerows(rows)
            sample_products = np.repeat(np.arange(len(items)), config.samples_per_product)
            sample_days = np.random.default_rng(seed).integers(WARMUP, cutoff, size=len(sample_products))
            np.testing.assert_array_equal(labels, sales[sample_products, sample_days])
            audits.append({"fold": fold, **dates, "aggregate_first_index": WARMUP,
                           "aggregate_stop_exclusive": cutoff, "aggregate_training_rows": cutoff - WARMUP,
                           "product_seed": seed, "product_training_rows": len(labels),
                           "product_day_pairs_sha256": sha256(np.column_stack((sample_products, sample_days)).astype("<i8").tobytes()).hexdigest(),
                           "product_targets_sha256": sha256(labels.astype("<f4").tobytes()).hexdigest()})

    summary = summarize_aggregate(fold_metrics)
    total_mae = np.array([[next(row["mae"] for row in fold_metrics if row["fold"] == f and row["model"] == c.name)
                           for c in CANDIDATES] for f in range(1, config.folds + 1)])
    # Les referències han de ser idèntiques: verifiquen també la identitat dels blocs i dels objectius.
    np.testing.assert_allclose(total_mae[:, :2], reference_total[:, :2], rtol=1e-7, atol=1e-6)
    np.testing.assert_allclose(product_mae[:, :, :2], reference_products[:, :, :2], rtol=1e-7, atol=1e-6)
    mean_product_mae = product_mae.mean(axis=0)
    selected_indices = mean_product_mae.argmin(axis=1)
    selected = [PRODUCT_MODELS[i] for i in selected_indices]
    winner = next(candidate for candidate in CANDIDATES if candidate.name == summary[0]["model"])
    family_winners = {}
    for row in summary:
        family_winners.setdefault(row["family"], row["model"])
    selection = {"criterion": "minimum_mean_validation_mae", "winner": asdict(winner),
                 "family_winners": family_winners, "candidates": [asdict(c) for c in CANDIDATES]}
    # Congela totes dues seleccions abans de consultar els objectius del període final.
    (out / "selection.json").write_text(json.dumps(selection, indent=2))
    (products_out / "selection.json").write_text(json.dumps({"criterion": "minimum_mean_product_mae_in_validation",
        "models": PRODUCT_MODELS, "per_product": dict(zip(items, selected))}, indent=2))
    write_csv(out / "validacio_blocs.csv", fold_metrics)
    write_csv(out / "prediccions_validacio.csv", predictions)
    write_csv(out / "comparacio_models.csv", summary)
    write_csv(out / "training_rows.csv", audits)
    (out / "encodings.json").write_text(json.dumps(encodings, indent=2))
    product_summary = [{"model": name, "cv_mae_mean": float(mean_product_mae[:, j].mean()),
                        "cv_mae_median": float(np.median(mean_product_mae[:, j])),
                        "cv_wape_pct": float(100 * product_absolute[j] / product_volume),
                        "selected_products": selected.count(name)} for j, name in enumerate(PRODUCT_MODELS)]
    write_csv(products_out / "comparacio_models.csv", product_summary)

    print(f"E0 — selecció congelada: {winner.name}. Avaluació final descriptiva…", flush=True)
    with threadpool_limits(limits=4):
        evaluate_and_forecast(data, out, builder, items, selected, config, summary, winner)

    from .experiment_comparison import write_comparison
    write_comparison(out, comparison_dir, summary, product_summary, reference_total, reference_products, origins, data.calendar)
    verify_preservation(protected)
    manifest = {"experiment": 0, "configuration": asdict(config), "quality": data.quality,
                "selection": selection, "selection_counts": {name: selected.count(name) for name in PRODUCT_MODELS},
                "selection_uses_final_period": False, "final_period_status": "previously_examined_descriptive_only",
                "training_sampling": product_manifest["training_sampling"],
                "sampling_method": "inherited_ProductFeatures.training_sample", "sampling_seeds": [r["product_seed"] for r in audits],
                "aggregate_model_parameters": {c.name: model_parameters(build_model(c)) for c in CANDIDATES if c.family != "baseline"},
                "product_model_parameters": {name: model_parameters(product_model(name)) for name in LEARNED_MODELS},
                "input_sha256": {name: fingerprint(data_dir / name) for name in ("sales_train_validation.csv", "sales_train_evaluation.csv", "calendar.csv")},
                "reference_files_sha256": {str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path): value for path, value in protected.items()},
                "experiment_1_preserved": True, "baseline_parity_verified": True,
                "source_sha256": {name: fingerprint(Path(__file__).parent / name) for name in ("run.py", "original_features.py", "experiment_comparison.py")},
                "versions": {name: importlib.metadata.version(name) for name in ("numpy", "scikit-learn", "matplotlib", "joblib")},
                "elapsed_seconds": time.monotonic() - started}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    print(f"E0 completat. E1 conservat. Resultats: {out}", flush=True)
    return manifest


def evaluate_and_forecast(data, out, builder, items, selected, config, summary, winner):
    n, observed = data.validation_length, len(data.sales.totals)
    actual = data.sales.totals[n:n + HORIZON]
    names = {"setmana_anterior", "mitjana_4_setmanes"}
    for family in ("ridge", "random_forest", "boosting"):
        names.add(next(row["model"] for row in summary if row["family"] == family))
    scores, predictions = [], []
    for candidate in CANDIDATES:
        if candidate.name in names:
            predicted, _, _ = original_fit_predict(candidate, data.sales.totals[:n], data.calendar)
            scores.append({"model": candidate.name, "selected": candidate.name == winner.name,
                           **metrics(actual, predicted, data.sales.totals[:n])})
            predictions.extend(prediction_rows(data.calendar, n, actual, predicted, candidate.name, "test"))
    write_csv(out / "metriques_test.csv", scores)
    write_csv(out / "prediccions_test.csv", predictions)
    forecast, model, encoder = original_fit_predict(winner, data.sales.totals, data.calendar)
    write_csv(out / "previsio_28_dies.csv", [{"date": data.calendar[observed + h]["date"], "horizon": h + 1,
        "model": winner.name, "prediction": float(value)} for h, value in enumerate(forecast)])
    model_dir = out / "models"
    model_dir.mkdir()
    joblib.dump({"candidate": asdict(winner), "model": model, "encoder": encoder,
                 "history": data.sales.totals, "calendar": data.calendar}, model_dir / "ca2_model.joblib")

    product_out = out / "productes"
    sales = builder.sales
    for cutoff, phase in [(n, "test"), (observed, "forecast")]:
        raw, labels = builder.training_sample(cutoff, config.samples_per_product, config.seed)
        encoder = OriginalEncoder(products=True)
        x_train = encoder.fit_transform(raw, dtype=np.float32)
        x_future = encoder.transform(builder.forecast_matrix(cutoff), dtype=np.float32)
        predictions_by_model = product_baselines(sales[:, :cutoff])
        for name in LEARNED_MODELS:
            model = product_model(name)
            model.fit(x_train, labels)
            predictions_by_model[name] = np.maximum(model.predict(x_future), 0).reshape(len(items), HORIZON)
            if phase == "forecast":
                joblib.dump({"model": model, "encoder": encoder, "item_ids": items,
                             "observed_until": cutoff}, model_dir / f"{name}.joblib")
        selected_predictions = np.stack([predictions_by_model[name][i] for i, name in enumerate(selected)])
        if phase == "test":
            actual = sales[:, n:n + HORIZON]
            scores = [row for name, prediction in {**predictions_by_model, "seleccio_per_producte": selected_predictions}.items()
                      for row in finite_records(items, name, per_product_metrics(actual, prediction, sales[:, :n]))]
            write_csv(product_out / "metriques_test.csv", scores)
            with (product_out / "prediccions_test.csv").open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=["item_id", "date", "horizon", "model", "actual", "prediction"])
                writer.writeheader()
                for name, values in predictions_by_model.items():
                    for i, item in enumerate(items):
                        writer.writerows({"item_id": item, "date": data.calendar[n+h]["date"], "horizon": h+1,
                            "model": name, "actual": int(actual[i,h]), "prediction": float(values[i,h])} for h in range(HORIZON))
            levels = []
            for name, prediction in {**predictions_by_model, "seleccio_per_producte": selected_predictions}.items():
                error = prediction - actual
                levels.append({"model": name, "product_mae_mean": float(np.abs(error).mean()),
                    "product_wape_pct": float(100*np.abs(error).sum()/actual.sum()),
                    "store_mae": float(np.abs(error.sum(axis=0)).mean()),
                    "store_wape_pct": float(100*np.abs(error.sum(axis=0)).sum()/actual.sum())})
            write_csv(product_out / "comparacio_nivells.csv", levels)
        else:
            write_csv(product_out / "previsio_28_dies.csv", [
                {"item_id": item, "date": data.calendar[observed+h]["date"], "horizon": h+1,
                 "model": selected[i], "prediction": float(selected_predictions[i,h])}
                for i, item in enumerate(items) for h in range(HORIZON)])
            write_csv(product_out / "previsio_total_suma_productes.csv", [
                {"date": data.calendar[observed+h]["date"], "prediction": float(selected_predictions[:,h].sum())}
                for h in range(HORIZON)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/experiment_0.json")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "dades" / "m5-forecasting-accuracy")
    parser.add_argument("--output-dir", type=Path, help="Carpeta nova; es rebutgen destinacions existents")
    args = parser.parse_args()
    run(args.config, args.data_dir, args.output_dir)


if __name__ == "__main__":
    main()
