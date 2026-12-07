"""Valida l'E2, fixa la selecció i genera les previsions dels 28 dies següents."""

import argparse
import csv
import json
from hashlib import file_digest
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from threadpoolctl import threadpool_limits

from .. import HORIZON
from ..data import load_dataset
from ..features import WARMUP
from ..modeling import CANDIDATES, baseline_predict, build_model, rolling_origins
from ..product_models import LEARNED_MODELS, product_baselines, product_model
from ..reporting import write_csv
from .boosting_setmanal import PRODUCT_VARIANTS, WEEKLY_VARIANTS, run_weekday_boosting, weekly_predictions
from .design import PRODUCT_DIRECT_VARIANTS, Design
from .report import write_report

ROOT = Path(__file__).resolve().parents[2]


def predictions(design, scope, cutoff, seed, wanted=None):
    """Produeix una matriu sèrie × dia per combinació de variables i model."""
    if scope == "total":
        history = design.total[:cutoff]
        baselines = {c.name: baseline_predict(c.name, history)[None, :]
                     for c in CANDIDATES if c.family == "baseline"}
        train = design.total_rows(np.arange(WARMUP, cutoff), cutoff)
        future = design.total_rows(np.arange(cutoff, cutoff + HORIZON), cutoff)
        labels = history[WARMUP:]
        models = {c.name: c for c in CANDIDATES if c.family not in ("baseline", "boosting")}
        direct_variants = (*train.extras, "conjunt")
    else:
        baselines = product_baselines(design.sales[:, :cutoff])
        train, labels = design.product_sample(cutoff, seed)
        future = design.product_future(cutoff)
        models = [m for m in LEARNED_MODELS if m != "boosting_global"]
        direct_variants = PRODUCT_DIRECT_VARIANTS
    for name, values in baselines.items():
        if wanted is None or ("referencia", name) in wanted:
            yield ("referencia", name), values
    for variant in direct_variants:
        names = [name for name in models if wanted is None or (variant, name) in wanted]
        if not names:
            continue
        x_train, x_future = train.matrix(variant), future.matrix(variant)
        for name in names:
            model = build_model(models[name]) if scope == "total" else product_model(name)
            model.fit(x_train, labels)
            values = np.maximum(model.predict(x_future), 0).reshape(-1, HORIZON)
            yield (variant, name), values

    for variant in (WEEKLY_VARIANTS if scope == "total" else PRODUCT_VARIANTS):
        key = (variant, "boosting_setmanal")
        if wanted is None or key in wanted:
            values = weekly_predictions(design, cutoff, seed, variant)
            yield key, values.sum(axis=0, keepdims=True) if scope == "total" else values


def validate(design, data, out):
    origins = rolling_origins(data.validation_length, 12)
    errors = {"total": {}, "productes": {}}
    blocks = []
    daily_total = defaultdict(list)
    for fold, cutoff in enumerate(origins, start=1):
        print(f"Bloc {fold}/{len(origins)} ({data.calendar[cutoff]['date']})", flush=True)
        for scope, sales in [("total", design.total[None, :]), ("productes", design.sales)]:
            actual = sales[:, cutoff:cutoff + HORIZON]
            for key, values in predictions(design, scope, cutoff, 42 + fold):
                mae = np.abs(values - actual).mean(axis=1, dtype=np.float64)
                if scope == "total":
                    daily_total[" · ".join(key)].append(values[0])
                if key not in errors[scope]:
                    errors[scope][key] = np.zeros_like(mae)
                errors[scope][key] += mae / len(origins)
                blocks.append(dict(nivell=scope, bloc=fold, inici=data.calendar[cutoff]["date"],
                                   variant=key[0], model=key[1], mae=mae.mean()))
    write_csv(out / "validacio_blocs.csv", blocks)
    analysis = out / "analisi"
    analysis.mkdir()
    np.savez_compressed(analysis / "validacio_total.npz", **daily_total)
    np.savez_compressed(analysis / "mae_validacio_productes.npz", items=design.items,
                        **{" · ".join(key): v for key, v in errors["productes"].items()})
    return errors


def compare_and_select(errors, reference, out):
    comparisons, selections = [], {}
    for scope, scores in errors.items():
        path = reference if scope == "total" else reference / "productes"
        with (path / "comparacio_models.csv").open(newline="") as stream:
            field = "mae_mean" if scope == "total" else "cv_mae_mean"
            e1 = {row["model"]: float(row[field]) for row in csv.DictReader(stream)}
        keys = list(scores)
        for (variant, model), values in scores.items():
            mae = float(values.mean())
            if variant == "referencia":
                np.testing.assert_allclose(mae, e1[model], rtol=1e-6)
            ref_model = model
            if model == "boosting_setmanal":
                ref_model = "boosting_leaves7" if scope == "total" else "boosting_global"
            comparisons.append(dict(nivell=scope, variant=variant, model=model,
                                    mae_e1=e1[ref_model], mae_e2=mae, reduccio_mae=e1[ref_model] - mae))
        indices = np.stack(list(scores.values())).argmin(axis=0)
        selections[scope] = [keys[index] for index in indices]
    write_csv(out / "comparacio_e1_e2.csv", comparisons)
    return selections


def evaluate(design, data, selections, out):
    metrics = []
    for phase, cutoff in [("test", data.validation_length), ("previsio", len(design.total))]:
        for scope, sales in [("total", design.total[None, :]), ("productes", design.sales)]:
            choices = selections[scope]
            predicted = np.empty((len(choices), HORIZON))
            test_candidates = {}
            wanted = None if phase == "test" else set(choices)
            for key, values in predictions(design, scope, cutoff, 42, wanted=wanted):
                if phase == "test":
                    test_candidates[" · ".join(key)] = values
                indices = [i for i, choice in enumerate(choices) if choice == key]
                predicted[indices] = values[indices]
            if phase == "test":
                np.savez_compressed(out / "analisi" / f"test_{scope}.npz", **test_candidates)
                actual = sales[:, cutoff:cutoff + HORIZON]
                error = predicted - actual
                metrics.append(dict(nivell=scope, mae=np.abs(error).mean(),
                                    mae_total=np.abs(error.sum(axis=0)).mean(),
                                    wape_pct=100 * np.abs(error).sum() / actual.sum()))
            items = ["CA_2"] if scope == "total" else design.items
            with (out / f"{phase}_{scope}.csv").open("w", newline="") as stream:
                writer = csv.writer(stream)
                fields = ["serie", "data", "variant", "model", "prediccio"]
                writer.writerow(fields + (["observat"] if phase == "test" else []))
                for i, item in enumerate(items):
                    for h, value in enumerate(predicted[i]):
                        row = [item, data.calendar[cutoff + h]["date"], *choices[i], value]
                        writer.writerow(row + ([actual[i, h]] if phase == "test" else []))
    write_csv(out / "metriques_test.csv", metrics)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "dades" / "m5-forecasting-accuracy")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--boosting-setmanal", action="store_true",
                        help="Avalua i genera previsions de producte amb ajust setmanal per departament.")
    args = parser.parse_args()
    folder = "experiment_2_boosting_setmanal" if args.boosting_setmanal else "experiment_2"
    out = (args.output_dir or ROOT / "outputs" / folder).resolve()
    if out.exists():
        parser.error("La carpeta de resultats ja existeix. Tria una carpeta nova amb --output-dir.")
    out.parent.mkdir(parents=True, exist_ok=True)
    # Només publica la carpeta quan s'han completat totes les fases.
    with TemporaryDirectory(dir=out.parent, prefix=".e2-") as staging, threadpool_limits(limits=4):
        dest = Path(staging) / "resultats"
        dest.mkdir()
        reference = ROOT / "outputs/experiment_1"
        e1 = json.loads((reference / "manifest.json").read_text())
        for name, expected in e1["input_sha256"].items():
            with (args.data_dir / name).open("rb") as stream:
                if file_digest(stream, "sha256").hexdigest() != expected:
                    raise ValueError(f"{name} difereix de les dades de referència d'E1")
        data = load_dataset(args.data_dir)
        design = Design(data, args.data_dir / "sell_prices.csv")
        if args.boosting_setmanal:
            run_weekday_boosting(design, data, dest)
        else:
            scores = validate(design, data, dest)
            selections = compare_and_select(scores, reference, dest)
            record = {"total": selections["total"][0], "productes": dict(zip(design.items, selections["productes"]))}
            (dest / "seleccio.json").write_text(json.dumps(record, indent=2))
            evaluate(design, data, selections, dest)
            write_report(dest, reference)
        dest.rename(out)
    print(f"Resultats a {out}", flush=True)
