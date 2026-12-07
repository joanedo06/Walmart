import marimo

__generated_with = "0.24.2"
app = marimo.App(width="full")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Comparació dels experiments 0, 1 i 2

    **Pregunta:** què aporta construir variables a partir de les vendes passades?

    - **Experiment 0:** calendari original i departament en els models de productes.
    - **Experiment 1:** calendari, retards de vendes, mitjanes i altres variables construïdes.
    - **Experiment 2:** variables d’E1 amb distàncies a esdeveniments, tendència i preus per producte.

    Els models tenen els mateixos paràmetres. Les proves utilitzen els mateixos
    12 blocs de 28 dies, les mateixes files i les mateixes llavors.
    Aquest quadern consulta els resultats guardats. Obrir-lo no torna a entrenar models.
    """)
    return


@app.cell
def _():
    import sys
    from pathlib import Path as _Path

    _root = str(_Path(__file__).resolve().parents[1])
    if _root not in sys.path:
        sys.path.insert(0, _root)

    from matplotlib.figure import Figure
    import numpy as np
    from ca2_forecast import notebook_results as results

    return Figure, np, results


@app.cell
def _(np, results):
    winners = {}
    cv_series = {}
    test_series = {}
    forecasts = {}
    summary = {}
    for _exp in results.EXPERIMENTS:
        _winner, _ = results.selections(_exp)
        winners[_exp] = _winner
        cv_series[_exp] = results.total_blocks(_exp)[_winner]
        _test = results.series(_exp, "test")["CA_2"]
        test_series[_exp] = _test
        forecasts[_exp] = results.values(results.series(_exp, "previsio")["CA_2"], 1)
        _product, _sum, _wape = results.product_test_summary(_exp)
        summary[_exp] = {"MAE validació total": np.mean(list(cv_series[_exp].values())),
                         "MAE test total": results.scores(_test)["MAE"],
                         "MAE test producte": _product, "MAE test suma productes": _sum,
                         "WAPE test productes (%)": _wape}
    _actual = results.values(test_series["E0"], 0)
    for _exp in ("E1", "E2"):
        if (results.values(test_series[_exp], 0) != _actual
                or set(cv_series[_exp]) != set(cv_series["E0"])
                or set(forecasts[_exp]) != set(forecasts["E0"])):
            raise ValueError(f"Les dates o els valors reals de {_exp} són diferents dels d’E0.")
    return cv_series, forecasts, summary, test_series, winners


@app.cell(hide_code=True)
def _(Figure, mo, results, summary, winners):
    _figure = Figure(figsize=(12, 3.5), layout="constrained")
    _metrics = [("MAE test total", "Total de la botiga", "unitats/dia"),
                ("MAE test producte", "Producte mitjà", "unitats/producte/dia"),
                ("MAE test suma productes", "Suma de les prediccions", "unitats/dia")]
    for _ax, (_metric, _title, _units) in zip(_figure.subplots(1, 3), _metrics):
        _bars = _ax.bar(list(summary), [s[_metric] for s in summary.values()],
                        color=[results.COLORS[e] for e in summary])
        _ax.bar_label(_bars, fmt="%.3f" if _metric == "MAE test producte" else "%.1f")
        _ax.margins(y=0.18)
        _ax.set(title=_title, ylabel=_units)
    _cv = summary["E1"]["MAE validació total"] - summary["E2"]["MAE validació total"]
    _test = summary["E2"]["MAE test total"] - summary["E1"]["MAE test total"]
    _product = summary["E1"]["MAE test producte"] - summary["E2"]["MAE test producte"]
    mo.vstack([
        mo.md("## Els tres experiments en les mateixes dates"),
        mo.ui.table([{"Experiment": e, "Selecció del total": winners[e], **s}
                     for e, s in summary.items()], selection=None),
        mo.md(f"**D’E1 a E2**, el MAE del total baixa {_cv:.2f} unitats/dia en validació. El canvi al test és de "
              f"{_test:+.2f} unitats/dia. Per producte, el MAE del test baixa {_product:.4f} unitats/producte/dia. "
              "El test final ja s’havia examinat i té valor descriptiu."),
        mo.md("### Errors al test del 25 d’abril al 22 de maig de 2016"),
        _figure,
    ])
    return


@app.cell(hide_code=True)
def _(cv_series, mo, results):
    _common = sorted(cv_series["E1"])
    _gain = {day: cv_series["E1"][day] - cv_series["E2"][day] for day in _common}
    _wins = sum(v > 0 for v in _gain.values())
    mo.vstack([
        mo.md("### En quins blocs canvia el rendiment?"),
        results.timeline(cv_series, "MAE (unitats/dia)", "Total diari · mètode seleccionat de cada experiment"),
        mo.md(f"Amb el mètode seleccionat en cada experiment, E2 redueix el MAE respecte d’E1 en **{_wins} dels 12 blocs**. "
              "Cada punt correspon a la data d’inici del bloc."),
        results.timeline({"MAE E1 menys MAE E2": _gain}, "Guany d’E2 (unitats/dia)", zero=True),
    ])
    return


@app.cell(hide_code=True)
def _(forecasts, mo, results, test_series):
    _test = {"Observat": results.values(test_series["E0"], 0)}
    _test.update({e: results.values(points, 1) for e, points in test_series.items()})
    mo.vstack([
        mo.md("### Vendes observades i predites al test"),
        results.timeline(_test, "Unitats/dia"),
        mo.md("### Previsió posterior al test · 23 de maig a 19 de juny de 2016\n\n"
              "Les tres línies mostren les previsions del total després del reentrenament."),
        results.timeline(forecasts, "Unitats/dia"),
    ])
    return


@app.cell
def _():
    import csv
    import json
    from pathlib import Path

    import marimo as mo

    experiment_dir = Path(__file__).resolve().parents[1] / "outputs" / "experiment_0"
    return csv, experiment_dir, json, mo


@app.cell
def _(csv, experiment_dir, json, mo):
    comparison_dir = experiment_dir.parent / "experiment_1"
    _required = [
        experiment_dir / "manifest.json", experiment_dir / "figures/comparacio_mae_experiments.png",
        comparison_dir / "comparacio_experiments.csv", comparison_dir / "comparacio_families.csv",
    ]
    mo.stop(
        any(not path.is_file() for path in _required),
        mo.md("Falten resultats. Executa `.venv/bin/python -m ca2_forecast.experiment_0` des de la carpeta del projecte."),
    )

    def load_comparison(filename):
        with (comparison_dir / filename).open(newline="", encoding="utf-8") as stream:
            records = list(csv.DictReader(stream))
        for record in records:
            for key in ("mae_experiment_0", "mae_experiment_1", "delta_mae_1_minus_0", "experiment_1_reduction_pct"):
                if key in record:
                    record[key] = float(record[key]) if record[key] else None
        return records

    comparisons = load_comparison("comparacio_experiments.csv")
    family_comparisons = load_comparison("comparacio_families.csv")
    experiment_manifest = json.loads((experiment_dir / "manifest.json").read_text())
    return comparisons, experiment_manifest, family_comparisons


@app.cell(hide_code=True)
def _(comparisons, experiment_manifest, mo):
    _total = [row for row in comparisons if row["scope"] == "total"]
    _best_0 = min(_total, key=lambda row: row["mae_experiment_0"])
    _best_1 = min(_total, key=lambda row: row["mae_experiment_1"])
    _configuration = experiment_manifest["configuration"]
    mo.md(f"""
    ## Detall de la selecció entre E0 i E1

    | Experiment | Mètode escollit amb validació | MAE, unitats/dia |
    | --- | --- | --- |
    | 0 · variables originals | {_best_0['model']} | {_best_0['mae_experiment_0']:.2f} |
    | 1 · feature engineering | {_best_1['model']} | {_best_1['mae_experiment_1']:.2f} |

    **Un MAE més petit indica menys error.** Per exemple, un MAE de 400 significa
    que l'error absolut mitjà és de 400 unitats al dia.

    La selecció també inclou les dues referències setmanals. Aquestes sí que
    utilitzen les vendes passades i són idèntiques en els dos experiments.
    Si guanya una referència a E0, això no vol dir que el seu model de calendari
    hagi après a fer aquella predicció.

    Disseny compartit: **{_configuration['folds']} blocs**,
    **{_configuration['horizon']} dies** per bloc i
    **{_configuration['samples_per_product']} dates mostrejades per producte i entrenament**.
    Les comprovacions de conservació d'E1 i coincidència de les referències
    consten al manifest de l'execució d'E0.
    """)
    return


@app.cell
def _(mo):
    comparison_scope = mo.ui.dropdown(
        options=["Total de la botiga", "Productes"],
        value="Total de la botiga",
        label="Quina comparació vols consultar?",
    )
    comparison_scope
    return (comparison_scope,)


@app.cell(hide_code=True)
def _(comparison_scope, mo):
    _groups = (["tendencia", "preus", "conjunt"] if comparison_scope.value == "Productes"
               else ["esdeveniments", "tendencia", "conjunt"])
    variant = mo.ui.dropdown(options=_groups, value="conjunt", label="Variant d’E2")
    mo.vstack([mo.md("### Mateix model amb tres conjunts de variables"), variant])
    return (variant,)


@app.cell(hide_code=True)
def _(Figure, comparison_scope, comparisons, experiment_dir, mo, np, results, variant):
    _total = comparison_scope.value == "Total de la botiga"
    _scope = "total" if _total else "productes"
    _reference = {r["model"]: r for r in comparisons if r["scope"] == ("total" if _total else "products")}
    _e2 = [r for r in results.rows(experiment_dir.parent / "experiment_2/comparacio_e1_e2.csv")
           if r["nivell"] == _scope and r["variant"] in ("referencia", variant.value)]
    _data = [{"Model": r["model"], "E0": _reference[r["model"]]["mae_experiment_0"],
              "E1": _reference[r["model"]]["mae_experiment_1"], "E2": float(r["mae_e2"])}
             for r in _e2 if r["model"] in _reference]
    _fig = Figure(figsize=(9, max(3, 0.6 * len(_data))), layout="constrained")
    _ax = _fig.subplots()
    _y = np.arange(len(_data))
    for _j, _e in enumerate(("E0", "E1", "E2")):
        _ax.barh(_y + (_j - 1) * 0.24, [r[_e] for r in _data], 0.24,
                 label=_e, color=results.COLORS[_e])
    _ax.set_yticks(_y, [r["Model"] for r in _data])
    _ax.invert_yaxis()
    _ax.set_xlabel("MAE de validació (unitats/dia)" if _total else "MAE de validació (unitats/producte/dia)")
    _ax.legend(frameon=False)
    mo.vstack([_fig, mo.ui.table([dict(r, **{"Guany E2 respecte d’E1": r["E1"] - r["E2"]})
                                  for r in _data], selection=None)])
    return


@app.cell(hide_code=True)
def _(comparisons, comparison_scope, family_comparisons, mo):
    _scope = "total" if comparison_scope.value == "Total de la botiga" else "products"
    _units = "unitats/dia" if _scope == "total" else "unitats/producte/dia"
    _rows = [{
        "Mètode": row["model"],
        "MAE experiment 0": row["mae_experiment_0"],
        "MAE experiment 1": row["mae_experiment_1"],
        "Reducció amb experiment 1 (%)": (
            0.0 if abs(row["experiment_1_reduction_pct"] or 0) < 1e-9 else row["experiment_1_reduction_pct"]
        ),
    } for row in comparisons if row["scope"] == _scope]
    _families = [{
        "Família": row["family"],
        "Configuració escollida a E0": row["selected_experiment_0"],
        "MAE E0": row["mae_experiment_0"],
        "Configuració escollida a E1": row["selected_experiment_1"],
        "MAE E1": row["mae_experiment_1"],
    } for row in family_comparisons if row["scope"] == _scope]
    mo.vstack([
        mo.md(f"""
        ## MAE de validació · {comparison_scope.value}

        Unitat: **{_units}**. La primera taula compara cada configuració amb els
        mateixos paràmetres. Un percentatge positiu indica que E1 redueix l'error.
        Un percentatge negatiu indica que l'augmenta.
        """),
        mo.ui.table(_rows, selection=None, page_size=10),
        mo.md("### Configuració escollida dins de cada família\n\nCada experiment fa aquesta selecció amb validació, abans de consultar el període final."),
        mo.ui.table(_families, selection=None),
    ])
    return


@app.cell(hide_code=True)
def _(experiment_dir, mo):
    mo.vstack([
        mo.md("## Models d’E0 i E1\n\nLes dues parts del gràfic tenen escales diferents. El total i el producte mitjà són objectius diferents."),
        mo.image(src=experiment_dir / "figures/comparacio_mae_experiments.png"),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Què canvia entre E0 i E1?

    E0 pot aprendre que alguns dies de la setmana o mesos es ven més.
    També pot aprendre diferències entre departaments. No rep informació sobre
    quant ha venut recentment cada producte.

    E1 també pot utilitzar les vendes passades per adaptar les prediccions
    al nivell de vendes. La seva representació del calendari també és diferent.
    Per tant, comparem dos conjunts complets d'entrada; no podem atribuir tota
    la millora únicament als retards.

    En els models compartits d'E0, dos productes del mateix departament i dia
    tenen la mateixa entrada. Un mateix model els dona la mateixa predicció.
    La selecció individual d'un altre mètode pot canviar el resultat final.

    **El període final ja s'havia examinat.** No s'ha utilitzat per ajustar ni
    seleccionar les configuracions d'E0. Les taules d'aquest quadern comparen
    el MAE dels 12 blocs de validació.

    L'experiment 1 es continua consultant amb `quaderns/analisi_experiment_1.py`.
    La configuració d'E0 és a `configs/experiment_0.json`.
    Els seus informes, mètriques i previsions són a `outputs/experiment_0/`.
    """)
    return


@app.cell(hide_code=True)
def _(comparison_scope, csv, experiment_dir, mo):
    _folder = experiment_dir.parent / "experiment_2"
    _file = _folder / "comparacio_e1_e2.csv"
    mo.stop(not _file.exists(), mo.md("Per veure E2, executa `python scripts/experiment_2.py`."))
    _scope = "total" if comparison_scope.value == "Total de la botiga" else "productes"
    with _file.open(newline="", encoding="utf-8") as _stream:
        _rows = [{
            "Grup afegit": row["variant"],
            "Model": row["model"],
            "MAE E1": round(float(row["mae_e1"]), 3),
            "MAE E2": round(float(row["mae_e2"]), 3),
            "Reducció del MAE": round(float(row["reduccio_mae"]), 3),
        } for row in csv.DictReader(_stream) if row["nivell"] == _scope]
    mo.vstack([
        mo.md(f"## Experiment 2 · {comparison_scope.value}"),
        mo.md("Una reducció positiva indica que afegir aquestes variables millora el MAE de validació del mateix model."),
        mo.ui.table(_rows, selection=None, page_size=12),
    ])
    return


if __name__ == "__main__":
    app.run()
