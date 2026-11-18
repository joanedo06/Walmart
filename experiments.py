import marimo

__generated_with = "0.24.2"
app = marimo.App(width="full")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Comparació dels experiments 0 i 1

    **Pregunta:** què aporta construir variables a partir de les vendes passades?

    - **Experiment 0:** calendari original i departament en els models de productes.
    - **Experiment 1:** calendari, retards de vendes, mitjanes i altres variables construïdes.

    Els models tenen els mateixos paràmetres. Les proves utilitzen els mateixos
    12 blocs de 28 dies, les mateixes files i les mateixes llavors.
    Aquest quadern consulta els resultats guardats. Obrir-lo no torna a entrenar models.
    """)
    return


@app.cell
def _():
    import csv
    import json
    from pathlib import Path

    import marimo as mo

    experiment_dir = Path(__file__).resolve().parent / "outputs" / "experiment_0"
    return csv, experiment_dir, json, mo


@app.cell
def _(csv, experiment_dir, json, mo):
    _required = [
        "manifest.json", "comparacio_experiments.csv", "comparacio_families.csv",
        "figures/comparacio_mae_experiments.png",
    ]
    mo.stop(
        any(not (experiment_dir / _name).is_file() for _name in _required),
        mo.md("Falten resultats. Executa `.venv/bin/python -m ca2_forecast.experiment_0` des de la carpeta del projecte."),
    )

    def load_comparison(filename):
        with (experiment_dir / filename).open(newline="", encoding="utf-8") as stream:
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
    ## Resultat principal del total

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
        mo.md("## Comparació visual\n\nLes dues parts del gràfic tenen escales diferents. El total i el producte mitjà són objectius diferents."),
        mo.image(src=experiment_dir / "figures/comparacio_mae_experiments.png"),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Com interpretar els dos experiments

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

    L'experiment 1 es continua consultant amb `practica.py`.
    La configuració d'E0 és a `configs/experiment_0.json`.
    Els seus informes, mètriques i previsions són a `outputs/experiment_0/`.
    """)
    return


if __name__ == "__main__":
    app.run()
