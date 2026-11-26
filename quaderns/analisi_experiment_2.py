import marimo

__generated_with = "0.25.1"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Experiment 2 · Predicció de vendes de Walmart CA_2

    **Pregunta:** podem predir les unitats que vendrà CA_2 durant els pròxims
    28 dies, tant en total com per producte, millor que les referències setmanals?

    Treballem amb els 3.049 productes disponibles de la botiga. Cada observació
    és un dia al model agregat i una parella producte/dia al model per productes.
    Les seccions 1–10 estudien el total; a partir de la secció 11 podem escollir
    i comparar productes, els seus errors i la importància de les variables.
    El codi d'entrenament és al paquet `ca2_forecast/` i aquest quadern presenta
    el plantejament, les comparacions i els resultats executats.
    """)
    return


@app.cell
def _():
    import json
    from datetime import date
    from pathlib import Path

    import sys
    root = Path(__file__).resolve().parents[1]
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    import marimo as mo
    from ca2_forecast.analisi.prepara import reproduce
    from ca2_forecast.analisi.lectura import table
    from ca2_forecast.reporting import plt

    return date, json, mo, plt, reproduce, root, table


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. Reproducció

    Els resultats ja estan generats. El botó torna a executar la comparació
    completa del total i dels 3.049 productes amb 12 blocs de validació; pot trigar uns minuts.
    El botó executa l’experiment 2 en una carpeta nova dins `outputs/experiment_2/repeticions/`, prepara els diagnòstics i mostra els resultats d’aquella execució.
    """)
    return


@app.cell
def _(mo):
    regenerate = mo.ui.run_button(label="Tornar a entrenar i generar resultats")
    regenerate
    return (regenerate,)


@app.cell
def _(json, mo, regenerate, reproduce, root, table):
    _folder = reproduce(2, root) if regenerate.value else root / "outputs/experiment_2"
    output_dir = _folder / "analisi"
    mo.stop(not (output_dir / "manifest.json").is_file(),
            mo.md("Prem **Tornar a entrenar i generar resultats** per preparar aquesta anàlisi."))
    results_manifest = json.loads((output_dir / "manifest.json").read_text())
    selected_model = results_manifest["winner"]
    cv_scores = table(output_dir / "validacio.csv")
    test_scores = table(output_dir / "metriques.csv")
    test_rows = table(output_dir / "test.csv")
    forecast_rows = table(output_dir / "previsio.csv")
    importance_rows = table(output_dir / "importancies/total.csv")
    return cv_scores, forecast_rows, importance_rows, output_dir, results_manifest, selected_model, test_rows, test_scores


@app.cell(hide_code=True)
def _(mo, results_manifest):
    _quality = results_manifest["quality"]
    mo.md(f"""
    ## 2. Dades i comprovacions

    - **Botiga:** {_quality['store']} · **Productes:** {_quality['products']}
    - **Històric per al desenvolupament:** {_quality['first_date']} — {_quality['validation_end']} ({_quality['validation_days']} dies).
    - **Últim dia observat:** {_quality['observed_end']} ({_quality['observed_days']} dies en total).
    - S'han comprovat dies consecutius, absència de valors buits o negatius,
      productes sense duplicar i coincidència entre els dos fitxers de vendes
      en tot l'històric compartit, producte a producte.

    `sales_train_evaluation.csv` **ja conté** tot l'històric de
    `sales_train_validation.csv`, més 28 dies. No els concatenem.
    Conservem els zeros: són vendes zero, no dades absents.

    **Abast:** unitats dels productes disponibles a M5. No són ingressos en dòlars.
    """)
    return


@app.cell(hide_code=True)
def _(mo, output_dir):
    mo.vstack([
        mo.md("## 3. Exploració\n\nAquests gràfics fan servir només les dades anteriors al test final. Observem el patró setmanal i un canvi de nivell marcat a mitjan 2015, especialment a FOODS. Les dades no permeten establir la causa d'aquest salt."),
        mo.image(src=output_dir / "figures/01_exploracio.png"),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. Construcció del problema supervisat

    Per a cada dia objectiu empram calendari, cicles anuals i retards i mitjanes de vendes acabats almenys 28 dies abans. Si el bloc comença a $c$, l’últim retard per al dia $c+27$ consulta $y_{c-1}$.

    Sobre aquesta base provam els dies des de l’esdeveniment anterior i fins al següent, i la diferència entre la mitjana dels darrers 28 dies observats i la dels 28 anteriors. Per producte també provam el preu, el seu nivell relatiu, el canvi setmanal i els indicadors de preu desconegut. La variant conjunta incorpora tots els grups aplicables.

    La tendència es fixa a l’origen i mantenim l’últim preu conegut durant tot el bloc. A l’entrenament cada fila empra l’origen del seu bloc històric. Cada columna es calcula amb informació disponible quan es fa la previsió.
    """)
    return


@app.cell(hide_code=True)
def _(mo, results_manifest):
    mo.md(f"""
    ## 5. Validació temporal i models

    Comparem **{results_manifest['folds']} blocs de 28 dies**, sempre entrenant amb
    dates anteriors al bloc i ampliant l'històric. Reservem els últims 28 dies
    d’evaluation per a l’avaluació final descriptiva. Aquest període ja s’havia examinat durant la pràctica.

    1. **Repetir l'última setmana:** referència estacional.
    2. **Mitjana de quatre setmanes:** mitjana dels quatre valors recents del mateix dia de la setmana.
    3. **Ridge:** regressió lineal regularitzada, amb estandardització dins de cada entrenament.
    4. **Random Forest:** conjunt d'arbres, amb dues mides mínimes de fulla.
    5. **Gradient boosting:** arbres petits que corregeixen errors successivament.

    Seleccionem la parella de variant i model pel **MAE mitjà en validació**, en unitats/dia. RMSE penalitza
    més els errors grans; WAPE expressa l'error absolut com a percentatge del
    volum observat. MASE7 utilitza una escala setmanal calculada amb l'entrenament.
    No usem una divisió aleatòria ni escollim segons el test.
    """)
    return


@app.cell(hide_code=True)
def _(cv_scores, mo, output_dir, selected_model):
    mo.vstack([
        mo.md(f"## 6. Resultats de validació\n\nModel seleccionat: **{selected_model}**. Les barres d'error mostren la desviació entre blocs, no un interval de confiança."),
        mo.ui.table(cv_scores, selection=None),
        mo.image(src=output_dir / "figures/02_comparacio_models.png"),
    ])
    return


@app.cell(hide_code=True)
def _(mo, selected_model, test_scores):
    _chosen = next(r for r in test_scores if r["model"] == selected_model)
    _baseline = next(r for r in test_scores if r["model"] == "setmana_anterior")
    _improvement = 100 * (1 - float(_chosen["mae"]) / float(_baseline["mae"]))
    mo.md(f"""
    ## 7. Test final: comprovació sense tornar a seleccionar

    El model **{selected_model}**, ja escollit en validació, obté:

    - **MAE:** {float(_chosen['mae']):.1f} unitats/dia.
    - **WAPE:** {float(_chosen['wape_pct']):.2f}%.
    - **Reducció de MAE respecte de repetir la setmana:** {_improvement:.1f}%.

    Una reducció negativa indica empitjorament. La taula inclou el candidat
    escollit en validació de cada família; que una altra família funcioni millor
    en aquest test no és un motiu per canviar retrospectivament el guanyador.
    """)
    return


@app.cell
def _(mo, selected_model, test_scores):
    test_model = mo.ui.dropdown(
        options=[r["model"] for r in test_scores],
        value=selected_model,
        label="Model que vols inspeccionar al test",
    )
    test_model
    return (test_model,)


@app.cell
def _(date, mo, plt, test_model, test_rows, test_scores):
    _rows = [r for r in test_rows if r["model"] == test_model.value]
    _dates = [date.fromisoformat(r["date"]) for r in _rows]
    _fig, _ax = plt.subplots(figsize=(10, 4), layout="constrained")
    _ax.plot(_dates, [float(r["actual"]) for r in _rows], "o-", label="Observat", color="#242424")
    _ax.plot(_dates, [float(r["prediction"]) for r in _rows], "o-", label=test_model.value, color="#26837d")
    _ax.set(ylabel="Unitats venudes", title="28 dies predits a partir del mateix origen")
    _ax.legend()
    _fig.autofmt_xdate()
    mo.vstack([_fig, mo.ui.table(test_scores, selection=None)])
    return


@app.cell(hide_code=True)
def _(importance_rows, mo, output_dir):
    mo.vstack([
        mo.md("## 8. Diagnòstic\n\nCom varia l'error amb l'horitzó? Hi ha biaix? La importància per permutació es calcula en l'últim bloc de validació; amb només 28 observacions i variables correlacionades cal interpretar-la amb prudència."),
        mo.image(src=output_dir / "figures/05_errors_validacio.png"),
        mo.ui.table(importance_rows[:12], selection=None) if importance_rows else
        mo.md("El total s’ha predit amb una regla setmanal. Aquesta regla no té variables ajustades per calcular importàncies per permutació."),
    ])
    return


@app.cell(hide_code=True)
def _(forecast_rows, mo, output_dir, selected_model):
    mo.vstack([
        mo.md(f"""
        ## 9. Previsió dels següents 28 dies

        Reentrenem **{selected_model}** amb tot l'històric observat, mantenint els
        hiperparàmetres. Prediem del **{forecast_rows[0]['date']}** al
        **{forecast_rows[-1]['date']}**. És el futur respecte de M5, no respecte d'avui.
        No tenim les vendes reals d'aquest període per avaluar-lo.
        Les xifres decimals són unitats esperades i no inclouen intervals de predicció.
        """),
        mo.image(src=output_dir / "figures/04_previsio.png"),
        mo.ui.table(forecast_rows, selection=None),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 10. Conclusions del model agregat

    Al total, el boosting amb distància als esdeveniments guanya en validació. Al test, el seu MAE supera el de repetir l’última setmana. El rendiment depèn del període, fins i tot mantenint fixos el model i l’horitzó.

    Les vendes poden estar limitades per l’estoc. Els resultats descriuen CA_2 i el test cobreix 28 dies. Guardam les taules, les figures i els diagnòstics a `outputs/experiment_2/analisi/`.

    Referència metodològica: [scikit-learn: variables retardades i validació temporal](https://scikit-learn.org/stable/auto_examples/applications/plot_time_series_lagged_features.html).
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 11. Predicció separada per producte

    Ara prediem cada producte individualment i comparem els seus errors.
    Ridge, Random Forest i boosting comparteixen l'aprenentatge entre productes,
    amb retards, mitjanes i freqüències de zeros propis de cada producte, calendari, departament i el grup de variables de la variant escollida. No són 3.049 models independents.

    Cada model supervisat s'entrena amb 32 dates mostrejades per producte i bloc,
    sempre anteriors a la predicció. S'avaluen **tots** els productes i dies dels 12 blocs.
    La parella de variant i model, o una de les dues referències, es tria per separat per a cada producte segons el MAE de validació.
    El període final és el mateix que hem vist al total: serveix per comparar nivells,
    però ja no és un període completament desconegut durant tot el desenvolupament.
    """)
    return


@app.cell
def _(output_dir, results_manifest, table):
    from ca2_forecast.analisi.lectura import product_detail, product_summary
    from ca2_forecast.product_reporting import product_importance_figure, product_test_figure

    products_summary = product_summary(output_dir)
    summaries_by_item = {row["item_id"]: row for row in products_summary}
    product_levels = table(output_dir / "nivells.csv")
    products_manifest = dict(importance_dates=results_manifest["importance_dates"], importance_repeats=3)
    return product_detail, product_importance_figure, product_levels, product_test_figure, products_manifest, products_summary, summaries_by_item


@app.cell(hide_code=True)
def _(mo, output_dir, products_summary):
    mo.vstack([
        mo.md("### Resum de tots els productes\n\nPots ordenar i cercar a la taula. El MAE s'expressa en unitats/producte/dia. Un error absolut petit en un producte que ven molt poc pot representar un percentatge alt."),
        mo.ui.table(products_summary, selection=None, page_size=10),
        mo.image(src=output_dir / "figures/comparacio_productes.png"),
    ])
    return


@app.cell
def _(mo, products_summary):
    _options = [r["item_id"] for r in products_summary]
    _first = max(products_summary, key=lambda r:r["mean_units_development"])
    _others = [r for r in products_summary if r["category"] != _first["category"]]
    _second = max(_others or products_summary, key=lambda r:r["mean_units_development"])
    product_a = mo.ui.dropdown(options=_options, value=_first["item_id"], searchable=True, full_width=True, label="Producte A")
    product_b = mo.ui.dropdown(options=_options, value=_second["item_id"], searchable=True, full_width=True, label="Producte B")
    product_comparison_model = mo.ui.dropdown(
        options=[f"{variant} · {model}" for variant in ("esdeveniments", "tendencia", "preus", "conjunt")
                 for model in ("ridge_global", "random_forest_global", "boosting_global")],
        value="conjunt · boosting_global", label="Variant i model supervisat per als dos productes",
    )
    relative_importance = mo.ui.checkbox(value=True, label="Comparar importància relativa (% del MAE original)")
    mo.vstack([mo.hstack([product_a, product_b]), product_comparison_model, relative_importance])
    return product_a, product_b, product_comparison_model, relative_importance


@app.cell
def _(output_dir, product_a, product_b, product_comparison_model, product_detail, results_manifest, summaries_by_item):
    detail_a, detail_b = [product_detail(output_dir, summaries_by_item[item], product_comparison_model.value, results_manifest)
                          for item in (product_a.value, product_b.value)]
    return detail_a, detail_b


@app.cell(hide_code=True)
def _(detail_a, detail_b, mo):
    _tables = []
    for _detail in (detail_a, detail_b):
        _cv = {r["model"]:r["mae"] for r in _detail["cv_metrics"]}
        _rows = [{"model": r["model"], "selected_in_validation": r["model"] == _detail["summary"]["selected_model"],
                  "validation_mae": _cv[r["model"]], "test_mae": r["mae"],
                  "test_rmse": r["rmse"], "test_wape_pct": r["wape_pct"], "test_mase7": r["mase7"]}
                 for r in _detail["test_metrics"]]
        _tables.append(mo.vstack([
            mo.md(f"**{_detail['summary']['item_id']}** · {_detail['summary']['category']} · Model triat: **{_detail['summary']['selected_model']}**"),
            mo.ui.table(_rows, selection=None),
        ]))
    mo.vstack([
        mo.md("### Errors de cada producte\n\nEl model triat es determina per validació, no pel mínim error al test. WAPE queda sense definir si no hi ha vendes al període; MASE7, si l'escala setmanal és zero."),
        *_tables,
    ])
    return


@app.cell
def _(detail_a, detail_b, product_comparison_model, product_test_figure):
    product_test_figure((detail_a, detail_b), product_comparison_model.value)
    return


@app.cell(hide_code=True)
def _(mo, products_manifest):
    mo.md(f"""
    ### Importància de les variables per producte

    Mesurem quant augmenta el MAE quan desordenem una variable entre els dies
    **del mateix producte**, en validació ({products_manifest['importance_dates'][0]} — {products_manifest['importance_dates'][1]}).
    Ho repetim {products_manifest['importance_repeats']} vegades per a cada variable dels tres models supervisats.
    Un valor positiu indica empitjorament; un de negatiu pot reflectir soroll o una variable perjudicial. Les variables de preu i de tendència que es mantenen constants durant el bloc poden tenir importància local zero.

    El percentatge és respecte del MAE original del model/producte en aquest bloc,
    per comparar productes de volums diferents. Si aquest MAE és zero, el percentatge
    no està definit. Desmarca l'opció per veure unitats/dia.

    Les variables constants dins del producte, com el departament, tenen importància
    **local** zero, encara que puguin ajudar el model global. Amb 28 dies i variables
    correlacionades, aquestes importàncies són exploratòries i no indiquen causalitat.
    """)
    return


@app.cell
def _(
    detail_a,
    detail_b,
    mo,
    product_comparison_model,
    product_importance_figure,
    relative_importance,
):
    _fig, _comparison_rows = product_importance_figure(
        (detail_a, detail_b), product_comparison_model.value, relative_importance.value,
    )
    mo.vstack([_fig, mo.ui.table(_comparison_rows, selection=None)])
    return


@app.cell(hide_code=True)
def _(detail_a, detail_b, mo):
    _a_model = detail_a["summary"]["selected_model"]
    _b_model = detail_b["summary"]["selected_model"]
    _rows = [{"date": d, "producte_A": detail_a["summary"]["item_id"],
              "forecast_A": detail_a["forecast_predictions"][_a_model][i],
              "producte_B": detail_b["summary"]["item_id"],
              "forecast_B": detail_b["forecast_predictions"][_b_model][i]}
             for i, d in enumerate(detail_a["forecast_dates"])]
    mo.vstack([
        mo.md(f"### Previsió futura dels dos productes\n\nCada producte fa servir el seu mètode triat en validació: **{_a_model}** i **{_b_model}**, respectivament. S'han reentrenat amb tot l'històric observat. No tenim els valors reals d'aquest període."),
        mo.ui.table(_rows, selection=None),
    ])
    return


@app.cell(hide_code=True)
def _(mo, product_levels):
    mo.vstack([
        mo.md("### Productes individuals i suma de productes\n\nL'error absolut dels productes es calcula abans de sumar. L'error del total es calcula després de sumar i pot ser més petit perquè les sobreestimacions i les infraestimacions es compensen. Les files `total_directe` són els models originals del total. `seleccio_per_producte` combina el mètode triat en validació per a cada producte."),
        mo.ui.table(product_levels, selection=None),
        mo.md("Resultats complets: `outputs/experiment_2/`. Les importàncies de les referències no estan definides; es mostren les dels models supervisats sense presentar-les com si expliquessin una referència que hagi guanyat."),
    ])
    return


if __name__ == "__main__":
    app.run()
