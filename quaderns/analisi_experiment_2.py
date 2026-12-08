import marimo

__generated_with = "0.24.2"
app = marimo.App(width="medium", app_title="Anàlisi de les prediccions")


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
def _():
    from datetime import date
    from pathlib import Path
    import sys

    root = Path(__file__).resolve().parents[1]
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    import marimo as mo
    import numpy as np
    from ca2_forecast.analisi.experiment_2 import (
        diagnostic_selectors,
        figura_canvis_per_producte,
        figura_reduccio_total,
        model_label,
        product_importance_details,
        product_selectors,
        rank_product_gains,
        read_results,
        show_feature,
        show_model,
    )
    from ca2_forecast.analisi.lectura import table
    from ca2_forecast.analisi.prepara import reproduce
    from ca2_forecast.product_reporting import product_importance_figure, product_test_figure
    from ca2_forecast.reporting import plt

    return (
        date, diagnostic_selectors, figura_canvis_per_producte, figura_reduccio_total,
        mo, model_label, np, plt, product_importance_details, product_importance_figure,
        product_selectors, product_test_figure, rank_product_gains, read_results, reproduce, root, show_feature, show_model, table,
    )


@app.cell
def _(mo):
    regenerate = mo.ui.run_button(label="Tornar a entrenar i generar resultats")
    regenerate
    return (regenerate,)


@app.cell
def _(mo, read_results, regenerate, reproduce, root):
    _folder = reproduce(2, root) if regenerate.value else root / "outputs/experiment_2"
    output_dir = _folder / "analisi"
    mo.stop(not (output_dir / "manifest.json").is_file(),
            mo.md("Prem **Tornar a entrenar i generar resultats** per preparar aquesta anàlisi."))
    results_manifest, cv_scores, test_scores, test_rows, forecast_rows, importance_rows = read_results(output_dir)
    selected_model = results_manifest["winner"]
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
def _(mo, plt):
    _fig, _ax = plt.subplots(figsize=(8, 2.3), layout="constrained")
    _ax.barh(0, 28, left=-56, height=0.4, color="#526e89")
    _ax.barh(0, 28, left=-28, height=0.4, color="#26837d")
    _ax.barh(0, 28, left=0, height=0.4, color="#e4edf4")
    for _position, _label, _color in (
        (-42, "28 dies\nprecedents", "white"),
        (-14, "28 dies\nrecents", "white"),
        (14, "Bloc predit\nde 28 dies", "#24394d"),
    ):
        _ax.text(_position, 0, _label, ha="center", va="center", color=_color, weight="bold")
    _ax.axvline(0, color="#24394d", linewidth=1)
    _ax.set(xlim=(-57, 29), ylim=(-0.4, 0.4), yticks=[], xticks=[0], xticklabels=["Inici de la previsió"])
    _ax.spines[:].set_visible(False)
    _ax.tick_params(axis="x", length=0)
    mo.vstack([
        mo.md("## 4. Construcció de les variables de predicció (feature engineering)\n\n"
              "Cada fila descriu el dia que volem predir i, en el model per producte, "
              "l’article corresponent. La variable objectiu són les unitats venudes aquell dia."),
        _fig,
        mo.md(r"""

    La tendència és la mitjana del tram verd menys la mitjana del tram blau fosc.

    **Calendari i estacionalitat.** Fem servir un indicador binari per a cada dia de la
    setmana, el dia del mes i els indicadors d’inici i final de mes. Això permet recollir,
    per exemple, el patró del cap de setmana. `snap_CA` marca els dies que el calendari M5
    associa al programa d’ajuda alimentària SNAP a Califòrnia. Per representar
    l’estacionalitat anual, transformem el dia de l’any en tres parells de sinus i cosinus,
    de manera que finals de desembre i principis de gener queden propers en el cicle.
    `trend_years` mesura els anys transcorreguts des del primer dia de la sèrie i permet
    representar canvis de nivell al llarg del temps.

    **Retards de vendes.** Per predir el dia $t$, donem al model les vendes dels dies
    $t-28$, $t-35$, $t-42$, $t-49$, $t-56$, $t-364$ i $t-371$. Són múltiples de 7 i,
    per tant, sempre corresponen al mateix dia de la setmana. Els de 364 i 371 dies
    recuperen dies comparables de l’any anterior, a 52 i 53 setmanes de distància.

    **Nivell i variabilitat de les vendes.** Calculem la mitjana i la desviació estàndard
    en finestres de 7, 28 i 56 dies que acaben el dia $t-28$, inclòs. La mitjana dona
    el nivell de vendes i la desviació indica quant varien d’un dia a l’altre. També
    fem la mitjana dels retards de 28, 35, 42 i 49 dies. Per predir un dissabte, aquesta
    variable resumeix quatre dissabtes consecutius disponibles almenys 28 dies abans.

    **Tendència i ritme recent.** Calculem la mitjana dels 28 dies just abans del bloc i
    li restem la mitjana dels 28 dies precedents per veure si les vendes han pujat o baixat.
    També resumim l’activitat del producte amb mitjanes dels últims 7, 14, 28 i 56 dies,
    la proporció de dies amb venda en 14, 28 i 56 dies i els dies des de l’última venda,
    amb un màxim de 365. Per exemple, si volem predir un dissabte, fem servir les vendes
    de l’últim dissabte abans del bloc i la mitjana dels quatre dissabtes anteriors al bloc.

    **Departament i dies sense vendes.** Calculem la proporció de dies amb zero vendes
    en les finestres de 28 i 56 dies que acaben a $t-28$. Per exemple, si en 21 dels 28 dies
    un article no es ven, el seu valor és $21/28=0{,}75$. Això ajuda a distingir un article
    que ven regularment d’un que només ven de tant en tant. Afegim un indicador
    binari per a cadascun dels set departaments perquè el model compartit pugui aprendre
    patrons comuns entre articles del mateix departament.

    **Preu del producte.** Fem servir l’últim preu setmanal conegut, el quocient respecte de
    la mediana històrica i el canvi percentual respecte de set dies abans. Això indica si el
    producte és més car o barat del que és habitual. Afegim indicadors quan falta el preu.

    `tendencia_preus` combina tendència i preus a la comparació del total.
    `tendencia_recent` combina tendència i activitat recent, i participa en la selecció per producte.

    **Informació disponible a l’inici del bloc.** Si el bloc comença el dia $c$, fins i tot
    per predir-ne l’últim dia ($c+27$), el retard de 28 dies consulta com a màxim $y_{c-1}$.
    La tendència i les finestres d’activitat recent es calculen amb vendes anteriors al bloc,
    i mantenim l’últim preu conegut durant els 28 dies. En entrenament, cada fila segueix
    la mateixa regla a partir de l’inici del seu bloc històric.
    """),
    ])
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
    4. **Random Forest:** combina diversos arbres de decisió. Provem dues mides mínimes de fulla.
    5. **Gradient boosting:** arbres petits que corregeixen errors successivament. El model comparteix l’aprenentatge entre productes i estima les vendes diàries de cadascun.

    Seleccionem la parella de variant i model pel **MAE mitjà en validació**, en unitats/dia. RMSE penalitza
    més els errors grans; WAPE expressa l'error absolut com a percentatge del
    volum observat.
    No usem una divisió aleatòria ni escollim segons el test.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Què hem canviat al gradient boosting

    1. **Més exemples d’entrenament.** Fem servir `HistGradientBoostingRegressor` amb pèrdua
       de Poisson, 160 iteracions i fins a 15 fulles per arbre. Passem de 32 a 96 dates
       mostrejades per producte per entrenar cada bloc i fem servir les mateixes dates per
       comparar les variants. Cada variant entrena un únic model per als 3.049 productes.
    2. **Ajust per departament i dia de la setmana.** Per exemple, sumem les vendes de tots els
       productes d’un departament i calculem la mediana dels quatre dissabtes observats just
       abans del bloc i la mediana dels quatre dissabtes previstos. Multipliquem totes les
       previsions de dissabte d’aquell departament per l’arrel quadrada del quocient entre la
       mediana observada i la prevista. Així corregim parcialment el nivell i conservem les
       proporcions entre articles. Si la mediana prevista és zero, el factor és 1.
    3. **Arrodoniment a `tendencia_recent`.** Per a cada producte i setmana, primer arrodonim
       les previsions diàries a la baixa. Repartim les unitats que falten entre els dies amb
       les fraccions més grans perquè la suma coincideixi amb el total setmanal arrodonit.
    4. **Total de la botiga.** Sumem les previsions ajustades de tots els productes per a cada
       dia.

    Amb la variant `preus`, una prova compara aquests canvis pas a pas. Les xifres són el MAE
    del total de la botiga, en unitats/dia.

    | Període | 32 dates | 96 dates | 96 dates amb ajust |
    | --- | ---: | ---: | ---: |
    | Validació (12 blocs) | 389,35 | 381,59 | 347,14 |
    | Test final (28 dies) | 365,83 | 411,70 | 385,70 |

    L’ajust redueix l’error respecte de les 96 dates soles en tots dos períodes. Al test,
    la configuració de 32 dates obté el MAE més baix d’aquesta prova.
    """)
    return


@app.cell(hide_code=True)
def _(cv_scores, mo, plt, selected_model):
    _fig, _ax = plt.subplots(figsize=(9, max(3, 0.45 * len(cv_scores))), layout="constrained")
    _ordered = sorted(cv_scores, key=lambda row: float(row["mae_mean"]), reverse=True)
    _ax.barh([r["model"] for r in _ordered], [float(r["mae_mean"]) for r in _ordered],
             xerr=[float(r["mae_std"]) for r in _ordered], capsize=3,
             color=["#26837d" if r["model"] == selected_model else "#9bb6ce" for r in _ordered])
    _ax.set_xlabel("Error absolut mitjà (unitats/dia)")
    mo.vstack([
        mo.md(f"## 6. Resultats de validació\n\n**{selected_model}** obté el MAE més baix. Cada barra mostra el MAE del total diari i la desviació entre els 12 blocs."),
        mo.ui.table([{key: value for key, value in row.items() if key != "mase7_mean"}
                     for row in cv_scores], selection=None),
        _fig,
    ])
    return


@app.cell(hide_code=True)
def _(cv_scores, mo, products_summary, test_scores):
    _rows = []
    _test = {r["model"]: float(r["mae"]) for r in test_scores}
    for _r in cv_scores:
        _model = _r["model"]
        if _model.endswith(" · boosting_setmanal"):
            _key = f"cv_mae_{_model}"
            _product_mae = None
            if _key in products_summary[0]:
                _product_mae = round(sum(p[_key] for p in products_summary) / len(products_summary), 4)
            _rows.append({
                "Variant": _model.split(" · ")[0],
                "MAE total en validació": round(float(_r["mae_mean"]), 4),
                "MAE mitjà per producte en validació": _product_mae,
                "MAE total al test": round(_test[_model], 2),
            })
    mo.vstack([
        mo.md("### Quin grup de variables ajuda més el boosting setmanal?\n\nLes variants comparteixen les dates d’entrenament, els 12 blocs de validació i l’ajust per departament. El MAE del total compara les vendes diàries de tota la botiga. El MAE per producte dona el mateix pes a cada producte. Els valors buits corresponen a variants que competeixen al total."),
        mo.ui.table(_rows, selection=None),
        mo.md(f"Les dues primeres variants, **{_rows[0]['Variant']}** i **{_rows[1]['Variant']}**, estan separades per **{_rows[1]['MAE total en validació'] - _rows[0]['MAE total en validació']:.4f} unitats/dia** de MAE del total en validació."),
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

    La taula compara les variants mostrades del boosting amb les referències i els altres models disponibles.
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
    _table = [{key: value for key, value in row.items() if key != "mase7"} for row in test_scores]
    mo.vstack([_fig, mo.ui.table(_table, selection=None)])
    return


@app.cell(hide_code=True)
def _(mo, output_dir):
    mo.vstack([
        mo.md("## 8. Diagnòstic\n\nCom varia l'error amb l'horitzó? Hi ha biaix?"),
        mo.image(src=output_dir / "figures/05_errors_validacio.png"),
    ])
    return


@app.cell(hide_code=True)
def _(importance_rows, mo, plt, selected_model):
    mo.stop(not importance_rows, mo.md("El mètode seleccionat per al total no té importàncies per permutació disponibles."))
    _top = sorted(importance_rows, key=lambda row: float(row["augment_mae"]), reverse=True)[:12]
    _fig, _ax = plt.subplots(figsize=(9, 5), layout="constrained")
    _ax.barh([r["variable"] for r in _top], [float(r["augment_mae"]) for r in _top],
             xerr=[float(r["desviacio"]) for r in _top], capsize=3, color="#26837d")
    _ax.invert_yaxis()
    _ax.set_xlabel("Augment del MAE del total de la botiga (unitats/dia)")
    _method = (
        "Barregem els valors d’una variable entre els dies de cada producte, tornem a aplicar "
        "l’ajust setmanal i sumem les previsions de tots els productes per a cada dia."
        if selected_model.endswith("boosting_setmanal") else
        "Barregem els valors d’una variable entre els dies i tornem a predir el total diari."
    )
    mo.vstack([
        mo.md(f"### Importància de les variables per al total de la botiga\n\n"
              f"Model: **{selected_model}**. {_method} Comparem el MAE resultant amb el MAE original "
              "als 28 dies de l’últim bloc de validació. El gràfic mostra les 12 variables que més "
              "fan augmentar l’error. Les barres d’error indiquen la desviació entre permutacions."),
        _fig,
        mo.ui.table(_top, selection=None),
    ])
    return


@app.cell(hide_code=True)
def _(mo, output_dir, table):
    validation_days = table(output_dir / "validacio_diaria.csv")
    _starts = [r["date"] for r in validation_days if int(r["horizon"]) == 1]
    validation_block = mo.ui.dropdown(options=_starts, value=_starts[0], label="Inici del bloc de validació")
    mo.vstack([mo.md("### Vendes observades i previstes durant el bloc"), validation_block])
    return validation_block, validation_days


@app.cell(hide_code=True)
def _(date, plt, selected_model, validation_block, validation_days):
    _start = next(i for i, r in enumerate(validation_days) if r["date"] == validation_block.value)
    _rows = validation_days[_start:_start + 28]
    _dates = [date.fromisoformat(r["date"]) for r in _rows]
    _fig, _ax = plt.subplots(figsize=(9, 3.5), layout="constrained")
    _ax.plot(_dates, [float(r["actual"]) for r in _rows], color="#242424", label="Observat")
    _ax.plot(_dates, [float(r["prediction"]) for r in _rows], color="#26837d", label=selected_model)
    _ax.set(ylabel="Unitats/dia")
    _ax.legend()
    _fig.autofmt_xdate()
    _fig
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
def _(mo, selected_model, test_scores):
    _scores = {r["model"]: float(r["mae"]) for r in test_scores}
    mo.md(f"""
    ## 10. Conclusions del model agregat

    Al total, **{selected_model}** guanya en validació. Al test final obté un MAE de **{_scores[selected_model]:.2f} unitats/dia**. Repetir l’última setmana dona {_scores['setmana_anterior']:.2f} i la mitjana de quatre setmanes dona {_scores['mitjana_4_setmanes']:.2f}.

    Les vendes poden estar limitades per l’estoc. Els resultats descriuen CA_2 i el test cobreix 28 dies. Guardam les taules, les figures i els diagnòstics a `outputs/experiment_2/analisi/`.

    Referència metodològica: [scikit-learn: variables retardades i validació temporal](https://scikit-learn.org/stable/auto_examples/applications/plot_time_series_lagged_features.html).
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 11. Predicció separada per producte

    Per a cada producte, comparem els models i examinem les vendes observades i previstes.
    Ridge, Random Forest i boosting comparteixen l'aprenentatge entre productes,
    amb retards, mitjanes i freqüències de zeros propis de cada producte, calendari, departament i el grup de variables de la variant escollida. No són 3.049 models independents.

    Ridge i Random Forest fan servir 32 dates per producte i bloc. El boosting setmanal en fa servir 96,
    sempre anteriors a la predicció. S'avaluen **tots** els productes i dies dels 12 blocs.
    La variant `tendencia_recent` resumeix les vendes just abans de començar el bloc, incloent-hi
    la freqüència i els dies des de l'última venda. Arrodoneix les previsions diàries mantenint
    el volum arrodonit de cada producte i setmana.
    Comparem les variants de tendència, preus i conjunt amb Ridge, Random Forest i boosting.
    El boosting també prova `tendencia_recent`. Amb les dues referències setmanals, són 12 candidats.
    Cada producte es queda amb el candidat amb menys MAE de validació.
    El període final és el mateix que hem vist al total: serveix per comparar nivells,
    però ja no és un període completament desconegut durant tot el desenvolupament.
    """)
    return


@app.cell
def _(output_dir, results_manifest, show_model, table):
    from ca2_forecast.analisi.lectura import product_summary

    products_summary = product_summary(output_dir)
    summaries_by_item = {row["item_id"]: row for row in products_summary}
    product_levels = [r for r in table(output_dir / "nivells.csv") if show_model(r["model"])]
    products_manifest = dict(importance_dates=results_manifest["importance_dates"], importance_repeats=3)
    return (
        product_levels,
        products_manifest,
        products_summary,
        summaries_by_item,
    )


@app.cell(hide_code=True)
def _(mo, root, table):
    _data = root / "outputs/experiment_2/analisi/actualitzacio_setmanal_productes.csv"
    mo.stop(not _data.is_file())
    _rows = table(_data)
    _methods = {"fixa": "Previsió de 28 dies emesa de cop", "setmanal": "Actualització cada 7 dies"}
    _cv = {method: {r["inici"]: float(r["wape_pct"]) for r in _rows
                    if r["metode"] == method and r["fase"] == "validacio"} for method in _methods}
    _summary = []
    for _method, _name in _methods.items():
        _test = next(r for r in _rows if r["metode"] == _method and r["fase"] == "test")
        _summary.append({
            "Previsió": _name,
            "WAPE mitjà dels blocs de validació (%)": round(sum(_cv[_method].values()) / len(_cv[_method]), 2),
            "WAPE del test (%)": round(float(_test["wape_pct"]), 2),
            "MAE del test (unitats/producte/dia)": round(float(_test["mae"]), 3),
        })
    _wins = sum(_cv["setmanal"][day] < score for day, score in _cv["fixa"].items())
    mo.vstack([
        mo.md("""
        ### Simulació d’actualització cada 7 dies

        Comparem el mateix boosting `tendencia_recent` aplicat als 3.049 productes.
        En la simulació, el model s’entrena a l’inici de cada bloc de 28 dies.
        A l’inici de cada setmana es recalculen les variables i es prediuen els set dies
        següents amb les vendes observades fins aleshores. El WAPE continua sent diari per
        producte. La previsió principal del quadern s’emet de cop per als 28 dies.
        """),
        mo.ui.table(_summary, selection=None),
        mo.md(f"L’actualització setmanal redueix el WAPE en **{_wins} dels {len(_cv['fixa'])} blocs de validació**."),
    ])
    return


@app.cell(hide_code=True)
def _(mo, model_label, products_summary, show_feature, show_model):
    _rows = []
    for _summary in products_summary:
        _row = {key: value for key, value in _summary.items()
                if not key.startswith("cv_mae_") or show_model(key.removeprefix("cv_mae_"))}
        for _key in ("selected_model", "best_learned_model"):
            _row[_key] = model_label(_row[_key])
        if not show_feature(_row["top_feature_learned"]):
            _row["top_feature_learned"] = ""
        _rows.append(_row)
    mo.vstack([
        mo.md("### Resum de tots els productes\n\nPots ordenar i cercar a la taula. El MAE s'expressa en unitats/producte/dia. Un error absolut petit en un producte que ven molt poc pot representar un percentatge alt."),
        mo.ui.table(_rows, selection=None, page_size=10),
    ])
    return


@app.cell(hide_code=True)
def _(mo, product_selectors, products_summary):
    product, comparison_product = product_selectors(products_summary)
    mo.vstack([
        mo.md("### Comparador de productes"),
        mo.hstack([product, comparison_product], widths="equal"),
    ])
    return comparison_product, product


@app.cell(hide_code=True)
def _(diagnostic_selectors, mo, product, summaries_by_item):
    diagnostic_model, relative_importance = diagnostic_selectors(summaries_by_item[product.value])
    mo.vstack([diagnostic_model, relative_importance])
    return diagnostic_model, relative_importance


@app.cell
def _(comparison_product, diagnostic_model, output_dir, product, product_importance_details,
      results_manifest, summaries_by_item):
    importance_details = product_importance_details(
        output_dir, (product.value, comparison_product.value), diagnostic_model.value,
        summaries_by_item, results_manifest,
    )
    detail = importance_details[0]
    return detail, importance_details


@app.cell(hide_code=True)
def _(detail, mo, model_label, show_model):
    _summary = detail["summary"]
    _cv = {r["model"]: r["mae"] for r in detail["cv_metrics"]}
    _rows = [{"Model": r["model"], "Triat en validació": r["model"] == _summary["selected_model"],
              "MAE validació": _cv[r["model"]], "MAE test": r["mae"],
              "RMSE test": r["rmse"], "WAPE test (%)": r["wape_pct"],
              "Biaix test": r["bias"]}
             for r in detail["test_metrics"] if show_model(r["model"])]
    mo.vstack([
        mo.md(f"### Errors de {_summary['item_id']} · {_summary['category']}\n\n"
              f"Model triat als 12 blocs de validació: **{model_label(_summary['selected_model'])}**. "
              "Les columnes de test mostren l’error als 28 dies finals. El WAPE queda sense definir si no hi ha vendes durant el test."),
        mo.ui.table(_rows, selection=None),
    ])
    return


@app.cell
def _(detail, diagnostic_model, product_test_figure):
    product_test_figure([detail], diagnostic_model.value)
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
    diagnostic_model,
    importance_details,
    mo,
    product_importance_figure,
    relative_importance,
):
    _fig, _comparison_rows = product_importance_figure(
        importance_details, diagnostic_model.value, relative_importance.value,
    )
    _table = mo.ui.table(_comparison_rows, selection=None)
    if len(importance_details) == 2:
        _first, _second = [item["summary"]["item_id"] for item in importance_details]
        _table = mo.vstack([mo.md(f"A correspon a `{_first}` i B a `{_second}`."), _table])
    mo.vstack([_fig, mo.accordion({"Detall de la permutació": _table})])
    return


@app.cell(hide_code=True)
def _(detail, mo, model_label):
    _model = detail["summary"]["selected_model"]
    _rows = [{"Data": d, "Unitats previstes": units} for d, units in
             zip(detail["forecast_dates"], detail["forecast_predictions"][_model])]
    mo.vstack([
        mo.md(f"### Previsió de {detail['summary']['item_id']}\n\n"
              f"Previsió per als 28 dies següents amb el mètode triat en validació (**{model_label(_model)}**), reentrenat amb tot l’històric observat."),
        mo.ui.table(_rows, selection=None),
    ])
    return


@app.cell(hide_code=True)
def _(mo, product_levels):
    mo.vstack([
        mo.md("### Productes individuals i suma de productes\n\nL'error absolut dels productes es calcula abans de sumar. L'error del total es calcula després de sumar i pot ser més petit perquè les sobreestimacions i les infraestimacions es compensen. Les variants de `boosting_setmanal` que competeixen per producte donen l’error a tots dos nivells. Les files `total_suma` mostren el resultat agregat de variants que competeixen al total. Les files `total_directe` corresponen als mètodes aplicats directament a la sèrie de la botiga. `seleccio_per_producte` combina el mètode triat en validació per a cada producte."),
        mo.ui.table(product_levels, selection=None),
        mo.md("Resultats complets: `outputs/experiment_2/`. Les importàncies de les referències no estan definides; es mostren les dels models supervisats sense presentar-les com si expliquessin una referència que hagi guanyat."),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    revenue_period = mo.ui.dropdown(["Validació", "Test final"], value="Validació", label="Període")
    mo.vstack([mo.md("## 12. Quin valor té l’error de previsió de les vendes totals?"), revenue_period])
    return (revenue_period,)


@app.cell(hide_code=True)
def _(
    figura_reduccio_total,
    mo,
    output_dir,
    results_manifest,
    revenue_period,
    show_model,
    table,
):
    _validation = revenue_period.value == "Validació"
    _days_per_block = len(results_manifest["test_dates"])
    _blocks = results_manifest["folds"] if _validation else 1
    _dies = _days_per_block * _blocks
    _path = output_dir / ("error_ingressos_validacio.csv" if _validation else "error_ingressos.csv")
    _scores = [r for r in table(_path) if show_model(r["model"])]
    _rows = [{
        "Model": r["model"],
        "MAE (€/dia)": round(float(r["mae_eur_day"]), 2),
        "Reducció (€/dia)": round(float(r["improvement_eur_day"]), 2),
        f"Error acumulat en {_dies} dies (€)": round(_dies * float(r["mae_eur_day"]), 2),
        "Reducció mitjana per bloc de 28 dies (€)": round(_days_per_block * float(r["improvement_eur_day"]), 2),
        f"Reducció acumulada en {_dies} dies (€)": round(_dies * float(r["improvement_eur_day"]), 2),
        "Reducció (%)": round(float(r["improvement_pct"]), 2) if r["improvement_pct"] else None,
    } for r in _scores]
    mo.vstack([
        mo.md(f"""### {revenue_period.value} · {_dies} dies

        El preu mitjà ponderat és de **{float(_scores[0]['weighted_price_eur']):.4f} €/unitat**.
        Per obtenir-lo, dividim els ingressos observats de tota la botiga durant el període seleccionat pel nombre
        total d’unitats venudes en aquests {_dies} dies. Així, un article venut cent vegades pesa cent vegades més
        que un article venut una sola vegada. Fem servir aquest preu per valorar els resultats un cop observades les vendes.

        Cada dia comparem les unitats totals previstes amb les observades. Multipliquem l’error absolut
        pel mateix preu ponderat per a tots els models, tant els que prediuen el total directament com el
        boosting setmanal, que suma les previsions dels productes. El rànquing coincideix amb el del MAE en unitats.

        Per obtenir la reducció acumulada, multipliquem la reducció diària pels {_dies} dies del període. Una barra de +100 indica que el model redueix
        la suma dels errors absoluts diaris en 100 € durant el període
        respecte de repetir la setmana anterior. Una barra negativa indica que l’error augmenta.
        Per estimar un estalvi real caldrien costos d’estoc, marges i decisions de compra.

        Els preus de M5 són en dòlars. Per comparar tots els dies amb el mateix criteri, fem servir
        el canvi del 20 de maig de 2016, últim dia hàbil del test: **1 € = 1,1219 USD**.
        [Tipus de canvi del BCE](https://data.ecb.europa.eu/data/datasets/EXR/EXR.D.USD.EUR.SP00.A)
        """),
        mo.md(f"Productes i dies amb preu disponible: **{_scores[0]['priced_item_days']} de {_scores[0]['total_item_days']}** parelles producte-dia."),
        figura_reduccio_total(_scores, _dies), mo.ui.table(_rows, selection=None),
    ])
    return


@app.cell(hide_code=True)
def _(figura_canvis_per_producte, mo, model_label, np, output_dir, rank_product_gains, results_manifest, table):
    _path = output_dir / "error_ingressos_productes.csv"
    mo.stop(not _path.is_file())
    _scores = table(_path)
    _ranked = rank_product_gains(_scores)
    mo.stop(not _ranked)
    _period = len(results_manifest["test_dates"])
    _fig, _changes = figura_canvis_per_producte(_ranked, _period)
    _wins = _changes[_changes > 0]
    _losses = _changes[_changes < 0]
    _ties = len(_changes) - len(_wins) - len(_losses)
    _baseline = sum(float(row["error_setmana_anterior_eur"]) for row in _ranked)
    _selected = sum(float(row["error_model_eur"]) for row in _ranked)
    _net = _baseline - _selected
    _relative = f" ({100 * _net / _baseline:.2f}%)".replace(".", ",") if _baseline else ""
    _priced = sum(int(row["dies_amb_preu"]) for row in _scores)
    _all = sum(int(row["dies_test"]) for row in _scores)

    def _format_eur(value):
        return f"{value:,.2f}".replace(",", " ").replace(".", ",") + " €"

    _rows = [{
        "Producte": row["producte"],
        "Reducció (€)": round(float(row["reduccio_eur"]), 2),
        "Error amb la setmana anterior (€)": round(float(row["error_setmana_anterior_eur"]), 2),
        "Error amb el model triat (€)": round(float(row["error_model_eur"]), 2),
        "Model triat": model_label(row["model"]),
        "Dies amb preu": int(row["dies_amb_preu"]),
    } for row in _ranked]
    mo.vstack([
        mo.md(f"""
        ## 13. Quant error evitem en euros per producte?

        En {_period} dies, repetir l’última setmana observada dona un error valorat en
        **{_format_eur(_baseline)}**. Amb el model triat per a cada producte, el valor de
        l’error és de **{_format_eur(_selected)}**. La reducció neta és de
        **{_format_eur(_net)}{_relative}**, amb una mediana de **{_format_eur(np.median(_changes))}**
        per producte durant tot el test.

        Dels {len(_ranked):,} productes amb preu disponible,
        **{len(_wins):,} milloren**, **{len(_losses):,} empitjoren** i **{_ties:,} empaten**.
        L’histograma mostra els productes amb algun canvi. El gràfic de barres destaca
        els que més canvien en euros.

        Multipliquem l’error absolut de cada producte i dia pel seu preu observat. Fem servir
        el mateix tipus de canvi que a la secció anterior. Hi ha preu disponible per a
        {_priced:,} de {_all:,} parelles producte-dia. Els euros valoren l’error de previsió.
        L’estalvi real dependria del cost d’estoc, dels marges i de les decisions de compra.
        """),
        _fig,
        mo.ui.table(_rows, selection=None, page_size=10),
    ])
    return


if __name__ == "__main__":
    app.run()
