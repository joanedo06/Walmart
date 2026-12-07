import marimo

__generated_with = "0.24.2"
app = marimo.App(width="medium", app_title="Projecte de predicció de vendes de Walmart")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Projecte de predicció de vendes de Walmart

    **Presentació · 7 min 40 s**

    Podem predir les vendes dels pròxims **28 dies** millor que si repetim
    l’última setmana? Ho comprovem per al total de Walmart CA_2 i per als seus
    **3.049 productes**. Les dades són vendes diàries de M5, del gener de 2011
    al maig de 2016, amb calendari i preus setmanals.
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
        figura_importancia_total,
        figura_reduccio_total,
        model_label,
        product_importance_details,
        product_selectors,
        rank_product_gains,
        read_results,
        show_model,
    )
    from ca2_forecast.analisi.lectura import arrays, table
    from ca2_forecast.product_reporting import product_importance_figure, product_test_figure
    from ca2_forecast.reporting import plt

    return (
        arrays, date, diagnostic_selectors, figura_canvis_per_producte, figura_importancia_total, figura_reduccio_total,
        mo, model_label, np, plt, product_importance_details, product_importance_figure,
        product_selectors, product_test_figure, rank_product_gains, read_results, root, show_model, table,
    )


@app.cell
def _(mo, read_results, root):
    output_dir = root / "outputs/experiment_2/analisi"
    mo.stop(not (output_dir / "manifest.json").is_file(),
            mo.md("Genera els resultats des del quadern **Anàlisi de les prediccions**, a la secció **1. Reproducció**."))
    results_manifest, cv_scores, test_scores, test_rows, forecast_rows, importance_rows = read_results(output_dir)
    selected_model = results_manifest["winner"]
    return cv_scores, forecast_rows, importance_rows, output_dir, results_manifest, selected_model, test_rows, test_scores


@app.cell
def _(output_dir):
    from ca2_forecast.analisi.lectura import product_summary

    products_summary = product_summary(output_dir)
    summaries_by_item = {row["item_id"]: row for row in products_summary}
    return products_summary, summaries_by_item


@app.cell(hide_code=True)
def _(mo):
    mo.vstack([
        mo.md("## De les dades M5 a la predicció · 0:35–1:25"),
        mo.hstack([
            mo.callout(mo.md("""
            **Calendari**

            **Dades originals.** `calendar.csv` dona una fila per dia amb la data, el codi
            de dia (`d`), el dia de la setmana, el mes, l’any, la setmana comercial i els
            indicadors del programa d’ajuda alimentària SNAP per estat.

            **Variables de predicció**

            - Dia de la setmana i del mes, inici i final de mes.
            - Cicle anual (tres parells de sinus i cosinus) i anys des de l’inici de la sèrie.
            - Dies amb SNAP a Califòrnia.
            """)),
            mo.callout(mo.md("""
            **Històric de vendes**

            **Dades originals.** `sales_train_validation.csv` i `sales_train_evaluation.csv`
            donen una fila per article i botiga, amb identificadors de producte, departament,
            categoria, botiga i estat. Cada columna `d_1`, `d_2`, etc. indica les unitats venudes
            aquell dia. Treballem amb els 3.049 articles de la botiga `CA_2`.

            **Variables de predicció**

            - Retards de 28, 35, 42, 49, 56, 364 i 371 dies.
            - Mitjana i desviació estàndard en finestres de 7, 28 i 56 dies amb retard de 28 dies.
            - Mitjana de quatre observacions del mateix dia de la setmana.
            - Tendència entre dos períodes de 28 dies.
            """)),
            mo.callout(mo.md("""
            **Preu i dades del producte**

            **Dades originals.** `sell_prices.csv` dona el preu de venda en dòlars per
            article, botiga i setmana comercial. El departament prové del fitxer de vendes.

            **Variables de predicció**

            - Departament i percentatge de dies sense venda en 28 i 56 dies amb retard de 28 dies.
            - Mitjanes recents de 7, 14, 28 i 56 dies, proporció de dies amb venda en 14, 28 i 56 dies i dies des de l’última venda (fins a 365).
            - Vendes de l’última observació del mateix dia de la setmana i mitjana de les quatre últimes.
            - Últim preu conegut, relació amb la mediana, canvi setmanal i indicadors de preu desconegut.
            """)),
        ], widths="equal", align="stretch"),
        mo.md("El codi de dia relaciona les vendes amb el calendari. La setmana comercial "
              "permet assignar el preu a cada article i dia de `CA_2`."),
        mo.md("### Canvis al gradient boosting"),
        mo.hstack([
            mo.callout(mo.md("""
            **Entrenament · 32 → 96 dates**

            Tripliquem les dates mostrejades per producte i bloc. Cada variant entrena
            un sol model que aprèn amb dades dels 3.049 articles.
            """)),
            mo.callout(mo.md("""
            **Ajust per departament i dia**

            Per ajustar els dissabtes, comparem la mediana dels quatre dissabtes observats
            amb la dels quatre dissabtes previstos de cada departament. El quocient entre
            les dues medianes, passat per l’arrel quadrada, corregeix parcialment la previsió.
            """)),
            mo.callout(mo.md("""
            **Arrodoniment setmanal**

            Amb `tendencia_recent`, repartim les unitats pendents entre els dies amb les
            fraccions més grans. Així obtenim unitats senceres per dia i conservem el total
            setmanal arrodonit de cada article.
            """)),
        ], widths="equal", align="stretch"),
        mo.md("Per obtenir la previsió diària de la botiga, sumem les previsions ajustades "
              "de tots els articles."),
    ])
    return


@app.cell(hide_code=True)
def _(cv_scores, mo, plt, results_manifest, selected_model):
    _folds = results_manifest["folds"]
    _days = len(results_manifest["test_dates"])
    _baseline = float(next(row for row in cv_scores if row["model"] == "setmana_anterior")["mae_mean"])
    _chosen = float(next(row for row in cv_scores if row["model"] == selected_model)["mae_mean"])
    _rows = [{
        "Model": row["model"],
        "MAE del total (unitats/dia)": round(float(row["mae_mean"]), 2),
        "Desviació del MAE entre blocs": round(float(row["mae_std"]), 2),
    } for row in cv_scores]
    _families = {
        "Gradient boosting": "boosting_setmanal",
        "Mitjana de 4 setmanes": "mitjana_4_setmanes",
        "Setmana anterior": "setmana_anterior",
        "Random Forest": "random_forest_",
        "Ridge": "ridge_",
    }
    _family_winners = {
        label: next(row["model"] for row in cv_scores if row["model"].split(" · ")[-1].startswith(prefix))
        for label, prefix in _families.items()
    }
    _mae = {row["model"]: float(row["mae_mean"]) for row in cv_scores}
    _best = sorted(_family_winners.items(), key=lambda pair: _mae[pair[1]])
    _names = [label for label, _ in _best]
    _values = [_mae[model] for _, model in _best]
    _fig, _ax = plt.subplots(figsize=(8, 3.2), layout="constrained")
    _bars = _ax.barh(_names, _values, color=[
        "#26837d" if model == selected_model else "#6b849d" for _, model in _best])
    _ax.bar_label(_bars, labels=[f"{value:.0f}" for value in _values], padding=5)
    _ax.axvline(_baseline, color="#333333", linestyle="--", linewidth=1)
    _ax.invert_yaxis()
    _ax.margins(x=0.16)
    _ax.set(title="Millor resultat de validació de cada família", xlabel="MAE del total (unitats/dia)")
    mo.vstack([
        mo.md(f"""
        ## Validació temporal i comparació de models · 1:25–2:40

        **Històric disponible → {_folds} blocs de validació de {_days} dies → test final de {_days} dies**

        En cada bloc entrenem amb les dates anteriors i prediem els dies següents.
        Comparem Ridge, Random Forest i boosting amb dues referències setmanals.
        Triem pel **MAE**, l’error mitjà en unitats al dia. El millor candidat baixa
        de **{_baseline:.0f} a {_chosen:.0f} unitats d’error al dia** respecte de repetir l’última
        setmana. La línia discontínua marca aquesta referència.
        """),
        _fig,
        mo.accordion({"Resultats de validació per candidat": mo.ui.table(_rows, selection=None, page_size=6)}),
    ])
    return


@app.cell(hide_code=True)
def _(date, mo, plt, selected_model, test_rows, test_scores):
    _scores = {row["model"]: float(row["mae"]) for row in test_scores}
    _day = [row for row in test_rows if row["model"] == selected_model]
    _week = [row for row in test_rows if row["model"] == "setmana_anterior"]
    _fig, _ax = plt.subplots(figsize=(9, 3.6), layout="constrained")
    _dates = [date.fromisoformat(row["date"]) for row in _day]
    _ax.plot(_dates, [float(row["actual"]) for row in _day], "o-", color="#242424", label="Vendes reals")
    _ax.plot(_dates, [float(row["prediction"]) for row in _day], color="#26837d",
             linewidth=2.3, label="Boosting triat")
    _ax.plot(_dates, [float(row["prediction"]) for row in _week], "--", color="#6b849d",
             label="Setmana anterior")
    _ax.set(ylabel="Unitats al dia")
    _ax.grid(axis="y", alpha=0.25)
    _ax.legend(loc="upper left", frameon=False)
    _fig.autofmt_xdate()
    mo.vstack([
        mo.md(f"""
        ## Test final del model triat · 2:40–3:20

        El boosting amb tendència i preus guanya en validació. Sumem les previsions
        dels articles d’aquesta variant per obtenir el total. Al test passa de
        **{_scores['setmana_anterior']:.0f} a {_scores[selected_model]:.0f} unitats d’error al dia**
        respecte de repetir l’última setmana. Capta el patró setmanal, però es queda
        curt a l’últim pic. Aquest període ja s’havia examinat durant el desenvolupament
        i el presentem com una comprovació descriptiva.
        """),
        _fig,
        mo.md(f"Al mateix test, la mitjana de quatre setmanes obté "
              f"**{_scores['mitjana_4_setmanes']:.0f}** i Ridge amb tendència, "
              f"**{_scores['tendencia · ridge_100']:.0f}** unitats d’error al dia."),
    ])
    return


@app.cell(hide_code=True)
def _(figura_importancia_total, importance_rows, mo, results_manifest, selected_model):
    _heading = "## Importància de les variables del model d’unitats totals · 3:20–4:00"
    mo.stop(not importance_rows, mo.md(f"{_heading}\n\nEl mètode triat no té importàncies per permutació disponibles."))
    _fig, _rows = figura_importancia_total(importance_rows)
    _start, _end = results_manifest["importance_dates"]
    _method = (
        "Barregem una variable entre els dies de cada producte i tornem a sumar les previsions diàries."
        if selected_model.endswith("boosting_setmanal") else
        "Barregem una variable entre dies i tornem a calcular la previsió del total diari."
    )
    _note = (
        "La tendència i el darrer preu conegut tenen un valor fix per article durant el bloc. "
        "En permutar-los entre dies, l’augment del MAE és zero."
        if selected_model == "tendencia_preus · boosting_setmanal" else ""
    )
    mo.vstack([
        mo.md(f"""
        {_heading}

        **Model triat en validació:** `{selected_model}`.
        {_method} Mesurem quant puja el MAE del total al darrer bloc de validació
        ({_start} a {_end}). Mostrem les variables sense els indicadors del dia de la
        setmana. Les barres d’error mostren la desviació entre permutacions.

        {_note}
        """),
        _fig,
        mo.accordion({"Importància per variable": mo.ui.table(_rows, selection=None, page_size=8)}),
    ])
    return


@app.cell(hide_code=True)
def _(forecast_rows, mo, output_dir):
    mo.vstack([
        mo.md(f"""
        ## Previsió dels 28 dies següents · 4:00–4:35

        Reentrenem el model triat amb tot l’històric observat. La previsió cobreix del
        **{forecast_rows[0]['date']}** al **{forecast_rows[-1]['date']}**.
        En aquest període només disposem de les previsions.
        """),
        mo.image(src=output_dir / "figures/04_previsio.png"),
    ])
    return


@app.cell(hide_code=True)
def _(arrays, mo, np, output_dir, summaries_by_item):
    _test = arrays(output_dir / "productes.npz")
    _actual = _test["actual"]
    _volume = float(_actual.sum())
    _selected = [summaries_by_item[item]["selected_model"] for item in _test["items"]]
    _methods = (
        ("Repetir l’última setmana", "setmana_anterior"),
        ("Mitjana de quatre setmanes", "mitjana_4_setmanes"),
        ("Boosting amb tendència recent", "tendencia_recent · boosting_setmanal"),
        ("Model triat per article", None),
    )
    _rows = []
    for _label, _model in _methods:
        if _model is None:
            _prediction = np.stack([_test[f"test:{name}"][i] for i, name in enumerate(_selected)])
            _mase = np.array([_test[f"mase7:{name}"][i] for i, name in enumerate(_selected)])
        else:
            _prediction = _test[f"test:{_model}"]
            _mase = _test[f"mase7:{_model}"]
        _error = _prediction - _actual
        _absolute = np.abs(_error)
        _valid_mase = _mase[np.isfinite(_mase)]
        _rows.append({
            "Mètode": _label,
            "MAE": round(float(_absolute.mean()), 3),
            "RMSE": round(float(np.sqrt(np.square(_error).mean())), 3),
            "WAPE (%)": round(100 * float(_absolute.sum()) / _volume, 2) if _volume else None,
            "MASE7 mitjà": round(float(_valid_mase.mean()), 3) if _valid_mase.size else None,
            "Biaix": round(float(_error.mean()), 3),
        })
    mo.vstack([
        mo.md("""
        ## Models seleccionats per producte · 4:35–5:15

        Triem el model amb menys MAE de validació per a cada article. La taula compara
        la selecció per article, el boosting amb tendència recent i les dues referències
        setmanals en els 28 dies del test dels 3.049 productes. La variant de tendència
        recent aprofita el ritme recent de vendes i els dies des de l’última venda.
        """),
        mo.ui.table(_rows, selection=None),
        mo.md("""
        El MAE, l’RMSE i el biaix s’expressen en unitats per producte i dia. El WAPE
        divideix la suma dels errors absoluts per les vendes totals. El MASE7 compara
        l’error amb la variació habitual respecte del mateix dia de la setmana anterior
        i es fa la mitjana dels productes amb escala definida. Un biaix negatiu indica
        que la previsió queda per sota de les vendes observades de mitjana.
        """),
    ])
    return


@app.cell(hide_code=True)
def _(mo, output_dir):
    mo.vstack([
        mo.md("### Quants productes trien cada model?\n\nCada producte compta una vegada, segons el model amb menys MAE en validació. Agrupem les variants de cada model i mostrem les dues referències setmanals per separat."),
        mo.image(src=output_dir / "figures/comparacio_productes.png"),
    ])
    return


@app.cell(hide_code=True)
def _(
    arrays,
    mo,
    output_dir,
    product_test_figure,
    results_manifest,
    summaries_by_item,
):
    from math import isfinite as _isfinite

    _examples = ("FOODS_2_313", "FOODS_3_389")
    mo.stop(not all(item in summaries_by_item for item in _examples))
    _test = arrays(output_dir / "productes.npz")
    _model = "tendencia_recent · boosting_setmanal"
    _rows = []
    _details = []
    for _item in _examples:
        _summary = summaries_by_item[_item]
        _i = _test["items"].searchsorted(_item)
        _selected = _summary["selected_model"]
        _row = {
            "Producte": _item,
            "Vendes al test": int(_test["actual"][_i].sum()),
            "MAE validació": round(_summary["cv_mae_selected"], 2),
        }
        for _label, _metric in (("MAE test", "mae"), ("RMSE", "rmse"), ("WAPE (%)", "wape_pct"),
                                ("MASE7", "mase7"), ("Biaix", "bias")):
            _value = float(_test[f"{_metric}:{_selected}"][_i])
            _row[_label] = round(_value, 2) if _isfinite(_value) else None
        _rows.append(_row)
        _details.append({
            "summary": _summary,
            "test_dates": results_manifest["test_dates"],
            "test_actual": _test["actual"][_i],
            "test_predictions": {
                name: _test[f"test:{name}"][_i] for name in (_model, "mitjana_4_setmanes")
            },
        })
    mo.vstack([
        mo.md("""
        ### Dos productes amb volums de venda diferents · 5:15–6:10

        Comparem un article amb poques vendes amb un que en té moltes més. Per a cada
        article mostrem els errors del model triat en validació. Amb poques vendes,
        un MAE petit en unitats pot correspondre a un WAPE alt.
        """),
        mo.ui.table(_rows, selection=None),
        mo.md("Les gràfiques comparen les vendes reals amb el boosting i la mitjana de quatre setmanes."),
        product_test_figure(_details, _model),
    ])
    return


@app.cell(hide_code=True)
def _(mo, product_selectors, products_summary):
    product, comparison_product = product_selectors(products_summary)
    mo.vstack([
        mo.md("""
        ## Importància de les variables per article · 6:10–6:55

        Tria dos productes per comparar quines variables afecten més el MAE de cadascun.
        """),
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
    return (importance_details,)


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
def _(
    figura_reduccio_total,
    mo,
    output_dir,
    results_manifest,
    selected_model,
    show_model,
    table,
):
    _days = len(results_manifest["test_dates"])
    _total_days = _days * results_manifest["folds"]
    _scores = [r for r in table(output_dir / "error_ingressos_validacio.csv") if show_model(r["model"])]
    _benefit = {row["model"]: _days * float(row["improvement_eur_day"]) for row in _scores}
    _gain = f"{_benefit[selected_model]:,.0f}".replace(",", ".")
    _rows = [{
        "Model": row["model"],
        "Error mitjà del total (€/dia)": round(float(row["mae_eur_day"]), 2),
        f"Reducció mitjana per bloc de {_days} dies (€)": round(_benefit[row["model"]], 2),
        "Reducció (%)": round(float(row["improvement_pct"]), 2) if row["improvement_pct"] else None,
    } for row in _scores]
    mo.vstack([
        mo.md(f"""
        ## Guany valorat en euros · 6:55–7:40

        Per al total de la botiga, valorem l’error de cada model amb el mateix
        preu mitjà ponderat. El model triat en validació redueix l’error en
        **{_gain} € per bloc de {_days} dies** respecte de repetir l’última setmana.
        El gràfic mostra la reducció acumulada durant els {_total_days} dies de validació.
        """),
        figura_reduccio_total(_scores, _total_days),
        mo.accordion({"Comparació en euros per model": mo.ui.table(_rows, selection=None, page_size=6)}),
    ])
    return


@app.cell(hide_code=True)
def _(mo, model_label, output_dir, product, table):
    _path = output_dir / "error_ingressos_productes.csv"
    mo.stop(not _path.is_file())
    _row = next((row for row in table(_path) if row["producte"] == product.value), None)
    mo.stop(_row is None or not _row["reduccio_eur"], mo.md("Cap preu disponible al test per a aquest article."))
    _gain = float(_row["reduccio_eur"])
    _amount = f"{abs(_gain):,.2f}".replace(",", " ").replace(".", ",")
    _result = (f"**{_amount} € menys d’error**" if _gain > 0 else
               f"**{_amount} € més d’error**" if _gain < 0 else "**empat: 0 € de diferència**")
    mo.vstack([
        mo.md("### Comparació en euros del producte seleccionat"),
        mo.md(f"**{product.value}** · Al test, el model triat en validació obté {_result} "
              "respecte de repetir l’última setmana."),
        mo.ui.table([
            {"Previsió": "Setmana anterior", "Error al preu de venda (€)": round(float(_row["error_setmana_anterior_eur"]), 2)},
            {"Previsió": model_label(_row["model"]), "Error al preu de venda (€)": round(float(_row["error_model_eur"]), 2)},
        ], selection=None),
    ])
    return


@app.cell(hide_code=True)
def _(figura_canvis_per_producte, mo, output_dir, rank_product_gains, results_manifest, table):
    _path = output_dir / "error_ingressos_productes.csv"
    mo.stop(not _path.is_file())
    _rows = rank_product_gains(table(_path))
    mo.stop(not _rows)
    _period = len(results_manifest["test_dates"])
    _fig, _changes = figura_canvis_per_producte(_rows, _period)
    _baseline = sum(float(row["error_setmana_anterior_eur"]) for row in _rows)
    _picked = sum(float(row["error_model_eur"]) for row in _rows)
    _gain = f"{_baseline - _picked:,.0f}".replace(",", ".")
    _percentage = f"{100 * (_baseline - _picked) / _baseline:.2f}".replace(".", ",")
    _comparison = [
        {
            "Previsió": label,
            "Error acumulat en 28 dies (€)": round(value, 2),
            "Reducció acumulada (€)": round(_baseline - value, 2),
            "Reducció (%)": round(100 * (_baseline - value) / _baseline, 2),
        }
        for label, value in (("Setmana anterior", _baseline), ("Model triat per article", _picked))
    ]
    _wins, _losses, _ties = (f"{int(count):,}".replace(",", ".") for count in
                            ((_changes > 0).sum(), (_changes < 0).sum(), (_changes == 0).sum()))
    mo.vstack([
        mo.md(f"""
        ### Guany global del model triat per article

        Als 28 dies del test, el model triat per article redueix l’error valorat al
        preu de venda en **{_gain} € ({_percentage}%)**. Multipliquem l’error
        absolut de cada producte i dia pel seu preu observat. Per calcular l’estalvi
        real caldria incorporar els costos d’estoc, els marges i les compres.
        """),
        mo.ui.table(_comparison, selection=None),
        mo.md(f"**{_wins} productes milloren**, **{_losses} empitjoren** i **{_ties} empaten**. "
              "A l’histograma, l’eix vertical compta els productes per interval d’euros, "
              "amb marques a 1, 10, 100 i 1.000. Els empats es compten a banda."),
        _fig,
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## Conclusió

    Predir el total permet captar el patró setmanal de la botiga. La selecció per
    producte millora la referència de l’última setmana, però encertar els zeros i
    els pics de cada article continua sent difícil.
    """)
    return


if __name__ == "__main__":
    app.run()
