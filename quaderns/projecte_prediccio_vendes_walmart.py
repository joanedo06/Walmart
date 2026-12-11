import marimo

__generated_with = "0.24.2"
app = marimo.App(width="medium", app_title="Projecte de predicció de vendes de Walmart")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Projecte de predicció de vendes de Walmart

    **Presentació · 7 min 14 s**

    Podem predir les vendes dels pròxims **28 dies** millor que si repetim
    l’última setmana? Ho comprovem per al total de Walmart CA_2 i per als seus
    **3.049 productes**. Les dades són vendes diàries de M5, del gener de 2011
    al maig de 2016, amb calendari i preus setmanals.
    """)
    return


@app.cell
def _():
    from collections import Counter
    from datetime import date
    from pathlib import Path
    import sys

    root = Path(__file__).resolve().parents[1]
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    import marimo as mo
    import numpy as np
    from ca2_forecast.analisi.experiment_2 import (
        figura_canvis_per_producte,
        figura_importancia_historial,
        figura_importancia_total,
        figura_reduccio_total,
        rank_product_gains,
        read_results,
        show_model,
    )
    from ca2_forecast.analisi.lectura import arrays, table
    from ca2_forecast.product_models import product_model
    from ca2_forecast.product_reporting import product_test_figure
    from ca2_forecast.reporting import plt

    return (
        Counter, arrays, date, figura_canvis_per_producte, figura_importancia_historial,
        figura_importancia_total, figura_reduccio_total, mo, np, plt, product_model, product_test_figure,
        rank_product_gains, read_results, root, show_model, table,
    )


@app.cell
def _(mo, read_results, root):
    output_dir = root / "outputs/experiment_2/analisi"
    mo.stop(not (output_dir / "manifest.json").is_file(),
            mo.md("Genera els resultats des del quadern **Anàlisi de les prediccions**, a la secció **1. Reproducció**."))
    results_manifest, cv_scores, test_scores, test_rows, _, importance_rows = read_results(output_dir)
    selected_model = results_manifest["winner"]
    return cv_scores, importance_rows, output_dir, results_manifest, selected_model, test_rows, test_scores


@app.cell
def _(output_dir):
    from ca2_forecast.analisi.lectura import product_summary

    products_summary = product_summary(output_dir)
    summaries_by_item = {row["item_id"]: row for row in products_summary}
    return summaries_by_item,


@app.cell(hide_code=True)
def _(mo):
    mo.vstack([
        mo.md("## De les dades M5 a la predicció · 0:25–1:05"),
        mo.hstack([
            mo.callout(mo.md("""
            **Calendari**

            **Dades originals.** `calendar.csv` dona una fila per dia amb la data, el codi
            de dia (`d`), el dia de la setmana, el mes, l’any, la setmana comercial,
            els noms i tipus d’esdeveniment i els indicadors del programa SNAP per estat.

            **Variables de predicció**

            - Dia de la setmana i del mes, inici i final de mes.
            - Cicle anual (tres parells de sinus i cosinus) i anys des de l’inici de la sèrie.
            - Dies amb SNAP a Califòrnia.
            - Indicadors d’esdeveniment, tipus i festius concrets. Dies fins al pròxim esdeveniment o des de l’anterior.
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
        mo.md("### Canvis al gradient boosting · 1:05–1:45"),
        mo.hstack([
            mo.callout(mo.md("""
            **Entrenament compartit**

            Cada variant entrena un sol model amb dades dels 3.049 articles i prediu
            les vendes per producte i dia.
            """)),
            mo.callout(mo.md("""
            **Ajust per departament i dia de la setmana**

            Per ajustar els dissabtes, comparem la mediana dels quatre dissabtes observats
            amb la dels quatre dissabtes previstos de cada departament. El quocient entre
            les dues medianes, passat per l’arrel quadrada, corregeix parcialment la previsió.
            """)),
            mo.callout(mo.md("""
            **Previsió diària del total**

            Amb el boosting amb tendència i preus, sumem les previsions ajustades
            dels 3.049 articles per obtenir el total de cada dia.
            """)),
        ], widths="equal", align="stretch"),
        mo.md("""
        **Arrodoniment de la variant de vendes recents**

        | Una setmana d’un sol article | Dl | Dt | Dc | Dj | Dv | Ds | Dg | Total |
        | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
        | Previsió ajustada | **1,7** | **0,6** | 1,3 | 1,2 | 0 | 0 | 0 | **4,8 → 5** |
        | Part entera | 1 | 0 | 1 | 1 | 0 | 0 | 0 | **3** |
        | Previsió final | **2** | **1** | 1 | 1 | 0 | 0 | 0 | **5** |

        Arrodonim el total de la setmana a **5**. Les parts enteres sumen **3**,
        així que falten **5 − 3 = 2 unitats**. N’afegim una a dilluns i una a dimarts
        perquè tenen les fraccions més grans (0,7 i 0,6).
        """),
    ])
    return


@app.cell(hide_code=True)
def _(mo, product_model):
    _params = product_model("boosting_global").get_params()
    _depth = _params["max_depth"]
    _depth_text = "Sense límit explícit" if _depth is None else f"Màxim de {_depth} divisions per camí"
    _rate = str(_params["learning_rate"]).replace(".", ",")
    _early = "Desactivat" if _params["early_stopping"] is False else "Activat"
    mo.vstack([
        mo.md("### Paràmetres del gradient boosting · 1:45–2:17"),
        mo.hstack([
            mo.callout(mo.md(f"""
            **Profunditat · {_depth_text}**

            La profunditat compta les divisions de l’arrel fins a una fulla.
            Limitem la mida de cada arbre a **{_params['max_leaf_nodes']} fulles**.
            """)),
            mo.callout(mo.md(f"""
            **Learning rate · {_rate}**

            És el pes de la correcció que aporta cada arbre nou a la previsió.
            """)),
            mo.callout(mo.md(f"""
            **Early stopping · {_early}**

            El límit d’entrenament és de **{_params['max_iter']} iteracions**.
            Amb l’aturada desactivada, completem totes les iteracions.
            """)),
        ], widths="equal", align="stretch"),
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
        ## Validació temporal i comparació de models · 2:17–3:00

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
    _score = next(row for row in test_scores if row["model"] == selected_model)
    _mae = f"{float(_score['mae']):.2f}".replace(".", ",")
    _wape = f"{float(_score['wape_pct']):.2f}".replace(".", ",")
    _day = [row for row in test_rows if row["model"] == selected_model]
    _fig, _ax = plt.subplots(figsize=(9, 3.6), layout="constrained")
    _dates = [date.fromisoformat(row["date"]) for row in _day]
    _ax.plot(_dates, [float(row["actual"]) for row in _day], "o-", color="#242424", label="Vendes reals")
    _ax.plot(_dates, [float(row["prediction"]) for row in _day], color="#26837d",
             linewidth=2.3, label="Boosting triat")
    _ax.set(ylabel="Unitats al dia")
    _ax.grid(axis="y", alpha=0.25)
    _ax.legend(loc="upper left", frameon=False)
    _fig.autofmt_xdate()
    mo.vstack([
        mo.md(f"""
        ## Test final del gradient boosting · 3:00–3:40

        El boosting amb tendència i preus guanya en validació. Sumem les previsions
        dels articles d’aquesta variant per obtenir el total. Al test, el model
        obté un **MAE de {_mae} unitats al dia** i un **WAPE del {_wape}%**.
        Capta el patró setmanal i subestima l’últim pic. Aquest període ja s’havia
        examinat durant el desenvolupament i el presentem com una comprovació descriptiva.
        """),
        _fig,
    ])
    return


@app.cell(hide_code=True)
def _(figura_importancia_total, importance_rows, mo, results_manifest, selected_model):
    _heading = "## Importància de les variables del model d’unitats totals · 3:40–4:05"
    mo.stop(not importance_rows, mo.md(f"{_heading}\n\nEl mètode triat no té importàncies per permutació disponibles."))
    _fig, _rows = figura_importancia_total(importance_rows)
    _start, _end = results_manifest["importance_dates"]
    _note = (
        "La tendència i el darrer preu conegut mantenen un valor fix per article durant el bloc."
        if selected_model == "tendencia_preus · boosting_setmanal" else ""
    )
    mo.vstack([
        mo.md(f"""
        {_heading}

        **Model triat en validació:** `{selected_model}`.
        El gràfic mostra l’augment del MAE del total al darrer bloc de validació
        ({_start} a {_end}). Mostrem les variables sense els indicadors del dia de la
        setmana. Les barres d’error mostren la desviació entre permutacions.

        {_note}
        """),
        _fig,
        mo.accordion({"Importància per variable": mo.ui.table(_rows, selection=None, page_size=8)}),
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
            _cv_mae = [summaries_by_item[item]["cv_mae_selected"] for item in _test["items"]]
            _prediction = np.stack([_test[f"test:{name}"][i] for i, name in enumerate(_selected)])
        else:
            _cv_mae = _test[f"cv:{_model}"]
            _prediction = _test[f"test:{_model}"]
        _error = _prediction - _actual
        _absolute = np.abs(_error)
        _rows.append({
            "Mètode": _label,
            "MAE validació": round(float(np.mean(_cv_mae)), 3),
            "MAE test": round(float(_absolute.mean()), 3),
            "RMSE test": round(float(np.sqrt(np.square(_error).mean())), 3),
            "WAPE test (%)": round(100 * float(_absolute.sum()) / _volume, 2) if _volume else None,
            "Biaix test": round(float(_error.mean()), 3),
        })
    mo.vstack([
        mo.md("""
        ## Resultats i selecció per producte · 4:05–4:25

        Comparem 12 candidats i triem el que obté menys MAE als 12 blocs de validació
        per a cada article. La taula mostra el MAE dels blocs que fem servir per decidir
        i els resultats dels 28 dies del test dels 3.049 productes.
        """),
        mo.ui.table(_rows, selection=None),
        mo.md("""
        Al test, el boosting amb tendència recent té menys MAE i WAPE i la tria per article
        té menys RMSE. Tots dos mètodes milloren les dues referències en aquestes tres mètriques.

        El MAE, l’RMSE i el biaix s’expressen en unitats per producte i dia. El WAPE
        divideix la suma dels errors absoluts per les vendes totals. Un biaix negatiu indica
        que la previsió queda per sota de les vendes observades de mitjana.
        """),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.vstack([
        mo.md("### Variants de la previsió per producte · 4:25–4:51\n\n"
              "Amb exemples il·lustratius, veiem què afegeix cada variant a la base comuna."),
        mo.hstack([
            mo.callout(mo.md("""
            **Tendència**

            28 dies anteriors **2 unitats/dia** → últims 28 dies **4 unitats/dia**

            La tendència és **+2 unitats/dia**.
            """)),
            mo.callout(mo.md("""
            **Preus**

            Mediana històrica **3,00 USD** → últim preu conegut **2,40 USD**

            L’últim preu és un **20% més baix** que la mediana.
            """)),
        ], widths="equal", align="stretch"),
        mo.hstack([
            mo.callout(mo.md("""
            **Conjunt**

            Tendència **+2 unitats/dia** + l’últim preu conegut **2,40 USD** + el calendari

            Al dia que volem predir, **falten 3 dies** per al festiu.
            """)),
            mo.callout(mo.md("""
            **Tendència i vendes recents**

            Últims 14 dies · `● ● ● ○ ● ● ● ● ○ ● ○ ● ○ ○`

            Ha venut en **9 de 14 dies**. Fa **2 dies** de l’última venda.
            """)),
        ], widths="equal", align="stretch"),
        mo.md("**Referències setmanals.** Si els quatre últims dilluns hem venut 1, 2, 3 i 6 unitats, "
              "repetir l’última setmana prediu **6 unitats** i la mitjana de quatre setmanes en prediu **3**."),
    ])
    return


@app.cell(hide_code=True)
def _(Counter, mo, summaries_by_item):
    _counts = Counter(row["selected_model"].split(" · ")[0] for row in summaries_by_item.values())
    _variants = (
        ("Tendència i vendes recents", "tendencia_recent", "Tendència, mitjanes i freqüència recents, dies des de l’última venda i vendes del mateix dia de la setmana."),
        ("Conjunt", "conjunt", "Tendència, preus i distàncies als esdeveniments del calendari."),
        ("Preus", "preus", "Últim preu conegut, relació amb la mediana històrica, canvi setmanal i indicadors si falta el preu."),
        ("Tendència", "tendencia", "Mitjana de vendes dels últims 28 dies menys la dels 28 dies anteriors."),
        ("Mitjana de quatre setmanes", "mitjana_4_setmanes", "Mitjana de les quatre últimes vendes del mateix dia de la setmana."),
        ("Repetir l’última setmana", "setmana_anterior", "Copia les vendes dels set dies anteriors."),
    )
    _rows = [
        {"Variant": label, "Què aporta": description, "Productes": _counts[key]}
        for label, key, description in _variants
    ]
    mo.vstack([
        mo.md("### Quines variants guanyen per producte? · 4:51–5:02\n\n"
              "Cada article es queda amb el candidat amb el MAE mitjà més baix "
              "als 12 blocs de validació."),
        mo.ui.table(_rows, selection=None),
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
        for _label, _metric in (("MAE test", "mae"), ("RMSE", "rmse"), ("WAPE (%)", "wape_pct"), ("Biaix", "bias")):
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
        ### Dos productes amb volums de venda diferents · 5:02–5:35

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
def _(figura_importancia_historial, mo, output_dir, results_manifest):
    _model = "tendencia_recent · boosting_setmanal"
    _items = ("FOODS_3_389", "FOODS_3_723")
    _start, _end = results_manifest["importance_dates"]
    mo.vstack([
        mo.md(f"""
        ### Importància de les variables en dos productes · 5:35–5:59

        Mateix boosting amb vendes recents i mateixa escala als dos gràfics.
        Mostrem les quatre variables de l’històric de vendes amb més augment mitjà
        del MAE per article en el bloc del {_start} al {_end}.
        Si prediem un dissabte, els quatre últims dies equivalents són els quatre
        dissabtes anteriors a l’inici del bloc.
        """),
        figura_importancia_historial(output_dir, _model, _items),
    ])
    return


@app.cell(hide_code=True)
def _(figura_canvis_per_producte, figura_reduccio_total, mo, output_dir, rank_product_gains,
      results_manifest, selected_model, show_model, table):
    _validation = [
        row for row in table(output_dir / "error_ingressos_validacio.csv") if show_model(row["model"])
    ]
    _products = table(output_dir / "error_ingressos_productes.csv")
    _test_days = len(results_manifest["test_dates"])
    _validation_days = _test_days * results_manifest["folds"]
    _daily_gain = float(next(row["improvement_eur_day"] for row in _validation
                             if row["model"] == selected_model))
    _store_gain = f"{_daily_gain * _validation_days:,.0f}".replace(",", ".")
    _product_gain = f"{sum(float(row['reduccio_eur']) for row in _products):,.2f}".translate(
        str.maketrans(",.", ".,")
    )
    _product_figure, _changes = figura_canvis_per_producte(
        rank_product_gains(_products), _test_days, horitzontal=True
    )
    _ties = f"{int((_changes == 0).sum()):,}".replace(",", ".")
    mo.vstack([
        mo.md(f"""
        ## Reducció de l’error valorada al preu de venda · 5:59–6:41

        Les dues xifres comparen amb repetir l’última setmana i apliquen el canvi
        d’**1 € = 1,1219 USD** (BCE, 20 de maig de 2016).

        ### Total de la botiga · {_validation_days} dies de validació

        **{_store_gain} € menys d’error** amb un preu mitjà ponderat per les unitats venudes.
        """),
        figura_reduccio_total(_validation, _validation_days, presentacio=True),
        mo.md(f"""
        ### Selecció per article · {_test_days} dies del test

        **{_product_gain} € menys d’error** valorant cada article i dia al seu preu.
        L’histograma mostra els productes que milloren o empitjoren i deixa a banda els {_ties} empats.
        Per estimar l’estalvi real caldrien marges, costos i decisions d’estoc.
        """),
        _product_figure,
    ])
    return


@app.cell(hide_code=True)
def _(arrays, cv_scores, mo, np, output_dir, selected_model, summaries_by_item):
    _store_errors = {row["model"]: float(row["mae_mean"]) for row in cv_scores}
    _reference = _store_errors["setmana_anterior"]
    _chosen = _store_errors[selected_model]
    _test = arrays(output_dir / "productes.npz")
    _product_reference = np.abs(_test["test:setmana_anterior"] - _test["actual"]).mean()
    _product_mae = sum(row["test_mae_selected"] for row in summaries_by_item.values()) / len(summaries_by_item)
    _product_reference_text = f"{_product_reference:.2f}".replace(".", ",")
    _product_mae_text = f"{_product_mae:.2f}".replace(".", ",")
    mo.md(f"""
    ## Conclusió · 6:41–7:14

    En validació, el boosting amb tendència i preus baixa de **{_reference:.0f} a {_chosen:.0f} unitats d’error al dia**
    respecte de repetir l’última setmana. Al test, la tria per article baixa de
    **{_product_reference_text} a {_product_mae_text} unitats d’error per producte i dia**
    respecte de la mateixa referència. El pas següent és comprovar-ho en un
    període reservat des del principi.
    """)
    return


if __name__ == "__main__":
    app.run()
