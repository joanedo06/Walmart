"""Comparació llegible d'E0 i E1 sense regenerar ni escriure resultats d'E1."""

from __future__ import annotations

import numpy as np

from ..modeling import CANDIDATES
from ..product_models import PRODUCT_MODELS
from ..reporting import plt, table, write_csv


def write_comparison(out, comparison_dir, aggregate_summary, product_summary, reference_total, reference_products, origins, calendar):
    aggregate = {row["model"]: row["mae_mean"] for row in aggregate_summary}
    products = {row["model"]: row["cv_mae_mean"] for row in product_summary}
    rows = []
    for scope, names, current, reference in [
        ("total", [candidate.name for candidate in CANDIDATES], aggregate, reference_total.mean(axis=0)),
        ("products", list(PRODUCT_MODELS), products, reference_products.mean(axis=(0, 1))),
    ]:
        for j, name in enumerate(names):
            zero, one = float(current[name]), float(reference[j])
            rows.append({"scope": scope, "model": name, "mae_experiment_0": zero, "mae_experiment_1": one,
                         "delta_mae_1_minus_0": one - zero,
                         "experiment_1_reduction_pct": 100 * (zero - one) / zero if zero else None})
    write_csv(comparison_dir / "comparacio_experiments.csv", rows)

    family_rows = []
    for scope in ("total", "products"):
        records = [row for row in rows if row["scope"] == scope]
        for family in ("baseline", "ridge", "random_forest", "boosting"):
            candidates = [row for row in records if family_of(row["model"]) == family]
            zero = min(candidates, key=lambda row: row["mae_experiment_0"])
            one = min(candidates, key=lambda row: row["mae_experiment_1"])
            family_rows.append({"scope": scope, "family": family,
                                "selected_experiment_0": zero["model"], "mae_experiment_0": zero["mae_experiment_0"],
                                "selected_experiment_1": one["model"], "mae_experiment_1": one["mae_experiment_1"]})
    write_csv(comparison_dir / "comparacio_families.csv", family_rows)

    figures = out / "figures"
    figures.mkdir()
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.5), layout="constrained")
    for ax, scope, title, units in zip(axes, ("total", "products"),
            ("Predicció directa del total", "Prediccions per producte"),
            ("MAE de validació (unitats/dia)", "MAE de validació (unitats/producte/dia)")):
        selected = [row for row in rows if row["scope"] == scope]
        positions = np.arange(len(selected))
        for offset, key, color, label in [
            (-0.19, "mae_experiment_0", "#c88535", "E0 · calendari original"),
            (0.19, "mae_experiment_1", "#26837d", "E1 · feature engineering"),
        ]:
            bars = ax.barh(positions + offset, [row[key] for row in selected], height=0.36, color=color, label=label)
            ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=8)
        ax.set_yticks(positions, [row["model"] for row in selected], fontsize=9)
        ax.invert_yaxis()
        ax.set(title=title, xlabel=units)
        ax.set_xlim(0, max(max(row["mae_experiment_0"], row["mae_experiment_1"]) for row in selected) * 1.22)
        ax.grid(axis="x", alpha=0.2)
        ax.set_axisbelow(True)
        ax.legend(loc="lower right", fontsize=8)
    fig.suptitle("Experiment 0 i experiment 1 · mateixos 12 blocs de 28 dies")
    fig.savefig(figures / "comparacio_mae_experiments.png", dpi=160)
    plt.close(fig)

    columns = {"model": "Mètode", "mae_experiment_0": "MAE E0", "mae_experiment_1": "MAE E1",
               "experiment_1_reduction_pct": "Reducció amb E1 (%)"}
    selected_zero = aggregate_summary[0]
    selected_one = min((row for row in rows if row["scope"] == "total"), key=lambda row: row["mae_experiment_1"])
    report = f"""# Experiment 0: variables originals i comparació amb l'experiment 1

## Què aprèn cada experiment

**L'experiment 0 aprèn sobretot patrons del calendari.** Els models supervisats
només reben `wday`, `month`, `year`, els noms i tipus dels dos esdeveniments,
`snap_CA` i, en la part de productes, `dept_id`. Any i SNAP es passen com a
valors originals; la resta es representa amb indicadors de categoria.
Les categories s'ajusten dins de cada entrenament; les desconegudes s'ignoren.
No es deriva cap columna de `date`. No hi ha preus, retards, finestres,
desviacions, freqüències de zeros, tendències construïdes ni sinus/cosinus.

**L'experiment 1 també rep informació de les vendes passades**, amb retards,
mitjanes i altres variables construïdes. També canvia la representació del
calendari: aquesta comparació mesura els dos conjunts d'entrada complets,
no atribueix tota la diferència exclusivament als retards.

Les vendes són l'objectiu en tots dos experiments. Els models de productes
són compartits. Amb les entrades d'E0, un mateix model dona la mateixa
predicció a dos productes del mateix departament en el mateix dia.
La selecció d'un mètode diferent per producte pot produir resultats diferents.

Les dues referències setmanals es conserven **sense canvis**. Aquestes
referències sí que consulten vendes passades; són comparadors comuns,
no models supervisats amb les columnes originals.

## Comparació controlada

- Mateixos 12 blocs: {calendar[origins[0]]["date"]} — {calendar[origins[-1]+27]["date"]}.
- Mateix horitzó de 28 dies i mateix ordre dels 3.049 productes de CA_2.
- Mateixes files del total: índexs 371 fins a l'origen, exclusiu. E0 també
  descarta aquests primers 371 dies, tot i que no necessita retards.
- Mateix mostreig amb reemplaçament: 32 dates per producte i bloc.
- Mateixes llavors: 42 + número de bloc; 42 per al test i el reentrenament final.
- Les factories de Ridge, Random Forest i boosting són les originals d'E1.
- `training_rows.csv` registra les files, llavors i empremtes dels índexs
  producte/dia i dels objectius mostrejats. `encodings.json` registra les columnes.
- Les dades, els orígens, els paràmetres i els errors de les referències
  s'han contrastat amb els resultats existents d'E1.

## MAE de validació del total

{table([row for row in rows if row["scope"] == "total"], columns)}

E0 selecciona **{selected_zero["model"]}**, amb MAE **{selected_zero["mae_mean"]:.3f}**.
E1 seleccionava **{selected_one["model"]}**, amb MAE **{selected_one["mae_experiment_1"]:.3f}**.
Les referències també poden guanyar la selecció.

## MAE de validació per producte

{table([row for row in rows if row["scope"] == "products"], columns)}

La mitjana es calcula entre els mateixos productes, dies i blocs. No s'ha
de comparar numèricament amb el MAE del total, que té una altra escala.
El model individual es tria pel MAE mitjà del producte als 12 blocs.
L'error mínim en aquests mateixos blocs és un criteri de selecció, no una
avaluació independent de la política de selecció.

Un percentatge positiu indica que E1 redueix l'error; un de negatiu, que empitjora.
`comparacio_families.csv` escull per separat la configuració de cada família
amb validació. El gràfic principal compara també cada configuració idèntica.

![Comparació dels experiments](figures/comparacio_mae_experiments.png)

## Període final i previsió

Les seleccions es desen a `selection.json` i `productes/selection.json`
abans de consultar els objectius finals. El període 2016-04-25 — 2016-05-22
ja s'havia examinat durant el desenvolupament d'E1. Els fitxers
`metriques_test.csv`, `prediccions_test.csv` i els equivalents de productes
tenen una funció descriptiva. **No s'utilitzen per ajustar ni canviar models.**

Després es reentrena amb tots els dies observats i es prediu
2016-05-23 — 2016-06-19. No es calcula error per a aquest futur sense dades reals.
No s'implementen ni feature engineering 2 ni mètodes estadístics addicionals.

## Conservació d'E1 i reproducció

Els dos CSV comparatius de l’execució principal són a `outputs/experiment_1/`. Les repeticions amb una destinació pròpia guarden allí les seves comparacions.
E1 es llegeix per comparar i no es torna a entrenar. Les empremtes de tots
els seus fitxers de referència es comproven al final i es registren a `manifest.json`.
La comanda rebutja una destinació existent o una carpeta protegida d'E1.

```bash
.venv/bin/python -m ca2_forecast.experiment_0
```

Per repetir-lo conservant també aquesta execució, cal una carpeta nova:

```bash
.venv/bin/python -m ca2_forecast.experiment_0 --output-dir outputs/experiment_0/repeticions/nova_execucio
```
"""
    (out / "informe.md").write_text(report, encoding="utf-8")


def family_of(name):
    if name in ("setmana_anterior", "mitjana_4_setmanes"):
        return "baseline"
    return next(family for family in ("ridge", "random_forest", "boosting") if name.startswith(family))
