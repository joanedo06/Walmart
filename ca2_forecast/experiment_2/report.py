"""Informe breu a partir dels CSV de comparació i del test descriptiu."""

import csv
import json
from collections import Counter


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def write_report(out, reference):
    comparison = read_rows(out / "comparacio_e1_e2.csv")
    test = {row["nivell"]: row for row in read_rows(out / "metriques_test.csv")}
    selected = json.loads((out / "seleccio.json").read_text())
    e1_total = next(row for row in read_rows(reference / "metriques_test.csv") if row["selected"] == "True")
    e1_products = next(row for row in read_rows(reference / "productes/comparacio_nivells.csv")
                       if row["model"] == "seleccio_per_producte")
    lines = [
        "# Experiment 2 · Variables afegides a E1",
        "",
        "Les variants del boosting utilitzen les mateixes 96 dates per producte i un ajust setmanal per departament. Les proves individuals afegeixen "
        "la distància als esdeveniments, el canvi de tendència o, per producte, el preu. "
        "La variant conjunta incorpora tots els grups aplicables. El preu previst es manté "
        "igual al darrer preu observat durant els 28 dies.",
        "La variant `tendencia_recent` afegeix informació de les vendes disponibles a l'origen "
        "de cada bloc. Arrodoneix les previsions diàries mantenint el volum arrodonit de cada "
        "producte i setmana.",
        "",
        "## Validació",
        "",
        "Millor model supervisat de cada variant en els mateixos 12 blocs. "
        "Per al boosting setmanal, E1 correspon al boosting de referència del nivell avaluat. Un guany positiu indica menys error.",
        "",
        "| Nivell | Variant | Model | MAE E1 | MAE E2 | Guany |",
        "| --- | --- | --- | ---: | ---: | ---: |",
    ]
    for scope in ("total", "productes"):
        for variant in ("esdeveniments", "tendencia", "preus", "tendencia_preus", "conjunt", "tendencia_recent"):
            group = [row for row in comparison if row["nivell"] == scope and row["variant"] == variant]
            if group:
                best = min(group, key=lambda row: float(row["mae_e2"]))
                lines.append(f"| {scope} | {variant} | {best['model']} | {float(best['mae_e1']):.3f} "
                             f"| {float(best['mae_e2']):.3f} | {float(best['reduccio_mae']):+.3f} |")
    variant, model = selected["total"]
    counts = Counter(choice[0] for choice in selected["productes"].values())
    lines += [
        "", f"Per al total, la validació selecciona **{model}** ({variant}). Per als productes, "
        "es tria el parell de variant i mètode amb el MAE mitjà més baix per a cadascun. "
        "Les dues referències setmanals també participen en la selecció.",
        "La comparació del total inclou les variants `esdeveniments` i `tendencia_preus`. "
        "Per producte comparem tendència, preus, conjunt, tendència recent i les referències.",
        "", "| Variant seleccionada | Productes |", "| --- | ---: |",
        *[f"| {name} | {count} |" for name, count in counts.most_common()],
        "", "## Període final del 25 d’abril al 22 de maig de 2016", "",
        "Aquest període ja s’havia examinat amb E1. Les seleccions es fixen amb la validació "
        "i els resultats següents tenen valor descriptiu.", "",
        "| Objectiu | MAE E1 | MAE E2 |", "| --- | ---: | ---: |",
        f"| Model triat per al total (unitats/dia) | {float(e1_total['mae']):.3f} | {float(test['total']['mae']):.3f} |",
        f"| Producte mitjà (unitats/producte/dia) | {float(e1_products['product_mae_mean']):.3f} "
        f"| {float(test['productes']['mae']):.3f} |",
        f"| WAPE diari per producte (%) | {float(e1_products['product_wape_pct']):.2f} "
        f"| {float(test['productes']['wape_pct']):.2f} |",
        f"| Suma dels productes (unitats/dia) | {float(e1_products['store_mae']):.3f} "
        f"| {float(test['productes']['mae_total']):.3f} |",
        "", "Les previsions del 23 de maig al 19 de juny de 2016 són a "
        "`previsio_total.csv` i `previsio_productes.csv`.",
    ]
    (out / "informe.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
