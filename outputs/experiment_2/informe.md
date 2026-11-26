# Experiment 2 · Variables afegides a E1

Cada variant conserva els models i les variables d’E1. Les proves individuals afegeixen la distància als esdeveniments, el canvi de tendència o, per producte, el preu. La variant conjunta incorpora tots els grups aplicables. El preu previst es manté igual al darrer preu observat durant els 28 dies.

## Validació

Millor model supervisat de cada variant en els mateixos 12 blocs. La columna E1 correspon al mateix model. Un guany positiu indica menys error.

| Nivell | Variant | Model | MAE E1 | MAE E2 | Guany |
| --- | --- | --- | ---: | ---: | ---: |
| total | esdeveniments | boosting_leaves7 | 406.840 | 400.646 | +6.193 |
| total | tendencia | boosting_leaves7 | 406.840 | 411.833 | -4.993 |
| total | conjunt | boosting_leaves7 | 406.840 | 408.304 | -1.465 |
| productes | esdeveniments | ridge_global | 1.073 | 1.073 | +0.000 |
| productes | tendencia | ridge_global | 1.073 | 1.057 | +0.016 |
| productes | preus | ridge_global | 1.073 | 1.076 | -0.003 |
| productes | conjunt | ridge_global | 1.073 | 1.059 | +0.014 |

Per al total, la validació selecciona **boosting_leaves7** (esdeveniments). Per als productes, es tria el parell de variant i mètode amb el MAE mitjà més baix per a cadascun. Les dues referències setmanals també participen en la selecció.

| Variant seleccionada | Productes |
| --- | ---: |
| referencia | 953 |
| conjunt | 782 |
| tendencia | 529 |
| preus | 492 |
| esdeveniments | 293 |

## Període final del 25 d’abril al 22 de maig de 2016

Aquest període ja s’havia examinat amb E1. Les seleccions es fixen amb la validació i els resultats següents tenen valor descriptiu.

| Objectiu | MAE E1 | MAE E2 |
| --- | ---: | ---: |
| Total directe (unitats/dia) | 415.481 | 427.045 |
| Producte mitjà (unitats/producte/dia) | 1.159 | 1.153 |
| Suma dels productes (unitats/dia) | 413.275 | 414.948 |

Les previsions del 23 de maig al 19 de juny de 2016 són a `previsio_total.csv` i `previsio_productes.csv`.
