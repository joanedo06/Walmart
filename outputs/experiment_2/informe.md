# Experiment 2 · Variables afegides a E1

Les variants del boosting utilitzen les mateixes 96 dates per producte i un ajust setmanal per departament. Les proves individuals afegeixen la distància als esdeveniments, el canvi de tendència o, per producte, el preu. La variant conjunta incorpora tots els grups aplicables. El preu previst es manté igual al darrer preu observat durant els 28 dies.
La variant `tendencia_recent` afegeix informació de les vendes disponibles a l'origen de cada bloc. Arrodoneix les previsions diàries mantenint el volum arrodonit de cada producte i setmana.

## Validació

Millor model supervisat de cada variant en els mateixos 12 blocs. Per al boosting setmanal, E1 correspon al boosting de referència del nivell avaluat. Un guany positiu indica menys error.

| Nivell | Variant | Model | MAE E1 | MAE E2 | Guany |
| --- | --- | --- | ---: | ---: | ---: |
| total | esdeveniments | boosting_setmanal | 406.840 | 381.540 | +25.300 |
| total | tendencia | boosting_setmanal | 406.840 | 347.142 | +59.697 |
| total | preus | boosting_setmanal | 406.840 | 347.144 | +59.696 |
| total | tendencia_preus | boosting_setmanal | 406.840 | 344.065 | +62.775 |
| total | conjunt | boosting_setmanal | 406.840 | 366.316 | +40.524 |
| productes | esdeveniments | ridge_global | 1.073 | 1.073 | +0.000 |
| productes | tendencia | ridge_global | 1.073 | 1.057 | +0.016 |
| productes | preus | ridge_global | 1.073 | 1.076 | -0.003 |
| productes | tendencia_preus | boosting_setmanal | 1.109 | 1.077 | +0.032 |
| productes | conjunt | ridge_global | 1.073 | 1.059 | +0.014 |
| productes | tendencia_recent | boosting_setmanal | 1.109 | 1.031 | +0.078 |

Per al total, la validació selecciona **boosting_setmanal** (tendencia_preus). Per als productes, es tria el parell de variant i mètode amb el MAE mitjà més baix per a cadascun. Les dues referències setmanals també participen en la selecció.

| Variant seleccionada | Productes |
| --- | ---: |
| tendencia_recent | 1333 |
| referencia | 769 |
| conjunt | 306 |
| preus | 258 |
| tendencia | 209 |
| esdeveniments | 149 |
| tendencia_preus | 25 |

## Període final del 25 d’abril al 22 de maig de 2016

Aquest període ja s’havia examinat amb E1. Les seleccions es fixen amb la validació i els resultats següents tenen valor descriptiu.

| Objectiu | MAE E1 | MAE E2 |
| --- | ---: | ---: |
| Model triat per al total (unitats/dia) | 415.481 | 385.553 |
| Producte mitjà (unitats/producte/dia) | 1.159 | 1.127 |
| WAPE diari per producte (%) | 74.43 | 72.41 |
| Suma dels productes (unitats/dia) | 413.275 | 431.065 |

Les previsions del 23 de maig al 19 de juny de 2016 són a `previsio_total.csv` i `previsio_productes.csv`.
