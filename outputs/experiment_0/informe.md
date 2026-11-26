# Experiment 0: variables originals i comparació amb l'experiment 1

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

- Mateixos 12 blocs: 2015-05-25 — 2016-04-24.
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

| Mètode | MAE E0 | MAE E1 | Reducció amb E1 (%) |
| --- | --- | --- | --- |
| setmana_anterior | 423.357 | 423.357 | 0.000 |
| mitjana_4_setmanes | 415.763 | 415.763 | 0.000 |
| ridge_1 | 1022.463 | 475.095 | 53.534 |
| ridge_10 | 1022.840 | 470.733 | 53.978 |
| ridge_100 | 1026.310 | 465.559 | 54.638 |
| random_forest_leaf3 | 1042.994 | 447.043 | 57.139 |
| random_forest_leaf10 | 1107.865 | 470.182 | 57.560 |
| boosting_leaves7 | 965.819 | 406.840 | 57.876 |
| boosting_leaves15 | 899.304 | 415.939 | 53.749 |

E0 selecciona **mitjana_4_setmanes**, amb MAE **415.763**.
E1 seleccionava **boosting_leaves7**, amb MAE **406.840**.
Les referències també poden guanyar la selecció.

## MAE de validació per producte

| Mètode | MAE E0 | MAE E1 | Reducció amb E1 (%) |
| --- | --- | --- | --- |
| setmana_anterior | 1.253 | 1.253 | 0.000 |
| mitjana_4_setmanes | 1.095 | 1.095 | 0.000 |
| ridge_global | 1.414 | 1.073 | 24.093 |
| random_forest_global | 1.440 | 1.117 | 22.412 |
| boosting_global | 1.427 | 1.109 | 22.271 |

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
