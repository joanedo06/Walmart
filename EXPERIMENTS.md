# Experiments de la pràctica

## Experiment 1 — feature engineering existent

El codi original, `practica.py`, la configuració, els resultats i les figures
es conserven als seus llocs. Els resultats són a `outputs/` i
`outputs/productes/`. No cal executar de nou l'experiment 1 per comparar-lo.

## Experiment 0 — variables originals

Configuració independent: `configs/experiment_0.json`.

### Consultar la comparació amb Marimo

```bash
.venv/bin/marimo edit experiments.py
```

Aquest quadern independent mostra el resultat principal, les taules de MAE
amb selector de total/productes, les configuracions escollides per família
i el gràfic comparatiu. Només llegeix resultats guardats; no entrena models.
El quadern original `practica.py` es conserva íntegrament.

### Executar l'experiment

```bash
.venv/bin/python -m ca2_forecast.experiment_0
```

Resultats nous a `outputs/experiment_0/`:

- `informe.md`: explicació dels dos conjunts d'entrada i resultats.
- `comparacio_experiments.csv`: MAE de validació d'E0 i E1 per configuració.
- `comparacio_families.csv`: configuracions de cada família escollides amb validació.
- `figures/comparacio_mae_experiments.png`: comparació visual dels MAE.
- `validacio_blocs.csv`, `comparacio_models.csv` i `prediccions_validacio.csv`: total.
- `productes/validacio_blocs.csv` i `productes/comparacio_models.csv`: productes.
- `selection.json` i `productes/selection.json`: seleccions anteriors al test.
- `metriques_test.csv`, `prediccions_test.csv` i equivalents de productes:
  avaluació descriptiva del període final ja examinat.
- `previsio_28_dies.csv` i `productes/previsio_28_dies.csv`: futur de 28 dies.
- `training_rows.csv`: índexs d'inici/final, files, llavors i empremtes del mostreig.
- `encodings.json`: columnes codificades en cada bloc, ajustades sense dades futures.
- `manifest.json`: configuració, paràmetres, empremtes i comprovació de conservació d'E1.

E0 rep dia de la setmana, mes, any, esdeveniments i `snap_CA`; els models de
productes reben també departament. Només s'afegeixen codificacions de categories.
No hi ha preus ni variables construïdes a partir de les vendes. Les vendes
continuen essent l'objectiu. E0 aprèn sobretot patrons del calendari;
E1 també utilitza informació de les vendes passades.

Les referències setmanals utilitzen el mateix històric en tots dos experiments.
Són comparadors comuns i han de donar exactament els mateixos errors.
Es mantenen els 12 blocs, l'horitzó, el warmup de 371 dies, el mostreig de
32 dates per producte, les llavors i els paràmetres originals dels models.

La comanda rebutja carpetes existents. Per repetir E0 sense sobreescriure res:

```bash
.venv/bin/python -m ca2_forecast.experiment_0 --output-dir outputs/experiment_0_repeticio
```

La comparació requereix els diagnòstics locals complets d'E1, incloent-hi
`outputs/productes/validacio_blocs.csv`, que la distribució inicial no versiona.
Si falten o no coincideixen les dades/configuracions, el programa s'atura.
No regenera E1 automàticament.

## Comprovacions

```bash
.venv/bin/python -m unittest discover -s tests -v
```

Les proves noves comproven que E0 no llegeix les vendes com a predictors,
que les etiquetes i dates mostrejades coincideixen amb E1, que les categories
futures no intervenen en la codificació i que les destinacions protegides
o existents es rebutgen. No s'ha implementat cap experiment addicional.
