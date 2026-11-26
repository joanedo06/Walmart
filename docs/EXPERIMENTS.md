# Experiments de la pràctica

## Experiment 1 — feature engineering existent

El quadern `quaderns/analisi_experiment_1.py` mostra els resultats del total de `outputs/experiment_1/`
i els resultats per producte de `outputs/experiment_1/productes/`. No cal executar de nou l'experiment 1 per comparar-lo.

## Experiment 0 — variables originals

Configuració independent: `configs/experiment_0.json`.

### Consultar la comparació amb Marimo

```bash
.venv/bin/marimo edit quaderns/comparacio_experiments.py
```

Aquest quadern independent mostra el resultat principal, les taules de MAE
amb selector de total/productes, les configuracions escollides per família
i el gràfic comparatiu. Només llegeix resultats guardats; no entrena models.
El quadern original `quaderns/analisi_experiment_1.py` es conserva íntegrament.

### Executar l'experiment

```bash
.venv/bin/python -m ca2_forecast.experiment_0
```

Comparacions entre E0 i E1 a `outputs/experiment_1/`:

- `comparacio_experiments.csv`: MAE de validació d'E0 i E1 per configuració.
- `comparacio_families.csv`: configuracions de cada família escollides amb validació.

Resultats nous a `outputs/experiment_0/`:

- `informe.md`: explicació dels dos conjunts d'entrada i resultats.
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
.venv/bin/python -m ca2_forecast.experiment_0 --output-dir outputs/experiment_0/repeticions/nova_execucio
```

La comparació requereix els diagnòstics locals complets d'E1, incloent-hi
`outputs/experiment_1/productes/validacio_blocs.csv`, que la distribució inicial no versiona.
Si falten o no coincideixen les dades/configuracions, el programa s'atura.
No regenera E1 automàticament.

## Comprovacions

```bash
.venv/bin/python -m unittest discover -s tests -v
```

Les proves noves comproven que E0 no llegeix les vendes com a predictors,
que les etiquetes i dates mostrejades coincideixen amb E1, que les categories
futures no intervenen en la codificació i que les destinacions protegides
o existents es rebutgen.

## Experiment 2 — noves variables sobre E1

Des de la carpeta de la pràctica, executa `uv run python scripts/experiment_2.py`. Per
repetir una execució, indica una carpeta nova amb `--output-dir`.

| Fitxer dins ca2_forecast/experiment_2/ | Funció |
| --- | --- |
| features.py | Distàncies, tendència i preus històrics per producte. |
| design.py | Afegeix cada grup de variables a les mateixes files d’E1. |
| run.py | Entrena, valida, selecciona i prediu. |
| report.py | Escriu l’informe amb els resultats dels CSV. |

- **Esdeveniments.** Dies des de l’esdeveniment anterior i fins al següent del calendari, comptant les dues columnes d’esdeveniments. Valen zero el mateix dia i −1 quan el calendari s’acaba sense cap esdeveniment en aquella direcció.
- **Tendència.** Mitjana de vendes dels darrers 28 dies observats menys la dels 28 anteriors. Es calcula per botiga o per producte i es manté durant el bloc.
- **Preus.** Per a cada producte es manté l’últim preu setmanal conegut abans de l’origen. Es considera observada una setmana quan ja n’ha passat almenys un dia. S’inclouen el preu, el quocient respecte a la mediana de les setmanes amb preu observat i el canvi percentual respecte a set dies abans. Per a dates dins del bloc, aquesta comparació també aplica el preu congelat. Si falta històric, s’utilitzen indicadors explícits i valors neutres (preu 0, quocient 1 o canvi 0).
- **Conjunt.** Combina esdeveniments i tendència per al total. Per als productes inclou també els preus.

Cada fila d’entrenament pertany a un bloc històric de 28 dies alineat amb el bloc de previsió. Les variables noves de vendes i preus utilitzen l’històric anterior a aquell bloc. Es conserva el mostreig d’E1 de 32 dates per producte, els models, les llavors i els 12 blocs. La selecció minimitza el MAE mitjà de validació entre variants, models i referències, tant al total com individualment per als 3.049 productes. L’E1 guardat serveix de comparació.

Els resultats són a [outputs/experiment_2/informe.md](../outputs/experiment_2/informe.md).
`comparacio_e1_e2.csv` mostra l’efecte de cada variant respecte al mateix model d’E1.
`seleccio.json` recull les decisions preses abans del test. Els CSV de test inclouen
els valors observats i els CSV de previsió cobreixen els 28 dies posteriors.
