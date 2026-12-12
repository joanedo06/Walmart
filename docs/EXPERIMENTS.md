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
| boosting_setmanal.py | Entrena les variants del boosting i ajusta les prediccions per departament i dia de la setmana. |
| report.py | Escriu l’informe amb els resultats dels CSV. |

- **Esdeveniments.** Dies des de l’esdeveniment anterior i fins al següent del calendari, comptant les dues columnes d’esdeveniments. Valen zero el mateix dia i −1 quan el calendari s’acaba sense cap esdeveniment en aquella direcció.
- **Tendència.** Mitjana de vendes dels darrers 28 dies observats menys la dels 28 anteriors. Es calcula per botiga o per producte i es manté durant el bloc.
- **Preus.** Per a cada producte es manté l’últim preu setmanal conegut abans de l’origen. Es considera observada una setmana quan ja n’ha passat almenys un dia. S’inclouen el preu, el quocient respecte a la mediana de les setmanes amb preu observat i el canvi percentual respecte a set dies abans. Per a dates dins del bloc, aquesta comparació també aplica el preu congelat. Si falta històric, s’utilitzen indicadors explícits i valors neutres (preu 0, quocient 1 o canvi 0).
- **Conjunt.** Combina esdeveniments i tendència als models entrenats directament sobre el total. Els models per producte, inclòs el boosting que després suma les prediccions, combinen també els preus.

Cada fila d’entrenament pertany a un bloc històric de 28 dies alineat amb el bloc de previsió. Les variables noves de vendes i preus utilitzen l’històric anterior a aquell bloc. Ridge i Random Forest mantenen les 32 dates per producte d’E1. Les variants del boosting setmanal utilitzen les mateixes 96 dates per producte. Tots es comparen en els mateixos 12 blocs. La selecció minimitza el MAE mitjà de validació entre variants, models i referències, tant al total com individualment per als 3.049 productes. L’E1 guardat serveix de comparació.

La variant `tendencia_recent` participa en la selecció per producte. Incorpora mitjanes recents, la freqüència de dies amb venda, els dies des de l’última venda i les vendes del mateix dia de la setmana. Cada valor es calcula amb l’històric disponible a l’inici del bloc. Després de l’ajust per departament, arrodoneix a unitats senceres. A cada setmana de previsió, assigna les unitats pendents als dies amb les fraccions més grans perquè la suma coincideixi amb el volum setmanal arrodonit de l’article.

La selecció per producte compara **12 candidats**. Ridge, Random Forest i boosting proven les variants de tendència, preus i conjunt. També hi ha el boosting amb tendència recent i les dues referències. `esdeveniments` i `tendencia_preus` competeixen al total de la botiga. La variant conjunta de productes incorpora les distàncies a esdeveniments.

Els resultats són a [outputs/experiment_2/informe.md](../outputs/experiment_2/informe.md).
`comparacio_e1_e2.csv` compara cada variant amb el model corresponent d’E1. Per al boosting setmanal, la referència és el boosting d’E1 de cada nivell.
`seleccio.json` recull les decisions preses abans del test. Els CSV de test inclouen
els valors observats i els CSV de previsió cobreixen els 28 dies posteriors.

### Prova addicional de preus per producte

Comparem el boosting amb tendència i vendes recents amb una variant que hi afegeix les variables de preu d’E2. Reentrenem totes dues amb les mateixes 96 dates per article, la mateixa configuració i el mateix ajust i arrodoniment setmanals. El preu de cada article es manté al darrer valor conegut a l’inici de cada bloc.

| Variant | MAE en els 12 blocs de validació | MAE al test final de 28 dies |
| --- | ---: | ---: |
| Tendència i vendes recents | 1,0311 | 1,1143 |
| Tendència, vendes recents i preus | 1,0324 | 1,1178 |

El MAE s’expressa en unitats per article i dia. Afegir els preus millora 5 dels 12 blocs i, en la mitjana de validació per article, millora 1.378 articles, empitjora 1.418 i empata en 253. Amb un sol model per als 3.049 articles, tendència i vendes recents obté un MAE lleugerament més baix de mitjana tant en validació com al test.

Si sumem les previsions per dia, el MAE de validació del total és de 463,26 unitats amb tendència i vendes recents i de 460,60 si hi afegim els preus. El boosting amb tendència i preus obté 344,07 als mateixos blocs.

### Selecció ampliada per article

Amb la configuració de referència, comparem també els boostings amb esdeveniments i amb tendència i preus per article, als mateixos 12 blocs de validació. El MAE s’expressa en unitats per article i dia.

| Variant | MAE de validació | MAE al test de 28 dies | Articles triats entre 14 candidats |
| --- | ---: | ---: | ---: |
| Tendència i vendes recents | 1,0311 | 1,1143 | 1.346 |
| Tendència i Preus | 1,0771 | 1,1632 | 25 |
| Esdeveniments | 1,0939 | 1,1747 | 28 |

En ampliar la tria de 12 a 14 candidats, 53 articles passen a una de les variants afegides. El MAE al test de la selecció per article passa d’1,1274 a 1,1279. Si apliquem l’arrodoniment setmanal a les dues variants afegides, el MAE al test baixa a 1,1413 per a tendència i preus i a 1,1552 per a esdeveniments.

### Ajust dels hiperparàmetres del boosting

Provem 27 combinacions amb 7, 15 o 31 fulles, taxes d’aprenentatge de 0,04, 0,07 o 0,10 i 80, 160 o 240 iteracions. Fem una primera selecció als blocs 1, 6 i 12 i comparem dues finalistes i la configuració de referència als 12 blocs. Per al total usem tendència i preus, i per article, tendència i vendes recents. La configuració de 7 fulles, 0,10 i 240 iteracions obté el MAE de validació més baix als dos nivells. L’aturada anticipada es manté desactivada.

| Objectiu | MAE de validació de referència → ajustat | MAE al test de referència → ajustat |
| --- | ---: | ---: |
| Total, unitats al dia | 344,07 → 342,67 | 385,55 → 356,41 |
| Per article, unitats per article i dia | 1,0311 → 1,0296 | 1,1143 → 1,1118 |

Amb els altres hiperparàmetres fixats als valors guanyadors, reduir de 15 a 7 fulles millora 11 dels 12 blocs per article. Augmentar de 160 a 240 iteracions millora 9 dels 12 blocs per al total. La presentació mostra la previsió amb els hiperparàmetres ajustats al test final del total. [Prediccions diàries del test ajustat](../outputs/experiment_2/analisi/test_total_hiperparametres.csv)

### Boosting per reduir l’error del total diari

El boosting de l’experiment 2 prediu les vendes de cada producte i les suma per dia. El criteri de comparació és el MAE d’aquesta suma, en unitats per dia de botiga. Les variants esdeveniments, tendència, preus, tendència amb preus i conjunt comparteixen els retards d’E2, inclòs `lag_371`. La comparació de 32 i 96 dates de la taula següent correspon a la variant amb preus. Augmenta la mostra de 32 a 96 dates per producte. Després ajusta les previsions amb les vendes recents de cada departament.

Per exemple, per ajustar els dissabtes es compara la mediana dels quatre dissabtes anteriors amb la dels quatre dissabtes previstos del departament. Les previsions de dissabte dels seus productes es multipliquen per l’arrel quadrada del quocient entre la mediana observada i la prevista. Això corregeix parcialment el nivell i conserva les diferències entre els quatre dissabtes previstos.

| MAE del total diari | Boosting amb preus original | 96 dates per producte | 96 dates i ajust setmanal |
| --- | ---: | ---: | ---: |
| Primers 8 blocs de validació, utilitzats per investigar variants | 386,52 | 385,16 | 344,38 |
| Últims 4 blocs de validació, amb la variant ja fixada | 395,01 | 374,46 | 352,67 |
| Validació completa | 389,35 | 381,59 | 347,14 |
| Test final de 28 dies | 365,83 | 411,70 | 385,70 |

La millora en validació arriba a 9 dels 12 blocs. El cap de setmana continua concentrant els errors més grans. Els dies 19 i 20 de març de 2016 les vendes van baixar bruscament. El diumenge 20 la botiga va vendre 2.300 unitats, davant de les 5.661 previstes pel boosting original i les 5.569 de la variant. El test final també mostra un límit de la correcció: en aquell període la variant subestima les vendes en 331 unitats diàries de mitjana, davant de les 265 de l’original.

Es pot repetir la comparació en una carpeta nova amb `uv run python scripts/experiment_2.py --boosting-setmanal --output-dir outputs/repeticio_boosting_setmanal`. Els resultats inclouen les [mètriques per bloc](../outputs/experiment_2_boosting_setmanal/metriques_blocs.csv), els [totals diaris](../outputs/experiment_2_boosting_setmanal/total_diari.csv), el [MAE de validació de cada producte](../outputs/experiment_2_boosting_setmanal/mae_validacio_productes.csv) i la [previsió dels 28 dies següents](../outputs/experiment_2_boosting_setmanal/previsio_productes.csv).
