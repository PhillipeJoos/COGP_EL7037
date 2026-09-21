# COGP — Evolución e interpretabilidad de pipelines de procesamiento de imágenes

Estructura del proyecto para comparar las estrategias A–D sobre varios datasets.

## Estructura

```
COGP_Project/
├── data/                        # .npy, fuera de git (ver .gitignore)
│   ├── FEI_1/ f1_train_data.npy, f1_train_label.npy, f1_test_*.npy
│   └── JAFFE/ ...
├── src/
│   ├── functionSet.py           # (tuyo) operadores base + bordes
│   ├── functionSet_extra.py     # operadores de textura
│   ├── primitives.py            # catálogo único: nombre, tipos, tags
│   ├── strategies.py            # A, B, C, D como filtros sobre el catálogo
│   ├── datasets.py              # registro de datasets
│   ├── experiment.py            # UNA corrida = (estrategia, dataset, semilla)
│   ├── evalGP.py, gp_tree.py, gp_restrict.py, strongGPDataType.py,
│   └── FEVal_norm_fast.py, saveFile2.py     # del repo original
├── run.py                       # lanzador de barridos
├── analysis/
│   ├── collect.py               # results/ -> summary_runs.csv, summary_strategy.csv
│   ├── building_blocks_freq.py  # qué operadores emergen
│   ├── compare_strategies.py    # Wilcoxon pareado + costo
│   └── plot_tree.py             # dibuja el mejor individuo de una corrida
└── results/<estrategia>/<dataset>/seed_XX/
        metrics.json  hof.pickle  logbook.pickle  run.log  tree.png
```

Del repo original faltan por copiar a `src/`: `gp_tree.py`, `gp_restrict.py`,
`strongGPDataType.py`, `FEVal_norm_fast.py`. `COGP_main.py` queda reemplazado
por `experiment.py` y puede archivarse.

## Uso

```bash
# prueba rápida (5 generaciones, 50 individuos) para verificar que todo corre
python run.py -s A -d FEI_1 --seeds 1 --population 50 --generations 5 --backend serial

# barrido real (multiprocessing es el backend por defecto)
python run.py -s A B C D -d FEI_1 --seeds 1-30 --workers 8

# una semilla puntual
python run.py -s B -d FEI_1 --seeds 7 --workers 8

# análisis
python analysis/collect.py
python analysis/building_blocks_freq.py --plot
python analysis/compare_strategies.py -d FEI_1
python analysis/plot_tree.py results/B/FEI_1/seed_03
```

### Semillas

`--seeds 1-30` son 30 corridas independientes con semillas 1…30 (es lo que pide
el enunciado: múltiples ejecuciones independientes). Para una sola:
`--seeds 7`. También vale `--seeds 1 5 9` o `--seeds 1-10,20`.

`run.py` salta las corridas que ya tienen `metrics.json`, así que si se corta
el barrido basta con volver a lanzar el mismo comando.

## Agregar una estrategia

Editar `src/strategies.py`:

```python
"E": {
    "label": "Bordes sin convolución aprendida",
    "include_tags": ["core", "edge"],
    "exclude": ["ConvF"],
    "description": "...",
},
```

`primitives.validate()` comprueba antes de correr que el pset siga siendo
cerrado (que exista camino de `filterData` a `histdata`). Si recortas de más,
falla en segundos en vez de después de dos horas de evolución.

## Agregar un dataset

1. Dejar los cuatro `.npy` en `data/<NOMBRE>/`, en escala de grises, shape `(N, H, W)`.
2. Agregar la entrada en `DATASETS` de `src/datasets.py`.
3. `python run.py -s A -d <NOMBRE> --seeds 1 --population 50 --generations 5 --backend serial`

## Agregar un operador

1. Escribirlo en `functionSet_extra.py` (2D → 2D, sin NaN/Inf).
2. Agregar la línea al `CATALOG` de `primitives.py` con su tag.
3. Si corresponde, sumar el nombre a `FAMILIAS` en `building_blocks_freq.py`.

## Dependencias

```
deap numpy scipy scikit-learn scikit-image pillow pandas matplotlib networkx
# scoop es opcional: solo si usas --backend scoop (no funciona bien en Windows)
```
