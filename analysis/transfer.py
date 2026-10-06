#!/usr/bin/env python3
"""
Transferencia entre datasets: ¿sirve en un dataset el árbol evolucionado en otro?

Para cada corrida del dataset ORIGEN se toma su mejor árbol tal cual (misma
estructura y mismos filtros), se usa como extractor de características en el
dataset DESTINO y solo se reentrena el clasificador (MinMax + LinearSVC, igual
que en la evolución). Se compara con:

  - el árbol NATIVO de la misma estrategia y semilla, evolucionado en destino;
  - LinearSVC sobre píxeles crudos (sin extractor).

Los árboles no dependen del tamaño de la imagen, así que se pueden aplicar
directamente. No se evoluciona nada: son segundos.

Uso:
    python analysis/transfer.py
    python analysis/transfer.py --strategies A B B1 --datasets FEI_1 JAFFE
"""

import argparse
import json
import os
import pickle
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn import preprocessing
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import cross_val_score
from sklearn.svm import LinearSVC

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import datasets                          # noqa: E402
import branch_importance as bi           # noqa: E402

warnings.filterwarnings("ignore", category=ConvergenceWarning)


def evaluar(extraer, datos):
    """(fitness de CV en train, accuracy de test) con el protocolo de COGP."""
    x_tr, y_tr, x_te, y_te = datos
    f_tr = np.asarray([np.ravel(extraer(im)) for im in x_tr], dtype=float)
    f_te = np.asarray([np.ravel(extraer(im)) for im in x_te], dtype=float)
    sc = preprocessing.MinMaxScaler().fit(f_tr)
    a, b = sc.transform(f_tr), sc.transform(f_te)
    cv = 100 * cross_val_score(LinearSVC(random_state=0), a, y_tr, cv=5).mean()
    test = 100 * LinearSVC(random_state=0).fit(a, y_tr).score(b, y_te)
    return round(cv, 2), round(test, 2), f_tr.shape[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--strategies", nargs="+", default=["A", "B", "B1"])
    ap.add_argument("--datasets", nargs=2, default=["FEI_1", "JAFFE"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3, 4, 5, 7, 13])
    args = ap.parse_args()

    datos = {d: datasets.load(d) for d in args.datasets}
    filas = []
    for d in args.datasets:
        cv, test, n = evaluar(lambda im: im, datos[d])
        print(f"Píxeles crudos en {d}: CV {cv}  test {test}  ({n} features)")
        filas.append({"strategy": "pixeles", "origen": d, "destino": d, "seed": 0,
                      "cv": cv, "test": test, "n_features": n})

    for s in args.strategies:
        _pset, toolbox = bi.pset_toolbox_de(s)
        for origen in args.datasets:
            for seed in args.seeds:
                run = os.path.join(RESULTS, s, origen, f"seed_{seed:02d}")
                if not os.path.exists(os.path.join(run, "hof.pickle")):
                    continue
                with open(os.path.join(run, "hof.pickle"), "rb") as f:
                    func = toolbox.compile(expr=pickle.load(f)[0])
                for destino in args.datasets:
                    try:
                        cv, test, n = evaluar(func, datos[destino])
                    except Exception as e:          # árbol que no aplica a ese tamaño
                        print(f"  [{s} {origen}->{destino} seed {seed}] falló: {e}")
                        continue
                    filas.append({"strategy": s, "origen": origen, "destino": destino,
                                  "seed": seed, "cv": cv, "test": test, "n_features": n})

    df = pd.DataFrame(filas)
    df.to_csv(os.path.join(RESULTS, "transfer.csv"), index=False)

    # Chequeo: el árbol nativo debe reproducir el test guardado en metrics.json.
    for _, r in df[(df.origen == df.destino) & (df.strategy != "pixeles")].iterrows():
        with open(os.path.join(RESULTS, r.strategy, r.origen, f"seed_{int(r.seed):02d}",
                               "metrics.json"), encoding="utf-8") as f:
            guardado = json.load(f)["test_accuracy"]
        if abs(guardado - r.test) > 0.01:
            print(f"  OJO: {r.strategy}/{r.origen}/seed {int(r.seed)} nativo da {r.test}, "
                  f"metrics.json dice {guardado}")

    arb = df[df.strategy != "pixeles"].copy()
    arb["tipo"] = np.where(arb.origen == arb.destino, "nativo", "transferido")
    print("\n=== Media ± std entre semillas (CV de train / test), por destino ===")
    t = (arb.groupby(["destino", "strategy", "tipo"])[["cv", "test", "n_features"]]
            .agg(["mean", "std"]).round(2))
    print(t.to_string())
    print(f"\nEscrito {os.path.join(RESULTS, 'transfer.csv')}")


if __name__ == "__main__":
    main()
