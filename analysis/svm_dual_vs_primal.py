#!/usr/bin/env python3
"""
¿Cambia el resultado según el solver de LinearSVC? (hipótesis H1, feedback del Avance 4)

Las corridas de KTH usan LinearSVC(dual=False) (--svm-primal). El código
original usa el dual por defecto, que en KTH llega al tope de 1000 iteraciones
sin converger. Si el COGP del paper sufrió eso, su 78.49 estaría castigado y
explicaría parte de por qué nuestras corridas lo superan.

Para cada corrida se toma el mejor árbol (hof[0]), se extraen las features
UNA vez y se mide CV (5 folds, como evalTrain) y test con los dos solvers.
También se mide el caso más simple: LinearSVC sobre píxeles (MinMax), sin GP.
Un solo hilo; en KTH tarda unos minutos.

Uso:
    python analysis/svm_dual_vs_primal.py
    python analysis/svm_dual_vs_primal.py -s A B C -d KTH FEI_1
"""

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import glob
import pickle
import sys
import time
import warnings

import numpy as np
import pandas as pd
from sklearn import preprocessing
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import GroupKFold, cross_val_score
from sklearn.svm import LinearSVC

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

SOLVERS = {"dual": dict(), "primal": dict(dual=False)}


def medir(tr, y_tr, te, y_te, cv, groups):
    """CV y test con cada solver, igual que evalTrain/evalTest (MinMax + LinearSVC)."""
    scaler = preprocessing.MinMaxScaler()
    tr_n = scaler.fit_transform(tr)
    te_n = scaler.transform(te)
    out = {}
    for nombre, kw in SOLVERS.items():
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always", ConvergenceWarning)
            cv_acc = 100 * cross_val_score(LinearSVC(random_state=0, **kw), tr_n, y_tr,
                                           cv=cv, groups=groups).mean()
            test_acc = 100 * LinearSVC(random_state=0, **kw).fit(tr_n, y_tr).score(te_n, y_te)
        out[f"cv_{nombre}"] = round(cv_acc, 2)
        out[f"test_{nombre}"] = round(test_acc, 2)
        out[f"avisos_{nombre}"] = sum(issubclass(x.category, ConvergenceWarning) for x in w)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-s", "--strategies", nargs="+", default=["A", "Aw", "B", "C", "Dw"])
    ap.add_argument("-d", "--datasets", nargs="+", default=["KTH"])
    ap.add_argument("-o", "--output", default=os.path.join(RESULTS, "svm_dual_vs_primal.csv"))
    args = ap.parse_args()

    import branch_importance as bi
    import datasets

    filas = []
    for ds in args.datasets:
        x_tr, y_tr, x_te, y_te = datasets.load(ds)
        g = datasets.load_groups(ds)
        cv = GroupKFold(5) if g is not None else 5

        # Caso más simple: píxeles, sin GP.
        r = medir(x_tr.reshape(len(x_tr), -1), y_tr, x_te.reshape(len(x_te), -1), y_te, cv, g)
        filas.append({"dataset": ds, "strategy": "píxeles", "seed": 0, "n_features":
                      x_tr[0].size, "svm_corrida": "-", "fitness_guardado": np.nan, **r})
        print(f"{ds} píxeles: {r}", flush=True)

        for s in args.strategies:
            for d in sorted(glob.glob(os.path.join(RESULTS, s, ds, "seed_*"))):
                t0 = time.time()
                _pset, toolbox = bi.pset_toolbox_de(s)
                with open(os.path.join(d, "hof.pickle"), "rb") as f:
                    ind = pickle.load(f)[0]
                func = toolbox.compile(expr=ind)
                tr = np.asarray([np.asarray(func(x)) for x in x_tr])
                te = np.asarray([np.asarray(func(x)) for x in x_te])
                import json
                with open(os.path.join(d, "metrics.json"), encoding="utf-8") as f:
                    m = json.load(f)
                r = medir(tr, y_tr, te, y_te, cv, g)
                fila = {"dataset": ds, "strategy": s, "seed": int(d[-2:]),
                        "n_features": tr.shape[1], "svm_corrida": m.get("svm", "LinearSVC"),
                        "fitness_guardado": m["train_fitness"],
                        "test_guardado": m["test_accuracy"], **r}
                filas.append(fila)
                print(f"{s}/{ds}/seed_{d[-2:]} ({time.time() - t0:.0f} s): "
                      f"guardado CV {m['train_fitness']} test {m['test_accuracy']} | "
                      f"dual CV {r['cv_dual']} test {r['test_dual']} ({r['avisos_dual']} avisos) | "
                      f"primal CV {r['cv_primal']} test {r['test_primal']}", flush=True)

    df = pd.DataFrame(filas)
    df.to_csv(args.output, index=False)
    print(f"\nEscrito {args.output}")
    cols = ["cv_dual", "cv_primal", "test_dual", "test_primal", "avisos_dual"]
    print(df.groupby(["dataset", "strategy"], sort=False)[cols].mean().round(2).to_string())


if __name__ == "__main__":
    main()
