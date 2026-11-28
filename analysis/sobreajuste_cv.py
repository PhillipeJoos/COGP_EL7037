#!/usr/bin/env python3
"""
¿El fitness de CV está inflado por la selección? (crítica: "COGP gana en unos
datasets y en otros no").

El fitness es la CV con UNA partición fija (GroupKFold(5) por persona en
JAFFE_SI; 5 folds estratificados con semilla fija en el resto). Tras ~25.000
evaluaciones, el mejor árbol puede ser el que mejor calza con ESA partición
(maldición del ganador), no el que mejor generaliza.

Prueba: se re-evalúan los árboles del Hall of Fame con otra partición que la
evolución nunca vio:
  - JAFFE_SI: dejar una persona fuera (LeaveOneGroupOut, 7 folds).
  - Resto:    5 folds estratificados con otra semilla (shuffle, random_state=123).
Si cv_evolucion >> cv_otra, el fitness estaba sobreajustado a la partición.
Control: los píxeles crudos con el mismo escalado y SVM (no pasaron por la
selección, así que no deberían caer).

    python analysis/sobreajuste_cv.py -d JAFFE_SI KTH -s A B C D --top 10
Escribe results/sobreajuste_cv.csv.
"""

import argparse
import glob
import os
import pickle
import sys
import warnings

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
warnings.filterwarnings("ignore")

from sklearn import preprocessing  # noqa: E402
from sklearn.model_selection import (GroupKFold, LeaveOneGroupOut, StratifiedKFold,  # noqa: E402
                                     cross_val_score)
from sklearn.svm import LinearSVC  # noqa: E402


def svm(ds):
    # KTH se corrió con --svm-primal (LinearSVC(dual=False)), igual que experiment.py
    return LinearSVC(random_state=0, dual=False) if ds == "KTH" else LinearSVC(random_state=0)


def particiones(ds, y, g):
    if g is not None:
        return GroupKFold(5), LeaveOneGroupOut(), "LOPO (7 folds)"
    # cv=5 es lo que usa experiment.py: StratifiedKFold(5) sin barajar (partición fija)
    return 5, StratifiedKFold(5, shuffle=True, random_state=123), "5 folds, otra semilla"


def medir(tr, te, y_tr, y_te, g, cv_ev, cv_otra, ds):
    sc = preprocessing.MinMaxScaler()
    tr_n, te_n = sc.fit_transform(tr), sc.transform(te)
    a = 100 * cross_val_score(svm(ds), tr_n, y_tr, cv=cv_ev, groups=g).mean()
    b = 100 * cross_val_score(svm(ds), tr_n, y_tr, cv=cv_otra, groups=g).mean()
    t = 100 * svm(ds).fit(tr_n, y_tr).score(te_n, y_te)
    return round(a, 2), round(b, 2), round(t, 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-d", "--datasets", nargs="+", default=["JAFFE_SI"])
    ap.add_argument("-s", "--strategies", nargs="+", default=["A", "B", "C", "D"])
    ap.add_argument("--top", type=int, default=10, help="árboles del HOF por corrida")
    args = ap.parse_args()

    import branch_importance as bi
    import datasets

    filas = []
    for ds in args.datasets:
        x_tr, y_tr, x_te, y_te = datasets.load(ds)
        g = datasets.load_groups(ds)
        cv_ev, cv_otra, desc = particiones(ds, y_tr, g)
        px = medir(x_tr.reshape(len(x_tr), -1).astype(float), x_te.reshape(len(x_te), -1).astype(float),
                   y_tr, y_te, g, cv_ev, cv_otra, ds)
        filas.append(dict(dataset=ds, strategy="pixeles", seed=0, rank=0, otra_cv=desc,
                          cv_evolucion=px[0], cv_otra=px[1], test=px[2]))
        print(f"{ds} píxeles: cv evolución {px[0]}  {desc} {px[1]}  test {px[2]}")
        for s in args.strategies:
            _pset, toolbox = bi.pset_toolbox_de(s)
            for d in sorted(glob.glob(os.path.join(RESULTS, s, ds, "seed_*"))):
                with open(os.path.join(d, "hof.pickle"), "rb") as f:
                    hof = pickle.load(f)
                for rank, ind in enumerate(hof[:args.top]):
                    try:
                        func = toolbox.compile(expr=ind)
                        tr = np.asarray([np.asarray(func(x_tr[i])) for i in range(len(y_tr))])
                        te = np.asarray([np.asarray(func(x_te[i])) for i in range(len(y_te))])
                        r = medir(tr, te, y_tr, y_te, g, cv_ev, cv_otra, ds)
                    except Exception as e:  # noqa: BLE001
                        print(f"  {d} #{rank}: error {e}")
                        continue
                    seed = int(d[-2:])
                    filas.append(dict(dataset=ds, strategy=s, seed=seed, rank=rank, otra_cv=desc,
                                      cv_evolucion=r[0], cv_otra=r[1], test=r[2], size=len(ind)))
                print(f"  {s} {os.path.basename(d)}: mejor -> cv evolución {filas[-len(hof[:args.top])]['cv_evolucion']}"
                      f"  otra {filas[-len(hof[:args.top])]['cv_otra']}  test {filas[-len(hof[:args.top])]['test']}")

    df = pd.DataFrame(filas)
    out = os.path.join(RESULTS, "sobreajuste_cv.csv")
    df.to_csv(out, index=False)
    ev = df[df.strategy != "pixeles"]
    print("\nPromedio por dataset (árboles del HOF):")
    print(ev.groupby("dataset")[["cv_evolucion", "cv_otra", "test"]].mean().round(2).to_string())
    print("\nSolo el mejor de cada corrida (rank 0):")
    print(ev[ev["rank"] == 0].groupby("dataset")[["cv_evolucion", "cv_otra", "test"]].mean().round(2).to_string())
    print("\nCorrelación (Spearman) dentro del HOF, por dataset:")
    for ds, sub in ev.groupby("dataset"):
        print(f"  {ds}: cv_evolucion~test {sub.cv_evolucion.corr(sub.test, method='spearman'):.2f}  "
              f"cv_otra~test {sub.cv_otra.corr(sub.test, method='spearman'):.2f}")
    print(f"\nEscrito {out}")


if __name__ == "__main__":
    main()
