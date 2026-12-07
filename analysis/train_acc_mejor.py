#!/usr/bin/env python3
"""
Accuracy de TRAIN (el SVM evaluado sobre las mismas imágenes con que se entrenó)
del mejor árbol de cada corrida, para ponerlo junto al CV de la evolución y al
test (figura critica1_sobreajuste). Mismo escalado (MinMax) y SVM que
experiment.py / sobreajuste_cv.py. Incluye los píxeles como control.

    python analysis/train_acc_mejor.py -d FEI_1 JAFFE JAFFE_SI KTH -s A B C D
Escribe results/train_acc_mejor.csv
"""
import argparse
import glob
import os
import pickle
import sys
import warnings

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
warnings.filterwarnings("ignore")

from sklearn import preprocessing  # noqa: E402
from sobreajuste_cv import svm  # noqa: E402


def train_test(tr, te, y_tr, y_te, ds):
    sc = preprocessing.MinMaxScaler()
    tr_n, te_n = sc.fit_transform(tr), sc.transform(te)
    m = svm(ds).fit(tr_n, y_tr)
    return round(100 * m.score(tr_n, y_tr), 2), round(100 * m.score(te_n, y_te), 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-d", "--datasets", nargs="+", default=["FEI_1", "JAFFE", "JAFFE_SI", "KTH"])
    ap.add_argument("-s", "--strategies", nargs="+", default=["A", "B", "C", "D"])
    args = ap.parse_args()
    import branch_importance as bi
    import datasets

    filas = []
    for ds in args.datasets:
        x_tr, y_tr, x_te, y_te = datasets.load(ds)
        tr_px = x_tr.reshape(len(x_tr), -1).astype(float)
        te_px = x_te.reshape(len(x_te), -1).astype(float)
        a, t = train_test(tr_px, te_px, y_tr, y_te, ds)
        filas.append(dict(dataset=ds, strategy="pixeles", seed=0, train_acc=a, test=t))
        print(f"{ds} píxeles: train {a}  test {t}")
        for s in args.strategies:
            _pset, toolbox = bi.pset_toolbox_de(s)
            for d in sorted(glob.glob(os.path.join(RESULTS, s, ds, "seed_*"))):
                with open(os.path.join(d, "hof.pickle"), "rb") as f:
                    ind = pickle.load(f)[0]
                func = toolbox.compile(expr=ind)
                tr = np.asarray([np.asarray(func(x_tr[i])) for i in range(len(y_tr))])
                te = np.asarray([np.asarray(func(x_te[i])) for i in range(len(y_te))])
                a, t = train_test(tr, te, y_tr, y_te, ds)
                filas.append(dict(dataset=ds, strategy=s, seed=int(d[-2:]), train_acc=a, test=t))
                print(f"  {s} {os.path.basename(d)}: train {a}  test {t}")
    out = os.path.join(RESULTS, "train_acc_mejor.csv")
    pd.DataFrame(filas).to_csv(out, index=False)
    print("Escrito", out)


if __name__ == "__main__":
    main()
