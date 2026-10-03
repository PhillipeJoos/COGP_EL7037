#!/usr/bin/env python3
"""
Diagnóstico del split de JAFFE (no corre GP; tarda segundos).

Responde cuatro preguntas usando clasificadores sobre PÍXELES CRUDOS, que son
baratos y tienen referencia directa en la Tabla V de Bi et al. (2019):

  1. ¿Nuestro split es "del mismo tipo" que el del paper?
     -> SVM / KNN(k=1) / LR sobre píxeles en NUESTRO split vs. la Tabla V.
  2. ¿Hay fuga por identidad (misma persona, misma expresión en train y test)?
     -> % de imágenes de test con un "gemelo" en train, y lo mismo dentro de
        la CV de 5 folds que usa el fitness.
  3. ¿Cuánto cambia la accuracy SOLO por cambiar qué imágenes caen en test?
     -> LinearSVC en 30 splits aleatorios distintos (semilla del split).
  4. ¿Qué pasa si separamos por persona (protocolo independiente del sujeto)?
     -> LinearSVC con LeaveOneGroupOut (deja una persona fuera cada vez).

Uso:
    python scripts/diagnose_split.py
"""

import os
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (LeaveOneGroupOut, StratifiedKFold,
                                     train_test_split)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import LinearSVC
from sklearn.exceptions import ConvergenceWarning
import warnings

warnings.filterwarnings("ignore", category=ConvergenceWarning)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import datasets                       # noqa: E402
import prepare_jaffe as pj            # noqa: E402

SPLIT_SEED_ACTUAL = 1                 # el --seed con que se crearon los .npy
TRAIN_SIZE = 140 / 213

# Tabla V de Bi et al. (2019), JAFFE, Mean±Std sobre 30 corridas.
PAPER = {"SVM": "91.06 ± 0.73", "KNN (k=1)": "71.21 ± 0.00",
         "LR": "89.39 ± 0.00", "COGP": "86.41 ± 3.14"}


def flat(X):
    return X.reshape(len(X), -1)


def acc_modelo(nombre, Xtr, ytr, Xte, yte):
    """Misma normalización que COGP: MinMax ajustado SOLO en train."""
    sc = MinMaxScaler().fit(flat(Xtr))
    a, b = sc.transform(flat(Xtr)), sc.transform(flat(Xte))
    modelo = {"SVM": LinearSVC(random_state=0),
              "KNN (k=1)": KNeighborsClassifier(n_neighbors=1),
              "LR": LogisticRegression(max_iter=2000)}[nombre]
    return 100 * modelo.fit(a, ytr).score(b, yte)


def tiene_gemelo(claves_eval, claves_ref):
    """Fracción de imágenes de eval cuya (persona, expresión) existe en ref."""
    ref = set(claves_ref)
    return 100 * np.mean([k in ref for k in claves_eval])


def main():
    X, y, posers = pj.cargar_imagenes(os.path.join(ROOT, "data", "jaffe"))
    claves = np.array([f"{p}-{e}" for p, e in zip(posers, y)])

    # --- 0. Reproducir el split actual y verificar que es EL MISMO --------
    Xtr, Xte, ytr, yte, ktr, kte = train_test_split(
        X, y, claves, train_size=TRAIN_SIZE, stratify=y,
        random_state=SPLIT_SEED_ACTUAL)
    x_tr_npy, y_tr_npy, x_te_npy, y_te_npy = datasets.load("JAFFE")
    mismo = (np.allclose(Xtr, x_tr_npy) and np.array_equal(ytr, y_tr_npy)
             and np.allclose(Xte, x_te_npy) and np.array_equal(yte, y_te_npy))
    print("=" * 70)
    print(f"0) Split reproducido == .npy usados en los experimentos: {mismo}")
    if not mismo:
        print("   OJO: no calza; lo que sigue describe OTRO split.")
    print(f"   train={len(ytr)}  test={len(yte)}  "
          f"personas={len(np.unique(posers))}")

    # --- 1. Baselines de píxeles en nuestro split vs. el paper ------------
    print("=" * 70)
    print("1) Píxeles crudos en NUESTRO split vs. Tabla V del paper")
    print(f"   {'modelo':<11}{'nuestro':>10}   {'paper (mean±std)':>18}")
    for m in ("SVM", "KNN (k=1)", "LR"):
        print(f"   {m:<11}{acc_modelo(m, Xtr, ytr, Xte, yte):>9.2f}%   {PAPER[m]:>18}")
    print(f"   {'COGP':<11}{'(ver A)':>10}   {PAPER['COGP']:>18}")

    # --- 2. Fuga por identidad -------------------------------------------
    print("=" * 70)
    print("2) Fuga por identidad: ¿la misma persona con la misma expresión")
    print("   aparece en el conjunto con que se entrena?")
    print(f"   test con gemelo en train:            {tiene_gemelo(kte, ktr):5.1f}%")
    # Misma CV que cross_val_score(cv=5) para clasificadores:
    # StratifiedKFold(5) SIN shuffle.
    frac, cv_svm = [], []
    for i_tr, i_va in StratifiedKFold(n_splits=5).split(flat(Xtr), ytr):
        frac.append(tiene_gemelo(ktr[i_va], ktr[i_tr]))
        cv_svm.append(acc_modelo("SVM", Xtr[i_tr], ytr[i_tr], Xtr[i_va], ytr[i_va]))
    print(f"   fold de validación con gemelo (CV):  {np.mean(frac):5.1f}%")
    print(f"   -> LinearSVC píxeles: CV={np.mean(cv_svm):.2f}%  vs  "
          f"test={acc_modelo('SVM', Xtr, ytr, Xte, yte):.2f}%")
    print("   Si test > CV también aquí, la brecha que vimos con COGP viene")
    print("   del split (más gemelos disponibles), no del árbol evolucionado.")

    # --- 3. Sensibilidad a la semilla del split ---------------------------
    print("=" * 70)
    print("3) Misma receta (estratificado 140/73), 30 semillas de SPLIT distintas")
    accs = []
    for s in range(1, 31):
        a_tr, a_te, b_tr, b_te = train_test_split(
            X, y, train_size=TRAIN_SIZE, stratify=y, random_state=s)
        accs.append(acc_modelo("SVM", a_tr, b_tr, a_te, b_te))
    accs = np.array(accs)
    print(f"   LinearSVC píxeles: {accs.mean():.2f} ± {accs.std():.2f}%  "
          f"(min {accs.min():.2f}, max {accs.max():.2f})")
    rank = (accs < accs[SPLIT_SEED_ACTUAL - 1]).mean() * 100
    print(f"   nuestro split (semilla {SPLIT_SEED_ACTUAL}) = "
          f"{accs[SPLIT_SEED_ACTUAL - 1]:.2f}%  -> percentil {rank:.0f}")

    # --- 4. Protocolo independiente del sujeto ----------------------------
    print("=" * 70)
    print("4) Independiente del sujeto: LeaveOneGroupOut (1 persona fuera)")
    por_persona = []
    for i_tr, i_te in LeaveOneGroupOut().split(flat(X), y, groups=posers):
        por_persona.append(acc_modelo("SVM", X[i_tr], y[i_tr], X[i_te], y[i_te]))
    print(f"   LinearSVC píxeles: {np.mean(por_persona):.2f} ± "
          f"{np.std(por_persona):.2f}%  (10 personas)")
    print("=" * 70)


if __name__ == "__main__":
    main()
