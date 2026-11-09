#!/usr/bin/env python3
"""
¿Qué pesos tienen los filtros de convolución evolucionados, y importan?

1. Distribución (siempre, segundos): por estrategia y dataset, valores de los
   pesos, suma del filtro y tamaño, en el mejor árbol de cada corrida (lee
   solo metrics.json). Se compara con lo que daría el generador al azar.
2. Prueba de importancia (--azar N, minutos, UN hilo): en cada mejor árbol se
   reemplazan sus filtros por filtros al azar del mismo tamaño y del mismo
   generador de la estrategia, N veces, y se mide la caída del fitness de CV.
   Si los pesos evolucionados no aportan, la caída es ~0.

Requiere los .npy del dataset para --azar.

Uso:
    python analysis/conv_filters.py
    python analysis/conv_filters.py --azar 20 -s A D Aw Dw -d FEI_1
    python analysis/conv_filters.py --azar 20 -s A D Dw --workers 7   # en paralelo
"""

import argparse
import copy
import glob
import json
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


def filtros_de(nodes):
    return [np.array(json.loads(n)) for n in nodes if n.startswith("[")]


def distribucion():
    filas = []
    for ruta in sorted(glob.glob(os.path.join(RESULTS, "*", "*", "seed_*", "metrics.json"))):
        with open(ruta, encoding="utf-8") as f:
            m = json.load(f)
        for w in filtros_de(m["best_tree"]["nodes"]):
            filas.append({"strategy": m["strategy"], "dataset": m["dataset"], "seed": m["seed"],
                          "lado": int(round(len(w) ** 0.5)), "suma": int(w.sum()),
                          "media": float(w.mean()), "n5": int((w == 5).sum()),
                          "n_menos5": int((w == -5).sum()), "n": len(w),
                          "pesos": w.tolist()})
    df = pd.DataFrame(filas)
    if df.empty:
        raise SystemExit("No hay filtros en los mejores árboles.")
    df.drop(columns="pesos").to_csv(os.path.join(RESULTS, "conv_filters.csv"), index=False)

    print("=== Filtros en los mejores árboles ===")
    t = df.groupby(["dataset", "strategy"]).agg(
        filtros=("lado", "size"), corridas=("seed", "nunique"),
        lado_3=("lado", lambda s: int((s == 3).sum())), lado_5=("lado", lambda s: int((s == 5).sum())),
        lado_7=("lado", lambda s: int((s == 7).sum())),
        media_peso=("media", "mean"), suma_mediana=("suma", "median"),
        frac_5=("n5", "sum"), frac_m5=("n_menos5", "sum"), pesos=("n", "sum"))
    t["frac_5"] = (100 * t.frac_5 / t.pesos).round(1)
    t["frac_m5"] = (100 * t.frac_m5 / t.pesos).round(1)
    print(t.drop(columns="pesos").round(2).to_string())
    print("Al azar: generador original (-5..4) -> media -0.5, 0% de 5, 10% de -5; "
          "v2 (-5..5) -> media 0, 9.1% de 5 y de -5.")

    vals = pd.Series([v for w in df.pesos for v in w])
    print("\nValores de todos los pesos:", vals.value_counts().sort_index().to_dict())
    return df


_DATOS = {}


def _datos(ds):
    """Datos de un dataset, cargados una vez por proceso."""
    if ds not in _DATOS:
        import datasets
        x_tr, y_tr, x_te, y_te = datasets.load(ds)
        _DATOS[ds] = (x_tr, y_tr, x_te, y_te, datasets.load_groups(ds))
    return _DATOS[ds]


def _prueba_corrida(job):
    """Prueba de importancia de UNA corrida. Va en su propio proceso si se
    usa --workers; la semilla fija (0) hace que el resultado no dependa del
    orden ni del número de procesos."""
    s, ds, d, n_azar = job
    import branch_importance as bi
    import functionSet as fs
    from deap import gp
    from sklearn import preprocessing
    from sklearn.model_selection import GroupKFold, cross_val_score
    from sklearn.svm import LinearSVC
    import strategies as st

    x_tr, y_tr, x_te, y_te, g = _datos(ds)
    cv = GroupKFold(5) if g is not None else 5

    def fitness(func):
        """(fitness de CV, accuracy de test), igual que evalTrain y evalTest.
        El CV de un árbol evolucionado está inflado (es el máximo de miles de
        evaluaciones); el test no, por eso se miden ambos."""
        try:
            tr = np.asarray([np.asarray(func(x_tr[i])) for i in range(len(y_tr))])
            te = np.asarray([np.asarray(func(x_te[i])) for i in range(len(y_te))])
            scaler = preprocessing.MinMaxScaler()
            tr_n = scaler.fit_transform(tr)
            te_n = scaler.transform(te)
            cv_acc = 100 * cross_val_score(LinearSVC(random_state=0), tr_n, y_tr,
                                           cv=cv, groups=g).mean()
            test_acc = 100 * LinearSVC(random_state=0).fit(tr_n, y_tr).score(te_n, y_te)
            return cv_acc, test_acc
        except Exception:
            return 0.0, 0.0

    _pset, toolbox = bi.pset_toolbox_de(s)
    gen = fs.random_filters_v2 if st.get(s).get("conv_weights") == "v2" else fs.random_filters
    with open(os.path.join(d, "hof.pickle"), "rb") as f:
        ind = pickle.load(f)[0]
    idx = [i for i, n in enumerate(ind) if isinstance(getattr(n, "value", None), list)]
    if not idx:
        return None
    base, base_test = fitness(toolbox.compile(expr=ind))
    rng_state = np.random.get_state()
    np.random.seed(0)
    azar = []
    for _ in range(n_azar):
        otro = copy.deepcopy(ind)
        for i in idx:
            nodo = copy.copy(otro[i])
            w = list(gen(int(round(len(nodo.value) ** 0.5))))
            nodo.value, nodo.name = w, str(w)
            otro[i] = nodo
        azar.append(fitness(toolbox.compile(expr=gp.PrimitiveTree(otro))))
    np.random.set_state(rng_state)
    azar, azar_test = np.array([a[0] for a in azar]), np.array([a[1] for a in azar])
    return {"strategy": s, "dataset": ds, "seed": int(d[-2:]),
            "n_filtros": len(idx), "fitness": round(base, 2),
            "fitness_azar": round(float(np.mean(azar)), 2),
            "caida": round(base - float(np.mean(azar)), 2),
            "frac_peor": round(float(np.mean(azar < base)), 2),
            "test": round(base_test, 2),
            "test_azar": round(float(np.mean(azar_test)), 2),
            "caida_test": round(base_test - float(np.mean(azar_test)), 2)}


def importancia(estrategias, datasets_, n_azar, workers=1):
    jobs = [(s, ds, d, n_azar)
            for ds in datasets_ for s in estrategias
            for d in sorted(glob.glob(os.path.join(RESULTS, s, ds, "seed_*")))]
    if workers > 1:
        import multiprocessing as mp
        with mp.Pool(workers) as pool:
            res = pool.imap(_prueba_corrida, jobs)
            filas = _imprimir(res)
    else:
        filas = _imprimir(map(_prueba_corrida, jobs))
    df = pd.DataFrame(filas)
    if df.empty:
        print("Sin corridas para esas estrategias/datasets.")
        return
    df.to_csv(os.path.join(RESULTS, "conv_filters_importancia.csv"), index=False)
    print("\n=== Caída al poner filtros al azar (media entre corridas): CV y test ===")
    print(df.groupby(["dataset", "strategy"])[["n_filtros", "fitness", "fitness_azar", "caida",
                                                "test", "test_azar", "caida_test"]]
            .mean().round(2).to_string())


def _imprimir(resultados):
    filas = []
    for r in resultados:
        if r is None:
            continue
        filas.append(r)
        print(f"  {r['strategy']}/{r['dataset']}/seed {r['seed']:02d}: fitness {r['fitness']:.2f} "
              f"-> con filtros al azar {r['fitness_azar']:.2f} (caída {r['caida']:+.2f}) | "
              f"test {r['test']:.2f} -> {r['test_azar']:.2f} (caída {r['caida_test']:+.2f})",
              flush=True)
    return filas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--azar", type=int, default=0,
                    help="repeticiones de la prueba de importancia (0 = no correrla)")
    ap.add_argument("-s", "--strategies", nargs="+", default=["A", "D", "Aw", "Dw"])
    ap.add_argument("-d", "--datasets", nargs="+", default=["FEI_1", "JAFFE"])
    ap.add_argument("--workers", type=int, default=1,
                    help="procesos para la prueba --azar (uno por corrida; 1 = un hilo)")
    args = ap.parse_args()
    distribucion()
    if args.azar:
        print(f"\n=== Prueba de importancia ({args.azar} repeticiones por corrida) ===")
        importancia(args.strategies, args.datasets, args.azar, args.workers)


if __name__ == "__main__":
    main()
