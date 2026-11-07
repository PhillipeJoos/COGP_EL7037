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


def importancia(estrategias, datasets_, n_azar):
    import branch_importance as bi
    import datasets
    import functionSet as fs
    from deap import gp
    from sklearn import preprocessing
    from sklearn.model_selection import GroupKFold, cross_val_score
    from sklearn.svm import LinearSVC
    import strategies as st

    filas = []
    for ds in datasets_:
        x_tr, y_tr, _, _ = datasets.load(ds)
        g = datasets.load_groups(ds)
        cv = GroupKFold(5) if g is not None else 5

        def fitness(func):
            try:
                arr = np.asarray([np.asarray(func(x_tr[i])) for i in range(len(y_tr))])
                norm = preprocessing.MinMaxScaler().fit_transform(arr)
                return 100 * cross_val_score(LinearSVC(random_state=0), norm, y_tr,
                                             cv=cv, groups=g).mean()
            except Exception:
                return 0.0

        for s in estrategias:
            dirs = sorted(glob.glob(os.path.join(RESULTS, s, ds, "seed_*")))
            if not dirs:
                continue
            _pset, toolbox = bi.pset_toolbox_de(s)
            gen = fs.random_filters_v2 if st.get(s).get("conv_weights") == "v2" else fs.random_filters
            for d in dirs:
                with open(os.path.join(d, "hof.pickle"), "rb") as f:
                    ind = pickle.load(f)[0]
                idx = [i for i, n in enumerate(ind) if isinstance(getattr(n, "value", None), list)]
                if not idx:
                    continue
                base = fitness(toolbox.compile(expr=ind))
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
                filas.append({"strategy": s, "dataset": ds, "seed": int(d[-2:]),
                              "n_filtros": len(idx), "fitness": round(base, 2),
                              "fitness_azar": round(float(np.mean(azar)), 2),
                              "caida": round(base - float(np.mean(azar)), 2),
                              "frac_peor": round(float(np.mean(np.array(azar) < base)), 2)})
                print(f"  {s}/{ds}/seed {d[-2:]}: fitness {base:.2f} -> con filtros al azar "
                      f"{np.mean(azar):.2f} (caída {base - np.mean(azar):+.2f})")
    df = pd.DataFrame(filas)
    if df.empty:
        print("Sin corridas para esas estrategias/datasets.")
        return
    df.to_csv(os.path.join(RESULTS, "conv_filters_importancia.csv"), index=False)
    print("\n=== Caída del fitness de CV al poner filtros al azar (media entre corridas) ===")
    print(df.groupby(["dataset", "strategy"])[["n_filtros", "fitness", "fitness_azar", "caida"]]
            .mean().round(2).to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--azar", type=int, default=0,
                    help="repeticiones de la prueba de importancia (0 = no correrla)")
    ap.add_argument("-s", "--strategies", nargs="+", default=["A", "D", "Aw", "Dw"])
    ap.add_argument("-d", "--datasets", nargs="+", default=["FEI_1", "JAFFE"])
    args = ap.parse_args()
    distribucion()
    if args.azar:
        print(f"\n=== Prueba de importancia ({args.azar} repeticiones por corrida) ===")
        importancia(args.strategies, args.datasets, args.azar)


if __name__ == "__main__":
    main()
