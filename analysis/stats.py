#!/usr/bin/env python3
"""
Tests estadísticos entre estrategias, por dataset y por métrica.

Con 7 semillas compartidas, todo es PAREADO por semilla (misma población
inicial). Para cada métrica:

  - Friedman: ¿hay alguna diferencia entre las k estrategias?
  - Wilcoxon pareado por pares, con corrección de Holm (p crudo y ajustado).
  - Tamaño de efecto: diferencia mediana pareada (en test, también en número
    de imágenes) y cuántas semillas gana cada lado.
  - Brown-Forsythe (Levene con mediana): ¿difiere la varianza entre semillas?

Requiere: python analysis/collect.py   (genera results/summary_runs.csv)

Uso:
    python analysis/stats.py -d FEI_1
    python analysis/stats.py -d JAFFE --strategies A B B1
"""

import argparse
import itertools
import os
import warnings

import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")

METRICAS = ["test_accuracy", "train_fitness", "tree_size", "tree_depth",
            "n_features", "train_time_s"]
N_TEST = {"FEI_1": 50, "JAFFE": 73, "JAFFE_SI": 64}


def holm(pvals):
    """p ajustados de Holm (step-down), en el mismo orden de entrada."""
    p = np.asarray(pvals, dtype=float)
    orden = np.argsort(p)
    m, ajustados, previo = len(p), np.empty(len(p)), 0.0
    for rango, idx in enumerate(orden):
        previo = max(previo, min(1.0, (m - rango) * p[idx]))
        ajustados[idx] = previo
    return ajustados


def wilcoxon_p(x, y):
    d = np.asarray(x) - np.asarray(y)
    if np.all(d == 0):
        return 1.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")          # aviso de n chico / empates
        return stats.wilcoxon(x, y).pvalue


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-d", "--dataset", required=True)
    ap.add_argument("--strategies", nargs="+", default=None)
    ap.add_argument("--alpha", type=float, default=0.05)
    args = ap.parse_args()

    csv = os.path.join(RESULTS, "summary_runs.csv")
    if not os.path.exists(csv):
        raise SystemExit("Corre primero: python analysis/collect.py")
    df = pd.read_csv(csv)
    df = df[df.dataset == args.dataset]
    if args.strategies:
        df = df[df.strategy.isin(args.strategies)]
    estrategias = sorted(df.strategy.unique())
    if len(estrategias) < 2:
        raise SystemExit("Se necesitan al menos 2 estrategias con corridas.")

    # Solo semillas presentes en TODAS las estrategias (diseño pareado).
    semillas = sorted(set.intersection(*[set(df[df.strategy == s].seed) for s in estrategias]))
    df = df[df.seed.isin(semillas)]
    print(f"=== {args.dataset}: {estrategias}, {len(semillas)} semillas pareadas {semillas} ===")
    img = 100.0 / N_TEST[args.dataset] if args.dataset in N_TEST else None

    filas = []
    for metrica in METRICAS:
        tabla = df.pivot(index="seed", columns="strategy", values=metrica)[estrategias]
        desc = pd.DataFrame({"media": tabla.mean(), "std": tabla.std(),
                             "mediana": tabla.median(), "min": tabla.min(),
                             "max": tabla.max()}).round(2)
        print(f"\n--- {metrica} ---")
        print(desc.T.to_string())

        if len(estrategias) >= 3:
            p_fr = stats.friedmanchisquare(*[tabla[s] for s in estrategias]).pvalue
            print(f"Friedman (global): p = {p_fr:.4f}")
        p_bf = stats.levene(*[tabla[s] for s in estrategias], center="median").pvalue
        print(f"Brown-Forsythe (varianzas, global): p = {p_bf:.4f}")

        pares = list(itertools.combinations(estrategias, 2))
        crudos = [wilcoxon_p(tabla[a], tabla[b]) for a, b in pares]
        ajust = holm(crudos)
        for (a, b), p, pa in zip(pares, crudos, ajust):
            d = tabla[a] - tabla[b]
            fila = {
                "dataset": args.dataset, "metrica": metrica, "A": a, "B": b,
                "media_A": round(tabla[a].mean(), 2), "media_B": round(tabla[b].mean(), 2),
                "dif_mediana": round(float(d.median()), 2),
                "gana_A": int((d > 0).sum()), "empate": int((d == 0).sum()),
                "gana_B": int((d < 0).sum()),
                "p_wilcoxon": round(p, 4), "p_holm": round(pa, 4),
                "p_var_BF": round(stats.levene(tabla[a], tabla[b], center="median").pvalue, 4),
            }
            if metrica == "test_accuracy" and img:
                fila["dif_mediana_imgs"] = round(float(d.median()) / img, 1)
            filas.append(fila)
        cols = ["A", "B", "media_A", "media_B", "dif_mediana", "gana_A", "empate",
                "gana_B", "p_wilcoxon", "p_holm", "p_var_BF"]
        sub = pd.DataFrame([f for f in filas if f["metrica"] == metrica])
        if "dif_mediana_imgs" in sub:
            cols.insert(5, "dif_mediana_imgs")
        print(sub[cols].to_string(index=False))

    out = os.path.join(RESULTS, f"stats_{args.dataset}.csv")
    pd.DataFrame(filas).to_csv(out, index=False)
    print(f"\nEscrito {out}")
    print("p_wilcoxon = pareado por semilla; p_holm = ajustado por las "
          f"{len(pares)} comparaciones de esa métrica; p_var_BF = Brown-Forsythe del par.")


if __name__ == "__main__":
    main()
