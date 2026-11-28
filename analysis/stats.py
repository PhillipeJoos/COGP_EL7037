#!/usr/bin/env python3
"""
Tests estadísticos entre estrategias, por dataset y por métrica.

Se sigue el protocolo del paper (Bi et al. 2019, Sec. V): test de Wilcoxon
rank-sum (no pareado) al 5%, con los símbolos '+', '=' y '-'.

Por qué NO pareado: con conjuntos de primitivas distintos, la misma semilla
genera poblaciones iniciales distintas en cada estrategia, y los resultados
no correlacionan entre estrategias a través de las semillas. Las corridas de
cada estrategia son muestras independientes.

Para cada métrica:
  - Kruskal-Wallis: ¿hay alguna diferencia entre las k estrategias?
  - Wilcoxon rank-sum por pares (`scipy.stats.ranksums`), p crudo y símbolo
    al 5% como en el paper.
  - Corrección de Holm por las comparaciones de esa métrica (el paper no
    corrige; aquí se comparan todos los pares, así que se reporta también).
  - Tamaño de efecto: diferencia de medias y de medianas (en test, también
    en número de imágenes).
  - Brown-Forsythe (Levene con mediana): ¿difiere la varianza entre corridas?

Requiere: python analysis/collect.py   (genera results/summary_runs.csv)

Uso:
    python analysis/stats.py -d FEI_1
    python analysis/stats.py -d JAFFE --strategies A B B1
    python analysis/stats.py -d FEI_1 --ref A      # tabla "A contra el resto"
"""

import argparse
import itertools
import os

import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")

METRICAS = ["test_accuracy", "train_fitness", "tree_size", "tree_depth",
            "n_features", "train_time_s"]
N_TEST = {"FEI_1": 50, "JAFFE": 73, "JAFFE_SI": 64, "KTH": 330}


def holm(pvals):
    """p ajustados de Holm (step-down), en el mismo orden de entrada."""
    p = np.asarray(pvals, dtype=float)
    orden = np.argsort(p)
    m, ajustados, previo = len(p), np.empty(len(p)), 0.0
    for rango, idx in enumerate(orden):
        previo = max(previo, min(1.0, (m - rango) * p[idx]))
        ajustados[idx] = previo
    return ajustados


def simbolo(a, b, p, alpha):
    """Convención del paper, leída como 'A respecto de B'."""
    if not p < alpha:
        return "="
    return "+" if np.mean(a) > np.mean(b) else "-"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-d", "--dataset", required=True)
    ap.add_argument("--strategies", nargs="+", default=None)
    ap.add_argument("--ref", default="A",
                    help="estrategia de referencia para la tabla resumen (como COGP en el paper)")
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
    muestras = {s: df[df.strategy == s] for s in estrategias}
    print(f"=== {args.dataset}: " + ", ".join(f"{s} (n={len(g)})" for s, g in muestras.items())
          + f" | Wilcoxon rank-sum, alpha = {args.alpha} ===")
    img = 100.0 / N_TEST[args.dataset] if args.dataset in N_TEST else None

    filas = []
    for metrica in METRICAS:
        x = {s: g[metrica].to_numpy(dtype=float) for s, g in muestras.items()}
        desc = pd.DataFrame({s: {"media": v.mean(), "std": v.std(ddof=1),
                                 "mediana": np.median(v), "min": v.min(), "max": v.max()}
                             for s, v in x.items()}).round(2)
        print(f"\n--- {metrica} ---")
        print(desc.to_string())

        if len(estrategias) >= 3:
            print(f"Kruskal-Wallis (global): p = {stats.kruskal(*x.values()).pvalue:.4f}")
        print(f"Brown-Forsythe (varianzas, global): p = "
              f"{stats.levene(*x.values(), center='median').pvalue:.4f}")

        pares = list(itertools.combinations(estrategias, 2))
        crudos = [stats.ranksums(x[a], x[b]).pvalue for a, b in pares]
        ajust = holm(crudos)
        for (a, b), p, pa in zip(pares, crudos, ajust):
            fila = {
                "dataset": args.dataset, "metrica": metrica, "A": a, "B": b,
                "n_A": len(x[a]), "n_B": len(x[b]),
                "media_A": round(x[a].mean(), 2), "media_B": round(x[b].mean(), 2),
                "dif_medias": round(x[a].mean() - x[b].mean(), 2),
                "dif_medianas": round(float(np.median(x[a]) - np.median(x[b])), 2),
                "p_ranksum": round(p, 4), "A_vs_B": simbolo(x[a], x[b], p, args.alpha),
                "p_holm": round(pa, 4),
                "p_var_BF": round(stats.levene(x[a], x[b], center="median").pvalue, 4),
            }
            if metrica == "test_accuracy" and img:
                fila["dif_medias_imgs"] = round((x[a].mean() - x[b].mean()) / img, 1)
            filas.append(fila)
        cols = ["A", "B", "media_A", "media_B", "dif_medias", "dif_medianas",
                "p_ranksum", "A_vs_B", "p_holm", "p_var_BF"]
        sub = pd.DataFrame([f for f in filas if f["metrica"] == metrica])
        if "dif_medias_imgs" in sub:
            cols.insert(5, "dif_medias_imgs")
        print(sub[cols].to_string(index=False))

    res = pd.DataFrame(filas)
    out = os.path.join(RESULTS, f"stats_{args.dataset}.csv")
    res.to_csv(out, index=False)

    # Tabla al estilo de la Tabla V del paper: la referencia contra cada estrategia.
    if args.ref in estrategias:
        print(f"\n=== Resumen estilo paper: {args.ref} respecto de cada estrategia "
              f"('+' {args.ref} mayor, '-' menor, '=' sin diferencia al {args.alpha:.0%}) ===")
        tabla = {}
        for metrica in METRICAS:
            fila = {}
            for s in estrategias:
                if s == args.ref:
                    continue
                r = res[(res.metrica == metrica) & (((res.A == args.ref) & (res.B == s)) |
                                                    ((res.A == s) & (res.B == args.ref)))].iloc[0]
                sim = r.A_vs_B if r.A == args.ref else {"+": "-", "-": "+", "=": "="}[r.A_vs_B]
                fila[s] = sim
            tabla[metrica] = fila
        print(pd.DataFrame(tabla).T.to_string())

    print(f"\nEscrito {out}")
    print("p_ranksum = Wilcoxon rank-sum (no pareado, como el paper); A_vs_B = símbolo con el "
          f"p crudo; p_holm = ajustado por las {len(pares)} comparaciones de esa métrica; "
          "p_var_BF = Brown-Forsythe del par.")


if __name__ == "__main__":
    main()
