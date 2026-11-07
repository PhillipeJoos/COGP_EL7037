#!/usr/bin/env python3
"""
Composición por familia usando TODO el Hall of Fame (hasta 10 individuos
casi-óptimos por corrida), no solo el mejor de cada una.

Jerarquía correcta (importante, léelo antes de usar los números en el
informe): NO se tratan los ~70 árboles (7 corridas x 10 del HOF) como 70
muestras independientes -- eso inflaría artificialmente la confianza, ya
que en el fondo siguen siendo 7 corridas. Este script promedia primero
DENTRO de cada corrida (sus hasta-10 individuos -> 1 valor suavizado por
corrida) y recién con esos valores por corrida calcula media y std ENTRE
corridas. La salida tiene las mismas columnas que family_usage_by_run.csv
para que plot_family_bars.py pueda usar cualquiera de los dos con --csv.

Requiere: python analysis/extract_hof.py (genera hof_trees.json por corrida)

Uso:
    python analysis/family_usage_hof.py
    python analysis/plot_family_bars_hof.py --csv results/family_usage_by_run_hof.csv
"""

import argparse
import glob
import json
import os
from collections import Counter

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")

# Mismo mapeo que src/primitives.py y los demás scripts de analysis/.
FAMILIAS = {
    "root": ["Root1", "Root2", "Root3", "Root4"],
    "pool": ["MaxP", "MaxPF", "ZMaxPF"],
    "conv": ["Conv", "ConvF"],
    "agg": ["M_Add", "M_Sub", "Mix_AddF", "Mix_SubF"],
    "rescale": ["Abs", "AbsF", "Sqrt", "SqrtF", "Relu", "ReluF"],
    "edge": ["SobelFilter", "SobelFilterF", "LaplaceFilter", "LaplaceFilterF",
             "PrewittFilter", "PrewittFilterF", "DiagonalFilter", "DiagonalFilterF",
             "SobelIn", "LaplaceIn", "PrewittIn", "DiagonalIn",
             "SobelH", "LaplaceH", "PrewittH", "DiagonalH"],
    "texture": ["LBP", "LBPF", "DoG", "DoGF", "LocalVar", "LocalVarF", "Gabor", "GaborF",
                "LBPIn", "DoGIn", "LocalVarIn", "GaborIn",
                "LBPH", "DoGH", "LocalVarH", "GaborH"],
}
FAMILIA_DE = {n: f for f, ns in FAMILIAS.items() for n in ns}


def family_shares_one_tree(nodes, arities):
    """Fracción de nodos internos (aridad > 0) que cae en cada familia."""
    internos = Counter(n for n, a in zip(nodes, arities) if a > 0)
    total = sum(internos.values())
    if total == 0:
        return {}
    por_familia = Counter()
    for nombre, c in internos.items():
        por_familia[FAMILIA_DE.get(nombre, "otro")] += c
    return {f: c / total for f, c in por_familia.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-o", "--output", default=os.path.join(RESULTS, "family_usage_by_run_hof.csv"))
    args = ap.parse_args()

    filas = []
    for ruta in sorted(glob.glob(os.path.join(RESULTS, "*", "*", "seed_*", "hof_trees.json"))):
        run_dir = os.path.dirname(ruta)
        partes = run_dir.replace("\\", "/").split("/")
        seed = int(partes[-1].replace("seed_", ""))
        dataset, strategy = partes[-2], partes[-3]

        with open(ruta, encoding="utf-8") as f:
            individuos = json.load(f)

        # Promedio DENTRO de la corrida sobre su familia de casi-óptimos.
        acumulado = Counter()
        n_validos = 0
        for ind in individuos:
            shares = family_shares_one_tree(ind["nodes"], ind["arities"])
            if not shares:
                continue
            n_validos += 1
            for fam, s in shares.items():
                acumulado[fam] += s
        if n_validos == 0:
            continue

        for fam, total in acumulado.items():
            filas.append({"strategy": strategy, "dataset": dataset, "seed": seed,
                         "family": fam, "share": total / n_validos,
                         "n_individuos_hof": n_validos})

    if not filas:
        raise SystemExit("No encontré hof_trees.json -- corre antes: python analysis/extract_hof.py")

    df = pd.DataFrame(filas)
    df.to_csv(args.output, index=False)
    print(f"Escrito {args.output}")
    print(f"({df.groupby('strategy').seed.nunique().to_dict()} corridas por estrategia, "
          f"promedio de {df.n_individuos_hof.mean():.1f} individuos del HOF por corrida)\n")
    print(df.groupby(["strategy", "family"])["share"].agg(["mean", "std"]).round(3).to_string())


if __name__ == "__main__":
    main()
