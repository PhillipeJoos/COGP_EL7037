#!/usr/bin/env python3
"""
Dónde aparecen los operadores y con qué parámetros evolucionaron.

Recorre el mejor árbol (metrics.json) y el Hall of Fame (hof_trees.json) de
cada corrida y registra, para los nodos de borde, textura, convolución y
pooling:

  - nivel: 'entrada' (primitivas *In, pegadas a la imagen), 'imagen'
    (filterData, antes del primer pooling) o 'pooling' (sufijo F);
  - profundidad del nodo dentro del árbol;
  - parámetros: orientación y lado del Gabor, ventana de LocalVar, lado del
    filtro de Conv, tamaño del pooling.

Requiere: python analysis/extract_hof.py   (genera hof_trees.json)

Uso:
    python analysis/operator_params.py
"""

import glob
import json
import os

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")

EDGE = ("Sobel", "Laplace", "Prewitt", "Diagonal")
TEXTURE = ("Gabor", "LBP", "DoG", "LocalVar")
FAMILIA_AGREGADA = {"B": "edge", "B1": "edge", "C": "texture", "C1": "texture"}


def clasificar(nombre):
    """(familia, operador base, nivel) o None si el nodo no interesa."""
    if nombre.endswith("In") and nombre[:-2].startswith(EDGE + TEXTURE):
        base, nivel = nombre[:-2], "entrada"
    elif nombre.endswith("F") and nombre not in ("ZMaxPF",) and nombre[:-1].replace("Filter", "").startswith(EDGE + TEXTURE + ("Conv", "MaxP")):
        base, nivel = nombre[:-1], "pooling"
    elif nombre == "ZMaxPF":
        base, nivel = "ZMaxP", "pooling"
    else:
        base, nivel = nombre, "imagen"
    base = base.replace("Filter", "")
    if base.startswith(EDGE):
        return "edge", base, nivel
    if base.startswith(TEXTURE):
        return "texture", base, nivel
    if base == "Conv":
        return "conv", base, nivel
    if base in ("MaxP", "ZMaxP"):
        return "pool", base, nivel
    return None


def nodos_de(nodes, arities):
    """Recorre el árbol en prefijo; devuelve (nombre, profundidad, [hijos terminales])."""
    salida = []

    def walk(i, prof):
        hijos, j = [], i + 1
        for _ in range(arities[i]):
            hijos.append(j)
            j = walk(j, prof + 1)
        salida.append((nodes[i], prof, [nodes[h] for h in hijos if arities[h] == 0]))
        return j

    walk(0, 0)
    return salida


def parametros(base, terminales):
    if base == "Gabor" and len(terminales) >= 2:
        return {"theta": int(terminales[-2]), "lado": int(terminales[-1])}
    if base == "LocalVar" and terminales:
        return {"lado": int(terminales[-1])}
    if base == "Conv" and terminales:
        n = terminales[-1].count(",") + 1
        return {"lado": int(round(n ** 0.5))}
    if base in ("MaxP", "ZMaxP") and len(terminales) >= 2:
        return {"pool": f"{terminales[-2]}x{terminales[-1]}"}
    return {}


def main():
    filas = []
    for ruta in sorted(glob.glob(os.path.join(RESULTS, "*", "*", "seed_*", "metrics.json"))):
        with open(ruta, encoding="utf-8") as f:
            m = json.load(f)
        arboles = [("mejor", m["best_tree"]["nodes"], m["best_tree"]["arities"])]
        hof = os.path.join(os.path.dirname(ruta), "hof_trees.json")
        if os.path.exists(hof):
            with open(hof) as f:
                arboles += [("hof", t["nodes"], t["arities"]) for t in json.load(f)]
        for fuente, nodes, arities in arboles:
            for nombre, prof, term in nodos_de(nodes, arities):
                c = clasificar(nombre)
                if c is None:
                    continue
                familia, base, nivel = c
                filas.append({"strategy": m["strategy"], "dataset": m["dataset"],
                              "seed": m["seed"], "fuente": fuente, "familia": familia,
                              "operador": base, "nivel": nivel, "profundidad": prof,
                              **parametros(base, term)})
    df = pd.DataFrame(filas)
    df.to_csv(os.path.join(RESULTS, "operator_params.csv"), index=False)
    hof, mejor = df[df.fuente == "hof"], df[df.fuente == "mejor"]

    print("=== Corridas (de 7) cuyo MEJOR árbol usa la familia agregada ===")
    for (s, d), g in mejor.groupby(["strategy", "dataset"]):
        if s in FAMILIA_AGREGADA:
            n = g[g.familia == FAMILIA_AGREGADA[s]].seed.nunique()
            print(f"  {s:<3} {d:<6} {FAMILIA_AGREGADA[s]:<8} {n}/7")

    print("\n=== Operadores de borde/textura en el Hall of Fame: nº de nodos por operador ===")
    t = (hof[hof.familia.isin(["edge", "texture"])]
         .pivot_table(index=["strategy", "dataset"], columns="operador",
                      values="seed", aggfunc="count", fill_value=0))
    print(t.to_string())

    print("\n=== ¿En qué nivel se usan? (% de los nodos de la familia, Hall of Fame) ===")
    sub = hof[hof.familia.isin(["edge", "texture"])]
    t = (sub.groupby(["strategy", "dataset", "nivel"]).size()
            .groupby(level=[0, 1]).transform(lambda x: 100 * x / x.sum()).round(0).unstack(fill_value=0))
    print(t.to_string())
    print("Profundidad media del nodo (0 = raíz):")
    print(sub.groupby(["strategy", "dataset"]).profundidad.mean().round(2).to_string())

    g = hof[hof.operador == "Gabor"]
    if len(g):
        print("\n=== Gabor: orientación x lado del kernel (nodos en el Hall of Fame) ===")
        for (s, d), gg in g.groupby(["strategy", "dataset"]):
            print(f"--- {s} / {d} ({len(gg)} nodos) ---")
            print(pd.crosstab(gg.theta.astype(int), gg.lado.astype(int), margins=True).to_string())
        print("Semillas (de 7) en que cada orientación aparece en el Hall of Fame:")
        print(g.groupby(["strategy", "dataset", "theta"]).seed.nunique().unstack(fill_value=0).to_string())

    lv = hof[hof.operador == "LocalVar"]
    print(f"\nLocalVar en el Hall of Fame: {len(lv)} nodos"
          + ("" if lv.empty else " | ventanas: " + str(lv.lado.astype(int).value_counts().to_dict())))

    print("\n=== Conv: lado del filtro evolucionado (% de nodos Conv, Hall of Fame) ===")
    c = hof[hof.operador == "Conv"]
    t = (c.groupby(["strategy", "dataset", "lado"]).size()
          .groupby(level=[0, 1]).transform(lambda x: 100 * x / x.sum()).round(0).unstack(fill_value=0))
    t["n_nodos"] = c.groupby(["strategy", "dataset"]).size()
    print(t.to_string())

    print("\n=== Pooling: tamaño (% de nodos de pooling, Hall of Fame) ===")
    p = hof[hof.familia == "pool"]
    t = (p.groupby(["strategy", "dataset", "pool"]).size()
          .groupby(level=[0, 1]).transform(lambda x: 100 * x / x.sum()).round(0).unstack(fill_value=0))
    print(t.to_string())
    print(f"\nEscrito {os.path.join(RESULTS, 'operator_params.csv')}")


if __name__ == "__main__":
    main()
