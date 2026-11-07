#!/usr/bin/env python3
"""
Dos árboles lado a lado (típicamente A y B, misma semilla) coloreados por
FAMILIA de operador, no por rol genérico (raíz/función/hoja) como el
plot_tree.py original. Esto conecta visualmente con los gráficos de barras
por familia: el mismo verde es "edge" en todos lados.

Cómo elegir la semilla: no uses la más "bonita" (mayor accuracy) ni la más
atípica en tamaño/tiempo -- eso sesga la comparación. Usa una semilla donde
ambos árboles tengan tamaño y profundidad similares entre sí Y cercanos al
promedio de su propia estrategia. Revisa results/summary_runs.csv:

    python -c "
import pandas as pd
df = pd.read_csv('results/summary_runs.csv')
df = df[df.dataset=='FEI_1']
print(df[df.strategy.isin(['A','B'])]
        [['strategy','seed','tree_size','tree_depth','test_accuracy']]
        .sort_values(['strategy','seed']).to_string(index=False))
"

Uso:
    python analysis/plot_tree_pair.py results/A/FEI_1/seed_05 results/B/FEI_1/seed_05
    python analysis/plot_tree_pair.py results/A/FEI_1/seed_05 results/B/FEI_1/seed_05 -o figuras/par.png
"""

import argparse
import json
import os

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import networkx as nx

FAMILY_COLORS = {
    "root": "#8D6E63", "pool": "#C0392B", "conv": "#E08A2E",
    "agg": "#3B6E8F", "rescale": "#7E57C2", "edge": "#4CAF50",
    "texture": "#D96FA0", "terminal": "#CFCFCF", "otro": "#999999",
}

# Mismo mapeo que src/primitives.py / analysis/building_blocks_freq.py.
# Si agregas operadores nuevos, súmalos aquí también.
FAMILIA_DE = {
    "Root1": "root", "Root2": "root", "Root3": "root", "Root4": "root",
    "MaxP": "pool", "MaxPF": "pool", "ZMaxPF": "pool",
    "Conv": "conv", "ConvF": "conv",
    "M_Add": "agg", "M_Sub": "agg", "Mix_AddF": "agg", "Mix_SubF": "agg",
    "Abs": "rescale", "AbsF": "rescale", "Sqrt": "rescale", "SqrtF": "rescale",
    "Relu": "rescale", "ReluF": "rescale",
    "SobelFilter": "edge", "SobelFilterF": "edge", "LaplaceFilter": "edge",
    "LaplaceFilterF": "edge", "PrewittFilter": "edge", "PrewittFilterF": "edge",
    "DiagonalFilter": "edge", "DiagonalFilterF": "edge",
    "SobelIn": "edge", "LaplaceIn": "edge", "PrewittIn": "edge", "DiagonalIn": "edge",
    "LBP": "texture", "LBPF": "texture", "DoG": "texture", "DoGF": "texture",
    "LocalVar": "texture", "LocalVarF": "texture", "Gabor": "texture", "GaborF": "texture",
    "LBPIn": "texture", "DoGIn": "texture", "LocalVarIn": "texture", "GaborIn": "texture",
    "SobelH": "edge", "LaplaceH": "edge", "PrewittH": "edge", "DiagonalH": "edge",
    "LBPH": "texture", "DoGH": "texture", "LocalVarH": "texture", "GaborH": "texture",
}


def build_graph(nombres, aridades):
    G = nx.DiGraph()
    labels, colors = {}, []
    stack = []
    for i, (nombre, arity) in enumerate(zip(nombres, aridades)):
        # Terminales largos (listas de filtros, Image0) se acortan para que
        # no rompan el layout.
        etiqueta = nombre if len(nombre) <= 10 else nombre[:8] + "…"
        labels[i] = etiqueta
        G.add_node(i)
        familia = FAMILIA_DE.get(nombre, "terminal" if arity == 0 else "otro")
        colors.append(FAMILY_COLORS[familia])
        if stack:
            padre = stack[-1][0]
            G.add_edge(padre, i)
            stack[-1][1] -= 1
            if stack[-1][1] == 0:
                stack.pop()
        if arity > 0:
            stack.append([i, arity])
    return G, labels, colors


def hierarchy_pos(G, root=0, width=1.0, vert_gap=0.18, vert_loc=0.0, xcenter=0.5, pos=None):
    pos = {root: (xcenter, vert_loc)} if pos is None else {**pos, root: (xcenter, vert_loc)}
    hijos = list(G.neighbors(root))
    if hijos:
        dx = width / len(hijos)
        nextx = xcenter - width / 2 - dx / 2
        for hijo in hijos:
            nextx += dx
            pos = hierarchy_pos(G, hijo, dx, vert_gap, vert_loc - vert_gap, nextx, pos)
    return pos


def draw_one(ax, run_dir):
    with open(os.path.join(run_dir, "metrics.json"), encoding="utf-8") as f:
        m = json.load(f)
    arbol = m["best_tree"]
    G, labels, colors = build_graph(arbol["nodes"], arbol["arities"])
    pos = hierarchy_pos(G)

    nx.draw_networkx_edges(G, pos, ax=ax, arrows=True, arrowsize=10,
                           edge_color="#888888", width=1.1)
    nx.draw_networkx_nodes(G, pos, ax=ax, node_size=650, node_color=colors,
                           edgecolors="white", linewidths=1.0)
    nx.draw_networkx_labels(G, pos, ax=ax, labels=labels, font_size=6.5,
                            font_color="white", font_weight="bold")
    ax.set_title(
        f"Estrategia {m['strategy']} — semilla {m['seed']}\n"
        f"train {m['train_fitness']}% · test {m['test_accuracy']}% · "
        f"{arbol['size']} nodos, prof. {arbol['depth']}",
        fontsize=11.5, fontweight="bold")
    ax.axis("off")
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dirs", nargs=2,
                    help="dos carpetas results/<estrategia>/<dataset>/seed_XX, misma semilla")
    ap.add_argument("-o", "--output", default=None)
    args = ap.parse_args()

    fig, axes = plt.subplots(1, 2, figsize=(17, 8), dpi=200)
    metas = [draw_one(ax, d) for ax, d in zip(axes, args.run_dirs)]

    familias = sorted({FAMILIA_DE.get(n, "terminal")
                       for m in metas for n, a in zip(m["best_tree"]["nodes"], m["best_tree"]["arities"])
                       if a > 0} | {"terminal"})
    handles = [mpatches.Patch(color=FAMILY_COLORS[f], label=f) for f in familias]
    fig.legend(handles=handles, loc="lower center", ncol=len(familias),
              frameon=False, bbox_to_anchor=(0.5, -0.02), fontsize=10.5)

    plt.tight_layout()
    destino = args.output or os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "results", f"arbol_pareado_{metas[0]['strategy']}_{metas[1]['strategy']}_"
                   f"seed{metas[0]['seed']:02d}.png")
    os.makedirs(os.path.dirname(os.path.abspath(destino)), exist_ok=True)
    plt.savefig(destino, dpi=200, bbox_inches="tight")
    print(f"Figura en {destino}")


if __name__ == "__main__":
    main()
