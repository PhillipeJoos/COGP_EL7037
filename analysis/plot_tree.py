#!/usr/bin/env python3
"""
Dibuja el mejor individuo de una corrida.

Versión de tu visualizer.py, pero leyendo metrics.json en vez de .pickle: ya
no hace falta el COGPUnpickler ni tener el pset cargado, porque experiment.py
guarda los nombres y aridades de los nodos en el JSON.

    python analysis/plot_tree.py results/B/FEI_1/seed_03
    python analysis/plot_tree.py results/B/FEI_1/seed_03 -o figuras/arbol_B3.png
"""

import argparse
import json
import os

import matplotlib.pyplot as plt
import networkx as nx

COLOR_RAIZ = "#FF5722"
COLOR_FUNC = "#2196F3"
COLOR_HOJA = "#4CAF50"


def build_graph(nombres, aridades):
    G = nx.DiGraph()
    labels, colors = {}, []
    stack = []
    for i, (nombre, arity) in enumerate(zip(nombres, aridades)):
        labels[i] = nombre if len(nombre) <= 12 else nombre[:9] + "..."
        G.add_node(i)
        colors.append(COLOR_RAIZ if i == 0 else (COLOR_FUNC if arity > 0 else COLOR_HOJA))
        if stack:
            padre = stack[-1][0]
            G.add_edge(padre, i)
            stack[-1][1] -= 1
            if stack[-1][1] == 0:
                stack.pop()
        if arity > 0:
            stack.append([i, arity])
    return G, labels, colors


def hierarchy_pos(G, root=0, width=1.0, vert_gap=0.15, vert_loc=0.0, xcenter=0.5, pos=None):
    pos = {root: (xcenter, vert_loc)} if pos is None else {**pos, root: (xcenter, vert_loc)}
    hijos = list(G.neighbors(root))
    if hijos:
        dx = width / len(hijos)
        nextx = xcenter - width / 2 - dx / 2
        for hijo in hijos:
            nextx += dx
            pos = hierarchy_pos(G, hijo, dx, vert_gap, vert_loc - vert_gap, nextx, pos)
    return pos


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", help="carpeta results/<estrategia>/<dataset>/seed_XX")
    ap.add_argument("-o", "--output", default=None)
    args = ap.parse_args()

    with open(os.path.join(args.run_dir, "metrics.json"), encoding="utf-8") as f:
        m = json.load(f)
    arbol = m["best_tree"]

    G, labels, colors = build_graph(arbol["nodes"], arbol["arities"])
    pos = hierarchy_pos(G)

    plt.figure(figsize=(18, 10))
    nx.draw_networkx_nodes(G, pos, node_size=1600, node_color=colors,
                           edgecolors="black", linewidths=1.2)
    nx.draw_networkx_edges(G, pos, arrows=True, arrowsize=12,
                           edge_color="#666666", width=1.2)
    nx.draw_networkx_labels(G, pos, labels=labels, font_size=7,
                            font_color="white", font_weight="bold")
    plt.title(
        f"Mejor individuo — estrategia {m['strategy']} · {m['dataset']} · semilla {m['seed']}\n"
        f"train {m['train_fitness']}% · test {m['test_accuracy']}% · "
        f"{arbol['size']} nodos · profundidad {arbol['depth']}",
        fontsize=13, fontweight="bold")
    plt.axis("off")
    plt.tight_layout()

    destino = args.output or os.path.join(args.run_dir, "tree.png")
    os.makedirs(os.path.dirname(os.path.abspath(destino)), exist_ok=True)
    plt.savefig(destino, dpi=300)
    print(f"Figura en {destino}")


if __name__ == "__main__":
    main()
