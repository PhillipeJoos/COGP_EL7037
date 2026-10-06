#!/usr/bin/env python3
"""
Qué "ve" cada rama del mejor árbol de una corrida.

Una fila por imagen de ejemplo (una por clase, tomadas del test) y una
columna por rama: la imagen de entrada y el mapa 2D que cada rama entrega
justo antes de aplanarse y concatenarse. Sobre cada rama se anota su
expresión y cuánto cae el test al apagarla (si existe branch_importance.json).

Reutiliza pset_toolbox_de y ramas_del_arbol de branch_importance.py.

OJO: las figuras de JAFFE contienen imágenes del dataset; la licencia prohíbe
redistribuirlas, así que no se suben al repo (quedan en results_local/).

Uso:
    python analysis/visualize_branches.py results/C1/FEI_1/seed_05
    python analysis/visualize_branches.py results/B1/JAFFE/seed_04 --clases 0 1 3
"""

import argparse
import json
import os
import pickle
import sys

import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from deap import gp                      # noqa: E402
import datasets                          # noqa: E402
import functionSet as fs                 # noqa: E402
import branch_importance as bi           # noqa: E402

NOMBRES_CLASE = {
    "FEI_1": {0: "clase 0", 1: "clase 1"},
    "JAFFE": {0: "neutral", 1: "happy", 2: "sad", 3: "surprise", 4: "angry",
              5: "disgust", 6: "fear"},
}


def abreviar(expr, largo=46):
    """Expresión de la rama sin los filtros evolucionados (ocupan mucho)."""
    out, nivel = [], 0
    for ch in expr:
        if ch == "[":
            nivel += 1
            out.append("[k]")
        elif ch == "]":
            nivel -= 1
        elif nivel == 0:
            out.append(ch)
    s = "".join(out).replace("Image0", "I").replace("Image1", "I")
    return s if len(s) <= largo else s[:largo - 1] + "…"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--clases", nargs="+", type=int, default=None,
                    help="clases a mostrar (por defecto las 2 primeras)")
    ap.add_argument("-o", "--output", default=None)
    args = ap.parse_args()

    with open(os.path.join(args.run_dir, "metrics.json"), encoding="utf-8") as f:
        m = json.load(f)
    estrategia, dataset, seed = m["strategy"], m["dataset"], m["seed"]
    _pset, toolbox = bi.pset_toolbox_de(estrategia)
    with open(os.path.join(args.run_dir, "hof.pickle"), "rb") as f:
        individuo = pickle.load(f)[0]
    ramas = bi.ramas_del_arbol(individuo)
    if ramas is None:
        raise SystemExit("Estructura de raíz no reconocida.")

    _, _, x_test, y_test = datasets.load(dataset)
    clases = args.clases if args.clases is not None else sorted(np.unique(y_test))[:2]
    ejemplos = [int(np.flatnonzero(y_test == c)[0]) for c in clases]

    funcs = [toolbox.compile(expr=gp.PrimitiveTree(individuo[sl])) for sl in ramas]
    exprs = [abreviar(str(gp.PrimitiveTree(individuo[sl]))) for sl in ramas]

    # Mismo chequeo que branch_importance: las ramas concatenadas == árbol completo.
    completo = fs.conVector(np.asarray(toolbox.compile(expr=individuo)(x_test[ejemplos[0]])))
    concat = np.concatenate([fs.conVector(np.asarray(f(x_test[ejemplos[0]]))) for f in funcs])
    if not np.allclose(completo, concat, atol=1e-6):
        raise RuntimeError("Las ramas no reconstruyen el vector del árbol completo.")

    caidas = None
    bi_json = os.path.join(args.run_dir, "branch_importance.json")
    if os.path.exists(bi_json):
        with open(bi_json) as f:
            caidas = json.load(f).get("branch_drops")

    n_f, n_c = len(ejemplos), 1 + len(ramas)
    fig, axes = plt.subplots(n_f, n_c, figsize=(2.9 * n_c, 3.1 * n_f + 0.6), dpi=170,
                             squeeze=False)
    nombres = NOMBRES_CLASE.get(dataset, {})
    for i, (idx, c) in enumerate(zip(ejemplos, clases)):
        img = x_test[idx]
        axes[i][0].imshow(img, cmap="gray")
        axes[i][0].set_title(f"Entrada · {nombres.get(int(c), c)}", fontsize=9.5)
        for j, f in enumerate(funcs, 1):
            salida = np.atleast_2d(np.asarray(f(img), dtype=float))
            axes[i][j].imshow(salida, cmap="viridis", interpolation="nearest")
            if i == 0:
                extra = f"\ncae {caidas[j - 1]:.0f} pts al apagarla" if caidas else ""
                axes[i][j].set_title(f"Rama {j} · {salida.shape[0]}×{salida.shape[1]}"
                                     f"{extra}\n{exprs[j - 1]}", fontsize=7.5)
        for ax in axes[i]:
            ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle(f"Estrategia {estrategia} · {dataset} · semilla {seed} — "
                 f"test {m['test_accuracy']}%, {m['best_tree']['size']} nodos",
                 fontsize=11.5, fontweight="bold", x=0.01, ha="left")
    plt.tight_layout()

    if args.output:
        salida = args.output
    else:
        carpeta = os.path.join(ROOT, "results_local" if dataset.startswith("JAFFE") else "results")
        os.makedirs(carpeta, exist_ok=True)
        salida = os.path.join(carpeta, f"ramas_{estrategia}_{dataset}_seed{seed:02d}.png")
    plt.savefig(salida, dpi=170, bbox_inches="tight")
    print(f"Figura guardada en {salida}")
    for j, sl in enumerate(ramas, 1):
        print(f"  rama {j}: {abreviar(str(gp.PrimitiveTree(individuo[sl])), 150)}")


if __name__ == "__main__":
    main()
