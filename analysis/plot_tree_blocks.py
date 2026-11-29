#!/usr/bin/env python3
"""
El mejor árbol de una corrida dibujado por bloques (feedback del Avance 4:
"me gustaría ver el árbol").

Cada rama (hijo directo de un Root2/3/4) es una cadena de extracción de
features; se dibuja de izquierda (imagen) a derecha (vector). Los terminales
(pesos del filtro, tamaños de pooling, theta de Gabor, pesos de las mezclas)
van dentro de la caja del operador, así el diagrama queda con unas 15 cajas
en vez de 40 nodos. Color = familia del operador.

A la derecha de cada rama: tamaño del mapa de salida, nº de features y dos
medidas de cuánto aporta, ambas reentrenando el SVM (el mismo solver que la
corrida, MinMax + LinearSVC):
  - "sola": test usando SOLO las features de esa rama.
  - "sin ella": test con todas las demás ramas (cuánto se pierde al quitarla).

Un hilo; en KTH tarda unos segundos por árbol. No dibuja imágenes del dataset.

Uso:
    python analysis/plot_tree_blocks.py results/C/KTH/seed_02
    python analysis/plot_tree_blocks.py results/A/FEI_1/seed_01 -o figura.png
"""

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
import pickle
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch
from sklearn import preprocessing
from sklearn.svm import LinearSVC

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from deap import gp                      # noqa: E402
import branch_importance as bi           # noqa: E402
import datasets                          # noqa: E402
import functionSet as fs                 # noqa: E402

FAMILIA = {
    "Conv": "conv", "MaxP": "pool", "ZMaxP": "pool",
    "M_Add": "agg", "M_Sub": "agg", "Mix_Add": "agg", "Mix_Sub": "agg",
    "Abs": "rescale", "Sqrt": "rescale", "Relu": "rescale",
    "Sobel": "edge", "Laplace": "edge", "Prewitt": "edge", "Diagonal": "edge",
    "LBP": "texture", "DoG": "texture", "LocalVar": "texture", "Gabor": "texture",
}
COLOR = {"conv": "#2B5DDF", "pool": "#8A93A6", "agg": "#C9822B", "rescale": "#6E9C4A",
         "edge": "#C0392B", "texture": "#7E57C2", "input": "#1F2433"}
NOMBRE_FAM = {"conv": "Convolución", "pool": "Pooling", "agg": "Agregación",
              "rescale": "Reescalado", "edge": "Bordes", "texture": "Textura"}


def base_de(nombre):
    """SobelFilterF -> Sobel, MaxPF -> MaxP, GaborH -> Gabor, LBPIn -> LBP."""
    nombre = nombre.replace("Filter", "")
    for suf in ("In", "H"):
        if nombre.endswith(suf) and nombre[:-len(suf)] in FAMILIA:
            nombre = nombre[:-len(suf)]
    if nombre.endswith("F") and nombre[:-1] in FAMILIA:
        nombre = nombre[:-1]
    return nombre


def leer(nodos, i=0):
    """Parsea la lista prefija desde i. Devuelve (nodo, i_siguiente) con
    nodo = {"op", "params", "hijos"}; los terminales numéricos quedan en params."""
    n = nodos[i]
    nombre = getattr(n, "name", str(n))
    if n.arity == 0:
        if nombre.startswith("Image") or nombre.startswith("ARG"):
            return {"op": "Imagen", "params": [], "hijos": []}, i + 1
        return {"terminal": nombre}, i + 1
    j, params, hijos = i + 1, [], []
    for _ in range(n.arity):
        sub, j = leer(nodos, j)
        (params if "terminal" in sub else hijos).append(sub.get("terminal", sub))
    return {"op": nombre, "params": params, "hijos": hijos}, j


def etiqueta(nodo):
    op, p = base_de(nodo["op"]), nodo["params"]
    if op == "Conv" and p:
        k = int(round(len(json.loads(p[0])) ** 0.5))
        return f"Conv {k}×{k}"
    if op in ("MaxP", "ZMaxP") and len(p) >= 2:
        return f"{op} {p[0]}×{p[1]}"
    if op == "Gabor" and len(p) >= 2:
        return f"Gabor {p[0]}°\n{p[1]}×{p[1]}"
    if op == "LocalVar" and p:
        return f"LocalVar {p[0]}×{p[0]}"
    if op in ("M_Add", "M_Sub", "Mix_Add", "Mix_Sub") and len(p) >= 2:
        signo = "+" if "Add" in op else "−"
        return f"{float(p[0]):.2f}·a {signo} {float(p[1]):.2f}·b"
    return op


def posiciones(nodo, prof, filas, x_por_prof):
    """Hojas en filas consecutivas; cada padre en la media de sus hijos."""
    nodo["prof"] = prof
    if not nodo["hijos"]:
        nodo["y"] = filas[0]
        filas[0] += 1
    else:
        for h in nodo["hijos"]:
            posiciones(h, prof + 1, filas, x_por_prof)
        nodo["y"] = float(np.mean([h["y"] for h in nodo["hijos"]]))
    x_por_prof[0] = max(x_por_prof[0], prof)


def dibujar(ax, nodo, max_prof, y0, x0=0.0, ancho=1.25, alto=0.62):
    x = x0 + (max_prof - nodo["prof"]) * 1.55
    y = y0 + nodo["y"]
    for h in nodo["hijos"]:
        xh, yh = dibujar(ax, h, max_prof, y0, x0, ancho, alto)
        ax.annotate("", xy=(x - ancho / 2, y), xytext=(xh + ancho / 2, yh),
                    arrowprops=dict(arrowstyle="-|>", color="#9AA0AC", lw=1.1,
                                    connectionstyle="arc3,rad=0", shrinkA=0, shrinkB=0))
    fam = "input" if nodo["op"] == "Imagen" else FAMILIA.get(base_de(nodo["op"]), "pool")
    c = COLOR[fam]
    caja = FancyBboxPatch((x - ancho / 2, y - alto / 2), ancho, alto,
                          boxstyle="round,pad=0.02,rounding_size=0.12",
                          facecolor=c if fam == "input" else c + "22", edgecolor=c, lw=1.4)
    ax.add_patch(caja)
    txt = "Imagen" if nodo["op"] == "Imagen" else etiqueta(nodo)
    ax.text(x, y, txt, ha="center", va="center", fontsize=8.6,
            color="white" if fam == "input" else "#1F2433",
            fontweight="bold" if fam in ("edge", "texture") else "normal")
    return x, y


def aporte_ramas(toolbox, individuo, ramas, ds, svm_kw):
    x_tr, y_tr, x_te, y_te = datasets.load(ds)
    tr, te, formas = [], [], []
    for sl in ramas:
        f = toolbox.compile(expr=gp.PrimitiveTree(individuo[sl]))
        formas.append(np.atleast_2d(np.asarray(f(x_te[0]))).shape)
        tr.append(np.stack([fs.conVector(np.asarray(f(x))) for x in x_tr]))
        te.append(np.stack([fs.conVector(np.asarray(f(x))) for x in x_te]))

    def test_con(idx):
        a = np.concatenate([tr[i] for i in idx], axis=1)
        b = np.concatenate([te[i] for i in idx], axis=1)
        sc = preprocessing.MinMaxScaler().fit(a)
        return 100 * LinearSVC(random_state=0, **svm_kw).fit(sc.transform(a), y_tr).score(
            sc.transform(b), y_te)

    todas = list(range(len(ramas)))
    completo = test_con(todas)
    filas = []
    for i in todas:
        resto = [j for j in todas if j != i]
        filas.append({"forma": formas[i], "n_feat": tr[i].shape[1], "sola": test_con([i]),
                      "sin": test_con(resto) if resto else float("nan")})
    return completo, filas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("-o", "--output", default=None)
    args = ap.parse_args()

    with open(os.path.join(args.run_dir, "metrics.json"), encoding="utf-8") as f:
        m = json.load(f)
    s, ds, seed = m["strategy"], m["dataset"], m["seed"]
    _pset, toolbox = bi.pset_toolbox_de(s)
    with open(os.path.join(args.run_dir, "hof.pickle"), "rb") as f:
        individuo = pickle.load(f)[0]
    ramas = bi.ramas_del_arbol(individuo)
    if ramas is None:
        raise SystemExit("Estructura de raíz no reconocida.")

    svm_kw = {"dual": False} if "dual=False" in m.get("svm", "") else {}
    completo, aporte = aporte_ramas(toolbox, individuo, ramas, ds, svm_kw)

    arboles = []
    for sl in ramas:
        nodo, _ = leer(list(individuo[sl]))
        filas, mp = [0], [0]
        posiciones(nodo, 0, filas, mp)
        arboles.append((nodo, filas[0], mp[0]))
    max_prof = max(a[2] for a in arboles)
    alto_total = sum(a[1] for a in arboles) + 0.9 * (len(arboles) - 1)

    x_fin = max_prof * 1.55 + 1.0
    fig, ax = plt.subplots(figsize=(1.55 * max_prof + 7.8, 0.78 * alto_total + 1.9), dpi=200)
    y0 = 0.0
    for k, ((nodo, n_hojas, _), a) in enumerate(zip(arboles, aporte), 1):
        xr, yr = dibujar(ax, nodo, max_prof, y0)
        yc = y0 + (n_hojas - 1) / 2
        if k > 1:
            ax.axhline(y0 - 0.95, color="#E3E5EA", lw=1, xmin=0.01, xmax=0.99)
        ax.text(-1.05, yc, f"Rama {k}", ha="right", va="center", fontsize=11,
                fontweight="bold", color="#1F2433")
        ax.annotate("", xy=(x_fin + 0.15, yr), xytext=(xr + 0.63, yr),
                    arrowprops=dict(arrowstyle="-|>", color="#9AA0AC", lw=1.1))
        sin = f"{a['sin']:.1f}%" if not np.isnan(a["sin"]) else "—"
        ax.text(x_fin + 0.3, yr,
                f"mapa {a['forma'][0]}×{a['forma'][1]} → {a['n_feat']} features\n"
                f"test con esta rama sola: {a['sola']:.1f}%\n"
                f"test sin esta rama: {sin}",
                ha="left", va="center", fontsize=9.2, color="#1F2433", linespacing=1.45)
        y0 += n_hojas + 0.9

    ax.set_xlim(-2.1, x_fin + 4.6)
    ax.set_ylim(y0 - 0.5, -1.0)
    ax.axis("off")
    usadas = sorted({FAMILIA.get(base_de(getattr(n, "name", "")), None)
                     for n in individuo if getattr(n, "arity", 0) > 0} - {None})
    for i, fam in enumerate(usadas):
        ax.add_patch(FancyBboxPatch((-1.9 + 1.75 * i, y0 - 0.1), 0.32, 0.32,
                                    boxstyle="round,pad=0.02", facecolor=COLOR[fam] + "22",
                                    edgecolor=COLOR[fam], lw=1.2, clip_on=False))
        ax.text(-1.5 + 1.75 * i, y0 + 0.06, NOMBRE_FAM[fam], va="center", fontsize=8.6,
                color="#4A4F5C")
    fig.suptitle(f"Estrategia {s} · {ds} · semilla {seed}: mejor árbol por bloques  "
                 f"({m['best_tree']['size']} nodos, {m['n_features']} features, "
                 f"test {m['test_accuracy']}%)", fontsize=12.5, fontweight="bold",
                 x=0.01, ha="left", color="#1F2433")
    fig.text(0.01, 0.005, "Los parámetros (pesos del filtro, tamaño de pooling, ángulo de Gabor, "
             "pesos de la mezcla a·b) van dentro de cada caja. 'Sola' y 'sin' reentrenan el "
             f"LinearSVC{' primal' if svm_kw else ''} con MinMax, igual que la evaluación de test.",
             fontsize=8.2, color="#6B6F7B", ha="left", va="bottom")
    plt.tight_layout(rect=(0, 0.03, 1, 0.97))
    salida = args.output or os.path.join(RESULTS, f"arbol_bloques_{s}_{ds}_seed{seed:02d}.png")
    plt.savefig(salida, dpi=200, bbox_inches="tight", facecolor="white")

    print(f"test del árbol completo reentrenado: {completo:.2f} (guardado {m['test_accuracy']})")
    for k, a in enumerate(aporte, 1):
        print(f"  rama {k}: {a['forma']} {a['n_feat']} feats | sola {a['sola']:.2f} | "
              f"sin ella {a['sin']:.2f} | {str(gp.PrimitiveTree(individuo[ramas[k - 1]]))[:110]}")
    print(f"Figura guardada en {salida}")


if __name__ == "__main__":
    main()
