#!/usr/bin/env python3
"""
Frente de Pareto de A_mo (accuracy de CV vs. nodos) en JAFFE_SI, con el test de
cada árbol del frente y la brecha CV − test a lo largo del frente.

Lee results/A_mo/JAFFE_SI/seed_*/metrics.json (multiobjective.front) y
summary_runs.csv (A y A_nsga como referencia). Escribe
results/slide_pareto_JAFFE_SI.png
    python analysis/plot_pareto_jaffe_si.py
"""
import glob
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
# Mismos colores que las slides de multiobjetivo (plot_mo_slides.py)
COL = {"A": "#2a78d6", "A_nsga": "#eb6834", "A_mo": "#1baf7a"}
TINTA, SUAVE, GRILLA, PIX = "#222222", "#6B6B6B", "#E3E3E3", "#9A9A9A"
plt.rcParams.update({"font.family": "Arial", "font.size": 12, "axes.edgecolor": "#BBBBBB",
                     "axes.labelcolor": TINTA, "xtick.color": SUAVE, "ytick.color": SUAVE})


def limpiar(ax):
    for lado in ("top", "right"):
        ax.spines[lado].set_visible(False)
    ax.grid(color=GRILLA, linewidth=0.8, zorder=0)
    ax.tick_params(length=0)


def main():
    frentes = []
    for f in sorted(glob.glob(os.path.join(RES, "A_mo", "JAFFE_SI", "seed_*", "metrics.json"))):
        m = json.load(open(f, encoding="utf-8"))
        pts = sorted(m["multiobjective"]["front"], key=lambda p: p["size"])
        frentes.append((m["seed"], pts))
    todos = pd.DataFrame([dict(seed=s, nodos=p["size"], cv=p["train_fitness"], test=p["test_accuracy"])
                          for s, pts in frentes for p in pts])
    runs = pd.read_csv(os.path.join(RES, "summary_runs.csv"))
    runs = runs[runs.dataset == "JAFFE_SI"]
    pix = 37.5  # píxeles + SVM con el escalado de COGP (baselines/pixels.csv)

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(16, 6.2), gridspec_kw={"width_ratios": [1.35, 1]})

    # ---- izquierda: frentes de las 5 semillas, CV y test de cada árbol
    for s, pts in frentes:
        x = [p["size"] for p in pts]
        a1.step(x, [p["train_fitness"] for p in pts], where="post", color=COL["A_mo"], lw=1.4, alpha=0.45, zorder=2)
        for p in pts:
            a1.plot([p["size"]] * 2, [p["train_fitness"], p["test_accuracy"]], color=GRILLA, lw=1, zorder=1)
    a1.scatter(todos.nodos, todos.cv, s=46, color=COL["A_mo"], edgecolor="white", lw=1, zorder=3)
    a1.scatter(todos.nodos, todos.test, s=42, marker="D", facecolor="white", edgecolor=SUAVE, lw=1.4, zorder=3)
    for est, mk in (("A", "o"), ("A_nsga", "s")):
        g = runs[runs.strategy == est]
        for col, relleno in (("train_fitness", COL[est]), ("test_accuracy", "white")):
            a1.errorbar(g.tree_size.mean(), g[col].mean(), yerr=g[col].std(ddof=1), fmt=mk, ms=9,
                        mfc=relleno, mec=COL[est], mew=2, ecolor=COL[est], elinewidth=1.4, capsize=3, zorder=4)
        a1.text(g.tree_size.mean() + 1.5, g.train_fitness.mean(), est, color=COL[est], fontsize=11,
                fontweight="bold", va="center")
    a1.axhline(pix, color=PIX, ls=(0, (4, 3)), lw=1.2, zorder=0)
    a1.text(78, pix + 0.6, "píxeles + SVM 37.5", color=SUAVE, fontsize=10, ha="right", va="bottom")
    a1.annotate("9 nodos: solo pooling de la imagen\n(sin filtros): CV 36.5, test 37.5",
                xy=(9, 36.45), xytext=(15, 25.5), fontsize=10, color=SUAVE,
                arrowprops=dict(arrowstyle="-", color=PIX, lw=0.8))
    a1.set_xlim(5, 80)
    a1.set_ylim(23, 70)
    a1.set_xlabel("Nº de nodos del árbol")
    a1.set_ylabel("Accuracy (%)")
    a1.set_title("Frentes de A_mo (5 semillas): CV y test de cada árbol", fontsize=14, fontweight="bold",
                 color=TINTA, loc="left")
    limpiar(a1)
    h = [plt.Line2D([], [], marker="o", ls="-", color=COL["A_mo"], ms=7, label="A_mo: CV del frente"),
         plt.Line2D([], [], marker="D", ls="", mfc="white", mec=SUAVE, mew=1.4, ms=7, label="test del mismo árbol"),
         plt.Line2D([], [], marker="o", ls="", color=SUAVE, mfc=SUAVE, ms=8, label="A / A_nsga: CV (lleno) y test (vacío)")]
    a1.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3, frameon=False, fontsize=10.5)

    # ---- derecha: brecha CV − test vs. nodos
    todos["brecha"] = todos.cv - todos.test
    con = todos[todos.nodos > 9]
    a2.scatter(con.nodos, con.brecha, s=46, color=COL["A_mo"], edgecolor="white", lw=1, zorder=3, alpha=0.9)
    sin = todos[todos.nodos <= 9]
    a2.scatter(sin.nodos, sin.brecha, s=60, marker="D", color=PIX, zorder=3)
    a2.annotate("9 nodos, sin filtros", xy=(9, sin.brecha.iloc[0]), xytext=(14, 2.5), fontsize=10,
                color=SUAVE, arrowprops=dict(arrowstyle="-", color=PIX, lw=0.8))
    bins = [10, 15, 25, 40, 80]
    con = con.assign(tramo=pd.cut(con.nodos, bins))
    med = con.groupby("tramo", observed=True).agg(x=("nodos", "median"), y=("brecha", "median"))
    a2.plot(med.x, med.y, color=TINTA, lw=2.4, marker="o", ms=6, zorder=4, label="mediana por tramo de tamaño")
    a2.axhline(0, color=PIX, lw=1)
    rho, p = stats.spearmanr(todos[todos.nodos > 9].nodos, todos[todos.nodos > 9].brecha)
    a2.text(0.02, 0.97, f"Árboles con filtros (> 9 nodos): ρ(nodos, brecha) = {rho:.2f}, p = {p:.2f}",
            transform=a2.transAxes, fontsize=10.5, color=SUAVE, va="top")
    a2.set_xlim(5, 80)
    a2.set_xlabel("Nº de nodos del árbol")
    a2.set_ylabel("CV − test (pp)")
    a2.set_title("La brecha no se achica con árboles más chicos", fontsize=14, fontweight="bold",
                 color=TINTA, loc="left")
    a2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), frameon=False, fontsize=10.5)
    limpiar(a2)

    fig.tight_layout(w_pad=3)
    out = os.path.join(RES, "slide_pareto_JAFFE_SI.png")
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("Guardado", out)
    print(f"puntos del frente: {len(todos)}; brecha mediana (>9 nodos): {todos[todos.nodos > 9].brecha.median():.1f} pp;"
          f" rho = {rho:.2f} (p = {p:.3f})")
    print(med.round(1).to_string())


if __name__ == "__main__":
    main()
