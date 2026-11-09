#!/usr/bin/env python3
"""
Versiones para diapositiva (media diapositiva cada una, formato de la
presentación) de las figuras del experimento multiobjetivo.

  results/slide_mo_accuracy.png   accuracy CV del mejor por generación (FEI_1 / JAFFE)
  results/slide_mo_nodos.png      nodos promedio de la población por generación
  results/slide_mo_frente_mediano.png
                                  "frente promedio": superficie de alcance mediana
                                  de las 7 semillas de A_mo, con A y A_nsga
  results/slide_mo_frente_JAFFE_s7.png
                                  el frente más poblado (JAFFE, semilla 7), anotado

Frente promedio: no se pueden promediar frentes punto a punto (cada semilla
tiene puntos en tamaños distintos). Para cada tamaño s se toma, en cada
semilla, el mejor accuracy alcanzado con <= s nodos (una escalera), y se
calcula la mediana entre semillas: es la superficie de alcance del 50%
(empirical attainment function), la forma estándar de "promediar" frentes.

    python analysis/plot_mo_slides.py
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
COL = {"A": "#2a78d6", "A_nsga": "#eb6834", "A_mo": "#1baf7a"}
LEY = {"A": "A (original)", "A_nsga": "A_nsga (control, 1 objetivo)",
       "A_mo": "A_mo (accuracy + nodos)"}
INK, INK2, MUTED, GRID, BG = "#0b0b0b", "#52514e", "#8a8984", "#e6e5e1", "#ffffff"
ESTR = ["A", "A_nsga", "A_mo"]
DS = ["FEI_1", "JAFFE"]

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Inter", "Segoe UI", "DejaVu Sans"],
    "font.size": 11, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
    "axes.titlecolor": INK, "axes.titlesize": 12, "axes.titleweight": "semibold",
    "axes.titlelocation": "left", "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG,
    "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False,
})
R = json.load(open(os.path.join(RES, "resumen_mo.json"), encoding="utf-8"))


def runs(s, d):
    return sorted([r for r in R["runs"] if r["strategy"] == s and r["dataset"] == d],
                  key=lambda r: r["seed"])


def guardar(fig, nombre):
    ruta = os.path.join(RES, nombre)
    fig.savefig(ruta, dpi=250, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    print("->", ruta)


def etiquetas_finales(ax, finales, x):
    y0, y1 = ax.get_ylim()
    gap = (y1 - y0) * 0.07
    orden = sorted(finales, key=finales.get)
    ys = [finales[s] for s in orden]
    for n in range(1, len(ys)):
        ys[n] = max(ys[n], ys[n - 1] + gap)
    for s, y in zip(orden, ys):
        ax.text(x, y, s, color=INK2, fontsize=10, va="center")


def fig_curva(clave, titulo, nombre):
    fig, axs = plt.subplots(2, 1, figsize=(6.6, 5.2), sharex=True)
    for ax, d in zip(axs, DS):
        fin = {}
        for s in ESTR:
            M = np.array([[g[clave] for g in r["curve"]] for r in runs(s, d)])
            g = np.arange(M.shape[1])
            m, sd = M.mean(0), M.std(0)
            ax.fill_between(g, m - sd, m + sd, color=COL[s], alpha=0.10, lw=0)
            ax.plot(g, m, color=COL[s], lw=2.2)
            fin[s] = m[-1]
        ax.set_xlim(0, 58)
        ax.set_title(f"{d} · {titulo}")
        etiquetas_finales(ax, fin, 51.2)
    axs[1].set_xlabel("Generación")
    axs[0].legend(handles=[plt.Line2D([], [], color=COL[s], lw=2.2, label=LEY[s]) for s in ESTR],
                  loc="upper center", bbox_to_anchor=(0.5, 1.42), ncol=3, fontsize=9,
                  handlelength=1.5, columnspacing=1.0)
    fig.tight_layout()
    guardar(fig, nombre)


def alcance(front, grid, clave="train"):
    """Escalera: mejor accuracy alcanzado con <= s nodos (nan si ninguno)."""
    out = np.full(len(grid), np.nan)
    for i, s in enumerate(grid):
        v = [p[clave] for p in front if p["size"] <= s]
        if v:
            out[i] = max(v)
    return out


def fig_frente_mediano():
    fig, axs = plt.subplots(2, 1, figsize=(6.6, 5.2))
    for ax, d in zip(axs, DS):
        rs = runs("A_mo", d)
        smax = 90 if d == "JAFFE" else 70
        grid = np.arange(9, smax + 1)
        F = np.array([alcance(r["front"], grid) for r in rs])
        med = np.nanmedian(F, 0)
        ax.fill_between(grid, np.nanmin(F, 0), np.nanmax(F, 0), step="post",
                        color=COL["A_mo"], alpha=0.15, lw=0)
        ax.step(grid, med, where="post", color=COL["A_mo"], lw=2.4)
        for s, mk in (("A", "o"), ("A_nsga", "s")):
            z = np.array([r["size"] for r in runs(s, d)])
            a = np.array([r["train"] for r in runs(s, d)])
            ax.errorbar(z.mean(), a.mean(), yerr=a.std(ddof=1),
                        fmt=mk, ms=8, mfc="white", mec=COL[s], mew=2, ecolor=COL[s],
                        elinewidth=1.3, capsize=3, zorder=4)
        ax.set_xlim(5, smax)
        ax.set_title(f"{d} · accuracy de CV (%) vs nº de nodos")
        lo = np.nanmin(F)
        ax.set_ylim(lo - 1.5, max(np.nanmax(F), max(r["train"] for s in ESTR for r in runs(s, d))) + 1.8)
    axs[1].set_xlabel("Nº de nodos del árbol")
    h = [plt.Line2D([], [], color=COL["A_mo"], lw=2.4, label="A_mo: frente mediano (banda: mín–máx)"),
         plt.Line2D([], [], color=COL["A"], marker="o", mfc="white", mew=2, lw=0, label="A: media ± d.e."),
         plt.Line2D([], [], color=COL["A_nsga"], marker="s", mfc="white", mew=2, lw=0, label="A_nsga: media ± d.e.")]
    axs[0].legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, 1.42), ncol=3, fontsize=9,
                  handlelength=1.5, columnspacing=1.0)
    fig.tight_layout()
    guardar(fig, "slide_mo_frente_mediano.png")


def fig_frente_semilla(d="JAFFE", seed=7):
    r = [x for x in runs("A_mo", d) if x["seed"] == seed][0]
    pts = sorted(r["front"], key=lambda p: p["size"])
    x = [p["size"] for p in pts]
    fig, ax = plt.subplots(figsize=(6.6, 5.2))
    ax.step(x, [p["train"] for p in pts], where="post", color=COL["A_mo"], lw=2.2, alpha=0.6)
    ax.scatter(x, [p["train"] for p in pts], s=55, color=COL["A_mo"], edgecolor="white",
               lw=1.3, zorder=3, label="accuracy de CV (frente)")
    ax.scatter(x, [p["test"] for p in pts], s=55, marker="D", facecolor="white",
               edgecolor=INK2, lw=1.5, zorder=3, label="accuracy en test del mismo árbol")
    for a, b in zip(pts, pts):
        ax.plot([a["size"], a["size"]], [a["train"], a["test"]], color=GRID, lw=1, zorder=1)
    sel = r["selected"]
    notas = {
        0: ("solo MaxP de la imagen\n(sin filtros)", (16, 72.5)),
        1: ("+ 1 Conv 7×7", (17, 77.0)),
        3: ("2 Conv 5×5 en serie + Conv 7×7\n(15 nodos, mejor test)", (20, 98.2)),
        sel["max_acc"]: ("máx. accuracy de CV\n(criterio principal)", (36, 81.5)),
    }
    for i, (txt, pos) in notas.items():
        p = pts[i]
        y = p["test"] if i == 3 else p["train"]
        ax.annotate(txt, xy=(p["size"], y), xytext=pos, fontsize=9, color=INK2,
                    arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
    for nombre, i in (("knee", sel["knee"]), ("compact", sel["compact"])):
        p = pts[i]
        ax.text(p["size"] + 0.8, p["train"] - 1.1, nombre, fontsize=8.5, color=COL["A_mo"],
                fontweight="semibold")
    ax.set_xlabel("Nº de nodos del árbol")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title(f"A_mo · {d} · semilla {seed}: frente de {len(pts)} puntos")
    ax.set_ylim(68, 100)
    ax.set_xlim(5, 58)
    ax.legend(loc="lower right", fontsize=9)
    fig.tight_layout()
    guardar(fig, f"slide_mo_frente_{d}_s{seed}.png")


if __name__ == "__main__":
    fig_curva("max", "accuracy de CV del mejor árbol (%)", "slide_mo_accuracy.png")
    fig_curva("size", "nodos promedio en la población", "slide_mo_nodos.png")
    fig_frente_mediano()
    fig_frente_semilla()
