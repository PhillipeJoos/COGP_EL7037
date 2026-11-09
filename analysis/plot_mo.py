#!/usr/bin/env python3
"""
Figuras del experimento multiobjetivo: A (eaSimple original), A_nsga (NSGA-II
con un objetivo, control) y A_mo (NSGA-II con accuracy + nº de nodos).

Lee results/resumen_mo.json (lo genera analysis/collect_mo.py) y escribe en
results/:

  mo_frentes.png                 frentes de Pareto de A_mo (CV y test), con A y
                                 A_nsga como referencia
  mo_tamano_test.png             nodos y test del mejor árbol por estrategia,
                                 con Wilcoxon rank-sum
  mo_evolucion.png               accuracy CV máx. y tamaño medio de la
                                 población por generación (promedio de semillas)
  mo_evolucion_frente_<ds>.png   población de A_mo en las generaciones 0, 10 y 50

    python analysis/collect_mo.py
    python analysis/plot_mo.py
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import ranksums

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")

# Primeros tres slots de la paleta categórica (validados para todos los pares
# y para daltonismo). El color sigue a la estrategia en todas las figuras.
COL = {"A": "#2a78d6", "A_nsga": "#eb6834", "A_mo": "#1baf7a"}
NOMBRE = {"A": "A\n(original)", "A_nsga": "A_nsga\n(control)", "A_mo": "A_mo\n(multiobjetivo)"}
LEYENDA = {"A": "A (original)", "A_nsga": "A_nsga (control, 1 objetivo)",
           "A_mo": "A_mo (accuracy + nodos)"}
INK, INK2, MUTED, GRID, SURF = "#0b0b0b", "#52514e", "#8a8984", "#e6e5e1", "#fcfcfb"
DATASETS = ["FEI_1", "JAFFE"]
ESTR = ["A", "A_nsga", "A_mo"]

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Inter", "Segoe UI", "DejaVu Sans"],
    "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
    "axes.titlecolor": INK, "axes.titlesize": 11, "axes.titleweight": "semibold",
    "axes.titlelocation": "left", "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "figure.facecolor": SURF, "axes.facecolor": SURF,
    "savefig.facecolor": SURF, "legend.frameon": False,
    "axes.spines.top": False, "axes.spines.right": False,
})

R = json.load(open(os.path.join(RES, "resumen_mo.json"), encoding="utf-8"))
RUNS = R["runs"]


def runs(s, d):
    return sorted([r for r in RUNS if r["strategy"] == s and r["dataset"] == d],
                  key=lambda r: r["seed"])


def val(s, d, k):
    return np.array([r[k] for r in runs(s, d)], dtype=float)


def p_fmt(p):
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


def guardar(fig, nombre):
    ruta = os.path.join(RES, nombre)
    fig.savefig(ruta, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("->", ruta)


# ---------------------------------------------------------------------------
# 1. Frentes de Pareto (fila 1: accuracy de CV, fila 2: test)
# ---------------------------------------------------------------------------
def fig_frentes():
    fig, axs = plt.subplots(2, 2, figsize=(11, 7.6), sharex="col")
    for j, d in enumerate(DATASETS):
        for i, clave in enumerate(["train", "test"]):
            ax = axs[i, j]
            for r in runs("A_mo", d):
                pts = sorted(r["front"], key=lambda p: p["size"])
                x = [p["size"] for p in pts]
                y = [p[clave] for p in pts]
                if clave == "train":
                    # frente en escalera: entre dos puntos, más nodos no da
                    # más accuracy hasta el siguiente punto. En test no se
                    # unen: los puntos del frente ya no son un frente.
                    ax.step(x, y, where="post", color=COL["A_mo"], lw=1.4, alpha=0.5)
                ax.scatter(x, y, s=30, color=COL["A_mo"], edgecolor=SURF, lw=1.2, zorder=3)
            for s, mk in (("A", "o"), ("A_nsga", "s")):
                ax.scatter(val(s, d, "size"), val(s, d, clave), s=50, marker=mk,
                           facecolor="none", edgecolor=COL[s], lw=1.8, zorder=4)
            sub = "CV de entrenamiento" if clave == "train" else "test"
            ax.set_title(f"{d} · accuracy de {sub}")
            if j == 0:
                ax.set_ylabel("Accuracy (%)")
            if i == 1:
                ax.set_xlabel("Nº de nodos del árbol")
        ax = axs[0, j]
        p9 = min(runs("A_mo", d)[0]["front"], key=lambda p: p["size"])
        ax.annotate("9 nodos: solo MaxP de la imagen\n(ningún filtro); igual en las 7 semillas",
                    xy=(p9["size"], p9["train"]), xytext=(p9["size"] + 12, p9["train"] + 0.3),
                    fontsize=8.5, color=INK2, va="center",
                    arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
    h = [plt.Line2D([], [], color=COL["A_mo"], marker="o", lw=1.4, label="A_mo: frente final de cada semilla"),
         plt.Line2D([], [], color=COL["A"], marker="o", mfc="none", lw=0, mew=1.8, label="A: mejor árbol de cada semilla"),
         plt.Line2D([], [], color=COL["A_nsga"], marker="s", mfc="none", lw=0, mew=1.8, label="A_nsga: mejor árbol de cada semilla")]
    fig.legend(handles=h, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.02), fontsize=9.5)
    fig.tight_layout(rect=(0, 0, 1, 0.955))
    guardar(fig, "mo_frentes.png")


# ---------------------------------------------------------------------------
# 2. Nodos y test del mejor árbol (criterio principal)
# ---------------------------------------------------------------------------
def fig_tamano_test():
    fig, axs = plt.subplots(2, 2, figsize=(10, 7.4))
    rng = np.random.default_rng(0)
    for j, d in enumerate(DATASETS):
        for i, (k, etiqueta) in enumerate((("size", "nº de nodos del mejor árbol"),
                                           ("test", "accuracy en test (%)"))):
            ax = axs[i, j]
            todos = np.concatenate([val(s, d, k) for s in ESTR])
            top, rango = todos.max(), todos.max() - todos.min()
            for x, s in enumerate(ESTR):
                v = val(s, d, k)
                ax.boxplot([v], positions=[x], widths=0.5, showfliers=False,
                           medianprops=dict(color=COL[s], lw=2.2),
                           boxprops=dict(color=MUTED), whiskerprops=dict(color=MUTED),
                           capprops=dict(color=MUTED))
                ax.scatter(x + rng.uniform(-0.13, 0.13, len(v)), v, s=30, color=COL[s],
                           edgecolor=SURF, lw=1, zorder=3)
                ax.text(x + 0.3, np.median(v), f"{v.mean():.1f}", fontsize=8.5,
                        color=INK2, va="center")
            # A vs A_nsga = efecto del algoritmo; A_nsga vs A_mo = efecto del objetivo
            for n, (a, b) in enumerate((("A", "A_nsga"), ("A_nsga", "A_mo"))):
                p = ranksums(val(a, d, k), val(b, d, k)).pvalue
                y = top + rango * (0.12 + 0.16 * n)
                xa, xb = ESTR.index(a), ESTR.index(b)
                ax.plot([xa, xa, xb, xb], [y - rango * 0.03, y, y, y - rango * 0.03],
                        color=MUTED, lw=0.9)
                ax.text((xa + xb) / 2, y + rango * 0.02, p_fmt(p), ha="center", va="bottom",
                        fontsize=8.5, color=INK if p < 0.05 else INK2,
                        fontweight="semibold" if p < 0.05 else "normal")
            ax.set_ylim(todos.min() - rango * 0.08, top + rango * 0.48)
            ax.set_xticks(range(3), [NOMBRE[s] for s in ESTR], fontsize=9)
            ax.grid(axis="x", visible=False)
            ax.set_title(f"{d} · {etiqueta}")
    fig.text(0.01, -0.015,
             "Wilcoxon rank-sum, 7 semillas por estrategia (número = promedio). "
             "A vs A_nsga aísla el cambio de algoritmo; A_nsga vs A_mo aísla el objetivo de tamaño.",
             fontsize=8.5, color=INK2)
    fig.tight_layout()
    guardar(fig, "mo_tamano_test.png")


# ---------------------------------------------------------------------------
# 3. Evolución por generación (promedio de las 7 semillas)
# ---------------------------------------------------------------------------
def fig_evolucion():
    fig, axs = plt.subplots(2, 2, figsize=(11, 7), sharex=True)
    for j, d in enumerate(DATASETS):
        for i, (k, etiqueta) in enumerate((("max", "accuracy de CV del mejor (%)"),
                                           ("size", "nodos promedio en la población"))):
            ax = axs[i, j]
            finales = {}
            for s in ESTR:
                M = np.array([[g[k] for g in r["curve"]] for r in runs(s, d)])
                gens = np.arange(M.shape[1])
                m, sd = M.mean(0), M.std(0)
                ax.fill_between(gens, m - sd, m + sd, color=COL[s], alpha=0.10, lw=0)
                ax.plot(gens, m, color=COL[s], lw=2)
                finales[s] = m[-1]
            # etiquetas al final de cada línea, separadas si quedan encimadas
            y0, y1 = ax.get_ylim()
            gap = (y1 - y0) * 0.055
            orden = sorted(finales, key=finales.get)
            ys = [finales[s] for s in orden]
            for n in range(1, len(ys)):
                ys[n] = max(ys[n], ys[n - 1] + gap)
            for s, y in zip(orden, ys):
                ax.text(gens[-1] + 0.8, y, s, color=INK2, fontsize=8.5, va="center")
            ax.set_title(f"{d} · {etiqueta}")
            ax.set_xlim(0, 56)
            if i == 1:
                ax.set_xlabel("Generación")
    h = [plt.Line2D([], [], color=COL[s], lw=2, label=LEYENDA[s]) for s in ESTR]
    fig.legend(handles=h, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.02), fontsize=9.5)
    fig.text(0.01, -0.01, "Línea: promedio de 7 semillas; banda: ± 1 desviación estándar.",
             fontsize=8.5, color=INK2)
    fig.tight_layout(rect=(0, 0, 1, 0.955))
    guardar(fig, "mo_evolucion.png")


# ---------------------------------------------------------------------------
# 4. Cómo avanza el frente: población de A_mo en gen 0, 10 y 50 (una semilla)
# ---------------------------------------------------------------------------
def frente(puntos):
    """Puntos no dominados (max accuracy, min nodos)."""
    nd = []
    for a, z in puntos:
        if not any((a2 >= a and z2 <= z) and (a2 > a or z2 < z) for a2, z2 in puntos):
            nd.append((a, z))
    return sorted(set(nd), key=lambda t: t[1])


def fig_evolucion_frente(d, seed=1, gens=("0", "10", "50")):
    hist = R["pophist"].get(f"{d}_{seed}")
    if not hist:
        return
    # rampa secuencial de un solo tono (aqua): gen temprana clara, final oscura
    tonos = ["#9fdcc4", "#3fb98b", "#0a6b49"]
    fig, ax = plt.subplots(figsize=(8, 5))
    for g, c in zip(gens, tonos):
        pts = [(a, z) for a, z, _ in hist[g]]
        ax.scatter([z for _, z in pts], [a for a, _ in pts], s=7, color=c, alpha=0.35, lw=0)
        f = frente(pts)
        ax.step([z for _, z in f], [a for a, _ in f], where="post", color=c, lw=2)
        ax.scatter([z for _, z in f], [a for a, _ in f], s=30, color=c, edgecolor=SURF,
                   lw=1.2, zorder=3, label=f"generación {g}")
    ax.set_xlim(0, 80)
    piso = min(a for a, _, _ in hist[gens[-1]])
    ax.set_ylim(max(0, piso - 15), 100)
    ax.set_xlabel("Nº de nodos del árbol")
    ax.set_ylabel("Accuracy de CV (%)")
    ax.set_title(f"A_mo · {d} · semilla {seed}: población (puntos) y frente (línea)")
    ax.legend(loc="lower right", fontsize=9)
    fig.tight_layout()
    guardar(fig, f"mo_evolucion_frente_{d}.png")


if __name__ == "__main__":
    fig_frentes()
    fig_tamano_test()
    fig_evolucion()
    for d in DATASETS:
        fig_evolucion_frente(d)
