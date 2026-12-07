#!/usr/bin/env python3
"""
Figuras para responder las dos críticas del Avance 4 (presentación final).

  results/critica1_regimenes.png   test de píxeles, CNN-5 y COGP por dataset
  results/critica1_sobreajuste.png CV de la evolución -> otra partición -> test
                                   (sobreajuste_cv.csv), por dataset
  results/critica2_cnn_kth.png     CNN-5 en KTH (barrido, elegida por CV,
                                   diagnóstico) contra las estrategias de COGP

Lee solo CSV ya generados (summary_runs, sobreajuste_cv, baselines/*).
    python analysis/plot_criticas.py
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
BAS = os.path.join(RES, "baselines")

# Paleta del deck de la presentación
AZUL, CORAL, CELESTE = "#2B5DDF", "#FF5757", "#8DA1FF"
CNN, PIX = "#3A3A3A", "#9A9A9A"
TINTA, SUAVE, GRILLA = "#222222", "#6B6B6B", "#E3E3E3"
plt.rcParams.update({"font.family": "Arial", "font.size": 12, "axes.edgecolor": "#BBBBBB",
                     "axes.labelcolor": TINTA, "xtick.color": SUAVE, "ytick.color": SUAVE})

DATASETS = ["FEI_1", "JAFFE", "KTH", "JAFFE_SI"]
ETIQ_DS = {"FEI_1": "FEI_1\n(2 clases)", "JAFFE": "JAFFE\n(7 clases)",
           "KTH": "KTH-TIPS\n(10 texturas)", "JAFFE_SI": "JAFFE_SI\n(personas nuevas)"}
REGIMEN = {"FEI_1": ("empate en el techo", SUAVE), "JAFFE": ("empate en el techo", SUAVE),
           "KTH": ("COGP ≥ CNN-5", AZUL), "JAFFE_SI": ("COGP pierde", CORAL)}


def limpiar(ax):
    for lado in ("top", "right"):
        ax.spines[lado].set_visible(False)
    ax.grid(axis="y", color=GRILLA, linewidth=0.8, zorder=0)
    ax.tick_params(length=0)


def cargar():
    runs = pd.read_csv(os.path.join(RES, "summary_runs.csv"))
    pix = pd.read_csv(os.path.join(BAS, "pixels.csv"))
    pix = pix[(pix.metodo == "LinearSVC") & pix.escalado.str.startswith("COGP")].set_index("dataset")
    cnn = {ds: pd.read_csv(os.path.join(BAS, f"cnn5_{ds}.csv")).test_accuracy for ds in DATASETS if ds != "KTH"}
    cnn["KTH"] = pd.read_csv(os.path.join(BAS, "cnn5_KTH_sens_seleccionada.csv")).test_accuracy
    diag = pd.read_csv(os.path.join(BAS, "cnn5_KTH_diag.csv"))
    return runs, pix, cnn, diag


def critica1_regimenes(runs, pix, cnn, diag):
    fig, ax = plt.subplots(figsize=(12, 5.6))
    off = {"pix": -0.27, "cnn": 0.0, "cogp": 0.27}
    rng = np.random.default_rng(0)
    for i, ds in enumerate(DATASETS):
        # píxeles: mismo escalado (MinMax) y SVM que COGP
        ax.scatter(i + off["pix"], pix.loc[ds, "test"], marker="D", s=70, color=PIX, zorder=3)
        # CNN-5
        c = cnn[ds]
        ax.errorbar(i + off["cnn"], c.mean(), yerr=c.std(ddof=1), fmt="o", ms=9, color=CNN,
                    capsize=0, elinewidth=2, zorder=3)
        if ds == "KTH":
            a = diag[diag.condicion == "aug"].test_accuracy
            ax.errorbar(i + off["cnn"] + 0.1, a.mean(), yerr=a.std(ddof=1), fmt="o", ms=9, mfc="white",
                        mec=CNN, mew=2, color=CNN, capsize=0, elinewidth=2, zorder=3)
            ax.annotate(f"CNN-5 con aumento\nde datos: {a.mean():.1f}", (i + off["cnn"] + 0.1, a.mean()),
                        xytext=(-12, 0), textcoords="offset points", fontsize=10, color=SUAVE,
                        ha="right", va="center")
            ax.annotate(f"{c.mean():.1f}", (i + off["cnn"], c.mean()), xytext=(-12, 0),
                        textcoords="offset points", fontsize=10, color=SUAVE, ha="right", va="center")
        # COGP: cada corrida (todas las estrategias) + media ± desv.
        g = runs[runs.dataset == ds].test_accuracy
        ax.scatter(i + off["cogp"] + rng.uniform(-0.06, 0.06, len(g)), g, s=12, color=CELESTE,
                   alpha=0.6, zorder=2, linewidths=0)
        ax.errorbar(i + off["cogp"], g.mean(), yerr=g.std(ddof=1), fmt="o", ms=10, color=AZUL,
                    capsize=0, elinewidth=2.2, zorder=4)
        ax.text(i + off["cogp"] + 0.09, g.mean(), f"{g.mean():.1f}", va="center", fontsize=11,
                color=TINTA, fontweight="bold")
        txt, col = REGIMEN[ds]
        ax.text(i, 101.5, txt, ha="center", fontsize=13, color=col, fontweight="bold")
    ax.set_xticks(range(len(DATASETS)))
    ax.set_xticklabels([ETIQ_DS[d] for d in DATASETS], fontsize=12.5, color=TINTA)
    ax.set_ylim(15, 104)
    ax.set_xlim(-0.55, len(DATASETS) - 0.45)
    ax.set_ylabel("Accuracy de test (%)")
    limpiar(ax)
    h = [plt.Line2D([], [], marker="D", ls="", color=PIX, ms=8, label="Píxeles + SVM (mismo escalado que COGP)"),
         plt.Line2D([], [], marker="o", ls="", color=CNN, ms=9, label="CNN-5 (media ± desv.)"),
         plt.Line2D([], [], marker="o", ls="", color=AZUL, ms=9, label="COGP, todas las estrategias (media ± desv.)"),
         plt.Line2D([], [], marker="o", ls="", color=CELESTE, ms=5, label="COGP, una corrida")]
    ax.legend(handles=h, loc="lower left", frameon=False, fontsize=10.5, ncol=2)
    out = os.path.join(RES, "critica1_regimenes.png")
    fig.tight_layout()
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out


def critica1_sobreajuste():
    """Train (SVM sobre sus propias imágenes) -> CV de la evolución (fitness) -> test,
    mejor árbol de cada corrida de A-D. Train sale de train_acc_mejor.py; el CV de la
    evolución y el ρ dentro del HOF, de sobreajuste_cv.py."""
    d = pd.read_csv(os.path.join(RES, "sobreajuste_cv.csv"))
    ev = d[d.strategy != "pixeles"]
    tr = pd.read_csv(os.path.join(RES, "train_acc_mejor.csv"))
    r0 = ev[ev["rank"] == 0].merge(tr[["dataset", "strategy", "seed", "train_acc"]],
                                    on=["dataset", "strategy", "seed"])
    px = d[d.strategy == "pixeles"].merge(tr[tr.strategy == "pixeles"][["dataset", "train_acc"]], on="dataset")
    etapas = ["train_acc", "cv_evolucion", "test"]
    etiq = ["Train", "CV de la\nevolución", "Test"]
    fig, axes = plt.subplots(1, 4, figsize=(15, 4.8))
    for ax, ds in zip(axes, DATASETS):
        sub = r0[r0.dataset == ds]
        for _, f in sub.iterrows():
            ax.plot(range(3), f[etapas].to_numpy(float), color=CELESTE, alpha=0.35, lw=1, zorder=1)
        m = sub[etapas].mean().to_numpy()
        ax.plot(range(3), m, color=AZUL, lw=3, marker="o", ms=9, zorder=3)
        for k, v in enumerate(m):
            ax.text(k, v + 1.2, f"{v:.1f}", ha="center", va="bottom", fontsize=11, color=TINTA,
                    fontweight="bold")
        p = px[px.dataset == ds][etapas].iloc[0].to_numpy(float)
        ax.plot(range(3), p, color=PIX, lw=2, ls=(0, (4, 3)), marker="D", ms=6, zorder=2)
        rho = ev[ev.dataset == ds][["cv_evolucion", "test"]].corr(method="spearman").iloc[0, 1]
        brecha = m[1] - m[2]
        col = CORAL if ds == "JAFFE_SI" else (AZUL if ds == "KTH" else SUAVE)
        ax.set_title(f"{ds.replace('KTH', 'KTH-TIPS')}", fontsize=14, color=TINTA, fontweight="bold",
                     loc="left", pad=26)
        ax.text(0.0, 1.02, f"CV − test: {brecha:+.1f} pp · ρ(CV, test) = {rho:.2f}",
                transform=ax.transAxes, fontsize=10.5, color=col, va="bottom")
        ax.set_xticks(range(3))
        ax.set_xticklabels(etiq, fontsize=10.5, color=TINTA)
        lo = min(np.min(sub[etapas].to_numpy()), p.min())
        hi = max(np.max(sub[etapas].to_numpy()), p.max())
        ax.set_ylim(lo - 4, hi + 4)
        ax.set_yticks([t for t in ax.get_yticks() if lo - 4 <= t <= 100])
        ax.set_xlim(-0.3, 2.3)
        limpiar(ax)
    axes[0].set_ylabel("Accuracy (%)")
    h = [plt.Line2D([], [], color=AZUL, lw=3, marker="o", label="COGP: mejor árbol de cada corrida (media)"),
         plt.Line2D([], [], color=CELESTE, lw=1, label="una corrida"),
         plt.Line2D([], [], color=PIX, lw=2, ls=(0, (4, 3)), marker="D", label="Píxeles + SVM (control: no pasó por la selección)")]
    fig.legend(handles=h, loc="lower center", ncol=3, frameon=False, fontsize=11, bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout(w_pad=2.5)
    out = os.path.join(RES, "critica1_sobreajuste.png")
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out


def critica2_cnn_kth(runs, cnn, diag):
    orig = pd.read_csv(os.path.join(BAS, "cnn5_KTH.csv")).test_accuracy
    kth = runs[runs.dataset == "KTH"]
    filas = [  # (etiqueta, valores, color, grupo)
        ("CNN-5 original (Avance 4)", orig, CNN, "cnn"),
        ("CNN-5 elegida por CV", cnn["KTH"], CNN, "cnn"),
        ("CNN-5 elegida + aumento de datos", diag[diag.condicion == "aug"].test_accuracy, CORAL, "cnn"),
        ("COGP Dw (restringida)", kth[kth.strategy == "Dw"].test_accuracy, AZUL, "cogp"),
        ("COGP A (original)", kth[kth.strategy == "A"].test_accuracy, AZUL, "cogp"),
        ("COGP Aw", kth[kth.strategy == "Aw"].test_accuracy, AZUL, "cogp"),
        ("COGP B (bordes)", kth[kth.strategy == "B"].test_accuracy, AZUL, "cogp"),
        ("COGP C (textura)", kth[kth.strategy == "C"].test_accuracy, AZUL, "cogp"),
    ]
    fig, ax = plt.subplots(figsize=(12, 5.4))
    rng = np.random.default_rng(1)
    n = len(filas)
    for k, (lab, v, col, grupo) in enumerate(filas):
        y = n - 1 - k - (0.6 if grupo == "cogp" else 0)
        v = np.asarray(v, float)
        ax.scatter(v, y + rng.uniform(-0.12, 0.12, len(v)), s=14, color=col, alpha=0.35, linewidths=0, zorder=2)
        if grupo == "barrido":
            ax.plot([v.min(), v.max()], [y, y], color=PIX, lw=6, alpha=0.5, solid_capstyle="round", zorder=1)
            ax.text(v.max() + 0.6, y, f"{v.min():.0f}–{v.max():.0f}", va="center", fontsize=11, color=SUAVE,
                    zorder=5, bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
            continue
        ax.errorbar(v.mean(), y, xerr=v.std(ddof=1), fmt="o", ms=9, color=col, elinewidth=2, capsize=0, zorder=3)
        ax.text(v.mean() + v.std(ddof=1) + 0.6, y, f"{v.mean():.1f}  (n={len(v)})", va="center",
                fontsize=11, color=TINTA, fontweight="bold" if col == CORAL or "B (" in lab or "C (" in lab else "normal",
                zorder=5, bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
    ys = [n - 1 - k - (0.6 if g == "cogp" else 0) for k, (_, _, _, g) in enumerate(filas)]
    ax.set_yticks(ys)
    ax.set_yticklabels([f[0] for f in filas], fontsize=11.5, color=TINTA)
    ax.axvline(82.56, color=CORAL, ls=(0, (4, 3)), lw=1.2, zorder=0)
    ax.text(82.56, n - 0.35, "CNN-5 del paper 82.6", color=CORAL, fontsize=10.5, ha="center")
    ax.axvline(78.49, color=AZUL, ls=(0, (4, 3)), lw=1.2, zorder=0, alpha=0.7)
    ax.text(78.49, -1.25, "COGP del paper 78.5", color=AZUL, fontsize=10.5, ha="center")
    ax.set_xlim(65, 92)
    ax.set_ylim(-1.5, n)
    ax.set_xlabel("Accuracy de test en KTH-TIPS (%)  ·  píxeles + SVM: 41.2 (fuera del eje)")
    for lado in ("top", "right"):
        ax.spines[lado].set_visible(False)
    ax.grid(axis="x", color=GRILLA, linewidth=0.8, zorder=0)
    ax.tick_params(length=0)
    fig.tight_layout()
    out = os.path.join(RES, "critica2_cnn_kth.png")
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out


def main():
    runs, pix, cnn, diag = cargar()
    import sys
    pedidas = set(sys.argv[1:]) or {"regimenes", "sobreajuste", "cnn"}
    if "regimenes" in pedidas:
        print("Guardado:", critica1_regimenes(runs, pix, cnn, diag))
    if "sobreajuste" in pedidas:
        print("Guardado:", critica1_sobreajuste())
    if "cnn" in pedidas:
        print("Guardado:", critica2_cnn_kth(runs, cnn, diag))


if __name__ == "__main__":
    main()
