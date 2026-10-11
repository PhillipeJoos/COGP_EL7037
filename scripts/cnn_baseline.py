#!/usr/bin/env python3
"""
Baseline CNN-5 de Bi, Xue y Zhang (CEC 2019, Sec. IV-B), sobre los mismos
splits que usa COGP.

Lo que el paper especifica:
    2 capas convolucionales, 1 max-pooling, 2 capas densas; dropout 0.25
    después del pooling y 0.5 después de la primera densa; ReLU; entropía
    cruzada; batch 128; 500 épocas; 30 corridas independientes.

Lo que el paper NO especifica y aquí se fija (declararlo en el informe):
    32 y 64 filtros de 3x3, pooling 2x2, densa de 128 y optimizador Adadelta
    (lr = 1.0). Es la configuración del ejemplo clásico de Keras para MNIST,
    que calza con todo lo que el paper sí dice. Píxeles escalados a [0, 1].

Protocolo: se entrena con TODO el train las épocas indicadas y se reporta el
test de la ÚLTIMA época. No hay early stopping ni selección de época usando
el test. `acc_ep*` (test en épocas intermedias) es solo informativo.

No es una corrida de GP: no usa DEAP ni toca results/<estrategia>/. Escribe
results/baselines/cnn5_<dataset>.csv (una fila por semilla).

Uso:
    python scripts/cnn_baseline.py -d FEI_1 JAFFE                  # semillas 1-5,7,13
    python scripts/cnn_baseline.py -d FEI_1 JAFFE --seeds "1-30"   # como el paper
    python scripts/cnn_baseline.py -d FEI_1 --seeds 1 --epochs 20  # prueba rápida
"""

import argparse
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

import datasets  # noqa: E402

# Tabla V del paper: media ± std de CNN-5 en test (30 corridas).
PAPER_CNN5 = {"FEI_1": "95.40 ± 1.30", "JAFFE": "90.96 ± 2.68"}


class CNN5(nn.Module):
    """conv-conv-pool-densa-densa: las cinco capas del paper."""

    def __init__(self, alto, ancho, n_clases):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3), nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout(0.25),
        )
        plano = 64 * ((alto - 4) // 2) * ((ancho - 4) // 2)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(plano, 128), nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, n_clases),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def parse_seeds(texto):
    seeds = []
    for parte in texto.replace(",", " ").split():
        if "-" in parte:
            a, b = parte.split("-")
            seeds.extend(range(int(a), int(b) + 1))
        else:
            seeds.append(int(parte))
    return seeds


def accuracy(modelo, x, y):
    modelo.eval()
    with torch.no_grad():
        return 100.0 * (modelo(x).argmax(1) == y).float().mean().item()


def entrenar(x_tr, y_tr, x_te, y_te, seed, epochs, batch, optim, lr, hitos):
    torch.manual_seed(seed)
    np.random.seed(seed)
    gen = torch.Generator().manual_seed(seed)

    modelo = CNN5(x_tr.shape[2], x_tr.shape[3], int(y_tr.max()) + 1)
    if optim == "adadelta":
        opt = torch.optim.Adadelta(modelo.parameters(), lr=lr or 1.0)
    else:
        opt = torch.optim.Adam(modelo.parameters(), lr=lr or 1e-3)
    criterio = nn.CrossEntropyLoss()

    curva, n = {}, len(y_tr)
    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        modelo.train()
        orden = torch.randperm(n, generator=gen)
        for i in range(0, n, batch):
            idx = orden[i:i + batch]
            opt.zero_grad()
            perdida = criterio(modelo(x_tr[idx]), y_tr[idx])
            perdida.backward()
            opt.step()
        if ep in hitos:
            curva[ep] = round(accuracy(modelo, x_te, y_te), 2)
    return {
        "test_accuracy": round(accuracy(modelo, x_te, y_te), 2),
        "train_accuracy": round(accuracy(modelo, x_tr, y_tr), 2),
        "final_loss": round(perdida.item(), 5),
        "train_time_s": round(time.perf_counter() - t0, 1),
        "n_params": sum(p.numel() for p in modelo.parameters()),
        **{f"acc_ep{e}": a for e, a in curva.items()},
    }


def a_tensor(x):
    """(N, H, W) en 0..255 -> (N, 1, H, W) float32 en [0, 1]."""
    return torch.tensor(np.asarray(x, dtype=np.float32) / 255.0).unsqueeze(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-d", "--datasets", nargs="+", default=["FEI_1", "JAFFE"])
    ap.add_argument("--seeds", default="1-5,7,13",
                    help='semillas de inicialización; "1-30" para igualar el paper')
    ap.add_argument("--epochs", type=int, default=500)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--optim", choices=["adadelta", "adam"], default="adadelta")
    ap.add_argument("--lr", type=float, default=None,
                    help="por defecto 1.0 en Adadelta y 1e-3 en Adam")
    ap.add_argument("--threads", type=int, default=0,
                    help="hilos de torch (0 = los que elija torch)")
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "results", "baselines"))
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)

    seeds = parse_seeds(args.seeds)
    hitos = {e for e in (50, 100, 200, 300, 400) if e < args.epochs}
    os.makedirs(args.out_dir, exist_ok=True)

    for nombre in args.datasets:
        x_tr, y_tr, x_te, y_te = datasets.load(nombre)
        xt, xe = a_tensor(x_tr), a_tensor(x_te)
        yt = torch.tensor(np.asarray(y_tr), dtype=torch.long)
        ye = torch.tensor(np.asarray(y_te), dtype=torch.long)
        print(f"\n=== CNN-5 en {nombre}: train {tuple(xt.shape)}, test {tuple(xe.shape)}, "
              f"{int(yt.max()) + 1} clases, {args.epochs} épocas, {args.optim} ===")

        filas = []
        for seed in seeds:
            r = entrenar(xt, yt, xe, ye, seed, args.epochs, args.batch,
                         args.optim, args.lr, hitos)
            filas.append({"method": "CNN5", "dataset": nombre, "seed": seed,
                          "epochs": args.epochs, "batch": args.batch,
                          "optim": args.optim, **r})
            print(f"  semilla {seed:>2}: test {r['test_accuracy']:6.2f}  "
                  f"train {r['train_accuracy']:6.2f}  ({r['train_time_s']:.0f} s)")

        df = pd.DataFrame(filas)
        sufijo = "" if args.epochs == 500 else f"_ep{args.epochs}"
        out = os.path.join(args.out_dir, f"cnn5_{nombre}{sufijo}.csv")
        df.to_csv(out, index=False)
        t = df.test_accuracy
        print(f"  -> test {t.mean():.2f} ± {t.std():.2f}  (max {t.max():.2f}, n={len(t)}, "
              f"{int(df.n_params.iloc[0]):,} parámetros)")
        if nombre in PAPER_CNN5:
            print(f"     paper (Tabla V, su split): {PAPER_CNN5[nombre]}")
        print(f"     escrito {out}")


if __name__ == "__main__":
    main()
