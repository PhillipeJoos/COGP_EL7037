#!/usr/bin/env python3
"""
Conversión de KTH-TIPS (texturas, 10 materiales x 81 imágenes) a los .npy
que espera `src/datasets.py`.

Versión del dataset: KTH-TIPS ORIGINAL (810 imágenes). La Tabla III de Bi et
al. (2019) indica 10 clases, 480 train y 330 test = 810, que solo calza con
esta versión, aunque su referencia [37] cite el documento de KTH-TIPS2
(11 materiales, miles de imágenes).

Estructura esperada (tal como viene el .tar, sin la carpeta contenedora):

    data/KTH_raw/<material>/<NN>-scale_<S>_im_<I>_grey.png
    ej: data/KTH_raw/linen/44-scale_3_im_7_grey.png

Cada material tiene 9 escalas x 9 imágenes (3 poses x 3 iluminaciones).

Preprocesamiento (el paper solo dice "50x50"; el resto se fija aquí):
  - 63 de las 810 imágenes no son de 200x200 (vienen recortadas de otro
    tamaño). Para no deformar la textura se recorta el cuadrado central más
    grande y recién entonces se reduce a 50x50 con LANCZOS.
  - Escala de grises, valores 0..255 en float64, igual que FEI_1 y JAFFE.

Split: 48 imágenes por clase a train y las 33 restantes a test, al azar con
semilla fija. Es la receta que describe el grupo de Bi ("N imágenes por clase
para entrenar, el resto para test"); la partición exacta del paper no se
conoce.

La licencia de KTH-TIPS no se revisó: data/KTH_raw/ y data/KTH/ están en
.gitignore. Cada PC genera sus .npy con este script.

Uso:
    python scripts/prepare_kth.py
    python scripts/prepare_kth.py --raw-dir data/KTH_raw --seed 1
"""

import argparse
import os
import re
import sys

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

import datasets  # noqa: E402

IMAGE_SIZE = datasets.DATASETS["KTH"]["image_size"]     # (50, 50), Tabla III
N_CLASSES = datasets.DATASETS["KTH"]["n_classes"]       # 10
POR_CLASE, TRAIN_POR_CLASE = 81, 48                     # 480 / 330 como el paper

PATRON = re.compile(r"^(\d+)-scale_(\d+)_im_(\d+)_(grey|col)\.png$", re.IGNORECASE)


def cuadrado_central(img):
    """Recorta el cuadrado centrado más grande (no cambia las de 200x200)."""
    w, h = img.size
    lado = min(w, h)
    izq, arr = (w - lado) // 2, (h - lado) // 2
    return img.crop((izq, arr, izq + lado, arr + lado))


def cargar(raw_dir):
    materiales = sorted(d for d in os.listdir(raw_dir)
                        if os.path.isdir(os.path.join(raw_dir, d)))
    if len(materiales) != N_CLASSES:
        raise SystemExit(f"Esperaba {N_CLASSES} carpetas de material en {raw_dir}, "
                         f"hay {len(materiales)}: {materiales}")
    X, y, nombres, escalas, no_cuadradas = [], [], [], [], 0
    for label, material in enumerate(materiales):
        carpeta = os.path.join(raw_dir, material)
        archivos = sorted(f for f in os.listdir(carpeta) if PATRON.match(f))
        if len(archivos) != POR_CLASE:
            raise SystemExit(f"{material}: esperaba {POR_CLASE} imágenes, hay {len(archivos)}")
        for nombre in archivos:
            img = Image.open(os.path.join(carpeta, nombre)).convert("L")
            if img.size[0] != img.size[1]:
                no_cuadradas += 1
            img = cuadrado_central(img).resize(IMAGE_SIZE, Image.LANCZOS)
            X.append(np.asarray(img, dtype=np.float64))
            y.append(label)
            nombres.append(f"{material}/{nombre}")
            escalas.append(int(PATRON.match(nombre).group(2)))
    print(f"{len(y)} imágenes, {len(materiales)} clases; {no_cuadradas} no eran cuadradas "
          f"(recorte central antes de reducir)")
    return np.stack(X), np.asarray(y), np.asarray(nombres), np.asarray(escalas), materiales


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default=os.path.join(ROOT, "data", "KTH_raw"))
    ap.add_argument("--seed", type=int, default=1,
                    help="semilla del split; se fija una vez, no tiene relación con las "
                         "semillas de las corridas")
    args = ap.parse_args()

    X, y, nombres, escalas, materiales = cargar(args.raw_dir)

    rng = np.random.RandomState(args.seed)
    es_train = np.zeros(len(y), dtype=bool)
    for c in range(N_CLASSES):
        idx = np.flatnonzero(y == c)
        es_train[rng.choice(idx, size=TRAIN_POR_CLASE, replace=False)] = True
    # Orden barajado (no por clase): la CV de 5 folds sin shuffle lo necesita.
    i_tr = rng.permutation(np.flatnonzero(es_train))
    i_te = rng.permutation(np.flatnonzero(~es_train))

    datasets.prepare_dataset("KTH", X[i_tr], y[i_tr], split="train")
    datasets.prepare_dataset("KTH", X[i_te], y[i_te], split="test")
    carpeta, prefix = datasets.path_of("KTH"), datasets.DATASETS["KTH"]["prefix"]
    # Metadatos para diagnóstico (no los usa el GP): archivo y escala de cada imagen.
    np.save(os.path.join(carpeta, f"{prefix}_train_files.npy"), nombres[i_tr])
    np.save(os.path.join(carpeta, f"{prefix}_test_files.npy"), nombres[i_te])
    np.save(os.path.join(carpeta, f"{prefix}_train_scales.npy"), escalas[i_tr])
    np.save(os.path.join(carpeta, f"{prefix}_test_scales.npy"), escalas[i_te])

    with open(os.path.join(carpeta, f"{prefix}_properties.txt"), "w") as f:
        f.write(f"Number of Classes {N_CLASSES}\n")
        for label, material in enumerate(materiales):
            f.write(f"{material} {label}\n")
        f.write(f"Instances for training {len(i_tr)}\n")
        f.write(f"Instances for testing {len(i_te)}\n")
        f.write(f"Image Size {IMAGE_SIZE[0]}  {IMAGE_SIZE[1]}\n")
        f.write(f"Split seed {args.seed}\n")

    print(f"train={X[i_tr].shape} test={X[i_te].shape}  "
          f"por clase en train: {np.bincount(y[i_tr]).tolist()}")
    print(f"Guardado en {carpeta}")


if __name__ == "__main__":
    main()
