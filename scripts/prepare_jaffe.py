#!/usr/bin/env python3
"""
Conversión del dataset JAFFE (imágenes .tiff sueltas) a los .npy que espera
`src/datasets.py`.

Se corre UNA sola vez (no en cada una de las 30 corridas de `run.py`), igual
que se hizo para FEI_1: cuatro .npy en escala de grises, shape (N, H, W),
guardados con `datasets.prepare_dataset()` — así el costo de leer/decodificar
imágenes no se paga en cada corrida.

Convención de nombre de archivo de JAFFE (ver README_FIRST.txt del propio
dataset, sección "LABELS"):

    <POSER>.<EXPR><POSE>.<SEQ>.tiff
    ej: KA.AN1.39.tiff  ->  posadora KA, expresión AN (angry), pose 1, #39

El orden de las 7 expresiones (y por lo tanto el entero de cada clase) es el
mismo que aparece ahí: NE HA SA SU AN DI FE. Se deja fijo en EXPRESIONES para
que el mapeo sea reproducible y quede documentado en jaffe_properties.txt.

Uso:
    python scripts/prepare_jaffe.py
    python scripts/prepare_jaffe.py --raw-dir data/jaffe --seed 1

Nota Windows: `datasets.path_of("JAFFE")` apunta a data/JAFFE, pero el
sistema de archivos de Windows no distingue mayúsculas/minúsculas, así que
si tus .tiff están en data/jaffe es la MISMA carpeta física y los .npy
quedan junto a los .tiff sin que tengas que mover nada. En un filesystem
case-sensitive (Linux/Mac) tendrías que renombrar la carpeta a "JAFFE".
"""

import argparse
import os
import re
import sys
from collections import Counter

import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

import datasets  # noqa: E402

IMAGE_SIZE = datasets.DATASETS["JAFFE"]["image_size"]  # (32, 32), Table III de Bi et al. 2019
N_CLASSES = datasets.DATASETS["JAFFE"]["n_classes"]    # 7
TOTAL_JAFFE = 213  # tamaño del dataset completo, según el paper y el README_FIRST.txt

# Mismo orden que "Letters 4,5" en README_FIRST.txt del dataset -> label = índice.
EXPRESIONES = ["NE", "HA", "SA", "SU", "AN", "DI", "FE"]
NOMBRE = {
    "NE": "neutral", "HA": "happy", "SA": "sad", "SU": "surprise",
    "AN": "angry", "DI": "disgust", "FE": "fear",
}
CODIGO_A_LABEL = {codigo: i for i, codigo in enumerate(EXPRESIONES)}

PATRON_NOMBRE = re.compile(r"^([A-Z]{2})\.([A-Z]{2})(\d)\.(\d+)\.tiff$", re.IGNORECASE)


def cargar_imagenes(raw_dir):
    """Lee todos los .tiff de raw_dir, valida el nombre y arma (X, y)."""
    archivos = sorted(f for f in os.listdir(raw_dir) if f.lower().endswith(".tiff"))
    if not archivos:
        raise SystemExit(f"No encontré archivos .tiff en {raw_dir}")

    X, y, descartados = [], [], []
    for nombre in archivos:
        m = PATRON_NOMBRE.match(nombre)
        if not m:
            descartados.append(nombre)
            continue
        _poser, expr, _pose, _seq = m.groups()
        expr = expr.upper()
        if expr not in CODIGO_A_LABEL:
            descartados.append(nombre)
            continue

        img = Image.open(os.path.join(raw_dir, nombre)).convert("L")
        img = img.resize(IMAGE_SIZE, Image.LANCZOS)
        X.append(np.asarray(img, dtype=np.float64))
        y.append(CODIGO_A_LABEL[expr])

    if descartados:
        preview = descartados[:5]
        extra = " ..." if len(descartados) > 5 else ""
        print(f"Aviso: {len(descartados)} archivo(s) no calzan con el patrón esperado "
              f"y se ignoraron: {preview}{extra}")

    return np.stack(X), np.asarray(y)


def escribir_properties(carpeta, y_train, y_test):
    """Mismo formato que f1_properties.txt, para que quede documentado el mapeo de clases."""
    ruta = os.path.join(carpeta, "jaffe_properties.txt")
    with open(ruta, "w") as f:
        f.write(f"Number of Classes {N_CLASSES}\n")
        for codigo, label in CODIGO_A_LABEL.items():
            f.write(f"{NOMBRE[codigo]} {label}\n")
        f.write(f"Instances for training {len(y_train)}\n")
        f.write(f"Instances for testing {len(y_test)}\n")
        f.write(f"Image Size {IMAGE_SIZE[0]}  {IMAGE_SIZE[1]}\n")
    print(f"Escrito {ruta}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default=os.path.join(ROOT, "data", "jaffe"),
                     help="Carpeta con los .tiff crudos de JAFFE")
    ap.add_argument("--seed", type=int, default=1,
                     help="Semilla del split train/test. Se fija UNA vez al crear los .npy, "
                          "no tiene relación con las semillas de las 30 corridas de run.py")
    ap.add_argument("--train-size", type=float, default=140 / TOTAL_JAFFE,
                     help="Fracción para el set de entrenamiento. Por defecto 140/213, "
                          "la misma proporción de Bi et al. 2019 (Table III)")
    args = ap.parse_args()

    X, y = cargar_imagenes(args.raw_dir)
    if len(y) != TOTAL_JAFFE:
        print(f"Aviso: encontré {len(y)} imágenes; el JAFFE completo tiene {TOTAL_JAFFE}. "
              f"Sigo con las que hay, revisa si falta algo en {args.raw_dir} si te importa "
              f"calzar exacto con el paper.")

    print("Imágenes por clase (0=NE 1=HA 2=SA 3=SU 4=AN 5=DI 6=FE):",
          dict(sorted(Counter(int(v) for v in y).items())))

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, train_size=args.train_size, stratify=y, random_state=args.seed,
    )

    datasets.prepare_dataset("JAFFE", X_train, y_train, split="train")
    datasets.prepare_dataset("JAFFE", X_test, y_test, split="test")
    escribir_properties(datasets.path_of("JAFFE"), y_train, y_test)

    print(f"train={X_train.shape} test={X_test.shape}")
    print("Verifica con:\n"
          "  python -c \"import sys; sys.path.insert(0, 'src'); import datasets; "
          "print(datasets.load('JAFFE')[0].shape, datasets.available())\"")


if __name__ == "__main__":
    main()
