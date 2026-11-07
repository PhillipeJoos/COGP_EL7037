"""
Registro de datasets.

Convención de archivos (la misma del repo original de COGP), dentro de
data/<NOMBRE>/:
    <prefijo>_train_data.npy   float/uint8, shape (N, H, W)
    <prefijo>_train_label.npy  int,         shape (N,)
    <prefijo>_test_data.npy
    <prefijo>_test_label.npy

Agregar un dataset nuevo = agregar una entrada acá + dejar los .npy en su
carpeta. Nada más. Si el dataset viene en imágenes sueltas, conviértelo una
sola vez con `prepare_dataset()` y guárdalo en .npy: así el costo de I/O no
se paga en cada una de las 30 corridas.
"""

import os
import numpy as np

DATA_ROOT = os.environ.get(
    "COGP_DATA_ROOT",
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data"),
)

DATASETS = {
    "FEI_1": {"prefix": "f1", "n_classes": 2, "image_size": (60, 40)},
    "FEI_2": {"prefix": "f2", "n_classes": 2, "image_size": (60, 40)},
    "JAFFE": {"prefix": "jaffe", "n_classes": 7, "image_size": (32, 32)},
    # JAFFE con split independiente del sujeto (scripts/prepare_jaffe.py --por-persona)
    # cv_groups: el fitness usa CV agrupada por persona (GroupKFold), para que
    # la evolución tampoco vea a la misma persona en entrenamiento y validación.
    "JAFFE_SI": {"prefix": "jaffe_si", "n_classes": 7, "image_size": (32, 32),
                 "cv_groups": True},
    "ORL": {"prefix": "orl", "n_classes": 40, "image_size": (50, 55)},
    "KTH": {"prefix": "kth", "n_classes": 10, "image_size": (50, 50)},
    "VGDB": {"prefix": "vgdb", "n_classes": 2, "image_size": (50, 50)},
}


def path_of(name):
    return os.path.join(DATA_ROOT, name)


def available():
    """Datasets declarados que además tienen los .npy en disco."""
    ok = []
    for name in DATASETS:
        try:
            _files(name)
            ok.append(name)
        except FileNotFoundError:
            pass
    return ok


def _files(name):
    if name not in DATASETS:
        raise KeyError(f"Dataset '{name}' no registrado. Registrados: {sorted(DATASETS)}")
    prefix = DATASETS[name]["prefix"]
    base = os.path.join(path_of(name), prefix)
    files = {
        "x_train": base + "_train_data.npy",
        "y_train": base + "_train_label.npy",
        "x_test": base + "_test_data.npy",
        "y_test": base + "_test_label.npy",
    }
    faltan = [f for f in files.values() if not os.path.exists(f)]
    if faltan:
        raise FileNotFoundError(
            f"Faltan archivos del dataset '{name}':\n  " + "\n  ".join(faltan)
        )
    return files


def load(name):
    files = _files(name)
    x_train = np.load(files["x_train"])
    y_train = np.load(files["y_train"])
    x_test = np.load(files["x_test"])
    y_test = np.load(files["y_test"])

    for arr, nombre in ((x_train, "x_train"), (x_test, "x_test")):
        if arr.ndim != 3:
            raise ValueError(
                f"{name}/{nombre} tiene shape {arr.shape}; se espera (N, H, W) en "
                f"escala de grises. Convierte a gris antes de guardar el .npy."
            )
    return x_train, y_train, x_test, y_test


def load_groups(name):
    """Grupo (persona) de cada imagen de train, o None si el dataset no usa CV
    agrupada. Lo genera scripts/prepare_jaffe.py junto a los .npy."""
    if not DATASETS[name].get("cv_groups"):
        return None
    ruta = os.path.join(path_of(name), DATASETS[name]["prefix"] + "_train_groups.npy")
    if not os.path.exists(ruta):
        raise FileNotFoundError(f"{name} usa CV agrupada y falta {ruta}")
    return np.load(ruta, allow_pickle=False)


def prepare_dataset(name, images, labels, split="train"):
    """Utilidad para convertir una vez desde imágenes a .npy."""
    carpeta = path_of(name)
    os.makedirs(carpeta, exist_ok=True)
    prefix = DATASETS[name]["prefix"]
    np.save(os.path.join(carpeta, f"{prefix}_{split}_data.npy"),
            np.asarray(images, dtype=np.float64))
    np.save(os.path.join(carpeta, f"{prefix}_{split}_label.npy"),
            np.asarray(labels))
