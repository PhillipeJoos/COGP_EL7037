"""
Operadores adicionales orientados a TEXTURA (Estrategia C).

Los de borde (Sobel, Laplace, Prewitt, Diagonal) ya están en functionSet.py,
así que este módulo no los repite.

Regla de oro para cualquier operador nuevo:
  - entrada: array 2D  ->  salida: array 2D del mismo tipo (float64)
  - nunca devolver NaN/Inf (el LinearSVC revienta y el fitness cae a 0
    silenciosamente por el `except` de evalTrain)
  - sin parámetros libres, o con parámetros fijos: si quieres que el
    parámetro evolucione, súbelo a terminal efímero en primitives.py

La Estrategia C usa cuatro: LBP, DoG, Gabor (orientación y tamaño
evolucionables) y LocalVar (ventana evolucionable, 5/7/9). gaussian1/gaussian2/median3/gradient_magnitude quedaron FUERA
del catálogo: medidos sobre JAFFE y FEI_1, los tres primeros son casi la
identidad (correlación 0.86-0.97 con la entrada) y el último es Sobel con
otro nombre (0.95). Se conservan acá solo como referencia.
"""

import warnings
from functools import lru_cache

import numpy as np
from scipy import ndimage
from skimage.feature import local_binary_pattern


def _clean(x):
    x = np.asarray(x, dtype=np.float64)
    return np.nan_to_num(x, nan=0.0, posinf=1.0, neginf=-1.0)


def gaussian1(image):
    """Suavizado gaussiano sigma=1."""
    return _clean(ndimage.gaussian_filter(np.asarray(image, dtype=np.float64), sigma=1))


def gaussian2(image):
    """Suavizado gaussiano sigma=2."""
    return _clean(ndimage.gaussian_filter(np.asarray(image, dtype=np.float64), sigma=2))


def median3(image):
    """Filtro de mediana 3x3 (quita ruido sal y pimienta, preserva bordes)."""
    return _clean(ndimage.median_filter(np.asarray(image, dtype=np.float64), size=3))


GABOR_THETAS = (0, 45, 90, 135)   # grados; valores del terminal efímero 'theta'


TEX_SIZES = (5, 7, 9)             # lado del kernel/ventana; terminal efímero 'winSize'


@lru_cache(maxsize=None)
def _gabor_kernel(theta_deg, size):
    """Kernel Gabor complejo en una grilla FIJA de size x size, cacheado.

    La longitud de onda y el sigma escalan con el tamaño (9 -> 4 px y 2 px),
    así que todas las orientaciones de un mismo tamaño tienen el mismo
    soporte. Con `skimage.filters.gabor_kernel` el soporte dependía de la
    orientación (9x9 a 0/90 grados, 7x7 en diagonal) y con sus valores por
    defecto el kernel era de 19x19 (~3 ms por imagen de 32x32). No se ofrece
    3x3: ahí no cabe un ciclo y el filtro degenera en un detector de bordes
    (correlación 0.6-0.85 con Sobel)."""
    lam, sigma = size / 2.25, size / 4.5
    r = (size - 1) / 2
    y, x = np.mgrid[-r:r + 1, -r:r + 1]
    t = np.deg2rad(theta_deg)
    xr = x * np.cos(t) + y * np.sin(t)
    env = np.exp(-(x ** 2 + y ** 2) / (2 * sigma ** 2))
    k_re = env * np.cos(2 * np.pi * xr / lam)
    k_im = env * np.sin(2 * np.pi * xr / lam)
    return k_re - k_re.mean(), k_im      # parte real sin componente continua


def gabor_mag(image, theta=0, size=9):
    """Magnitud de la respuesta Gabor con orientación `theta` (grados) y
    kernel de `size` x `size`."""
    img = np.asarray(image, dtype=np.float64)
    k_re, k_im = _gabor_kernel(int(theta), int(size))
    re = ndimage.convolve(img, k_re, mode="reflect")
    im = ndimage.convolve(img, k_im, mode="reflect")
    return _clean(np.hypot(re, im))


def lbp_image(image):
    """Local Binary Pattern uniforme, P=8, R=1. Descriptor clásico de textura."""
    img = np.asarray(image, dtype=np.float64)
    with warnings.catch_warnings():
        # skimage avisa en CADA llamada que la imagen es float; acá es siempre así.
        warnings.simplefilter("ignore", UserWarning)
        return _clean(local_binary_pattern(img, P=8, R=1, method="uniform"))


def dog_abs(image):
    """|Gauss(sigma=1) - Gauss(sigma=2)|: pasa-banda, responde a detalle de
    escala media (ni la imagen suavizada ni el borde fino)."""
    img = np.asarray(image, dtype=np.float64)
    return _clean(np.abs(ndimage.gaussian_filter(img, sigma=1) - ndimage.gaussian_filter(img, sigma=2)))


def local_variance(image, size=7):
    """Varianza local en ventana size x size: mide 'rugosidad' de la textura.

    Con ventana 3x3 la salida tenía correlación 0.94 con Sobel (era un
    detector de bordes), por eso el tamaño parte en 5 (0.82) y llega a 9."""
    img = np.asarray(image, dtype=np.float64)
    size = int(size)
    mean = ndimage.uniform_filter(img, size=size)
    mean_sq = ndimage.uniform_filter(img * img, size=size)
    return _clean(np.maximum(mean_sq - mean * mean, 0.0))


def gradient_magnitude(image):
    """Magnitud del gradiente por diferencias gaussianas de primer orden."""
    img = np.asarray(image, dtype=np.float64)
    gx = ndimage.gaussian_filter1d(img, sigma=1, axis=0, order=1)
    gy = ndimage.gaussian_filter1d(img, sigma=1, axis=1, order=1)
    return _clean(np.hypot(gx, gy))
