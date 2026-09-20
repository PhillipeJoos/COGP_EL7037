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
"""

import numpy as np
from scipy import ndimage
from skimage.feature import local_binary_pattern
from skimage.filters import gabor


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


def gabor_mag(image):
    """Magnitud de la respuesta Gabor (frecuencia 0.2, theta 0)."""
    real, imag = gabor(np.asarray(image, dtype=np.float64), frequency=0.2, theta=0)
    return _clean(np.hypot(real, imag))


def lbp_image(image):
    """Local Binary Pattern uniforme, P=8, R=1. Descriptor clásico de textura."""
    img = np.asarray(image, dtype=np.float64)
    return _clean(local_binary_pattern(img, P=8, R=1, method="uniform"))


def local_variance(image):
    """Varianza local en ventana 3x3: mide 'rugosidad' de la textura."""
    img = np.asarray(image, dtype=np.float64)
    mean = ndimage.uniform_filter(img, size=3)
    mean_sq = ndimage.uniform_filter(img * img, size=3)
    return _clean(np.maximum(mean_sq - mean * mean, 0.0))


def gradient_magnitude(image):
    """Magnitud del gradiente por diferencias gaussianas de primer orden."""
    img = np.asarray(image, dtype=np.float64)
    gx = ndimage.gaussian_filter1d(img, sigma=1, axis=0, order=1)
    gy = ndimage.gaussian_filter1d(img, sigma=1, axis=1, order=1)
    return _clean(np.hypot(gx, gy))
