"""
Catálogo ÚNICO de primitivas y terminales de COGP.

Idea central: no existen functionSet_A.py, functionSet_B.py, ... duplicados.
Existe un solo catálogo, y cada estrategia es un FILTRO sobre este catálogo
(por nombre o por tag). Así, si mañana arreglas un bug en `mixconadd`, queda
arreglado para las cuatro estrategias.

Tags disponibles:
    root        -> capa de concatenación (Root1..Root4)
    pool        -> MaxP / ZMaxP
    conv        -> convolución con filtro evolucionado
    agg         -> Add / Sub ponderados
    rescale     -> Abs / Sqrt / ReLU
    edge        -> Sobel, Laplace, Prewitt, Diagonal (en cualquier capa)
    edge_in     -> los mismos 4 filtros, pero SOLO sobre la imagen de entrada
                   (tipo rawImage -> filterData). Estrategia B1.
    texture     -> LBP, DoG, Gabor (orientación y tamaño evolucionables),
                   varianza local (ventana evolucionable 5/7/9)
    texture_in  -> los mismos 4, pero SOLO sobre la imagen de entrada. Estrategia C1.
    edge_h      -> los 4 de borde sobre la imagen de entrada, con salida edgeImage.
    texture_h   -> los 4 de textura sobre un edgeImage, con salida filterData.
                   Juntos forman la jerarquía imagen -> bordes -> textura (H).
    core       -> mínimo indispensable para que el pset sea válido
"""

from dataclasses import dataclass
from typing import Callable, Tuple, FrozenSet, Any

import numpy as np

import functionSet as fs
import gp_tree
import functionSet_extra as fx
from strongGPDataType import (ndarray, kernelSize, histdata, filterData, poolingType,
                              rawImage, gaborTheta, texSize, edgeImage)


@dataclass(frozen=True)
class Prim:
    name: str
    func: Callable
    in_types: Tuple[Any, ...]
    out_type: Any
    tags: FrozenSet[str]


@dataclass(frozen=True)
class Eph:
    name: str
    gen: Callable
    ret_type: Any
    tags: FrozenSet[str]


def _P(name, func, in_types, out_type, *tags) -> Prim:
    return Prim(name, func, tuple(in_types), out_type, frozenset(tags))


def _unary_both(base_name, func, *tags):
    """Registra una operación imagen->imagen en los dos niveles del STGP.

    Convención de nombres heredada del código original de Bi et al.:
    sin sufijo = capa de convolución (filterData), con sufijo 'F' = capa
    flexible convolución/pooling (poolingType).
    """
    return [
        _P(base_name, func, [filterData], filterData, *tags),
        _P(base_name + "F", func, [poolingType], poolingType, *tags),
    ]


# --------------------------------------------------------------------------
# CATÁLOGO
# --------------------------------------------------------------------------
CATALOG = [
    # --- capa de concatenación (salida del árbol) -------------------------
    _P("Root1", fs.root_conVector2, [histdata, histdata], histdata, "root", "core"),
    _P("Root2", fs.root_conVector2, [poolingType, poolingType], histdata, "root", "core"),
    _P("Root3", fs.root_conVector3, [poolingType] * 3, histdata, "root", "core"),
    _P("Root4", fs.root_conVector4, [poolingType] * 4, histdata, "root", "core"),

    # --- pooling ----------------------------------------------------------
    # MaxP es el ÚNICO puente filterData -> poolingType: nunca lo quites.
    _P("MaxP", fs.maxP, [filterData, kernelSize, kernelSize], poolingType, "pool", "core"),
    _P("MaxPF", fs.maxP, [poolingType, kernelSize, kernelSize], poolingType, "pool"),
    _P("ZMaxPF", fs.ZeromaxP, [poolingType, kernelSize, kernelSize], poolingType, "pool"),

    # --- agregación ponderada --------------------------------------------
    _P("M_Add", fs.mixconadd, [filterData, float, filterData, float], filterData, "agg"),
    _P("M_Sub", fs.mixconsub, [filterData, float, filterData, float], filterData, "agg"),
    _P("Mix_AddF", fs.mixconadd, [poolingType, float, poolingType, float], poolingType, "agg"),
    _P("Mix_SubF", fs.mixconsub, [poolingType, float, poolingType, float], poolingType, "agg"),

    # --- convolución con filtro evolucionado ------------------------------
    _P("Conv", fs.conv_filters, [filterData, ndarray], filterData, "conv", "core"),
    _P("ConvF", fs.conv_filters, [poolingType, ndarray], poolingType, "conv"),

    # --- reescalado / activación ------------------------------------------
    *_unary_both("Abs", np.abs, "rescale"),
    *_unary_both("Sqrt", fs.sqrt, "rescale"),
    *_unary_both("Relu", fs.relu, "rescale"),

    # --- bordes (tu aporte actual) ----------------------------------------
    *_unary_both("SobelFilter", fs.sobel_filter, "edge"),
    *_unary_both("LaplaceFilter", fs.laplacian_filter, "edge"),
    *_unary_both("PrewittFilter", fs.prewitt_filter, "edge"),
    *_unary_both("DiagonalFilter", fs.diagonal_filter, "edge"),

    # --- bordes restringidos a la primera capa (Estrategia B1) -------------
    # Entrada rawImage: el único nodo que produce ese tipo es el argumento
    # 'raw' (la imagen original), así que estos filtros NO pueden aplicarse
    # sobre la salida de un Conv, un MaxP, etc. Su salida es filterData, de
    # modo que después sí pueden seguir Conv, Abs, MaxP... como cualquier
    # imagen.
    _P("SobelIn", fs.sobel_filter, [rawImage], filterData, "edge_in"),
    _P("LaplaceIn", fs.laplacian_filter, [rawImage], filterData, "edge_in"),
    _P("PrewittIn", fs.prewitt_filter, [rawImage], filterData, "edge_in"),
    _P("DiagonalIn", fs.diagonal_filter, [rawImage], filterData, "edge_in"),

    # --- textura (Estrategia C) -------------------------------------------
    # 4 operadores x 2 niveles = 8 primitivas, igual que 'edge' en B.
    # Gabor recibe además su orientación (efímero 'theta') y el lado de su
    # kernel (efímero 'winSize'); LocalVar, el lado de su ventana.
    *_unary_both("LBP", fx.lbp_image, "texture"),
    *_unary_both("DoG", fx.dog_abs, "texture"),
    _P("LocalVar", fx.local_variance, [filterData, texSize], filterData, "texture"),
    _P("LocalVarF", fx.local_variance, [poolingType, texSize], poolingType, "texture"),
    _P("Gabor", fx.gabor_mag, [filterData, gaborTheta, texSize], filterData, "texture"),
    _P("GaborF", fx.gabor_mag, [poolingType, gaborTheta, texSize], poolingType, "texture"),

    # --- textura restringida a la primera capa (Estrategia C1) -------------
    # Mismo mecanismo que 'edge_in': entrada rawImage.
    _P("LBPIn", fx.lbp_image, [rawImage], filterData, "texture_in"),
    _P("DoGIn", fx.dog_abs, [rawImage], filterData, "texture_in"),
    _P("LocalVarIn", fx.local_variance, [rawImage, texSize], filterData, "texture_in"),
    _P("GaborIn", fx.gabor_mag, [rawImage, gaborTheta, texSize], filterData, "texture_in"),

    # --- jerarquía bordes -> textura (Estrategia H) --------------------------
    # Feedback del Avance 2 ("niveles jerárquicos"). Los bordes solo pueden
    # aplicarse a la imagen de entrada y su salida (edgeImage) solo la puede
    # consumir un operador de textura; la salida de la textura entra al resto
    # del árbol. El nivel es opcional: una rama puede partir de Image0 como en A.
    _P("SobelH", fs.sobel_filter, [rawImage], edgeImage, "edge_h"),
    _P("LaplaceH", fs.laplacian_filter, [rawImage], edgeImage, "edge_h"),
    _P("PrewittH", fs.prewitt_filter, [rawImage], edgeImage, "edge_h"),
    _P("DiagonalH", fs.diagonal_filter, [rawImage], edgeImage, "edge_h"),
    _P("LBPH", fx.lbp_image, [edgeImage], filterData, "texture_h"),
    _P("DoGH", fx.dog_abs, [edgeImage], filterData, "texture_h"),
    _P("LocalVarH", fx.local_variance, [edgeImage, texSize], filterData, "texture_h"),
    _P("GaborH", fx.gabor_mag, [edgeImage, gaborTheta, texSize], filterData, "texture_h"),
]

EPHEMERALS = [
    Eph("randomD", lambda: round(np.random.random(), 3), float, frozenset({"core"})),
    Eph("filters3", lambda: list(fs.random_filters(3)), ndarray, frozenset({"conv"})),
    Eph("filters5", lambda: list(fs.random_filters(5)), ndarray, frozenset({"conv"})),
    Eph("filters7", lambda: list(fs.random_filters(7)), ndarray, frozenset({"conv"})),
    Eph("kernelSize", lambda: int(np.random.choice([2, 4])), kernelSize, frozenset({"core"})),
    Eph("theta", lambda: int(np.random.choice(fx.GABOR_THETAS)), gaborTheta, frozenset({"texture"})),
    Eph("winSize", lambda: int(np.random.choice(fx.TEX_SIZES)), texSize, frozenset({"texture"})),
]

BY_NAME = {p.name: p for p in CATALOG}


# Generador de filtros corregido (rango -5..5), para conv_weights = "v2". Mismos
# nombres que los originales para que los .pickle se lean igual en analysis/.
EPHEMERALS_CONV_V2 = {
    f"filters{k}": Eph(f"filters{k}", (lambda k=k: fs.random_filters_v2(k)), ndarray,
                       frozenset({"conv"}))
    for k in (3, 5, 7)
}


def ephemerals_for(prims, conv_weights=None):
    """Efímeros a registrar en el pset de una estrategia.

    Los de siempre (float, filtros, kernelSize) entran en todas, como en el
    código original. 'theta' y 'winSize' entran SOLO si alguna primitiva
    seleccionada pide su tipo: así los psets de A, B, B1 y D quedan idénticos a los de las
    corridas ya hechas. Con conv_weights = "v2" los filtros usan el generador
    corregido."""
    usados = {t for p in prims for t in p.in_types}
    ephs = [e for e in EPHEMERALS if "texture" not in e.tags or e.ret_type in usados]
    if conv_weights == "v2":
        ephs = [EPHEMERALS_CONV_V2.get(e.name, e) for e in ephs]
    elif conv_weights is not None:
        raise ValueError(f"conv_weights desconocido: {conv_weights!r}")
    return ephs


def mut_ephemeral_v2(individual, n_max=3, paso=1, lo=-5, hi=5):
    """Mutación de efímeros para conv_weights = "v2".

    OJO: en A-D, toolbox.mutate_eph = gp.mutEphemeral NO hace nada. DEAP solo
    reconoce efímeros creados con su metaclase, y gp_tree (copiado del repo
    original) los crea con type(); se verificó que no cambia ningún árbol.

    Esta versión sí muta, pero SOLO los filtros: a cada filtro le perturba de 1
    a n_max pesos al azar en +-paso, dentro de [lo, hi] (si el paso se saldría
    del rango, va en la dirección contraria). Los efímeros escalares (n1/n2,
    kernel, theta, winSize) quedan igual, como en A-D, para que Aw/Dw difieran
    de A/D solo en los pesos de la convolución. No cambia la estructura."""
    for i, node in enumerate(individual):
        if not (isinstance(node, gp_tree.Ephemeral) and node.ret is ndarray
                and isinstance(node.value, list)):
            continue
        pesos = list(node.value)
        for j in np.random.choice(len(pesos), size=np.random.randint(1, n_max + 1),
                                  replace=False):
            d = paso if np.random.random() < 0.5 else -paso
            if not lo <= pesos[j] + d <= hi:
                d = -d
            pesos[j] = int(pesos[j] + d)
        nuevo = type(node)()
        nuevo.value, nuevo.name = pesos, str(pesos)
        individual[i] = nuevo
    return individual,


def uses_raw_input(prims):
    """True si alguna primitiva pide la imagen cruda (tipo rawImage). En ese
    caso el pset necesita un segundo argumento 'raw' (ver experiment.py)."""
    return any(rawImage in p.in_types for p in prims)


def family_of(name):
    """Familia de un operador según sus tags ('edge_in' cuenta como 'edge')."""
    p = BY_NAME.get(name)
    if p is None:
        return None
    for fam in ("root", "pool", "conv", "agg", "rescale", "edge", "texture"):
        if fam in p.tags:
            return fam
    if "edge_in" in p.tags or "edge_h" in p.tags:
        return "edge"
    if "texture_in" in p.tags or "texture_h" in p.tags:
        return "texture"
    return None
EPH_BY_NAME = {e.name: e for e in EPHEMERALS}


def select(include_tags=None, exclude_tags=None, include=None, exclude=None):
    """Devuelve la lista de primitivas que cumple el filtro de una estrategia.

    include/exclude por nombre tienen prioridad sobre los tags.
    """
    include_tags = set(include_tags or [])
    exclude_tags = set(exclude_tags or [])
    include = set(include or [])
    exclude = set(exclude or [])

    chosen = []
    for p in CATALOG:
        keep = bool(p.tags & include_tags) if include_tags else True
        if p.tags & exclude_tags:
            keep = False
        if p.name in include:
            keep = True
        if p.name in exclude:
            keep = False
        if keep:
            chosen.append(p)
    return chosen


def validate(prims, ephemerals):
    """Verifica que el pset sea CERRADO antes de gastar horas de CPU.

    DEAP explota (o peor: genera árboles degenerados) si un tipo requerido no
    es producible por ninguna primitiva/terminal. Esto pasa fácil al recortar
    el conjunto para la Estrategia D.
    """
    producible = {filterData}                       # ARG0 = imagen de entrada
    if uses_raw_input(prims):
        producible.add(rawImage)                    # ARG1 = imagen cruda (B1)
    producible |= {e.ret_type for e in ephemerals}

    changed = True
    while changed:
        changed = False
        for p in prims:
            if p.out_type not in producible and all(t in producible for t in p.in_types):
                producible.add(p.out_type)
                changed = True

    problems = []
    if histdata not in producible:
        problems.append(
            "No hay camino de filterData a histdata: el árbol no puede producir "
            "un vector de características. Revisa que queden MaxP y algún Root."
        )
    for p in prims:
        faltan = [t for t in p.in_types if t not in producible]
        if faltan:
            problems.append(
                f"La primitiva {p.name} necesita {[getattr(t, '__name__', t) for t in faltan]} "
                f"y nada lo produce."
            )
    return problems
