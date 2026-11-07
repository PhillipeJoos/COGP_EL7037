"""
Definición declarativa de las estrategias del proyecto.

Una estrategia NO es un archivo de código: es un diccionario que dice qué
subconjunto del catálogo de primitivas se registra en el pset. Agregar una
Estrategia E = agregar 4 líneas acá, no copiar un functionSet.

Notas de diseño:
  - 'core' entra siempre (Root*, MaxP, Conv, y los efímeros float/kernelSize).
    Sin eso el pset deja de ser cerrado y DEAP no puede generar árboles.
  - B y C mantienen Conv: si sacas la convolución aprendida, ya no estás
    comparando "qué operadores emergen" sino otro algoritmo. Si quieres
    justamente medir eso, hazlo como estrategia aparte (B_noconv) y decláralo.
  - D restringe a propósito: es la ablación que responde "¿cuánto se pierde
    al reducir la capacidad representacional?".
"""

STRATEGIES = {
    "A": {
        "label": "Completa (COGP original)",
        "exclude_tags": ["edge", "edge_in", "texture", "texture_in", "edge_h", "texture_h"],
        "description": "Conjunto de funciones del paper de Bi et al. (2019). Baseline del método de referencia.",
    },
    "B": {
        "label": "Orientada a bordes",
        "exclude_tags": ["edge_in", "texture", "texture_in", "edge_h", "texture_h"],
        "description": "Conjunto completo + operadores de borde (Sobel, Laplace, Prewitt, Diagonal).",
    },
    "B1": {
        "label": "Bordes en primera capa",
        "exclude_tags": ["edge", "texture", "texture_in", "edge_h", "texture_h"],
        "description": "Igual que B, pero los 4 filtros de borde solo pueden aplicarse "
                       "directamente sobre la imagen de entrada (STGP: rawImage -> filterData).",
    },
    "C": {
        "label": "Orientada a textura",
        "exclude_tags": ["edge", "edge_in", "texture_in", "edge_h", "texture_h"],
        "description": "Conjunto completo + operadores de textura (LBP, DoG, Gabor con "
                       "orientación y tamaño evolucionables, varianza local con ventana "
                       "evolucionable) en cualquier capa.",
    },
    "C1": {
        "label": "Textura en primera capa",
        "exclude_tags": ["edge", "edge_in", "texture", "edge_h", "texture_h"],
        "description": "Igual que C, pero los 4 operadores de textura solo pueden aplicarse "
                       "directamente sobre la imagen de entrada (STGP: rawImage -> filterData).",
    },
    "D": {
        "label": "Restringida",
        "include_tags": ["core"],
        "exclude": ["Root1"],
        "description": "Solo Root2-4, MaxP y Conv: sin agregación, sin reescalado, sin ZMaxP.",
    },
    "E": {
        "label": "Bordes y textura",
        "exclude_tags": ["edge_in", "texture_in", "edge_h", "texture_h"],
        "description": "Conjunto completo + los 4 de borde + los 4 de textura, en cualquier "
                       "capa (35 primitivas): qué familia se adopta cuando compiten.",
    },
    "H": {
        "label": "Jerarquía bordes -> textura",
        "exclude_tags": ["edge", "edge_in", "texture", "texture_in"],
        "description": "Conjunto completo + nivel jerárquico opcional: bordes sobre la imagen "
                       "de entrada y textura sobre ese mapa de bordes (rawImage -> edgeImage "
                       "-> filterData). 27 primitivas, igual que B y C.",
    },
    # Variantes con la generación de pesos de la convolución corregida
    # (feedback del Avance 3): rango -5..5 y mutación que ajusta pesos en vez
    # de re-sortear el filtro. Mismas primitivas que A y D.
    "Aw": {
        "label": "Completa, pesos de convolución v2",
        "exclude_tags": ["edge", "edge_in", "texture", "texture_in", "edge_h", "texture_h"],
        "conv_weights": "v2",
        "description": "A con filtros en {-5..5} y mutación de ajuste fino de pesos.",
    },
    "Dw": {
        "label": "Restringida, pesos de convolución v2",
        "include_tags": ["core"],
        "exclude": ["Root1"],
        "conv_weights": "v2",
        "description": "D con filtros en {-5..5} y mutación de ajuste fino de pesos.",
    },
    # Variantes 'puras' útiles si quieres separar el efecto "agregar operadores"
    # del efecto "sesgar el espacio de búsqueda". Opcionales.
    "B_only": {
        "label": "Solo bordes",
        "include_tags": ["core", "edge"],
        "description": "Núcleo + bordes, sin agregación ni reescalado genérico.",
    },
    "C_only": {
        "label": "Solo textura",
        "include_tags": ["core", "texture"],
        "description": "Núcleo + textura, sin agregación ni reescalado genérico.",
    },
}


# ---------------------------------------------------------------------------
# Variantes multiobjetivo (NSGA-II): mismo pset que la estrategia base, pero
# con dos objetivos: maximizar el accuracy de CV y minimizar el número de
# nodos del árbol. Se definen copiando la base para que el pset sea
# EXACTAMENTE el mismo y la única diferencia con A/B1/C1 sea el algoritmo.
# experiment.py mira la clave "multiobjective" para elegir el bucle.
# ---------------------------------------------------------------------------
MO_BASES = ["A", "B1", "C1"]
for _base in MO_BASES:
    _spec = dict(STRATEGIES[_base])
    _spec["label"] = STRATEGIES[_base]["label"] + " — multiobjetivo"
    _spec["description"] = (STRATEGIES[_base]["description"]
                            + " NSGA-II con objetivos (accuracy CV, nº de nodos).")
    _spec["multiobjective"] = True
    _spec["base"] = _base
    STRATEGIES[_base + "_mo"] = _spec

# Control del cambio de algoritmo: el MISMO bucle NSGA-II (torneo binario
# por rango/crowding + reemplazo mu+lambda) pero con un solo objetivo
# (accuracy). Con esto:
#   A_mo  vs A_nsga -> efecto del objetivo de tamaño (mismo algoritmo)
#   A_nsga vs A     -> efecto del cambio de algoritmo (mismo objetivo)
STRATEGIES["A_nsga"] = dict(
    STRATEGIES["A"],
    label=STRATEGIES["A"]["label"] + " — NSGA-II un objetivo (control)",
    description=STRATEGIES["A"]["description"]
    + " Bucle NSGA-II con un solo objetivo (accuracy CV): control de A_mo.",
    nsga_loop=True,
    base="A",
)


def get(name):
    if name not in STRATEGIES:
        raise KeyError(
            f"Estrategia '{name}' no definida. Disponibles: {sorted(STRATEGIES)}"
        )
    return STRATEGIES[name]
