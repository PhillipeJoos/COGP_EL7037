from numpy import ndarray

class kernelSize:
    def __init__(int):
        pass
    
class poolingType:
    def __init__(ndarray):
        pass
    
class ndarray:
    def __init__(ndarray):
        pass

class histdata:
    def __init__(float):
        pass
    
class filterData:
    def __init__(ndarray):
        pass

class gaborTheta:
    """Orientación (grados) del filtro Gabor. Solo la produce el terminal
    efímero 'theta'."""
    def __init__(int):
        pass

class texSize:
    """Lado (5, 7 o 9) del kernel de Gabor o de la ventana de LocalVar. Solo
    lo produce el terminal efímero 'winSize'."""
    def __init__(int):
        pass

class edgeImage:
    """Mapa de bordes de la imagen de entrada (Estrategia H). Lo producen solo
    los operadores de borde *H a partir de rawImage, y solo lo consumen los
    operadores de textura *H: fuerza el orden imagen -> bordes -> textura."""
    def __init__(ndarray):
        pass

class rawImage:
    """Imagen de entrada SIN procesar. Solo la produce el argumento 'raw'
    del árbol, así que cualquier primitiva que pida rawImage queda
    obligada a estar en la primera capa (pegada a la imagen)."""
    def __init__(ndarray):
        pass
