import pickle
import matplotlib.pyplot as plt
import networkx as nx
import gp_tree

# Unpickler personalizado para manejar constantes efímeras (ej: kernelSize)
class COGPUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module == "gp_tree" and not hasattr(gp_tree, name):
            cls = type(name, (gp_tree.Ephemeral,), {'func': lambda: None, 'ret': object})
            setattr(gp_tree, name, cls)
        return super().find_class(module, name)

# 1. Cargar el archivo pickle
with open("3f1best_pop.pickle", "rb") as f:
    datos_pickle = COGPUnpickler(f).load()

# 2. Seleccionar EL PRIMER INDIVIDUO de la lista
if isinstance(datos_pickle, (list, tuple)):
    individuo = datos_pickle[0]  # Se toma el mejor individuo de la población
else:
    individuo = datos_pickle

# Si el objeto está anidado dentro de otra estructura:
while not isinstance(individuo, gp_tree.PrimitiveTree) and hasattr(individuo, '__iter__') and len(individuo) > 0:
    if hasattr(individuo[0], 'arity'):
        break
    individuo = individuo[0]

print(f"Procesando individuo con {len(individuo)} nodos internos...")

# 3. Construir el grafo recorriendo cada Primitive/Terminal del árbol
G = nx.DiGraph()
labels = {}
colors = []
stack = []

for i, node in enumerate(individuo):
    node_name = getattr(node, 'name', str(node))
    arity = getattr(node, 'arity', 0)

    # Acortar etiquetas para no saturar el gráfico
    label_text = node_name if len(node_name) <= 12 else node_name[:9] + "..."
    labels[i] = label_text
    G.add_node(i)

    # Asignar color según tipo de nodo interno
    if i == 0:
        colors.append('#FF5722')  # Raíz (Naranja)
    elif arity > 0:
        colors.append('#2196F3')  # Funciones/Operadores (Azul)
    else:
        colors.append('#4CAF50')  # Terminales/Hojas (Verde)

    # Conectar con el nodo padre utilizando la aridad
    if stack:
        parent_id = stack[-1][0]
        G.add_edge(parent_id, i)
        stack[-1][1] -= 1
        if stack[-1][1] == 0:
            stack.pop()

    if arity > 0:
        stack.append([i, arity])

# 4. Disposición jerárquica
def hierarchy_pos(G, root=0, width=1., vert_gap=0.15, vert_loc=0, xcenter=0.5):
    def _hierarchy_pos(G, root, width=1., vert_gap=0.15, vert_loc=0, xcenter=0.5, pos=None):
        if pos is None: pos = {root: (xcenter, vert_loc)}
        else: pos[root] = (xcenter, vert_loc)
        children = list(G.neighbors(root))
        if len(children) != 0:
            dx = width / len(children)
            nextx = xcenter - width/2 - dx/2
            for child in children:
                nextx += dx
                pos = _hierarchy_pos(G, child, width=dx, vert_gap=vert_gap, 
                                     vert_loc=vert_loc-vert_gap, xcenter=nextx, pos=pos)
        return pos
    return _hierarchy_pos(G, root, width, vert_gap, vert_loc, xcenter)

pos = hierarchy_pos(G, root=0)

# 5. Renderizado de la figura
plt.figure(figsize=(18, 10))
nx.draw_networkx_nodes(G, pos, node_size=1600, node_color=colors, edgecolors="black", linewidths=1.2)
nx.draw_networkx_edges(G, pos, arrows=True, arrowsize=12, edge_color="#666666", width=1.2)
nx.draw_networkx_labels(G, pos, labels=labels, font_size=7, font_color="white", font_weight="bold")

plt.title("Estructura Jerárquica del Mejor Individuo (Desde .pickle)", fontsize=14, fontweight="bold")
plt.axis("off")
plt.tight_layout()
plt.savefig("arbol_individuo_correcto.png", dpi=300)
plt.show()

print("¡Árbol desplegado correctamente en 'arbol_individuo_correcto.png'!")