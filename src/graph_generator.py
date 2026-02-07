"""
Generador de grafos de co-ocurrencia
"""
import os
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import seaborn as sns
import networkx as nx
from pyvis.network import Network
from collections import Counter, defaultdict
from config import (
    VENTANA_COOCURRENCIA, 
    MAX_EDGES_PER_NODE, 
    MIN_WEIGHT_ADAPTADO,
    RUTA_OPCIONES_PYVIS
)


class GraphGenerator:
    """Genera grafos de co-ocurrencia estáticos e interactivos"""
    
    def __init__(self):
        self.ventana = VENTANA_COOCURRENCIA
        self.max_edges = MAX_EDGES_PER_NODE
        self.min_weight = MIN_WEIGHT_ADAPTADO
    
    def preparar_grafo_coocurrencia(self, tokens, palabras_top):
        """Prepara el grafo de co-ocurrencia filtrado"""
        palabras_top_set = set(palabras_top)
        coocurrencias = Counter()
        
        # Calcular co-ocurrencias
        for i, palabra in enumerate(tokens):
            if palabra in palabras_top_set:
                for j in range(max(0, i - self.ventana), min(len(tokens), i + self.ventana + 1)):
                    if i != j and tokens[j] in palabras_top_set:
                        par = tuple(sorted((palabra, tokens[j])))
                        coocurrencias[par] += 1
        
        # Filtrar por peso mínimo
        coocurrencias_filtradas = {
            par: peso for par, peso in coocurrencias.items() if peso >= self.min_weight
        }
        
        # Limitar conexiones por nodo
        conexiones_por_nodo = defaultdict(list)
        for (a, b), peso in sorted(coocurrencias_filtradas.items(), key=lambda x: -x[1]):
            conexiones_por_nodo[a].append((b, peso))
            conexiones_por_nodo[b].append((a, peso))
        
        # Crear grafo
        grafo = nx.Graph()
        for nodo in conexiones_por_nodo:
            conexiones = conexiones_por_nodo[nodo][:self.max_edges]
            for vecino, peso in conexiones:
                grafo.add_edge(nodo, vecino, weight=peso)
        
        return grafo
    
    def generar_grafo_estatico(self, grafo, df_clusters, año, top_n, carpeta_salida):
        """Genera y guarda grafo estático con matplotlib"""
        if len(grafo.nodes) == 0:
            print(f"\t⚠️ Grafo vacío para Año {año} - Top {top_n}")
            return
        
        # Preparar datos
        grados = dict(grafo.degree())
        tamaños_nodos = [grados.get(n, 1) * 500 for n in grafo.nodes()]
        etiquetas = {n: n for n in grafo.nodes() if grados.get(n, 0) >= 1}
        
        # Mapeo de clusters a colores
        cluster_map = pd.Series(df_clusters.Cluster.values, index=df_clusters.Palabra).to_dict()
        unique_clusters = df_clusters['Cluster'].unique()
        palette = sns.color_palette("Set3", n_colors=len(unique_clusters))
        color_map_dict = {cluster_id: mcolors.to_hex(palette[i]) for i, cluster_id in enumerate(unique_clusters)}
        node_colors = [color_map_dict.get(cluster_map.get(nodo, -1), '#808080') for nodo in grafo.nodes()]
        
        # Crear visualización
        plt.figure(figsize=(12, 12))
        pos = nx.spring_layout(grafo, seed=42)
        
        nx.draw_networkx_nodes(grafo, pos, node_size=tamaños_nodos, node_color=node_colors, alpha=0.9)
        nx.draw_networkx_edges(grafo, pos, alpha=0.3)
        nx.draw_networkx_labels(grafo, pos, labels=etiquetas, font_size=8, font_color='black')
        
        labels_peso = nx.get_edge_attributes(grafo, 'weight')
        nx.draw_networkx_edge_labels(grafo, pos, edge_labels=labels_peso, font_size=6)
        
        plt.title(f"Grafo Co-ocurrencia - Año {año} - Top {top_n}", fontsize=14)
        plt.axis("off")
        plt.tight_layout()
        
        ruta_salida = os.path.join(carpeta_salida, f"grafo_coocurrencia_{top_n}.png")
        plt.savefig(ruta_salida)
        plt.close()
        
        print(f"\t✅ Grafo estático guardado en: {ruta_salida}")
    
    def generar_grafo_interactivo(self, grafo, df_clusters, temas_cluster, frecuencias_ngramas, 
                                    año, top_n, carpeta_salida):
        """Genera y guarda grafo interactivo con Pyvis"""
        if len(grafo.nodes) == 0:
            print(f"\t⚠️ Grafo interactivo vacío para Año {año} - Top {top_n}")
            return
        
        # Crear red Pyvis
        net = Network(
            notebook=True,
            height="750px",
            width="100%",
            cdn_resources='remote',
            directed=False,
            bgcolor="#222222",
            font_color="white",
            select_menu=True,
            filter_menu=False,
        )
        
        # Cargar opciones de configuración
        pyvis_options_str = self._cargar_opciones_pyvis()
        net.set_options(pyvis_options_str)
        
        # Mapeo de clusters
        cluster_map = pd.Series(df_clusters.Cluster.values, index=df_clusters.Palabra).to_dict()
        unique_clusters = df_clusters['Cluster'].unique()
        palette = sns.color_palette("Set3", n_colors=len(unique_clusters))
        color_map_dict = {cluster_id: mcolors.to_hex(palette[i]) for i, cluster_id in enumerate(unique_clusters)}
        
        # Añadir nodos
        for node in grafo.nodes():
            size = 20
            color = color_map_dict.get(cluster_map.get(node, -1), '#808080')
            title = f"Frecuencia: {frecuencias_ngramas.get(node, 0)}<br>Cluster: {cluster_map.get(node, 'N/A')}<br>Tema: {temas_cluster.get(cluster_map.get(node, -1), 'N/A')}"
            net.add_node(node, label=node, size=size, color=color, title=title)
        
        # Añadir aristas
        for u, v, data in grafo.edges(data=True):
            weight = data['weight']
            net.add_edge(u, v, value=weight, title=f"Peso: {weight}")
        
        # Guardar HTML
        ruta_salida = os.path.join(carpeta_salida, f"grafo_coocurrencia_interactivo_{top_n}.html")
        net.save_graph(ruta_salida)
        
        print(f"\t✅ Grafo interactivo guardado en: {ruta_salida}")
    
    def _cargar_opciones_pyvis(self):
        """Carga opciones de configuración de Pyvis"""
        try:
            with open(str(RUTA_OPCIONES_PYVIS), "r", encoding="utf-8") as f:
                return f.read()
        except FileNotFoundError:
            print(f"⚠️ Archivo de opciones Pyvis no encontrado en {RUTA_OPCIONES_PYVIS}")
            return "{}"
        except Exception as e:
            print(f"⚠️ Error al cargar opciones Pyvis: {e}")
            return "{}"
