"""
Generador de dendrogramas
"""
import os
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import dendrogram


class DendrogramGenerator:
    """Genera y guarda dendrogramas"""
    
    @staticmethod
    def generar_dendrograma(Z, palabras, año, top_n, carpeta_salida):
        """Genera y guarda un dendrograma"""
        plt.figure(figsize=(12, 6))
        dendrogram(Z, labels=palabras, leaf_rotation=90)
        plt.title(f"Dendrograma de palabras frecuentes - Año {año} - Top {top_n}")
        plt.tight_layout()
        
        ruta_salida = os.path.join(carpeta_salida, "dendrograma.pdf")
        plt.savefig(ruta_salida, format="pdf", bbox_inches="tight")
        plt.close()
        
        print(f"\t✅ Dendrograma guardado en: {ruta_salida}")
