"""
Generador de visualizaciones de resumen y análisis inter-años
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics.pairwise import cosine_similarity
from config import N_CLUSTERS


class ReportGenerator:
    """Genera reportes y visualizaciones de resumen"""
    
    @staticmethod
    def generar_graficos_resumen_anual(datos_resumen_anual, top_n, carpeta_salida):
        """Genera gráficos de resumen anual de temas"""
        if not datos_resumen_anual:
            print("\n⚠️ No hay datos para gráficos de resumen anual")
            return
        
        df_resumen = pd.DataFrame(datos_resumen_anual)
        
        # Gráfico de barras
        plt.figure(figsize=(12, 6))
        sns.barplot(data=df_resumen, x="Año", y="Frecuencia_total", hue="Tema", palette="tab10")
        plt.title(f"Frecuencia total de temas por año (Top {top_n} palabras por cluster)")
        plt.ylabel("Frecuencia Total")
        plt.xticks(rotation=45)
        plt.legend(title="Tema", bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.tight_layout()
        
        ruta_barras = f"{carpeta_salida}/grafico_barras_temas_Top-{top_n}.png"
        plt.savefig(ruta_barras)
        plt.close()
        
        # Mapa de calor
        pivot_heatmap = df_resumen.pivot_table(
            index="Tema", 
            columns="Año", 
            values="Frecuencia_total", 
            aggfunc='sum'
        ).fillna(0)
        
        plt.figure(figsize=(12, 8))
        sns.heatmap(pivot_heatmap, annot=True, fmt=".1f", cmap="YlGnBu")
        plt.title(f"Mapa de calor de frecuencia total por tema y año (Top {top_n} palabras por cluster)")
        plt.tight_layout()
        
        ruta_heatmap = f"{carpeta_salida}/mapa_calor_temas_C-{N_CLUSTERS}_Top-{top_n}.png"
        plt.savefig(ruta_heatmap)
        plt.close()
        
        print("\n✅ Gráficos de resumen anual guardados:")
        print(f"  - Gráfico de barras: {ruta_barras}")
        print(f"  - Mapa de calor: {ruta_heatmap}")
    
    @staticmethod
    def generar_mapa_similitud_años(documentos_analizados, top_n, carpeta_salida):
        """Genera mapa de calor de similitud entre años"""
        if len(documentos_analizados) <= 1:
            print("\n⚠️ No hay suficientes años para análisis de similitud")
            return
        
        print("\n--- ANÁLISIS DE SIMILITUD ENTRE AÑOS ---")
        
        años_disponibles = sorted([int(año) for año in documentos_analizados.keys()])
        nombres_años = [str(año) for año in años_disponibles]
        
        # Calcular vectores promedio por año
        vectores_años = []
        años_validos = []
        
        for año_nombre in nombres_años:
            vector = ReportGenerator._vector_promedio_documento(
                documentos_analizados[año_nombre], 
                top_n
            )
            if vector is not None:
                vectores_años.append(vector)
                años_validos.append(año_nombre)
        
        if len(vectores_años) <= 1:
            print("\n⚠️ No hay suficientes años con datos válidos para similitud")
            return
        
        # Calcular similitud coseno
        matriz_similitud = cosine_similarity(vectores_años)
        df_similitud = pd.DataFrame(matriz_similitud, index=años_validos, columns=años_validos)
        
        # Crear mapa de calor
        plt.figure(figsize=(10, 8))
        sns.heatmap(df_similitud, annot=True, cmap="viridis", fmt=".2f", linewidths=.5)
        plt.title(f"Similitud Coseno entre Años (Top {top_n} palabras)", fontsize=14)
        plt.xlabel("Año")
        plt.ylabel("Año")
        plt.xticks(rotation=45, ha="right")
        plt.yticks(rotation=0)
        plt.tight_layout()
        
        ruta_salida = os.path.join(
            carpeta_salida, 
            f"mapa_calor_similitud_años_C-{N_CLUSTERS}_Top-{top_n}.png"
        )
        plt.savefig(ruta_salida)
        plt.close()
        
        print(f"\n✅ Mapa de similitud guardado en: {ruta_salida}")
    
    @staticmethod
    def _vector_promedio_documento(info_documento, top_n):
        """Calcula el vector promedio de todos los clusters de un documento"""
        if top_n in info_documento["clusters_top_n"]:
            df_clusters = pd.DataFrame(info_documento["clusters_top_n"][top_n])
            vectores_promedio = []
            
            for _, cluster in df_clusters.groupby("Cluster"):
                vectores = [
                    np.array(item["Vector_FastText"]) 
                    for item in cluster.to_dict(orient="records")
                ]
                if vectores:
                    vectores_promedio.append(np.mean(vectores, axis=0))
            
            if vectores_promedio:
                return np.mean(vectores_promedio, axis=0)
        
        return None
