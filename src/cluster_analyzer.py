"""
Análisis de clustering y temas
"""
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import AgglomerativeClustering
from scipy.cluster.hierarchy import linkage
from config import N_CLUSTERS


class ClusterAnalyzer:
    """Realiza análisis de clustering sobre palabras"""
    
    def __init__(self, modelo_fasttext):
        self.modelo_ft = modelo_fasttext
        self.n_clusters = N_CLUSTERS
    
    def analizar_tfidf(self, textos_limpios):
        """Analiza TF-IDF de los textos"""
        if not textos_limpios:
            return None, None, None
        
        vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=1)
        X_tfidf = vectorizer.fit_transform(textos_limpios)
        palabras_tfidf = vectorizer.get_feature_names_out()
        tfidf_valores = np.asarray(X_tfidf.sum(axis=0)).ravel()
        tfidf_dict = dict(zip(palabras_tfidf, tfidf_valores))
        
        return tfidf_dict, palabras_tfidf, X_tfidf
    
    def seleccionar_palabras_top(self, tfidf_dict, frecuencias_ngramas, top_n):
        """Selecciona las top N palabras por TF-IDF y frecuencia"""
        palabras_por_tfidf = sorted(tfidf_dict.items(), key=lambda item: item[1], reverse=True)
        
        palabras_top_filtradas = []
        frecuencias_top_filtradas = []
        conteo_palabras_validas = 0
        
        for palabra, _ in palabras_por_tfidf:
            freq = frecuencias_ngramas.get(palabra, 0)
            if freq > 0:
                palabras_top_filtradas.append(palabra)
                frecuencias_top_filtradas.append(freq)
                conteo_palabras_validas += 1
            if conteo_palabras_validas >= top_n:
                break
        
        return palabras_top_filtradas, frecuencias_top_filtradas
    
    def generar_vectores_fasttext(self, palabras):
        """Genera vectores FastText para las palabras"""
        return np.array([self.modelo_ft.get_word_vector(p) for p in palabras])
    
    def calcular_linkage(self, vectores):
        """Calcula el linkage para dendrograma"""
        return linkage(vectores, method="ward")
    
    def realizar_clustering(self, vectores):
        """Realiza clustering aglomerativo"""
        clustering = AgglomerativeClustering(n_clusters=self.n_clusters, linkage='ward')
        etiquetas = clustering.fit_predict(vectores)
        return etiquetas
    
    def crear_dataframe_clusters(self, palabras, frecuencias, etiquetas, vectores):
        """Crea DataFrame con información de clusters"""
        # Normalizar palabras para DataFrame (reemplazar espacios con guiones bajos)
        palabras_normalizadas = [p.replace(' ', '_') if ' ' in p else p for p in palabras]
        
        df_clusters = pd.DataFrame({
            "Palabra": palabras_normalizadas,
            "Frecuencia": frecuencias,
            "Cluster": etiquetas,
            "Vector_FastText": [vec.tolist() for vec in vectores]
        })
        
        return df_clusters
    
    def identificar_temas(self, df_clusters):
        """Identifica el tema de cada cluster (palabra más frecuente)"""
        temas_cluster = df_clusters.groupby("Cluster").apply(
            lambda x: x.sort_values("Frecuencia", ascending=False).iloc[0]["Palabra"]
        ).to_dict()
        
        df_clusters["Tema"] = df_clusters["Cluster"].apply(
            lambda x: temas_cluster.get(x, "Desconocido")
        )
        
        return df_clusters, temas_cluster
    
    def extraer_datos_resumen_anual(self, df_clusters, año):
        """Extrae datos de resumen anual para un año específico"""
        datos_resumen = []
        
        for cluster_id in df_clusters["Cluster"].unique():
            tema = df_clusters[df_clusters["Cluster"] == cluster_id].iloc[0]["Tema"]
            frecuencia_total = df_clusters[df_clusters["Cluster"] == cluster_id]["Frecuencia"].sum()
            
            datos_resumen.append({
                "Año": año,
                "Tema": tema,
                "Frecuencia_total": frecuencia_total
            })
        
        return datos_resumen
