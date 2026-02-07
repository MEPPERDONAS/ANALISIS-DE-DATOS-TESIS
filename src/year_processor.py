"""
Procesador de análisis por año
"""
import os
import pandas as pd
from config import TOP_N_VALUES, CARPETA_SALIDA
from src.dendrogram_generator import DendrogramGenerator
from src.wordcloud_generator import WordCloudGenerator
from src.graph_generator import GraphGenerator


class YearProcessor:
    """Procesa análisis para un año específico"""
    
    def __init__(self, text_processor, cluster_analyzer):
        self.text_processor = text_processor
        self.cluster_analyzer = cluster_analyzer
        self.dendrogram_gen = DendrogramGenerator()
        self.wordcloud_gen = WordCloudGenerator()
        self.graph_gen = GraphGenerator()
    
    def procesar_año(self, año, grupo_año, columna_texto):
        """Procesa todos los análisis para un año"""
        print(f"\nProcesando año: {año}")
        
        # Combinar textos y tokenizar
        texto_combinado = " ".join(grupo_año[columna_texto].astype(str).tolist())
        tokens_año = self.text_processor.limpiar_y_tokenizar(texto_combinado)
        textos_limpios = [" ".join(tokens_año)] if tokens_año else []
        
        # Inicializar información del documento
        documento_info = {
            "nombre": str(año),
            "clusters_top_n": {},
            "grafo_coocurrencia": None
        }
        
        # Crear grafo de co-ocurrencia general
        if tokens_año:
            grafo_doc = self.text_processor.crear_grafo_coocurrencia(tokens_año)
            documento_info["grafo_coocurrencia"] = grafo_doc
        
        # Datos para resumen anual
        datos_resumen = []
        
        # Procesar cada top_n
        for top_n in TOP_N_VALUES:
            print(f"\tProcesando Top {top_n} para el año {año}...")
            
            if not textos_limpios:
                print(f"\t⚠️ No hay textos limpios para el año {año}")
                continue
            
            # Análisis TF-IDF
            tfidf_dict, _, _ = self.cluster_analyzer.analizar_tfidf(textos_limpios)
            if tfidf_dict is None:
                continue
            
            # Calcular frecuencias de n-gramas
            frecuencias_ngramas = self.text_processor.calcular_frecuencias_ngramas(tokens_año)
            
            # Seleccionar palabras top
            palabras_top, frecuencias_top = self.cluster_analyzer.seleccionar_palabras_top(
                tfidf_dict, frecuencias_ngramas, top_n
            )
            
            if not palabras_top:
                print(f"\t⚠️ No hay palabras suficientes para el año {año}")
                continue
            
            # Generar vectores FastText
            vectores_top = self.cluster_analyzer.generar_vectores_fasttext(palabras_top)
            
            # Calcular linkage y clustering
            Z = self.cluster_analyzer.calcular_linkage(vectores_top)
            etiquetas = self.cluster_analyzer.realizar_clustering(vectores_top)
            
            # Crear DataFrame de clusters
            df_clusters = self.cluster_analyzer.crear_dataframe_clusters(
                palabras_top, frecuencias_top, etiquetas, vectores_top
            )
            
            # Identificar temas
            df_clusters, temas_cluster = self.cluster_analyzer.identificar_temas(df_clusters)
            
            # Recopilar datos de resumen anual
            datos_resumen.extend(
                self.cluster_analyzer.extraer_datos_resumen_anual(df_clusters, año)
            )
            
            # Guardar información de clusters
            documento_info["clusters_top_n"][top_n] = df_clusters.to_dict(orient="records")
            
            # Crear carpeta de salida
            carpeta_año_top_n = os.path.join(CARPETA_SALIDA, str(año), f"Top-{top_n}")
            os.makedirs(carpeta_año_top_n, exist_ok=True)
            
            # Generar visualizaciones
            self._generar_visualizaciones(
                Z, df_clusters, temas_cluster, frecuencias_ngramas,
                tokens_año, palabras_top, año, top_n, carpeta_año_top_n
            )
        
        return documento_info, datos_resumen
    
    def _generar_visualizaciones(self, Z, df_clusters, temas_cluster, frecuencias_ngramas,
                                  tokens_año, palabras_top, año, top_n, carpeta_salida):
        """Genera todas las visualizaciones para un año y top_n"""
        
        # Normalizar palabras para visualización
        palabras_norm = [p.replace(' ', '_') if ' ' in p else p for p in palabras_top]
        
        # Dendrograma
        self.dendrogram_gen.generar_dendrograma(Z, palabras_norm, año, top_n, carpeta_salida)
        
        # Guardar clusters en Excel
        ruta_excel = os.path.join(carpeta_salida, f"clusters {año} - Top {top_n}.xlsx")
        df_clusters.to_excel(ruta_excel, index=False)
        print(f"\t✅ Clusters guardados en: {ruta_excel}")
        
        # Nubes de palabras
        self.wordcloud_gen.generar_nubes_por_cluster(
            df_clusters, temas_cluster, año, carpeta_salida
        )
        
        # Grafos de co-ocurrencia
        grafo_cooc = self.graph_gen.preparar_grafo_coocurrencia(tokens_año, palabras_top)
        
        if len(grafo_cooc.nodes) > 0:
            # Grafo estático
            self.graph_gen.generar_grafo_estatico(
                grafo_cooc, df_clusters, año, top_n, carpeta_salida
            )
            
            # Grafo interactivo
            self.graph_gen.generar_grafo_interactivo(
                grafo_cooc, df_clusters, temas_cluster, frecuencias_ngramas,
                año, top_n, carpeta_salida
            )
        else:
            print(f"\t⚠️ Grafo vacío para Año {año} - Top {top_n}")
