"""
Generador de nubes de palabras
"""
import os
import matplotlib.pyplot as plt
from wordcloud import WordCloud


class WordCloudGenerator:
    """Genera y guarda nubes de palabras"""
    
    @staticmethod
    def generar_nubes_por_cluster(df_clusters, temas_cluster, año, carpeta_salida):
        """Genera nubes de palabras para cada cluster"""
        carpeta_nubes = os.path.join(carpeta_salida, "nubes")
        os.makedirs(carpeta_nubes, exist_ok=True)
        
        for cluster_id in sorted(df_clusters["Cluster"].unique()):
            palabras_cluster = df_clusters[df_clusters["Cluster"] == cluster_id]
            frecuencias_dict = dict(zip(palabras_cluster["Palabra"], palabras_cluster["Frecuencia"]))
            
            # Verificación de datos válidos
            if not frecuencias_dict or max(frecuencias_dict.values()) == 0:
                print(f"\t\t⚠️ Saltando nube de palabras para Año {año}, Cluster {cluster_id}")
                continue
            
            # Generar nube de palabras
            wordcloud = WordCloud(
                width=800, 
                height=400, 
                background_color="white", 
                colormap="tab10"
            )
            wordcloud.generate_from_frequencies(frecuencias_dict)
            
            # Guardar imagen
            plt.figure(figsize=(10, 5))
            plt.imshow(wordcloud, interpolation="bilinear")
            plt.axis("off")
            plt.title(f"Año {año} - Cluster {cluster_id} - Tema: {temas_cluster[cluster_id]}")
            plt.tight_layout()
            
            ruta_salida = os.path.join(carpeta_nubes, f"cluster_{cluster_id}.png")
            plt.savefig(ruta_salida)
            plt.close()
        
        print(f"\t✅ Nubes de palabras guardadas en: {carpeta_nubes}")
