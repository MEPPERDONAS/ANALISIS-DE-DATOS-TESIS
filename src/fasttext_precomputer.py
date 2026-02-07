"""
Gestor de precálculo de vectores FastText
"""
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from config import RUTA_EXCEL, COLUMNA_TEXTO, COLUMNA_AÑO


class FastTextPrecomputer:
    """Precalcula vectores FastText para todo el corpus"""
    
    def __init__(self, model_manager, text_processor):
        self.model_manager = model_manager
        self.text_processor = text_processor
    
    def precalcular_vectores(self):
        """Precalcula y guarda vectores para todas las palabras únicas"""
        print("\n=== MODO PRECÁLCULO DE VECTORES FASTTEXT ===")
        
        # Cargar datos
        try:
            df = pd.read_excel(str(RUTA_EXCEL))
        except Exception as e:
            print(f"Error al cargar Excel: {e}")
            return False
        
        # Recolectar todas las palabras únicas
        all_unique_words = set()
        
        for _, grupo_año in df.groupby(COLUMNA_AÑO):
            texto_combinado = " ".join(grupo_año[COLUMNA_TEXTO].astype(str).tolist())
            tokens = self.text_processor.limpiar_y_tokenizar(texto_combinado)
            
            if tokens:
                # Extraer palabras de TF-IDF (unigramas y bigramas)
                vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=1)
                X_tfidf = vectorizer.fit_transform([" ".join(tokens)])
                all_unique_words.update(vectorizer.get_feature_names_out())
        
        print(f"Palabras únicas recolectadas: {len(all_unique_words)}")
        
        # Calcular vectores para todas las palabras
        fasttext_vectors = {}
        for word in all_unique_words:
            fasttext_vectors[word] = self.model_manager.modelo_ft.get_word_vector(word)
        
        # Guardar vectores
        self.model_manager.guardar_vectores_cache(fasttext_vectors)
        
        print("\n✅ Precálculo completado. Cambia PRECALCULAR_VECTORES_FASTTEXT a False")
        return True
