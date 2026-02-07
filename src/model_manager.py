"""
Gestor de modelos y diccionarios
"""
import json
import spacy
import fasttext
import pickle
import numpy as np
from config import (
    RUTA_DICCIONARIO, 
    RUTA_PALABRAS_EXCLUIR, 
    RUTA_FASTTEXT, 
    RUTA_VECTORES_CACHE,
    PRECALCULAR_VECTORES_FASTTEXT,
    DIMENSION_VECTORES
)


class ModelManager:
    """Gestiona la carga de modelos de NLP y diccionarios"""
    
    def __init__(self):
        self.nlp = None
        self.stopwords_spacy = None
        self.modelo_ft = None
        self.diccionario_normalizacion = {}
        self.palabras_excluir = set()
        self.fasttext_word_vectors = {}
        
    def cargar_modelos(self):
        """Carga todos los modelos necesarios"""
        print("Cargando modelos de SpaCy...")
        self._cargar_spacy()
        
        print("Cargando diccionarios...")
        self._cargar_diccionarios()
        
        print("Gestionando vectores FastText...")
        self._gestionar_fasttext()
        
        print("✅ Modelos cargados exitosamente")
    
    def _cargar_spacy(self):
        """Carga el modelo de SpaCy"""
        self.nlp = spacy.load("es_core_news_sm")
        self.nlp.max_length = 2000000
        self.stopwords_spacy = self.nlp.Defaults.stop_words
    
    def _cargar_diccionarios(self):
        """Carga diccionarios de normalización y palabras a excluir"""
        try:
            with open(str(RUTA_DICCIONARIO), "r", encoding="utf-8") as f:
                self.diccionario_normalizacion = json.load(f)
        except Exception as e:
            print(f"⚠️ No se pudo cargar diccionario de normalización: {e}")
            self.diccionario_normalizacion = {}
        
        try:
            with open(str(RUTA_PALABRAS_EXCLUIR), "r", encoding="utf-8") as f:
                self.palabras_excluir = set(json.load(f))
        except Exception as e:
            print(f"⚠️ No se pudo cargar palabras a excluir: {e}")
            self.palabras_excluir = set()
    
    def _gestionar_fasttext(self):
        """Gestiona la carga o precálculo de vectores FastText"""
        if PRECALCULAR_VECTORES_FASTTEXT:
            self._precalcular_vectores()
        else:
            self._cargar_vectores_cache()
    
    def _precalcular_vectores(self):
        """Precalcula vectores FastText (modo inicial)"""
        print("Modo PRE-CÁLCULO de vectores FastText activado.")
        # Convertir a string para evitar problemas con pathlib.Path
        modelo_ft_real = fasttext.load_model(str(RUTA_FASTTEXT))
        print("Modelo FastText cargado para pre-cálculo.")
        
        # Nota: El cálculo de palabras únicas debe hacerse desde el proceso principal
        # Esta función solo prepara el modelo
        self.modelo_ft = modelo_ft_real
    
    def _cargar_vectores_cache(self):
        """Carga vectores FastText desde cache"""
        print("Modo USAR CACHE de vectores FastText activado.")
        try:
            with open(str(RUTA_VECTORES_CACHE), 'rb') as f:
                self.fasttext_word_vectors = pickle.load(f)
            print(f"Vectores FastText cargados desde cache: {RUTA_VECTORES_CACHE}")
            
            # Crear modelo de cache
            self.modelo_ft = CachedFastTextModel(self.fasttext_word_vectors)
        except FileNotFoundError:
            print(f"⚠️ Archivo de cache no encontrado en {RUTA_VECTORES_CACHE}")
            print("Por favor, establece PRECALCULAR_VECTORES_FASTTEXT = True")
            exit()
        except Exception as e:
            print(f"Error al cargar vectores FastText: {e}")
            exit()
    
    def guardar_vectores_cache(self, vectores_dict):
        """Guarda vectores FastText en cache"""
        try:
            with open(str(RUTA_VECTORES_CACHE), 'wb') as f:
                pickle.dump(vectores_dict, f)
            print(f"✅ Vectores guardados en: {RUTA_VECTORES_CACHE}")
        except Exception as e:
            print(f"Error al guardar vectores: {e}")


class CachedFastTextModel:
    """Modelo FastText que usa cache pre-calculado"""
    
    def __init__(self, word_vectors):
        self.word_vectors = word_vectors
        self.dimension = DIMENSION_VECTORES
    
    def get_word_vector(self, word):
        """Obtiene el vector de una palabra desde el cache"""
        return self.word_vectors.get(word, np.zeros(self.dimension))
