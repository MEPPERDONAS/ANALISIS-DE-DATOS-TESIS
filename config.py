"""
Configuración central del proyecto de análisis de texto
Nota: Todas las rutas deben ser strings, no objetos Path
"""
import os
from pathlib import Path

# Configuración de Rutas
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "output"

# === RUTAS DE ARCHIVOS ===
RUTA_EXCEL = DATA_DIR / "DATASET-INT.xlsx"
RUTA_DICCIONARIO = DATA_DIR / "metadata" / "diccionario_normalizacion.json"
RUTA_FASTTEXT = MODELS_DIR / "fasttext" / "cc.es.300.bin"  # Debe ser string, no Path
RUTA_PALABRAS_EXCLUIR = DATA_DIR / "metadata" / "palabras_excluir.json"
RUTA_VECTORES_CACHE = BASE_DIR / "cache" / "fasttext_vectors_cache.pkl"
RUTA_OPCIONES_PYVIS = DATA_DIR / "metadata" / "pyvis_options.json"

# === RUTAS DE SALIDA ===
CARPETA_SALIDA = BASE_DIR / "output"
# === NOMBRES DE COLUMNAS ===
COLUMNA_TEXTO = "Título"
COLUMNA_AÑO = "Año"

# === PARÁMETROS DE ANÁLISIS ===
TOP_N_VALUES = [100]
N_CLUSTERS = 6
VENTANA_COOCURRENCIA = 2
UMBRAL_PESO_GRAFO = 2
MAX_EDGES_PER_NODE = 3
MIN_WEIGHT_ADAPTADO = 1

# === CONFIGURACIÓN FASTTEXT ===
PRECALCULAR_VECTORES_FASTTEXT = False
DIMENSION_VECTORES = 300

# === CREAR CARPETA DE SALIDA ===
os.makedirs(CARPETA_SALIDA, exist_ok=True)
