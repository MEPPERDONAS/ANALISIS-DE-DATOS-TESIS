"""
Script principal de análisis de texto
Orquesta todo el proceso de análisis
"""
import pandas as pd
from config import (
    RUTA_EXCEL, 
    COLUMNA_TEXTO, 
    COLUMNA_AÑO, 
    TOP_N_VALUES,
    CARPETA_SALIDA,
    PRECALCULAR_VECTORES_FASTTEXT
)
from src.model_manager import ModelManager
from src.text_processor import TextProcessor
from src.cluster_analyzer import ClusterAnalyzer
from src.year_processor import YearProcessor
from src.report_generator import ReportGenerator
from src.fasttext_precomputer import FastTextPrecomputer


def main():
    """Función principal del análisis"""
    
    print("="*60)
    print("ANÁLISIS DE TEXTO - CLUSTERING Y CO-OCURRENCIA")
    print("="*60)
    
    # 1. Cargar modelos
    print("\n[1/5] Cargando modelos...")
    model_manager = ModelManager()
    model_manager.cargar_modelos()
    
    # 2. Inicializar procesadores
    print("\n[2/5] Inicializando procesadores...")
    text_processor = TextProcessor(
        model_manager.nlp,
        model_manager.stopwords_spacy,
        model_manager.diccionario_normalizacion,
        model_manager.palabras_excluir
    )
    
    # Si está en modo precálculo, ejecutar y salir
    if PRECALCULAR_VECTORES_FASTTEXT:
        print("\n=== MODO PRECÁLCULO ACTIVADO ===")
        precomputer = FastTextPrecomputer(model_manager, text_processor)
        precomputer.precalcular_vectores()
        return
    
    cluster_analyzer = ClusterAnalyzer(model_manager.modelo_ft)
    year_processor = YearProcessor(text_processor, cluster_analyzer)
    
    # 3. Cargar datos
    print("\n[3/5] Cargando datos del archivo Excel...")
    try:
        df = pd.read_excel(str(RUTA_EXCEL))
        print(f"✅ Archivo cargado: {len(df)} registros")
    except Exception as e:
        print(f"❌ Error al cargar Excel: {e}")
        return
    
    # 4. Procesar cada año
    print("\n[4/5] Procesando datos por año...")
    documentos_analizados = {}
    datos_resumen_anual = []
    
    for año, grupo_año in df.groupby(COLUMNA_AÑO):
        documento_info, datos_resumen = year_processor.procesar_año(
            año, grupo_año, COLUMNA_TEXTO
        )
        documentos_analizados[str(año)] = documento_info
        datos_resumen_anual.extend(datos_resumen)
    
    # 5. Generar reportes finales
    print("\n[5/5] Generando reportes finales...")
    
    if TOP_N_VALUES:
        selected_top_n = TOP_N_VALUES[0]
        
        # Gráficos de resumen anual
        ReportGenerator.generar_graficos_resumen_anual(
            datos_resumen_anual, selected_top_n, CARPETA_SALIDA
        )
        
        # Mapa de similitud entre años
        ReportGenerator.generar_mapa_similitud_años(
            documentos_analizados, selected_top_n, CARPETA_SALIDA
        )
    
    print("\n" + "="*60)
    print("✅ ANÁLISIS COMPLETADO")
    print("="*60)
    print(f"\nResultados guardados en: {CARPETA_SALIDA}")


if __name__ == "__main__":
    main()
