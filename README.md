# Análisis de Texto - Clustering y Co-ocurrencia

Sistema modular para análisis de texto que realiza clustering de palabras, análisis de co-ocurrencia y generación de visualizaciones.

## 📁 Estructura del Proyecto

```
proyecto/
│
├── config.py                    # Configuración central (rutas, parámetros)
├── main.py                      # Script principal de ejecución
│
├── model_manager.py             # Gestor de modelos (SpaCy, FastText)
├── text_processor.py            # Procesamiento y limpieza de texto
├── cluster_analyzer.py          # Análisis de clustering y TF-IDF
├── fasttext_precomputer.py      # Precálculo de vectores FastText
├── year_processor.py            # Procesador de análisis por año
│
├── dendrogram_generator.py      # Generación de dendrogramas
├── wordcloud_generator.py       # Generación de nubes de palabras
├── graph_generator.py           # Generación de grafos de co-ocurrencia
├── report_generator.py          # Reportes y visualizaciones finales
│
└── README.md                    # Este archivo
```

## 🔧 Módulos

### 1. **config.py**
Contiene todas las configuraciones centrales:
- Rutas de archivos de entrada
- Rutas de salida
- Parámetros de análisis (top_n, clusters, etc.)
- Configuración de FastText

### 2. **model_manager.py**
Gestiona la carga de modelos:
- Modelo SpaCy para NLP
- Modelo FastText (real o desde cache)
- Diccionarios de normalización
- Palabras a excluir

### 3. **text_processor.py**
Procesamiento de texto:
- Limpieza y tokenización
- Creación de grafos de co-ocurrencia
- Cálculo de frecuencias de n-gramas

### 4. **cluster_analyzer.py**
Análisis de clustering:
- Análisis TF-IDF
- Selección de palabras top
- Clustering aglomerativo
- Identificación de temas

### 5. **fasttext_precomputer.py**
Precálculo de vectores:
- Recolecta todas las palabras únicas
- Calcula vectores FastText
- Guarda cache para uso futuro

### 6. **year_processor.py**
Procesamiento por año:
- Orquesta el análisis completo para cada año
- Genera todas las visualizaciones
- Recopila datos de resumen

### 7. **dendrogram_generator.py**
Genera dendrogramas de clustering jerárquico

### 8. **wordcloud_generator.py**
Genera nubes de palabras por cluster

### 9. **graph_generator.py**
Genera grafos de co-ocurrencia:
- Versión estática (matplotlib)
- Versión interactiva (Pyvis)

### 10. **report_generator.py**
Genera reportes finales:
- Gráficos de barras de temas
- Mapas de calor de frecuencias
- Mapas de similitud entre años

## 🚀 Uso

### Primera ejecución (Precálculo de vectores):

1. Edita `config.py` y establece:
```python
PRECALCULAR_VECTORES_FASTTEXT = True
```

2. Ejecuta:
```bash
python main.py
```

Esto generará el archivo de cache de vectores FastText.

### Ejecuciones posteriores (Análisis normal):

1. Edita `config.py` y establece:
```python
PRECALCULAR_VECTORES_FASTTEXT = False
```

2. Ejecuta:
```bash
python main.py
```

## ⚙️ Configuración

Edita `config.py` para ajustar:

- **Rutas**: Modifica `RUTA_EXCEL`, `CARPETA_SALIDA`, etc.
- **Columnas**: Cambia `COLUMNA_TEXTO` y `COLUMNA_AÑO` según tu archivo
- **Parámetros**: Ajusta `TOP_N_VALUES`, `N_CLUSTERS`, `VENTANA_COOCURRENCIA`

## 📊 Salidas

El programa genera para cada año:
- Dendrogramas (PDF)
- Archivos Excel con clusters
- Nubes de palabras por cluster (PNG)
- Grafos de co-ocurrencia estáticos (PNG)
- Grafos de co-ocurrencia interactivos (HTML)

Y reportes generales:
- Gráficos de barras de temas
- Mapas de calor de frecuencias
- Mapas de similitud entre años

## 📦 Dependencias

```
pandas
numpy
matplotlib
seaborn
spacy
fasttext
scikit-learn
scipy
networkx
wordcloud
pyvis
nltk
```

## 💡 Ventajas de esta estructura

✅ **Modularidad**: Cada componente tiene una responsabilidad clara
✅ **Mantenibilidad**: Fácil de actualizar y corregir errores
✅ **Reusabilidad**: Los módulos pueden usarse independientemente
✅ **Claridad**: La lógica está separada por funcionalidad
✅ **Testeable**: Cada módulo puede probarse por separado
