"""
Utilidades para procesamiento y limpieza de texto
"""
import networkx as nx
from collections import Counter
from nltk.util import ngrams


class TextProcessor:
    """Procesa y limpia texto"""
    
    def __init__(self, nlp, stopwords, diccionario_normalizacion, palabras_excluir):
        self.nlp = nlp
        self.stopwords = stopwords
        self.diccionario_normalizacion = diccionario_normalizacion
        self.palabras_excluir = palabras_excluir
    
    def limpiar_y_tokenizar(self, texto):
        """Limpia y tokeniza un texto"""
        if not isinstance(texto, str):
            return []
        
        doc = self.nlp(texto.lower())
        palabras = []
        
        for token in doc:
            if (token.is_alpha and 
                not token.is_stop and
                token.lemma_ not in self.stopwords and
                token.lemma_ not in self.palabras_excluir and
                len(token.lemma_) > 2):
                
                palabra = self.diccionario_normalizacion.get(token.lemma_, token.lemma_)
                palabras.append(palabra)
        
        return palabras
    
    def crear_grafo_coocurrencia(self, tokens, ventana=5):
        """Crea un grafo de co-ocurrencia de palabras"""
        G = nx.Graph()
        
        for i, palabra in enumerate(tokens):
            for j in range(max(0, i - ventana), min(len(tokens), i + ventana + 1)):
                if i != j:
                    palabra_vecina = tokens[j]
                    if G.has_edge(palabra, palabra_vecina):
                        G[palabra][palabra_vecina]['weight'] += 1
                    else:
                        G.add_edge(palabra, palabra_vecina, weight=1)
        
        return G
    
    def calcular_frecuencias_ngramas(self, tokens, max_n=2):
        """Calcula frecuencias de n-gramas"""
        frecuencia_n_gramas = Counter()
        
        for n in range(1, max_n + 1):
            grams = ngrams(tokens, n)
            for gram in grams:
                frecuencia_n_gramas[" ".join(gram)] += 1
        
        return frecuencia_n_gramas
