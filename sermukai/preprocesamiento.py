"""Preprocesamiento de texto.

- `normalizar()` es la del Avance 1: la usan las reglas (patrones regex).
- `Preprocesador` reproduce `preprocesar()` del Avance 2 (celda 6): la usa el modelo
  TF-IDF + SVM. Debe ser idéntica a la del entrenamiento; por eso las stopwords se leen
  de `modelos/metadatos.json` en lugar de descargarse con NLTK.
"""
from __future__ import annotations

import re
import unicodedata


def sin_acentos(texto: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", texto) if unicodedata.category(c) != "Mn")


def normalizar(texto: str) -> str:
    """Avance 1: minúsculas, sin acentos, sin signos y con espacios simples."""
    texto = sin_acentos((texto or "").lower().strip())
    texto = re.sub(r"[^a-z0-9\s]", " ", texto)
    return re.sub(r"\s+", " ", texto).strip()


class Preprocesador:
    """Avance 2: tokenizar → normalizar → quitar stopwords → stemming Snowball."""

    def __init__(self, stopwords):
        from nltk.stem import SnowballStemmer  # el stemmer no requiere descargas

        self.stopwords = set(stopwords)
        self.stemmer = SnowballStemmer("spanish")

    def __call__(self, texto: str) -> str:
        tokens = re.findall(r"[a-záéíóúüñ]+", (texto or "").lower())
        normal = [sin_acentos(t) for t in tokens]
        sin_sw = [t for t in normal if t not in self.stopwords]
        return " ".join(self.stemmer.stem(t) for t in sin_sw)
