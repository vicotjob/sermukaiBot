"""Percepción textual: TF-IDF + SVM calibrado exportado del Avance 2 (`modelos/texto.joblib`)."""
from __future__ import annotations

import json

import joblib

from . import RUTA_MODELOS
from .preprocesamiento import Preprocesador


class PercepcionTexto:
    def __init__(self, ruta_modelo=RUTA_MODELOS / "texto.joblib", ruta_metadatos=RUTA_MODELOS / "metadatos.json"):
        with open(ruta_metadatos, encoding="utf-8") as f:
            self.metadatos = json.load(f)
        self.preprocesar = Preprocesador(self.metadatos["stopwords"])
        self.modelo = joblib.load(ruta_modelo)
        self.vectorizador = self.modelo.steps[0][1]

    def __call__(self, texto: str):
        """Devuelve (familia, confianza). (None, 0.0) si ninguna palabra es conocida por el modelo."""
        x = self.preprocesar(texto)
        if self.vectorizador.transform([x]).nnz == 0:
            return None, 0.0
        prob = self.modelo.predict_proba([x])[0]
        i = int(prob.argmax())
        return str(self.modelo.classes_[i]), float(prob[i])

    def verificar(self):
        """Compara contra las frases de verificación guardadas en Colab. Devuelve la lista de diferencias."""
        diferencias = []
        for caso in self.metadatos.get("verificacion_texto", []):
            pre = self.preprocesar(caso["frase"])
            familia, conf = self(caso["frase"])
            if pre != caso["preprocesada"] or familia != caso["intencion"] or abs(conf - caso["confianza"]) > 0.01:
                diferencias.append({"frase": caso["frase"], "esperado": caso, "obtenido": [pre, familia, round(conf, 4)]})
        return diferencias
