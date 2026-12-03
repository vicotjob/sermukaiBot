"""Percepción visual: ResNet50 congelada (ImageNet) + cabeza Dense(6) softmax del Avance 2.

La cabeza se lee de `modelos/cabeza_imagen.npz` (pesos W y b) y se aplica con NumPy:
el Dropout no actúa en inferencia, así que softmax(F·W + b) reproduce `cabeza.predict()`
sin depender del formato .keras de la versión de Colab.
La imagen se procesa en memoria; nunca se escribe a disco.
"""
from __future__ import annotations

import json

import numpy as np

from . import RUTA_MODELOS


class PercepcionImagen:
    def __init__(self, ruta_pesos=RUTA_MODELOS / "cabeza_imagen.npz", ruta_metadatos=RUTA_MODELOS / "metadatos.json"):
        import tensorflow as tf
        from tensorflow.keras.applications import ResNet50
        from tensorflow.keras.applications.resnet50 import preprocess_input

        self.tf = tf
        self.preprocess_input = preprocess_input
        with open(ruta_metadatos, encoding="utf-8") as f:
            self.metadatos = json.load(f)
        self.clases = self.metadatos["clases"]
        self.base = ResNet50(weights="imagenet", include_top=False, input_shape=(224, 224, 3), pooling="avg")
        self.base.trainable = False
        pesos = np.load(ruta_pesos)
        self.W, self.b = pesos["W"], pesos["b"]

    def probabilidades(self, imagen_bytes: bytes) -> np.ndarray:
        tf = self.tf
        img = tf.io.decode_image(imagen_bytes, channels=3, expand_animations=False)
        img = tf.image.resize(img, (224, 224))                      # igual que cargar() del Avance 2
        lote = self.preprocess_input(tf.expand_dims(img, 0))
        caracteristicas = self.base(lote, training=False).numpy()   # 1 × 2048
        logits = caracteristicas @ self.W + self.b
        e = np.exp(logits - logits.max(axis=1, keepdims=True))
        return (e / e.sum(axis=1, keepdims=True))[0]

    def __call__(self, imagen_bytes: bytes):
        """Devuelve (artículo, confianza)."""
        prob = self.probabilidades(imagen_bytes)
        i = int(prob.argmax())
        return self.clases[i], float(prob[i])

    def verificar(self):
        """Compara la foto de verificación contra las probabilidades guardadas en Colab."""
        ver = self.metadatos.get("verificacion_imagen")
        if not ver:
            return None
        with open(RUTA_MODELOS / ver["archivo"], "rb") as f:
            prob = self.probabilidades(f.read())
        return float(np.abs(prob - np.array(ver["probabilidades"])).max())
