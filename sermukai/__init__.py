"""Núcleo de SermukaiBot: agente híbrido sin dependencias de Flask ni Streamlit.

Los módulos de percepción (`percepcion_texto`, `percepcion_imagen`) se importan solo
donde se usan, para que este paquete funcione sin scikit-learn ni TensorFlow
(por ejemplo, en la app de Streamlit como respaldo local).
"""
import json
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
RUTA_BASE = RAIZ / "conocimiento" / "base.json"
RUTA_MODELOS = RAIZ / "modelos"


def cargar_base(ruta=RUTA_BASE):
    with open(ruta, encoding="utf-8") as f:
        return json.load(f)
