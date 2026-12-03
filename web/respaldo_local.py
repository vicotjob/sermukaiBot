"""Respaldo local: si la API no responde, el mismo agente corre aquí solo con las reglas
del Avance 1 (sin SVM ni reconocimiento de fotos). La app se degrada, pero sigue orientando."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sermukai import cargar_base  # noqa: E402
from sermukai.agente import Agente  # noqa: E402

_agente = Agente(cargar_base())


def responder(texto: str, rol: str, memoria: dict) -> dict:
    r = _agente.atender(texto, None, rol or None, memoria)
    r["decision"]["modo"] = "local"
    return r
