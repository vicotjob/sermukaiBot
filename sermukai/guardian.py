"""Guardián de permisos: compara el rol del usuario con el rol mínimo de la acción.

Es la evolución de `nota_rol()` del Avance 1. A diferencia de esa versión, si el rol no
alcanza, el guardián sustituye el plan por una recomendación en lugar de solo advertir.
"""
from __future__ import annotations

from typing import Optional

OK = "ok"                      # la acción no requiere rol o el rol alcanza
PREGUNTAR = "preguntar_rol"    # no conocemos el rol: se pregunta una vez
REQUIERE = "requiere_rol"      # no conocemos el rol y ya se preguntó: solo se recuerda
INSUFICIENTE = "sin_permiso"   # el rol no alcanza


def verificar(rol_minimo: Optional[str], rol: Optional[str], ya_preguntado: bool, base: dict):
    """Devuelve (estado, mensaje). El mensaje se agrega a la respuesta; vacío si es OK."""
    if rol_minimo in (None, "lector"):
        return OK, ""
    nivel = base["roles"]["nivel"]
    msj = base["mensajes"]
    minimo = rol_minimo.capitalize()
    if rol is None:
        if not ya_preguntado:
            return PREGUNTAR, msj["preguntar_rol"].format(minimo=minimo)
        return REQUIERE, msj["requiere_rol"].format(minimo=minimo)
    if nivel[rol] < nivel[rol_minimo]:
        return INSUFICIENTE, msj["rol_insuficiente"].format(rol=rol.capitalize(), minimo=minimo)
    return OK, ""
