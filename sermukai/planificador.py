"""Capa deliberativa: decide la intención final y arma el plan.

Combina cuatro fuentes:
- la familia que propone el SVM y su confianza;
- los patrones del Avance 1 (subacción, rescate y seguimiento por contexto);
- el artículo (de la foto, del texto o de la memoria) y su tipo en el Catálogo;
- la memoria de la sesión (tema y último artículo).
"""
from __future__ import annotations

from typing import Optional

from . import reglas

FAMILIAS_CONVERSACION = {"saludo", "despedida", "agradecimiento"}

# Cuando el artículo contradice la acción, se planea la acción equivalente correcta
SUSTITUTO_QUANTITY = {"asset_crear": "stock_crear", "asset_asignar": "stock_cantidad",
                      "asset_devolver": "stock_cantidad", "asset_mantenimiento": "stock_cantidad",
                      "asset_baja": "stock_archivar", "asset_editar": "stock_cantidad"}
SUSTITUTO_SERIALIZED = {"stock_cantidad": "asset_asignar", "stock_crear": "asset_crear",
                        "stock_archivar": "asset_baja"}
REGISTRAR = {"Serialized": "asset_crear", "Quantity": "stock_crear"}


def resolver_intencion(limpio: str, familia: Optional[str], conf_texto: float, umbral_texto: float,
                       memoria: dict, articulo_contexto: Optional[str], base: dict):
    """Devuelve (intención, vía). La vía explica en el registro cómo se decidió."""
    eliptica = reglas.es_eliptica(limpio)

    # 1 · Pregunta elíptica: se completa con el artículo de la foto, el tema en memoria
    #     o el último artículo mencionado (en ese orden)
    if eliptica:
        tema = base["palabra_tema"].get(memoria.get("tema") or "", [])
        candidatas = ([articulo_contexto] if articulo_contexto else []) + (tema if isinstance(tema, list) else [tema])
        if memoria.get("ultimo_articulo"):
            candidatas.append(memoria["ultimo_articulo"])
        for palabra in candidatas:
            sub = reglas.detectar_dominio(f"{limpio} {palabra}")
            if sub:
                return sub, "contexto"

    # 2 · El SVM está seguro: propone la familia y los patrones eligen la subacción
    if familia and conf_texto >= umbral_texto:
        if familia in FAMILIAS_CONVERSACION or familia == "clasificar_imagen":
            return familia, "svm"
        datos = base["familias"].get(familia)
        if datos:
            sub = reglas.detectar_dominio(limpio, candidatos=datos["subacciones"])
            return (sub, "svm+patron") if sub else (datos["por_defecto"], "svm")

    # 3 · Rescate: patrones del Avance 1 en todo el dominio
    sub = reglas.detectar_dominio(limpio)
    if sub:
        return sub, "patron_a1"
    return None, None


def ajustar_por_articulo(intencion: Optional[str], articulo: Optional[str], base: dict, limpio: str = ""):
    """Aplica el conocimiento del Catálogo. Devuelve (intención final, regla, aviso)."""
    if not articulo:
        return intencion, None, ""
    tipo = base["articulos"][articulo]["tipo"]
    msj = base["mensajes"]
    if intencion in (None, "clasificar_imagen"):
        return REGISTRAR[tipo], "registrar_articulo", ""
    # Conflicto: se pide una acción de Assets (o se usa su verbo, p. ej. «asignar») con un artículo Quantity
    pide_accion_asset = intencion in SUSTITUTO_QUANTITY or (
        intencion in base["acciones_de_stock"] and reglas.coincide(reglas.ACCION_SOLO_ASSET, limpio))
    if tipo == "Quantity" and pide_accion_asset:
        plural = base["plurales"][articulo]
        aviso = msj["conflicto_quantity"].format(nombre_plural=plural[0].upper() + plural[1:])
        return SUSTITUTO_QUANTITY.get(intencion, intencion), "conflicto_quantity", aviso
    if tipo == "Serialized" and intencion in SUSTITUTO_SERIALIZED:
        return SUSTITUTO_SERIALIZED[intencion], "conflicto_serialized", msj["conflicto_serialized"]
    return intencion, None, ""


def sugerencias(intencion: str, base: dict):
    info = base["intenciones"].get(intencion, {})
    return [base["intenciones"][s]["pregunta"] for s in info.get("siguientes", []) if s in base["intenciones"]]
