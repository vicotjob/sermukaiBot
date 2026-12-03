"""Patrones del Avance 1 (texto ya normalizado: minúsculas y sin acentos).

Se usan de tres formas:
1. Reglas reactivas: saludo, despedida, declarar rol, sí/no, agradecimiento, ayuda.
2. Subacciones: dentro de una familia del SVM, el primer patrón que coincide elige la acción.
3. Rescate: si el SVM no está seguro, se prueban todos los patrones de dominio en orden.
"""
from __future__ import annotations

import re
from typing import Iterable, Optional


def todas(*grupos):
    """Exige que aparezcan todos los grupos de palabras, en cualquier orden."""
    return "".join(rf"(?=.*\b{g}\b)" for g in grupos) + ".*"


def alguna(*grupos):
    """Basta con que aparezca una de las palabras o frases."""
    return r".*\b(" + "|".join(grupos) + r")\b.*"


def o(*patrones):
    """Combina patrones alternativos para una misma intención."""
    return "(?:" + "|".join(f"(?:{p})" for p in patrones) + ")"


# Vocabulario del dominio (Avance 1)
ASSET = r"(asset|assets|activo|activos|radio|radios|equipo|equipos)"
PERSONA = r"(guardia|guardias|empleado|empleados|elemento|elementos|persona)"
CATALOGO = r"(catalogo|catalogos|producto|productos|tipo de item|tipos de item)"
STOCK = (r"(stock|stocks|uniforme|uniformes|gorra|gorras|accesorio|accesorios|consumible|consumibles|"
         r"existencias|cantidad|talla|tallas|chaleco|chalecos|bota|botas|linterna|linternas)")
UBICACION = r"(ubicacion|ubicaciones|bodega|bodegas|almacen|almacenes|locacion|locaciones|sucursal|sucursales)"
MANTENIMIENTO = r"(mantenimiento|mantenimientos|reparacion|reparaciones|revision|taller)"
ROLES_TXT = (r"(lector|lectora|reader|operador|operadora|worker|trabajador|trabajadora|almacenista|"
             r"admin|administrador|administradora)")
CREAR = r"(crear|creo|crea|nuevo|nueva|registr\w*|alta|agreg\w*|anad\w*|traslad\w*|convert\w*|captur\w*)"
EDITAR = r"(edit\w*|modific\w*|cambi\w*|correg\w*|corrijo|actualiz\w*)"
ELIMINAR = r"(elimin\w*|borr\w*|quit\w*)"

SINONIMOS_ROL = {
    "lector": "lector", "lectora": "lector", "reader": "lector",
    "operador": "operador", "operadora": "operador", "worker": "operador", "trabajador": "operador",
    "trabajadora": "operador", "almacenista": "operador",
    "admin": "administrador", "administrador": "administrador", "administradora": "administrador",
}

# Artículos que reconoce el clasificador de imágenes, mencionados por texto
ARTICULOS_TXT = {
    "radio": r"(radio|radios|walkie|walkies)",
    "uniforme": r"(uniforme|uniformes|camisa|camisas|pantalon|pantalones)",
    "gorra": r"(gorra|gorras|cachucha|cachuchas)",
    "chaleco": r"(chaleco|chalecos)",
    "botas": r"(bota|botas)",
    "linterna": r"(linterna|linternas|lampara|lamparas)",
}

# --- Reglas reactivas (fase 1: antes del dominio) ---
VACIO = r"^$"
DESPEDIDA = r"^(salir|adios|hasta luego|hasta pronto|hasta manana|bye|chao|nos vemos)$"
SALUDO = (r"^(hola|hey|buenas|buen dia|buenos dias|buenas tardes|buenas noches|que tal)"
          r"( (hola|buen dia|buenos dias|buenas tardes|buenas noches|que tal|bot|sermukaibot))*$")
ROL_DECLARAR = o(r".*\b(soy|mi rol es|tengo (el )?rol( de)?|rol de)( un| una| el)? " + ROLES_TXT + r"\b.*",
                 ROLES_TXT + r"$")

# --- Reglas reactivas (fase 2: solo si ninguna regla de dominio resolvió) ---
CONFIRM_NO = r"^(no|nop|nel|todavia no|aun no|sigo sin|tampoco)( .*)?$"
CONFIRM_SI = r"^(si|sip|claro|listo|ya|funciono|me sirvio|perfecto|excelente|genial|ok|okay|vale|de acuerdo)( .*)?$"
AGRADECIMIENTO = alguna("gracias", "te agradezco", "muy amable")
AYUDA = alguna("ayuda", "menu", "opciones", "que puedes hacer", "temas", "que sabes")
MAX_PALABRAS_CONFIRMACION = 5

# --- Patrones de dominio, en el orden de prioridad del Avance 1 ---
DOMINIO = [
    ("auditoria", alguna("auditoria", "historial", "bitacora", r"quien (modifico|cambio|edito|borro)", "registro de cambios")),
    ("usuarios", alguna("usuarios", r"(crear|agregar|nuevo|alta de) usuario")),
    ("sesion", alguna(r"(iniciar|inicio|cerrar|cierro) sesion", "login", "logout", "contrasena", r"no puedo (entrar|ingresar)")),
    ("apariencia", alguna("modo oscuro", "modo claro", r"tema (oscuro|claro)", r"cambiar (el )?tema", "dark mode")),
    ("catalogo_importar", alguna(r"import\w*", "carga masiva", r"duplic\w*", "cambiar categoria")),
    ("exportar", alguna(r"export\w*", r"descarg\w*", "excel", "xlsx", "csv")),
    ("archivados_restaurar", alguna(r"restaur\w*", r"recuper\w*", r"desarchiv\w*")),
    ("mant_completar", o(todas(r"(complet\w*|termin\w*|finaliz\w*)", MANTENIMIENTO),
                         todas(r"(reparad[oa]s?|arreglad[oa]s?)"))),
    ("mant_cancelar", o(todas(r"(cancel\w*)", MANTENIMIENTO), alguna(r"reprogram\w*", r"pospon\w*"))),
    ("mant_ver", alguna("mantenimientos pendientes", r"pendientes de (mantenimiento|reparacion)", "bandeja",
                        r"(ver|veo|consulto) (los )?mantenimientos")),
    ("asset_baja", alguna("de baja", "baja definitiva", r"desech\w*", r"decomision\w*")),
    ("stock_bajo", alguna("stock bajo", "bajo stock", "poco stock", "umbral", r"alerta (minima|de stock)",
                          r"se (esta )?acab\w*", r"agotad\w*")),
    ("stock_cantidad", todas(r"(asign\w*|entreg\w*|repart\w*|dar|doy|salida|surt\w*|edit\w*|modific\w*|ajust\w*|"
                             r"actualiz\w*|cambi\w*|descont\w*|rest\w*|sum\w*)", STOCK)),
    ("asset_mantenimiento", o(todas(r"(mand\w*|envi\w*|llev\w*|report\w*|registr\w*|marc\w*|program\w*|nuevo|crear|"
                                    r"agend\w*|meter|meto)", MANTENIMIENTO),
                              alguna(r"falla\w*", r"averi\w*", r"descompu\w*", "dejo de funcionar", "no funciona",
                                     "no enciende", "no prende", "se rompio", r"rot[oa]", r"danad[oa]"))),
    ("asset_asignar", todas(r"(asign\w*|entreg\w*|prest\w*|resguardo)", o(ASSET, PERSONA))),
    ("asset_devolver", todas(r"(devolver|devuelv\w*|devolucion|regres\w*|retorn\w*|recog\w*)", o(ASSET, PERSONA))),
    ("asset_crear", todas(CREAR, ASSET)),
    ("asset_editar", todas(EDITAR, ASSET)),
    ("asset_estados", o(todas(r"(estado|estados|estatus|significa)", ASSET), alguna("en stock", "asignado", "en reparacion"))),
    ("catalogo_tipos", alguna("serializado", "seriado", "serialized", "quantity", "por cantidad", "tipo de seguimiento",
                              "seguimiento", "diferencia")),
    ("catalogo_crear", todas(CREAR, CATALOGO)),
    ("catalogo_archivar", todas(r"(archiv\w*)", CATALOGO)),
    ("catalogo_eliminar", todas(ELIMINAR, CATALOGO)),
    ("stock_crear", todas(CREAR, STOCK)),
    ("stock_archivar", todas(r"(archiv\w*|elimin\w*|borr\w*)", STOCK)),
    ("ubicacion_eliminar", todas(ELIMINAR, UBICACION)),
    ("ubicacion_desactivar", todas(r"(desactiv\w*|inactiv\w*|activar|reactiv\w*)", UBICACION)),
    ("ubicacion_crear", todas(CREAR, UBICACION)),
    ("dashboard", alguna("dashboard", "tablero", "panel", "resumen", "indicadores", "metricas", "graficas")),
    ("buscar", alguna(r"busc\w*", r"filtr\w*", "encontrar", "encuentro", r"localiz\w*", "numero de serie")),
    ("roles_info", alguna("rol", "roles", "permiso", "permisos", "acceso", "privilegios")),
]

# Menús por tema: solo cuando se menciona la sección sin una acción
TEMAS = [
    ("tema_assets", alguna(ASSET)),
    ("tema_catalogo", alguna(CATALOGO)),
    ("tema_stocks", alguna(STOCK)),
    ("tema_ubicaciones", alguna(UBICACION)),
    ("tema_mantenimientos", alguna(MANTENIMIENTO)),
    ("tema_archivados", alguna(r"archiv\w*")),
]

# Acciones que solo aplican a Assets (se usan para detectar el conflicto con artículos Quantity)
ACCION_SOLO_ASSET = alguna(r"asign\w*", "devolver", r"devuelv\w*", "devolucion", r"prest\w*", "resguardo",
                           MANTENIMIENTO, "de baja")

# Sustantivos que hacen explícito el tema de la pregunta
SUSTANTIVO_DOMINIO = alguna(ASSET, STOCK, CATALOGO, UBICACION, MANTENIMIENTO, r"archiv\w*",
                            *ARTICULOS_TXT.values())


def coincide(patron: str, limpio: str) -> bool:
    return re.match(patron, limpio, re.IGNORECASE) is not None


def reactiva_inicial(limpio: str) -> Optional[str]:
    for nombre, patron in [("vacio", VACIO), ("despedida", DESPEDIDA), ("saludo", SALUDO), ("rol_declarar", ROL_DECLARAR)]:
        if coincide(patron, limpio):
            return nombre
    return None


def reactiva_final(limpio: str) -> Optional[str]:
    """Confirmaciones, agradecimiento y ayuda: solo si el dominio no resolvió la consulta."""
    if len(limpio.split()) <= MAX_PALABRAS_CONFIRMACION:
        if coincide(CONFIRM_NO, limpio):
            return "confirm_no"
        if coincide(CONFIRM_SI, limpio):
            return "confirm_si"
    if coincide(AGRADECIMIENTO, limpio):
        return "agradecimiento"
    if coincide(AYUDA, limpio):
        return "ayuda"
    return None


def detectar_dominio(limpio: str, candidatos: Optional[Iterable[str]] = None, con_temas: bool = False) -> Optional[str]:
    """Primera intención de dominio cuyo patrón coincide (orden del Avance 1)."""
    permitidas = set(candidatos) if candidatos is not None else None
    reglas = DOMINIO + (TEMAS if con_temas else [])
    for nombre, patron in reglas:
        if permitidas is not None and nombre not in permitidas:
            continue
        if coincide(patron, limpio):
            return nombre
    return None


def extraer_rol(limpio: str) -> Optional[str]:
    m = re.search(r"\b" + ROLES_TXT + r"\b", limpio)
    return SINONIMOS_ROL[m.group(1)] if m else None


def detectar_articulo(limpio: str) -> Optional[str]:
    for articulo, patron in ARTICULOS_TXT.items():
        if re.search(r"\b" + patron + r"\b", limpio):
            return articulo
    return None


def es_eliptica(limpio: str) -> bool:
    """Pregunta sin sustantivo del dominio, p. ej. «¿y cómo lo devuelvo?»."""
    return bool(limpio) and not coincide(SUSTANTIVO_DOMINIO, limpio)
