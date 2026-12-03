"""Pruebas del agente con percepción simulada (no requieren scikit-learn ni TensorFlow).

Ejecutar desde la raíz del repositorio:  python -m pytest pruebas/
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sermukai import cargar_base, reglas  # noqa: E402
from sermukai.agente import Agente, memoria_nueva  # noqa: E402
from sermukai.preprocesamiento import normalizar  # noqa: E402

BASE = cargar_base()

# Lo que "diría" el SVM para cada frase de prueba; lo demás es desconocido
SVM_SIMULADO = {
    "¿Cómo mando un radio a mantenimiento?": ("mantenimiento", 0.91),
    "¿Cómo le asigno esto a un guardia?": ("asignar_asset", 0.83),
    "¿Cómo le asigno una gorra a un guardia?": ("asignar_asset", 0.88),
    "¿Cómo se la asigno a un guardia?": ("asignar_asset", 0.80),
    "¿Cómo asigno un radio a un guardia?": ("asignar_asset", 0.90),
    "Te mando una foto, ¿qué artículo es?": ("clasificar_imagen", 0.86),
    "quiero clasificar una foto": ("clasificar_imagen", 0.75),
    "Ubicaciones": ("ubicaciones", 0.95),
    "Ya quedó reparado, ¿cómo lo regreso a stock?": ("mantenimiento", 0.70),
    "¿Cómo registro la entrega de este radio?": ("stock", 0.62),
    "hola, necesito ayuda con el sistema": ("saludo", 0.55),
    "¿Cuál es el precio del dólar hoy?": ("despedida", 0.21),   # baja confianza: no se cree
}


def texto_simulado(texto):
    return SVM_SIMULADO.get(texto, (None, 0.0))


def imagen_simulada(contenido):
    """La "foto" es un texto como b'gorra:0.91'."""
    articulo, conf = contenido.decode().split(":")
    return articulo, float(conf)


AGENTE = Agente(BASE, texto_simulado, imagen_simulada)


def turno(texto="", foto=None, rol=None, memoria=None):
    return AGENTE.atender(texto, foto.encode() if foto else None, rol, memoria or memoria_nueva())


# ---------------------------------------------------------------- Tabla 1 del documento
def test_texto_claro_sin_foto():
    r = turno("¿Cómo mando un radio a mantenimiento?", rol="operador")
    assert r["decision"]["intencion"] == "asset_mantenimiento"
    assert r["decision"]["capa"] == "deliberativa"
    assert r["plan"] and r["confirmacion"]


def test_foto_confiable_sin_accion():
    r = turno("", foto="gorra:0.91", rol="operador")
    assert r["percepcion"]["tipo"] == "Quantity"
    assert r["decision"]["regla"] == "registrar_articulo"
    assert r["decision"]["intencion"] == "stock_crear"
    assert "Parece una gorra (91%)" in r["respuesta"]


def test_foto_baja_confianza_no_adivina():
    r = turno("¿Qué artículo es este?", foto="gorra:0.35")
    assert r["decision"]["estado"] == "baja_confianza"
    assert r["decision"]["capa"] == "reactiva"
    assert r["plan"] == []


def test_conflicto_accion_asset_con_articulo_quantity():
    r = turno("¿Cómo le asigno esto a un guardia?", foto="gorra:0.91", rol="operador")
    assert r["decision"]["regla"] == "conflicto_quantity"
    assert r["decision"]["intencion"] == "stock_cantidad"
    assert "Quantity" in r["respuesta"]


def test_accion_asset_con_articulo_serialized():
    r = turno("¿Cómo le asigno esto a un guardia?", foto="radio:0.94", rol="operador")
    assert r["decision"]["intencion"] == "asset_asignar"
    assert any("Asignar" in paso for paso in r["plan"])


def test_guardian_bloquea_rol_insuficiente():
    r = turno("¿Cómo asigno un radio a un guardia?", rol="lector")
    assert r["decision"]["estado"] == "sin_permiso"
    assert r["decision"]["regla"] == "guardian_rol"
    assert r["plan"] == []
    assert "Lector" in r["respuesta"]


def test_texto_no_reconocido_usa_respaldo():
    r = turno("¿Cuál es el precio del dólar hoy?")
    assert r["decision"]["estado"] == "respaldo"


# ---------------------------------------------------------------- memoria y conversación
def test_pregunta_rol_una_sola_vez():
    mem = memoria_nueva()
    r1 = turno("¿Cómo asigno un radio a un guardia?", memoria=mem)
    assert r1["decision"]["estado"] == "pregunta_rol"
    r2 = turno("¿Cómo mando un radio a mantenimiento?", memoria=r1["memoria"])
    assert r2["decision"]["estado"] == "ok" and "Requiere rol" in r2["respuesta"]


def test_declarar_rol_con_pendiente():
    r1 = turno("¿Cómo asigno un radio a un guardia?")
    r2 = turno("Soy operador", memoria=r1["memoria"])
    assert r2["memoria"]["rol"] == "operador"
    assert "sí puedes" in r2["respuesta"]


def test_declarar_rol_insuficiente_con_pendiente():
    r1 = turno("¿Cómo asigno un radio a un guardia?")
    r2 = turno("soy lector", memoria=r1["memoria"])
    assert "requiere rol Operador" in r2["respuesta"]


def test_seguimiento_por_contexto():
    r1 = turno("¿Cómo asigno un radio a un guardia?", rol="operador")
    r2 = turno("¿Y cómo lo devuelvo?", memoria=r1["memoria"])
    assert r2["decision"]["intencion"] == "asset_devolver"
    assert r2["decision"]["via"] == "contexto"


def test_menu_de_tema_y_seguimiento():
    r1 = turno("Ubicaciones", rol="operador")
    assert r1["decision"]["intencion"] == "tema_ubicaciones" and r1["sugerencias"]
    r2 = turno("¿Cómo creo una nueva?", memoria=r1["memoria"])
    assert r2["decision"]["intencion"] == "ubicacion_crear"
    r3 = turno("¿Y para eliminarla?", rol="administrador", memoria=r2["memoria"])
    assert r3["decision"]["intencion"] == "ubicacion_eliminar"


def test_no_me_sirvio_amplia_detalle():
    r1 = turno("¿Cómo mando un radio a mantenimiento?", rol="operador")
    r2 = turno("No me sirvió", memoria=r1["memoria"])
    assert r2["respuesta"].startswith("Revisemos con más detalle")
    assert r2["memoria"]["pendiente"] is None


def test_si_me_sirvio():
    r1 = turno("¿Cómo mando un radio a mantenimiento?", rol="operador")
    r2 = turno("Sí, ya quedó", memoria=r1["memoria"])
    assert r2["decision"]["regla"] == "confirm_si"


def test_no_puedo_entrar_no_es_confirmacion():
    r = turno("no puedo entrar")
    assert r["decision"]["intencion"] == "sesion"


def test_articulo_mencionado_en_texto():
    r = turno("¿Cómo le asigno una gorra a un guardia?", rol="operador")
    assert r["decision"]["regla"] == "conflicto_quantity"


def test_articulo_recordado_en_memoria():
    r1 = turno("", foto="gorra:0.91", rol="operador")
    r2 = turno("¿Cómo se la asigno a un guardia?", memoria=r1["memoria"])
    assert r2["decision"]["regla"] == "conflicto_quantity"


def test_conflicto_serialized_en_stock():
    r = turno("¿Cómo registro la entrega de este radio?", rol="operador")
    assert r["decision"]["regla"] == "conflicto_serialized"
    assert r["decision"]["intencion"] == "asset_asignar"


def test_subaccion_dentro_de_familia():
    r = turno("Ya quedó reparado, ¿cómo lo regreso a stock?", rol="operador")
    assert r["decision"]["intencion"] == "mant_completar"
    assert r["decision"]["via"] == "svm+patron"


def test_clasificar_sin_foto_pide_foto():
    r = turno("quiero clasificar una foto")
    assert r["decision"]["regla"] == "pedir_foto"


def test_foto_con_pregunta_de_clasificacion():
    r = turno("Te mando una foto, ¿qué artículo es?", foto="radio:0.88", rol="operador")
    assert r["decision"]["intencion"] == "asset_crear"
    assert r["percepcion"]["tipo"] == "Serialized"


def test_vacio_y_saludos():
    assert turno("   ")["decision"]["estado"] == "vacio"
    assert turno("Hola")["decision"]["regla"] == "saludo"
    assert turno("hola, necesito ayuda con el sistema")["decision"]["regla"] == "saludo"
    assert turno("hasta luego")["decision"]["regla"] == "despedida"
    assert turno("gracias")["decision"]["regla"] == "agradecimiento"


def test_sin_percepcion_funciona_con_reglas():
    """Respaldo local de Streamlit: sin SVM ni foto, solo patrones del Avance 1."""
    local = Agente(BASE)
    r = local.atender("¿Cómo asigno un radio a un guardia?", None, "operador", memoria_nueva())
    assert r["decision"]["intencion"] == "asset_asignar"
    assert r["decision"]["via"] == "patron_a1"


# ---------------------------------------------------------------- base de conocimiento
def test_preguntas_canonicas_se_reconocen():
    """Cada sugerencia que muestra la interfaz debe llevar a su propia intención."""
    for nombre, info in BASE["intenciones"].items():
        esperado = reglas.detectar_dominio(normalizar(info["pregunta"]), con_temas=True)
        assert esperado == nombre, f"{nombre}: «{info['pregunta']}» → {esperado}"


def test_base_consistente():
    intenciones = BASE["intenciones"]
    nombres_regla = {n for n, _ in reglas.DOMINIO} | {n for n, _ in reglas.TEMAS}
    assert set(intenciones) == nombres_regla
    for nombre, info in intenciones.items():
        assert info["rol_minimo"] in (None, "lector", "operador", "administrador"), nombre
        for s in info["siguientes"]:
            assert s in intenciones, f"{nombre} → {s}"
    for familia, datos in BASE["familias"].items():
        assert datos["por_defecto"] in intenciones, familia
        for s in datos["subacciones"]:
            assert s in intenciones, f"{familia} → {s}"


def test_seguimiento_desde_mantenimiento():
    """Después de hablar de mantenimiento, «¿y cómo lo devuelvo?» se refiere al activo."""
    r1 = turno("¿Cómo mando un radio a mantenimiento?", rol="operador")
    r2 = turno("¿Y cómo lo devuelvo?", memoria=r1["memoria"])
    assert r2["decision"]["intencion"] == "asset_devolver"
