"""API REST de SermukaiBot (Flask).

Endpoints:
    GET  /health          estado del servicio, modelos cargados y métricas de operación
    POST /chatbot         JSON {"mensaje": "..."}            → intención y respuesta (solo texto)
    POST /predict-image   multipart: imagen                  → artículo, confianza, tipo y sección
    POST /agent           multipart: texto, foto, rol, memoria → respuesta completa del agente

Ejecutar desde la raíz del repositorio:
    python api/app.py              (puerto 5050; en macOS el 5000 lo ocupa AirPlay)
"""
from __future__ import annotations

import io
import json
import logging
import os
import sys
import threading
import time
import traceback
import uuid
from pathlib import Path

from flask import Flask, jsonify, request
from PIL import Image, UnidentifiedImageError
from werkzeug.exceptions import HTTPException

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sermukai import RUTA_MODELOS, cargar_base  # noqa: E402
from sermukai.agente import Agente, memoria_nueva  # noqa: E402

from monitoreo import Monitor  # noqa: E402

VERSION = "1.0"
LIMITE_MB = 5
EXTENSIONES = {"jpg", "jpeg", "png"}
MAX_TEXTO = 500
ROLES = {"", "lector", "operador", "administrador"}

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("sermukai")

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = LIMITE_MB * 1024 * 1024      # Flask responde 413 si se excede
app.json.ensure_ascii = False
monitor = Monitor()

# ============================================================
# Modelos: se cargan UNA vez al iniciar. Si faltan, la API arranca en modo degradado.
# ============================================================
BASE = cargar_base()
metadatos = {}
percibir_texto = percibir_imagen = None
try:
    from sermukai.percepcion_texto import PercepcionTexto
    percibir_texto = PercepcionTexto()
    metadatos = percibir_texto.metadatos
    log.info("Modelo de texto cargado")
except Exception as e:  # noqa: BLE001
    log.warning("Modelo de texto no disponible (%s): se usarán solo las reglas", e)
if os.environ.get("SERMUKAI_SIN_IMAGEN") != "1":
    try:
        from sermukai.percepcion_imagen import PercepcionImagen
        percibir_imagen = PercepcionImagen()
        metadatos = metadatos or percibir_imagen.metadatos
        log.info("Modelo de imagen cargado")
    except Exception as e:  # noqa: BLE001
        log.warning("Modelo de imagen no disponible (%s)", e)

_lock_imagen = threading.Lock()


def imagen_segura(contenido: bytes):
    with _lock_imagen:                      # TensorFlow: una inferencia a la vez
        return percibir_imagen(contenido)


agente = Agente(BASE, percibir_texto, imagen_segura if percibir_imagen else None,
                umbral_texto=metadatos.get("umbral_texto", 0.40),
                umbral_imagen=metadatos.get("umbral_imagen", 0.60))


# ============================================================
# Utilidades
# ============================================================
class ErrorSolicitud(Exception):
    def __init__(self, codigo: int, mensaje: str):
        super().__init__(mensaje)
        self.codigo, self.mensaje = codigo, mensaje


def nuevo_id():
    return uuid.uuid4().hex[:8]


def respuesta_error(codigo, mensaje, id_, endpoint, t0, con_foto=False, detalle=None):
    monitor.registrar(id_, endpoint, codigo, (time.perf_counter() - t0) * 1000, con_foto, error=detalle or mensaje)
    return jsonify({"ok": False, "error": mensaje, "id": id_}), codigo


def leer_foto(campo: str):
    """Valida y devuelve los bytes de la foto (o None si no se envió). Nunca la escribe a disco."""
    archivo = request.files.get(campo)
    if archivo is None or not archivo.filename:
        return None
    nombre = archivo.filename.lower()
    if "." not in nombre or nombre.rsplit(".", 1)[1] not in EXTENSIONES:
        raise ErrorSolicitud(415, "Formato no permitido. Usa una foto JPG o PNG.")
    contenido = archivo.read()
    try:
        img = Image.open(io.BytesIO(contenido))
        img.verify()
    except (UnidentifiedImageError, OSError, SyntaxError):
        raise ErrorSolicitud(415, "El archivo no es una imagen válida.")
    if percibir_imagen is None:
        raise ErrorSolicitud(503, "El reconocimiento de fotos no está disponible en este momento.")
    return contenido


def leer_texto(valor) -> str:
    texto = str(valor or "").strip()
    if len(texto) > MAX_TEXTO:
        raise ErrorSolicitud(400, f"El mensaje supera {MAX_TEXTO} caracteres.")
    return texto


# ============================================================
# Endpoints
# ============================================================
@app.get("/health")
def health():
    return jsonify({"ok": True, "servicio": "sermukaibot-api", "version": VERSION,
                    "modelos": {"texto": percibir_texto is not None, "imagen": percibir_imagen is not None},
                    "umbrales": {"texto": agente.umbral_texto, "imagen": agente.umbral_imagen},
                    "metricas": monitor.resumen()})


@app.post("/chatbot")
def chatbot():
    id_, t0 = nuevo_id(), time.perf_counter()
    try:
        datos = request.get_json(silent=True) or {}
        mensaje = leer_texto(datos.get("mensaje"))
        if not mensaje:
            raise ErrorSolicitud(400, "El campo 'mensaje' no puede estar vacío.")
        r = agente.atender(mensaje, None, None, memoria_nueva())
    except ErrorSolicitud as e:
        return respuesta_error(e.codigo, e.mensaje, id_, "/chatbot", t0)
    ms = (time.perf_counter() - t0) * 1000
    monitor.registrar(id_, "/chatbot", 200, ms, resultado=r)
    return jsonify({"ok": True, "id": id_, "intencion": r["percepcion"]["familia"],
                    "confianza": r["percepcion"]["conf_texto"], "intencion_final": r["decision"]["intencion"],
                    "respuesta": r["respuesta"], "plan": r["plan"], "tiempo_ms": round(ms, 1)})


@app.post("/predict-image")
def predict_image():
    id_, t0 = nuevo_id(), time.perf_counter()
    try:
        contenido = leer_foto("imagen")
        if contenido is None:
            raise ErrorSolicitud(400, "Falta el campo 'imagen' en la solicitud.")
        articulo, conf = imagen_segura(contenido)
    except ErrorSolicitud as e:
        return respuesta_error(e.codigo, e.mensaje, id_, "/predict-image", t0, con_foto=True)
    ms = (time.perf_counter() - t0) * 1000
    tipo = BASE["articulos"][articulo]["tipo"]
    confiable = conf >= agente.umbral_imagen
    monitor.registrar(id_, "/predict-image", 200, ms, con_foto=True,
                      resultado={"percepcion": {"articulo": articulo, "conf_imagen": round(conf, 3)},
                                 "decision": {"estado": "ok" if confiable else "baja_confianza"}})
    return jsonify({"ok": True, "id": id_, "articulo": articulo, "confianza": round(conf, 3), "confiable": confiable,
                    "tipo": tipo, "seccion": BASE["secciones"][tipo], "tiempo_ms": round(ms, 1)})


@app.post("/agent")
def agent():
    id_, t0 = nuevo_id(), time.perf_counter()
    con_foto = False
    try:
        if request.is_json:
            datos, foto = request.get_json(silent=True) or {}, None
        else:
            datos, foto = request.form, leer_foto("foto")
        con_foto = foto is not None
        texto = leer_texto(datos.get("texto"))
        rol = str(datos.get("rol") or "").lower()
        if rol not in ROLES:
            raise ErrorSolicitud(400, "Rol no válido. Usa lector, operador o administrador.")
        memoria = datos.get("memoria") or {}
        if isinstance(memoria, str):
            try:
                memoria = json.loads(memoria) if memoria.strip() else {}
            except json.JSONDecodeError:
                raise ErrorSolicitud(400, "El campo 'memoria' no es un JSON válido.")
        if not isinstance(memoria, dict):
            raise ErrorSolicitud(400, "El campo 'memoria' debe ser un objeto JSON.")
        if not texto and not con_foto:
            raise ErrorSolicitud(400, "Escribe un mensaje o adjunta una foto.")
        r = agente.atender(texto, foto, rol or None, memoria)
    except ErrorSolicitud as e:
        return respuesta_error(e.codigo, e.mensaje, id_, "/agent", t0, con_foto)
    ms = (time.perf_counter() - t0) * 1000
    r["decision"]["latencia_ms"] = round(ms, 1)
    monitor.registrar(id_, "/agent", 200, ms, con_foto, resultado=r)
    return jsonify({**r, "id": id_})


# ============================================================
# Manejo de errores
# ============================================================
@app.errorhandler(413)
def demasiado_grande(e):
    return respuesta_error(413, f"El archivo supera el límite de {LIMITE_MB} MB.", nuevo_id(),
                           request.path, time.perf_counter(), con_foto=True)


@app.errorhandler(HTTPException)
def error_http(e):
    return respuesta_error(e.code, e.description or e.name, nuevo_id(), request.path, time.perf_counter())


@app.errorhandler(Exception)
def error_interno(e):
    id_ = nuevo_id()
    log.error("%s error interno en %s\n%s", id_, request.path, traceback.format_exc())
    return respuesta_error(500, "Ocurrió un error interno. Intenta de nuevo; si persiste, avisa al administrador.",
                           id_, request.path, time.perf_counter(), detalle=f"{type(e).__name__}: {e}")


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", 5050)), threaded=True)
