"""Pruebas de la API con el cliente de pruebas de Flask y percepción simulada.

No cargan TensorFlow (SERMUKAI_SIN_IMAGEN=1) ni requieren los modelos exportados.
Ejecutar desde la raíz del repositorio:  python -m pytest pruebas/
"""
import importlib.util
import io
import json
import os
import sys
from pathlib import Path

import pytest

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(RAIZ / "api"))
os.environ["SERMUKAI_SIN_IMAGEN"] = "1"

pytest.importorskip("flask")
from PIL import Image  # noqa: E402

from monitoreo import Monitor  # noqa: E402
from sermukai.agente import Agente  # noqa: E402

spec = importlib.util.spec_from_file_location("api_sermukai", RAIZ / "api" / "app.py")
api = importlib.util.module_from_spec(spec)
spec.loader.exec_module(api)


def foto_png(color=(120, 120, 120)):
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), color).save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture
def cliente(tmp_path):
    """Imagen simulada: el color rojo de la foto decide el artículo y la confianza."""
    def imagen(contenido):
        r = Image.open(io.BytesIO(contenido)).convert("RGB").getpixel((0, 0))[0]
        return ("gorra", 0.91) if r > 200 else ("radio", 0.94) if r > 100 else ("botas", 0.30)

    def texto(t):
        return {"¿Cómo le asigno esto a un guardia?": ("asignar_asset", 0.85)}.get(t, (None, 0.0))

    api.percibir_imagen = imagen
    api.agente = Agente(api.BASE, texto, api.imagen_segura)
    api.monitor = Monitor(tmp_path / "api.log")
    return api.app.test_client()


def test_health(cliente):
    r = cliente.get("/health")
    assert r.status_code == 200 and r.json["ok"]
    assert "metricas" in r.json


def test_agent_texto(cliente):
    r = cliente.post("/agent", data={"texto": "¿Cómo creo un nuevo Asset?", "rol": "operador"})
    assert r.status_code == 200
    assert r.json["decision"]["intencion"] == "asset_crear"
    assert r.json["memoria"]["tema"] == "assets"


def test_agent_memoria_viaja(cliente):
    r1 = cliente.post("/agent", data={"texto": "¿Cómo asigno un radio a un guardia?", "rol": "operador"})
    r2 = cliente.post("/agent", data={"texto": "¿Y cómo lo devuelvo?", "memoria": json.dumps(r1.json["memoria"])})
    assert r2.json["decision"]["intencion"] == "asset_devolver"


def test_agent_json_sin_foto(cliente):
    r = cliente.post("/agent", json={"texto": "hola"})
    assert r.status_code == 200 and r.json["decision"]["regla"] == "saludo"


def test_agent_conflicto_con_foto(cliente):
    datos = {"texto": "¿Cómo le asigno esto a un guardia?", "rol": "operador",
             "foto": (io.BytesIO(foto_png((250, 0, 0))), "gorra.png")}
    r = cliente.post("/agent", data=datos, content_type="multipart/form-data")
    assert r.status_code == 200
    assert r.json["decision"]["regla"] == "conflicto_quantity"


def test_predict_image(cliente):
    r = cliente.post("/predict-image", data={"imagen": (io.BytesIO(foto_png((150, 0, 0))), "radio.jpg")},
                     content_type="multipart/form-data")
    assert r.status_code == 200
    assert r.json["articulo"] == "radio" and r.json["tipo"] == "Serialized" and r.json["confiable"]


def test_predict_image_baja_confianza(cliente):
    r = cliente.post("/predict-image", data={"imagen": (io.BytesIO(foto_png((10, 0, 0))), "x.png")},
                     content_type="multipart/form-data")
    assert r.status_code == 200 and not r.json["confiable"]


def test_chatbot(cliente):
    r = cliente.post("/chatbot", json={"mensaje": "¿Cómo exporto la tabla a Excel?"})
    assert r.status_code == 200 and r.json["intencion_final"] == "exportar"


# ---------------------------------------------------------------- errores
def test_400_sin_texto_ni_foto(cliente):
    r = cliente.post("/agent", data={"texto": "  "})
    assert r.status_code == 400 and not r.json["ok"] and r.json["id"]


def test_400_texto_largo(cliente):
    assert cliente.post("/agent", data={"texto": "a" * 501}).status_code == 400


def test_400_memoria_invalida(cliente):
    assert cliente.post("/agent", data={"texto": "hola", "memoria": "{no es json"}).status_code == 400


def test_400_rol_invalido(cliente):
    assert cliente.post("/agent", data={"texto": "hola", "rol": "jefe"}).status_code == 400


def test_415_extension(cliente):
    r = cliente.post("/agent", data={"texto": "x", "foto": (io.BytesIO(b"%PDF-1.4"), "doc.pdf")},
                     content_type="multipart/form-data")
    assert r.status_code == 415


def test_415_pdf_renombrado(cliente):
    r = cliente.post("/predict-image", data={"imagen": (io.BytesIO(b"%PDF-1.4 no es imagen"), "foto.jpg")},
                     content_type="multipart/form-data")
    assert r.status_code == 415


def test_413_archivo_grande(cliente):
    grande = io.BytesIO(b"0" * (6 * 1024 * 1024))
    r = cliente.post("/predict-image", data={"imagen": (grande, "grande.jpg")}, content_type="multipart/form-data")
    assert r.status_code == 413 and not r.json["ok"]


def test_404_json(cliente):
    r = cliente.get("/no-existe")
    assert r.status_code == 404 and not r.json["ok"]


def test_monitoreo_cuenta(cliente):
    cliente.post("/agent", data={"texto": "¿Cómo creo un nuevo Asset?"})
    cliente.post("/agent", data={"texto": ""})
    m = cliente.get("/health").json["metricas"]
    assert m["solicitudes"] >= 2 and m["errores"] >= 1
    assert m["latencia_texto"]["n"] >= 1
