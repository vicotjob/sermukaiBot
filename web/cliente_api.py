"""Cliente HTTP de la API de SermukaiBot, con tiempo máximo de espera y errores legibles."""
from __future__ import annotations

import json

import requests


class ErrorAPI(Exception):
    """codigo=None: no hubo conexión (API apagada, túnel caído o timeout)."""

    def __init__(self, mensaje: str, codigo: int | None = None):
        super().__init__(mensaje)
        self.mensaje, self.codigo = mensaje, codigo

    @property
    def usar_respaldo(self) -> bool:
        """Sin conexión, error del servidor o modelo de imagen no disponible → reglas locales."""
        return self.codigo is None or self.codigo >= 500


class ClienteAPI:
    def __init__(self, url: str, timeout: float = 30):
        self.url = url.rstrip("/")
        self.timeout = timeout

    def _solicitud(self, metodo, ruta, **kwargs):
        try:
            r = requests.request(metodo, f"{self.url}{ruta}", timeout=self.timeout, **kwargs)
        except requests.Timeout:
            raise ErrorAPI("La API tardó demasiado en responder.")
        except requests.RequestException:
            raise ErrorAPI("No hay conexión con la API.")
        try:
            cuerpo = r.json()
        except ValueError:
            raise ErrorAPI(f"Respuesta inesperada de la API (HTTP {r.status_code}).", r.status_code)
        if r.status_code != 200 or not cuerpo.get("ok", False):
            raise ErrorAPI(cuerpo.get("error", f"Error HTTP {r.status_code}"), r.status_code)
        return cuerpo

    def salud(self) -> dict:
        return self._solicitud("GET", "/health")

    def agente(self, texto: str, rol: str, memoria: dict, foto: bytes | None = None,
               nombre_foto: str = "foto.jpg") -> dict:
        datos = {"texto": texto, "rol": rol, "memoria": json.dumps(memoria)}
        archivos = {"foto": (nombre_foto, foto, "image/jpeg")} if foto else None
        return self._solicitud("POST", "/agent", data=datos, files=archivos)
