"""Monitoreo básico de la API: bitácora JSON por solicitud y contadores en memoria.

Por privacidad, la bitácora NO guarda el texto del usuario ni la imagen: solo el resultado
de la percepción, la decisión del agente y datos técnicos (latencia, código HTTP).
"""
from __future__ import annotations

import json
import threading
import time
from collections import Counter, deque
from datetime import datetime
from pathlib import Path

RUTA_LOG = Path(__file__).resolve().parent / "api.log"


class Monitor:
    def __init__(self, ruta_log: Path = RUTA_LOG, recientes: int = 100):
        self.ruta_log = ruta_log
        self.inicio = time.time()
        self.lock = threading.Lock()
        self.total = 0
        self.por_endpoint = Counter()
        self.codigos = Counter()
        self.estados = Counter()
        self.latencias = {"texto": deque(maxlen=500), "foto": deque(maxlen=500)}
        self.recientes = deque(maxlen=recientes)

    def registrar(self, id_: str, endpoint: str, codigo: int, latencia_ms: float, con_foto: bool = False,
                  resultado: dict | None = None, error: str | None = None):
        evento = {"id": id_, "hora": datetime.now().isoformat(timespec="seconds"), "endpoint": endpoint,
                  "codigo": codigo, "latencia_ms": round(latencia_ms, 1), "con_foto": con_foto}
        if resultado:
            p, d = resultado.get("percepcion", {}), resultado.get("decision", {})
            evento.update(familia=p.get("familia"), conf_texto=p.get("conf_texto"), articulo=p.get("articulo"),
                          conf_imagen=p.get("conf_imagen"), intencion=d.get("intencion"), capa=d.get("capa"),
                          regla=d.get("regla"), estado=d.get("estado"))
        if error:
            evento["error"] = error
        with self.lock:
            self.total += 1
            self.por_endpoint[endpoint] += 1
            self.codigos[codigo] += 1
            if evento.get("estado"):
                self.estados[evento["estado"]] += 1
            if codigo == 200:
                self.latencias["foto" if con_foto else "texto"].append(latencia_ms)
            self.recientes.append(evento)
            with open(self.ruta_log, "a", encoding="utf-8") as f:
                f.write(json.dumps(evento, ensure_ascii=False) + "\n")
        return evento

    @staticmethod
    def _resumen(valores):
        if not valores:
            return {"n": 0, "promedio_ms": None, "p95_ms": None}
        orden = sorted(valores)
        return {"n": len(orden), "promedio_ms": round(sum(orden) / len(orden), 1),
                "p95_ms": round(orden[min(len(orden) - 1, int(0.95 * len(orden)))], 1)}

    def resumen(self):
        with self.lock:
            errores = sum(n for c, n in self.codigos.items() if c >= 400)
            atendidas = sum(self.estados.values())
            tasa = (lambda k: round(self.estados[k] / atendidas, 3) if atendidas else 0.0)
            return {
                "activo_desde": datetime.fromtimestamp(self.inicio).isoformat(timespec="seconds"),
                "uptime_s": round(time.time() - self.inicio),
                "solicitudes": self.total,
                "errores": errores,
                "tasa_error": round(errores / self.total, 3) if self.total else 0.0,
                "por_endpoint": dict(self.por_endpoint),
                "codigos": {str(k): v for k, v in self.codigos.items()},
                "estados": dict(self.estados),
                "tasa_respaldo": tasa("respaldo"),
                "tasa_baja_confianza": tasa("baja_confianza"),
                "tasa_sin_permiso": tasa("sin_permiso"),
                "latencia_texto": self._resumen(self.latencias["texto"]),
                "latencia_foto": self._resumen(self.latencias["foto"]),
                "recientes": list(self.recientes)[-50:],
            }
