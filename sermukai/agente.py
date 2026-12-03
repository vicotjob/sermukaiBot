"""Agente híbrido de SermukaiBot.

Ciclo de cada turno:
    percibir (texto + foto) → capa reactiva → capa deliberativa (planificador)
    → guardián de permisos → respuesta → memoria y registro de decisión

La percepción se inyecta como funciones, así el agente se prueba sin modelos:
    percibir_texto(texto)   -> (familia | None, confianza)
    percibir_imagen(bytes)  -> (articulo, confianza)
Si alguna es None (p. ej. el respaldo local de Streamlit), esa percepción se omite.
"""
from __future__ import annotations

import time
from typing import Callable, Optional

from . import guardian, planificador, reglas
from .preprocesamiento import normalizar

MEMORIA_INICIAL = {"tema": None, "rol": None, "pendiente": None, "ultimo_articulo": None, "rol_preguntado": False}


def memoria_nueva() -> dict:
    return dict(MEMORIA_INICIAL)


class Agente:
    def __init__(self, base: dict, percibir_texto: Optional[Callable] = None,
                 percibir_imagen: Optional[Callable] = None, umbral_texto: float = 0.40,
                 umbral_imagen: float = 0.60):
        self.base = base
        self.percibir_texto = percibir_texto
        self.percibir_imagen = percibir_imagen
        self.umbral_texto = umbral_texto
        self.umbral_imagen = umbral_imagen

    # ------------------------------------------------------------------ API pública
    def atender(self, texto: str = "", imagen: Optional[bytes] = None, rol: Optional[str] = None,
                memoria: Optional[dict] = None) -> dict:
        inicio = time.perf_counter()
        mem = {**MEMORIA_INICIAL, **(memoria or {})}
        if rol in self.base["roles"]["nivel"]:
            mem["rol"] = rol
        texto = texto or ""
        limpio = normalizar(texto)

        # 1 · Percepción
        familia, conf_texto = (None, 0.0)
        if limpio and self.percibir_texto:
            familia, conf_texto = self.percibir_texto(texto)
        articulo_img, conf_img = (None, None)
        if imagen is not None and self.percibir_imagen:
            articulo_img, conf_img = self.percibir_imagen(imagen)
        percepcion = {"familia": familia, "conf_texto": round(float(conf_texto), 3),
                      "articulo": articulo_img, "conf_imagen": None if conf_img is None else round(float(conf_img), 3),
                      "tipo": None, "intencion": None}

        r = self._decidir(texto, limpio, imagen, familia, conf_texto, articulo_img, conf_img, mem)

        percepcion["intencion"] = r.get("intencion")
        if r.get("articulo"):
            percepcion["tipo"] = self.base["articulos"][r["articulo"]]["tipo"]
        decision = {"capa": r["capa"], "regla": r["regla"], "via": r.get("via"), "estado": r["estado"],
                    "intencion": r.get("intencion"), "latencia_ms": round((time.perf_counter() - inicio) * 1000, 1)}
        return {"ok": True, "respuesta": r["respuesta"], "plan": r.get("plan", []),
                "sugerencias": r.get("sugerencias", []), "confirmacion": r.get("confirmacion", False),
                "percepcion": percepcion, "decision": decision, "memoria": mem}

    # ------------------------------------------------------------------ decisión
    def _decidir(self, texto, limpio, imagen, familia, conf_texto, articulo_img, conf_img, mem):
        msj = self.base["mensajes"]
        hay_foto = imagen is not None and articulo_img is not None

        # 2 · Capa reactiva
        if not limpio and imagen is None:
            return self._reactiva("vacio", msj["vacio"], estado="vacio")

        if hay_foto and conf_img < self.umbral_imagen:
            nombre = self.base["articulos"][articulo_img]["nombre"]
            return self._reactiva("umbral_imagen", msj["foto_baja_confianza"].format(
                articulo=nombre, confianza=f"{conf_img:.0%}"), estado="baja_confianza")

        inicial = reglas.reactiva_inicial(limpio) if not hay_foto else None
        if inicial == "despedida":
            mem["pendiente"] = None
            return self._reactiva("despedida", msj["despedida"])
        if inicial == "saludo":
            return self._conversacion("saludo", mem)
        if inicial == "rol_declarar":
            return self._declarar_rol(limpio, mem)

        # Respuestas cortas de confirmación («no me sirvió», «sí, ya quedó») antes que el SVM,
        # siempre que no sean una consulta de dominio («no puedo entrar»)
        if not hay_foto and reglas.detectar_dominio(limpio) is None:
            corta = reglas.reactiva_final(limpio)
            if corta in ("confirm_no", "confirm_si"):
                return self._conversacion(corta, mem)

        # 3 · Capa deliberativa
        articulo_txt = reglas.detectar_articulo(limpio)
        articulo_ctx = articulo_img if hay_foto else articulo_txt
        intencion, via = planificador.resolver_intencion(
            limpio, familia, conf_texto, self.umbral_texto, mem, articulo_ctx, self.base)

        if not hay_foto and (intencion is None or (via == "svm" and intencion in planificador.FAMILIAS_CONVERSACION)):
            final = intencion if via == "svm" else reglas.reactiva_final(limpio)
            if final:
                return self._conversacion(final, mem)
            tema = reglas.detectar_dominio(limpio, candidatos=[t for t, _ in reglas.TEMAS], con_temas=True)
            if tema:
                intencion, via = tema, "patron_a1"

        if intencion == "clasificar_imagen" and not hay_foto:
            return self._reactiva("pedir_foto", msj["pedir_foto"], estado="ok")
        if intencion is None and not hay_foto:
            return self._reactiva("respaldo", msj["respaldo"], estado="respaldo")

        # Artículo: foto > mención en el texto > memoria (solo en preguntas elípticas)
        articulo = articulo_img if hay_foto else articulo_txt
        if articulo is None and reglas.es_eliptica(limpio) and intencion in (
                set(self.base["acciones_de_asset"]) | set(self.base["acciones_de_stock"])):
            articulo = mem.get("ultimo_articulo")

        intencion_final, regla, aviso = planificador.ajustar_por_articulo(intencion, articulo, self.base, limpio)
        return self._planear(intencion_final, via, regla, aviso, articulo, hay_foto, conf_img, mem)

    def _planear(self, intencion, via, regla, aviso, articulo, hay_foto, conf_img, mem):
        info = self.base["intenciones"][intencion]
        msj = self.base["mensajes"]
        partes = []
        if hay_foto:
            tipo = self.base["articulos"][articulo]["tipo"]
            partes.append(msj["foto_identificada"].format(
                nombre=self.base["articulos"][articulo]["nombre"], confianza=f"{conf_img:.0%}",
                tipo=tipo, seccion=self.base["secciones"][tipo]))
        if aviso:
            partes.append(aviso)
        partes.append(info["resumen"])
        plan = list(info["plan"])
        sugerencias = planificador.sugerencias(intencion, self.base)

        estado_rol, nota = guardian.verificar(info["rol_minimo"], mem["rol"], mem["rol_preguntado"], self.base)
        estado = "ok"
        if estado_rol == guardian.INSUFICIENTE:
            partes = partes[:-1] + [nota]       # el guardián sustituye el plan por una recomendación
            plan, estado = [], "sin_permiso"
            sugerencias = [self.base["intenciones"]["roles_info"]["pregunta"]]
        elif nota:
            partes.append(nota)
            if estado_rol == guardian.PREGUNTAR:
                mem["rol_preguntado"] = True
                estado = "pregunta_rol"

        mem["tema"] = info["tema"] or mem["tema"]
        mem["pendiente"] = intencion if info.get("detalle") else None
        if articulo:
            mem["ultimo_articulo"] = articulo
        regla_final = regla or ("guardian_rol" if estado == "sin_permiso" else via)
        return {"capa": "deliberativa", "regla": regla_final, "via": via, "estado": estado, "intencion": intencion,
                "articulo": articulo, "respuesta": "\n\n".join(partes), "plan": plan, "sugerencias": sugerencias,
                "confirmacion": bool(info.get("detalle")) and estado in ("ok", "requiere_rol")}

    # ------------------------------------------------------------------ casos reactivos
    def _reactiva(self, regla, respuesta, estado="ok", sugerencias=None):
        return {"capa": "reactiva", "regla": regla, "estado": estado, "intencion": regla,
                "respuesta": respuesta, "plan": [], "sugerencias": sugerencias or []}

    def _declarar_rol(self, limpio, mem):
        msj = self.base["mensajes"]
        mem["rol"] = reglas.extraer_rol(limpio)
        partes = [msj["rol_declarado"], self.base["roles"]["resumen"][mem["rol"]]]
        confirmacion = False
        pendiente = mem.get("pendiente")
        if pendiente:
            info = self.base["intenciones"][pendiente]
            estado_rol, nota = guardian.verificar(info["rol_minimo"], mem["rol"], True, self.base)
            partes.append(nota if estado_rol == guardian.INSUFICIENTE else msj["rol_pendiente_ok"])
            confirmacion = estado_rol != guardian.INSUFICIENTE
        r = self._reactiva("rol_declarar", "\n\n".join(partes))
        r["confirmacion"] = confirmacion
        return r

    def _conversacion(self, nombre, mem):
        msj = self.base["mensajes"]
        if nombre == "confirm_no":
            pendiente = mem.get("pendiente")
            mem["pendiente"] = None
            if pendiente and self.base["intenciones"][pendiente].get("detalle"):
                texto = msj["confirm_no_prefijo"] + self.base["intenciones"][pendiente]["detalle"] + msj["confirm_no_cierre"]
                return self._reactiva("confirm_no", texto)
            return self._reactiva("confirm_no", msj["confirm_no_sin_pendiente"])
        if nombre == "confirm_si":
            mem["pendiente"] = None
            return self._reactiva("confirm_si", msj["confirm_si"])
        if nombre == "saludo":
            iniciales = [self.base["intenciones"][i]["pregunta"] for i in ("catalogo_tipos", "asset_asignar", "stock_cantidad")]
            return self._reactiva("saludo", msj["bienvenida"], sugerencias=iniciales)
        if nombre == "despedida":
            mem["pendiente"] = None
            return self._reactiva("despedida", msj["despedida"])
        if nombre == "agradecimiento":
            mem["pendiente"] = None
            return self._reactiva("agradecimiento", msj["agradecimiento"])
        return self._reactiva("ayuda", msj["ayuda"])
