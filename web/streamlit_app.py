"""SermukaiBot · interfaz web (Streamlit).

La app no ejecuta modelos: envía texto, foto, rol y memoria a la API (/agent) y presenta la
respuesta del agente. Si la API no responde, usa el respaldo local con las reglas del Avance 1.

Local:  streamlit run web/streamlit_app.py   (API_URL en .streamlit/secrets.toml o variable de entorno)
"""
from __future__ import annotations

import os
from datetime import datetime

import pandas as pd
import streamlit as st

import respaldo_local
from cliente_api import ClienteAPI, ErrorAPI

st.set_page_config(page_title="SermukaiBot", page_icon="📦", layout="wide")


def leer_api_url():
    try:
        if "API_URL" in st.secrets:
            return st.secrets["API_URL"]
    except Exception:  # noqa: BLE001 - no hay secrets.toml
        pass
    return os.environ.get("API_URL", "http://localhost:5050")


API = ClienteAPI(leer_api_url())
ROLES = {"Sin especificar": "", "Lector": "lector", "Operador": "operador", "Administrador": "administrador"}
ETIQUETA_ESTADO = {"ok": "✅ ok", "respaldo": "↩️ respaldo", "baja_confianza": "📷 baja confianza",
                   "sin_permiso": "🛡️ sin permiso", "pregunta_rol": "❓ pregunta rol", "vacio": "· vacío"}

# ---------------------------------------------------------------- estado de sesión
ss = st.session_state
ss.setdefault("mensajes", [])
ss.setdefault("memoria", {})
ss.setdefault("registro", [])
ss.setdefault("foto_key", 0)
ss.setdefault("pendiente", None)      # texto de un botón de sugerencia


@st.cache_data(ttl=15, show_spinner=False)
def estado_api(_url):
    try:
        return API.salud()
    except ErrorAPI as e:
        return {"ok": False, "error": e.mensaje}


def reiniciar():
    ss.mensajes, ss.memoria, ss.registro, ss.pendiente = [], {}, [], None
    ss.foto_key += 1


# ---------------------------------------------------------------- barra lateral
with st.sidebar:
    st.title("📦 SermukaiBot")
    st.caption("Asistente de la plataforma de inventario")
    etiqueta_rol = st.selectbox("Tu rol en la plataforma", list(ROLES), help=(
        "El asistente ajusta sus respuestas a lo que tu rol puede hacer. "
        "También puedes decirlo en el chat («soy operador»)."))
    rol = ROLES[etiqueta_rol]
    if not rol and ss.memoria.get("rol"):
        st.caption(f"Rol indicado en el chat: **{ss.memoria['rol'].capitalize()}**")

    salud = estado_api(API.url)
    if salud.get("ok"):
        m = salud["modelos"]
        st.success("API en línea", icon="🟢")
        st.caption(f"Texto: {'SVM' if m['texto'] else 'solo reglas'} · Fotos: {'ResNet50' if m['imagen'] else 'no disponible'}")
    else:
        st.error("API fuera de línea: respondo con reglas locales y sin reconocer fotos.", icon="🔴")

    st.button("🔄 Reiniciar conversación", on_click=reiniciar, width="stretch")
    st.divider()
    st.caption("🔒 Las fotos se analizan en memoria y no se guardan. No fotografíes personas ni documentos. "
               "El asistente solo orienta: las acciones las haces tú en la plataforma.")


# ---------------------------------------------------------------- lógica del turno
def procesar(texto: str, foto: bytes | None, nombre_foto: str | None):
    ss.mensajes.append({"rol": "usuario", "texto": texto, "foto": foto})
    aviso = None
    try:
        r = API.agente(texto, rol, ss.memoria, foto, nombre_foto or "foto.jpg")
        r["decision"]["modo"] = "API"
    except ErrorAPI as e:
        if not e.usar_respaldo:
            ss.mensajes.append({"rol": "bot", "error": e.mensaje})
            ss.registro.append({"hora": datetime.now().strftime("%H:%M:%S"), "entrada": texto or "(foto)",
                                "modo": "API", "estado": f"error {e.codigo}", "detalle": e.mensaje})
            return
        aviso = f"{e.mensaje} Respondo con las reglas locales" + (" y sin analizar la foto." if foto else ".")
        if texto.strip():
            r = respaldo_local.responder(texto, rol, ss.memoria)
        else:
            ss.mensajes.append({"rol": "bot", "error": aviso})
            return
    ss.memoria = r["memoria"]
    ss.mensajes.append({"rol": "bot", "r": r, "aviso": aviso})
    d, p = r["decision"], r["percepcion"]
    ss.registro.append({
        "hora": datetime.now().strftime("%H:%M:%S"), "entrada": (texto or "") + (" 📷" if foto else ""),
        "modo": d.get("modo"), "capa": d["capa"], "regla": d["regla"], "vía": d.get("via"),
        "intención": d["intencion"], "familia SVM": p.get("familia"), "conf. texto": p.get("conf_texto"),
        "artículo": p.get("articulo"), "conf. foto": p.get("conf_imagen"), "tipo": p.get("tipo"),
        "rol": r["memoria"].get("rol"), "estado": ETIQUETA_ESTADO.get(d["estado"], d["estado"]),
        "latencia ms": d.get("latencia_ms")})


def mostrar_bot(m, ultimo: bool, i: int):
    if "error" in m:
        st.warning(m["error"], icon="⚠️")
        return
    r = m["r"]
    if m.get("aviso"):
        st.caption("⚠️ " + m["aviso"])
    p = r["percepcion"]
    if p.get("articulo") and p.get("conf_imagen") is not None:
        confiable = p.get("tipo") is not None
        st.markdown(f"`📷 {p['articulo']}` `{p['conf_imagen']:.0%}`" + (f" `{p['tipo']}`" if confiable else " `no confiable`"))
    st.markdown(r["respuesta"])
    if r["plan"]:
        st.markdown("\n".join(f"{n}. {paso}" for n, paso in enumerate(r["plan"], 1)))
    if not ultimo:
        return
    if r.get("confirmacion"):
        st.caption("¿Te sirvió la información?")
        c1, c2, _ = st.columns([1, 1, 6])
        if c1.button("👍 Sí", key=f"si{i}"):
            ss.pendiente = "Sí, me sirvió"
            st.rerun()
        if c2.button("👎 No", key=f"no{i}"):
            ss.pendiente = "No me sirvió"
            st.rerun()
    if r["sugerencias"]:
        cols = st.columns(min(3, len(r["sugerencias"])))
        for k, s in enumerate(r["sugerencias"][:3]):
            if cols[k].button(s, key=f"sug{i}_{k}", width="stretch"):
                ss.pendiente = s
                st.rerun()


# ---------------------------------------------------------------- pestañas
tab_chat, tab_registro, tab_monitoreo, tab_arquitectura = st.tabs(
    ["💬 Asistente", "🧭 Registro de decisiones", "📈 Monitoreo", "🧩 Arquitectura"])

with tab_chat:
    if not ss.mensajes:
        with st.chat_message("assistant", avatar="📦"):
            st.markdown("¡Hola! Pregúntame cómo hacer algo en la plataforma de inventario, o adjunta la foto "
                        "de un artículo (radio, uniforme, gorra, chaleco, botas o linterna) y te digo cómo registrarlo.")
    for i, m in enumerate(ss.mensajes):
        if m["rol"] == "usuario":
            with st.chat_message("user"):
                if m.get("foto"):
                    st.image(m["foto"], width=160)
                if m["texto"]:
                    st.markdown(m["texto"])
        else:
            with st.chat_message("assistant", avatar="📦"):
                mostrar_bot(m, ultimo=(i == len(ss.mensajes) - 1), i=i)

    with st.expander("📎 Adjuntar foto de un artículo"):
        modo = st.radio("Origen", ["Subir archivo", "Tomar foto"], horizontal=True, label_visibility="collapsed")
        if modo == "Subir archivo":
            archivo = st.file_uploader("Foto JPG o PNG (máx. 5 MB)", type=["jpg", "jpeg", "png"], key=f"up{ss.foto_key}")
        else:
            archivo = st.camera_input("Toma la foto con el artículo solo y buena luz", key=f"cam{ss.foto_key}")
        if archivo is not None:
            st.image(archivo, width=160, caption="Se enviará con tu siguiente mensaje")
            if st.button("Enviar solo la foto"):
                ss.pendiente = ""

    escrito = st.chat_input("Escribe tu duda, p. ej. «¿Cómo asigno un radio a un guardia?»")
    texto = escrito if escrito is not None else ss.pendiente
    if texto is not None:
        ss.pendiente = None
        foto = archivo.getvalue() if archivo is not None else None
        nombre = getattr(archivo, "name", "foto.jpg") if archivo is not None else None
        if texto.strip() or foto:
            with st.spinner("Pensando…"):
                procesar(texto.strip(), foto, nombre)
            ss.foto_key += 1                    # limpia el adjunto
        st.rerun()

with tab_registro:
    st.subheader("Registro de decisiones del agente")
    st.caption("Cada turno muestra qué percibió el agente, qué capa decidió (reactiva o deliberativa), "
               "con qué regla y el resultado. Sirve para auditar por qué respondió lo que respondió.")
    if ss.registro:
        df = pd.DataFrame(ss.registro)
        st.dataframe(df, hide_index=True, width="stretch")
        st.download_button("⬇️ Descargar CSV", df.to_csv(index=False).encode("utf-8-sig"),
                           "registro_decisiones.csv", "text/csv")
    else:
        st.info("Aún no hay decisiones. Escribe en la pestaña Asistente.")

with tab_monitoreo:
    st.subheader("Monitoreo de la API")
    if st.button("Actualizar"):
        estado_api.clear()
    salud = estado_api(API.url)
    if not salud.get("ok"):
        st.error(f"La API no responde: {salud.get('error')}")
    else:
        met = salud["metricas"]
        c = st.columns(4)
        c[0].metric("Solicitudes", met["solicitudes"])
        c[1].metric("Tasa de error", f"{met['tasa_error']:.0%}", help="Respuestas 4xx y 5xx")
        c[2].metric("Consultas no reconocidas", f"{met['tasa_respaldo']:.0%}", help="Respuestas de respaldo")
        c[3].metric("Fotos con baja confianza", f"{met['tasa_baja_confianza']:.0%}")
        c = st.columns(4)
        lt, lf = met["latencia_texto"], met["latencia_foto"]
        c[0].metric("Latencia texto (prom.)", f"{lt['promedio_ms']} ms" if lt["n"] else "—")
        c[1].metric("Latencia foto (prom.)", f"{lf['promedio_ms']} ms" if lf["n"] else "—")
        c[2].metric("Sin permiso", f"{met['tasa_sin_permiso']:.0%}")
        c[3].metric("Activa desde", met["activo_desde"][11:16])
        recientes = pd.DataFrame(met["recientes"])
        if not recientes.empty:
            st.markdown("**Latencia de las solicitudes recientes (ms)**")
            recientes["tipo"] = recientes["con_foto"].map({True: "con foto", False: "solo texto"})
            st.scatter_chart(recientes.reset_index().rename(columns={"index": "solicitud"}), x="solicitud", y="latencia_ms", color="tipo")
            if met["estados"]:
                st.markdown("**Resultados del agente**")
                st.bar_chart(pd.Series(met["estados"], name="solicitudes"))
            with st.expander("Últimos eventos de la bitácora"):
                st.dataframe(recientes.drop(columns=["tipo"]).iloc[::-1], hide_index=True, width="stretch")
        st.caption(f"Modelos: texto {'✅' if salud['modelos']['texto'] else '❌'} · imagen "
                   f"{'✅' if salud['modelos']['imagen'] else '❌'} · umbrales: texto {salud['umbrales']['texto']}, "
                   f"imagen {salud['umbrales']['imagen']}")

with tab_arquitectura:
    st.subheader("Arquitectura del agente híbrido")
    st.graphviz_chart("""digraph {
        rankdir=LR; node [shape=box, style="rounded,filled", fontname=Helvetica, fontsize=11];
        u  [label="Empleado\\ntexto + foto + rol", fillcolor="#E8F0FB"];
        t  [label="Percepción textual\\nTF-IDF + SVM", fillcolor="#C9DCF5"];
        v  [label="Percepción visual\\nResNet50 + softmax", fillcolor="#C9DCF5"];
        re [label="Capa reactiva\\nsaludo · rol · sí/no\\nfoto < 60 % · respaldo", fillcolor="#FFE8C2"];
        pl [label="Capa deliberativa\\nplanificador: subacción,\\ncontexto, tipo del artículo", fillcolor="#1F5FAD", fontcolor=white];
        g  [label="Guardián de permisos\\nrol vs rol mínimo", fillcolor="#0E3A6E", fontcolor=white];
        o  [label="Respuesta\\nplan + sugerencias", fillcolor="#D6F2E3"];
        m  [label="Memoria de sesión\\ntema · rol · pendiente · artículo", shape=cylinder, fillcolor="#FFF4E0"];
        k  [label="Base de conocimiento\\nconocimiento/base.json", shape=cylinder, fillcolor="#FFF4E0"];
        r  [label="Registro de decisiones\\n+ bitácora", shape=note, fillcolor="#F2F2F2"];
        u -> t; u -> v; t -> re; v -> re; re -> o [label="resuelto"]; re -> pl [label="no resuelto"];
        pl -> g -> o; m -> pl; k -> pl; o -> m; o -> r;
    }""")
    st.markdown("""
- **Percepción:** el texto lo clasifica el modelo TF-IDF + SVM del Avance 2; la foto, ResNet50 con la capa entrenada en el Avance 2.
- **Capa reactiva:** reglas condición–acción del Avance 1 que responden de inmediato (saludo, rol, confirmaciones) o se abstienen (foto dudosa, consulta fuera de alcance).
- **Capa deliberativa:** combina intención, artículo y memoria para elegir la acción y armar el plan. Si el artículo contradice la acción (p. ej. asignar una gorra), corrige al usuario.
- **Guardián:** si el rol no alcanza, sustituye el plan por una recomendación.
- **Interfaz y API separadas:** esta app solo presenta; la inferencia vive en la API Flask, expuesta con Cloudflare Tunnel.
""")
