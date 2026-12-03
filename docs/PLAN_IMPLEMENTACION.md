# SermukaiBot · Plan de implementación del proyecto final

Objetivo: convertir los dos notebooks (A1 reglas NLTK, A2 TF-IDF + SVM y ResNet50) en una solución integrada:
**agente híbrido + API Flask + app Streamlit**, desplegada con GitHub, Streamlit Community Cloud y Cloudflare Tunnel.

Rama de trabajo: `proyecto-final`. Las secciones 6 y 7 del documento ([Proyecto_Final_Redaccion.md](Proyecto_Final_Redaccion.md)) se escriben al final (fase 8), con los resultados reales.

---

## Estructura objetivo del repositorio

```
sermukaiBot/
├─ Proyecto_Avance1_SermukaiBot.ipynb      (se queda igual)
├─ SermukaiBot_Avance_2.ipynb              (+ celda nueva de exportación, fase 1)
├─ ARQUITECTURA.md
├─ docs/                                   documento, plan, diagramas, evidencias
├─ conocimiento/
│  └─ base.json                            respuestas, planes, rol mínimo, siguiente paso
├─ modelos/                                (generados en Colab, fase 1)
│  ├─ texto.joblib                         TF-IDF + LinearSVC calibrado
│  ├─ cabeza_imagen.keras                  capa Dense(6) entrenada
│  └─ metadatos.json                       clases, tipo, umbrales, métricas del A2
├─ sermukai/                               núcleo compartido (sin Flask ni Streamlit)
│  ├─ preprocesamiento.py                  las 4 técnicas del A2 + normalizar() del A1
│  ├─ percepcion_texto.py                  carga texto.joblib → (intención, confianza)
│  ├─ percepcion_imagen.py                 ResNet50 + cabeza → (artículo, confianza)
│  ├─ reglas.py                            capa reactiva (patrones del A1)
│  ├─ planificador.py                      capa deliberativa
│  ├─ guardian.py                          verificación de rol
│  └─ agente.py                            orquestador: percibir → reaccionar → planear → verificar → registrar
├─ api/
│  ├─ app.py                               endpoints Flask
│  ├─ monitoreo.py                         bitácora JSON por solicitud + contadores
│  └─ requirements.txt                     flask, scikit-learn, tensorflow, nltk, pillow, joblib
├─ web/
│  ├─ streamlit_app.py                     interfaz
│  ├─ cliente_api.py                       llamadas con timeout y manejo de errores
│  ├─ respaldo_local.py                    reglas del A1 si la API no responde
│  └─ requirements.txt                     streamlit, requests
├─ pruebas/
│  ├─ test_agente.py                       pruebas unitarias (pytest, percepción simulada)
│  ├─ casos_funcionales.json               los 11 casos de la Tabla 3
│  └─ probar_api.py                        ejecuta los casos contra la URL y guarda CSV
└─ .streamlit/secrets.toml.example         API_URL = "https://…trycloudflare.com"
```

**Por qué así:** `sermukai/` no depende de Flask ni de Streamlit, así que el agente se prueba sin levantar servidores. La interfaz solo instala `streamlit` y `requests`: Streamlit Cloud construye rápido y no carga TensorFlow.

---

## Decisiones de diseño

| Tema | Decisión | Motivo |
|---|---|---|
| Intención: reglas vs SVM | **Híbrido.** Las reglas del A1 atienden vacío, saludo, despedida, rol («soy operador»), sí/no y agradecimiento. El SVM atiende las intenciones del dominio. Dentro de una familia del SVM (p. ej. `mantenimiento`), los patrones del A1 eligen la subacción (`mant_completar`, `mant_cancelar`…). | Cumple «reactivo + deliberativo». Aprovecha los dos avances y evita que el SVM confunda «soy operador» con `roles`. |
| Confianza del texto | Envolver `LinearSVC` en `CalibratedClassifierCV` para tener probabilidades. Umbral de texto aparte del de imagen (inicial 0.40; se ajusta con las pruebas). | `LinearSVC` no tiene `predict_proba`, y el agente necesita una confianza para decidir. |
| Memoria de sesión | La guarda Streamlit (`st.session_state`) y la manda en cada solicitud. La API la devuelve actualizada. La **API no guarda estado**. | Facilita escalar (cualquier proceso atiende cualquier solicitud). Es un buen argumento para la sección 5.4. |
| Registro de decisiones | Cada respuesta de `/agent` trae un objeto `decision`. Streamlit lo agrega a su tabla y la API lo escribe en la bitácora. | Una sola fuente para la pestaña Registro y para el log. |
| Base de conocimiento | `conocimiento/base.json`, separado del código. | Mantenibilidad (sección 5.5). |
| ResNet50 | Se carga una vez al iniciar la API. Los pesos de ImageNet los baja Keras la primera vez (~95 MB). | Latencia y simplicidad. |
| Imágenes | Se procesan en memoria y no se escriben a disco. | Privacidad (sección 6.4). |

### Contrato de `POST /agent`

Entrada (multipart/form-data):
- `texto`: string, puede ir vacío si hay foto.
- `foto`: archivo JPG o PNG, opcional, máximo 5 MB.
- `rol`: `lector | operador | administrador | ""`.
- `memoria`: JSON con `{tema, rol, pendiente, ultimo_articulo}`.

Salida:
```json
{
  "ok": true, "id": "uuid",
  "respuesta": "texto para mostrar",
  "plan": ["Paso 1…", "Paso 2…"],
  "sugerencias": ["¿Cómo lo devuelvo?"],
  "percepcion": {"intencion": "asignar_asset", "conf_texto": 0.82,
                 "articulo": "gorra", "conf_imagen": 0.91, "tipo": "Quantity"},
  "decision": {"capa": "deliberativa", "regla": "conflicto_quantity", "estado": "ok", "latencia_ms": 312},
  "memoria": {"tema": "stocks", "rol": "operador", "pendiente": "stock", "ultimo_articulo": "gorra"}
}
```

Errores: `{"ok": false, "error": "mensaje legible", "id": "uuid"}` con código 400, 413, 415 o 500.

---

## Fases

### Fase 0 · Preparación del entorno (≈ 30 min)
- [ ] Instalar Python 3.11 (`brew install python@3.11`). El sistema trae 3.9.6: el A1 pide 3.10+ y TensorFlow está dejando de soportar 3.9.
- [ ] Crear `.venv` y un `.gitignore` (`.venv/`, `__pycache__/`, `*.log`, `.streamlit/secrets.toml`, `crudo/`, `datos/`).
- [ ] Crear las carpetas de la estructura objetivo.
- [ ] Commit de `ARQUITECTURA.md` y `docs/` (siguen sin versionar).

### Fase 1 · Exportar modelos desde Colab (≈ 1 h)
Agregar al final del notebook del A2 una celda «Exportar para el proyecto final»:
- [ ] Reentrenar el texto como `make_pipeline(TfidfVectorizer(), CalibratedClassifierCV(LinearSVC(), cv=5))` con las 210 frases. Verificar que las métricas sigan siendo comparables a las del A2.
- [ ] `joblib.dump(modelo_texto, "texto.joblib")`.
- [ ] `cabeza.save("cabeza_imagen.keras")`.
- [ ] `metadatos.json` con `CLASES`, `NOMBRE`, `TIPO`, `SECCION`, umbrales, versiones de librerías y las métricas del A2 (accuracy y F1 de texto e imagen, para la sección 5.2).
- [ ] Descargar los tres archivos y `sermukai_imagenes.zip`, y guardar los modelos en `modelos/`.
- [ ] Mover `preprocesar()` a `sermukai/preprocesamiento.py`. Debe ser **idéntico** al del notebook, porque el modelo se entrenó con esa función.

**Hecho cuando:** un script local carga ambos modelos y clasifica una frase y una foto con el mismo resultado que en Colab.

### Fase 2 · Base de conocimiento (≈ 1–2 h)
- [ ] Pasar a `conocimiento/base.json`, por cada intención y subacción: respuesta, plan en pasos, rol mínimo, detalle (el «no me sirvió» del A1) y siguientes pasos sugeridos.
- [ ] Planes por tipo de artículo: `PASOS["Serialized"]`, `PASOS["Quantity"]` y la advertencia de conflicto.
- [ ] Grafo del *happy path*: crear producto → crear asset → asignar → devolver / mantenimiento → completar.

Fuente: `BASE` del A1 (respuestas largas, rol mínimo, detalle) y `RESPUESTAS`/`PASOS` del A2.

### Fase 3 · Núcleo del agente (≈ 3–4 h), lo más importante
- [ ] `percepcion_texto.py` y `percepcion_imagen.py`: funciones puras que devuelven etiqueta y confianza.
- [ ] `reglas.py`: capa reactiva, evaluada en orden. Vacío → saludo/despedida → declarar rol → sí/no → foto con confianza < 0.60 → texto no reconocido.
- [ ] `planificador.py`: intención + subacción + tipo del artículo + memoria → plan y sugerencias. Incluye el seguimiento por contexto del A1 («¿y cómo lo devuelvo?»).
- [ ] `guardian.py`: compara el rol con el rol mínimo (lógica de `nota_rol()` del A1). Si no alcanza, cambia el plan por una recomendación.
- [ ] `agente.py`: método `atender(texto, foto, rol, memoria) → resultado`, que arma el objeto `decision`.
- [ ] `pruebas/test_agente.py` con percepción simulada: los 7 casos de la Tabla 1 del documento, más seguimiento por contexto y «no me sirvió».

**Hecho cuando:** `pytest` pasa sin TensorFlow cargado, porque la percepción está simulada.

### Fase 4 · API Flask (≈ 2 h)
- [ ] `api/app.py` con `GET /health`, `POST /chatbot`, `POST /predict-image` y `POST /agent`, siguiendo el estilo de `tema13/api.py`: `MAX_CONTENT_LENGTH` de 5 MB, validación de extensión, verificación con `PIL` de que el archivo es imagen y `uuid` por solicitud.
- [ ] Manejadores de error 400, 413, 415 y 500 con el formato uniforme.
- [ ] `monitoreo.py`: una línea JSON por solicitud (id, hora, endpoint, latencia, intención, artículo, confianzas, regla, estado). Contadores en memoria para `/health`: total, errores, respaldos, baja confianza y latencia promedio por tipo.
- [ ] Probar en local con `curl` y con `pruebas/probar_api.py`.

**Hecho cuando:** los 11 casos funcionales se pueden ejecutar contra `http://localhost:5000`.

### Fase 5 · App Streamlit (≈ 3–4 h)
- [ ] Barra lateral con selector de rol, indicador de API en línea o fuera de línea (llama a `/health`) y botón «Reiniciar conversación».
- [ ] Pestaña **Asistente**: `st.chat_message` para el historial, `st.chat_input`, y `st.file_uploader` o `st.camera_input` para la foto. Chip con artículo, tipo y confianza, plan numerado y botones de sugerencia.
- [ ] Pestaña **Registro de decisiones**: tabla `st.dataframe` armada con los objetos `decision`.
- [ ] Pestaña **Monitoreo**: métricas de `/health` con `st.metric` y una gráfica de latencias.
- [ ] Pestaña **Arquitectura**: diagrama del agente (`st.graphviz_chart`, que no requiere Graphviz instalado).
- [ ] `cliente_api.py`: `requests` con `timeout`. Ante un error o timeout, aviso amigable y, para el texto, `respaldo_local.py` (reglas del A1).
- [ ] Probar en local apuntando a la API local.

### Fase 6 · Despliegue (≈ 1–2 h)
- [ ] Decidir dónde corre la API (ver «Decisión pendiente»).
- [ ] Levantar la API y `cloudflared tunnel --url http://localhost:5000`. Anotar la URL.
- [ ] Push de la rama a GitHub. En Streamlit Community Cloud: entrypoint `web/streamlit_app.py` y secret `API_URL`.
- [ ] Verificar desde el celular: indicador en línea, una consulta de texto y una foto tomada con la cámara.
- [ ] Escribir en `docs/` un checklist para el día de la demo, porque la URL del túnel cambia en cada arranque.

### Fase 7 · Pruebas funcionales y evidencias (≈ 2 h)
- [ ] Ejecutar los 11 casos contra la URL pública con `probar_api.py` y guardar `pruebas/resultados.csv`.
- [ ] Capturas: las 4 pestañas, los casos 5, 6 y 7, la app en la URL pública y un fragmento de la bitácora.
- [ ] Latencias promedio: solo texto y con foto, en CPU o GPU.
- [ ] Grabar la demo con el guion de la sección 5.6.

### Fase 8 · Cierre del documento
- [ ] Llenar los marcadores `[COMPLETAR]` y `[FIGURA]` de las secciones 1–5.
- [ ] Ajustar la redacción si algo cambió al implementar.
- [ ] Redactar las secciones 6 (Consideraciones éticas) y 7 (Conclusiones) con los resultados reales.

---

## Decisión: la API corre en la Mac local

Se eligió la Mac local por estabilidad en la demo y por tener un solo entorno de desarrollo y pruebas. Colab queda solo para entrenar y exportar los modelos (fase 1). La API usa el puerto **5050**, porque en macOS el 5000 lo ocupa AirPlay. Pasos de despliegue: [DESPLIEGUE.md](DESPLIEGUE.md).

## Estado de la implementación

| Fase | Estado |
|---|---|
| 0 · Entorno | Carpetas y `.gitignore` listos. **Pendiente (usuario):** `brew install python@3.11 cloudflared` y el `.venv`. |
| 1 · Exportar modelos | Celda «PARTE 5» agregada al notebook del A2. **Pendiente (usuario):** ejecutarla en Colab y copiar los archivos a `modelos/`. |
| 2 · Base de conocimiento | Lista: `conocimiento/base.json` (37 intenciones). |
| 3 · Núcleo del agente | Listo: `sermukai/`. Reproduce las 31/31 respuestas de las conversaciones del A1 solo con reglas. |
| 4 · API Flask | Lista: `api/app.py` + `api/monitoreo.py`. Arranca en modo degradado si faltan los modelos. |
| 5 · App Streamlit | Lista: `web/streamlit_app.py`, con respaldo local si la API cae. Probada en navegador. |
| 6 · Despliegue | `scripts/levantar_demo.sh` y guía listos. **Pendiente (usuario):** crear la app en Streamlit Cloud. |
| 7 · Pruebas y evidencias | `pruebas/` lista: 43 pruebas automáticas + `probar_api.py` (11 casos). Falta correrlo con los modelos reales. |
| 8 · Documento | Pendiente: llenar marcadores y escribir secciones 6 y 7. |

## Riesgos

- **Desfase en el preprocesamiento:** si `preprocesar()` local no es idéntica a la del notebook, el SVM falla sin error visible. Se mitiga con una prueba que compare la salida con frases de ejemplo del notebook.
- **Versiones de scikit-learn y TensorFlow** distintas entre Colab y local: un `joblib` puede no cargar. Hay que fijar en `api/requirements.txt` las versiones registradas en `metadatos.json`.
- **Umbral de texto:** con 15 frases por intención, la calibración es aproximada. Se ajusta con los casos de prueba y se documenta.
- **Tiempo:** las fases 3 y 5 son las más largas. Si hay prisa, se puede recortar la pestaña Arquitectura y las sugerencias de seguimiento sin afectar la rúbrica.
