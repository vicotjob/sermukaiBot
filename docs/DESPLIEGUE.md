# SermukaiBot · Guía de despliegue (API local + Streamlit Cloud)

Arquitectura: **Streamlit Community Cloud** (interfaz, desde GitHub) → **Cloudflare Tunnel** (URL pública) → **API Flask en esta Mac** (SVM + ResNet50 + agente).

---

## Paso 1 · Preparar la Mac (una sola vez)

```bash
brew install python@3.11 cloudflared
```

```bash
cd ~/Documents/repo/sermukaiBot
```

```bash
python3.11 -m venv .venv && source .venv/bin/activate && pip install -r api/requirements.txt
```

Comprobar que todo funciona sin modelos:

```bash
python -m pytest pruebas/
```

## Paso 2 · Exportar los modelos desde Colab (una sola vez)

1. Abre `SermukaiBot_Avance_2.ipynb` en Colab con GPU T4 y, si tienes `sermukai_imagenes.zip`, súbelo al panel *Archivos* para reproducir tus resultados del Avance 2.
2. **Ejecutar todas**. La última celda («PARTE 5 · Exportar para el proyecto final») genera `sermukai_modelos.zip`.
3. Descárgalo y descomprímelo en la carpeta `modelos/` del repositorio. Debe quedar: `texto.joblib`, `cabeza_imagen.npz`, `cabeza_imagen.keras`, `metadatos.json` y `foto_verificacion.jpg`.
4. Anota las métricas que imprime la celda: van en la sección 5.2 del documento.
5. Verifica que los modelos se comportan igual que en Colab:

```bash
python scripts/verificar_modelos.py
```

Si marca versiones distintas (`!!`), fíjalas en `api/requirements.txt` (por ejemplo `scikit-learn==1.6.1`), reinstala y repite.

## Paso 3 · Publicar la interfaz en Streamlit Community Cloud (una sola vez)

1. Sube la rama a GitHub (`proyecto-final` o la que vayas a usar).
2. Entra a share.streamlit.io con tu cuenta de GitHub → **Create app** → *Deploy a public app from GitHub*.
3. Repositorio `vicotjob/sermukaiBot`, rama `proyecto-final`, archivo principal `web/streamlit_app.py`.
4. **Advanced settings** → Python 3.11. En **Secrets** pega `API_URL = "…"` (la URL del paso 4; puedes dejar una temporal y cambiarla después).
5. **Deploy**. Streamlit instala `web/requirements.txt` (sin TensorFlow) y te da la URL pública de la app: esa es la que va en el documento.

## Paso 4 · Cada vez que uses la app (demo, pruebas, capturas)

```bash
./scripts/levantar_demo.sh
```

El script levanta la API, evita que la Mac se duerma, abre el túnel e imprime la URL `https://….trycloudflare.com`.
**La URL cambia cada vez**: pégala en Streamlit Cloud → tu app → ⋮ → *Settings* → *Secrets* como `API_URL = "…"` y guarda.

En la app, la barra lateral debe mostrar **🟢 API en línea** y «Texto: SVM · Fotos: ResNet50».

## Paso 5 · Pruebas funcionales y evidencias

Coloca en `pruebas/fotos/` las fotos `radio.jpg` y `gorra.jpg` (de la carpeta `datos/` del Avance 2 o tomadas con tu celular; `perro.jpg` ya está). Con el túnel arriba:

```bash
python pruebas/probar_api.py --url https://xxxx.trycloudflare.com
```

Genera `pruebas/resultados.csv` (Tabla 3 del documento) y las latencias promedio (sección 5.3). El caso 11 es manual: detén el script de demo con la app abierta y envía un mensaje.

---

## Checklist del día de la demo

- [ ] Mac conectada a la corriente; Wi-Fi del lugar probado antes (algunas redes bloquean túneles).
- [ ] `./scripts/levantar_demo.sh` corriendo y URL pegada en *Secrets*.
- [ ] App abierta en el celular: 🟢 en línea, una pregunta de texto y una foto con la cámara.
- [ ] Pestañas Registro y Monitoreo con datos (haz 4–5 consultas antes de presentar).
- [ ] Plan B si la red falla: correr la app localmente (`streamlit run web/streamlit_app.py`, usa `http://localhost:5050` por defecto) y presentar desde la Mac.

## Problemas comunes

| Síntoma | Causa probable | Solución |
|---|---|---|
| 🔴 API fuera de línea en Streamlit | El túnel se reinició y cambió la URL | Copia la URL nueva a *Secrets* |
| «Fotos: no disponible» | Falta `modelos/cabeza_imagen.npz` o TensorFlow | Paso 2 y `pip install -r api/requirements.txt` |
| «Texto: solo reglas» | Falta `modelos/texto.joblib` o versión de scikit-learn distinta | `python scripts/verificar_modelos.py` |
| `Address already in use` | Otra API corriendo | Cierra la anterior o usa `PORT=5051 ./scripts/levantar_demo.sh` |
| Puerto 5000 ocupado | En macOS lo usa AirPlay | Por eso la API usa el 5050 |
