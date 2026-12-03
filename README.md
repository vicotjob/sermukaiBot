# SermukaiBot

Asistente para los empleados que operan la plataforma de inventario Sermukai (Assets, Stocks, Catálogo, Mantenimientos, Ubicaciones). Proyecto del curso *Desarrollo de aplicaciones con inteligencia artificial*.

- **Agente híbrido:** capa reactiva (reglas del Avance 1) + capa deliberativa (planificador) + guardián de permisos por rol.
- **Percepción:** intención del texto con TF-IDF + SVM y reconocimiento de fotos con ResNet50 (Avance 2).
- **Interfaz:** Streamlit (`web/`), publicada en Streamlit Community Cloud.
- **API REST:** Flask (`api/`), en una Mac local expuesta con Cloudflare Tunnel.

## Estructura

| Carpeta | Contenido |
|---|---|
| `sermukai/` | Núcleo del agente: reglas, planificador, guardián, percepción |
| `conocimiento/base.json` | Respuestas, planes, rol mínimo y siguientes pasos de cada intención |
| `modelos/` | Modelos exportados desde el notebook del Avance 2 |
| `api/` | API Flask y monitoreo |
| `web/` | App de Streamlit y respaldo local |
| `pruebas/` | Pruebas automáticas y pruebas funcionales |
| `scripts/` | Levantar la demo y verificar los modelos |
| `docs/` | Documento, plan de implementación y guía de despliegue |

## Uso rápido

```bash
source .venv/bin/activate
python -m pytest pruebas/
./scripts/levantar_demo.sh
```

Guía completa: [docs/DESPLIEGUE.md](docs/DESPLIEGUE.md).
