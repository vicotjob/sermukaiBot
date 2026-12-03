"""Verifica que los modelos exportados en Colab funcionan igual en esta Mac.

Uso (desde la raíz, con el .venv activo):  python scripts/verificar_modelos.py
Compara contra las frases y la foto de verificación guardadas en modelos/metadatos.json.
"""
import json
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sermukai import RUTA_MODELOS  # noqa: E402

meta = json.loads((RUTA_MODELOS / "metadatos.json").read_text(encoding="utf-8"))
print("Versiones en Colab vs. local:")
for paquete, en_colab in meta["versiones"].items():
    if paquete in ("python", "keras"):
        continue
    try:
        local = version(paquete)
    except PackageNotFoundError:
        local = "no instalado"
    marca = "OK " if local == en_colab else "!! "
    print(f"  {marca}{paquete:<13} Colab {en_colab:<10} local {local}")

ok = True
from sermukai.percepcion_texto import PercepcionTexto  # noqa: E402

difs = PercepcionTexto().verificar()
print(f"\nTexto: {len(meta['verificacion_texto']) - len(difs)}/{len(meta['verificacion_texto'])} frases idénticas a Colab")
for d in difs:
    ok = False
    print("  DIFERENCIA:", d)

from sermukai.percepcion_imagen import PercepcionImagen  # noqa: E402

dif = PercepcionImagen().verificar()
print("Imagen: diferencia máxima de probabilidad con Colab =", "sin foto de verificación" if dif is None else f"{dif:.4f}")
if dif is None or dif > 0.02:
    ok = False
    print("  La foto de verificación no coincide (tolerancia 0.02). Revisa las versiones de TensorFlow.")

print("\n" + ("✅ Modelos listos" if ok else "❌ Hay diferencias: iguala las versiones marcadas con !! en api/requirements.txt"))
sys.exit(0 if ok else 1)
