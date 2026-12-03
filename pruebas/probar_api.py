"""Pruebas funcionales de la aplicación integrada contra la API (local o la URL del túnel).

Uso (desde la raíz del repositorio, con la API corriendo):
    python pruebas/probar_api.py                                 # http://localhost:5050
    python pruebas/probar_api.py --url https://xxxx.trycloudflare.com

Fotos: coloca en pruebas/fotos/ radio.jpg, gorra.jpg y perro.jpg (por ejemplo, fotos del examen
del Avance 2 o tomadas con tu celular). Si falta perro.jpg, se descarga la misma foto pública que
usa el notebook del Avance 2.

Genera pruebas/resultados.csv con el resultado de cada paso y un resumen de latencias.
"""
import argparse
import csv
import io
import json
import statistics
import time
from pathlib import Path

import requests

AQUI = Path(__file__).resolve().parent
FOTOS = AQUI / "fotos"
URL_PERRO = "https://storage.googleapis.com/download.tensorflow.org/example_images/YellowLabradorLooking_new.jpg"


def archivo_falso(tipo):
    if tipo == "pdf_renombrado":
        return "documento.jpg", io.BytesIO(b"%PDF-1.4\nEsto no es una imagen\n"), "image/jpeg"
    return "grande.jpg", io.BytesIO(b"0" * (6 * 1024 * 1024)), "image/jpeg"


def asegurar_perro():
    destino = FOTOS / "perro.jpg"
    if not destino.exists():
        FOTOS.mkdir(exist_ok=True)
        destino.write_bytes(requests.get(URL_PERRO, timeout=30).content)


def comparar(esperado, codigo, cuerpo):
    fallas = []
    if codigo != esperado.get("codigo", 200):
        fallas.append(f"código {codigo} (esperado {esperado.get('codigo', 200)})")
    d, p = cuerpo.get("decision", {}), cuerpo.get("percepcion", {})
    for clave, valor in [("intencion", d.get("intencion")), ("regla", d.get("regla")),
                         ("estado", d.get("estado")), ("tipo", p.get("tipo"))]:
        if clave in esperado and esperado[clave] != valor:
            fallas.append(f"{clave}={valor} (esperado {esperado[clave]})")
    return fallas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:5050")
    ap.add_argument("--salida", default=str(AQUI / "resultados.csv"))
    args = ap.parse_args()
    url = args.url.rstrip("/")

    salud = requests.get(f"{url}/health", timeout=15).json()
    print("API:", url, "| modelos:", salud["modelos"])
    asegurar_perro()
    casos = json.loads((AQUI / "casos_funcionales.json").read_text(encoding="utf-8"))["casos"]

    filas, latencias = [], {"texto": [], "foto": []}
    for caso in casos:
        if caso.get("manual"):
            print(f"\n[{caso['id']:>2}] {caso['nombre']} · MANUAL: {caso['instrucciones']}")
            filas.append({"caso": caso["id"], "nombre": caso["nombre"], "paso": 1, "entrada": "manual",
                          "esperado": caso["instrucciones"], "obtenido": "", "codigo": "", "latencia_ms": "",
                          "resultado": "MANUAL"})
            continue
        memoria = {}
        for n, paso in enumerate(caso["pasos"], 1):
            datos = {"texto": paso.get("texto", ""), "rol": paso.get("rol", ""), "memoria": json.dumps(memoria)}
            archivos, entrada = None, paso.get("texto", "")
            if "foto" in paso:
                ruta = FOTOS / paso["foto"]
                if not ruta.exists():
                    print(f"[{caso['id']:>2}] {caso['nombre']} · OMITIDO: falta {ruta}")
                    filas.append({"caso": caso["id"], "nombre": caso["nombre"], "paso": n, "entrada": entrada,
                                  "esperado": json.dumps(paso["esperado"], ensure_ascii=False), "obtenido": "",
                                  "codigo": "", "latencia_ms": "", "resultado": "OMITIDO"})
                    break
                archivos = {"foto": (ruta.name, ruta.read_bytes(), "image/jpeg")}
                entrada += f" + {paso['foto']}"
            if "archivo_falso" in paso:
                archivos = {"foto": archivo_falso(paso["archivo_falso"])}
                entrada += f" + {paso['archivo_falso']}"

            t0 = time.perf_counter()
            r = requests.post(f"{url}/agent", data=datos, files=archivos, timeout=60)
            ms = (time.perf_counter() - t0) * 1000
            cuerpo = r.json()
            fallas = comparar(paso["esperado"], r.status_code, cuerpo)
            if r.status_code == 200:
                memoria = cuerpo["memoria"]
                latencias["foto" if "foto" in paso else "texto"].append(ms)
            d = cuerpo.get("decision", {})
            obtenido = (f"{d.get('intencion')} · {d.get('regla')} · {d.get('estado')}" if r.status_code == 200
                        else cuerpo.get("error", ""))
            resultado = "OK" if not fallas else "FALLA: " + "; ".join(fallas)
            print(f"[{caso['id']:>2}] {caso['nombre']:<28} paso {n} · {r.status_code} · {ms:6.0f} ms · {resultado}")
            print(f"     respuesta: {(cuerpo.get('respuesta') or cuerpo.get('error', ''))[:140]}")
            filas.append({"caso": caso["id"], "nombre": caso["nombre"], "paso": n, "entrada": entrada,
                          "esperado": json.dumps(paso["esperado"], ensure_ascii=False), "obtenido": obtenido,
                          "codigo": r.status_code, "latencia_ms": round(ms, 1), "resultado": resultado})

    with open(args.salida, "w", newline="", encoding="utf-8-sig") as f:
        escritor = csv.DictWriter(f, fieldnames=list(filas[0]))
        escritor.writeheader()
        escritor.writerows(filas)

    automaticos = [f for f in filas if f["resultado"] not in ("MANUAL", "OMITIDO")]
    ok = sum(f["resultado"] == "OK" for f in automaticos)
    print(f"\nResultado: {ok}/{len(automaticos)} pasos automáticos coinciden con lo esperado → {args.salida}")
    for tipo, vals in latencias.items():
        if vals:
            print(f"Latencia de punta a punta ({tipo}): promedio {statistics.mean(vals):.0f} ms · "
                  f"máx {max(vals):.0f} ms · n={len(vals)}")


if __name__ == "__main__":
    main()
