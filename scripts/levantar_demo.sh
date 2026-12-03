#!/usr/bin/env bash
# Levanta la API de SermukaiBot en esta Mac y la expone con Cloudflare Tunnel.
#   - Evita que la Mac se duerma mientras la API esté encendida (caffeinate).
#   - Imprime la URL pública que hay que pegar en Streamlit Cloud (secret API_URL).
# Uso:  ./scripts/levantar_demo.sh        (Ctrl+C para detener todo)
set -euo pipefail
cd "$(dirname "$0")/.."

PUERTO="${PORT:-5050}"
LOG_API="api/servidor.log"
LOG_TUNEL="api/tunel.log"

[ -d .venv ] || { echo "Falta el entorno .venv (ver docs/DESPLIEGUE.md, paso 1)."; exit 1; }
command -v cloudflared >/dev/null || { echo "Falta cloudflared: brew install cloudflared"; exit 1; }
# shellcheck disable=SC1091
source .venv/bin/activate

API_PID=""; TUNEL_PID=""; CAFE_PID=""
detener() { kill $TUNEL_PID $CAFE_PID $API_PID 2>/dev/null || true; echo; echo "API y túnel detenidos."; }
trap detener EXIT INT TERM

echo "1/3 Iniciando la API en el puerto $PUERTO (la primera vez descarga ResNet50, ~95 MB)…"
PORT="$PUERTO" python api/app.py > "$LOG_API" 2>&1 &
API_PID=$!
for _ in $(seq 1 180); do
  curl -sf "http://localhost:$PUERTO/health" >/dev/null && break
  kill -0 "$API_PID" 2>/dev/null || { echo "La API se detuvo. Revisa $LOG_API"; exit 1; }
  sleep 1
done
curl -sf "http://localhost:$PUERTO/health" >/dev/null || { echo "La API no respondió. Revisa $LOG_API"; exit 1; }
python -c "import json,urllib.request; d=json.load(urllib.request.urlopen('http://localhost:$PUERTO/health')); print('    modelos:', d['modelos'])"

caffeinate -dims -w "$API_PID" &
CAFE_PID=$!

echo "2/3 Abriendo el túnel de Cloudflare…"
cloudflared tunnel --url "http://localhost:$PUERTO" --no-autoupdate > "$LOG_TUNEL" 2>&1 &
TUNEL_PID=$!
URL=""
for _ in $(seq 1 45); do
  URL=$(grep -o 'https://[a-z0-9-]*\.trycloudflare\.com' "$LOG_TUNEL" | head -1 || true)
  [ -n "$URL" ] && break
  sleep 1
done
[ -n "$URL" ] || { echo "No se obtuvo la URL del túnel. Revisa $LOG_TUNEL (¿la red bloquea Cloudflare?)."; exit 1; }

echo "3/3 Verificando la URL pública…"
for _ in $(seq 1 20); do curl -sf "$URL/health" >/dev/null && break; sleep 2; done
if curl -sf "$URL/health" >/dev/null; then echo "    OK: $URL/health responde"; else echo "    Aún no responde; espera unos segundos."; fi

cat <<EOF

==============================================================
 URL de la API:  $URL

 Streamlit Cloud → tu app → ⋮ → Settings → Secrets, pega:
   API_URL = "$URL"
 y pulsa Save (la app se reinicia sola).

 Pruebas funcionales:  python pruebas/probar_api.py --url $URL
 Bitácora:             api/api.log      ·  Ctrl+C para detener
==============================================================
EOF
wait "$API_PID"
