# SermukaiBot · Bitácora de resultados

Datos reales obtenidos durante la implementación, para llenar las secciones 5 (Resultados) y 6 (Consideraciones éticas) del documento. Cada entrada indica de dónde sale.

---

## 1. Métricas de los modelos (Colab, exportación «PARTE 5»)

Fuente: `modelos/metadatos.json` → `metricas_avance2`. Mismo examen que el Avance 2 (25 % de las frases y 20 % de las fotos, estratificado, `random_state=42`).

| Modelo | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) |
|---|---|---|---|---|
| Texto · SVM lineal (Avance 2) | 0.811 | 0.869 | 0.810 | 0.800 |
| Texto · SVM calibrado (**el que usa la API**) | 0.736 | 0.810 | 0.738 | 0.730 |
| Imagen · ResNet50 + softmax | 0.909 | 0.916 | 0.908 | 0.910 |

- Imágenes: 770 fotos útiles; 616 para entrenar y 154 para el examen.
- Texto: 210 frases (14 intenciones × 15).
- **Por qué se usa el modelo calibrado aunque acierte menos:** `LinearSVC` no da probabilidades, y el agente necesita una confianza para decidir si responde, rescata con reglas o usa el mensaje de respaldo. La calibración con validación cruzada de 5 particiones deja muy pocas frases por intención en cada partición (≈ 9), y por eso baja la exactitud. La capa reactiva y los patrones del Avance 1 compensan parte de esa pérdida (ver sección 3).

## 2. Verificación local de los modelos

Fuente: `python scripts/verificar_modelos.py` (2 de diciembre de 2026).

- Texto: 6/6 frases de verificación con la misma intención y confianza que en Colab.
- Imagen: diferencia máxima de probabilidad con Colab = 0.0000 en la foto de verificación.
- Versiones fijadas para reproducir Colab: scikit-learn 1.6.1 y NLTK 3.9.1. TensorFlow local 2.22 frente a 2.21 en Colab, sin diferencia en los resultados.

## 3. Pruebas automáticas

Fuente: `python -m pytest pruebas/`. 43 pruebas, todas pasan.

- `test_agente.py`: los 7 casos de la Tabla 1 del documento, memoria (seguimiento por contexto, último artículo, rol), confirmaciones y consistencia de la base de conocimiento.
- `test_api.py`: endpoints y manejo de errores (400, 404, 413, 415) con percepción simulada.
- Las 10 conversaciones de prueba del Avance 1 dan 31/31 intenciones esperadas usando solo las reglas (modo de respaldo local).

## 4. Pruebas funcionales con modelos reales (API local, sin túnel)

Fuente: `python pruebas/probar_api.py` contra `http://localhost:5050` (2 de diciembre de 2026). **Falta repetirlo contra la URL pública del túnel para la Tabla 3.**

| # | Caso | Resultado |
|---|---|---|
| 1 | Saludo | OK |
| 2 | Consulta de texto | OK |
| 3 | Seguimiento por contexto | OK (2 pasos) |
| 4 | Foto Serialized (radio) | OK: radio, 100 %, Serialized |
| 5 | Conflicto texto–foto (gorra) | OK: conflicto Quantity detectado; plan en Stocks |
| 6 | Rol insuficiente | OK |
| 7 | Foto fuera de dominio (perro) | **FALLA**: «botas» con 74 % (ver sección 5) |
| 8 | Consulta fuera de alcance | OK |
| 9 | Archivo inválido | OK (415) |
| 10 | Archivo grande | OK (413) |
| 11 | API no disponible | Manual. Verificado en el navegador durante el desarrollo: aviso y respuesta con reglas locales |

Resultado: 10/11 pasos automáticos coinciden con lo esperado (`pruebas/resultados.csv`).

Latencia de punta a punta medida en local (Mac Apple Silicon, CPU):
- Solo texto: promedio 7 ms (n = 6).
- Con foto: promedio 276 ms (n = 3).

## 5. Limitación confirmada: fotos fuera del inventario

**Hallazgo.** La foto de un perro (la misma que usa el notebook del Avance 2) se clasifica como «botas» con 74 % de confianza. Como supera el umbral de 60 %, el agente responde como si fuera un artículo del inventario y explica cómo registrarlo en Stocks.

**Causa.** La capa softmax reparte siempre el 100 % de la probabilidad entre las 6 clases conocidas, así que no puede expresar «esto no es del inventario». Además, la confianza de una red neuronal no está calibrada (Guo et al., 2017): puede ser alta aunque la predicción sea absurda. El umbral de 60 % se fijó a mano y no se calibró con fotos ajenas al inventario.

**Decisión.** Se documenta como limitación y no se corrige en esta versión.

**Mitigaciones existentes.**
- El bot muestra siempre el artículo detectado y su confianza, así que el usuario ve «Parece unas botas (74 %)» y puede notar el error.
- El sistema es solo informativo: no registra nada en la plataforma, y la acción final la hace una persona.

**Mejoras propuestas** (para la sección 7):
- Agregar una clase «otro» con objetos ajenos al inventario.
- Detectar fotos fuera de dominio comparando sus características con el promedio de cada clase de entrenamiento.
- Calibrar el umbral con un conjunto de fotos ajenas al inventario.

**Dónde usarlo en el documento:**
- 5.1: caso 7 de la Tabla 3, con su captura.
- 6.2 (transparencia y exceso de confianza): es el ejemplo concreto del riesgo.
- 7 (conclusiones): entre las limitaciones principales.

## 6. Pendientes para completar la sección 5

- [ ] Correr `probar_api.py` contra la URL del túnel (Tabla 3 definitiva y latencias con red).
- [ ] Revisar en la salida de Colab (matriz de confusión del Paso 10) cuáles clases se confunden más, para el texto de 5.2.
- [ ] Capturas: 4 pestañas, casos 5, 6 y 7, app en la URL pública y un fragmento de `api/api.log`.
