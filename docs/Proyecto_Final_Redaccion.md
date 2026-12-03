# SermukaiBot · Proyecto final · Redacción por sección

> **Cómo usar este archivo.** Cada sección trae párrafos listos para pegar en el documento. Lo que está entre corchetes, como **[COMPLETAR: …]** o **[FIGURA n]**, depende de tu implementación real: sustitúyelo con tus datos, capturas y URL antes de entregar. No dejes cifras inventadas; si algo cambia al implementar (nombres de endpoints, pestañas, umbral), ajusta el texto.
>
> Extensión aproximada: 5,000 palabras sin referencias, incluidas las tablas. Son unas 11–12 cuartillas a 1.5 de interlineado o 16–18 a doble espacio, sin contar figuras. Si con tus 6 cuartillas te pasas de 20, recorta primero 5.6, 6.6 y la lista de UX de 2.4.

---

## 1. Arquitectura del agente inteligente

### 1.1 Del chatbot al agente
En los avances anteriores, SermukaiBot se construyó por partes. El Avance 1 dio como resultado un chatbot basado en reglas con NLTK: normaliza el texto, identifica la intención mediante patrones de palabras clave y conserva un contexto mínimo de sesión (el tema en curso, el rol declarado por el usuario y la última explicación dada). El Avance 2 incorporó dos modelos de aprendizaje automático: un clasificador de intenciones basado en TF-IDF y una máquina de soporte vectorial lineal, y un clasificador de imágenes que usa ResNet50 preentrenada en ImageNet para reconocer seis tipos de artículos del inventario (radio, uniforme, gorra, chaleco, botas y linterna). Sin embargo, estos componentes funcionaban de manera aislada: cada uno respondía por su cuenta y ninguno decidía cómo combinar la información de los demás.

En el proyecto final, estas piezas se reúnen bajo un agente inteligente. Siguiendo a Russell y Norvig (2021), un agente es una entidad que percibe su entorno mediante sensores y actúa sobre él mediante actuadores con el fin de alcanzar sus objetivos. En SermukaiBot, el entorno es la conversación con un empleado que opera la plataforma de inventario; los sensores son el texto que escribe y la fotografía que adjunta; y las acciones son las respuestas, los planes de pasos y las advertencias que el agente le presenta. El objetivo del agente es que el empleado logre completar correctamente una tarea en la plataforma sin tener que interrumpir a un supervisor.

### 1.2 Tipo de agente: híbrido
Se eligió una arquitectura **híbrida**, que combina una capa reactiva con una capa deliberativa. La elección responde a las características del dominio. Por un lado, muchas interacciones requieren una respuesta inmediata que no necesita planeación: un saludo, la declaración del rol, una foto que el modelo no reconoce con suficiente confianza o una consulta fuera del alcance del sistema. Para estos casos, un agente reactivo, que asocia directamente una percepción con una acción mediante reglas condición–acción, es suficiente, predecible y fácil de auditar. Por otro lado, las consultas centrales del dominio, como entregar un equipo a un guardia o enviar un radio a mantenimiento, dependen de varias condiciones a la vez: qué artículo es, cómo se registra en el catálogo, qué rol tiene el usuario y qué se habló antes en la conversación. En esos casos el agente debe razonar sobre su estado interno y construir una secuencia de pasos, lo cual corresponde a un comportamiento deliberativo.

Un agente puramente reactivo no podría adaptar la respuesta cuando las condiciones se combinan, y uno puramente deliberativo sería innecesariamente complejo para las interacciones simples. La arquitectura híbrida aprovecha lo mejor de ambos: las reglas reactivas se evalúan primero y, si ninguna resuelve la situación, la capa deliberativa toma el control.

### 1.3 Componentes
La arquitectura del agente se organiza en seis componentes:

1. **Percepción textual (chatbot).** Recibe el mensaje del usuario, lo preprocesa (tokenización, normalización, eliminación de palabras vacías y *stemming*) y lo clasifica con el modelo TF-IDF + SVM del Avance 2. Devuelve la intención detectada. Si ninguna palabra de la frase pertenece al vocabulario del modelo, no adivina y reporta que la consulta es desconocida.
2. **Percepción visual (clasificador de imágenes).** Si el usuario adjunta una foto, la convierte en un vector de 2,048 características con ResNet50 y la clasifica con la capa *softmax* entrenada. Devuelve el artículo más probable y su nivel de confianza.
3. **Memoria de sesión.** Conserva el tema actual, el rol del usuario, la última intención atendida y el último artículo identificado. Gracias a ella, el agente entiende preguntas de seguimiento como «¿y cómo lo devuelvo?» sin que el usuario repita el contexto.
4. **Capa reactiva.** Conjunto de reglas condición–acción que se evalúan en orden: saludo y despedida; declaración de rol; confianza de la foto menor al umbral (60 %), en cuyo caso se pide otra foto; consulta no reconocida, en cuyo caso se responde con un mensaje de respaldo en lugar de inventar.
5. **Capa deliberativa (planificador).** Combina la intención, el artículo, su tipo de seguimiento en el catálogo (*Serialized* o *Quantity*) y la memoria para construir un plan de pasos dirigidos a la meta del usuario. También propone el siguiente paso lógico dentro del flujo de la plataforma; por ejemplo, después de explicar cómo crear un activo, ofrece explicar cómo asignarlo.
6. **Guardián de permisos y registro de decisiones.** Antes de entregar el plan, verifica que el rol del usuario permita la acción. Si no alcanza, reemplaza el plan por una recomendación (pedir apoyo a un Operador o solicitar el permiso al administrador). Cada decisión se guarda en un registro con la hora, la entrada, la intención, la confianza, el artículo, la regla aplicada y el resultado.

**[FIGURA 1: Diagrama de la arquitectura del agente híbrido. Puedes partir del diagrama de `ARQUITECTURA.md` y agregar las capas reactiva y deliberativa.]**

### 1.4 Flujo de coordinación entre chatbot, clasificador visual y agente
La coordinación sigue un orden fijo. Primero, el agente recibe el mensaje y, si existe, la fotografía. Segundo, envía el texto al chatbot y la imagen al clasificador visual; ambos trabajan de forma independiente y devuelven su resultado con una medida de certeza. Tercero, el agente actualiza su memoria con estos resultados. Cuarto, evalúa las reglas reactivas; si alguna aplica, responde de inmediato. Quinto, si ninguna regla reactiva resolvió el caso, el planificador construye el plan. Sexto, el guardián de permisos revisa el plan contra el rol. Por último, la respuesta se presenta al usuario y la decisión se registra.

Un aspecto importante del diseño es qué hacer cuando los dos sentidos del agente no coinciden. La Tabla 1 resume los casos principales.

**Tabla 1.** *Resolución de conflictos entre la percepción textual y la visual*

| Situación | Decisión del agente |
|---|---|
| Texto claro, sin foto | Responde según la intención; usa la memoria si es una pregunta de seguimiento. |
| Foto con confianza ≥ 60 %, texto sin acción | Identifica el artículo, su tipo y la sección donde se registra. |
| Foto con confianza < 60 % | No adivina: muestra su mejor opción y pide otra foto con mejor luz y el artículo solo. |
| Texto pide una acción de Assets (asignar, devolver, mantenimiento) y la foto es un artículo *Quantity* | Advierte que esos artículos no se asignan, sino que se descuentan por cantidad, y da los pasos correctos en Stocks. |
| Texto pide una acción de Assets y la foto es un artículo *Serialized* | Construye el plan completo en Assets. |
| La acción requiere un rol mayor al declarado | El guardián reemplaza el plan por una recomendación de a quién acudir. |
| Texto no reconocido y sin foto | Mensaje de respaldo que invita a mencionar una sección o enviar una foto. |

El cuarto caso de la tabla es especialmente relevante para el negocio, pues corresponde a un error frecuente entre los empleados nuevos: intentar asignar a una persona un uniforme o una gorra como si fueran equipos con número de serie. En ese caso, la combinación de la percepción visual con la textual permite al agente corregir el modelo mental del usuario, algo que ninguno de los dos clasificadores lograría por separado.

---

## 2. Desarrollo web

### 2.1 Propósito de la interfaz
La interfaz web se desarrolló con Streamlit, un marco de trabajo de Python que permite construir aplicaciones de datos interactivas sin escribir HTML ni JavaScript (Streamlit, s. f.). Se eligió por tres motivos: permite integrar rápidamente componentes de conversación, carga de archivos y cámara; se despliega de forma gratuita desde un repositorio de GitHub en Streamlit Community Cloud; y mantiene todo el proyecto en un solo lenguaje.

Una decisión central del diseño es que la aplicación de Streamlit **no ejecuta los modelos**. Su única responsabilidad es la interacción con el usuario: captura el mensaje, la foto y el rol, los envía a la API REST y presenta la respuesta del agente. Esta separación entre presentación e inferencia facilita el mantenimiento, porque se pueden actualizar los modelos sin modificar la interfaz, y evita cargar TensorFlow en la plataforma gratuita de Streamlit, que tiene recursos limitados.

### 2.2 Estructura de la aplicación
La aplicación se organiza en una barra lateral y cuatro pestañas:

- **Barra lateral.** Contiene el selector de rol (Lector, Operador o Administrador), un indicador del estado de la API (en línea o fuera de línea) y un botón para reiniciar la conversación y la memoria del agente.
- **Asistente.** Es la pestaña principal. Muestra el historial de la conversación con burbujas de usuario y de bot, un campo de texto para escribir la consulta y un control para adjuntar una foto desde el equipo o tomarla directamente con la cámara del dispositivo.
- **Registro de decisiones.** Presenta en una tabla cada decisión del agente: hora, entrada, intención, confianza, artículo, regla aplicada y resultado. Esta pestaña hace visible el razonamiento del agente y sirve como evidencia de su funcionamiento.
- **Monitoreo.** Consulta el estado de la API y muestra indicadores de operación: número de solicitudes, errores, tasa de consultas no reconocidas, tasa de fotos con baja confianza y latencia promedio.
- **Arquitectura.** Muestra el diagrama del agente y una breve explicación de cada componente, pensada para la demostración y para usuarios curiosos.

**[FIGURA 2: Captura de la pestaña Asistente con una conversación que incluya una foto.]**
**[FIGURA 3: Captura de la pestaña Registro de decisiones.]**
**[FIGURA 4: Captura de la pestaña Monitoreo.]**

### 2.3 Integración de los tres componentes en la interfaz
Desde el punto de vista del usuario, el chatbot, el clasificador visual y el agente forman una sola solución: el empleado escribe y, si lo desea, adjunta una foto, y recibe una única respuesta. Internamente, la interfaz envía el texto, la imagen y el rol en una sola solicitud al servicio del agente. La respuesta incluye, además del mensaje, los datos que la interfaz usa para enriquecer la presentación: la intención detectada, el artículo y su confianza, el tipo de seguimiento y el plan de pasos. Así, cuando el usuario envía la foto de un radio, la interfaz muestra la etiqueta del artículo con su porcentaje de confianza, la sección del sistema donde se gestiona y los pasos numerados para realizar la acción.

### 2.4 Experiencia de usuario adaptada al dominio
El diseño de la experiencia parte de quiénes son los usuarios y dónde trabajan. Se trata de supervisores, asistentes y gerentes que aprenden a usar una plataforma nueva y que, con frecuencia, consultan dudas desde el almacén, con el artículo en la mano. De ahí se derivan las siguientes decisiones:

- **Cámara integrada.** Permitir tomar la foto directamente desde el celular evita pasos intermedios y aprovecha el contexto real del empleado.
- **Lenguaje de la plataforma.** Las respuestas usan los nombres exactos de menús, botones y campos del sistema (por ejemplo, «Inventario → Assets → Nuevo activo»), de modo que el usuario reconoce en pantalla lo que el bot le indica.
- **Pasos numerados.** Los planes se presentan como listas ordenadas, más fáciles de seguir que un párrafo largo mientras se opera la plataforma.
- **Transparencia.** El bot muestra su nivel de confianza y explica brevemente por qué responde lo que responde; si no está seguro, lo dice y pide más información en lugar de adivinar.
- **Botones de seguimiento.** Después de cada respuesta se ofrecen las acciones relacionadas más probables (por ejemplo, «¿Cómo lo devuelvo?»), lo que reduce la escritura y guía al usuario por el flujo natural de la plataforma.
- **Mensajes de error amables.** Si la API no está disponible o el archivo no es válido, el usuario recibe una explicación clara y una alternativa, nunca un error técnico.

---

## 3. API REST

### 3.1 Papel de la API en la solución
La API REST, desarrollada con Flask (Pallets, s. f.), concentra todos los servicios de inferencia: el clasificador de intenciones, el clasificador de imágenes y la lógica del agente. Los modelos se cargan una sola vez, al iniciar el servicio, y quedan en memoria para atender todas las solicitudes. Esta decisión reduce la latencia, porque evita volver a cargar ResNet50 en cada consulta, y centraliza el control de errores y el registro de eventos en un solo lugar.

### 3.2 Endpoints
La Tabla 2 describe los servicios expuestos.

**Tabla 2.** *Endpoints de la API de SermukaiBot*

| Método y ruta | Entrada | Salida | Uso |
|---|---|---|---|
| `GET /health` | — | Estado del servicio, modelos cargados y contadores de operación | Monitoreo desde la interfaz |
| `POST /chatbot` | JSON con el texto | Intención detectada y respuesta | Prueba aislada del chatbot |
| `POST /predict-image` | Imagen (JPG o PNG) | Artículo, confianza, tipo de seguimiento y sección | Prueba aislada del clasificador visual |
| `POST /agent` | Texto, imagen opcional, rol e identificador de sesión | Respuesta, plan de pasos, intención, artículo, confianza y regla aplicada | Punto de entrada principal de la interfaz |

Los endpoints `/chatbot` y `/predict-image` permiten probar cada componente por separado, lo cual resulta útil para las pruebas y para la depuración. El endpoint `/agent` es el que utiliza la aplicación web, ya que coordina a los otros dos y aplica las reglas y el planificador.

**[COMPLETAR: ejemplo real de solicitud y respuesta JSON de `/agent`, por ejemplo con la foto de una gorra y el texto «¿Cómo le asigno esto a un guardia?».]**

### 3.3 Manejo de errores
La API valida cada solicitud antes de procesarla y responde siempre con un formato uniforme que incluye un campo `ok`, un mensaje legible y un identificador único de la solicitud. Los casos contemplados son los siguientes: solicitudes sin texto ni imagen (código 400); archivos que superan el límite de 5 MB (código 413); extensiones distintas a JPG o PNG, o archivos que no son imágenes válidas (código 415); y fallas internas inesperadas (código 500), que se registran con su detalle técnico en el servidor pero se comunican al usuario con un mensaje general.

Del lado de la interfaz, cada llamada a la API tiene un tiempo máximo de espera. Si la API no responde o devuelve un error, la aplicación no se interrumpe: muestra un aviso y, en el caso del texto, recurre a las reglas del Avance 1 ejecutadas localmente. De esta forma, el sistema se degrada de manera controlada; pierde temporalmente la capacidad de reconocer fotos, pero sigue orientando al usuario.

### 3.4 Monitoreo
Cada solicitud se registra en un archivo de bitácora con su identificador, fecha y hora, endpoint, latencia en milisegundos, intención detectada, artículo y confianza, regla aplicada y estado final. A partir de estos registros, el endpoint `/health` calcula contadores de operación que la pestaña de Monitoreo presenta de forma visual. Aunque se trata de un monitoreo básico, permite detectar a tiempo problemas relevantes: un aumento en la tasa de consultas no reconocidas indica que faltan intenciones en el modelo; una tasa alta de fotos con baja confianza sugiere que las fotos reales difieren de las de entrenamiento; y un aumento en la latencia señala problemas de recursos en el servidor.

**[FIGURA 5: Fragmento real del archivo de bitácora de la API.]**

---

## 4. Despliegue en la nube

### 4.1 Arquitectura de despliegue
El despliegue utiliza los recursos contemplados en el proyecto base: GitHub, Streamlit Community Cloud y Cloudflare Tunnel. El código de la aplicación se aloja en un repositorio de GitHub, desde el cual Streamlit Community Cloud construye y publica la interfaz web en una URL pública. La API de Flask, que requiere TensorFlow y los modelos entrenados, se ejecuta en **[COMPLETAR: Google Colab / equipo local]** y se expone a internet mediante Cloudflare Tunnel, un servicio que crea una conexión segura de salida desde el servidor hacia la red de Cloudflare y le asigna una URL pública con HTTPS sin necesidad de abrir puertos ni configurar un servidor web (Cloudflare, s. f.).

**[FIGURA 6: Diagrama de despliegue: GitHub → Streamlit Community Cloud; API Flask → Cloudflare Tunnel; usuario → Streamlit → API.]**

### 4.2 Procedimiento
El procedimiento de despliegue consta de los siguientes pasos:

1. Exportar desde el notebook del Avance 2 los modelos entrenados: el clasificador de texto (vectorizador y SVM) con `joblib`, y la capa de clasificación de imágenes en formato Keras.
2. Iniciar la API de Flask en el entorno de ejecución, cargando los modelos al arrancar.
3. Ejecutar Cloudflare Tunnel apuntando al puerto de la API y obtener la URL pública del túnel.
4. Registrar esa URL como secreto (`API_URL`) en la configuración de la aplicación en Streamlit Community Cloud, de modo que no quede escrita en el código.
5. Publicar el repositorio en Streamlit Community Cloud, indicando el archivo principal y el archivo de dependencias.
6. Verificar el funcionamiento desde la URL pública: indicador de API en línea, una consulta de texto y una consulta con foto.

Se mantienen dos archivos de dependencias distintos: uno ligero para la interfaz (Streamlit y requests) y otro para la API (Flask, scikit-learn, TensorFlow, NLTK y Pillow). Esta separación reduce el tiempo de construcción en Streamlit Community Cloud y evita instalar en la interfaz bibliotecas que no utiliza.

**URL pública de la aplicación: [COMPLETAR]**
**[FIGURA 7: Captura de la aplicación funcionando desde la URL pública.]**

### 4.3 Limitaciones del despliegue
El esquema elegido es adecuado para un prototipo académico y para una demostración, pero tiene limitaciones que deben reconocerse. El túnel rápido de Cloudflare genera una URL distinta cada vez que se inicia, por lo que es necesario actualizar el secreto de Streamlit antes de cada sesión de uso. Si la API se ejecuta en Google Colab, la sesión se cierra tras un periodo de inactividad o al alcanzar su límite de tiempo, lo que detiene el servicio. Finalmente, la API atiende las solicitudes desde un solo proceso, lo que limita la cantidad de usuarios simultáneos. Estas limitaciones se analizan con más detalle en la sección de resultados.

---

## 5. Resultados

### 5.1 Pruebas funcionales
Las pruebas funcionales tuvieron como objetivo verificar que la aplicación integrada se comporta como se diseñó, tanto en los casos de uso normales como ante errores. Se diseñaron antes de ejecutarlas, con el resultado esperado de cada caso, y se ejecutaron desde la URL pública. La Tabla 3 resume los casos y sus resultados.

**Tabla 3.** *Resultados de las pruebas funcionales*

| # | Caso | Entrada | Resultado esperado | Resultado obtenido |
|---|---|---|---|---|
| 1 | Saludo | «Hola» | Bienvenida con los temas disponibles | [COMPLETAR] |
| 2 | Consulta de texto | «¿Cómo mando un radio a mantenimiento?» | Plan en Assets → Enviar a mantenimiento | [COMPLETAR] |
| 3 | Seguimiento por contexto | «¿Y cómo lo devuelvo?» después del caso 2 | Plan de devolución sin repetir el tema | [COMPLETAR] |
| 4 | Foto *Serialized* | Foto de un radio + «¿Cómo lo registro?» | Radio, tipo *Serialized*, pasos en Assets | [COMPLETAR] |
| 5 | Conflicto texto–foto | Foto de una gorra + «¿Cómo se la asigno a un guardia?» | Advertencia de *Quantity* y pasos en Stocks | [COMPLETAR] |
| 6 | Rol insuficiente | Rol Lector + «¿Cómo asigno un radio?» | Guardián bloquea y sugiere a quién acudir | [COMPLETAR] |
| 7 | Foto fuera de dominio | Foto de un perro | Pide otra foto por baja confianza | [COMPLETAR] |
| 8 | Consulta fuera de alcance | «¿Cuál es el precio del dólar?» | Mensaje de respaldo, sin inventar | [COMPLETAR] |
| 9 | Archivo inválido | PDF renombrado como JPG | Error 415 con mensaje claro | [COMPLETAR] |
| 10 | Archivo grande | Imagen de más de 5 MB | Error 413 con mensaje claro | [COMPLETAR] |
| 11 | API no disponible | Túnel detenido | Aviso en la interfaz y respuesta con reglas locales | [COMPLETAR] |

**[COMPLETAR: párrafo con el número de casos que coincidieron con lo esperado, la descripción de los que no y su causa. Incluye capturas de los casos 5, 6 y 7, que son los que mejor muestran el razonamiento del agente.]**

### 5.2 Desempeño de los modelos
Como referencia del desempeño de los componentes de percepción, se retoman las métricas obtenidas sobre los conjuntos de prueba del Avance 2. El clasificador de imágenes obtuvo una exactitud de 0.909 y un F1 macro de 0.91 sobre 154 fotos de examen (de un total de 770), con las confusiones más frecuentes entre **[COMPLETAR: revisa la matriz de confusión de Colab, por ejemplo uniforme y chaleco]**.

En el clasificador de intenciones fue necesario un ajuste. El agente requiere una medida de confianza para decidir si responde, si recurre a las reglas o si usa el mensaje de respaldo, pero la máquina de soporte vectorial lineal (`LinearSVC`) no entrega probabilidades. Por ello se envolvió en un calibrador (`CalibratedClassifierCV`) con validación cruzada de cinco particiones. Con el mismo examen, el modelo original obtuvo una exactitud de 0.811 y un F1 macro de 0.80, mientras que el calibrado, que es el que usa la API, obtuvo 0.736 y 0.73. La pérdida se explica porque, con solo 15 frases por intención, cada partición de la calibración entrena con muy pocos ejemplos. Se aceptó este costo porque la confianza es indispensable para la arquitectura del agente, y porque la capa reactiva y los patrones del Avance 1 compensan parte de los errores: en las pruebas automáticas, el agente resolvió correctamente las 31 intenciones de las conversaciones del Avance 1 usando solo reglas.

Estas cifras corresponden a conjuntos de prueba controlados: las frases fueron escritas por una sola persona y las fotos provienen de internet, por lo que no deben interpretarse como el desempeño esperado con empleados y fotos reales.

### 5.3 Desempeño del sistema
Se midió la latencia de punta a punta registrada en la bitácora de la API. Las consultas solo de texto tuvieron una latencia promedio de **[COMPLETAR] ms**, mientras que las consultas con foto promediaron **[COMPLETAR] ms**. La diferencia se explica porque el clasificador de texto es un modelo lineal muy ligero, mientras que ResNet50 realiza millones de operaciones por imagen. **[COMPLETAR: indica si la API corrió con CPU o GPU.]** A esto se suma el tiempo de red que introducen el túnel y la comunicación entre Streamlit y la API.

### 5.4 Escalabilidad
En su forma actual, la solución atiende adecuadamente a un número reducido de usuarios simultáneos, suficiente para la demostración y para un piloto con un grupo pequeño de empleados. El principal cuello de botella es la API: se ejecuta en un solo proceso y la inferencia de imágenes es la operación más costosa. Para un uso en producción se proponen tres medidas: alojar la API en un servidor o contenedor permanente con un nombre de dominio fijo, en lugar de un túnel temporal; ejecutar varios procesos de trabajo detrás de un servidor de aplicaciones como Gunicorn; y, si la demanda de fotos crece, sustituir ResNet50 por un modelo más ligero como EfficientNetB0 o MobileNet, o atender la inferencia de imágenes en un servicio separado que pueda escalar de forma independiente.

### 5.5 Mantenibilidad
La mantenibilidad se favoreció con tres decisiones de diseño. La primera es la separación entre la interfaz y la API, que permite modificar una sin afectar a la otra. La segunda es mantener la base de conocimiento (respuestas, pasos y roles mínimos) en un archivo de datos independiente del código, de modo que, cuando cambie la plataforma de inventario (por ejemplo, cuando se habilite la importación de CSV), basta con actualizar ese archivo. La tercera es conservar los modelos como archivos versionados, lo que permite reentrenarlos y reemplazarlos sin modificar la lógica del agente. El punto más frágil es la dependencia de la base de conocimiento respecto a la interfaz de la plataforma: si cambian los nombres de botones o menús, las respuestas quedarán desactualizadas, por lo que se recomienda revisarla en cada versión de la plataforma.

### 5.6 Demostración
La demostración funcional sigue un guion breve que recorre los componentes principales: una consulta de texto con su seguimiento por contexto; la foto de un radio con una acción de asignación y rol Operador, que produce un plan completo; la foto de una gorra con la misma acción, que produce la advertencia de *Quantity*; el cambio de rol a Lector, que activa el guardián de permisos; la foto de un objeto ajeno al inventario, que activa el umbral de confianza; y, finalmente, las pestañas de Registro de decisiones y Monitoreo, que muestran cómo razonó el agente en cada caso. **[COMPLETAR: enlace al video de la demostración, si se solicita.]**

---

## 6. Consideraciones éticas

### 6.1 Contexto del dominio
Las implicaciones éticas de SermukaiBot deben analizarse a partir de las características de su dominio. Se trata de una herramienta interna de una empresa de seguridad privada que orienta a sus empleados en el uso de una plataforma de inventario. El sistema es estrictamente informativo: no ejecuta acciones en la plataforma, no consulta datos reales del inventario y no toma decisiones sobre personas. Esto reduce de manera importante el riesgo de daño directo, pero no lo elimina, ya que una orientación equivocada puede llevar a registros incorrectos en el inventario de equipos de seguridad. Para el análisis se tomaron como referencia los principios de transparencia, justicia, no maleficencia, responsabilidad y privacidad, que son los más recurrentes en las guías internacionales de ética de la inteligencia artificial (Jobin et al., 2019; UNESCO, 2021).

### 6.2 Transparencia y exceso de confianza
Un riesgo central de cualquier asistente es que el usuario confíe en sus respuestas más de lo que debería. Las redes neuronales modernas tienden a estar mal calibradas, es decir, a expresar confianzas altas incluso cuando se equivocan (Guo et al., 2017). En el caso del clasificador de imágenes, la función *softmax* siempre reparte el 100 % de la probabilidad entre las seis clases conocidas, por lo que no puede afirmar que un objeto no pertenece al inventario. Para mitigarlo, el agente muestra siempre su nivel de confianza, se abstiene de responder cuando la confianza es menor al 60 % y explica qué regla lo llevó a cada respuesta. El registro de decisiones refuerza esta transparencia, ya que permite revisar después por qué el agente respondió de cierta forma. Aun así, el umbral se fijó de manera empírica y no está calibrado, lo cual se reconoce como una limitación.

### 6.3 Sesgo y representatividad de los datos
Los datos de entrenamiento presentan sesgos conocidos. Las frases del clasificador de intenciones fueron redactadas por una sola persona, por lo que reflejan su manera de expresarse y no necesariamente la de todos los empleados, que pueden usar regionalismos, abreviaturas o errores ortográficos. Las fotografías se obtuvieron de buscadores de internet y, en su mayoría, son imágenes de catálogo con fondo blanco y buena iluminación, muy distintas de las fotos que tomaría un empleado en un almacén. Este fenómeno, conocido como sesgo de conjunto de datos o cambio de dominio (Torralba y Efros, 2011), puede hacer que el sistema funcione peor para ciertos usuarios o en ciertas condiciones. La mitigación propuesta es recolectar frases y fotos reales de los empleados, con su consentimiento, y volver a evaluar los modelos con ellas.

### 6.4 Privacidad
Las fotografías que envían los usuarios pueden incluir de forma incidental a personas, rostros, gafetes o instalaciones de los clientes de la empresa. Por ello, la API procesa las imágenes en memoria y no las almacena en disco. La bitácora registra únicamente el resultado de la clasificación, la intención y los datos técnicos de la solicitud, sin guardar la imagen ni datos personales. Se recomienda, además, informar a los usuarios en la interfaz que no deben fotografiar personas ni documentos, y que sus consultas se registran de forma anónima con fines de mejora.

### 6.5 Responsabilidad y autonomía humana
El agente no sustituye el criterio del empleado ni el de su supervisor. Todas las acciones en la plataforma las ejecuta una persona, y el agente se limita a orientar. Además, el rol del usuario se declara en la conversación y no se valida contra su sesión real, por lo que el agente podría explicar a una persona sin permisos cómo realizar una acción reservada. Este riesgo es acotado, ya que la plataforma aplica sus propios controles de acceso y el usuario no podrá ejecutar la acción, pero se reconoce como una limitación. En la versión integrada a la plataforma, el rol debe obtenerse del token de sesión.

### 6.6 Impacto en el trabajo
El propósito de SermukaiBot es acortar la curva de aprendizaje y reducir las interrupciones a los supervisores por dudas básicas, no reemplazar a las personas que capacitan o supervisan. Al resolver las preguntas operativas repetitivas, se busca que los supervisores dediquen su tiempo a tareas de mayor valor. Para que este efecto sea positivo, el bot debe presentarse como un apoyo y siempre debe ofrecer la alternativa de acudir a una persona cuando la respuesta no sea suficiente.

---

## 7. Conclusiones

El proyecto final permitió integrar en una sola solución los componentes desarrollados a lo largo del curso. El chatbot del Avance 1 aportó el conocimiento del dominio y el manejo del contexto conversacional; el Avance 2 aportó la capacidad de aprendizaje automático para interpretar texto e imágenes; y el agente inteligente híbrido aportó la capacidad de coordinarlos y de decidir. El resultado es un asistente que no solo responde preguntas, sino que razona con la información disponible: combina lo que el usuario escribe con lo que muestra en una foto, considera su rol y construye un plan de pasos adecuado a su situación.

El aprendizaje más relevante fue que el valor del sistema surge de la integración más que de cada modelo por separado. El caso de la gorra que un empleado intenta asignar como si fuera un radio lo ilustra bien: ni el clasificador de texto ni el de imágenes podrían detectar el error por sí solos, pero el agente, al combinar ambas percepciones con el conocimiento del catálogo, sí puede corregirlo. Asimismo, la separación entre la interfaz en Streamlit y la API en Flask demostró ser una decisión acertada para el despliegue y el mantenimiento.

Las principales limitaciones son la diferencia entre los datos de entrenamiento y las condiciones reales de uso, la falta de una clase de rechazo para objetos ajenos al inventario, la validación del rol basada en lo que declara el usuario y un esquema de despliegue adecuado para un prototipo, pero no para producción. Como siguientes pasos se proponen: recolectar frases y fotos reales de los empleados para reentrenar y evaluar los modelos; agregar una clase «otro» y calibrar el umbral de confianza; ajustar finamente las últimas capas de la red con aumento de datos; leer el rol del usuario desde el token de sesión; desplegar la API en un servidor permanente; e integrar el asistente como un widget «ChatBot» dentro de la propia plataforma de inventario, que fue la visión planteada desde el primer avance.

**[COMPLETAR: una o dos frases con tu valoración personal del aprendizaje en el curso, si el formato lo permite.]**

---

## 8. Referencias

Abadi, M., Barham, P., Chen, J., Chen, Z., Davis, A., Dean, J., Devin, M., Ghemawat, S., Irving, G., Isard, M., Kudlur, M., Levenberg, J., Monga, R., Moore, S., Murray, D. G., Steiner, B., Tucker, P., Vasudevan, V., Warden, P., … Zheng, X. (2016). TensorFlow: A system for large-scale machine learning. En *12th USENIX Symposium on Operating Systems Design and Implementation (OSDI 16)* (pp. 265–283). USENIX Association.

Bird, S., Klein, E. y Loper, E. (2009). *Natural language processing with Python*. O'Reilly Media.

Cloudflare. (s. f.). *Cloudflare Tunnel*. Recuperado el [fecha] de https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/

Deng, J., Dong, W., Socher, R., Li, L.-J., Li, K. y Fei-Fei, L. (2009). ImageNet: A large-scale hierarchical image database. En *2009 IEEE Conference on Computer Vision and Pattern Recognition* (pp. 248–255). IEEE. https://doi.org/10.1109/CVPR.2009.5206848

Guo, C., Pleiss, G., Sun, Y. y Weinberger, K. Q. (2017). On calibration of modern neural networks. En *Proceedings of the 34th International Conference on Machine Learning* (pp. 1321–1330). PMLR.

He, K., Zhang, X., Ren, S. y Sun, J. (2016). Deep residual learning for image recognition. En *2016 IEEE Conference on Computer Vision and Pattern Recognition* (pp. 770–778). IEEE. https://doi.org/10.1109/CVPR.2016.90

Jobin, A., Ienca, M. y Vayena, E. (2019). The global landscape of AI ethics guidelines. *Nature Machine Intelligence, 1*(9), 389–399. https://doi.org/10.1038/s42256-019-0088-2

Pallets. (s. f.). *Flask documentation*. Recuperado el [fecha] de https://flask.palletsprojects.com/

Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., Blondel, M., Prettenhofer, P., Weiss, R., Dubourg, V., Vanderplas, J., Passos, A., Cournapeau, D., Brucher, M., Perrot, M. y Duchesnay, É. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research, 12*, 2825–2830.

Russell, S. y Norvig, P. (2021). *Artificial intelligence: A modern approach* (4.ª ed.). Pearson.

Streamlit. (s. f.). *Streamlit documentation*. Recuperado el [fecha] de https://docs.streamlit.io/

Torralba, A. y Efros, A. A. (2011). Unbiased look at dataset bias. En *2011 IEEE Conference on Computer Vision and Pattern Recognition* (pp. 1521–1528). IEEE. https://doi.org/10.1109/CVPR.2011.5995347

UNESCO. (2021). *Recomendación sobre la ética de la inteligencia artificial*. Organización de las Naciones Unidas para la Educación, la Ciencia y la Cultura.

[COMPLETAR: agrega el material del curso (temas 12 y 13) y cualquier otra fuente que hayas usado en tus primeras 6 cuartillas.]
