# SermukaiBot · Arquitectura principal

Diagrama construido a partir de los notebooks `Proyecto_Avance1_SermukaiBot.ipynb` (**A1**) y `SermukaiBot_Avance_2.ipynb` (**A2**). Reúne los componentes de los dos avances y marca de cuál proviene cada uno.

> **Nota:** en el código actual los dos avances no están conectados. El motor de reglas NLTK (A1) y el clasificador TF-IDF + SVM (A2) son dos implementaciones de la misma etapa, la clasificación de intención. A2 sustituye a A1 en esa etapa. El contexto de sesión (tema, rol, pendiente) solo existe en A1.

```mermaid
flowchart TB
    %% ============ ① OFFLINE: entrenamiento y conocimiento (Google Colab) ============
    subgraph KB1["① Offline · Base de conocimiento por reglas · A1"]
        VOCAB["Vocabulario del dominio<br/>ASSET, STOCK, CATALOGO, UBICACION,<br/>MANTENIMIENTO, ROLES, CREAR, EDITAR, ELIMINAR"]
        BASE["BASE de intenciones<br/>(intención, patrón regex, rol mínimo,<br/>respuesta, detalle)<br/>patrones con todas() / alguna() / o()"]
        VOCAB --> BASE
    end

    subgraph TXT["① Offline · Pipeline de texto · A2"]
        DS["Dataset de intenciones<br/>14 intenciones × 15 frases = 210"]
        PRE_T["Preprocesamiento (4 técnicas)<br/>tokenizar → normalizar →<br/>quitar stopwords → stemming Snowball"]
        CV["Validación cruzada 5-fold<br/>SVM lineal vs Naive Bayes → SVM"]
        SPLIT_T["Split 75 / 25 estratificado"]
        TRAIN_T["TF-IDF + LinearSVC"]
        MET_T["Métricas: accuracy, precision,<br/>recall, F1 macro + matriz de confusión<br/>+ análisis de errores por intención"]
        REFIT["Reentrenar con las 210 frases"]
        DS --> PRE_T --> CV --> SPLIT_T --> TRAIN_T --> MET_T --> REFIT
    end

    subgraph IMG["① Offline · Pipeline de imagen · A2"]
        CLS["6 clases: radio, uniforme, gorra,<br/>chaleco, botas, linterna<br/>4 búsquedas ES/EN por clase"]
        CRAWL["Descarga web<br/>Bing (40 por búsqueda)<br/>DuckDuckGo si &lt; 60 por clase"]
        CLEAN["Limpieza automática<br/>dañadas · &lt; 120 px · duplicadas (hash MD5)<br/>→ JPG RGB 224×224"]
        REV["Revisión manual de muestra"]
        ZIP[("sermukai_imagenes.zip")]
        SPLIT_I["Split 80 / 20 estratificado"]
        RESNET_T["ResNet50 congelada (ImageNet)<br/>→ vector de 2,048 características"]
        HEAD_T["Cabeza nueva: Dropout 0.4 +<br/>Dense 6 softmax · class_weight · 25 épocas"]
        MET_I["5 evidencias: accuracy, precision,<br/>recall, F1 + matriz de confusión"]
        CLS --> CRAWL --> CLEAN --> REV --> ZIP --> SPLIT_I --> RESNET_T --> HEAD_T --> MET_I
    end

    %% ============ ② Modelos y tablas que se usan en ejecución ============
    subgraph ART["② Modelos y tablas de conocimiento"]
        M_RULES["nltk.chat Chat<br/>+ ROL_MINIMO / DETALLE · A1"]
        M_TXT["modelo_texto<br/>TF-IDF + LinearSVC · A2"]
        M_IMG["ResNet50 + cabeza softmax · A2"]
        MAP["Mapa artículo → TIPO<br/>radio = Serialized → Assets<br/>resto = Quantity → Stocks · A2"]
        RESP["RESPUESTAS / PASOS / RESPALDO · A2"]
    end

    BASE --> M_RULES
    REFIT --> M_TXT
    HEAD_T --> M_IMG

    %% ============ ③ ONLINE: ejecución de una consulta ============
    USER(["③ Online · Empleado (Lector / Operador / Administrador)<br/>texto + foto opcional"])

    subgraph R1["③ Intención por reglas · A1"]
        NORM["normalizar()<br/>minúsculas, sin acentos ni signos"]
        DET["detectar()<br/>primera regla que coincide"]
        FOLLOW["Seguimiento por contexto<br/>si es «desconocida» y hay tema:<br/>agrega palabra del tema y reintenta"]
        NORM --> DET --> FOLLOW
    end

    subgraph R2["③ Intención por ML · A2"]
        PRE_O["preprocesar()<br/>(4 técnicas)"]
        KNOWN{"¿Alguna palabra<br/>conocida por TF-IDF?"}
        SVM["LinearSVC → intención"]
        PRE_O --> KNOWN -- sí --> SVM
    end

    subgraph VIS["③ Reconocimiento de foto · A2"]
        FEAT["ResNet50 → 2,048 características"]
        SOFT["softmax → artículo + confianza"]
        THR{"¿confianza ≥ 0.60?"}
        FEAT --> SOFT --> THR
    end

    CTX[("Contexto de sesión · A1<br/>tema · rol · pendiente · rol_preguntado")]

    subgraph OUT1["③ Respuesta · A1"]
        ROLE["nota_rol()<br/>compara rol del usuario con rol mínimo:<br/>pregunta el rol o advierte si no alcanza"]
        CONF["Confirmación<br/>«¿Te sirvió?» → si «no», muestra DETALLE"]
        ROLE --> CONF
    end

    subgraph OUT2["③ Respuesta · A2"]
        COMB["responder(texto, foto)<br/>intención + artículo → tipo y sección;<br/>aviso si acción de Asset sobre artículo Quantity"]
        FALLBACK["Respaldo: «No identifiqué tu consulta…»"]
        RETRY["Pide otra foto con buena luz"]
    end

    ANS(["Respuesta informativa paso a paso<br/>(no ejecuta acciones en la plataforma)"])

    %% ---- flujo online ----
    USER -- texto --> NORM
    USER -- texto --> PRE_O
    USER -- foto --> FEAT

    M_RULES -.-> DET
    M_TXT -.-> SVM
    M_IMG -.-> FEAT

    FOLLOW --> ROLE
    FOLLOW <-.-> CTX
    ROLE <-.-> CTX
    CONF <-.-> CTX
    CONF --> ANS

    KNOWN -- no --> FALLBACK
    SVM --> COMB
    THR -- sí --> COMB
    THR -- no --> RETRY
    MAP -.-> COMB
    RESP -.-> COMB
    COMB --> ANS
    FALLBACK --> ANS
    RETRY --> ANS

    %% ============ estilos ============
    classDef a1 fill:#E3F2FD,stroke:#1565C0,color:#0D2A4A
    classDef a2 fill:#FFF3E0,stroke:#E65100,color:#4A2300
    classDef neutral fill:#F5F5F5,stroke:#616161,color:#212121

    class BASE,VOCAB,M_RULES,NORM,DET,FOLLOW,CTX,ROLE,CONF a1
    class DS,PRE_T,CV,SPLIT_T,TRAIN_T,MET_T,REFIT,CLS,CRAWL,CLEAN,REV,ZIP,SPLIT_I,RESNET_T,HEAD_T,MET_I,M_TXT,M_IMG,MAP,RESP,PRE_O,KNOWN,SVM,FEAT,SOFT,THR,COMB,FALLBACK,RETRY a2
    class USER,ANS neutral
```

## Leyenda

| Color | Origen |
|---|---|
| Azul | Avance 1: asistente por reglas con Python y NLTK, con contexto de sesión |
| Naranja | Avance 2: versión multimodal con TF-IDF + SVM para texto y ResNet50 para imagen |
| Gris | Común a ambos: el usuario y la respuesta |

- **Flechas sólidas:** flujo de datos o de control.
- **Flechas punteadas de un sentido:** un modelo o tabla que se consulta en ejecución.
- **Flechas punteadas de doble sentido (con la sesión):** lectura y escritura del contexto (`tema`, `rol`, `pendiente`).

## Componentes por capa

1. **Entrenamiento y construcción del conocimiento.** En A1 el conocimiento se escribe a mano como reglas regex. En A2 se aprenden dos modelos: el de intenciones a partir de 210 frases y el de artículos a partir de fotos descargadas de la web y limpiadas.
2. **Modelos y tablas.** Son los artefactos que se usan en ejecución: el `Chat` de NLTK con sus tablas de rol mínimo y detalle, `modelo_texto`, la cabeza sobre ResNet50, el mapa de artículo a tipo de seguimiento y sección, y los textos de respuesta.
3. **Ejecución.** La consulta pasa por la clasificación de intención (reglas en A1 o SVM en A2). Si hay foto, también pasa por el reconocimiento de imagen (A2). Al final se construye la respuesta:
   - En A1 se consulta el rol y se pide confirmación usando la sesión.
   - En A2 se combinan la intención y el artículo, y se aplican el umbral de confianza de 0.60 y el respaldo.

En ambos casos el bot solo informa: no consume APIs ni modifica el inventario.
