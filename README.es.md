# Asistente de normativa técnica (RAG)

[English](README.md) · **Español**

> La versión de referencia es la inglesa. Si alguna vez no coinciden, manda la inglesa.

Preguntas en lenguaje natural sobre normativa técnica española de instalaciones, con respuestas que **citan el artículo exacto** en el que se apoyan, para que cada respuesta se pueda verificar. Todo se ejecuta en local: los documentos no salen de la máquina.

El corpus actual es el **RITE** (Reglamento de Instalaciones Térmicas en los Edificios, Real Decreto 1027/2007, `BOE-A-2007-15820`, texto consolidado del 2 de agosto de 2022).

**Un proyecto de aprendizaje.** Construyo este RAG para aprender sus conceptos de principio a fin —chunking, embeddings, búsqueda vectorial, generación con citas y evaluación—, primero en Python llano, para ver qué hace cada pieza, y después con LangChain, comparados con las mismas métricas.

🎬 **Vídeos explicativos** (resúmenes generados con NotebookLM a partir de la documentación del proyecto): [1 · Anatomía de un RAG](https://youtu.be/34I0Dvcxy8s) · [2 · Auditar un RAG paso a paso](https://youtu.be/9KM8fFUDQXw)

> **Estado (diciembre de 2026):** las Fases 0, 1 y 2 están terminadas: un RAG mínimo en Python llano funciona de principio a fin y tiene una línea base medida. La Fase 2B (port a LangChain) está terminada: las mismas respuestas dentro del ruido, nada de ahorro de código y 15 paquetes más. La Fase 3 (Docker) está terminada: `docker compose up` levanta el sistema entero (interfaz de Streamlit + Postgres con pgvector), con los mismos resultados de evaluación y una métrica que ya no cambia de un día para otro. La Fase 4 (API) está terminada: el RAG lo sirve FastAPI con esquemas Pydantic y documentación automática, y la interfaz de Streamlit es ahora un cliente de esa API. Tareas al detalle: [`docs/plan.md`](docs/plan.md) · Registro de decisiones: [`docs/decisions.es.md`](docs/decisions.es.md).

```
> python -m rag_normainst.pipeline "¿Qué temperatura operativa se exige en invierno?"

21...23 ºC [1]

fuentes:
  [1] RITE, IT 1.1.4.1.2. Temperatura operativa y humedad relativa (pág. 29)
```

---

## Contenido

1. [La historia en 90 segundos](#la-historia-en-90-segundos)
2. [Vídeos explicativos](#vídeos-explicativos)
3. [Arquitectura](#arquitectura)
4. [Cómo se planificó el proyecto](#cómo-se-planificó-el-proyecto)
5. [Cómo se construyó, fase a fase](#cómo-se-construyó-fase-a-fase)
6. [Resultados de la evaluación](#resultados-de-la-evaluación)
7. [Principales decisiones de diseño](#principales-decisiones-de-diseño)
8. [Cómo se ejecuta](#cómo-se-ejecuta)
9. [Estructura del repositorio](#estructura-del-repositorio)
10. [Datos y derechos de autor](#datos-y-derechos-de-autor)

---

## La historia en 90 segundos

He construido un asistente local que responde preguntas sobre el RITE y cita el artículo de cada respuesta. Está escrito primero en Python llano, sin frameworks, para poder explicar cada paso: troceado del PDF del BOE según su estructura, embeddings multilingües, un almacén vectorial y un prompt en el que el modelo solo puede citar etiquetas numeradas, que el código convierte después en referencias reales. No puede inventarse un número de artículo.

Antes de mejorar nada, construí la evaluación: un golden set de 42 preguntas corregido por código, midiendo por separado la recuperación y la generación. La línea base acierta el 76 % de las preguntas y nunca inventa una respuesta cuando el reglamento no la contiene.

La evaluación encontró el punto débil de verdad: **las prohibiciones**. El usuario dice «caldera de carbón» o «trastero»; el reglamento dice «combustibles sólidos de origen fósil» y «locales no habitables». La búsqueda semántica no encuentra el artículo y el modelo contesta «Sí, puede» a partir de fragmentos que no vienen al caso. Recuperar más fragmentos no ayuda (hit@10 = hit@5). Ese fallo es el que tienen que arreglar las fases siguientes (reescritura de la pregunta, búsqueda híbrida, re-ranking), y se medirán contra esta línea base.

---

## Vídeos explicativos

Vídeos cortos que explican cada fase, generados con **NotebookLM** a partir de los documentos del proyecto (briefing, plan, registro de decisiones y resultados).

| Fase | Vídeo | Qué cuenta |
| --- | --- | --- |
| Visión general | _enlace pendiente_ | El problema, el plan y por qué las fases van en este orden |
| Fase 1 · RAG mínimo | [1 · Anatomía de un RAG](https://youtu.be/34I0Dvcxy8s) | Extracción, chunking, embeddings, almacén vectorial, prompt con citas |
| Fase 2 · Evaluación | [2 · Auditar un RAG paso a paso](https://youtu.be/9KM8fFUDQXw) | Golden set, hit@k / recall@k / MRR, corrección por código, LLM como juez |

<!--
Cómo añadir un vídeo:
- YouTube (recomendado): súbelo (puede ser "oculto") y usa una miniatura que enlace:
  [![Vídeo Fase 1](https://img.youtube.com/vi/ID_DEL_VIDEO/hqdefault.jpg)](https://www.youtube.com/watch?v=ID_DEL_VIDEO)
- MP4 en GitHub: edita el README en github.com y arrastra el .mp4 (máx. 10 MB en el plan gratuito)
  al editor; GitHub inserta un enlace user-attachments que se reproduce en la página.
-->

Para saber más: [HNSW: el índice detrás de la búsqueda semántica](https://www.youtube.com/watch?v=1nXHi0dIvUU), el índice de vecinos aproximados que usa Chroma.

---

## Arquitectura

```mermaid
flowchart LR
    subgraph Ingesta["Ingesta (una vez)"]
        A[PDF del RITE<br/>BOE, consolidado] --> B[extract.py<br/>líneas + señales de maquetación]
        B --> C[chunk.py<br/>un chunk por artículo / IT / definición]
        C --> D[embeddings.py<br/>multilingual-e5-base, CPU]
        D --> E[(Postgres + pgvector<br/>417 chunks, búsqueda exacta)]
    end
    subgraph Consulta["Consulta"]
        Q[Pregunta] --> R[retrieve.py<br/>búsqueda por id si se nombra un artículo,<br/>si no, top-5 por similitud del coseno]
        E --> R
        R --> G[generate.py<br/>fragmentos numerados 1..k<br/>qwen3:4b-instruct con Ollama]
        G --> S[Respuesta + citas<br/>etiquetas traducidas por código]
    end
    subgraph Evaluacion["Evaluación"]
        GS[golden_set.jsonl<br/>42 preguntas] --> RE[run_eval.py]
        S --> RE
        RE --> M[metrics.py: recuperación + corrección<br/>judge.py: alarma de fidelidad]
    end
```

Todas las versiones del pipeline están detrás de la misma interfaz, `answer(question) -> Answer` (texto, citas, ids recuperados), así que el script de evaluación compara la versión en Python llano y la de LangChain sin saber qué hay detrás.

**Contenedores (Fases 3-4).** Todo menos el LLM corre en Docker. Ollama se queda en el equipo para usar la GPU, y los contenedores llegan a él por `host.docker.internal`. La interfaz solo habla con la API, por HTTP.

```mermaid
flowchart LR
    subgraph Host["Equipo (Windows)"]
        O[Ollama + GPU<br/>qwen3:4b-instruct]
        subgraph Compose["docker compose"]
            UI[ui · Streamlit<br/>localhost:8501<br/>imagen ligera]
            API[api · FastAPI + RAG<br/>localhost:8000/docs]
            APP[app · línea de órdenes,<br/>ingesta, evaluación]
            DB[(db · Postgres 18 + pgvector<br/>volumen pgdata)]
            PGA[pgadmin · opcional<br/>localhost:5050]
        end
    end
    UI -->|HTTP + JSON| API
    API --> DB
    APP --> DB
    PGA --> DB
    API -->|host.docker.internal| O
    APP -->|host.docker.internal| O
```

---

## Cómo se planificó el proyecto

El proyecto partió de un briefing escrito con un objetivo: **entender cada pieza lo bastante bien como para defenderla en una entrevista técnica**. Un proyecto terminado que no se sabe explicar no vale nada aquí. Ese objetivo dio forma al plan:

- **Concepto antes que código.** Antes de cada pieza: qué problema resuelve, qué opciones hay y sus compromisos, y cuándo *no* usarla.
- **Cada fase termina en algo que funciona,** con commit, README actualizado y entrada en el registro de decisiones.
- **La evaluación va segunda, no al final.** Sin línea base, cualquier «mejora» posterior es cuestión de fe.
- **Python llano antes que frameworks.** LangChain entra solo cuando el mecanismo ya se entiende y está medido.

| Fase | Contenido | Estimación | Estado |
| --- | --- | --- | --- |
| 0 | Repositorio, esqueleto del paquete, registro de decisiones | 2 h | ✅ |
| 1 | RAG mínimo en Python llano | 14 h | ✅ |
| 2 | **Evaluación** y línea base v0 | 8 h | ✅ |
| 2B | Port a LangChain, misma interfaz y misma evaluación | 6 h | ✅ |
| 3 | Docker: contenedor de la app + Postgres/pgvector | 12 h | ✅ |
| 4 | FastAPI + Pydantic + Streamlit | 8 h | ✅ |
| 5 | Búsqueda híbrida y re-ranking | 10 h | ⬜ |
| 6 | Grafo de conocimiento y Graph-RAG (Neo4j) | 20 h | ⬜ |
| 7 | Function calling a mano y después agentes (LangGraph) | 12 h | ⬜ |
| 8 | Orquestación de la ingesta con Airflow (opcional) | 20 h | ⬜ |

Las fases 0 a 4 son el proyecto; de la 5 en adelante son extensiones, cada una dirigida a un fallo concreto o a una carencia. La Fase 2B se añadió al briefing original para que la comparación con el framework salga con números, no con opiniones.

---

## Cómo se construyó, fase a fase

### Fase 0 · Esqueleto

Repositorio público en GitHub con el `.env` en el `.gitignore` desde el primer commit, un paquete instalable (`src/` layout, `pip install -e .`) y las tres primeras decisiones:

- **ADR-001** primero Python llano, LangChain después.
- **ADR-002** tamaño del modelo limitado por la GPU: una GTX 1650 de 4 GB, de los que el escritorio de Windows ya ocupa unos 2. Un modelo de 7B no cabe; uno de 3-4B en Q4, sí.
- **ADR-003** conda solo aporta el intérprete de Python 3.12; las dependencias van en `pyproject.toml` y se instalan con pip, igual que lo hará un Dockerfile en la Fase 3.

### Fase 1 · RAG mínimo sin frameworks

Construida en cinco piezas, cada una con sus pruebas y, cuando hizo falta, su registro de decisión.

1. **Extracción** (`ingest/extract.py`, ADR-004). El PDF del BOE se lee con PyMuPDF línea a línea, conservando las señales de maquetación (proporción de negrita, tamaño de letra, posición, página impresa) en vez de aplanarlo a texto. Se elimina la maquetación del BOE (portada, índice, cabeceras, pies) y el extractor para con un error si no encuentra el inicio del cuerpo, para no indexar nunca el índice por descuido. Se guarda el SHA-256 del PDF para saber si un cambio en los resultados viene del código o del corpus.
2. **Chunking** (`ingest/chunk.py`, ADR-005). No por tamaño fijo: **un chunk por artículo, sección de instrucción técnica (IT) o definición**, que es la unidad que usa el propio reglamento y la que se cita. Las unidades largas se parten por sus apartados numerados hasta 250 palabras. Cada chunk lleva su ruta de títulos («Parte > Capítulo > IT…») para el embedding y un id estable y legible (`RITE:IT-1.1.4.1.2`). Resultado: 417 chunks, todo el texto conservado y salida determinista.
3. **Embeddings e índice** (`embeddings.py`, `store.py`, ADR-006). `intfloat/multilingual-e5-base` en CPU, guardado en Chroma embebido. La longitud de los chunks se **midió en tokens** con el tokenizer del propio modelo: con 300 palabras, 7 chunks superaban la ventana de 512 tokens, así que el límite bajó a 250 y la indexación para con un error en vez de truncar en silencio.
4. **Recuperación** (`retrieve.py`). Top-k por similitud del coseno, más un atajo: si la pregunta nombra una IT o un artículo, ese chunk se busca primero por id. La búsqueda semántica es mala con códigos y números; esto arregló el primer fallo de ese tipo.
5. **Generación** (`generate.py`, `pipeline.py`, ADR-007). El prompt numera los fragmentos `[1]…[k]` y el modelo solo puede escribir esas etiquetas; el código las traduce a artículo, título y página a partir de los metadatos. Si los fragmentos no contienen la respuesta, el modelo debe contestar exactamente «No consta en el RITE.». Temperatura 0; el código para si el prompt fuera a desbordar la ventana de 4096 tokens en lugar de dejar que Ollama lo recorte sin avisar. Modelo: `qwen3:4b-instruct` (la etiqueta `qwen3:4b` siempre razona antes de responder; el de 1,7B no era más rápido en total y no citaba).

### Fase 2 · Evaluar antes de mejorar

> **La idea.** «Parece que funciona» no es una medida. Un RAG puede fallar en dos sitios distintos: puede **encontrar los pasajes equivocados**, o puede **responder mal con los correctos**. Cada fallo se arregla de una forma distinta (mejor búsqueda en el primer caso, mejor prompt o mejor modelo en el segundo), así que se miden por separado, sobre un conjunto fijo de preguntas cuya respuesta correcta se conoce de antemano: el **golden set**.

Este tipo de trabajo ya lo hacía en producción (verificación de alucinaciones, cuadros de mando que enseñaban dónde fallaba un clasificador, pruebas de no regresión antes de cambiar un prompt). Esta fase le puso el vocabulario estándar y lo llevó más lejos.

**1. El golden set** (`eval/golden_set.jsonl`). 42 preguntas de 14 tipos: definiciones, umbrales, valores en tablas, obligaciones, prohibiciones… Para cada una anoté la respuesta esperada, las unidades del reglamento que la apoyan y los datos que tienen que aparecer (o no pueden aparecer) en una respuesta correcta.

- **6 preguntas no tienen respuesta en el RITE.** Comprueban que el sistema dice «No consta» en lugar de inventar.
- **8 preguntas se apartan** (*holdout*) y no se miran mientras se ajusta el sistema, para que los números finales no salgan inflados por haber ajustado al examen.
- Las fuentes esperadas se anotan **por unidad del reglamento** (artículo, IT, definición), no por id de chunk, para que el conjunto sobreviva a cualquier cambio futuro en el chunking.

**2. Medir la recuperación: ¿llegó al modelo el artículo correcto?** (`metrics.py`)

- **hit@k**: la proporción de preguntas con al menos un artículo correcto entre los k primeros resultados.
- **recall@k**: cuando una pregunta necesita varios artículos, la proporción de ellos que se encontraron.
- **MRR** (*mean reciprocal rank*): premia encontrar el artículo correcto *pronto*. El primer puesto vale 1, el segundo 1/2, el tercero 1/3… y se promedia sobre todas las preguntas.

**3. Medir las respuestas, por código.** Para cada pregunta, el código comprueba que están los datos obligatorios (p. ej. «21» y «23 ºC»), que no están los prohibidos, que «No consta» aparece exactamente cuando toca y que se citan las unidades esperadas. Es estricto y no entiende de estilo, pero es reproducible y gratis. Después cada respuesta incorrecta se clasifica: ¿llegaron al modelo los datos necesarios? Si no, es un **fallo de recuperación**; si llegaron, un **fallo de generación**.

**4. Un LLM como juez, calibrado.** El código no sabe si una respuesta es *fiel*, es decir, si dice solo lo que dicen los pasajes. Para eso usé el modelo de lenguaje como juez (`judge.py`). Un juez hay que validarlo antes de fiarse de él, así que comparé sus veredictos con etiquetas de referencia en 30 respuestas (`eval/calibrate.py`): coincidió en 28 (kappa de Cohen 0,71, acuerdo descontando el azar), **pero dejó pasar 2 de las 5 respuestas infieles**, entre ellas «Sí, puedes instalar una caldera de carbón en una casa nueva». Por eso el juez es una alarma y la nota oficial la pone el código (ADR-008).

**5. Revisar al revisor.** Leer a mano cada fallo destapó 3 errores en el código de corrección y 3 en el solucionario, todos arreglados antes de publicar la línea base. Una evaluación también es software, y también tiene errores.

**Lo que encontró:** el cuello de botella es la recuperación (en 7 de las 10 respuestas incorrectas los datos nunca llegaron al modelo), y la peor categoría son las prohibiciones, porque el usuario y el reglamento usan palabras distintas. Los números están en [Resultados de la evaluación](#resultados-de-la-evaluación).

### Fase 2B · El mismo RAG con LangChain

> **La idea.** Un framework ahorra código, pero también toma decisiones por ti: un prompt por defecto, un número de resultados por defecto, una distancia por defecto, una forma de trocear por defecto. Para saber qué te da y qué te esconde, construí el mismo RAG con él y lo pasé por el mismo examen. La comparación solo es justa si todo lo demás es igual, así que la versión con LangChain (`src/rag_normainst/langchain_port/`) está detrás de la misma interfaz `answer()` y **reutiliza mi chunker y mi índice**: cualquier diferencia viene del framework. Se instala como extra opcional: `python -m pip install -e ".[dev,langchain]"`.

**El resultado, con números:**

| | Python llano (v0) | Port a LangChain |
| --- | --- | --- |
| Recuperación: hit@5 · MRR (mismo día) | 0,86 · 0,70 | 0,86 · 0,70 (41/42 listas idénticas) |
| Generación: correctas · completas | 0,76 · 0,74 | 0,79 · 0,76 (la diferencia es 1 pregunta, ruido de HNSW) |
| Respuestas idénticas palabra por palabra | — | 32 de 42 (mismo prompt, mismo modelo, temperatura 0) |
| Líneas de código propias (recuperación + generación, sin comentarios) | 238 | 138, más unas 35 reutilizadas de Python llano |
| Paquetes añadidos | — | 3 directos, 15 en total |

En resumen: las mismas respuestas salvo ruido, unas 100 líneas de código propio menos y 15 paquetes más que mantener.

**Lo que aprendí:**

- **La trampa son los valores por defecto.** El modelo de embeddings e5 necesita los prefijos `query:` y `passage:`. Sin ellos, 40 de las 42 listas de resultados cambian y el hit@5 baja de 0,89 a 0,83, sin ningún error ni aviso. Lo mismo pasa con `k` (4 por defecto, aquí 5) y con la distancia que usa LangChain en las colecciones nuevas (L2 por defecto, aquí coseno). Ahora una prueba comprueba que el prompt de LangChain es idéntico, carácter a carácter, al escrito a mano.
- **Lo que el framework no trae, lo escribes igual.** Todo lo propio de este proyecto hubo que escribirlo a mano: una clase `Embeddings` con los prefijos, un retriever que busca por id la «IT x.y.z» citada y el paso que convierte `[n]` en citas reales y detecta el «No consta». Dejé fuera `langchain-huggingface` porque habría cambiado la versión de `huggingface_hub` de la que depende el modelo de embeddings.
- **Mismo prompt no significa mismo texto.** 9 respuestas cambiaron de redacción con los mismos fragmentos, prompt, modelo y temperatura. LangChain llama a la API nativa de Ollama y mi código a su puerta compatible con OpenAI, y la decodificación voraz puede deshacer los empates de otra forma. La corrección solo cambió donde cambió el contexto recuperado.
- **La búsqueda aproximada no es determinista de un día para otro.** HNSW encuentra los vectores *aproximadamente* más cercanos. La definición de «met», de una sola línea, se encontró el 19 de noviembre y no el 1 de diciembre con el mismo código. Por eso una línea base solo se compara con ejecuciones sobre el mismo índice y del mismo día.

**Decisión (ADR-009):** la línea principal sigue en Python llano y el port queda como extra opcional. LangChain no mejoró los resultados, y las piezas que hacen funcionar este proyecto hubo que escribirlas a mano de todos modos. Lo elegiría cuando un equipo ya lo usa, o cuando necesito muchas integraciones (cargadores, almacenes vectoriales, modelos) rápido y puedo permitirme revisar sus valores por defecto.

### Fase 3 · Docker y Postgres + pgvector

> **La idea.** Hasta ahora el RAG funcionaba por lo que había instalado en mi portátil: un entorno de conda, unas versiones exactas de las librerías, un modelo en una caché, una carpeta con el índice y Ollama en `localhost`. Un contenedor empaqueta el entorno junto con el código, y así lo mismo funciona en cualquier máquina con Docker. Después, el almacén vectorial pasa de una carpeta de Chroma embebido a un servidor de base de datos en un segundo contenedor.

**Qué se construyó:**

- **Una imagen reproducible.** `requirements.lock` fija los 121 paquetes en las versiones exactas con las que se midió la baseline, resueltas para Linux dentro de un contenedor `python:3.12-slim` (`torch` para CPU, sin CUDA). El `Dockerfile` ordena las capas de lo que menos cambia a lo que más (dependencias → el modelo e5, dentro de la imagen y sin conexión → el código), así que tocar un fichero del código se reconstruye en segundos. La app corre con un usuario sin privilegios, y el `.dockerignore` es una lista blanca: ni el `.env`, ni el PDF, ni el índice pueden colarse en la imagen.
- **Configuración desde el entorno.** La URL del LLM sale de `LLM_BASE_URL`: `localhost` en el portátil y `host.docker.internal` dentro de un contenedor, donde `localhost` sería el propio contenedor.
- **Tres servicios en `docker-compose.yml`.** `ui` (la demo de Streamlit), `app` (línea de órdenes, ingesta y evaluación) y `db` (Postgres 18 + pgvector), más un visor `pgadmin` opcional. La contraseña vive en `.env`, fuera del repositorio. Un healthcheck hace que la app espere a que Postgres acepte conexiones de verdad. Los datos viven en un volumen con nombre que sobrevive a `docker compose down`.
- **La migración a pgvector.** Una tabla por modelo de embeddings, `embedding vector(768)` (Postgres rechaza cualquier otra dimensión, así que no se pueden mezclar modelos), y los metadatos como columnas de verdad, listos para los filtros en SQL de la Fase 5. Los vectores se copiaron de Chroma, sin recalcularlos, para que solo cambiara el almacén. **La búsqueda es exacta**, sin índice HNSW: con 417 filas, recorrerlas todas tarda milisegundos.

**El resultado, con números** (9 de diciembre de 2026, el mismo día y el mismo índice):

| | Chroma (HNSW, aproximada) | Postgres + pgvector (exacta), en Docker |
| --- | --- | --- |
| Listas de resultados idénticas hasta k = 10 | — | 42 de 42 |
| Recuperación: hit@5 · MRR | 0,89 · 0,72 | 0,89 · 0,72 |
| Generación: correctas · completas | — | 0,79 · 0,76 (baseline v0: 0,76 · 0,74) |

**Qué aprendí:**

- **`localhost` depende de dónde estés.** Dentro de un contenedor es el propio contenedor. La app llega a Postgres como `db` (el nombre del servicio en la red de compose), a Ollama como `host.docker.internal`, y un cliente SQL de escritorio llega al mismo Postgres como `localhost:5432`. Casi todos los errores de Docker de esta fase fueron este, con distintas caras.
- **La búsqueda exacta hizo estable la métrica.** Frente a la baseline, la única pregunta que cambia es q07: la definición de «met», de una línea, que la búsqueda aproximada encontraba unos días y otros no (ver la Fase 2B). Con búsqueda exacta ya no puede desaparecer. El número más alto no es un sistema mejor: es un número que ya no depende del día.
- **Los valores por defecto siguen siendo la trampa.** Desde Postgres 18, el volumen de datos se monta en `/var/lib/postgresql`, no en el `/var/lib/postgresql/data` que enseñan casi todos los tutoriales. Y el usuario de la base solo se crea la primera vez, con el volumen vacío: cambiarlo después en el `.env` no cambia nada.

**Decisión (ADR-010):** Postgres + pgvector con búsqueda exacta; Chroma queda como alternativa (`VECTOR_STORE=chroma`) y como referencia de `pgstore check`. Con 417 chunks no *hace falta* ninguna base vectorial. Postgres está para los filtros en SQL, la búsqueda de texto completo (Fase 5) y un servidor compartido por la app, la interfaz y la API (Fase 4).

### Fase 4 · API e interfaz

> **La idea.** Hasta ahora la demo de Streamlit hacía ella misma el trabajo del RAG: cargaba el modelo de embeddings, abría el almacén y llamaba a Ollama. Ahora el RAG vive en un solo sitio, una API HTTP, y la interfaz es un cliente más de esa API, como la página de documentación automática o un `curl`. Lo que ve el usuario es exactamente lo que sirve la API y lo que mide la evaluación.

**Qué se construyó:**

- **Pydantic en los bordes.** `Answer` y `Citation` pasaron a ser modelos Pydantic (antes eran dataclasses): cruzan la red, así que se validan al crearlos, se convierten a JSON y se documentan solos. Las estructuras internas (`Hit`, los chunks) siguen siendo dataclasses. Una cita inválida, como `[7]` con cinco fragmentos, no es un error de validación sino un dato: se guarda en `invalid_labels` para que la interfaz la señale.
- **Un servicio con FastAPI** (`src/rag_normainst/api.py`) con tres rutas: `GET /health` (almacén y LLM comprobados en milisegundos, sin generar texto), `POST /search` (solo recuperación) y `POST /ask` (la respuesta, los fragmentos y el prompt exacto). El RAG se carga una sola vez, al arrancar. Las rutas son `def` normales, no `async def`: el RAG bloquea (embeddings en CPU, 12-20 s esperando a Ollama), y una ruta asíncrona congelaría el servidor entero. Los códigos HTTP dicen de quién es la culpa: 422 si la petición está mal (pregunta vacía, `k` fuera de rango, un prompt que no cabría en la ventana del modelo) y 503 si Ollama o Postgres no responden. Documentación interactiva en `/docs`.
- **La interfaz como cliente.** `demo/app.py` ya no importa el RAG. `src/rag_normainst/api_client.py` (solo `httpx`) habla con la API, con tiempos de espera separados (5 s para conectar, 180 s para leer) y un mensaje claro para cada fallo. Con Ollama apagado, la interfaz enseña el error **y** los fragmentos recuperados.
- **Un tercer servicio y una imagen ligera.** Un único `Dockerfile` multi-stage construye dos imágenes desde una base común: `ui` (Streamlit y el cliente de la API, 808 MB) y `backend` (torch, el modelo e5 y el RAG, 5 GB), que comparten `api` y `app`. `requirements-ui.lock` es un subconjunto de `requirements.lock` con las mismas versiones. La interfaz solo arranca cuando la API pasa su healthcheck.

![La interfaz en Docker: una respuesta con su fuente y los fragmentos recuperados](docs/img/fase4-ui-respuesta.png)

![Con Ollama apagado: aviso amarillo, el 503 explicado en una frase y los fragmentos visibles igualmente](docs/img/fase4-ui-sin-ollama.png)

**Qué aprendí:**

- **Un healthcheck encuentra problemas que no buscabas.** `/health` decía que el LLM estaba caído mientras el navegador decía que Ollama funcionaba. Medir cada dirección explicó por qué: en Windows `localhost` prueba primero la IPv6 `::1`, Ollama solo escucha en IPv4 y Windows tarda 2 s en rechazar. Eran 2,1 s por cada conexión nueva frente a 0,05 s con `127.0.0.1`, escondidos desde la Fase 1 dentro de respuestas de 12-20 s. La URL por defecto ahora es `127.0.0.1`. Subir el tiempo de espera lo habría vuelto a esconder.
- **`async` no significa «más rápido».** Solo ayuda cuando el código espera con `await`; con código que bloquea, frena todas las demás peticiones, `/health` incluida.
- **Separar la interfaz añade un salto de red, y la red falla.** La interfaz necesita un plan para «la API no está», «tarda demasiado» y «error con motivo», y una prueba para cada caso. Las pruebas usan un RAG falso y una red falsa (el `TestClient` de FastAPI y `httpx.MockTransport`), así que no necesitan ni el modelo ni Ollama.

---

## Resultados de la evaluación

Línea base v0, medida el 16-17 de noviembre de 2026 con `eval/run_eval.py` sobre el golden set de 42 preguntas (36 con respuesta, 6 que no están en el RITE). Embeddings `multilingual-e5-base`, k = 5, generador `qwen3:4b-instruct`.

| Pipeline | Hit rate@5 | Recall@5 | MRR | Correctas | Completas | Fieles (juez) | Inventa si no hay respuesta |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Python llano (v0) | 0,86 | 0,85 | 0,70 | 0,76 | 0,74 | 0,90 (0,83 según etiquetas de referencia) | 0 / 6 |
| Port a LangChain (2B) | 0,86 | 0,85 | 0,70 | 0,79 | 0,76 | sin juzgar | 0 / 6 |
| Docker + pgvector, búsqueda exacta (3) | 0,89 | 0,88 | 0,72 | 0,79 | 0,76 | sin juzgar | 0 / 6 |

- **Correctas / completas** se corrigen por código; *completa* exige además citar todas las unidades esperadas.
- **Fieles** es el porcentaje del juez sobre las 30 respuestas que afirman algo.
- De las 10 respuestas incorrectas, **7 son fallos de recuperación** y 3 de generación: el cuello de botella es la recuperación.
- **Punto más débil: las prohibiciones** (1 de 4 correctas), por la brecha de vocabulario entre el usuario y el reglamento. hit@10 es igual a hit@5, así que subir k no ayuda. Cuando falta el fragmento correcto, el modelo no dice «No consta»: contesta «Sí, puede» (q28-q30), el tipo de error más peligroso.
- La fila de LangChain se midió el 1 y el 2 de diciembre de 2026, con una ejecución de recuperación en Python llano del mismo día para comparar: la recuperación es idéntica (41 de 42 listas, mismas puntuaciones). Su +0,02 en respuestas correctas viene de una sola pregunta (q07), cuyo trozo la búsqueda aproximada HNSW encontró ese día por casualidad: ruido, no el framework.

- La fila de Docker se midió el 9 de diciembre de 2026. Una ejecución con Chroma el mismo día devolvió las mismas 42 listas. Frente a la baseline solo cambia q07: la búsqueda exacta siempre encuentra la definición que la aproximada a veces perdía.

Para reproducir: `docker compose run --rm app python eval/run_eval.py --pipeline pure` (recuperación), y con `--stage generation` el RAG completo (necesita Ollama). Sin Docker, las mismas órdenes empiezan por `python eval/run_eval.py`. Los resultados fechados se guardan en `eval/results/` (el reloj del contenedor va en UTC, y se nota en los nombres de los ficheros).

---

## Principales decisiones de diseño

Cada una está en [`docs/decisions.es.md`](docs/decisions.es.md) con su contexto, las opciones consideradas, la decisión y **cómo sabríamos que era un error**.

| # | Decisión | Por qué |
| --- | --- | --- |
| 001 | Primero Python llano, LangChain después | Los valores por defecto del framework esconden justo lo que hay que entender: cómo se trocea, qué prompt se envía, cómo se eligen los fragmentos. |
| 002 | Modelo de 3-4B en Q4 | GPU de 4 GB con ~2 GB libres. Caben menos fragmentos en el prompt, así que el chunking y el re-ranking importan más. |
| 003 | Conda solo para el intérprete, pip + `pyproject.toml` | La misma declaración de dependencias sirve en el portátil y en una imagen Docker. |
| 004 | RITE desde el **PDF** del BOE, conservando la maquetación | El PDF es el caso realista (normas UNE, manuales); fallar pronto si no aparece el cuerpo. |
| 005 | Chunking según la estructura del reglamento | Un chunk = una unidad de sentido = una cita; los ids estables hacen posible el golden set. |
| 006 | `multilingual-e5-base` en CPU | Buen castellano, ventana de 512 tokens; chunks medidos en tokens; los prefijos obligatorios se tratan de forma explícita. |
| 007 | `qwen3:4b-instruct`, citas solo por etiqueta | El modelo no puede inventarse un número de artículo; «No consta» cuando el contexto no tiene la respuesta. |
| 008 | Golden set por unidad, nota por código, juez LLM solo como alarma | Un juez de 4B dejó pasar 2 de 5 respuestas infieles, entre ellas «Sí, puedes instalar una caldera de carbón». |
| 009 | La línea principal sigue en Python llano; el port a LangChain queda como extra opcional | Mismos resultados dentro del ruido; todo lo propio de este proyecto (citas, búsqueda por id, «No consta») hubo que escribirlo a mano igualmente. |
| 010 | Postgres + pgvector con búsqueda exacta; Chroma como alternativa | Un segundo servicio de verdad, SQL sobre los metadatos para la Fase 5 y una búsqueda determinista: 42/42 listas iguales a la búsqueda exacta con NumPy. |

Lo siguiente: búsqueda híbrida para códigos y números de artículo (Fase 5) y un grafo de conocimiento para las relaciones «modifica / referencia» que la búsqueda vectorial no ve (Fase 6).

---

## Cómo se ejecuta

### Con Docker (recomendado)

Hace falta [Docker Desktop](https://www.docker.com/products/docker-desktop/) (con el backend WSL2 en Windows) y [Ollama](https://ollama.com) en el equipo con el generador: `ollama pull qwen3:4b-instruct`. Ollama se queda fuera de Docker para usar la GPU.

```bash
cp .env.example .env    # Windows: copy .env.example .env  — y pon una contraseña en POSTGRES_PASSWORD
docker compose build
```

Una vez: descarga el RITE consolidado del BOE (`BOE-A-2007-15820`) en `data/raw/` (no está en este repositorio), construye el índice y cárgalo en Postgres:

```bash
docker compose run --rm app python -m rag_normainst.ingest.extract data/raw/BOE-A-2007-15820-consolidado.pdf
docker compose run --rm app python -m rag_normainst.ingest.chunk data/interim/BOE-A-2007-15820-consolidado.lines.jsonl
docker compose run --rm app python -m rag_normainst.store data/processed/BOE-A-2007-15820-consolidado.chunks.jsonl
docker compose run --rm app python -m rag_normainst.pgstore migrate
```

Después, cada vez:

```bash
docker compose up         # Postgres + API + interfaz: http://localhost:8501 (interfaz) · http://localhost:8000/docs (API)
```

Otras órdenes:

| Qué | Orden |
| --- | --- |
| Documentación de la API (prueba `/health`, `/search`, `/ask`) | http://localhost:8000/docs |
| Preguntar por línea de órdenes | `docker compose run --rm app python -m rag_normainst.pipeline "¿Qué temperatura operativa se exige en invierno?"` |
| Comprobar Postgres frente a NumPy | `docker compose run --rm app python -m rag_normainst.pgstore check` |
| Evaluación | `docker compose run --rm app python eval/run_eval.py --pipeline pure` |
| Visor de la base (pgAdmin) | `docker compose up -d pgadmin` → http://localhost:5050 |
| Pararlo todo | `docker compose down` (`down -v` borra también el volumen de la base) |

### Sin Docker

Hace falta Git y Miniconda (o cualquier Python 3.12), y Ollama como arriba. Fuera de Docker el almacén por defecto es Chroma (`VECTOR_STORE=chroma`).

```bash
conda create -n rag-normainst python=3.12
conda activate rag-normainst
python -m pip install -e ".[dev]"
python -m rag_normainst.ingest.extract data/raw/BOE-A-2007-15820-consolidado.pdf
python -m rag_normainst.ingest.chunk data/interim/BOE-A-2007-15820-consolidado.lines.jsonl
python -m rag_normainst.store data/processed/BOE-A-2007-15820-consolidado.chunks.jsonl
python -m rag_normainst.pipeline "¿Qué temperatura operativa se exige en invierno?"
python -m pip install -e ".[api]"
uvicorn rag_normainst.api:app --port 8000      # la API: http://localhost:8000/docs
```

### Demo de chat (ver el RAG por dentro)

Una pequeña aplicación de Streamlit (`demo/app.py`) para hacer preguntas y ver cada paso: los trozos recuperados con su similitud y si el modelo los citó, el prompt exacto, la respuesta con sus fuentes y los tiempos. Un esquema en la parte de arriba numera los pasos, y cada respuesta se presenta con los mismos números. Avisa del «No consta», de las respuestas mixtas (las que responden y además añaden «No consta»), de las citas inválidas y de las respuestas sin citas. Tiene un modo *solo recuperación* que funciona sin Ollama. Desde la Fase 4 no importa el RAG: llama a la API (`API_URL`, por defecto `http://127.0.0.1:8000`), así que la API tiene que estar en marcha.

```bash
python -m pip install -e ".[api,demo]"
uvicorn rag_normainst.api:app --port 8000      # terminal 1: la API
streamlit run demo/app.py                       # terminal 2: se abre en http://localhost:8501
```

![Demo de chat: la respuesta con sus fuentes y el aviso de respuesta mixta](docs/img/demo-chat.png)

*En este ejemplo el primer párrafo es correcto (más de 0,28 m³/s de aire expulsado, IT 1.2.4.5.2), el segundo lee mal la regla de las piscinas y el modelo añade «No consta» al final: la demo lo marca como respuesta mixta, uno de los defectos medidos en la Fase 2.*

Streamlit y no Gradio porque Gradio depende de `huggingface_hub` y podría cambiar la versión de la que depende el modelo de embeddings. Es un extra opcional.

Pruebas: `python -m pytest` (106: extracción, chunking, almacén, recuperación, generación con un LLM falso, métricas, juez, port a LangChain, almacén en pgvector, la API y su cliente).

---

## Estructura del repositorio

```
src/rag_normainst/
  ingest/extract.py      PDF -> líneas con señales de maquetación
  ingest/chunk.py        líneas -> chunks según la estructura
  embeddings.py          modelo de embeddings, prefijos y ventana en un solo sitio
  store.py               índice en Chroma
  pgstore.py             Postgres + pgvector: migración, búsqueda exacta, comprobación
  retrieve.py            búsqueda por id + top-k por similitud; VECTOR_STORE elige el almacén
  generate.py            prompt, etiquetas -> citas, «No consta»
  pipeline.py            RAG.answer(pregunta)
  api.py                 FastAPI: /health, /search, /ask
  api_client.py          cliente HTTP que usa la interfaz (solo httpx)
  metrics.py             hit@k, recall@k, MRR, corrección por código
  judge.py               juez LLM de fidelidad
  langchain_port/        Fase 2B
eval/
  golden_set.jsonl       42 preguntas de referencia
  run_eval.py            evaluación de cualquier pipeline
  calibrate.py           calibración del juez
  results/               resultados fechados
demo/
  app.py                 demo de chat con Streamlit, cliente de la API (extra opcional [demo])
docs/
  plan.md                fases y tareas
  decisions.es.md        registro de decisiones (ADR-001…010)
  dashboard/index.html   cuadro de progreso
tests/
Dockerfile               dos imágenes en un fichero: ui (ligera) y backend (multi-stage)
docker-compose.yml       servicios: ui, api, app, db (+ pgadmin opcional)
requirements.lock        versiones exactas para la imagen backend (pip-compile)
requirements-ui.lock     la imagen de la interfaz: mismas versiones, 36 paquetes
.env.example             plantilla de configuración y secretos (el .env nunca se sube)
```

---

## Datos y derechos de autor

En este repositorio no hay PDF de normativa. Los textos del BOE son de acceso libre y cada usuario puede descargarlos; las normas UNE están protegidas y no forman parte del corpus. Como mucho, una pequeña muestra de texto de fuente libre irá en `data/sample/` para pruebas. El proyecto trabaja solo con documentos normativos públicos, sin datos personales.

## Licencia

[MIT](LICENSE)
