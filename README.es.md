# Asistente de normativa técnica (RAG)

[English](README.md) · **Español**

> La versión de referencia es la inglesa. Si alguna vez no coinciden, manda la inglesa.

Preguntas en lenguaje natural sobre normativa técnica española de instalaciones, con respuestas que **citan el artículo exacto** en el que se apoyan, para que cada respuesta se pueda verificar. Todo se ejecuta en local: los documentos no salen de la máquina.

El corpus actual es el **RITE** (Reglamento de Instalaciones Térmicas en los Edificios, Real Decreto 1027/2007, `BOE-A-2007-15820`, texto consolidado del 2 de agosto de 2022).

> **Estado (diciembre de 2026):** las Fases 0, 1 y 2 están terminadas: un RAG mínimo en Python llano funciona de principio a fin y tiene una línea base medida. La Fase 2B (port a LangChain) está terminada: las mismas respuestas dentro del ruido, nada de ahorro de código y 15 paquetes más. Tareas al detalle: [`docs/plan.md`](docs/plan.md) · Registro de decisiones: [`docs/decisions.es.md`](docs/decisions.es.md).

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
| Fase 1 · RAG mínimo | _enlace pendiente_ | Extracción, chunking, embeddings, almacén vectorial, prompt con citas |
| Fase 2 · Evaluación | _enlace pendiente_ | Golden set, hit@k / recall@k / MRR, corrección por código, LLM como juez |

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
        D --> E[(Chroma<br/>417 chunks)]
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
| 3 | Docker: contenedor de la app + Postgres/pgvector | 12 h | ⬜ |
| 4 | FastAPI + Pydantic + Streamlit | 8 h | ⬜ |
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

### Fase 2 · Evaluación

El autor ya hacía esto en producción (verificación de alucinaciones, cuadros de mando de errores, pruebas de no regresión al cambiar el prompt); esta fase le puso el vocabulario estándar y lo llevó más lejos.

- **Golden set** (`eval/golden_set.jsonl`): 42 preguntas de 14 tipos, 6 cuya respuesta *no* está en el RITE y 8 reservadas (*holdout*). Las fuentes esperadas se anotan **por unidad del reglamento**, no por id de chunk, para que el conjunto sobreviva a los cambios de chunking.
- **Recuperación** medida por separado: hit@k, recall@k y MRR (`metrics.py`).
- **Respuestas corregidas por código**, no por un LLM: datos obligatorios presentes, datos prohibidos ausentes, «No consta» exactamente cuando toca y unidades esperadas citadas. Cada fallo se diagnostica como *fallo de recuperación* (los datos no llegaron al modelo) o *fallo de generación*.
- **LLM como juez** (`judge.py`) para la fidelidad, que el código no puede comprobar, **calibrado** contra etiquetas de referencia (`eval/calibrate.py`): 28/30 de acuerdo y kappa de Cohen 0,71, pero dejó pasar 2 de 5 respuestas infieles. Por eso es una alarma y no la nota (ADR-008).
- Revisar a mano cada fallo destapó además 3 errores del corrector y 3 del solucionario, que se arreglaron antes de publicar la línea base.

### Fase 2B · Port a LangChain

El mismo pipeline con las abstracciones de LangChain (`src/rag_normainst/langchain_port/`), detrás de la misma interfaz `answer()` y **reutilizando el chunker y el índice escritos a mano**, para que la comparación mida el framework y no un chunking distinto. Se instala como extra opcional: `python -m pip install -e ".[dev,langchain]"`.

| | Python llano (v0) | Port a LangChain |
| --- | --- | --- |
| Recuperación: hit@5 · MRR (mismo día) | 0,86 · 0,70 | 0,86 · 0,70 (41/42 listas idénticas) |
| Generación: correctas · completas | 0,76 · 0,74 | 0,79 · 0,76 (la diferencia es 1 pregunta, ruido de HNSW) |
| Respuestas idénticas palabra por palabra | — | 32 de 42 (mismo prompt, mismo modelo, temperatura 0) |
| Líneas de código propias (recuperación + generación, sin comentarios) | 238 | 138, más unas 35 reutilizadas de Python llano |
| Paquetes añadidos | — | 3 directos, 15 en total |

Lo que se aprendió:

- **La trampa son los valores por defecto.** Sin los prefijos `query:` / `passage:` que necesita e5, 40 de las 42 listas de resultados cambian y el hit@5 baja de 0,89 a 0,83 sin ningún error. Lo mismo pasa con `k` (4 por defecto, aquí 5) y con la distancia L2 que usa LangChain en las colecciones nuevas (aquí, coseno). Una prueba comprueba que el prompt de LangChain es idéntico, carácter a carácter, al escrito a mano.
- **Lo que el framework no trae** hubo que escribirlo a mano: una clase `Embeddings` con los prefijos, un retriever que busca por id la «IT x.y.z» citada, y el paso que convierte `[n]` en citas reales y detecta el «No consta». Se dejó fuera `langchain-huggingface` porque habría cambiado `huggingface_hub`, del que depende el modelo de embeddings.
- **Mismo prompt, no el mismo texto.** 9 respuestas cambiaron de redacción con los mismos fragmentos, el mismo prompt, el mismo modelo y la misma temperatura: LangChain llama a la API nativa de Ollama y Python llano a su puerta compatible con OpenAI, y la decodificación voraz puede deshacer los empates de otra forma. La corrección solo cambió donde cambió el contexto recuperado.
- **La búsqueda aproximada no es determinista de un día para otro.** La definición de «met», de una sola línea, se encontró el 19 de noviembre y no el 1 de diciembre con el mismo código. Una línea base solo se compara con ejecuciones sobre el mismo índice y del mismo día.

Decisión (ADR-009): la línea principal sigue en Python llano; el port queda como extra opcional.

---

## Resultados de la evaluación

Línea base v0, medida el 16-17 de noviembre de 2026 con `eval/run_eval.py` sobre el golden set de 42 preguntas (36 con respuesta, 6 que no están en el RITE). Embeddings `multilingual-e5-base`, k = 5, generador `qwen3:4b-instruct`.

| Pipeline | Hit rate@5 | Recall@5 | MRR | Correctas | Completas | Fieles (juez) | Inventa si no hay respuesta |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Python llano (v0) | 0,86 | 0,85 | 0,70 | 0,76 | 0,74 | 0,90 (0,83 según etiquetas de referencia) | 0 / 6 |
| Port a LangChain (2B) | 0,86 | 0,85 | 0,70 | 0,79 | 0,76 | sin juzgar | 0 / 6 |

- **Correctas / completas** se corrigen por código; *completa* exige además citar todas las unidades esperadas.
- **Fieles** es el porcentaje del juez sobre las 30 respuestas que afirman algo.
- De las 10 respuestas incorrectas, **7 son fallos de recuperación** y 3 de generación: el cuello de botella es la recuperación.
- **Punto más débil: las prohibiciones** (1 de 4 correctas), por la brecha de vocabulario entre el usuario y el reglamento. hit@10 es igual a hit@5, así que subir k no ayuda. Cuando falta el fragmento correcto, el modelo no dice «No consta»: contesta «Sí, puede» (q28-q30), el tipo de error más peligroso.
- La fila de LangChain se midió el 1 y el 2 de diciembre de 2026, con una ejecución de recuperación en Python llano del mismo día para comparar: la recuperación es idéntica (41 de 42 listas, mismas puntuaciones). Su +0,02 en respuestas correctas viene de una sola pregunta (q07), cuyo trozo la búsqueda aproximada HNSW encontró ese día por casualidad: ruido, no el framework.

Para reproducir: `python eval/run_eval.py --pipeline pure` (recuperación) y `python eval/run_eval.py --pipeline pure --stage generation` (necesita Ollama). Los resultados fechados se guardan en `eval/results/`.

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

Lo siguiente: Postgres + pgvector en lugar de Chroma (Fase 3: un contenedor, SQL y filtrado por metadatos gratis), búsqueda híbrida para códigos y números de artículo (Fase 5) y un grafo de conocimiento para las relaciones «modifica / referencia» que la búsqueda vectorial no ve (Fase 6).

---

## Cómo se ejecuta

_Objetivo a partir de la Fase 3: un solo `docker compose up`._

Hace falta Git y Miniconda (o cualquier Python 3.12), y [Ollama](https://ollama.com) con el generador: `ollama pull qwen3:4b-instruct`.

```bash
conda create -n rag-normainst python=3.12
conda activate rag-normainst
python -m pip install -e ".[dev]"
cp .env.example .env    # Windows: copy .env.example .env
```

Descarga el RITE consolidado del BOE (`BOE-A-2007-15820`) en `data/raw/` (no está en este repositorio), construye el índice y pregunta:

```bash
python -m rag_normainst.ingest.extract data/raw/BOE-A-2007-15820-consolidado.pdf
python -m rag_normainst.ingest.chunk data/interim/BOE-A-2007-15820-consolidado.lines.jsonl
python -m rag_normainst.store data/processed/BOE-A-2007-15820-consolidado.chunks.jsonl
python -m rag_normainst.pipeline "¿Qué temperatura operativa se exige en invierno?"
```

Pruebas: `python -m pytest` (unas 70: extracción, chunking, almacén, recuperación, generación con un LLM falso, métricas y juez).

---

## Estructura del repositorio

```
src/rag_normainst/
  ingest/extract.py      PDF -> líneas con señales de maquetación
  ingest/chunk.py        líneas -> chunks según la estructura
  embeddings.py          modelo de embeddings, prefijos y ventana en un solo sitio
  store.py               índice en Chroma
  retrieve.py            búsqueda por id + top-k por similitud
  generate.py            prompt, etiquetas -> citas, «No consta»
  pipeline.py            RAG.answer(pregunta)
  metrics.py             hit@k, recall@k, MRR, corrección por código
  judge.py               juez LLM de fidelidad
  langchain_port/        Fase 2B
eval/
  golden_set.jsonl       42 preguntas de referencia
  run_eval.py            evaluación de cualquier pipeline
  calibrate.py           calibración del juez
  results/               resultados fechados
docs/
  plan.md                fases y tareas
  decisions.es.md        registro de decisiones (ADR-001…008)
  dashboard/index.html   cuadro de progreso
tests/
```

---

## Datos y derechos de autor

En este repositorio no hay PDF de normativa. Los textos del BOE son de acceso libre y cada usuario puede descargarlos; las normas UNE están protegidas y no forman parte del corpus. Como mucho, una pequeña muestra de texto de fuente libre irá en `data/sample/` para pruebas. El proyecto trabaja solo con documentos normativos públicos, sin datos personales.

## Licencia

[MIT](LICENSE)
