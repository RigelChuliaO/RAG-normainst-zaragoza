# Plan de trabajo: Asistente RAG sobre normativa técnica (Python puro → LangChain)

11 de noviembre de 2026 · Versión interactiva: [`docs/dashboard/index.html`](dashboard/index.html) (ábrelo en el navegador)

## Estado actual (noviembre de 2026)

**Fase actual:** **Fase 5 (búsqueda híbrida y re-ranking)**. La **Fase 4 está cerrada**: API con FastAPI y esquemas Pydantic (`/health`, `/search`, `/ask`, documentación en `/docs`), la interfaz de Streamlit como cliente de la API (`api_client.py`), tercer servicio `api` en el compose con healthcheck y un Dockerfile multi-stage (imagen `ui` de 808 MB frente a `backend` de 5 GB). Hallazgo: en Windows `localhost` costaba 2 s por conexión con Ollama; la URL por defecto es `127.0.0.1`. Fase 3: todo en Docker con Postgres + pgvector y búsqueda exacta (ADR-010). Fase 2B: port a LangChain, ADR-009. Fase 2 (`e409e93`): golden set, evaluación, juez calibrado (ADR-008) y baseline v0. Fase 1: `c30e6b6`, `d07eb06`, `af06419`, `ae8cb8e`, `50f8941` (ADR-004 a 007).

**Siguiente tarea:** la primera casilla sin marcar de la Fase 5, en [Tareas por fase](#tareas-por-fase).

### Progreso

Leyenda: ✅ terminada · 🔄 en curso · ⬜ sin empezar. En las listas, `[x]` hecho y `[ ]` pendiente.

| Fase | Estado | Tareas hechas | Horas (estimadas) |
| --- | --- | --- | --- |
| F0 · Repositorio y esqueleto | ✅ | 9 / 9 | 2 / 2 h |
| F1 · RAG mínimo en Python puro | ✅ | 31 / 31 | 14 / 14 h |
| F2 · Evaluación | ✅ | 10 / 10 | 8 / 8 h |
| F2B · Port a LangChain | ✅ | 6 / 6 | 6 / 6 h |
| F3 · Docker | ✅ | 11 / 11 | 12 / 12 h |
| F4 · API e interfaz | ✅ | 8 / 8 | 8 / 8 h |
| F5 · Búsqueda híbrida y re-ranking | ⬜ | 0 / 6 | 0 / 10 h |
| F6 · Grafo de conocimiento | ⬜ | 0 / 8 | 0 / 20 h |
| F7 · Function calling y agentes | ⬜ | 0 / 7 | 0 / 12 h |
| F8 · Airflow (opcional) | ⬜ | 0 / 6 | 0 / 20 h |
| **Total** | | **75 / 102** | **50 / 112 h** |

**Cómo se trabaja en local (para no repetir errores ya cometidos):**

- Editor: **VS Code**, con un entorno de conda propio del proyecto. Comprobar que está activo con `python -c "import sys; print(sys.executable)"` antes de instalar o ejecutar nada.
- Instalar siempre con `python -m pip ...`. Tras cambiar dependencias en `pyproject.toml`: `python -m pip install -e ".[dev]"`. Los cambios en el código no lo necesitan.
- Los scripts con argumentos se ejecutan desde la terminal con `python -m ...` o con **F5** (configuraciones de `.vscode/launch.json`). **El botón ▶ de arriba a la derecha los ejecuta sin argumentos y fallan.**
- Pruebas: `python -m pytest -v`.
- Antes de cada commit, revisar `git status` (con `-uall` para ver fichero por fichero).

**Decisiones pendientes:**

- [x] **Corpus inicial:** RITE (RD 1027/2007, `BOE-A-2007-15820`), texto consolidado del BOE en PDF, última modificación 02/08/2022.
- [x] **Modelo exacto de la GPU:** NVIDIA GeForce GTX 1650, 4096 MiB, driver 610.91, CUDA 13.3. Sin modelos cargados ya hay unos 2 GB ocupados (escritorio de Windows, navegador): libres, unos 2 GB. Embeddings en CPU.
- [x] **Modelo de embeddings:** empezar con `multilingual-e5-base` en CPU; comparar con e5-small y bge-m3 en la Fase 2 (ADR-006).
- [x] **Tablas en los chunks:** en la Fase 1, texto tal cual + título de la tabla; mejora medible después.
- [ ] **VRAM (opcional):** el 4b-instruct funciona repartido CPU/GPU en 12-21 s; liberar VRAM lo aceleraría. Con el escritorio abierto hay ~2 GB ocupados; liberarla asignando las aplicaciones de escritorio a la gráfica integrada y medir si Qwen 3-4B en Q4 cabe entero; si no, probar Qwen3 1,7B.
- [ ] **Completitud y «no consta» (medido en la Fase 2):** completas 0,74; q06 sigue sin la IT 3.8; 5 respuestas mixtas (responden y añaden «No consta»); y cuando la recuperación falla inventa «Sí, puede» (q28-q30). Probar en la Fase 5: reescribir la pregunta al vocabulario del RITE, re-ranking y ajustar la regla 3 del prompt; medir siempre contra la baseline. Propuesta para la regla 3 (vista en la demo con la pregunta de los recuperadores de calor): «si los fragmentos no contienen NADA, solo «No consta en el RITE.»; si contienen una parte, responde esa parte con citas y di qué no aparece, sin usar la fórmula».
- [ ] **Normalizar la pregunta antes del embedding (Fase 5):** visto en la demo dentro de Docker (9/12). La misma pregunta escrita con comillas dio 1 token más y similitudes distintas (0,892 frente a 0,896; la 3.ª y la 4.ª están a 0,001). En la terminal el shell quita las comillas; en la interfaz forman parte del texto. Propuesta: quitar comillas de los extremos y espacios repetidos antes de `query_input`. Medir contra la baseline, porque puede cambiar el orden cuando dos puntuaciones están muy cerca.
- [ ] **Más documentos además del RITE (tras la Fase 4):** el usuario quiere añadir otras normativas cuando el sistema esté montado. Solo de fuente libre (BOE, CTE), nunca UNE. Ya preparado: `doc` en los metadatos e ids con prefijo de documento. Atado al RITE: los patrones de `extract.py` y `chunk.py` (IT, apéndices, prefijo `RITE:`), el prompt, `NO_CONSTA` y la etiqueta de la cita en `generate.py`, y el golden set. Plan: un perfil de troceado por documento, prompt y citas a partir de los metadatos, re-medir las preguntas del RITE (más documentos = más distractores) y añadir preguntas de cada documento nuevo y entre documentos. En pgvector, filtro `WHERE doc = ...` y reingesta idempotente por documento.
- [ ] **Relaciones "modifica" (Fase 6):** no están en el PDF consolidado; hay que sacarlas del HTML o del análisis del BOE.
- [x] **Pendiente técnico de la Fase 3:** lockfile con versiones exactas (ver ADR-003). Hecho: `requirements.lock`, solo para la imagen Docker (Linux).

## Enfoque: Python puro primero, LangChain después

El plan sigue el orden del briefing: el RAG se construye a mano, se mide, y después se reimplementa con LangChain para ver qué te estaba abstrayendo. El núcleo son 50 h (unas 7 semanas a 8-10 h/semana); las extensiones suman otras 62 h.

El motivo es el del briefing: en entrevista te van a pedir que expliques el mecanismo. Si empiezas con LangChain, el troceado, el prompt que se envía y lo que hace el retriever por defecto quedan escondidos justo cuando los estás aprendiendo.

LangChain entra dos veces:

1. **Fase 2B:** reimplementar el RAG con LangChain, detrás de la misma interfaz y con el mismo conjunto de evaluación. Así la comparación sale con números, no con opiniones.
2. **Fase 7:** LangGraph, después de haber hecho function calling a mano.

Para que la comparación sea posible, desde la Fase 1 todo pasa por una función `answer(question) -> Answer` (texto, citas, ids recuperados). El script de evaluación la llama sin saber qué hay detrás.

### Qué implica tu GPU de 4 GB

Cifras aproximadas, a confirmar en tu máquina:

- **LLM:** un modelo de 3-4B parámetros cuantizado a 4 bits ocupa unos 2-3 GB y cabe entero en la VRAM. Un 7B en Q4 ocupa unos 4-5 GB: no cabe, Ollama reparte capas con la CPU y va bastante más lento. El DeepSeek de 7B queda para pruebas puntuales.
- **Contexto:** la caché de atención (*KV cache*) también consume VRAM. Meter muchos trozos en el prompt penaliza, así que un buen troceado y, en la Fase 5, un re-ranker que permita pasar menos trozos importan todavía más.
- **Embeddings:** basta con un modelo multilingüe pequeño o mediano. Indexar unos miles de trozos va bien incluso en CPU. Evita tener cargados a la vez en GPU el LLM y un modelo de embeddings grande.
- **Docker:** usar la GPU desde un contenedor en Windows exige WSL2 y NVIDIA Container Toolkit. Propuesta: Ollama sigue en el host y los contenedores lo llaman por `host.docker.internal`. Se decide al llegar a la Fase 3.

## Reglas que no cambian

- **Credenciales:** `.env` en el `.gitignore` desde el primer commit. El repositorio será público.
- **Derechos de autor:** no se sube ningún PDF de normativa. Solo el código de ingesta y, como mucho, una muestra pequeña de texto del BOE. Las normas UNE no entran en el corpus.
- **Todo en local:** Ollama como LLM, sin enviar documentos fuera. El mismo cliente sirve contra Azure OpenAI cambiando la URL base.
- **Cada fase termina en algo que funciona,** con commit y README actualizado (en inglés).
- **Registro de decisiones** (`docs/decisions.md`) actualizado en cada fase con el porqué de cada elección.
- **Comentarios en español,** también los del código (comentarios, docstrings y mensajes). Los nombres de funciones y variables, en inglés.
- **Mensajes de commit en español** (desde la Fase 1; los de la Fase 0 quedaron en inglés).

**Cómo trabajaremos en cada pieza:**

1. Problema y opciones con sus compromisos, antes de tocar código.
2. Errores típicos avisados de antemano.
3. Tú escribes el código. Yo te doy la estructura (firmas, esqueleto) y reviso. Cuando me pides que lo escriba yo, lo hago, y después me lo explicas.
4. Al terminar, te pregunto cómo sabrías que funciona y cuándo NO usarías esa pieza.
5. Explicaciones en español, con los términos técnicos en inglés.

## Fases

Las fases 0 a 4 son el proyecto; de la 5 en adelante, extensiones. Respecto al briefing solo cambia una cosa: se añade la Fase 2B (port a LangChain) justo después de la evaluación.

### Fase 0 — Repositorio y esqueleto · 2 h

**✅ Terminada.** Repositorio en GitHub, entorno conda solo para el intérprete con dependencias en `pyproject.toml`, paquete instalable con src layout, `.gitignore` con `.env`, `.gitattributes`, licencia MIT, README inicial y registro de decisiones.

- **Cambio respecto al plan inicial:** no hay `requirements.txt`; las dependencias van en `pyproject.toml` (ADR-003). Fijar versiones exactas sigue siendo necesario, pero se hace con un lockfile en la Fase 3, cuando haya imagen Docker que reproducir.
- **Error típico (vivido):** instalar sin el entorno activado y acabar en otro Python.
- **Entregable:** commits sin secretos ni PDFs, subidos a `main`.

### Fase 1 — RAG mínimo en Python puro · 14 h

Extracción con PyMuPDF, troceado por artículo, embeddings con `sentence-transformers`, Chroma embebido (cliente `chromadb` directo), prompt montado por una función propia y llamada a Ollama con el cliente `openai` contra su endpoint `/v1`.

- **Conceptos:** qué es un embedding y cómo se elige el modelo; por qué similitud del coseno (una vez, como ejercicio, la búsqueda con NumPy a mano); relación entre la ventana del modelo de embeddings y el tamaño del trozo; por qué el troceado lo condiciona todo.
- **Errores típicos:** artículos largos que superan la ventana del modelo de embeddings y se truncan sin aviso; perder el número de artículo en los metadatos y no poder citar; modelos tipo E5 que exigen los prefijos `query:` y `passage:`; con 4 GB, pasar demasiados trozos al prompt.
- **Cómo sabrías que funciona:** 5 preguntas cuya respuesta conoces, revisando a mano qué trozos se recuperaron, no solo la respuesta.
- **Entregable:** script que responde citando el artículo, detrás de `answer(question) -> Answer`.

**Hallazgos de la pieza 1 (extracción), comprobados sobre el PDF real** (detalle y limitaciones en el ADR-004):

- 97 páginas; el cuerpo va de la página 5 a la 96. 5205 líneas tras quitar cabecera, pie, portada, índice y el aviso legal final.
- Artículos y disposiciones: número en negrita + título en cursiva. Encabezados IT **sin negrita** y con la sangría de un párrafo: se detectan por regex, no por formato. Errata en el propio PDF: "IT 1.2. 4.7".
- Las tablas van en letra de 8 y 6,5 pt (unas 800 líneas).
- Los formularios de los Apéndices 4 y 5 son **imágenes**: su texto no se extrae. Limitación aceptada (no son requisitos técnicos).
- El PDF consolidado **no** trae las notas de qué norma modificó cada artículo.

### Fase 2 — Evaluación · 8 h · no se salta

Conjunto de referencia (*golden set*) de 30-50 preguntas escritas por ti, cada una con su artículo o artículos correctos y la respuesta esperada. Se miden por separado recuperación y generación.

- **Vocabulario estándar de lo que ya haces:** *hit rate@k*, *recall@k* y *MRR* para la recuperación; *faithfulness* (¿la respuesta dice lo que dice el contexto?) y *answer correctness* para la generación; *LLM-as-a-judge* y su calibración contra tu juicio; *regression suite*.
- **Ir más allá:** preguntas sin respuesta en el corpus (¿el sistema dice "no consta"?) como equivalente de tu categoría "otros"; desglose de errores por tipo de pregunta. Ojo: con un modelo de 3-4B como juez, la calibración contra tu juicio es obligatoria.
- **Entregable:** script de evaluación y la **baseline v0 (Python puro)** en el README.

### Fase 2B — Port a LangChain · 6 h

La misma tubería con `Document`, `Embeddings`, `VectorStore`/`Retriever`, `PromptTemplate`, `ChatOllama` y una cadena LCEL. El troceado no se sustituye: LangChain importa tu función de chunking, para que la comparación mida el framework y no un troceado distinto.

- **Antes de escribir nada:** para cada abstracción, señala qué función tuya de la Fase 1 sustituye.
- **Error típico:** que el prompt por defecto o el `k` del retriever no coincidan con los tuyos y la diferencia de métricas sea un artefacto. Hay que imprimir el prompt real que envía LangChain.
- **Pregunta clave:** ¿qué te da el framework y qué te esconde? Cuándo SÍ lo usarías y cuándo NO.
- **Entregable:** tabla Python puro vs LangChain en el README (métricas, líneas de código, dependencias). La línea principal sigue siendo Python puro.

### Fase 3 — Docker · 12 h · la de mayor retorno

Imagen vs contenedor, Dockerfile, capas y caché, volúmenes, redes, docker compose. Postgres con pgvector en un segundo contenedor y migración del almacén.

- **Error típico:** imágenes de varios GB por `torch` con CUDA cuando no hace falta; copiar el código antes de instalar dependencias y romper la caché.
- **Entregable:** `docker compose up` levanta todo, y la evaluación da lo mismo que antes de migrar.

### Fase 4 — API e interfaz · 8 h

FastAPI con esquemas Pydantic (el `Answer` de la Fase 1 pasa a ser un modelo Pydantic), documentación automática, Streamlit encima, tercer servicio en el compose. Con esto el proyecto ya es enseñable.

### Fases 5 a 8 — Extensiones

Iguales que en el briefing, cada una medida contra la baseline:

- **Fase 5 · Búsqueda híbrida y re-ranking · 10 h.** BM25 o full-text de Postgres + vectorial, re-ranker, filtros por metadatos en SQL. Si no mejora, se dice.
- **Fase 6 · Grafo de conocimiento · 20 h.** Neo4j en contenedor, Cypher, relaciones "referencia" y "modifica". Ruta de GraphAcademy del briefing.
- **Fase 7 · Function calling y agentes · 12 h.** Function calling a mano y sus modos de fallo; luego LangGraph. Agente que decide entre normativa, grafo o respuesta directa.
- **Fase 8 · Airflow · 20 h · opcional.** DAG de ingesta idempotente, presentado como vocabulario estándar de tu proceso nocturno.

## Tareas por fase

Se marcan con `[x]` al terminarlas, y se actualiza la tabla de [Progreso](#progreso). El dashboard (`docs/dashboard/index.html`) muestra estas mismas tareas y el panel «Qué toca ahora»: **se actualizan los dos a la vez**. La siguiente tarea es siempre la primera casilla sin marcar de la fase en curso. Las tareas de las fases futuras son una primera propuesta: se afinarán al llegar a cada una. Las horas son **estimadas** (en cursiva tras cada tarea) y las de cada fase suman sus horas del calendario; no son tiempo medido.

### F0 · Repositorio y esqueleto ✅

- [x] Repositorio público en GitHub, commits con el email *noreply*. · *0,25 h*
- [x] Entorno conda solo para el intérprete (Python 3.12); dependencias en `pyproject.toml` con pip (ADR-003). · *0,5 h*
- [x] Paquete `src/rag_normainst/` (src layout) instalado en modo editable y comprobado. · *0,25 h*
- [x] `.gitignore` con `.env` y `data/raw/*` (excepción `!data/raw/.gitkeep`). · *0,25 h*
- [x] `.gitattributes` con finales de línea LF. · *0,1 h*
- [x] Licencia MIT. · *0,1 h*
- [x] README inicial con el problema y la sección *Development setup*. · *0,2 h*
- [x] Registro de decisiones en inglés y español (ADR-001 a ADR-003). · *0,25 h*
- [x] Commits subidos a `main` (`fb7c187`, `da61f7d`, `20eb566`). · *0,1 h*

### F1 · RAG mínimo en Python puro 🔄

**Pieza 1 — Extracción del PDF**

- [x] Elegir el corpus: RITE consolidado (`BOE-A-2007-15820`, versión 02/08/2022). · *0,25 h*
- [x] Analizar la anatomía del PDF: portada, índice, cabecera, pie, artículos, IT, tablas, apéndices. · *0,5 h*
- [x] `ingest/extract.py`: líneas limpias con su formato → `data/interim/*.lines.jsonl` + `.meta.json`. · *1 h*
- [x] Validar la extracción: invariantes (páginas, restos de maquetación) y dominio (artículos 1-47 sin huecos, IT con su padre). · *0,5 h*
- [x] `ingest/inspect_extraction.py`: inspector visual PDF frente a lo extraído. · *0,5 h*
- [x] Filtrar el aviso legal de la última página. · *0,25 h*
- [x] `tests/test_extract.py`: 5 pruebas unitarias + 7 sobre los datos reales (12 en verde). · *0,75 h*
- [x] Configurar VS Code: intérprete, terminal cmd con conda, `launch.json` con argumentos. · *0,25 h*
- [x] `pytest` como dependencia de desarrollo (`.[dev]`) en `pyproject.toml`. · *0,1 h*
- [x] Ejercicio de *mutation testing*: borrar "Artículo 23." del `.lines.jsonl` y ver fallar el test. · *0,25 h*
- [x] Explicar con tus palabras: `bold_ratio`, el error de `split_front_matter`, el `sha256` (reducido a los principios transferibles: la ingesta condiciona la calidad, la estructura tiene que llegar a los metadatos para citar, fail fast y versionado de datos). · *0,5 h*
- [x] Anotar en `decisions.md`: corpus y versión, apéndices como imagen, notas de modificación ausentes (ADR-004). · *0,25 h*
- [x] Commit de la pieza 1 (`ingest/`, `tests/`, `pyproject.toml`, `plan.md`): `c30e6b6`. · *0,25 h*

**Pieza 2 — Chunking por estructura**

- [x] Diseño: unidad de chunk (artículo, disposición, subsección IT más profunda), ruta de ancestros como prefijo, tablas pegadas a su sección. · *0,5 h*
- [x] `ingest/chunk.py` → `data/processed/chunks.jsonl` con `id`, `doc`, `path`, `title`, `page_start`, `text`. · *1,25 h*
- [x] Detectar referencias cruzadas ("artículo 18", "IT 1.2.4") y guardarlas en `refs`. · *0,5 h*
- [x] Tests del chunker (`tests/test_chunk.py`, 16 pruebas): ningún chunk sin cuerpo, todos los artículos e IT presentes, ninguno partido entre dos unidades. · *0,5 h*
- [x] Inspeccionar a mano una muestra de chunks (uno corto, uno largo, uno con tabla). · *0,25 h*

**Pieza 3 — Embeddings e índice**

- [x] `nvidia-smi`: modelo de GPU, VRAM libre y versión de CUDA (GTX 1650, 4 GB, CUDA 13.3; ~2 GB ya ocupados por el escritorio). · *0,1 h*
- [x] Concepto: qué es un embedding, cómo se elige el modelo, prefijos `query:`/`passage:` de E5. · *0,5 h*
- [x] Elegir 2-3 modelos candidatos (p. ej. multilingual-e5-small/base, bge-m3) con su ventana de tokens: **e5-base** para empezar; e5-small y bge-m3 para comparar en la Fase 2 (ADR-006). · *0,4 h*
- [x] Medir la longitud de los chunks en tokens del modelo; partir los que superen la ventana. · *0,5 h*
  *Primera medida (e5-base, 300 palabras): 1,41 tokens/palabra, 7 de 389 chunks por encima de 512 (Apéndice 2 con códigos UNE, IT profundas con ruta de hasta 96 tokens). Límite bajado a 250 palabras → 417 chunks: **0 por encima de 512**, máximo 483 tokens, p95 410, mediana 194.*
- [x] Indexar en Chroma embebido (`chromadb`), con los metadatos para citar. **Red de seguridad:** antes de indexar, comprobar cada chunk con el tokenizer del modelo y parar con error si alguno supera la ventana. · *1 h*
  *Hecho (14/11): `store.py`, colección `rite_e5-base` en `chroma/`, 417 chunks en 83 s en CPU. Prueba «¿Qué temperatura operativa se exige en invierno?» → 1.º IT 1.1.4.1.2 (la de la tabla 1.4.1.1), similitud 0,843.*

**Pieza 4 — Recuperación**

- [x] Ejercicio: similitud del coseno a mano con NumPy y comparar con Chroma (mismo orden, diferencia 0,000000). · *0,5 h*
- [x] Búsqueda top-k con Chroma (`retrieve.py`: `Retriever.search`, comprueba que el índice es del mismo modelo). · *0,25 h*
- [x] 5 preguntas cuya respuesta conoces, revisando qué chunks se recuperan. *Semilla del golden set en `eval/golden_seed.jsonl` (6 preguntas). De las 4 con respuesta: hit@1 2/4, hit@5 3/4, MRR 0,56. Falla la que cita un número de IT (q04, la búsqueda semántica no entiende códigos) y la de periodicidad sale 4.ª (q03). La pregunta sin respuesta (q05) puntúa 0,825, igual que las buenas: la similitud no sirve para detectar que no hay respuesta.* · *0,5 h*

**Pieza 5 — Generación y entregable** (commit `50f8941`)

- [x] Prompt con los chunks etiquetados; la cita la construye el código desde los metadatos. Instrucción explícita de responder «no consta» si los chunks no contienen la respuesta (la similitud no lo detecta: q05). Mejora barata: si la pregunta cita «IT x.y.z» o «artículo N», buscar ese chunk por id antes que por similitud (q04). · *0,5 h*
- [x] Cliente `openai` contra Ollama `/v1`: **`qwen3:4b-instruct`** (el `qwen3:4b` de Ollama es la variante que siempre razona; el 1.7b no cita). ADR-007. · *0,25 h*
- [x] `answer(question) -> Answer` (texto, citas, ids recuperados). · *0,5 h*
- [x] Script de línea de comandos que responde citando el artículo. Prueba con 4 preguntas: «¿Qué es el RITE?» ✅ (sin RAG inventaba), temperatura ⚠️ correcta pero sin la IT 3.8 (completitud), IT 1.2.4.7.4 ✅ por id, cable ✅ «no consta». 12-21 s por respuesta. · *0,25 h*
- [x] README (inglés) y `decisions.md` actualizados; commit de la Fase 1. · *0,4 h*

### F2 · Evaluación ✅

- [x] Golden set de 30-50 preguntas escritas por ti, con artículos correctos y respuesta esperada. *Borrador de la IA aceptado: `eval/golden_set.jsonl`, 42 preguntas en 14 tipos, ids por unidad (sobreviven a cambios de chunking), 8 reservadas (`holdout`) para no sobreajustar.* · *2 h*
- [x] Incluir preguntas sin respuesta en el corpus (¿dice "no consta"?). *6, de temas cercanos (REBT, CTE, certificación energética) para tentar al modelo.* · *0,5 h*
- [x] Métricas de recuperación: *hit rate@k*, *recall@k*, *MRR*. *`metrics.py` (por unidad) y `eval/run_eval.py`. Baseline del 16/11 (e5-base, k=5, con búsqueda por id): hit@1 0,58 · hit@5 0,86 · recall@5 0,85 · MRR 0,70; sin búsqueda por id, hit@5 0,83 (solo cae q04). 5 fallos, 3 de ellos de prohibiciones (q28 terraza, q29 trastero, q30 carbón): brecha de vocabulario entre el usuario y el RITE; hit@10 = hit@5, así que subir k no lo arregla. La similitud del top-1 no separa las preguntas sin respuesta (máx 0,847 > mín 0,788 de las que sí tienen).* · *1 h*
- [x] Métricas de generación: *faithfulness* y *answer correctness*. *Corrección por código (correcta 0,76, completa 0,74) y fidelidad con juez LLM (0,90 según el juez, 0,83 según las etiquetas de referencia).* · *1 h*
- [x] *LLM-as-a-judge* calibrado contra tu juicio en una muestra. *`judge.py` y `eval/calibrate.py`. Sobre 30 respuestas: acuerdo 28/30, kappa 0,71, pero dejó pasar 2 de 5 infieles (q25 y q30, la de la caldera de carbón): queda como alarma, no como nota (ADR-008). Salvedad: el juez se ejecutó antes de etiquetar, así que las etiquetas de referencia las puso Claude, no tú.* · *1 h*
- [x] Desglose de errores por tipo de pregunta. *Por tipo y por split en las dos etapas, y diagnóstico de cada fallo: 7 de recuperación y 3 de generación (los datos llegaron y respondió mal). Las prohibiciones son lo peor: 1 de 4.* · *0,5 h*
- [x] `eval/run_eval.py --pipeline pure`, con resultados fechados en `eval/results/`. *Etapas `retrieval` y `generation`, `--ids`, `--no-lookup`. Generación del 17/11 (corrector v2): 0,76 correctas, 0,74 completas, 0 invenciones en las 6 sin respuesta; pero cuando la recuperación falla inventa «Sí, puede» (q28-q30), y 5 respuestas son mixtas (responden y añaden «No consta»).* · *1 h*
- [x] *Regression suite*: correr la evaluación al cambiar el prompt o el chunking. *Resultados fechados con su commit, y `--rescore` para recorregir respuestas guardadas cuando cambia el corrector o el golden set (no el sistema). Revisar a mano los fallos destapó 3 errores del corrector (respuestas mixtas, diagnóstico por unidad en vez de por datos) y 3 del solucionario (q02: el RITE se contradice sobre IDA 2; q18; q23).* · *0,5 h*
- [x] Baseline v0 publicada en el README. · *0,25 h*
- [x] Commit de la Fase 2. *Mensaje en `.git/MSG_F2_RECUPERACION.txt`.* · *0,25 h*

### F2B · Port a LangChain ✅

- [x] Tabla: cada abstracción de LangChain frente a la función de la Fase 1 que sustituye. *En ADR-009.* · *0,5 h*
- [x] `langchain_port/pipeline.py` con la misma interfaz `answer()`, reutilizando el chunking propio. *En `src/rag_normainst/langchain_port/` (`retrieval.py`, `pipeline.py`), sobre el mismo índice. Sin `langchain-huggingface` (cambiaría `huggingface_hub`): clase `E5Embeddings` propia con prefijos.* · *2,5 h*
- [x] Imprimir el prompt real que envía LangChain y alinear `k` y prompt con los tuyos. *`--show-prompt` y una prueba que exige mensajes idénticos carácter a carácter; k = 5; coseno. Sin prefijos e5: 40/42 listas cambian y hit@5 baja de 0,89 a 0,83 sin ningún error.* · *0,75 h*
- [x] `run_eval.py --pipeline langchain`. *Recuperación idéntica el mismo día (41/42 listas, hit@5 0,86, MRR 0,70); generación 0,79 correctas frente a 0,76 por una sola pregunta (q07, ruido de HNSW); 32/42 respuestas idénticas palabra por palabra.* · *0,5 h*
- [x] Tabla Python puro vs LangChain en el README (métricas, líneas de código, dependencias). *238 frente a 138 líneas propias (+ ~35 reutilizadas); 3 dependencias directas, 15 paquetes.* · *1 h*
- [x] Cuándo SÍ y cuándo NO usar el framework, por escrito en `decisions.md`. *ADR-009: la línea principal sigue en Python llano; el port queda como extra opcional.* · *0,75 h*

### F3 · Docker ✅

- [x] Conceptos: imagen frente a contenedor, capas y caché, volúmenes, redes, puertos, variables de entorno. *Incluye el backend WSL2 de Docker Desktop y la prueba con hello-world (imagen frente a contenedor, `--rm`).* · *2 h*
- [x] Lockfile con versiones exactas (ADR-003). *`requirements.lock` (108 paquetes) generado con `pip-compile` dentro de un contenedor `python:3.12-slim`, con el `pip freeze` de Windows como constraints: mismas versiones que la baseline, `torch==2.15.0+cpu`, sin paquetes de NVIDIA. Solo cambia `uvloop` (exclusivo de Linux). Para actualizar: `pip-compile --upgrade-package <paquete>`, que respeta el resto de versiones del lock.* · *0,5 h*
- [x] `Dockerfile` de la aplicación (dependencias antes que código, sin CUDA si no hace falta). *`python:3.12-slim` fijada por digest; capas: dependencias del lock → modelo e5 dentro de la imagen (`HF_HUB_OFFLINE=1`) → `src/` (con `PYTHONPATH`, sin `pip install .`); usuario `app` sin privilegios; `.dockerignore` con lista blanca. Comprobado: la misma pregunta con `retrieve --compare` da los mismos 5 chunks y puntuaciones dentro y fuera de Docker, con Chroma montado desde `chroma/`.* · *2 h*
- [x] Contenedor de Postgres con pgvector. *Servicio `db` con `pgvector/pgvector:0.8.7-pg18`; credenciales en `.env` (fuera del repo, compose se para si falta la contraseña); puerto solo en `127.0.0.1`; healthcheck con `pg_isready`. Comprobado: extensión `vector` 0.8.7 y la app resuelve `db` por DNS dentro de la red de compose.* · *1 h*
- [x] Migrar el almacén de Chroma a pgvector. *`pgstore.py`: tabla `chunks_e5_base` con `vector(768)` y metadatos como columnas; migración de los vectores de Chroma sin recalcularlos, en una transacción e idempotente; `PgRetriever` con búsqueda exacta (`<=>`, sin HNSW) y la misma interfaz; `VECTOR_STORE` elige el almacén. `pgstore check`: 42/42 listas iguales a NumPy sobre Chroma, diferencia máxima 2,1·10⁻⁷. ADR-010.* · *2 h*
- [x] Volumen para que el índice sobreviva a reinicios. *Volumen con nombre `pgdata` montado en `/var/lib/postgresql` (la ruta cambió en Postgres 18). Comprobado con una tabla de prueba: sobrevive a `docker compose down` y `up`. Se volverá a comprobar con el índice tras la migración.* · *0,5 h*
- [x] Conexión con Ollama en el host (`host.docker.internal`). *`generate.py` lee `LLM_BASE_URL` y `LLM_API_KEY` del entorno (por defecto, el Ollama local; una variable vacía cuenta como ausente), con 3 pruebas nuevas. Primera respuesta completa desde el contenedor: cita la IT 1.1.4.3.2 (30 °C), mismos 5 chunks.* · *1 h*
- [x] `docker-compose.yml` con los servicios. *`app` (línea de órdenes, `docker compose run`), `ui` (demo de Streamlit en http://localhost:8501) y `db` (Postgres + pgvector); configuración común en un bloque `x-rag-env`; `depends_on` con `service_healthy`; `VECTOR_STORE=pgvector`. Comprobado: la interfaz responde igual sobre Postgres (mismas similitudes, 30 °C, IT 1.1.4.3.2) sin montar `chroma/`; 79 pruebas.* · *1,5 h*
- [x] Comprobar que la evaluación da lo mismo que antes de migrar. *9/12, el mismo día: recuperación con Chroma (HNSW, conda en Windows) y con pgvector (exacta, Docker): 42/42 listas idénticas hasta k = 10; hit@5 0,889 y MRR 0,723 en los dos. Frente al 1/12 solo cambia q07 (la definición de «met», que HNSW perdía): con búsqueda exacta ya no puede desaparecer. Generación en Docker sobre pgvector: correctas 0,79 y completas 0,76 (33 y 32 de 42); frente a la baseline v0 (0,76/0,74) la única diferencia es q07; 32/42 respuestas idénticas palabra por palabra. Nota: el reloj del contenedor va en UTC (nombres de los ficheros de resultados).* · *0,75 h*
- [x] README: `docker compose up` como única orden. *README y README.es: estado, diagrama de contenedores, sección «Fase 3 · Docker y Postgres + pgvector», fila de resultados, ADR-010 en la tabla, «Cómo se ejecuta» con Docker como camino principal (ingesta dentro de Docker incluida) y sin Docker como alternativa, estructura del repositorio. En el compose, `app` pasa al perfil `cli` (`up` arranca solo db y ui) y monta `data/` entero.* · *0,5 h*
- [x] Commit de la Fase 3. *Comprobación final como si se clonara el repo: ingesta completa dentro de Docker desde el PDF (417 chunks, embeddings recalculados en Linux), migración, `pgstore check` 42/42 y evaluación con las mismas 42 listas; `docker compose up` arranca solo db y ui.* · *0,25 h*

### F4 · API e interfaz ✅

- [x] Concepto: por qué un esquema Pydantic y no un diccionario. *Regla: dataclass dentro, Pydantic en los bordes (lo que cruza la red). Pydantic valida al crear, serializa a JSON y alimenta `/docs`. Una cita inválida `[7]` no es un error de validación sino un dato (`invalid_labels`).* · *0,75 h*
- [x] `Answer` como modelo Pydantic. *`Answer` y `Citation` heredan de `BaseModel` (con descripciones para `/docs`); `Citation` se crea con argumentos con nombre en `parse_citations`; `Hit` sigue como dataclass. `pydantic` declarado en `dependencies` y extra `[api]` (fastapi 0.166, uvicorn; dry-run limpio). `tests/test_answer_model.py`: 5 pruebas (JSON ida y vuelta, tipo incorrecto, solo con nombre, marca inválida como dato, listas no compartidas); 84 en total.* · *0,5 h*
- [x] FastAPI: endpoints de pregunta y salud. *`src/rag_normainst/api.py`: `GET /health` (almacén con `SELECT 1` o `count()`, LLM con `models.list()` a 2 s sin reintentos; ok / degraded 200 / down 503), `POST /search` (solo recuperación) y `POST /ask` (`Answer` + trozos + prompt). `create_app(rag)` para probar con un RAG falso; RAG cargado una vez en el `lifespan`; rutas `def` y no `async def` (el RAG bloquea). Errores: Ollama caído 503, modelo no descargado 422, prompt que llena la ventana 422, Postgres caído 503. Tags y respuestas de error documentadas en `/docs`. `tests/test_api.py`: 14 pruebas; 98 en total.* · *2 h*
- [x] Revisar la documentación automática (`/docs`). *Probado con el RAG real (Chroma fuera de Docker): `/health` ok, `/search` con «¿Qué dice la IT 1.2.4.7.4?» la trae primera con score 1,0, `/ask` responde con citas y prompt, y `{"question": "", "k": 50}` da 422 con dos errores. **Hallazgo:** `/health` daba `degraded` por `APITimeoutError`. Dos causas: un Ollama colgado (puerto en LISTENING sin aceptar conexiones; se arregla matando los procesos) y, debajo, que en Windows `localhost` prueba primero `::1`, Ollama solo escucha en `127.0.0.1` y Windows tarda 2 s en rechazar: 2,1 s por conexión nueva frente a 0,05 s. `OLLAMA_BASE_URL` pasa a `http://127.0.0.1:11434/v1` (también `.env.example`). En Docker no cambia nada (`host.docker.internal`).* · *0,25 h*
- [x] Interfaz Streamlit que llama a la API. *`src/rag_normainst/api_client.py` (solo httpx): `API_URL` (por defecto `http://127.0.0.1:8000`), timeouts separados (conectar 5 s, leer 180 s), `ApiError` con mensaje claro para API apagada, tiempo agotado, 422 por campo y 503; `run_turn` pide `/ask` y, si falla, `/search` para enseñar los trozos igualmente. `demo/app.py` ya no importa el RAG: estado de `/health` en la barra lateral (caché de 10 s) y modelo por defecto tomado de la API. `tests/test_api_client.py`: 8 pruebas con `httpx.MockTransport`. Probado de punta a punta con `AppTest` y en Docker.* · *2,5 h*
- [x] Tercer servicio en el compose. *Dockerfile multi-stage: `base` común, `ui` (requirements-ui.lock, 36 paquetes con las mismas versiones gracias a `-c requirements.lock`; solo `api_client.py` y `demo/`) y `backend` (última etapa; CMD uvicorn en 8000). `requirements.lock` regenerado: solo `+fastapi==0.166.0` (122 paquetes). Compose: servicio `api` (127.0.0.1:8000, healthcheck con Python a `/health`, `start_period` 90 s), `ui` con `API_URL=http://api:8000` y `depends_on: api healthy`; `app` y `api` comparten imagen. Imágenes: ui 808 MB (185 MB comprimida) frente a backend 5,02 GB (1,39 GB). Comprobado: db → api → ui en orden, `/health` ok con pgvector, respuesta con citas y, sin Ollama, aviso amarillo + 503 + trozos visibles.* · *1 h*
- [x] Capturas y diagrama de arquitectura en el README. *README y README.es: estado con la Fase 4, tabla de fases (3 y 4 en ✅; la 3 seguía en ⬜), diagrama de contenedores con `api` (la interfaz solo habla con ella), sección «Fase 4 · API e interfaz» con dos capturas (`docs/img/fase4-ui-respuesta.png`, `fase4-ui-sin-ollama.png`), «Cómo se ejecuta» con el puerto 8000 y la demo en dos terminales, 106 pruebas y estructura del repositorio al día.* · *0,75 h*
- [x] Commit de la Fase 4. *Lo hace el usuario con el mensaje preparado en `.git/MSG_fase4.txt`.* · *0,25 h*

### F5 · Búsqueda híbrida y re-ranking ⬜

- [ ] Por qué la búsqueda semántica falla con códigos y números de artículo. · *0,5 h*
- [ ] Búsqueda léxica (full-text de Postgres o BM25). · *2,5 h*
- [ ] Combinar léxica y vectorial. · *2 h*
- [ ] Re-ranker y cuándo compensa su coste. · *2,5 h*
- [ ] Filtros por metadatos en SQL. · *1 h*
- [ ] Medición contra la baseline (si no mejora, se dice). · *1,5 h*

### F6 · Grafo de conocimiento ⬜

- [ ] Cursos de GraphAcademy (Fundamentals, Cypher, Data Modeling, GenAI, GraphRAG). · *7,5 h*
- [ ] Modelo: nodos (documento, sección, artículo, concepto…) y aristas (contiene, referencia, modifica, aplica a). · *2 h*
- [ ] Fuente de las relaciones "modifica" (HTML o análisis del BOE). · *1,5 h*
- [ ] Neo4j en un contenedor. · *1 h*
- [ ] Carga del grafo desde los chunks y sus `refs`. · *2,5 h*
- [ ] Recuperación híbrida: vectorial + vecinos en el grafo. · *3 h*
- [ ] Medición contra la baseline en preguntas que necesiten artículos relacionados. · *1,5 h*
- [ ] (Opcional) La misma ontología en OWL/RDF con SPARQL. · *1 h*

### F7 · Function calling y agentes ⬜

- [ ] Function calling a mano: definiciones de herramientas, petición estructurada, ejecución, respuesta. · *3 h*
- [ ] Modos de fallo: argumentos mal formados, herramientas inventadas, bucles que no convergen. · *1,5 h*
- [ ] Herramientas: consultar normativa, buscar en el grafo, responder directamente. · *2 h*
- [ ] Agente que decide entre ellas. · *2 h*
- [ ] Reimplementar con LangGraph y comparar. · *2 h*
- [ ] Cuándo una cadena determinista gana a un agente. · *0,5 h*
- [ ] Medición y commit. · *1 h*

### F8 · Airflow (opcional) ⬜

- [ ] Planteamiento: vocabulario estándar de tu proceso nocturno de 10 000 documentos. · *1 h*
- [ ] DAG de ingesta: extraer, trocear, embeddings, cargar. · *8 h*
- [ ] Reintentos y programación. · *3 h*
- [ ] Relanzado por fechas (*backfill*). · *3 h*
- [ ] Idempotencia: relanzar sin duplicar. · *3,5 h*
- [ ] Commit y README. · *1,5 h*

## Calendario orientativo

A unas 9 h por semana, el núcleo (F0-F4, 50 h) termina en la semana 7 y las extensiones (62 h) en la 17. El diagrama interactivo está en el dashboard.

| Fase | Horas | Semanas | Tipo |
| --- | --- | --- | --- |
| F0 · Repositorio | 2 | 1 | Núcleo |
| F1 · RAG en Python puro | 14 | 1-2 | Núcleo |
| **F2 · Evaluación** | 8 | 3 | Núcleo |
| F2B · Port a LangChain | 6 | 4 | Núcleo |
| F3 · Docker | 12 | 5-6 | Núcleo |
| F4 · API e interfaz | 8 | 7 | Núcleo |
| F5 · Búsqueda híbrida | 10 | 8-9 | Extensión |
| F6 · Grafo | 20 | 10-12 | Extensión |
| F7 · Agentes | 12 | 13-14 | Extensión |
| F8 · Airflow | 20 | 15-17 | Opcional |

La evaluación (F2) va en negrita porque es la bisagra: sin ella el port a LangChain de la F2B no se puede comparar con nada. Si una fase se alarga, se recorta de las extensiones, nunca de la F2.

## Estructura del repositorio

```
RAG/
├── README.md                # en inglés: problema, arquitectura, cómo ejecutar, resultados
├── LICENSE                  # MIT
├── pyproject.toml           # metadatos y dependencias del paquete (pytest en el grupo dev)
├── .env.example             # variables sin valores reales
├── .gitignore               # .env, data/raw/*, data/interim/, data/processed/, índices
├── .gitattributes           # finales de línea LF
├── docs/
│   ├── plan.md              # este plan
│   ├── decisions.md         # registro de decisiones (inglés, referencia)
│   ├── decisions.es.md      # registro de decisiones (español)
│   └── dashboard/index.html # plan interactivo
├── data/
│   ├── raw/                 # PDFs, fuera de git (solo .gitkeep)
│   ├── interim/             # salidas intermedias (líneas extraídas, inspector), fuera de git
│   ├── processed/           # chunks listos para indexar, fuera de git
│   └── sample/              # muestra pequeña de texto del BOE
├── src/rag_normainst/       # línea principal, Python puro (Fase 1)
│   ├── __init__.py          # vacío; sin imports pesados
│   ├── config.py
│   ├── ingest/
│   │   ├── extract.py             # ✅ PDF → líneas limpias con formato
│   │   ├── inspect_extraction.py  # ✅ inspector visual PDF frente a lo extraído
│   │   └── chunk.py               # ✅ troceado por estructura (lo reutiliza la 2B)
│   ├── embeddings.py        # modelos de embeddings y medida en tokens
│   ├── store.py             # índice en Chroma (coseno, idempotente, red de seguridad)
│   ├── retrieve.py          # búsqueda top-k: Chroma y NumPy a mano
│   ├── generate.py
│   ├── pipeline.py          # answer(question) -> Answer
│   └── langchain_port/      # Fase 2B: retrieval.py y pipeline.py, misma interfaz answer()
├── eval/
│   ├── golden_seed.jsonl    # ✅ semilla: 6 preguntas con el chunk esperado
│   ├── golden_set.jsonl     # tus preguntas de referencia
│   ├── run_eval.py          # --pipeline pure | langchain
│   └── results/             # una ejecución por fichero, con fecha
└── tests/
    ├── test_extract.py      # ✅ 12 pruebas del extractor
    └── test_chunk.py        # ✅ 16 pruebas del chunker (417 chunks con 250 palabras)
```

El port a LangChain importa el chunking de `src/rag_normainst/ingest/chunk.py` en vez de usar un splitter propio del framework. Así la comparación mide lo que cambia el framework, no un troceado distinto.

## Decisiones pendientes y siguiente paso

Ver **Estado actual**, al principio de este documento.
