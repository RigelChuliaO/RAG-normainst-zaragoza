# Fase 2B · Port a LangChain

> Apuntes de estudio del proyecto *RAG sobre el RITE*. Fase terminada (6/6 tareas, 6 h).
> Commit: `8d84837`. Decisión: ADR-009.
> Código: `src/rag_normainst/langchain_port/` (`retrieval.py`, `pipeline.py`).
> Recurso: vídeo «HNSW: El índice detrás de la búsqueda semántica» (canal jose antonio): https://www.youtube.com/watch?v=1nXHi0dIvUU

---

## 0. Objetivo de la fase

Responder **con números** a la pregunta: *¿qué me da un framework y qué me esconde?*

Para que la comparación mida **el framework** y nada más, todo lo demás se deja fijo:

```
                ┌─────────── igual en los dos ───────────┐
                │ mismo chunking (el propio)             │
                │ mismo índice de Chroma (rite_e5-base)  │
                │ mismo modelo de embeddings y prefijos  │
                │ mismo prompt (carácter a carácter)     │
                │ mismo k = 5, mismo LLM, temperatura 0  │
                │ misma interfaz answer() -> Answer      │
                │ mismo golden set y mismo run_eval.py   │
                └────────────────────────────────────────┘
       Python llano (Fase 1)                LangChain (Fase 2B)
       run_eval --pipeline pure             run_eval --pipeline langchain
```

Si cambian dos cosas a la vez, no se sabe cuál causa la diferencia. Es un experimento controlado.

---

## 1. Qué es un framework de LLM y por qué existe

LangChain (y LlamaIndex, Haystack…) ofrece **interfaces comunes** para las piezas de una aplicación con LLM: cargadores de documentos, troceadores, embeddings, almacenes vectoriales, retrievers, plantillas de prompt, modelos de chat, y una forma de **encadenarlas**.

| Lo que da | Lo que cuesta |
| --- | --- |
| Cambiar de proveedor / almacén cambiando una clase | Valores por defecto que deciden por ti sin que lo veas |
| Integraciones ya hechas (cientos) | Muchas dependencias que cambian a menudo |
| Streaming, lotes, trazas, callbacks «gratis» | Una capa más que depurar y entender |
| Vocabulario común en el sector (aparece en ofertas) | Lo específico de tu dominio no viene hecho |

---

## 2. Las abstracciones de LangChain que se usaron

### 2.1 `Runnable`: la pieza universal

Casi todo en LangChain es un **Runnable**: un objeto con los mismos métodos:

- `invoke(x)` → procesa una entrada.
- `batch([x1, x2…])` → varias a la vez.
- `stream(x)` → resultado por partes (token a token).

Como todos comparten interfaz, se pueden **componer**.

### 2.2 LCEL: encadenar con `|`

**LCEL** (*LangChain Expression Language*) usa el operador `|` (como una tubería de Unix): la salida de uno es la entrada del siguiente.

```python
cadena = prompt | llm          # prompt.invoke(x) → llm.invoke(...)
```

Piezas auxiliares:

| Pieza | Qué hace | Analogía |
| --- | --- | --- |
| `RunnableLambda(f)` | Convierte una función normal en Runnable | envoltorio |
| `RunnablePassthrough()` | Devuelve la entrada tal cual | cable directo |
| `RunnableParallel(a=…, b=…)` | Ejecuta varias ramas con la misma entrada → diccionario | bifurcación |
| `RunnablePassthrough.assign(c=…)` | Añade una clave al diccionario sin perder las demás | «y además…» |

### 2.3 La cadena del proyecto, paso a paso

```python
def build_chain(retriever, llm):
    to_hits = RunnableLambda(lambda q: [doc_to_hit(d) for d in retriever.invoke(q)])
    return (
        RunnableParallel(hits=to_hits, question=RunnablePassthrough())          # 1
        | RunnablePassthrough.assign(context=lambda x: format_context(x["hits"]))  # 2
        | RunnablePassthrough.assign(message=PROMPT | llm)                      # 3
        | RunnableLambda(to_answer)                                             # 4
    )
```

Cómo va creciendo el dato que viaja por la cadena:

```
 "¿Qué temperatura…?"
   │ 1 RunnableParallel
   ▼
 {hits: [Hit…], question: "¿Qué temperatura…?"}
   │ 2 assign(context)
   ▼
 {hits, question, context: "[1] IT 1.1.4.1.2 …\n\n[2] …"}
   │ 3 assign(message = PROMPT | llm)     ← PROMPT usa {context} y {question}
   ▼
 {hits, question, context, message: AIMessage("Entre 21 y 23 °C [1]…")}
   │ 4 to_answer (código propio)
   ▼
 Answer(text, citations, retrieved_ids, no_consta, …)
```

### 2.4 `Document`

El objeto estándar para un trozo de texto: `page_content` (el texto), `metadata` (diccionario) e `id`. Equivale a una línea de `chunks.jsonl`. Ojo: **los metadatos tienen que viajar enteros** o no se puede citar.

### 2.5 `Embeddings`

Interfaz con solo dos métodos: `embed_documents(textos)` y `embed_query(texto)`. Es justo la asimetría documento/pregunta de e5. Se escribió una clase propia, `E5Embeddings`, para poner los prefijos:

```python
class E5Embeddings(Embeddings):
    def embed_documents(self, texts):
        prefix = self.spec.passage_prefix if self.use_prefixes else ""
        ...
    def embed_query(self, text):
        prefix = self.spec.query_prefix if self.use_prefixes else ""
        ...
```

`use_prefixes=False` existe para **medir el error** de olvidarlos.

### 2.6 `VectorStore`

Interfaz común de almacenes vectoriales (`similarity_search`, `similarity_search_with_score`, `add_documents`…). Se usó `Chroma` de `langchain-chroma` **conectado a la colección que ya creó `store.py`**, no a una nueva.

### 2.7 `Retriever` (`BaseRetriever`)

Un Runnable que recibe una pregunta y devuelve `Document`s. Normalmente se obtiene con `vectorstore.as_retriever()`. Aquí se escribió uno propio, `CitedUnitRetriever`, porque la **búsqueda por id** de una IT citada no existe en LangChain.

### 2.8 `ChatPromptTemplate`

Plantilla de mensajes con **huecos entre llaves**:

```python
PROMPT = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_PROMPT),
    ("human", "FRAGMENTOS\n\n{context}\n\nPREGUNTA\n{question}"),
])
```

**Trampa:** las llaves `{}` son huecos. Si el texto del system tuviera llaves literales (un JSON de ejemplo, por ejemplo), habría que escribirlas dobles `{{ }}` o la plantilla fallaría o, peor, se comería el texto.

### 2.9 `ChatModel` (`ChatOllama`)

Interfaz común de modelos de chat. Se configuró igual que la Fase 1: temperatura 0 y `num_ctx = 4096`. Diferencia: `ChatOllama` usa la **API nativa** de Ollama, no el endpoint `/v1` compatible con OpenAI.

---

## 3. Tabla de equivalencias (ADR-009)

| LangChain | Python llano (Fase 1) | Nota |
| --- | --- | --- |
| `Document` | una línea de `chunks.jsonl` | metadatos enteros para citar |
| `Embeddings` (propia `E5Embeddings`) | `embeddings.py` | `HuggingFaceEmbeddings` no pondría los prefijos |
| `Chroma` (langchain-chroma) | `store.py` | colección existente en coseno; las nuevas de LangChain usan L2 |
| `BaseRetriever` (propio `CitedUnitRetriever`) | `Retriever.search_with_lookup` | k = 5 (por defecto 4); búsqueda por id no existe |
| `ChatPromptTemplate` | `build_messages` + `format_context` | una prueba exige mensajes idénticos |
| `ChatOllama` | `make_client` + `generate` | API nativa en lugar de `/v1` |
| cadena LCEL | `RAG.answer` | — |
| — | `parse_citations`, `is_no_consta` | siguen en Python llano, al final de la cadena |

**Lo que LangChain NO hace y sigue haciendo el código propio:** traducir `[n]` a citas, el «No consta» estricto, detectar respuestas mixtas y parar si el prompt llena la ventana. Justo las piezas **críticas** del dominio.

---

## 4. Los valores por defecto como trampa

Tres valores por defecto de LangChain habrían cambiado los resultados **sin ningún error**:

| Defecto | Efecto | Medida / defensa |
| --- | --- | --- |
| `HuggingFaceEmbeddings` sin prefijos e5 | Peor recuperación | Sin prefijos: **40/42 listas cambian**, hit@5 0,89 → 0,83 |
| Colecciones nuevas en **L2** | Otras puntuaciones | Conectar a la colección existente en coseno |
| `as_retriever()` con **k = 4** | Un chunk menos que la Fase 1 | `k = 5` explícito |

**Defensa general: imprimir el prompt real.** `--show-prompt` muestra exactamente los mensajes que se enviarían al modelo, y una prueba automática exige que sean **idénticos carácter a carácter** a los de la Fase 1. Si no se comprueba, la diferencia de métricas puede ser un artefacto de un prompt distinto.

> Regla para cualquier framework: **nunca confiar en un valor por defecto que afecte a la medida**. Fijarlo explícitamente y comprobarlo.

---

## 5. Coste en dependencias

- Extra opcional `[langchain]`: `langchain-core`, `langchain-chroma`, `langchain-ollama` → **3 directas, 15 paquetes** en total.
- **Se dejó fuera `langchain-huggingface`**: un `pip install --dry-run` mostró que cambiaba la versión de `huggingface_hub`, del que dependen `sentence-transformers` y `transformers`. Instalarlo podía romper la línea principal.

**Hábito aprendido:** `python -m pip install --dry-run paquete` antes de añadir una dependencia: enseña qué instalaría y qué **cambiaría** sin tocar nada.

---

## 6. Resultados

| | Python llano | LangChain |
| --- | --- | --- |
| Recuperación (mismo día) | hit@5 0,86 · MRR 0,70 | **idéntica**: 41/42 listas, mismas puntuaciones |
| Correctas | 0,76 | 0,79 |
| Completas | 0,74 | 0,76 |
| Respuestas idénticas palabra por palabra | — | 32 / 42 |
| Líneas de código propias | 238 | 138 (+ ~35 reutilizadas del llano) |
| Dependencias | — | +15 paquetes |

### Cómo leer la diferencia 0,76 → 0,79

**Es una sola pregunta (q07)**: 1/42 ≈ 0,024, que con el redondeo se ve como 0,03. Y la causa no fue LangChain, sino que la búsqueda aproximada HNSW encontró ese día un trozo que otro día no (siguiente apartado). Conclusión honesta: **mismos resultados dentro del ruido**.

De las 10 respuestas que no son idénticas, 9 solo cambian la **redacción** con el mismo contexto. Causa probable: API nativa de Ollama frente a `/v1` (pequeñas diferencias en cómo se monta la petición), no el framework en sí.

### Las líneas de código engañan

138 frente a 238 parece una victoria clara, pero el port **reutiliza** unas 35 líneas del código llano (citas, «No consta», `format_context`) y necesitó **tres piezas a medida** (`E5Embeddings`, `CitedUnitRetriever`, `to_answer`). Lo que el framework ahorra es lo genérico; lo específico hubo que escribirlo igual.

---

## 7. Lección importante: el no determinismo de HNSW

### 7.1 Qué se observó

Con **el mismo código y el mismo índice**:

- La definición de «met» (una línea del Apéndice 1) se encontró el 19/11 y **no** el 1/12.
- En q17 cambia el chunk del 7.º puesto.

### 7.2 Por qué puede pasar

HNSW es una búsqueda **aproximada** (ANN):

```
  Capa 2:   A ─────────────── F                 (pocos nodos, saltos largos)
            │                 │
  Capa 1:   A ──── C ──── E ── F ── H           (más nodos)
            │      │      │    │    │
  Capa 0:   A─B─C─D─E─F─G─H─I─J─K─…            (todos los vectores)

  La búsqueda entra arriba, baja "acercándose" a la pregunta y, en la capa 0,
  explora solo una lista limitada de candidatos (ef_search). Lo que queda fuera
  de esa lista no se compara nunca.
```

- No compara contra todos: recorre un grafo y explora una lista de candidatos de tamaño `ef_search`.
- Un chunk «en el borde» (puntuación parecida a la de sus vecinos, o en una zona mal conectada del grafo) puede entrar o quedarse fuera según detalles de cómo se cargó o recorrió el índice.
- Con **417 chunks** no hace falta aproximar: la búsqueda exacta cuesta prácticamente lo mismo.

### 7.3 Consecuencias de método

- **Solo se comparan ejecuciones del mismo día sobre el mismo índice.**
- Una diferencia de una pregunta puede ser ruido de la búsqueda, no del cambio que se está probando.
- Mejora apuntada para la Fase 5: búsqueda exacta (`search_numpy`, que ya existe) o subir `ef_search`.

> Esto conecta con la Fase 2: sin una evaluación por pregunta y una revisión de **qué** cambia, se habría concluido «LangChain mejora un 3 %».

---

## 8. Decisión (ADR-009)

**La línea principal sigue en Python llano.** El port queda como extra opcional `[langchain]`, evaluable con `run_eval.py --pipeline langchain` (también `langchain-noprefix` para reproducir el error de los prefijos).

### Cuándo SÍ usar el framework

- Prototipos rápidos.
- Cambios frecuentes de proveedor de LLM o de almacén vectorial.
- Equipos que ya lo usan (vocabulario común).
- Cuando habría que escribir a mano streaming, lotes, trazas o **agentes** (Fase 7, LangGraph).

### Cuándo NO

- Cuando las piezas críticas son justo las que el framework no trae (aquí: citas, búsqueda por id, «No consta»).
- Cuando cada paso tiene que poder **explicarse y auditarse** (normativa).
- Cuando un árbol de dependencias grande y cambiante pesa más que ~200 líneas propias.

### Cómo sabremos si era un error

Si las fases siguientes (híbrida, re-ranking, agentes) necesitan muchas integraciones que LangChain ya trae y el código llano empieza a **duplicarlas**, se pasa la línea principal al framework.

---

## 9. Cómo sabría que el port funciona

1. **Prompt idéntico** carácter a carácter (prueba automática + `--show-prompt`).
2. **Recuperación idéntica** el mismo día (41/42 listas, mismas puntuaciones).
3. **Misma evaluación**, mismas métricas dentro del ruido, revisando **qué preguntas** cambian.
4. **Mutación**: quitar los prefijos (`langchain-noprefix`) y ver que las métricas bajan. Si no bajaran, la comparación no sería sensible.

---

## 10. Glosario rápido

| Término | Significado |
| --- | --- |
| Runnable | Pieza de LangChain con `invoke`/`batch`/`stream` |
| LCEL | Encadenar Runnables con `|` |
| RunnableParallel | Varias ramas con la misma entrada → diccionario |
| RunnablePassthrough.assign | Añadir una clave al diccionario que viaja |
| Document | Texto + metadatos + id |
| Retriever | Pregunta → Documents |
| ChatPromptTemplate | Plantilla de mensajes con huecos `{}` |
| ANN | Búsqueda aproximada de vecinos |
| ef_search | Tamaño de la lista de candidatos de HNSW al buscar |
| Dry-run | Simular una instalación sin hacerla |

---

## 11. Preguntas de repaso

1. ¿Qué se dejó fijo para que la comparación midiera solo el framework?
2. ¿Qué es un Runnable y por qué permite usar `|`?
3. Describe qué contiene el diccionario después de cada paso de la cadena del proyecto.
4. Nombra los tres valores por defecto que habrían falseado la comparación.
5. ¿Por qué se imprimió el prompt real y se exigió que fuera idéntico?
6. ¿Por qué se descartó `langchain-huggingface`?
7. Correctas 0,76 frente a 0,79: ¿mejora LangChain? Justifícalo.
8. ¿Por qué HNSW puede devolver resultados distintos con el mismo índice y por qué aquí no compensa?
9. ¿Qué piezas siguieron en Python llano y por qué?
10. ¿En qué fase del proyecto sí podría compensar el framework y por qué?

<details>
<summary>Respuestas breves</summary>

1. Chunking, índice, embeddings y prefijos, prompt, k, LLM, temperatura, interfaz y golden set.
2. Un objeto con `invoke`/`batch`/`stream`; como todos comparten interfaz, la salida de uno sirve de entrada al siguiente.
3. {hits, question} → + context → + message → Answer.
4. Embeddings sin prefijos e5, colección en L2, k = 4.
5. Para que una diferencia de métricas no sea un artefacto de un prompt distinto.
6. El dry-run mostró que cambiaba `huggingface_hub`, del que depende la línea principal.
7. No: es una pregunta (q07) y se debe al ruido de HNSW; dentro del ruido son iguales.
8. Explora solo una lista limitada de candidatos en un grafo; con 417 chunks la búsqueda exacta cuesta casi lo mismo.
9. Citas, «No consta», respuestas mixtas y control de la ventana: son lo crítico del dominio y el framework no lo trae.
10. Fase 7 (agentes con LangGraph): bucles, estado y herramientas que habría que escribir a mano.

</details>
