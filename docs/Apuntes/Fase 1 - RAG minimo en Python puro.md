# Fase 1 · RAG mínimo en Python puro

> Apuntes de estudio del proyecto *RAG sobre el RITE*. Fase terminada (31/31 tareas, 14 h).
> Commits: `c30e6b6`, `d07eb06`, `af06419`, `ae8cb8e`, `50f8941`. Decisiones: ADR-004 a ADR-007.
> Vídeo de apoyo en esta carpeta: **«1 Anatomia de un RAG.mp4»**.

---

## 0. Qué es un RAG y por qué existe

**RAG = Retrieval-Augmented Generation** (generación aumentada con recuperación). En lugar de preguntarle al LLM «de memoria», primero se **buscan** los fragmentos de los documentos que tratan de la pregunta y se le dan dentro del prompt, con la orden de responder **solo** con ellos.

Resuelve tres problemas de un LLM a secas:

| Problema del LLM solo | Cómo lo resuelve el RAG |
| --- | --- |
| No conoce tus documentos (o los conoce mal) | Se los pasas en el prompt |
| Inventa con seguridad (alucina) | Le obligas a apoyarse en fragmentos concretos y a decir «no consta» |
| No se puede verificar | Cada afirmación lleva la cita del fragmento del que sale |

Prueba real del proyecto: a «¿Qué es el RITE?», el modelo **sin RAG** se inventó un decreto; **con RAG** respondió bien citando el artículo 1.

### El pipeline completo

```
  ══════════════ INDEXACIÓN (una vez, offline) ══════════════

  PDF del BOE ──► extract.py ──► líneas limpias ──► chunk.py ──► 417 chunks
                  (PyMuPDF)      + formato          (estructura)     │
                                                                     ▼
                                       store.py: e5-base ──► vectores ──► Chroma (disco)

  ══════════════ CONSULTA (cada pregunta, online) ═══════════

  pregunta ──► "query: " + pregunta ──► vector ──► Chroma: top-k ──► 5 chunks
                                                    (+ búsqueda por id)  │
                                                                         ▼
       Answer ◄── citas por código ◄── LLM (qwen3:4b-instruct) ◄── prompt con [1]…[5]
```

Hay **dos tiempos**: la indexación (cara, se hace una vez) y la consulta (barata, en cada pregunta). La regla de oro que los une: **el mismo modelo de embeddings en los dos lados**.

---

## 1. Extracción del PDF (pieza 1) · ADR-004

### 1.1 Un PDF no tiene estructura, tiene maquetación

Un PDF describe **dónde se dibuja cada letra**, no qué es un título o un párrafo. La estructura (artículo, sección, tabla) hay que **reconstruirla** a partir de señales visuales: negrita, tamaño de letra, sangría, posición en la página.

**Por qué el PDF y no el HTML/XML del BOE** (que ya trae los artículos etiquetados): el PDF es el caso realista. Normas UNE, manuales y documentación de obra solo existen en PDF. Aprender a ingerir PDF es la habilidad transferible.

### 1.2 PyMuPDF: de la página a *spans*

PyMuPDF devuelve el texto en una jerarquía: página → bloques → líneas → **spans** (tramos con la misma fuente). Cada span trae su texto, fuente, tamaño, *flags* (negrita, cursiva…) y su caja (`bbox`: x0, y0, x1, y1).

El extractor del proyecto guarda **cada línea con sus señales**, sin decidir todavía qué es:

```python
@dataclass
class Line:
    page: int | None   # número de página IMPRESO (del pie "Página N")
    pdf_page: int      # página física dentro del fichero
    text: str
    bold_ratio: float  # proporción de caracteres en negrita (0.0 a 1.0)
    size: float        # tamaño de letra mayor de la línea
    font: str
    x0: float; y0: float; x1: float; y1: float   # posición
```

- **`bold_ratio`**: no basta con «¿está en negrita sí/no?». En el RITE, los encabezados de artículo llevan el **número en negrita y el título en cursiva**: la línea es *parcialmente* negrita. Una proporción captura eso.
- La negrita se lee de un bit: en `span["flags"]`, el valor 16 indica negrita.

### 1.3 Separar responsabilidades: extraer ≠ trocear

```
extract.py  →  "esto es lo que hay en el PDF, limpio y con sus señales"
chunk.py    →  "esto es un artículo, esto una IT, esto una tabla"
```

Si mañana cambia la regla de troceado, no hay que volver a leer el PDF. Cada etapa escribe un fichero intermedio (`data/interim/*.lines.jsonl`) que se puede **inspeccionar** (`inspect_extraction.py` pone el PDF y lo extraído lado a lado).

### 1.4 Qué se limpia

- **Portada e índice:** todo lo anterior a la línea `TEXTO CONSOLIDADO`.
- **Cabecera y pie** de cada página (el número del pie se guarda como página impresa: sirve para citar).
- **Aviso legal final**, filtrado por la frase **completa** (`^…$`) para no borrar por accidente un párrafo que se le parezca.
- Imágenes (el logo).

**¿Por qué es crítico quitar el índice?** Sus líneas son *solo títulos*. En la búsqueda semántica, un título se parece muchísimo a una pregunta, así que el índice ganaría a los chunks con el contenido real.

### 1.5 *Fail fast*: parar en lugar de seguir mal

Si el extractor no encuentra `TEXTO CONSOLIDADO`, **lanza un error**. Sin esa comprobación, seguiría y acabaría indexando el índice sin que nadie se diera cuenta. Principio general: **un error ruidoso hoy es más barato que un resultado silenciosamente malo mañana.**

### 1.6 Versionado de datos: SHA-256

El extractor guarda en `.meta.json` el id del documento, la versión del corpus (02/08/2022) y el **hash SHA-256** del PDF. Un hash es una «huella» del fichero: si cambia un solo byte, cambia el hash. Sirve para responder: *¿este cambio en la evaluación viene del código o de que el corpus es otro?*

### 1.7 Validar la extracción: invariantes, no palabras

Las pruebas (`tests/test_extract.py`) no comprueban cada palabra del PDF; comprueban **invariantes de dominio** que tienen que cumplirse siempre:

- Artículos del 1 al 47 **sin huecos**.
- Cada sección IT tiene su padre.
- No quedan restos de maquetación (cabeceras, pies).
- Páginas del cuerpo: 5 a 96.

**Mutation testing (ejercicio hecho):** borrar a mano «Artículo 23.» del fichero extraído y comprobar que la prueba **falla**. Si al romper los datos la prueba sigue en verde, la prueba no protege nada.

### 1.8 Hallazgos sobre el PDF real

- Encabezados IT **sin negrita** → se detectan por expresión regular a principio de línea, no por formato.
- Errata en el propio PDF: «IT 1.2. 4.7».
- Tablas en letra de 8 y 6,5 pt (unas 800 líneas).
- Apéndices 4 y 5 (formularios) son **imágenes**: su texto no se extrae. Limitación aceptada.
- El consolidado **no** dice qué norma modificó cada artículo (afectará a la Fase 6).

---

## 2. Chunking por estructura (pieza 2) · ADR-005

### 2.1 Qué es un chunk y por qué lo condiciona todo

El **chunk** (trozo) es la unidad que:

1. se convierte en vector,
2. se recupera,
3. lee el LLM,
4. se cita.

Si el chunk está mal cortado, **nada posterior lo arregla**: un requisito partido por la mitad no lo recupera bien ningún embedding ni lo entiende ningún LLM, y una cita a un trozo que mezcla dos artículos no es verificable.

### 2.2 Estrategias de chunking

| Estrategia | Cómo corta | Pros | Contras |
| --- | --- | --- | --- |
| Tamaño fijo + solapamiento | Cada N tokens, repitiendo M | Trivial | Corta frases y artículos por la mitad |
| Recursivo por separadores | Intenta `\n\n`, luego `\n`, luego `.`… | Respeta algo los párrafos | No conoce la estructura del documento |
| *Semantic chunking* | Corta donde cambia el tema (embeddings) | Se adapta al contenido | Caro, impredecible, difícil de citar |
| **Por estructura** | Por las unidades del documento | 1 chunk = 1 unidad = 1 cita | Exige analizar el documento |
| Jerárquico (*parent-child*) | Recupera hijos pequeños, entrega el padre | Precisión + contexto | Más complejo |

**Decisión:** por estructura, porque la normativa tiene estructura explícita y la cita es el producto.

### 2.3 Las reglas del chunker

- Un chunk por **artículo**, **disposición**, **sección IT con texto propio** y **definición** del Apéndice 1.
- Los encabezados **sin texto propio** (Parte, Capítulo, IT padre) no son chunks: solo aportan su título a la **ruta** de los hijos.
- Unidades largas → se parten por apartados numerados («1.», «2.») y, si no basta, por párrafos, hasta **250 palabras**. Cada trozo lleva id propio (`#1`, `#2`).
- **Nunca** se juntan dos unidades distintas: un artículo corto se queda corto.
- Las tablas van dentro de su sección (`has_table = True`).

### 2.4 Dos textos por chunk: `text` y `embed_text`

```
embed_text = "Parte II › IT 1 › IT 1.1 › … › IT 1.1.4.1.2 Temperatura operativa y humedad relativa"
             + cuerpo
text       = cuerpo
```

- **`embed_text`** (ruta + cuerpo) va al **embedding**: una sección corta como «Exigencia de calidad del aire» no dice de qué trata sin su contexto; la ruta se lo da.
- **`text`** (solo cuerpo) va al **prompt**: no gasta tokens del LLM repitiendo rutas.

La ruta aporta contexto **sin duplicar contenido**, que es lo que haría el solapamiento.

### 2.5 Ids deterministas y legibles

`RITE:art-2`, `RITE:IT-1.1.4.1.2`, `RITE:IT-3.3#2`, `RITE:AP1:aire-de-expulsion`.

- **Deterministas:** dos ejecuciones dan el mismo fichero. Imprescindible para comparar.
- **Legibles:** se entienden al revisar a mano.
- **Estables:** el golden set de la Fase 2 los referencia (por unidad, la parte antes de `#`).

### 2.6 Señales de maquetación usadas

- Párrafo nuevo **sangrado** (x0 ≈ 107,7); línea de continuación **pegada al margen** (x0 ≈ 90,7). Esto distingue un encabezado IT real de una referencia cruzada que cae a principio de línea, y permite unir títulos que ocupan dos líneas.
- Tablas: letra de menos de 10 pt.

### 2.7 Referencias cruzadas (`refs`)

El chunker detecta con patrones textos como «artículo 18» o «IT 1.2.4» y los guarda en `refs`. No se usan todavía: son la semilla del **grafo de conocimiento** de la Fase 6.

### 2.8 Resultado

417 chunks · mediana 109 palabras · máximo 250 · 58 unidades partidas · 106 definiciones · 26 chunks con tabla · los 47 artículos y las 130 IT hoja presentes · 49 780 palabras en las unidades = 49 780 en los chunks (**no se pierde texto**).

### 2.9 Limitaciones conocidas

- Tablas como texto plano, una celda por línea: el LLM las lee, pero la recuperación de un valor concreto puede fallar.
- Rutas largas en IT profundas (unas 40 palabras) que ocupan ventana.
- Una lista «a), b)…» puede quedar separada de su frase de introducción si el apartado supera el límite.

---

## 3. Embeddings (pieza 3) · ADR-006

### 3.1 Qué es un embedding

Un **embedding** es un vector de números (768 en e5-base) que representa el **significado** de un texto. El modelo está entrenado para que textos que significan lo mismo queden **cerca** en ese espacio, aunque usen palabras distintas.

```
            dimensión 2
               ▲
               │    • "temperatura de confort en invierno"
               │   • "¿qué temperatura se exige en invierno?"
               │
               │                      • "revisión periódica de calderas"
               │                    • "¿cada cuánto se inspecciona?"
               └───────────────────────────────► dimensión 1
   (dibujo en 2D; el real tiene 768 dimensiones)
```

Es lo que permite la **búsqueda semántica**: encontrar el artículo correcto aunque la pregunta no use sus palabras exactas.

### 3.2 Embeddings densos frente a léxicos

- **Densos** (e5, bge): capturan el significado. Fallan con **códigos y números** («IT 1.2.4.7.4»): para el modelo es una secuencia rara de dígitos.
- **Léxicos / sparse** (BM25, TF-IDF): cuentan palabras. Clavan los códigos exactos, fallan con sinónimos.

Esta diferencia es el motivo de la **búsqueda por id** de la pieza 5 y de la **búsqueda híbrida** de la Fase 5.

### 3.3 Cómo se elige un modelo de embeddings

| Criterio | Pregunta | En el proyecto |
| --- | --- | --- |
| Idioma | ¿Está entrenado en castellano? | Multilingüe obligatorio |
| **Ventana** (tokens máximos) | ¿Cabe un chunk entero? | 512 en e5; lo que pasa de ahí **se trunca sin avisar** |
| Dimensiones | Tamaño del vector (memoria, velocidad) | 384 / 768 / 1024 |
| Tamaño del modelo | ¿Corre en mi hardware? | CPU (la GPU es para el LLM) |
| Prefijos | ¿Exige instrucciones especiales? | e5 sí |
| Calidad | Benchmarks (MTEB) y, sobre todo, **tu** evaluación | Se mide en la Fase 2 |

Candidatos:

| Modelo | Dim. | Ventana | Prefijos | Nota |
| --- | --- | --- | --- | --- |
| multilingual-e5-small | 384 | 512 | sí | el más rápido |
| **multilingual-e5-base** | 768 | 512 | sí | **elegido** |
| bge-m3 | 1024 | 8192 | no | grande; también da vectores *sparse* |
| paraphrase-multilingual-MiniLM | — | **128** | — | **descartado**: truncaría casi todos los chunks |

> Error de tutorial: usar MiniLM con chunks de 500 palabras. Funciona sin error… y el modelo solo lee el primer cuarto de cada chunk.

### 3.4 Los prefijos de e5: `query:` y `passage:`

Los modelos e5 se entrenaron con `"query: "` delante de las preguntas y `"passage: "` delante de los documentos. Es una búsqueda **asimétrica**: una pregunta corta y un párrafo largo no tienen la misma forma, y el prefijo le dice al modelo qué está codificando.

Sin prefijos el modelo **sigue funcionando, pero peor y sin avisar**. En la Fase 2B se midió: sin prefijos, 40 de 42 listas de resultados cambian y hit@5 baja de 0,89 a 0,83.

En el código, lo propio de cada modelo vive en **un solo sitio**:

```python
MODELS = {
    "e5-base":  ModelSpec("intfloat/multilingual-e5-base",  "query: ", "passage: ", 512, 768),
    "e5-small": ModelSpec("intfloat/multilingual-e5-small", "query: ", "passage: ", 512, 384),
    "bge-m3":   ModelSpec("BAAI/bge-m3", "", "", 8192, 1024),
}
```

### 3.5 Ventana del modelo frente a tamaño del chunk

El límite del chunk se puso en **palabras**, pero el límite real del modelo está en **tokens** (trozos de palabra del tokenizer). La relación no es fija:

- Castellano en el RITE: **1,41 tokens por palabra** de media.
- Lista de normas UNE (códigos): **~1,9 tokens por palabra**.
- La ruta de títulos añade hasta 96 tokens.

Medida real: con 300 palabras, 7 de 389 chunks superaban 512 tokens. Se bajó a 250 → 417 chunks, **0 por encima**, máximo 483, p95 410, mediana 194.

**La garantía no es el número de palabras.** Es una **red de seguridad** al indexar: se cuenta cada chunk con el tokenizer del propio modelo y, si alguno no cabe, `store.py` **para con error** en lugar de truncarlo en silencio.

### 3.6 Normalización

Los vectores se guardan **normalizados** (longitud 1, `normalize_embeddings=True`). Eso simplifica la similitud (siguiente apartado).

---

## 4. Similitud del coseno (pieza 4)

### 4.1 La fórmula

```
               a · b
cos(a, b) = ───────────        (1 = misma dirección, 0 = sin relación)
             ‖a‖ · ‖b‖
```

Mide el **ángulo** entre los vectores, no su longitud. Interesa la dirección (el significado), no la «magnitud».

**Si los vectores están normalizados (‖a‖ = ‖b‖ = 1), el coseno ES el producto escalar.** Por eso la búsqueda entera cabe en una línea de NumPy.

### 4.2 Una base vectorial no hace magia (ejercicio hecho)

```python
scores = self._matrix @ qv          # matriz 417 × 768 por vector 768 → 417 similitudes
best = np.argsort(-scores)[:k]      # índices de las k mayores
```

`search_numpy` y Chroma dieron **el mismo orden** con diferencia de puntuación 0,000000. Una búsqueda vectorial es un producto escalar y una ordenación.

### 4.3 Coseno, distancia y L2

- Chroma devuelve **distancias**, no similitudes: con espacio coseno, `distancia = 1 − similitud`.
- Para vectores normalizados, la distancia euclídea (L2) y el coseno **ordenan igual**: ‖a − b‖² = 2 − 2·cos(a, b). Pero las puntuaciones no son las mismas, y Chroma usa **L2 por defecto**. Hay que configurarlo explícitamente (y LangChain crea colecciones en L2: trampa vista en la 2B).

### 4.4 Búsqueda exacta frente a aproximada

- **Exacta** (*brute force*): comparar con todos. Con 417 chunks son microsegundos.
- **Aproximada (ANN)**: con millones de vectores, compararlos todos es caro. Chroma usa **HNSW** (*Hierarchical Navigable Small World*): un grafo de vecinos en capas que se recorre «saltando» hacia la zona correcta. Es muy rápido pero **no garantiza** el resultado exacto. En la Fase 2B se vio un caso real de esto.

---

## 5. Almacén vectorial: Chroma embebido (pieza 3)

### 5.1 Qué es

Chroma en modo embebido (`PersistentClient`) es una librería, no un servidor: guarda en una carpeta (`chroma/`) una base **SQLite** (ids, textos, metadatos) y un índice **HNSW** (los vectores). Para unos miles de chunks no hace falta más. En la Fase 3 se migra a Postgres + pgvector.

### 5.2 Las trampas que evita `store.py`

| Trampa | Qué pasaría | Cómo se evita |
| --- | --- | --- |
| Función de embedding por defecto | Chroma usaría su modelo pequeño **en inglés**, sin avisar | `embedding_function=None`: los vectores los calculamos nosotros |
| Distancia por defecto L2 | Puntuaciones que no son coseno | `configuration={"hnsw": {"space": "cosine"}}` |
| Indexar dos veces | Duplicados | **Idempotente**: si la colección existe, se borra y se recrea |
| Buscar con otro modelo | Vectores de espacios distintos: resultados basura **sin error** | El nombre del modelo se guarda en la colección y `Retriever` lo comprueba |
| Metadatos `None` | Chroma solo admite str/int/float/bool | `chunk_metadata()` convierte (página `None` → −1) |
| Chunk más largo que la ventana | Truncado silencioso | `check_window()` para con error |

**Idempotencia:** ejecutar una operación una o varias veces da el mismo resultado. Clave en cualquier proceso de datos (volverá en la Fase 8 con Airflow).

### 5.3 Metadatos para citar

Cada chunk se guarda con `doc`, `unit` («IT 1.1.4.1.2»), `title`, `path`, `page_start`, `piece`, `has_table`, `refs`… Sin ellos **no se puede citar**. Error típico: perder el número de artículo por el camino y tener una respuesta sin fuente verificable.

Una colección por modelo (`rite_e5-base`): permite comparar modelos sin pisar índices.

---

## 6. Recuperación (pieza 4)

### 6.1 Top-k

Se devuelven los **k** chunks más parecidos (k = 5). Elegir k es un compromiso:

- k pequeño → puede faltar el chunk correcto (baja el *recall*).
- k grande → más ruido para el LLM, más tokens, más VRAM (con 4 GB, importa).

### 6.2 La búsqueda semántica no entiende códigos → búsqueda por id

En la semilla del golden set, la pregunta que citaba un número de IT (q04) **falló**: para el embedding, «IT 1.2.4.7.4» no significa nada. Arreglo barato:

```python
CITED_IT_RE  = re.compile(r"\bIT\s+(\d+(?:\.\d+)+)")
CITED_ART_RE = re.compile(r"\bart[íi]culo\s+(\d+)\b", re.IGNORECASE)

def search_with_lookup(self, question, k=5):
    exact = self.lookup_units(cited_units(question))   # por metadato, no por similitud
    seen = {h.id for h in exact}
    semantic = [h for h in self.search(question, k) if h.id not in seen]
    return (exact + semantic)[:max(k, len(exact))]
```

Si la pregunta nombra una unidad, ese chunk se trae **por metadato** y va primero; después, la búsqueda semántica. Es una búsqueda híbrida en miniatura (la completa llega en la Fase 5).

### 6.3 La similitud NO detecta que no hay respuesta

La pregunta sin respuesta de la semilla (q05, sección de cable: es del REBT, no del RITE) puntuó 0,825, **igual que las buenas**. La búsqueda siempre devuelve *algo*: los k más parecidos, aunque ninguno trate del tema. Por eso decidir «no consta» es trabajo del **LLM** (regla 3 del prompt), no de un umbral de similitud. Confirmado en la Fase 2 con 42 preguntas.

---

## 7. Generación (pieza 5) · ADR-007

### 7.1 El prompt

Dos mensajes: **system** (las reglas) y **user** (los fragmentos numerados + la pregunta).

```
SYSTEM: Eres un asistente técnico que responde preguntas sobre el RITE.
  1. Responde ÚNICAMENTE con la información de los FRAGMENTOS.
  2. Cita cada afirmación con el número de su fragmento: [2], [1][3].
  3. Si los fragmentos no contienen la respuesta: "No consta en el RITE." y nada más.
  4. Concisa pero completa: condiciones, excepciones, limitaciones…
  5. Copia valores numéricos y unidades tal como aparecen.
  6. No repitas las cabeceras de los fragmentos.

USER:  FRAGMENTOS
       [1] IT 1.1.4.1.2. Temperatura operativa y humedad relativa (pág. 29)
       …texto…
       [2] …
       PREGUNTA
       ¿Qué temperatura operativa se exige en invierno?
```

### 7.2 La cita la construye el CÓDIGO, no el LLM

**Idea clave del proyecto.** El modelo solo escribe etiquetas `[n]`. El código las traduce a citas reales desde los metadatos:

```
Modelo:  "Entre 21 y 23 °C [1]."
Código:  [1] → RITE, IT 1.1.4.1.2. Temperatura operativa y humedad relativa (pág. 29)
```

Ventajas:

- El modelo **no puede inventar** un número de artículo: solo elegir entre los que le dimos.
- Una etiqueta que no existe (`[7]` con 5 fragmentos) se detecta automáticamente (`invalid_labels`): es una alarma.
- Una respuesta sin ninguna cita (y que no es «no consta») también se señala.

Esto es **grounding** (anclaje): cada afirmación queda atada a una fuente comprobable.

### 7.3 «No consta en el RITE.»

Una frase **exacta** para cuando no hay respuesta, para que el código pueda detectarla (`is_no_consta`). Además se detectan las respuestas **mixtas**: responden algo y añaden «No consta» (`mentions_no_consta`). Cuál de los dos casos es importa para evaluar (Fase 2).

### 7.4 Temperatura 0

La **temperatura** controla el azar al elegir cada token. Con 0, el modelo elige siempre el más probable: **misma pregunta → misma respuesta**. Imprescindible para evaluar y para comparar versiones (aunque no garantiza un determinismo perfecto entre versiones del servidor).

### 7.5 Ventana de contexto del LLM y truncado silencioso

Ollama da al modelo una ventana de **4096 tokens** por defecto (`num_ctx`). Si el prompt la llena, Ollama **recorta el principio sin avisar** (¡ahí van las reglas del system!). El código comprueba los tokens del prompt que devuelve la API y **para con error** si se acerca al límite.

> Patrón que se repite en todo el proyecto: **los fallos peligrosos son los silenciosos** (truncado del embedding, modelo por defecto de Chroma, prefijos ausentes, recorte del prompt). La respuesta es siempre la misma: medir y parar con error.

### 7.6 Modelo instruct frente a razonador

| Modelo en Ollama | Qué es | Resultado |
| --- | --- | --- |
| `qwen3:4b` | Variante *Thinking*: siempre razona antes (`<think>…</think>`), no se puede desactivar | Descartado |
| `qwen3:1.7b` | Híbrido, razona por defecto | No más rápido en total (sus tokens de razonamiento) y **no cita** |
| **`qwen3:4b-instruct`** | Sin razonamiento | **Elegido**: fiel, a veces incompleto. 12-21 s por respuesta |

Un modelo razonador gasta tokens «pensando»: en hardware modesto, eso es tiempo. Para extraer y citar de un contexto dado, un instruct basta.

### 7.7 Endpoint compatible con OpenAI

Ollama expone `http://localhost:11434/v1` con la misma API que OpenAI. Se usa el cliente oficial `openai`:

```python
OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")   # la clave no se usa
```

El mismo código funcionaría contra Azure OpenAI cambiando la URL y la clave. **Desacoplar del proveedor** sin necesidad de un framework.

---

## 8. La interfaz `answer(question) -> Answer`

Todo el RAG se expone con una sola función:

```python
class RAG:
    def answer(self, question: str) -> Answer:
        hits = self.retriever.search_with_lookup(question, self.k)
        return generate(question, hits, self.client, self.llm)
```

`Answer` lleva: texto, citas usadas, **ids recuperados**, etiquetas inválidas, `no_consta`, `mixed_no_consta`, tokens y tiempos.

**Por qué es tan importante:** es un **contrato**. La evaluación (Fase 2) llama a `answer()` sin saber qué hay detrás; el port a LangChain (Fase 2B) ofrece la misma interfaz; la API de la Fase 4 la envolverá. Guardar los `retrieved_ids` permite evaluar la recuperación **y** la generación por separado.

---

## 9. Errores típicos (avisados y vividos)

| Error | Síntoma | Defensa en el proyecto |
| --- | --- | --- |
| Chunk más largo que la ventana del embedding | Recuperación mala sin error | `check_window()` con el tokenizer real |
| Perder el número de artículo en los metadatos | No se puede citar | Metadatos `unit`, `title`, `page_start` |
| Olvidar los prefijos e5 | Peor recuperación sin error | `ModelSpec` centraliza prefijos |
| Indexar el índice del PDF | Títulos que ganan a los contenidos | Fail fast en `TEXTO CONSOLIDADO` |
| Buscar con un modelo distinto del que indexó | Resultados basura | Nombre del modelo guardado y comprobado |
| Demasiados chunks en el prompt (4 GB) | Lento o truncado | k = 5 y error si se llena `NUM_CTX` |
| Confiar en la similitud para «no hay respuesta» | Respuestas inventadas | Regla 3 del prompt + evaluación |
| Preguntas con códigos | La semántica no las encuentra | Búsqueda por id |

---

## 10. Cómo sabría que funciona

No basta con «la respuesta parece buena». Se hizo así:

1. **5-6 preguntas cuya respuesta conozco** (semilla del golden set, `eval/golden_seed.jsonl`).
2. Revisar **qué chunks se recuperaron**, no solo la respuesta. Resultado de la semilla: hit@1 2/4, hit@5 3/4, MRR 0,56.
3. Comprobar el caso negativo (pregunta sin respuesta → «no consta»).
4. Pruebas automáticas de cada pieza (extracción, chunker, store, retrieve, generate).

Esto es el embrión de la Fase 2.

---

## 11. Cuándo NO

- **Cuándo no hace falta RAG:** si el corpus cabe entero en el prompt (unas pocas páginas) y el modelo tiene ventana para ello; o si la pregunta es de conocimiento general.
- **Cuándo no hace falta una base vectorial:** con unos cientos de chunks, una matriz de NumPy en memoria basta (lo demostró `search_numpy`). La base aporta persistencia, metadatos y filtros, y escala.
- **Cuándo no trocear por estructura:** documentos sin estructura (correos, transcripciones); ahí, recursivo con solapamiento.
- **Cuándo no usar un modelo razonador:** extracción con cita de un contexto dado, en hardware modesto.
- **Cuándo no búsqueda semántica sola:** códigos, referencias, números de artículo → léxica o por id.

---

## 12. Glosario rápido

| Término | Significado |
| --- | --- |
| Chunk | Trozo de documento que se indexa, recupera y cita |
| Embedding | Vector que representa el significado de un texto |
| Token | Unidad en que el modelo trocea el texto (≈ trozo de palabra) |
| Ventana (*context window*) | Máximo de tokens que admite un modelo |
| Top-k | Los k resultados más parecidos |
| HNSW | Índice aproximado en grafo para buscar vecinos rápido |
| Grounding | Anclar cada afirmación a una fuente concreta |
| Idempotente | Repetirlo da el mismo resultado |
| Fail fast | Parar con error en cuanto algo no cuadra |
| Instruct / Thinking | Modelo que responde directo / que razona antes |

---

## 13. Preguntas de repaso

1. ¿Por qué se separa la extracción del chunking en dos módulos?
2. ¿Qué es `bold_ratio` y por qué una proporción y no un sí/no?
3. ¿Por qué hay que quitar el índice del PDF antes de indexar?
4. Explica la diferencia entre `text` y `embed_text` y a qué va cada uno.
5. ¿Por qué el límite de 250 palabras no es la garantía de que el chunk cabe en el modelo?
6. ¿Qué pasa si se usa e5 sin los prefijos? ¿Da error?
7. Demuestra por qué, con vectores normalizados, el coseno es el producto escalar.
8. Nombra tres valores por defecto de Chroma que habrían estropeado el sistema sin dar error.
9. ¿Por qué la búsqueda semántica falla con «¿Qué dice la IT 1.2.4.7.4?» y cómo se arregló?
10. ¿Por qué no se puede usar un umbral de similitud para decidir «no consta»?
11. ¿Qué gana el sistema porque la cita la construye el código y no el LLM?
12. ¿Por qué temperatura 0?
13. ¿Qué es la interfaz `answer()` y qué fases dependen de ella?

<details>
<summary>Respuestas breves</summary>

1. Para cambiar las reglas de troceado sin releer el PDF y poder inspeccionar cada etapa.
2. La proporción de caracteres en negrita de una línea; los encabezados de artículo son parcialmente negrita (número sí, título no).
3. Sus líneas son títulos que se parecen mucho a las preguntas y ganarían a los chunks con contenido.
4. `embed_text` = ruta + cuerpo, para el embedding (da contexto); `text` = cuerpo, para el prompt (ahorra tokens).
5. Porque el límite real son tokens, y los tokens por palabra varían (1,41 de media, ~1,9 con códigos). La garantía es `check_window()` con el tokenizer.
6. No da error: recupera peor. Medido: 40/42 listas cambian, hit@5 0,89 → 0,83.
7. cos = a·b / (‖a‖‖b‖) y ‖a‖ = ‖b‖ = 1.
8. Función de embedding propia (inglés), distancia L2, y no comprobar el modelo con que se indexó (también: metadatos None).
9. El embedding no entiende códigos; se extrae la unidad con regex y se busca por metadato antes que por similitud.
10. Porque las preguntas sin respuesta puntúan igual que las buenas (0,825 en q05): la búsqueda siempre devuelve lo «menos lejano».
11. El modelo no puede inventar artículos; las etiquetas inválidas y la falta de citas se detectan automáticamente.
12. Para que la misma pregunta dé la misma respuesta y se pueda evaluar y comparar.
13. El contrato `answer(question) -> Answer` (texto, citas, ids recuperados); lo usan la evaluación (F2), el port a LangChain (F2B), la demo y la API (F4).

</details>
