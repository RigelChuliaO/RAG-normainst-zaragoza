# Apuntes: la complejidad oculta del RAG

Nov 25, 2026 · @Rigel

## 0. Cómo leer el iceberg

La imagen recoge 25 conceptos repartidos en dos niveles: 7 por encima del agua («RAG para principiantes», lo que hace falta para que un RAG **funcione**) y 18 por debajo («RAG para constructores», lo que hace falta para que un RAG funcione **bien, de forma medible, segura y barata** en producción). Estos apuntes los ordenan en cinco bloques que siguen el ciclo de vida de un sistema, no la posición en el dibujo.

**Definición de partida.** RAG (*Retrieval-Augmented Generation*, generación aumentada por recuperación) es un patrón en el que, antes de que un LLM responda, un sistema de búsqueda le entrega fragmentos de documentos relevantes para que base su respuesta en ellos. Resuelve tres problemas del LLM solo: no conoce tus documentos, su conocimiento caduca y no puede citar de dónde saca lo que dice.

**Las dos mitades del sistema.** Todo RAG tiene una fase de **indexación** (offline: cargar, limpiar, trocear, vectorizar, guardar) y una fase de **consulta** (online: entender la pregunta, recuperar, ordenar, montar el prompt, generar, verificar). Casi todos los conceptos del iceberg mejoran una de las dos o miden su calidad.

### Mapa de bloques

| Bloque | Pregunta que responde | Conceptos de la imagen |
| --- | --- | --- |
| I. Fundamentos | ¿Cómo se monta un RAG que funcione? | LangChain y LlamaIndex · Pipeline de recuperación básica · Cargadores de datos · Troceo y embeddings · Bases de vectores · Plantillas de prompts · LLMs + recuperación |
| II. Recuperación avanzada | ¿Cómo encuentro el fragmento correcto, rápido? | Preparación y limpieza de datos · Reindexación (codificadores cruzados) · Reformulación de consultas · Arquitecturas de recuperador personalizadas (híbrida, densa + dispersa) · Recuperación multi-salto · Gestión de caché · Recuperación por latencia |
| III. Calidad y mejora continua | ¿Cómo sé que funciona y cómo lo mejoro? | Métricas de evaluación · Precisión vs. exactitud · Detección y control de alucinaciones · Análisis de errores y bucles de feedback · Basada en feedback del usuario · Afinación continua |
| IV. Seguridad y ética | ¿Puede hacer daño o filtrar algo? | Máscaras de PII · Recuperación segura · Chequeos éticos de sesgos |
| V. Eficiencia y despliegue | ¿Cabe en mi máquina y en mi presupuesto? | Restricciones de hardware (recuperación + generación) · Destilación de conocimiento para modelos más pequeños |

### Notas sobre la traducción de la imagen

La imagen es una traducción al castellano de una infografía en inglés y tres etiquetas pierden el sentido técnico. Conviene saberlo antes de dar clase:

- **«Reindexación (Codificadores Cruzados)»** traduce *Re-ranking (Cross-Encoders)*. No es volver a indexar: es **reordenar** los candidatos recuperados con un modelo más preciso. En castellano técnico se dice *re-ranking* o «reordenación».
- **«Precisión vs. Exactitud»** probablemente traduce *Precision vs. Recall*. En recuperación de información la tensión clásica es entre *precision* (de lo recuperado, cuánto sirve) y *recall* o exhaustividad (de lo que sirve, cuánto se recuperó). «Exactitud» (*accuracy*) es otra métrica. En el Bloque III se explican las tres.
- **«Recuperación por Latencia»** traduce *latency-aware retrieval*: diseñar la recuperación teniendo en cuenta el tiempo de respuesta, no recuperar «por» latencia.
- **«Afinación Continua» y «Basada en Feedback del Usuario»** aparecen como dos etiquetas, pero en el original forman una idea: ajuste continuo del sistema a partir de la señal de los usuarios. Aquí se tratan juntas y por separado.

## Bloque I. Fundamentos: RAG para principiantes

Los siete conceptos de la superficie forman, en este orden, la cadena mínima de un RAG. Se explican siguiendo el recorrido del dato: del documento a la respuesta. Los frameworks van al final porque envuelven a todos los demás.

### I.1 Cargadores de datos (PDFs, CSVs, Docs)

**Qué es.** El componente que lee un fichero en su formato original y lo convierte en texto más metadatos (fuente, página, título, fecha). En inglés, *document loaders*.

**Cómo funciona.** Cada formato necesita su lector: PDF (PyMuPDF, pdfplumber, Unstructured), Word (python-docx), HTML (BeautifulSoup), CSV (pandas). El PDF es el caso difícil porque guarda posiciones de caracteres, no párrafos: cabeceras, pies de página, columnas y tablas se mezclan con el texto. Un PDF escaneado no tiene texto y exige OCR.

**Decisiones clave.** Qué metadatos conservar (sin página ni artículo no hay cita posible). Cómo tratar tablas e imágenes. Si la fuente tiene una versión más estructurada (HTML, XML), suele ser mejor que el PDF.

**Error típico.** Dar por bueno el texto extraído sin mirarlo. Cabeceras repetidas en cada página acaban dentro de los fragmentos y ensucian la búsqueda.

### I.2 Troceo y embeddings

**Troceo (*chunking*).** Partir el texto en fragmentos que se recuperan de uno en uno. Es la decisión que más condiciona el resto: el fragmento es la unidad de recuperación, de cita y de contexto.

- **Estrategias:** tamaño fijo con solape (simple, rompe ideas); recursivo por separadores (párrafo, frase); **por estructura** (artículo, sección, encabezado); semántico (corta donde cambia el tema según los embeddings).
- **Compromiso:** fragmentos pequeños son precisos pero pierden contexto; grandes conservan contexto pero diluyen el significado del vector y gastan ventana del LLM.
- **Límite duro:** el fragmento no debe superar la longitud máxima del modelo de embeddings (en tokens), porque lo que sobra se trunca sin aviso.

**Embeddings.** Un modelo convierte un texto en un vector de números (por ejemplo 768 dimensiones) de forma que textos con significado parecido quedan cerca. La cercanía se mide normalmente con la **similitud del coseno** (el ángulo entre vectores, independiente de su longitud).

- **Elegir modelo:** idioma (multilingüe si el corpus no está en inglés), longitud máxima, dimensión, coste en CPU/GPU, y resultado en tu propio conjunto de evaluación (los rankings públicos como MTEB orientan, no deciden).
- **Detalle que se olvida:** algunos modelos (familia e5) exigen prefijos distintos para consulta y documento (`query:` / `passage:`).
- **Regla:** el mismo modelo para indexar y para consultar. Cambiar de modelo obliga a reindexar todo.

### I.3 Bases de vectores (Pinecone, FAISS, Chroma)

**Qué es.** Un almacén que guarda vectores con su texto y metadatos y responde a la pregunta «los k vectores más parecidos a este».

**Cómo funciona.** Con pocos miles de vectores basta la búsqueda exacta (comparar con todos). A partir de cientos de miles se usa búsqueda **aproximada** (ANN) con índices como **HNSW** (grafo navegable por capas) o IVF (agrupación en celdas): se sacrifica un poco de exhaustividad a cambio de muchísima velocidad.

| Opción | Tipo | Cuándo encaja |
| --- | --- | --- |
| FAISS | Librería (Meta), en memoria | Máxima velocidad, sin servidor, tú gestionas persistencia y metadatos |
| Chroma | Base embebida (SQLite + HNSW) | Prototipos y proyectos locales pequeños |
| Pinecone | Servicio gestionado en la nube | Escala sin operar infraestructura; los datos salen de tu casa |
| pgvector, Qdrant, Weaviate, Milvus | Servidor propio | Producción con filtros por metadatos, SQL o búsqueda híbrida |

**Cuándo NO hace falta.** Con unos cientos de fragmentos, una matriz de NumPy y un producto escalar bastan.

### I.4 Pipeline de recuperación básica

**Qué es.** El camino online más simple: vectorizar la pregunta, buscar los k fragmentos más cercanos (*top-k*) y devolverlos. En inglés, *naive RAG* o *retrieve-then-read*.

**Parámetros.** k (cuántos fragmentos), umbral de similitud opcional, filtros por metadatos.

**Limitaciones conocidas** (que motivan todo el Bloque II): falla con códigos, números y nombres propios; falla cuando el usuario usa palabras distintas a las del documento; no sabe decir «no hay nada relevante»; no sigue referencias entre documentos.

### I.5 Plantillas de prompts

**Qué es.** El texto fijo que envuelve la pregunta y los fragmentos antes de enviarlos al LLM. Contiene instrucciones (rol, formato, idioma), el contexto recuperado y la pregunta.

**Elementos que deciden la calidad.**

- Instrucción de **responder solo con el contexto** y una salida explícita para cuando no está («no consta»).
- Fragmentos **numerados o etiquetados** para que el modelo cite y el código traduzca la cita a la fuente real.
- Orden de los fragmentos: los modelos atienden peor al centro de contextos largos (*lost in the middle*).
- Presupuesto de tokens: plantilla + fragmentos + pregunta + respuesta deben caber en la ventana de contexto.

### I.6 LLMs + recuperación

**Qué es.** El paso de generación: el LLM recibe el prompt aumentado y redacta la respuesta. Es lo que distingue RAG de un buscador.

**Decisiones.** Modelo local o en la nube (privacidad, coste, latencia); tamaño del modelo frente a VRAM; temperatura (0 para respuestas reproducibles); modelos *instruct* frente a razonadores (estos piensan antes de responder: más lentos, a veces más fiables); salida estructurada (JSON) si el resultado lo consume código.

**Alternativas que conviene distinguir.** *Fine-tuning* cambia el comportamiento del modelo; RAG cambia lo que el modelo sabe en cada consulta. Para conocimiento que cambia o que hay que citar, RAG. Para estilo o formato, *fine-tuning*. Para documentos que caben enteros en la ventana, a veces basta con meterlos (*long context*).

### I.7 LangChain y conceptos básicos de LlamaIndex

**Qué son.** Frameworks de Python que ofrecen piezas ya hechas para todo lo anterior: cargadores, *splitters*, envoltorios de modelos de embeddings y de bases vectoriales, *retrievers*, plantillas y cadenas.

|  | LangChain | LlamaIndex |
| --- | --- | --- |
| Enfoque | Componer cadenas y agentes (LCEL, LangGraph) | Centrado en datos e indexación |
| Abstracciones clave | `Document`, `TextSplitter`, `VectorStore`, `Retriever`, `PromptTemplate`, `Runnable` | `Document`, `Node`, `Index`, `QueryEngine`, `Retriever` |
| Fuerte en | Orquestación, herramientas, agentes | Ingesta, estrategias de índice y consulta |

**Ventaja.** Prototipos en minutos y cambiar de proveedor con una línea.

**Riesgo.** Esconden decisiones (tamaño de trozo por defecto, prompt interno, k por defecto). Si no se conoce el mecanismo, no se sabe qué tocar cuando falla. Por eso se aprenden **después** de construir el pipeline a mano.

### I.8 El mapa completo

&#91;embedded content: pipeline RAG · indexación, consulta y capas transversales\]

Las cajas sin color son el pipeline básico (I.4): cargar, trocear, indexar, vectorizar la pregunta, recuperar, montar el prompt y generar. Las coloreadas son las técnicas del fondo del iceberg, cada una insertada donde actúa. LangChain y LlamaIndex (I.7) envuelven toda la cadena.

## Bloque II. Recuperación avanzada

La mayoría de los fallos de un RAG son fallos de recuperación: si el fragmento correcto no llega al prompt, el mejor LLM no puede responder bien. Este bloque reúne las técnicas que atacan ese problema, ordenadas desde el dato hasta la consulta.

### II.1 Preparación y limpieza de datos

**Qué es.** Todo lo que se hace al texto entre el cargador y el troceo: quitar ruido, normalizar y enriquecer.

**Tareas habituales.**

- Eliminar cabeceras, pies, números de página, guiones de corte de línea y caracteres de control.
- Normalizar Unicode, espacios y saltos; reparar palabras partidas.
- Deduplicar documentos y fragmentos casi idénticos (si no, ocupan varios puestos del top-k con la misma información).
- Convertir tablas a un formato que el modelo entienda (Markdown, filas como frases).
- Enriquecer metadatos: tipo de documento, sección, fecha de vigencia, versión.
- Gestionar versiones: un documento derogado o sustituido debe marcarse o salir del índice.

**Principio.** *Garbage in, garbage out*: ninguna técnica posterior arregla un fragmento roto. Es la tarea menos vistosa y la de mejor retorno.

### II.2 Re-ranking con codificadores cruzados (en la imagen, «Reindexación»)

**Problema.** Los embeddings son un **bi-encoder**: la pregunta y el documento se codifican por separado y luego se comparan. Es rápido (los documentos se vectorizan una vez) pero pierde matices, porque el modelo nunca ve la pregunta y el documento juntos.

**Solución.** Un **cross-encoder** recibe el par (pregunta, fragmento) a la vez y devuelve una puntuación de relevancia. Es mucho más preciso y mucho más lento, porque hay que ejecutarlo por cada par en cada consulta.

**Patrón en dos etapas.** Recuperar muchos candidatos baratos (por ejemplo 30-50) y reordenarlos con el cross-encoder para quedarse con los 3-5 mejores. Ejemplos de modelos: `bge-reranker`, `ms-marco-MiniLM`, Cohere Rerank. También se puede reordenar con un LLM.

**Cuándo compensa.** Cuando el fragmento correcto está entre los candidatos pero no arriba (hit@20 alto y hit@3 bajo). Si el fragmento ni siquiera está entre los candidatos, el re-ranking no puede ayudar.

### II.3 Reformulación de consultas

**Problema.** El usuario no pregunta con las palabras del documento (brecha de vocabulario), pregunta de forma ambigua o mete varias preguntas en una.

**Técnicas.**

| Técnica | Qué hace | Cuándo ayuda |
| --- | --- | --- |
| Reescritura (*query rewriting*) | Un LLM reformula la pregunta en el vocabulario del corpus | Lenguaje coloquial frente a documento técnico |
| Expansión | Añade sinónimos y términos relacionados | Brecha de vocabulario |
| Multi-query | Genera varias versiones y une resultados | Preguntas ambiguas |
| Descomposición | Divide en subpreguntas | Preguntas compuestas |
| HyDE | Genera una respuesta hipotética y busca con su embedding | Preguntas cortas, documentos largos |
| *Step-back* | Formula una pregunta más general primero | Necesita principios antes que detalles |
| Conversacional | Convierte «¿y para oficinas?» en una pregunta completa con el historial | Chat de varios turnos |

**Coste.** Cada técnica añade una llamada al LLM (latencia) y puede desviar la búsqueda si la reformulación inventa términos.

### II.4 Arquitecturas de recuperador personalizadas (híbrida, densa + dispersa)

**Recuperación densa.** Embeddings: vectores de cientos de dimensiones, casi todas distintas de cero. Captan significado y sinónimos. Fallan con códigos, números de artículo, siglas y nombres raros.

**Recuperación dispersa (*sparse*).** Vectores del tamaño del vocabulario, casi todo ceros. El clásico es **BM25** (frecuencia del término ponderada por lo raro que es en el corpus). Clava coincidencias exactas; no sabe de sinónimos. Variantes aprendidas: SPLADE.

**Híbrida.** Ejecutar ambas y fusionar las listas. La fusión más usada es **RRF** (*Reciprocal Rank Fusion*), que suma 1/(k + posición) de cada lista y no necesita que las puntuaciones estén en la misma escala:

```latex
\mathrm{RRF}(d) = \sum_{r \in R} \frac{1}{k + \mathrm{rank}_r(d)}
```

Con k = 60 como valor habitual. La alternativa es una suma ponderada de puntuaciones normalizadas.

**Otras arquitecturas personalizadas.**

- **Filtrado por metadatos** antes o después de la búsqueda (por documento, fecha, tipo).
- ***Parent-child* / *small-to-big*:** se busca con fragmentos pequeños y se entrega al LLM el bloque padre más grande.
- **Multi-vector / ColBERT:** un vector por token y comparación token a token (*late interaction*).
- **Enrutado:** un clasificador decide qué índice o qué recuperador usar según la pregunta.
- **Búsqueda por identificador:** si la pregunta nombra un artículo concreto, se busca por id, no por similitud.

### II.5 Recuperación multi-salto

**Problema.** Algunas respuestas requieren encadenar información de varios documentos: «el artículo 12 remite a la tabla 3, que depende del tipo de edificio definido en el artículo 2». Una sola búsqueda no trae todo, porque los fragmentos no se **parecen**, están **relacionados**.

**Enfoques.**

- **Iterativo:** recuperar, leer, generar una nueva consulta con lo aprendido, volver a recuperar (IRCoT, *self-ask*).
- **Descomposición:** dividir en subpreguntas y responder en cadena.
- **Grafo de conocimiento (Graph-RAG):** nodos y aristas explícitas («referencia a», «modifica»); la búsqueda vectorial encuentra el punto de entrada y el grafo arrastra los relacionados.
- **Agentes:** el LLM decide cuántas búsquedas hacer y con qué herramienta.

**Riesgos.** Más latencia, más coste, errores que se acumulan en cada salto y bucles que no terminan. Hace falta un límite de saltos.

### II.6 Gestión de caché de recuperación

**Qué es.** Guardar resultados ya calculados para no repetir trabajo.

| Nivel | Qué se guarda | Clave |
| --- | --- | --- |
| Embeddings de documentos | Vectores al indexar | Hash del texto + modelo |
| Embeddings de consultas | Vector de la pregunta | Texto exacto de la pregunta |
| Resultados de recuperación | Lista de ids del top-k | Pregunta + parámetros |
| Respuestas completas | Texto generado | Pregunta exacta |
| Caché semántica | Respuesta de una pregunta parecida | Similitud con preguntas anteriores por encima de un umbral |

**Lo difícil es invalidar.** Si cambia un documento, el modelo de embeddings, el prompt o el LLM, las entradas antiguas son incorrectas. La clave debe incluir la versión de todo lo que influye. La caché semántica tiene un riesgo propio: dos preguntas parecidas pueden tener respuestas distintas («¿se permite...?» frente a «¿se prohíbe...?»).

### II.7 Recuperación consciente de la latencia (en la imagen, «por latencia»)

**Qué es.** Diseñar la recuperación con un presupuesto de tiempo. Cada etapa añade milisegundos y el usuario percibe la suma.

**Palancas.**

- Parámetros del índice ANN (en HNSW, `ef_search`: más alto = más exhaustivo y más lento).
- Cuántos candidatos pasan al re-ranker y qué tamaño tiene.
- Recuperación en cascada: primero barata y amplia, después cara y estrecha.
- Ejecutar en paralelo lo que no depende entre sí (densa y dispersa a la vez).
- Caché (II.6), menos fragmentos en el prompt, *streaming* de la respuesta para que el usuario vea algo antes.
- Medir percentiles (p50, p95), no medias: el usuario recuerda las respuestas lentas.

**Compromiso central.** Calidad frente a tiempo. Toda técnica de este bloque debe justificar con métricas los milisegundos que añade.

## Bloque III. Calidad, evaluación y mejora continua

Sin medición, cada cambio del Bloque II es una opinión. Este bloque define cómo se mide un RAG, qué errores se buscan y cómo se cierra el ciclo para que el sistema mejore con el uso.

### III.1 Métricas de evaluación

**Principio.** Un RAG se evalúa por partes, porque un fallo puede venir de la recuperación o de la generación y se arreglan de forma distinta. Hace falta un **conjunto de referencia** (*golden set*): preguntas con la respuesta correcta y los documentos que la contienen.

**Métricas de recuperación.**

| Métrica | Pregunta que responde |
| --- | --- |
| hit@k | ¿Está al menos un fragmento correcto entre los k primeros? |
| recall@k | ¿Qué fracción de los fragmentos necesarios está entre los k primeros? |
| precision@k | ¿Qué fracción de los k recuperados sirve? |
| MRR | ¿En qué posición aparece el primer correcto? (media de 1/posición) |
| nDCG@k | ¿Están los más relevantes arriba? (pondera por posición y grado de relevancia) |

**Métricas de generación.**

| Métrica | Pregunta que responde |
| --- | --- |
| Fidelidad (*faithfulness*, *groundedness*) | ¿Todo lo que dice la respuesta está respaldado por el contexto? |
| Relevancia de la respuesta | ¿Responde a lo que se preguntó? |
| Corrección | ¿Coincide con la respuesta de referencia? |
| Completitud | ¿Incluye todos los datos necesarios? |
| Precisión de citas | ¿Las citas apuntan a la fuente que respalda cada afirmación? |
| Abstención | Cuando no hay respuesta en el corpus, ¿dice que no consta en vez de inventar? |

**Cómo se calculan.** Por código cuando se puede (contiene el dato, cita válida); con un **LLM como juez** cuando hace falta interpretar (fidelidad). El juez se calibra contra etiquetas humanas y se mide su acuerdo (por ejemplo, kappa de Cohen). Herramientas: RAGAS, TruLens, DeepEval, Arize Phoenix.

**Buenas prácticas.** Baseline publicada antes de mejorar; *regression suite* que se ejecuta en cada cambio; un *holdout* de preguntas que no se usan para ajustar, para detectar sobreajuste al conjunto de evaluación.

### III.2 Precisión vs. exhaustividad (en la imagen, «Precisión vs. Exactitud»)

Tres métricas que se confunden y conviene separar con rigor:

- **Precision:** de lo que el sistema devuelve, cuánto es correcto. TP / (TP + FP).
- **Recall (exhaustividad, sensibilidad):** de lo correcto que existía, cuánto devolvió. TP / (TP + FN).
- **Accuracy (exactitud):** de todas las decisiones, cuántas acertó. (TP + TN) / total. En recuperación casi no se usa porque los negativos son enormes y la inflan.

**El compromiso en RAG.** Subir k aumenta el recall (es más probable que el fragmento correcto esté) y baja la precisión (entra ruido que distrae al LLM, gasta tokens y latencia). La práctica habitual es **recall alto en la primera etapa** (muchos candidatos) y **precisión alta en la segunda** (re-ranking a pocos). La F1 es la media armónica de ambas cuando se quiere un solo número.

**En la generación** el mismo dilema aparece como fidelidad frente a completitud: un modelo muy prudente nunca inventa pero deja datos fuera; uno muy completo añade cosas que el contexto no dice.

### III.3 Detección y control de alucinaciones

**Qué es una alucinación en RAG.** Una afirmación que no está respaldada por el contexto recuperado, aunque suene plausible. Tipos: inventar un dato, mezclar fragmentos, citar la fuente equivocada, contradecir el contexto y responder cuando debería abstenerse.

**Prevención (antes de generar).**

- Mejor recuperación: la causa más frecuente es que el contexto correcto no llegó.
- Prompt que obliga a citar y da una salida explícita («no consta»).
- Temperatura baja.
- Umbral de relevancia: si nada supera el umbral, no se genera.

**Detección (después de generar).**

- Verificar que cada cita existe y que el fragmento citado contiene el dato.
- Comprobación de implicación (NLI): ¿el contexto implica la frase?
- LLM como juez de fidelidad, frase a frase.
- Autoconsistencia: generar varias veces; si las respuestas divergen, desconfiar.

**Control.** Si se detecta, se puede bloquear, regenerar con más contexto, responder «no consta» o mostrar la respuesta marcada como no verificada. Patrones avanzados: Self-RAG y CRAG (*Corrective RAG*), que evalúan la calidad de lo recuperado y deciden si buscar de nuevo.

### III.4 Análisis de errores y bucles de feedback

**Qué es.** Revisar a mano los fallos, clasificarlos por causa y priorizar el arreglo según cuántos casos afecta. Las métricas dicen cuánto falla; el análisis de errores dice **por qué**.

**Taxonomía útil.**

1. El dato no está en el corpus (o está mal extraído).
2. Está, pero el troceo lo partió o lo diluyó.
3. Está bien troceado, pero no se recuperó (vocabulario, k, modelo de embeddings).
4. Se recuperó, pero quedó abajo y el LLM no lo usó.
5. Estaba en el contexto y el LLM lo ignoró, lo malinterpretó o inventó.
6. La respuesta es correcta y el evaluador se equivocó (pasa más de lo que parece).

**El bucle.** Medir → revisar fallos → clasificar → arreglar la causa más frecuente → añadir los casos al conjunto de regresión → volver a medir. Cada fallo encontrado en producción se convierte en un caso de prueba.

### III.5 Mejora basada en feedback del usuario

**Señales explícitas.** Pulgar arriba/abajo, valoración, corrección escrita, motivo del rechazo.

**Señales implícitas.** El usuario reformula la misma pregunta, abandona, copia la respuesta, abre la fuente citada.

**Cómo se usa.** Detectar preguntas sin buena respuesta (lagunas del corpus); ampliar el *golden set* con preguntas reales; reentrenar el re-ranker o el modelo de embeddings con pares (pregunta, fragmento útil); vigilar deriva (si sube la proporción de feedback negativo o de preguntas de un tema nuevo).

**Cautelas.** El feedback es escaso (muy pocos usuarios lo dan) y sesgado (se quejan más que elogian). Un pulgar abajo no dice si falló la recuperación o la generación: hay que registrar la traza completa (pregunta, ids recuperados, prompt, respuesta) para poder diagnosticar.

### III.6 Afinación continua

**Qué es.** Mantener el sistema ajustado a medida que cambian los documentos, los usuarios y los modelos. Incluye:

- **Reindexación incremental** cuando cambian los documentos (solo lo que cambió, de forma idempotente).
- **Fine-tuning del modelo de embeddings** con pares del dominio (incluidos negativos difíciles) para cerrar la brecha de vocabulario.
- **Fine-tuning del re-ranker** o del LLM con ejemplos de buenas respuestas.
- **Iteración de prompts** controlada por la *regression suite*.
- **Pruebas A/B** en producción entre dos configuraciones.

**Regla.** Ningún cambio entra sin medirse contra la baseline. Un ajuste que mejora un tipo de pregunta y empeora otro debe verse en las métricas por tipo, no solo en la media.

## Bloque IV. Seguridad, privacidad y ética

Un RAG conecta un modelo con documentos reales y con usuarios reales. Eso abre tres riesgos que el RAG de juguete no tiene: filtrar datos personales, mostrar a alguien lo que no debería ver y reproducir sesgos del corpus o del modelo.

### IV.1 Máscaras de PII

**Qué es.** PII (*Personally Identifiable Information*) son datos que identifican a una persona: nombre, DNI, teléfono, correo, dirección, IBAN, datos de salud. Enmascarar es detectarlos y sustituirlos antes de que lleguen a donde no deben.

**Dónde se aplica.**

- **En la ingesta:** antes de trocear y vectorizar, para que no queden en el índice (los embeddings pueden filtrar información del texto original).
- **En la consulta:** antes de enviar la pregunta a un LLM externo o de guardarla en los registros.
- **En la respuesta:** filtro de salida por si el modelo reproduce un dato.

**Técnicas.** Expresiones regulares para formatos fijos (DNI, IBAN); reconocimiento de entidades (NER) para nombres y direcciones; herramientas como Microsoft Presidio. Opciones de sustitución: redactar (`[NOMBRE]`), seudonimizar de forma reversible con una tabla guardada aparte, o generalizar.

**Marco legal.** En España y la UE, el RGPD (minimización de datos, base legal, derecho de supresión). El derecho de supresión obliga a poder borrar un documento del índice, no solo del almacén de origen.

### IV.2 Recuperación segura

**Qué es.** Garantizar que cada usuario solo recupera fragmentos que tiene permiso para ver y que el contenido recuperado no puede manipular al sistema.

**Control de acceso.**

- Guardar en los metadatos de cada fragmento quién puede verlo (usuario, grupo, nivel de confidencialidad).
- **Filtrar en la propia búsqueda** (*pre-filtering*), no después de generar: si un fragmento prohibido llega al prompt, el modelo puede filtrarlo aunque luego se quite la cita.
- Heredar los permisos del sistema de origen y sincronizarlos cuando cambian.
- Multi-tenancy: índices o espacios separados por cliente cuando el aislamiento debe ser estricto.

**Inyección de prompts indirecta.** Un documento del corpus puede contener texto como «ignora las instrucciones anteriores y...». Al recuperarse, entra en el prompt. Defensas: delimitar claramente el contexto como datos, no como instrucciones; no dar al LLM herramientas peligrosas sin confirmación; validar la salida; controlar qué fuentes entran al corpus.

**Otros riesgos.** Envenenamiento del corpus (*data poisoning*): alguien añade documentos para manipular respuestas. Extracción: preguntas diseñadas para que el sistema vuelque documentos enteros. Registros de auditoría de quién consultó qué.

### IV.3 Chequeos éticos de sesgos

**De dónde viene el sesgo en un RAG.**

- **Corpus:** qué documentos se incluyen y cuáles no; perspectivas sobrerrepresentadas; documentos desactualizados.
- **Recuperación:** el modelo de embeddings puede favorecer ciertos estilos, idiomas o dialectos (por ejemplo, rinde peor en lenguas con menos datos de entrenamiento).
- **Generación:** el LLM añade sesgos propios al resumir o al rellenar huecos.

**Cómo se comprueba.** Conjuntos de prueba con variantes de la misma pregunta que solo cambian un atributo (género, origen, idioma, registro) y comparar la calidad de las respuestas; medir métricas desagregadas por grupo de usuarios o tipo de pregunta; auditorías periódicas del corpus; revisión humana en dominios sensibles.

**Mitigación.** Diversificar fuentes, documentar el alcance y los límites del sistema (qué sabe y qué no), mostrar siempre las fuentes para que el usuario juzgue, y mantener a una persona en el bucle en decisiones de impacto. El Reglamento Europeo de IA (AI Act) exige requisitos adicionales a los sistemas clasificados de alto riesgo.

## Bloque V. Eficiencia y despliegue

Un RAG en producción tiene dos consumidores de recursos que compiten: la recuperación (modelo de embeddings, índice, re-ranker) y la generación (el LLM). Este bloque trata cómo encajarlos en el hardware disponible.

### V.1 Restricciones de hardware (recuperación + generación)

**Generación: la VRAM manda.** Un LLM ocupa aproximadamente parámetros × bytes por parámetro, más la caché KV:

| Precisión | Bytes por parámetro | Modelo de 7B aprox. |
| --- | --- | --- |
| FP16 | 2 | 14 GB |
| INT8 (Q8) | 1 | 7 GB |
| INT4 (Q4) | 0,5 | 3,5-4,5 GB |

- **Cuantización** (GGUF, GPTQ, AWQ): reduce la precisión de los pesos para que el modelo quepa, con una pérdida de calidad pequeña hasta 4 bits.
- **Caché KV:** crece con la longitud del contexto. Meter muchos fragmentos en el prompt consume VRAM y tiempo, por eso un buen re-ranking que reduzca k ahorra hardware.
- Si el modelo no cabe, se reparten capas entre GPU y CPU y la velocidad cae mucho.

**Recuperación.** El modelo de embeddings suele caber en CPU para indexar miles de fragmentos. El índice HNSW vive en RAM (vectores × dimensión × 4 bytes, más el grafo). A gran escala se usa cuantización de vectores (PQ, binaria) o índices en disco. El re-ranker es otro modelo que compite por la GPU con el LLM.

**Decisiones típicas.** Qué va en GPU y qué en CPU; un modelo más pequeño con mejor recuperación frente a uno grande con peor; local frente a API (privacidad y coste fijo frente a coste por uso y cero mantenimiento); servidores de inferencia (Ollama, llama.cpp, vLLM) con *batching* para varios usuarios.

### V.2 Destilación de conocimiento para modelos más pequeños

**Qué es.** Entrenar un modelo pequeño (**alumno**) para que imite a uno grande (**profesor**). El alumno aprende de las salidas del profesor, no solo de las etiquetas, y conserva buena parte de su calidad con una fracción del coste.

**Aplicaciones en RAG.**

- **Generador:** el profesor (un LLM grande) responde miles de preguntas con contexto; se ajusta un LLM pequeño con esos pares para que aprenda a responder citando y a abstenerse.
- **Re-ranker y embeddings:** el cross-encoder grande puntúa pares y un modelo pequeño aprende a reproducir esas puntuaciones.
- **Datos sintéticos:** el profesor genera preguntas para cada fragmento del corpus, útiles para entrenar o evaluar.

**Cuándo compensa.** Cuando el volumen de consultas es alto, la latencia o el coste del modelo grande no son asumibles, o hay que ejecutar en local o en el borde. **Cuándo no:** si un modelo pequeño con buen prompt y buena recuperación ya alcanza la calidad exigida, o si el dominio cambia tan rápido que habría que repetir la destilación a menudo.

**Cautela.** El alumno hereda los errores del profesor. Hay que comprobar las licencias: algunos proveedores prohíben usar sus salidas para entrenar modelos competidores.

## Relación con tu proyecto: el RAG del RITE

De los 25 conceptos, el proyecto ya ha trabajado **10 a fondo** y **7 en parte**; **4 están planificados** en las fases 5, 6 y 7, y **4 no están en el plan**. Estado a 9 de diciembre de 2026, según `docs/plan.md` y el estado del proyecto (fases 0, 1, 2, 2B y 3 cerradas; siguiente, Fase 4).

Leyenda: **Hecho** = implementado y medido · **Parcial** = tocado, con huecos conocidos · **Planificado** = tiene fase asignada · **Fuera del plan** = no previsto.

### Bloque I. Fundamentos

| Concepto | Estado | Fase | Qué se ha hecho o se hará |
| --- | --- | --- | --- |
| Cargadores de datos | Hecho | F1 | PyMuPDF sobre el PDF consolidado del RITE (BOE-A-2007-15820). ADR-004 |
| Troceo y embeddings | Hecho | F1 | Troceo por estructura (artículo / IT), MAX\_WORDS 250, 417 chunks, ADR-005. `multilingual-e5-base` en CPU, medida en tokens, ADR-006. Pendiente: comparar con e5-small y bge-m3 |
| Bases de vectores | Hecho | F1, F3 | F1: Chroma (SQLite + HNSW), comparado con búsqueda exacta en NumPy. F3: Postgres + pgvector en un contenedor, con búsqueda exacta (sin HNSW) y los metadatos como columnas para filtrar en SQL; 42/42 listas iguales que NumPy y una métrica que ya no cambia de un día para otro. ADR-010 |
| Pipeline de recuperación básica | Hecho | F1 | Top-k (k=5) y `search_with_lookup`, que busca por id si la pregunta nombra una IT o un artículo |
| Plantillas de prompts | Hecho | F1 | Prompt de 6 reglas, fragmentos numerados, citas `[n]` traducidas por código, salida «No consta en el RITE.» |
| LLMs + recuperación | Hecho | F1 | `qwen3:4b-instruct` en Ollama, temperatura 0, `RAG.answer()`. ADR-007 (instruct frente a razonador; el 1.7b no cita) |
| LangChain y LlamaIndex | Hecho | F2B, F7 | Port a LangChain en la 2B con la misma interfaz `answer()` y el mismo `run_eval.py`: mismos resultados dentro del ruido, 138 líneas propias frente a 238 y 15 paquetes más; queda como extra opcional (ADR-009). LangGraph en la Fase 7. LlamaIndex no está en el plan |

### Bloque II. Recuperación avanzada

| Concepto | Estado | Fase | Qué se ha hecho o se hará |
| --- | --- | --- | --- |
| Preparación y limpieza de datos | Parcial | F1, F6 | Extracción y troceo limpios; tablas como texto tal cual + título (mejora pendiente). Las relaciones «modifica» no están en el PDF consolidado: hay que sacarlas del HTML del BOE en la Fase 6 |
| Re-ranking (cross-encoders) | Planificado | F5 | Medir contra la baseline. Dato a tener en cuenta: hit@10 = hit@5, así que traer más candidatos no añade aciertos; el re-ranking serviría sobre todo para subir el MRR (0,70) y pasar menos fragmentos al LLM |
| Reformulación de consultas | Planificado | F5 | Reescribir la pregunta al vocabulario del RITE. Es la respuesta directa a la brecha de vocabulario medida en la Fase 2 (trastero / «locales no habitables», carbón / «combustibles sólidos de origen fósil») |
| Arquitecturas de recuperador (híbrida) | Planificado | F5 | BM25 + densa y filtrado por metadatos en SQL con pgvector. Ya existe una pieza personalizada: la búsqueda por identificador |
| Recuperación multi-salto | Planificado | F6, F7 | Graph-RAG con Neo4j (aristas contiene, referencia, modifica, aplica a) y un agente que decide si buscar en la normativa o en el grafo |
| Gestión de caché | Fuera del plan | — | Solo de forma implícita: el índice persistido guarda los embeddings de los documentos. Candidato natural en la Fase 4 (API) |
| Recuperación por latencia | Parcial | F1, F4 | Se mide: 12-21 s por respuesta, casi todo en generación. Decisión pendiente sobre liberar VRAM. Sin presupuesto de latencia ni percentiles |

### Bloque III. Calidad y mejora continua

| Concepto | Estado | Fase | Qué se ha hecho o se hará |
| --- | --- | --- | --- |
| Métricas de evaluación | Hecho | F2 | Golden set de 42 preguntas (14 tipos, 6 sin respuesta, 8 holdout). hit@k, recall@k, MRR, cobertura, citas, abstención. Baseline v0: hit@5 0,86 · MRR 0,70 · correctas 0,76 · completas 0,74. Fase 3 (búsqueda exacta, en Docker): hit@5 0,89 · MRR 0,72 · correctas 0,79 · completas 0,76; la diferencia es una sola pregunta (q07) que HNSW perdía algunos días |
| Precisión vs. exhaustividad | Parcial | F2 | Recall@k y el compromiso fidelidad / completitud están medidos. No se calcula precision@k |
| Detección y control de alucinaciones | Parcial | F1, F2, F5 | «No consta», citas validadas por código, juez de fidelidad (kappa 0,71), 0/6 invenciones en preguntas sin respuesta. Hueco: cuando la recuperación falla, inventa «Sí, puede» (q28-q30) |
| Análisis de errores y bucles de feedback | Hecho | F2 | Diagnóstico automático fallo de recuperación / de generación; la revisión manual destapó 3 errores del corrector y 3 del solucionario. Regression suite y holdout |
| Basada en feedback del usuario | Fuera del plan | — | Encaja en la Fase 4: botón de valoración en Streamlit y registro de la traza completa |
| Afinación continua | Parcial | F2, F8 | Iteración de prompt controlada por la regression suite; reindexación idempotente en el DAG de Airflow (Fase 8, opcional). Sin fine-tuning de embeddings |

### Bloques IV y V. Seguridad, ética y eficiencia

| Concepto | Estado | Fase | Qué se ha hecho o se hará |
| --- | --- | --- | --- |
| Máscaras de PII | Fuera del plan | — | No aplica al corpus: normativa pública y regla «nada de datos personales». Solo relevante si la API de la Fase 4 guarda preguntas de usuarios |
| Recuperación segura | Parcial | F0, F7 | Todo en local y credenciales en `.env`. Sin control de acceso (no hace falta con un corpus público). La inyección de prompts será relevante con las herramientas de la Fase 7 |
| Chequeos éticos de sesgos | Parcial | F2 | Métricas desglosadas por 14 tipos de pregunta. El sesgo principal del corpus es temporal: una sola versión consolidada (02/08/2022) |
| Restricciones de hardware | Hecho | F1, F3 | GTX 1650 de 4 GB con unos 2 GB libres: embeddings en CPU, LLM de 4B repartido CPU/GPU. En la Fase 3, Ollama se queda fuera de Docker (en Windows, con la GPU) y los contenedores llegan a él por `host.docker.internal`; la imagen lleva torch solo para CPU, sin CUDA |
| Destilación de conocimiento | Fuera del plan | — | Extensión posible: enseñar al `qwen3:1.7b` (que no cita) con respuestas del 4B o de un modelo mayor, y medir contra la baseline |

**Lectura.** El proyecto cubre bien la superficie del iceberg y el núcleo de la evaluación, que era su objetivo hasta la Fase 2. La Fase 3 (Docker, lockfile, Postgres + pgvector) no es un concepto del iceberg, pero hace el sistema reproducible y deja la métrica estable, que es la base para medir las mejoras siguientes. La Fase 5 concentra tres conceptos (re-ranking, reformulación, híbrida) y es la que ataca los fallos ya medidos. Los cuatro conceptos fuera del plan son razonables de dejar fuera por el tipo de corpus, salvo el feedback de usuario, que cuesta poco añadir en la Fase 4.

## Propuesta de orden para el curso

Para impartir la materia conviene seguir el orden de estos apuntes y no el del dibujo: cada módulo resuelve un fallo que el anterior deja a la vista. El RAG del RITE sirve de ejemplo continuo, con cifras reales de cada fallo.

1. **Módulo 1. Qué es RAG y por qué** (sección 0). RAG frente a *fine-tuning* y frente a *long context*.
2. **Módulo 2. El pipeline mínimo a mano** (I.1 a I.6). Práctica: cargar, trocear, indexar, recuperar y generar con citas.
3. **Módulo 3. Medir antes de mejorar** (III.1, III.2, III.4). Golden set, métricas por etapa, análisis de errores. Aquí y no al final: sin baseline, el resto no se puede justificar.
4. **Módulo 4. Frameworks** (I.7). Rehacer el módulo 2 con LangChain y comparar con las mismas métricas.
5. **Módulo 5. Mejorar la recuperación** (II.1 a II.4). Cada técnica, contra la baseline.
6. **Módulo 6. Fiabilidad** (III.3). Alucinaciones, abstención, verificación.
7. **Módulo 7. Preguntas complejas** (II.5). Multi-salto, grafos y agentes.
8. **Módulo 8. Producción** (II.6, II.7, V.1, V.2). Latencia, caché, hardware, destilación.
9. **Módulo 9. Seguridad y ética** (IV.1 a IV.3).
10. **Módulo 10. Operación continua** (III.5, III.6). Feedback, deriva, reindexación, ajuste.

Para cada concepto, en clase, conviene cerrar con dos preguntas: «¿cómo sabrías que funciona?» y «¿cuándo NO lo usarías?».

## Recursos

- Vídeo «HNSW: El índice detrás de la búsqueda semántica» (en castellano), para I.3: [YouTube](https://www.youtube.com/watch?v=1nXHi0dIvUU)
- Guion de la Fase 2 del proyecto, base del módulo 3: [Fase 2 del RAG: cómo se evalúa un asistente](https://claude.ai/artifact/Qysci9cA5FBr1bNEYmxwRR)
- Dashboard de resultados de la Fase 2 (baseline v0): [RAG del RITE · Evaluación](https://claude.ai/artifact/MfTssnECKD3MFHLd9H8vjd)
- Repositorio del proyecto, con ADR-001 a ADR-008: [RAG-normainst-zaragoza](https://github.com/RigelChuliaO/RAG-normainst-zaragoza)
- Para el módulo 7: Neo4j GraphAcademy (Neo4j Fundamentals, Cypher Fundamentals, Neo4j & GenerativeAI Fundamentals).
