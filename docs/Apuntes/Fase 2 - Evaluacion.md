# Fase 2 · Evaluación

> Apuntes de estudio del proyecto *RAG sobre el RITE*. Fase terminada (10/10 tareas, 8 h).
> Commit: `e409e93`. Decisión: ADR-008.
> Material relacionado: guion «Fase 2 del RAG: cómo se evalúa un asistente (guion para vídeo)» (claude.ai/artifact/Qysci9cA5FBr1bNEYmxwRR) y dashboard «RAG del RITE · Evaluación (Fase 2)» (claude.ai/artifact/MfTssnECKD3MFHLd9H8vjd).

---

## 0. Por qué la evaluación va en la Fase 2 y no al final

Sin una forma de medir, cualquier cambio posterior (otro prompt, otro chunking, re-ranking, grafo) es **opinión**. Con un conjunto de evaluación fijo, cada cambio se convierte en una comparación con números: *¿mejora, empeora o es ruido?*

```
   Sin evaluación:   cambio ──► "parece que va mejor" ──► ???
   Con evaluación:   cambio ──► run_eval ──► 0,76 → 0,79 ¿por qué preguntas? ──► decisión
```

Lo que aporta esta fase no es el concepto de evaluar (ya se hacía en producción: casos validados, pruebas de no regresión, vigilar la categoría «otros»), sino el **vocabulario estándar** y llevarlo a un RAG.

| Lo que ya se hacía | Nombre estándar |
| --- | --- |
| Probar el prompt nuevo contra casos ya validados | *Regression suite* |
| Casos con la respuesta correcta conocida | *Golden set* / *ground truth* |
| Vigilar el peso de la categoría «otros» | Detección de deriva (*drift*), abstención |
| Paso de verificación tras la generación | *Guardrail* / comprobación de fidelidad |
| Cuadros de mando para ver dónde falla | Análisis de errores por tipo (*error analysis*) |

---

## 1. Dos preguntas distintas: recuperación y generación

Un RAG puede fallar en dos sitios, y **hay que medirlos por separado**:

```
  pregunta ──► [ RECUPERACIÓN ] ──► chunks ──► [ GENERACIÓN ] ──► respuesta
                     ▲                                ▲
          ¿llegó el artículo correcto?     ¿la respuesta dice lo que dice
                                            ese artículo, y lo dice entero?
```

Si se mide solo la respuesta final, no se sabe **qué arreglar**: ¿mejor búsqueda o mejor prompt/modelo? Por eso `Answer` guarda los `retrieved_ids` (Fase 1).

**Diagnóstico de cada fallo** (`score_generation`):

- **`fallo_recuperacion`**: los **datos** necesarios no llegaron al modelo. No es culpa del LLM.
- **`fallo_generacion`**: los datos llegaron y el modelo respondió mal.

Matiz importante descubierto al revisar a mano: el diagnóstico tiene que mirar si llegaron los **datos**, no solo la **unidad**. Una unidad larga (la IT 3.3 tiene 6 trozos) puede llegar sin el trozo que contiene la tabla. Por eso se comprueba `context_coverage`: si los `must_contain` están en el texto recuperado.

---

## 2. El golden set

**Golden set** = conjunto de preguntas con su respuesta correcta conocida. Es el instrumento de medida: si está mal hecho, todas las medidas están mal.

### 2.1 Diseño (`eval/golden_set.jsonl`)

```json
{"id": "q01", "type": "valor_en_lista", "split": "dev",
 "question": "¿Qué calidad de aire interior se exige en una oficina?",
 "expected": ["RITE:IT-1.1.4.2.2"],
 "expected_answer": "Como mínimo IDA 2 (aire de buena calidad).",
 "must_contain": ["IDA 2"]}
```

| Campo | Para qué |
| --- | --- |
| `expected` | Unidades que contienen la respuesta (evalúa la **recuperación**) |
| `must_contain` | Datos que la respuesta **tiene** que incluir; admite alternativas `[["calidad media", "buena calidad"]]` |
| `must_not_contain` | Datos que **no** pueden aparecer (p. ej. una cifra que el modelo tiende a inventar) |
| `type` | Tipo de pregunta (14 tipos): permite el desglose de errores |
| `split` | `dev` (para trabajar) o `holdout` (reservada) |

**42 preguntas, 14 tipos, 6 sin respuesta, 8 en holdout.**

### 2.2 Decisiones de diseño y su porqué

**Por unidad, no por chunk.** `expected` dice `RITE:IT-3.8` y acierta cualquier trozo `RITE:IT-3.8#2`. Si mañana se cambia el tamaño de los chunks, el golden set **sigue valiendo**.

```python
def unit_of(chunk_id): return chunk_id.split("#")[0]   # "RITE:IT-3.8#2" → "RITE:IT-3.8"
```

**Preguntas sin respuesta (6).** De temas **cercanos** (REBT, CTE, certificación energética) para **tentar** al modelo a inventar. Son el equivalente de la categoría «otros»: miden si el sistema sabe decir «no lo sé».

**Holdout (8).** Preguntas que **no se miran** mientras se ajusta el sistema. Si se itera el prompt mirando las 42, se acaba sobreajustando (*overfitting*) al examen: el sistema mejora en esas preguntas y no en las reales. El holdout es el examen sorpresa que dice si la mejora generaliza.

**Datos obligatorios con alternativas.** El propio RITE se contradice: el Apéndice 1 define IDA 2 como «aire de calidad media» y la IT 1.1.4.2.2 la llama «aire de buena calidad». Se aceptan las dos (q02).

### 2.3 El golden set también tiene errores

Revisar a mano los fallos destapó **3 errores del solucionario** (q02, q18, q23). Lección: el instrumento de medida también se valida. Cuando el sistema «falla», a veces el que falla es el examen.

---

## 3. Métricas de recuperación

Todas son **funciones puras** en `metrics.py`: reciben listas de ids y devuelven números, sin cargar modelos. Se prueban en milisegundos.

### 3.1 hit@k (*hit rate*)

> ¿Hay **al menos una** unidad correcta entre los k primeros? 1 o 0. Se promedia sobre las preguntas.

### 3.2 recall@k

> ¿Qué **fracción** de las unidades correctas aparece entre los k primeros?

Solo se diferencia de hit@k cuando hay **varias** correctas. Ejemplo q06 (temperatura en invierno): respuesta en la IT 1.1.4.1.2 **y** en la IT 3.8. Si llega solo una: hit@5 = 1, recall@5 = 0,5.

### 3.3 MRR (*Mean Reciprocal Rank*)

> 1 / posición del primer acierto (0 si no hay). La media sobre preguntas es la MRR.

Premia que el correcto salga **arriba**, no solo que salga.

### 3.4 Ejemplo resuelto

Tres preguntas, k = 5. ✔ = chunk de una unidad esperada.

| Pregunta | Esperadas | Recuperados (pos. 1→5) | hit@1 | hit@5 | recall@5 | RR |
| --- | --- | --- | --- | --- | --- | --- |
| A | {X} | ✔ · · · · | 1 | 1 | 1 | 1/1 = 1 |
| B | {Y} | · · ✔ · · | 0 | 1 | 1 | 1/3 ≈ 0,33 |
| C | {Z, W} | · Z · · · (W no llega) | 0 | 1 | 0,5 | 1/2 = 0,5 |
| **Media** | | | **0,33** | **1** | **0,83** | **MRR 0,61** |

### 3.5 Hit@k frente a precisión

En RAG interesa sobre todo que el correcto **llegue** (recall / hit), porque el LLM puede ignorar el ruido. Pero el ruido no es gratis: más chunks = más tokens y más ocasiones de confundir al modelo. Por eso la posición (MRR) también importa, y por eso el re-ranking (Fase 5) intentará poner el correcto arriba para poder pasar **menos** chunks.

---

## 4. Métricas de generación

### 4.1 Corrección por código (la nota oficial)

Sin LLM: **determinista y gratis**.

- **`correct`** (con respuesta): no dice «No consta», contiene **todos** los `must_contain` y **ninguno** de los `must_not_contain`.
- **`correct`** (sin respuesta): dice «No consta».
- **`complete`**: correcta **y** cita **todas** las unidades esperadas (*citation recall* = 1).

Normalización antes de comparar, para no contar como fallo lo que es el mismo dato: minúsculas, espacios, `º` → `°`, y `12.5` → `12,5` (el RITE escribe decimales con coma).

**¿Por qué por código y no con un LLM?** Porque se repite exactamente igual cada vez, no cuesta nada y no tiene sesgos. Lo que el código **no** puede juzgar es la fidelidad completa: para eso, el juez.

### 4.2 Fidelidad frente a corrección

Son ejes **distintos**:

|  | **Fiel** (todo sale de los fragmentos) | **Infiel** (afirma algo que no está) |
| --- | --- | --- |
| **Correcta** | Lo que queremos | Acierta «de memoria»: peligroso, no es verificable |
| **Incorrecta / incompleta** | Le faltó algo, pero no inventó | Lo peor |

- *Faithfulness* (fidelidad): ¿lo que dice está en el contexto que recibió?
- *Answer correctness*: ¿coincide con la respuesta correcta?
- *Completeness*: ¿dice **todo** lo necesario? El qwen3:4b-instruct es **fiel pero a veces incompleto** (q06 se deja la IT 3.8).

### 4.3 Las cuatro casillas de «no consta»

Como un detector de humo, o una matriz de confusión:

|  | **Dijo «No consta»** | **Respondió** |
| --- | --- | --- |
| **No había respuesta** | `no_consta_correcto` ✔ | `inventa` ✘✘ **grave** |
| **Sí había respuesta** | `no_consta_indebido` ✘ leve | `responde_cuando_consta` (falta ver si bien) |

Inventar es mucho peor que callar: en normativa, una respuesta inventada puede llevar a una instalación ilegal.

### 4.4 Respuestas mixtas

Respuestas que **responden y además** añaden «No consta en el RITE.» al final. Ni son abstención ni respuesta limpia: se cuentan aparte (`mixed_no_consta`). Hubo 5. Causa probable: la regla 3 del prompt está redactada como «todo o nada».

---

## 5. LLM como juez (*LLM-as-a-judge*)

### 5.1 Qué es y para qué

Usar un LLM para juzgar las respuestas de otro (o del mismo). Aquí, **solo para la fidelidad**: «¿todas las afirmaciones están respaldadas por los fragmentos?».

### 5.2 Diseño pensado para un juez pequeño (`judge.py`)

- **Una pregunta cerrada** por respuesta («fiel» / «no_fiel»), no una llamada por afirmación.
- Recibe **los mismos fragmentos** que vio el generador, con la misma numeración.
- Salida en **JSON** y temperatura 0, para leerla con código y repetirla.
- Pide copiar **la afirmación no respaldada**: así se puede revisar al juez.
- Las respuestas que son solo «No consta» no se juzgan: no afirman nada.
- Reglas explícitas: incompleta pero sin inventar = **fiel**; aplicar un fragmento a un caso del que no habla = **no fiel**.

### 5.3 Calibrar al juez: acuerdo y kappa de Cohen

Un juez se equivoca. Antes de usar su nota hay que **compararlo con el criterio de una persona** en una muestra (`eval/calibrate.py`).

**Acuerdo simple:** proporción de casos en que coinciden. Problema: si casi todas las respuestas son fieles, un juez que diga siempre «fiel» tiene un acuerdo altísimo sin servir para nada.

**Kappa de Cohen** corrige el acuerdo que se daría **por azar**:

```
         p_o − p_e          p_o = acuerdo observado
  κ  =  ───────────          p_e = acuerdo esperado por azar
          1 − p_e
```

Interpretación orientativa: < 0,2 pobre · 0,4-0,6 moderado · 0,6-0,8 sustancial · > 0,8 casi perfecto.

**Cálculo con los datos reales** (30 respuestas):

|  | Juez: no fiel | Juez: fiel | Total |
| --- | --- | --- | --- |
| **Referencia: no fiel** | 3 | **2** (se le escapan) | 5 |
| **Referencia: fiel** | 0 | 25 | 25 |
| **Total** | 3 | 27 | 30 |

- p_o = (3 + 25) / 30 = 0,933
- p_e = (5/30 · 3/30) + (25/30 · 27/30) = 0,017 + 0,750 = 0,767
- κ = (0,933 − 0,767) / (1 − 0,767) = 0,167 / 0,233 ≈ **0,71**

Un 0,71 parece bueno («sustancial»)… **pero dejó pasar 2 de las 5 infieles**, entre ellas q30: *«Sí, puedes instalar una caldera de carbón en una casa nueva»*. Es decir, su **sensibilidad** para lo que importa es 3/5 = 60 %.

> **Lección:** una métrica global buena puede esconder un fallo justo en los casos críticos. Mirar siempre la matriz, no solo el número.

### 5.4 Decisión: el juez es una alarma, no una nota (ADR-008)

- La nota oficial es la del **código**.
- El juez se usa para **señalar** respuestas sospechosas que revisar.
- Detecta afirmaciones fuera de tema; se le escapan las **conclusiones sacadas de la ausencia de una norma** («no lo prohíbe, luego se puede») y las generalizaciones.
- Sesgo adicional: juzga respuestas de **su propio modelo** (*self-preference*).
- Salvedad honesta: las etiquetas de referencia las puso Claude, no un experto, porque los veredictos del juez se vieron antes de etiquetar (riesgo de sesgo de anclaje). `labels.csv` (las del usuario) sigue vacío.
- Condición para revisar la decisión: un juez con κ ≥ 0,6 **y ninguna infiel escapada**, sobre etiquetas humanas.

---

## 6. Regression suite y reproducibilidad

**Regression suite:** correr la misma evaluación cada vez que cambia el prompt, el chunking o el modelo, y comparar con la anterior.

En el proyecto:

- `eval/run_eval.py --pipeline pure` con dos etapas, `retrieval` y `generation`, y opciones `--ids` (solo algunas preguntas) y `--no-lookup` (sin búsqueda por id).
- Resultados **fechados y con su commit** en `eval/results/`: se sabe qué código produjo qué número.
- **`--rescore`**: vuelve a **corregir** respuestas ya guardadas sin volver a **generarlas**. Sirve cuando cambia el corrector o el golden set (no el sistema). Separa «cambió la medida» de «cambió el sistema».
- Temperatura 0 en generador y juez.

### Cuidado con muestras pequeñas

Con 42 preguntas, **una sola pregunta mueve ~2,4 puntos** (1/42). Con 36 con respuesta, ~2,8. Una diferencia de 0,03 puede ser **una** pregunta. Siempre mirar **cuáles** cambian, no solo la media. (En la Fase 2B esto fue decisivo.)

---

## 7. La baseline v0 (Python puro)

| Métrica | Valor |
| --- | --- |
| hit@1 | 0,58 |
| hit@5 | 0,86 |
| recall@5 | 0,85 |
| MRR | 0,70 |
| Correctas (código) | 0,76 |
| Completas | 0,74 |
| Fieles | 0,90 según el juez · 0,83 según las etiquetas de referencia |
| Invenciones en las 6 sin respuesta | **0 / 6** |

Sin búsqueda por id, hit@5 baja a 0,83 (solo cae q04): la regla se justifica con un número.

---

## 8. Lo que encontró la evaluación

1. **Brecha de vocabulario.** 3 de los 5 fallos de recuperación son **prohibiciones** (q28 terraza, q29 trastero, q30 carbón). El usuario pregunta «¿puedo poner la caldera en la terraza?» y el RITE habla de «salas de máquinas» y «generadores de calor». Los embeddings no salvan una distancia tan grande. Las prohibiciones son el peor tipo: 1 de 4.
2. **hit@10 = hit@5.** Subir k **no** arregla nada: el chunk correcto no está ni en el puesto 10. El problema es de representación, no de cantidad.
3. **Cuando la recuperación falla, el modelo inventa «Sí, puede»** (q28-q30). Sin el artículo que prohíbe, deduce permiso de la ausencia de prohibición. Es el error más peligroso y el que el juez no detecta.
4. **La similitud no separa las preguntas sin respuesta**: la máxima de las sin respuesta (0,847) supera la mínima de las que sí tienen (0,788). Confirma la Fase 1: no hay umbral posible.
5. **5 respuestas mixtas** (responden y añaden «No consta»).
6. Fallos diagnosticados: **7 de recuperación y 3 de generación**.
7. **Revisar a mano los fallos** destapó 3 errores del corrector (respuestas mixtas, diagnóstico por unidad en vez de por datos) y 3 del solucionario.

### Mejoras apuntadas para la Fase 5 (a medir contra esta baseline)

- Reescribir la pregunta al vocabulario del RITE (*query rewriting*) → ataca la brecha de vocabulario.
- Re-ranking.
- Ajustar la regla 3 del prompt: «si no hay NADA, solo "No consta"; si hay una parte, responde esa parte con citas y di qué no aparece».
- Búsqueda exacta en lugar de HNSW (ver Fase 2B).

---

## 9. Cómo sabría que la evaluación funciona

- **Mutación del sistema:** quitar la búsqueda por id → hit@5 debe bajar (bajó de 0,86 a 0,83, solo q04). Si una métrica no se mueve cuando rompes algo que debería afectarla, la métrica no mide eso.
- **Revisión manual de todos los fallos**: cada fallo se mira, no solo se cuenta.
- **Calibrar el juez** antes de creerlo.
- Pruebas unitarias de las métricas (`tests/test_metrics.py`).

---

## 10. Cuándo NO

- **Cuándo no usar un LLM como juez para la nota:** cuando lo que se juzga es comprobable por código (datos, cifras, formato) o cuando el juez es el mismo modelo pequeño que genera.
- **Cuándo no basta un golden set pequeño:** para diferencias finas (±0,02). Sirve para detectar regresiones gordas y para el análisis de errores.
- **Cuándo no mirar solo la media:** siempre que haya pocas preguntas o casos críticos (las invenciones valen más que un acierto).
- **Cuándo no iterar mirando el holdout:** nunca, o deja de ser holdout.

---

## 11. Glosario rápido

| Término | Significado |
| --- | --- |
| Golden set | Preguntas con respuesta correcta conocida |
| hit@k | ¿Algún correcto entre los k primeros? |
| recall@k | Fracción de los correctos entre los k primeros |
| MRR | Media de 1/posición del primer acierto |
| Faithfulness | La respuesta solo dice lo que está en el contexto |
| Answer correctness | La respuesta coincide con la correcta |
| Abstención | Decir «no consta» |
| LLM-as-a-judge | Un LLM evalúa respuestas |
| Kappa de Cohen | Acuerdo entre dos evaluadores corregido por azar |
| Regression suite | Batería que se repite en cada cambio |
| Holdout | Preguntas reservadas para comprobar que la mejora generaliza |
| Brecha de vocabulario | El usuario y el documento usan palabras distintas para lo mismo |

---

## 12. Preguntas de repaso

1. ¿Por qué hay que medir la recuperación y la generación por separado?
2. ¿Por qué el golden set referencia unidades y no chunks?
3. ¿Para qué sirven las preguntas sin respuesta y por qué de temas cercanos?
4. ¿Qué es el holdout y qué riesgo evita?
5. Calcula hit@5, recall@5 y RR para una pregunta con dos unidades esperadas cuando solo aparece una, en la posición 4.
6. ¿Por qué la nota oficial la da el código y no el juez?
7. Una respuesta correcta puede ser infiel. Pon un ejemplo y explica por qué es peligrosa.
8. El juez tiene κ = 0,71. ¿Por qué aun así no se usa como nota?
9. ¿Qué indica que hit@10 sea igual a hit@5?
10. ¿Qué hace `--rescore` y por qué es útil?
11. ¿Por qué una diferencia de 0,03 entre dos versiones puede no significar nada?

<details>
<summary>Respuestas breves</summary>

1. Para saber qué arreglar: si los datos no llegan, no es culpa del modelo.
2. Para que siga valiendo si cambia el tamaño de los chunks.
3. Miden si el sistema se abstiene; de temas cercanos para tentarle a inventar.
4. Preguntas que no se miran al ajustar; evita sobreajustar al examen.
5. hit@5 = 1, recall@5 = 0,5, RR = 1/4 = 0,25.
6. Es determinista, gratis y sin sesgos; el juez pequeño se equivoca en los casos críticos.
7. El modelo acierta con su conocimiento propio aunque el fragmento no lo diga: la cita no respalda la afirmación y no es verificable.
8. Porque dejó pasar 2 de 5 respuestas infieles, entre ellas la más peligrosa.
9. Que el problema no es cuántos chunks se pasan, sino que el correcto no se parece a la pregunta (representación / vocabulario).
10. Recorrige respuestas guardadas sin regenerarlas: separa cambios del corrector de cambios del sistema.
11. Con 42 preguntas, una sola mueve unos 2,4 puntos.

</details>
