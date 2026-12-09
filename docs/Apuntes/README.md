# Apuntes del proyecto RAG sobre el RITE

Apuntes de estudio, un documento por fase, con los conceptos teóricos, las decisiones tomadas y los datos reales del proyecto. Pensados para repasar, para preparar entrevistas y como base del curso sobre RAG (y de los vídeos de NotebookLM).

## Índice

| Fase | Documento | Estado | Conceptos principales |
| --- | --- | --- | --- |
| 0 | [Repositorio y esqueleto](Fase%200%20-%20Repositorio%20y%20esqueleto.md) | ✅ | secretos y `.gitignore`, entornos, `pyproject.toml`, src layout, lockfile, ADR, GPU y cuantización |
| 1 | [RAG mínimo en Python puro](Fase%201%20-%20RAG%20minimo%20en%20Python%20puro.md) | ✅ | extracción de PDF, chunking, embeddings, coseno, Chroma, top-k, búsqueda por id, prompt con citas, «no consta» |
| 2 | [Evaluación](Fase%202%20-%20Evaluacion.md) | ✅ | golden set, hit@k, recall@k, MRR, corrección por código, fidelidad, LLM como juez, kappa de Cohen, regression suite |
| 2B | [Port a LangChain](Fase%202B%20-%20Port%20a%20LangChain.md) | ✅ | Runnable, LCEL, Document, Retriever, valores por defecto, dependencias, no determinismo de HNSW |
| 3 | Docker | ⬜ se añadirá al terminar la fase | |
| 4 | API e interfaz | ⬜ | |
| 5 | Búsqueda híbrida y re-ranking | ⬜ | |
| 6 | Grafo de conocimiento | ⬜ | |
| 7 | Function calling y agentes | ⬜ | |
| 8 | Airflow (opcional) | ⬜ | |

## Cómo está organizado cada documento

1. Idea central de la fase, con un dibujo.
2. Conceptos teóricos, en el orden en que aparecen en el código.
3. Las decisiones del proyecto (ADR) y sus números reales.
4. Errores típicos.
5. «Cómo sabría que funciona» y «Cuándo NO».
6. Glosario y preguntas de repaso con respuestas (desplegables).

## Material relacionado

- Vídeo **«1 Anatomia de un RAG.mp4»** (en esta carpeta).
- `Apuntes la complejidad oculta del RAG.md` (raíz del repositorio): los 25 conceptos del «iceberg» del RAG.
- `docs/decisions.es.md`: registro de decisiones completo (ADR-001 a ADR-009).
- Vídeo sobre HNSW: https://www.youtube.com/watch?v=1nXHi0dIvUU
