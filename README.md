# Technical Regulations Assistant (RAG)

**English** · [Español](README.es.md)

Ask questions in natural language about Spanish technical installation regulations and get answers that **cite the exact article** they rely on, so every answer can be verified. Everything runs locally: documents never leave the machine.

The current corpus is the **RITE** (Regulation on Thermal Installations in Buildings, Royal Decree 1027/2007, `BOE-A-2007-15820`, consolidated text of 2 August 2022).

**A learning project.** I am building this RAG to learn its concepts end to end — chunking, embeddings, vector search, generation with citations and evaluation — first in plain Python, to see what each piece does, and then with LangChain, compared on the same metrics.

🎬 **Video walkthrough** (in Spanish; summaries generated with NotebookLM from the project documentation): [1 · Anatomía de un RAG](https://youtu.be/34I0Dvcxy8s) · [2 · Auditar un RAG paso a paso](https://youtu.be/9KM8fFUDQXw)

> **Status (December 2026):** Phases 0, 1 and 2 are finished: a minimal RAG in plain Python works end to end and has a measured baseline. Phase 2B (porting it to LangChain) is finished: same answers within noise, no gain in code size, 15 more packages. Phase 3 (Docker) is finished: `docker compose up` starts the whole system (Streamlit UI + Postgres with pgvector), with the same evaluation results and a metric that no longer changes from one day to the next. Phase 4 (API) is finished: the RAG is served by FastAPI with Pydantic schemas and automatic documentation, and the Streamlit interface is now a client of that API. Detailed task list: [`docs/plan.md`](docs/plan.md) · Decision log: [`docs/decisions.md`](docs/decisions.md).

```
> python -m rag_normainst.pipeline "¿Qué temperatura operativa se exige en invierno?"

21...23 ºC [1]

fuentes:
  [1] RITE, IT 1.1.4.1.2. Temperatura operativa y humedad relativa (pág. 29)
```

---

## Contents

1. [The story in 90 seconds](#the-story-in-90-seconds)
2. [Video overviews](#video-overviews)
3. [Architecture](#architecture)
4. [How the project was planned](#how-the-project-was-planned)
5. [How it was built, phase by phase](#how-it-was-built-phase-by-phase)
6. [Evaluation results](#evaluation-results)
7. [Key design decisions](#key-design-decisions)
8. [How to run](#how-to-run)
9. [Repository layout](#repository-layout)
10. [Data and copyright](#data-and-copyright)

---

## The story in 90 seconds

I built a local assistant that answers questions about the RITE and cites the article behind every answer. It is written in plain Python first (no framework) so that every step can be explained: structure-aware chunking of the BOE PDF, multilingual embeddings, a vector store, and a prompt in which the model can only cite numbered labels, which code then turns into real article references. It cannot invent an article number.

Before improving anything, I built the evaluation: a 42-question golden set graded by code, with retrieval and generation measured separately. The baseline answers 76 % of the questions correctly and never invents an answer when the regulation does not contain one.

The evaluation found the real weakness: **prohibitions**. Users say «coal boiler» or «storage room»; the regulation says «fossil solid fuels» and «non-habitable rooms». Semantic search misses the right article, and then the model answers «Yes, you can» from unrelated fragments. Retrieving more fragments does not help (hit@10 = hit@5). That failure is what the next phases (query rewriting, hybrid search, re-ranking) have to fix, and they will be measured against this baseline.

---

## Video overviews

Short video explanations of each phase, generated with **NotebookLM** from the project documents (briefing, plan, decision log and results).

| Phase | Video | What it covers |
| --- | --- | --- |
| Overview | _link pending_ | The problem, the plan and why the phases are in this order |
| Phase 1 · Minimal RAG | [1 · Anatomía de un RAG](https://youtu.be/34I0Dvcxy8s) (in Spanish) | Extraction, chunking, embeddings, vector store, prompt with citations |
| Phase 2 · Evaluation | [2 · Auditar un RAG paso a paso](https://youtu.be/9KM8fFUDQXw) (in Spanish) | Golden set, hit@k / recall@k / MRR, grading by code, LLM as a judge |

<!--
How to add a video:
- YouTube (recommended): upload it (it can be "unlisted") and use a clickable thumbnail:
  [![Phase 1 video](https://img.youtube.com/vi/VIDEO_ID/hqdefault.jpg)](https://www.youtube.com/watch?v=VIDEO_ID)
- MP4 on GitHub: edit README.md on github.com and drag the .mp4 file (max. 10 MB on the free plan)
  into the editor; GitHub inserts a user-attachments link that plays inline.
-->

Further watching: [HNSW: the index behind semantic search](https://www.youtube.com/watch?v=1nXHi0dIvUU) (in Spanish), the approximate nearest-neighbour index that Chroma uses.

---

## Architecture

```mermaid
flowchart LR
    subgraph Ingestion["Ingestion (run once)"]
        A[RITE PDF<br/>BOE, consolidated] --> B[extract.py<br/>lines + layout signals]
        B --> C[chunk.py<br/>one chunk per article / IT / definition]
        C --> D[embeddings.py<br/>multilingual-e5-base, CPU]
        D --> E[(Postgres + pgvector<br/>417 chunks, exact search)]
    end
    subgraph Query["Query"]
        Q[Question] --> R[retrieve.py<br/>lookup by id if an article is named,<br/>else top-5 by cosine similarity]
        E --> R
        R --> G[generate.py<br/>numbered fragments 1..k<br/>qwen3:4b-instruct via Ollama]
        G --> S[Answer + citations<br/>labels translated by code]
    end
    subgraph Eval["Evaluation"]
        GS[golden_set.jsonl<br/>42 questions] --> RE[run_eval.py]
        S --> RE
        RE --> M[metrics.py: retrieval + correctness<br/>judge.py: faithfulness alarm]
    end
```

Every pipeline sits behind the same interface, `answer(question) -> Answer` (text, citations, retrieved ids), so the evaluation script can compare the plain-Python and LangChain versions without knowing what is behind them.

**Containers (Phases 3-4).** Everything except the LLM runs in Docker. Ollama stays on the host to use the GPU; the containers reach it at `host.docker.internal`. The interface only talks to the API, over HTTP.

```mermaid
flowchart LR
    subgraph Host["Host (Windows)"]
        O[Ollama + GPU<br/>qwen3:4b-instruct]
        subgraph Compose["docker compose"]
            UI[ui · Streamlit<br/>localhost:8501<br/>light image]
            API[api · FastAPI + RAG<br/>localhost:8000/docs]
            APP[app · CLI, ingestion,<br/>evaluation]
            DB[(db · Postgres 18 + pgvector<br/>named volume pgdata)]
            PGA[pgadmin · optional<br/>localhost:5050]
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

## How the project was planned

The project started from a written briefing with one goal: **understand every piece well enough to defend it in a technical interview**. A finished project that cannot be explained is worth nothing here. That goal shaped the plan:

- **Concept before code.** Before each piece: what problem it solves, which options exist and their trade-offs, and when *not* to use it.
- **Every phase ends in something that works,** with a commit, an updated README and an entry in the decision log.
- **Evaluation comes second, not last.** Without a baseline, every later "improvement" is a matter of faith.
- **Plain Python before frameworks.** LangChain enters only after the mechanism is understood and measured.

| Phase | Content | Estimate | Status |
| --- | --- | --- | --- |
| 0 | Repository, package skeleton, decision log | 2 h | ✅ |
| 1 | Minimal RAG in plain Python | 14 h | ✅ |
| 2 | **Evaluation** and baseline v0 | 8 h | ✅ |
| 2B | Port to LangChain, same interface and evaluation | 6 h | ✅ |
| 3 | Docker: app container + Postgres/pgvector | 12 h | ✅ |
| 4 | FastAPI + Pydantic + Streamlit | 8 h | ✅ |
| 5 | Hybrid search and re-ranking | 10 h | ⬜ |
| 6 | Knowledge graph and Graph-RAG (Neo4j) | 20 h | ⬜ |
| 7 | Function calling by hand, then agents (LangGraph) | 12 h | ⬜ |
| 8 | Ingestion orchestration with Airflow (optional) | 20 h | ⬜ |

Phases 0-4 are the core project; 5 onwards are extensions, each one aimed at a concrete failure or a skill gap. Phase 2B was added to the original briefing so that the framework comparison comes out as numbers, not opinions.

---

## How it was built, phase by phase

### Phase 0 · Skeleton

A public GitHub repository with `.env` in `.gitignore` from the first commit, an installable package (`src/` layout, `pip install -e .`), and the first three decisions:

- **ADR-001** plain Python first, LangChain later.
- **ADR-002** model size limited by the GPU: a GTX 1650 with 4 GB, of which the Windows desktop already uses about 2. A 7B model does not fit; a 3-4B model in Q4 does.
- **ADR-003** conda provides only the Python 3.12 interpreter; dependencies live in `pyproject.toml` and are installed with pip, exactly as a Dockerfile will do in Phase 3.

### Phase 1 · Minimal RAG without frameworks

Built in five pieces, each one with its tests and, where needed, its decision record.

1. **Extraction** (`ingest/extract.py`, ADR-004). The BOE PDF is read with PyMuPDF line by line, keeping layout signals (bold ratio, font size, position, printed page) instead of flattening to plain text. BOE furniture (cover, table of contents, headers, footers) is removed, and the extractor stops with an error if it cannot find the start of the body, so the table of contents never gets indexed by mistake. The PDF's SHA-256 is stored so a change in results can be traced to the code or to the corpus.
2. **Chunking** (`ingest/chunk.py`, ADR-005). Not fixed-size: **one chunk per article, technical instruction (IT) section or definition**, which is the unit the regulation itself uses and the one we cite. Long units are split at their numbered paragraphs up to 250 words. Each chunk carries its title path ("Part > Chapter > IT…") for the embedding, and a stable, readable id (`RITE:IT-1.1.4.1.2`). Result: 417 chunks, all body text preserved, deterministic output.
3. **Embeddings and index** (`embeddings.py`, `store.py`, ADR-006). `intfloat/multilingual-e5-base` on CPU, stored in embedded Chroma. Chunk length was **measured in tokens** with the model's own tokenizer: at 300 words, 7 chunks exceeded the 512-token window, so the limit went down to 250 and indexing now fails loudly instead of truncating silently.
4. **Retrieval** (`retrieve.py`). Top-k by cosine similarity, plus a shortcut: if the question names an IT or an article, that chunk is fetched by id first. Semantic search is bad at codes and numbers; this fixed the first such failure.
5. **Generation** (`generate.py`, `pipeline.py`, ADR-007). The prompt numbers the fragments `[1]…[k]` and the model may only write those labels; code translates them into article, title and page from the metadata. If the fragments do not contain the answer, the model must reply exactly «No consta en el RITE.». Temperature 0; the code stops if the prompt would overflow the 4096-token window instead of letting Ollama cut it silently. Model: `qwen3:4b-instruct` (the default `qwen3:4b` tag always reasons first; the 1.7B model was not faster overall and did not cite).

### Phase 2 · Evaluation before any improvement

> **The idea.** "It seems to work" is not a measurement. A RAG can fail in two different places: it can **find the wrong passages**, or it can **answer badly from the right ones**. Each failure has a different fix (better search in the first case, a better prompt or model in the second), so they are measured separately, on a fixed set of questions whose correct answers are known in advance: the **golden set**.

I already did this kind of work in production (hallucination checks, dashboards showing where a classifier failed, regression tests before changing a prompt). This phase gave it the standard vocabulary and took it further.

**1. The golden set** (`eval/golden_set.jsonl`). 42 questions of 14 types: definitions, thresholds, values in tables, obligations, prohibitions… For each one I recorded the expected answer, the regulation units that support it, and the facts that must (or must not) appear in a correct answer.

- **6 questions have no answer in the RITE.** They check that the system says «No consta» instead of inventing something.
- **8 questions are held out** (*holdout*) and never looked at while tuning, so the final numbers are not flattered by tuning to the test.
- Expected sources are recorded **by regulation unit** (article, IT, definition), not by chunk id, so the set survives any future change in chunking.

**2. Measuring retrieval: did the right article reach the model?** (`metrics.py`)

- **hit@k**: the share of questions with at least one correct article among the first k results.
- **recall@k**: when a question needs several articles, the share of them that were found.
- **MRR** (*mean reciprocal rank*): rewards finding the right article *early*. First place scores 1, second 1/2, third 1/3… averaged over all questions.

**3. Measuring answers, by code.** For each question, code checks that the required facts are there (e.g. «21» and «23 ºC»), that the forbidden ones are not, that «No consta» appears exactly when it should, and that the expected units are cited. It is strict and blind to style, but reproducible and free. Then every wrong answer is classified: did the needed facts reach the model? If not, it is a **retrieval failure**; if they did, a **generation failure**.

**4. An LLM as a judge, calibrated.** Code cannot tell whether an answer is *faithful*, that is, whether it says only what the passages say. For that I used the language model as a judge (`judge.py`). A judge has to be validated before you trust it, so I compared its verdicts with reference labels on 30 answers (`eval/calibrate.py`): it agreed on 28 (Cohen's kappa 0.71, agreement corrected for chance), **but let 2 of 5 unfaithful answers through**, including «Yes, you can install a coal boiler in a new house». So the judge is an alarm, and the official grade comes from code (ADR-008).

**5. Checking the checker.** Reading every failure by hand turned up 3 bugs in the grading code and 3 mistakes in the answer key, all fixed before publishing the baseline. An evaluation is software too, and it has bugs.

**What it found:** retrieval is the bottleneck (7 of the 10 wrong answers never had the facts in front of the model), and the worst category is prohibitions, because users and the regulation use different words. The numbers are in [Evaluation results](#evaluation-results).

### Phase 2B · The same RAG in LangChain

> **The idea.** A framework saves code, but it also takes decisions for you: a default prompt, a default number of results, a default distance, a default way of splitting text. To know what it gives and what it hides, I rebuilt the same RAG with it and ran it through the same test. The comparison is only fair if everything else is equal, so the LangChain version (`src/rag_normainst/langchain_port/`) sits behind the same `answer()` interface and **reuses my chunker and my index**: any difference comes from the framework. It is installed as an optional extra: `python -m pip install -e ".[dev,langchain]"`.

**The result, with numbers:**

| | Plain Python (v0) | LangChain port |
| --- | --- | --- |
| Retrieval: hit@5 · MRR (same day) | 0.86 · 0.70 | 0.86 · 0.70 (41/42 identical lists) |
| Generation: correct · complete | 0.76 · 0.74 | 0.79 · 0.76 (difference = 1 question, HNSW noise) |
| Answers word for word identical | — | 32 of 42 (same prompt, same model, temperature 0) |
| Own lines of code (retrieval + generation, no comments) | 238 | 138, plus ~35 reused from plain Python |
| Packages added | — | 3 direct, 15 in total |

In short: the same answers within noise, about 100 fewer lines of my own code, and 15 more packages to maintain.

**What I learned:**

- **The defaults are the trap.** The e5 embedding model needs the prefixes `query:` and `passage:`. Without them, 40 of the 42 result lists change and hit@5 drops from 0.89 to 0.83, with no error or warning anywhere. The same goes for `k` (4 by default, 5 here) and the distance LangChain uses for new collections (L2 by default, cosine here). A test now checks that LangChain's prompt is identical, character by character, to the hand-written one.
- **What the framework does not give, you write anyway.** Everything specific to this project had to be written by hand: an `Embeddings` class with the prefixes, a retriever that looks up a cited «IT x.y.z» by id, and the step that turns `[n]` into real citations and detects «No consta». I left out `langchain-huggingface` because it would have changed the version of `huggingface_hub` that the embedding model depends on.
- **Same prompt does not mean same text.** 9 answers changed wording with the same fragments, prompt, model and temperature. LangChain calls Ollama's native API and my code calls its OpenAI-compatible endpoint, and greedy decoding can break near-ties differently. Correctness only changed where the retrieved context changed.
- **Approximate search is not deterministic from one day to the next.** HNSW finds the *approximately* closest vectors. The one-line definition of «met» was found on 19 November and missed on 1 December by the same code. So a baseline is only compared with runs on the same index and the same day.

**Decision (ADR-009):** the main line stays in plain Python, and the port stays as an optional extra. LangChain did not improve the results, and the pieces that make this project work had to be written by hand either way. I would choose it when a team already uses it, or when I need many integrations (loaders, vector stores, models) quickly and can afford to check its defaults.

### Phase 3 · Docker and Postgres + pgvector

> **The idea.** Until now the RAG worked because of what was installed on my laptop: a conda environment, exact library versions, a model in a cache, an index folder and Ollama on `localhost`. A container packs the environment together with the code, so the same thing runs on any machine with Docker. Then the vector store moves from an embedded Chroma folder to a real database server in a second container.

**What was built:**

- **A reproducible image.** `requirements.lock` pins all 121 packages to the exact versions the baseline was measured with, resolved for Linux inside a `python:3.12-slim` container (`torch` for CPU, no CUDA). The `Dockerfile` orders its layers from what changes least to what changes most (dependencies → the e5 model, baked in and used offline → the code), so editing a source file rebuilds in seconds. The app runs as a non-root user; `.dockerignore` is an allow-list, so `.env`, the PDF or the index can never slip into the image.
- **Configuration from the environment.** The LLM URL comes from `LLM_BASE_URL`: `localhost` on the laptop, `host.docker.internal` inside a container, where `localhost` would be the container itself.
- **Three services in `docker-compose.yml`.** `ui` (the Streamlit demo), `app` (command line, ingestion and evaluation) and `db` (Postgres 18 + pgvector), plus an optional `pgadmin` viewer. The password lives in `.env`, outside the repository. A healthcheck makes the app wait until Postgres actually accepts connections. The data live in a named volume that survives `docker compose down`.
- **The migration to pgvector.** One table per embedding model, `embedding vector(768)` (Postgres rejects any other dimension, so models cannot be mixed), and the metadata as real columns ready for SQL filters in Phase 5. The vectors were copied from Chroma, not recomputed, so only the store changed. **Search is exact**, with no HNSW index: with 417 rows a full scan takes milliseconds.

**The result, with numbers** (9 December 2026, same day, same index):

| | Chroma (approximate HNSW) | Postgres + pgvector (exact), in Docker |
| --- | --- | --- |
| Result lists identical up to k = 10 | — | 42 of 42 |
| Retrieval: hit@5 · MRR | 0.89 · 0.72 | 0.89 · 0.72 |
| Generation: correct · complete | — | 0.79 · 0.76 (baseline v0: 0.76 · 0.74) |

**What I learned:**

- **`localhost` depends on where you stand.** Inside a container it is the container. The app reaches Postgres as `db` (the service name on the compose network), Ollama as `host.docker.internal`, and a desktop SQL client reaches the same Postgres as `localhost:5432`. Most Docker errors in this phase were this one in different shapes.
- **Exact search made the metric stable.** Compared with the baseline, the only question that changed is q07, the one-line definition of «met» that approximate search found on some days and missed on others (see Phase 2B). With exact search it can no longer disappear: the higher number is not a better system, it is a number that no longer depends on the day.
- **Defaults are still the trap.** Since Postgres 18 the data volume is mounted at `/var/lib/postgresql`, not at the `/var/lib/postgresql/data` that most tutorials show. And the database user is created only the first time the volume is empty: changing it in `.env` later changes nothing.

**Decision (ADR-010):** Postgres + pgvector with exact search; Chroma stays as an alternative (`VECTOR_STORE=chroma`) and as the reference for `pgstore check`. With 417 chunks no vector database is *needed*; Postgres is there for SQL filters, full-text search (Phase 5) and a server shared by the app, the UI and the API (Phase 4).

### Phase 4 · API and interface

> **The idea.** Until now the Streamlit demo did the RAG work itself: it loaded the embedding model, opened the store and called Ollama. Now the RAG lives in one place, an HTTP API, and the interface is just one more client of it, like the automatic documentation page or a `curl`. What the user sees is exactly what the API serves and what the evaluation measures.

**What was built:**

- **Pydantic at the borders.** `Answer` and `Citation` became Pydantic models (they were dataclasses): they cross the network, so they are validated when created, turned into JSON and documented automatically. Internal structures (`Hit`, the chunks) stay as dataclasses. An invalid citation such as `[7]` with five fragments is not a validation error but data, kept in `invalid_labels` so the interface can flag it.
- **A FastAPI service** (`src/rag_normainst/api.py`) with three routes: `GET /health` (vector store and LLM checked in milliseconds, without generating text), `POST /search` (retrieval only) and `POST /ask` (the answer, the fragments and the exact prompt). The RAG is loaded once, at startup. Routes are plain `def`, not `async def`: the RAG blocks (embeddings on CPU, 12-20 s waiting for Ollama), and an async route would freeze the whole server. HTTP codes say whose fault it is: 422 for a bad request (an empty question, `k` out of range, a prompt that would not fit in the model's window), 503 when Ollama or Postgres is down. Interactive documentation at `/docs`.
- **The interface as a client.** `demo/app.py` no longer imports the RAG. `src/rag_normainst/api_client.py` (only `httpx`) talks to the API, with separate timeouts (5 s to connect, 180 s to read) and one clear message per failure. With Ollama down, the interface shows the error **and** the retrieved fragments.
- **A third service and a light image.** One multi-stage `Dockerfile` builds two images from a common base: `ui` (Streamlit and the API client, 808 MB) and `backend` (torch, the e5 model and the RAG, 5 GB), shared by `api` and `app`. `requirements-ui.lock` is a subset of `requirements.lock` with the same versions. The interface starts only when the API passes its healthcheck.

![The interface in Docker: an answer with its source and the retrieved fragments](docs/img/fase4-ui-respuesta.png)

![With Ollama stopped: a yellow warning, the 503 explained in one sentence, and the fragments still visible](docs/img/fase4-ui-sin-ollama.png)

**What I learned:**

- **A healthcheck finds problems you were not looking for.** `/health` reported the LLM as down while the browser said Ollama was running. Measuring each address showed why: on Windows `localhost` tries IPv6 `::1` first, Ollama listens only on IPv4, and Windows takes 2 s to refuse. That is 2.1 s per new connection against 0.05 s with `127.0.0.1`, hidden since Phase 1 inside 12-20 s answers. The default URL is now `127.0.0.1`. Raising the timeout would have hidden it again.
- **`async` is not "faster".** It only helps when the code awaits; with blocking code it stalls every other request, `/health` included.
- **Separating the interface adds a network hop, and networks fail.** The interface needs a plan for "API down", "too slow" and "error with a reason", and a test for each one. The tests use a fake RAG and a fake network (FastAPI's `TestClient`, `httpx.MockTransport`), so they need neither the model nor Ollama.

---

## Evaluation results

Baseline v0, measured on 16-17 November 2026 with `eval/run_eval.py` on the 42-question golden set (36 answerable, 6 not in the RITE). Embeddings `multilingual-e5-base`, k = 5, generator `qwen3:4b-instruct`.

| Pipeline | Hit rate@5 | Recall@5 | MRR | Correct | Complete | Faithful (judge) | Invents when the answer is absent |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Plain Python (v0) | 0.86 | 0.85 | 0.70 | 0.76 | 0.74 | 0.90 (0.83 by reference labels) | 0 / 6 |
| LangChain port (2B) | 0.86 | 0.85 | 0.70 | 0.79 | 0.76 | not judged | 0 / 6 |
| Docker + pgvector, exact search (3) | 0.89 | 0.88 | 0.72 | 0.79 | 0.76 | not judged | 0 / 6 |

- **Correct / complete** are graded by code; *complete* also requires citing every expected unit.
- **Faithful** is the judge's rate on the 30 answers that claim something.
- Of the 10 wrong answers, **7 are retrieval failures** and 3 are generation failures: retrieval is the bottleneck.
- **Weakest point: prohibitions** (1 of 4 correct), because of the vocabulary gap between users and the regulation. hit@10 equals hit@5, so a larger k does not help. When the right fragment is missing, the model does not say «No consta»: it answers «Yes, you can» (q28-q30), the most dangerous kind of error.
- The LangChain row was measured on 1-2 December 2026, with a plain-Python retrieval run on the same day for comparison: retrieval is identical (41 of 42 result lists, same scores). Its +0.02 in correct answers comes from one question (q07) whose fragment the approximate HNSW search happened to find that day: noise, not the framework.

- The Docker row was measured on 9 December 2026. A Chroma run on the same day returned the same 42 result lists. Compared with the baseline, only q07 changes: exact search always finds the definition that approximate search sometimes missed.

Reproduce: `docker compose run --rm app python eval/run_eval.py --pipeline pure` (retrieval) and add `--stage generation` for the full RAG (needs Ollama). Without Docker, the same commands start with `python eval/run_eval.py`. Dated results are kept in `eval/results/` (the container clock is in UTC, which shows in the file names).

---

## Key design decisions

Each one is recorded in [`docs/decisions.md`](docs/decisions.md) ([Spanish](docs/decisions.es.md)) with its context, the options considered, the decision, and **how we would know it was wrong**.

| # | Decision | Why |
| --- | --- | --- |
| 001 | Plain Python first, LangChain later | Framework defaults hide exactly what has to be understood: how documents are split, what prompt is sent, how fragments are selected. |
| 002 | 3-4B model in Q4 | A 4 GB GPU with ~2 GB free. Fewer fragments fit in the prompt, so chunking and re-ranking matter more. |
| 003 | Conda for the interpreter only, pip + `pyproject.toml` | The same dependency declaration works on the laptop and in a Docker image. |
| 004 | RITE from the BOE **PDF**, keeping layout signals | PDF is the realistic case (UNE standards, manuals exist only as PDF); fail early if the body is not found. |
| 005 | Chunking by the regulation's structure | One chunk = one unit of meaning = one citation; stable ids make the golden set possible. |
| 006 | `multilingual-e5-base` on CPU | Good Spanish, 512-token window; chunks measured in tokens; the required prefixes are handled explicitly. |
| 007 | `qwen3:4b-instruct`, citations by label only | The model cannot invent an article number; «No consta» when the context lacks the answer. |
| 008 | Golden set by unit, grade by code, LLM judge only as an alarm | A 4B judge missed 2 of 5 unfaithful answers, including «Yes, you can install a coal boiler». |
| 009 | Main line stays in plain Python; LangChain port kept as an optional extra | Same results within noise; every piece specific to this project (citations, lookup by id, «No consta») had to be written by hand anyway. |
| 010 | Postgres + pgvector with exact search; Chroma as an alternative | A second real service, SQL over the metadata for Phase 5, and a deterministic search: 42/42 lists identical to the exact NumPy search. |

Planned next: hybrid search for codes and article numbers (Phase 5), and a knowledge graph for "modifies / references" relations that vector search cannot see (Phase 6).

---

## How to run

### With Docker (recommended)

Requires [Docker Desktop](https://www.docker.com/products/docker-desktop/) (WSL2 backend on Windows) and [Ollama](https://ollama.com) on the host with the generator: `ollama pull qwen3:4b-instruct`. Ollama stays outside Docker to use the GPU.

```bash
cp .env.example .env    # Windows: copy .env.example .env  — then set POSTGRES_PASSWORD
docker compose build
```

Once: download the consolidated RITE from the BOE (`BOE-A-2007-15820`) into `data/raw/` (it is not stored in this repository), then build the index and load it into Postgres:

```bash
docker compose run --rm app python -m rag_normainst.ingest.extract data/raw/BOE-A-2007-15820-consolidado.pdf
docker compose run --rm app python -m rag_normainst.ingest.chunk data/interim/BOE-A-2007-15820-consolidado.lines.jsonl
docker compose run --rm app python -m rag_normainst.store data/processed/BOE-A-2007-15820-consolidado.chunks.jsonl
docker compose run --rm app python -m rag_normainst.pgstore migrate
```

Then, every time:

```bash
docker compose up         # Postgres + API + UI: http://localhost:8501 (UI) · http://localhost:8000/docs (API)
```

Other commands:

| What | Command |
| --- | --- |
| API documentation (try `/health`, `/search`, `/ask`) | http://localhost:8000/docs |
| Ask from the command line | `docker compose run --rm app python -m rag_normainst.pipeline "¿Qué temperatura operativa se exige en invierno?"` |
| Check Postgres against NumPy | `docker compose run --rm app python -m rag_normainst.pgstore check` |
| Evaluation | `docker compose run --rm app python eval/run_eval.py --pipeline pure` |
| Database viewer (pgAdmin) | `docker compose up -d pgadmin` → http://localhost:5050 |
| Stop everything | `docker compose down` (`down -v` also deletes the database volume) |

### Without Docker

Requires Git and Miniconda (or any Python 3.12), and Ollama as above. Outside Docker the default store is Chroma (`VECTOR_STORE=chroma`).

```bash
conda create -n rag-normainst python=3.12
conda activate rag-normainst
python -m pip install -e ".[dev]"
python -m rag_normainst.ingest.extract data/raw/BOE-A-2007-15820-consolidado.pdf
python -m rag_normainst.ingest.chunk data/interim/BOE-A-2007-15820-consolidado.lines.jsonl
python -m rag_normainst.store data/processed/BOE-A-2007-15820-consolidado.chunks.jsonl
python -m rag_normainst.pipeline "¿Qué temperatura operativa se exige en invierno?"
python -m pip install -e ".[api]"
uvicorn rag_normainst.api:app --port 8000      # the API: http://localhost:8000/docs
```

### Chat demo (see the RAG from the inside)

A small Streamlit app (`demo/app.py`) to ask questions and watch every step: the retrieved fragments with their similarity and whether the model cited them, the exact prompt, the answer with its sources, and timings. A diagram at the top numbers the steps, and each answer is laid out with the same numbers. It flags «No consta», mixed answers (an answer that also appends «No consta»), invalid citations and answers without citations. A *retrieval only* mode runs without Ollama. Since Phase 4 it does not import the RAG: it calls the API (`API_URL`, by default `http://127.0.0.1:8000`), so the API has to be running.

```bash
python -m pip install -e ".[api,demo]"
uvicorn rag_normainst.api:app --port 8000      # terminal 1: the API
streamlit run demo/app.py                       # terminal 2: opens http://localhost:8501
```

![Chat demo: the answer with its sources and a warning for a mixed answer](docs/img/demo-chat.png)

*In this example the first paragraph is right (more than 0.28 m³/s of exhaust air, IT 1.2.4.5.2), the second one misreads the pool rule, and the model appends «No consta» at the end: the demo flags it as a mixed answer, one of the defects measured in Phase 2.*

Streamlit and not Gradio because Gradio depends on `huggingface_hub` and could change the version the embedding model relies on. It is an optional extra.

Tests: `python -m pytest` (106 tests: extraction, chunking, store, retrieval, generation with a fake LLM, metrics, judge, the LangChain port, the pgvector store, the API and its client).

---

## Repository layout

```
src/rag_normainst/
  ingest/extract.py      PDF -> lines with layout signals
  ingest/chunk.py        lines -> structure-aware chunks
  embeddings.py          embedding model, prefixes and window in one place
  store.py               Chroma index
  pgstore.py             Postgres + pgvector: migration, exact search, check
  retrieve.py            lookup by id + top-k similarity; VECTOR_STORE picks the store
  generate.py            prompt, labels -> citations, «No consta»
  pipeline.py            RAG.answer(question)
  api.py                 FastAPI: /health, /search, /ask
  api_client.py          HTTP client used by the interface (httpx only)
  metrics.py             hit@k, recall@k, MRR, grading by code
  judge.py               LLM judge for faithfulness
  langchain_port/        Phase 2B
eval/
  golden_set.jsonl       42 reference questions
  run_eval.py            evaluation of any pipeline
  calibrate.py           judge calibration
  results/               dated results
demo/
  app.py                 Streamlit chat demo, a client of the API (optional extra [demo])
docs/
  plan.md                phases and tasks
  decisions.md           decision log (ADR-001…010)
  dashboard/index.html   progress dashboard
tests/
Dockerfile               two images from one file: ui (light) and backend (multi-stage)
docker-compose.yml       services: ui, api, app, db (+ optional pgadmin)
requirements.lock        exact versions for the backend image (pip-compile)
requirements-ui.lock     the interface image: same versions, 36 packages
.env.example             settings and secrets template (.env is never committed)
```

---

## Data and copyright

No regulation PDFs are stored in this repository. BOE texts are freely accessible and can be downloaded by the user; UNE standards are copyrighted and are not part of the corpus. At most, a small sample of freely available text goes under `data/sample/` for testing. The project handles public regulatory documents only, no personal data.

## License

[MIT](LICENSE)
