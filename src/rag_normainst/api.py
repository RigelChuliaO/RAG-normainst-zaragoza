"""API del RAG del RITE con FastAPI (Fase 4).

Tres rutas, y la interfaz de Streamlit solo habla con ellas:
  GET  /health  ¿está todo listo? Almacén vectorial y LLM, en milisegundos.
  POST /search  solo recuperación: los k trozos más parecidos. No necesita Ollama.
  POST /ask     recuperación + LLM: la respuesta con citas, los trozos y el prompt.
Y gratis: /docs, la documentación interactiva que FastAPI genera a partir de los
modelos Pydantic de este fichero (y de Answer y Citation, en generate.py).

Cuatro ideas que explican cómo está escrito (teoría de la tarea 3 de la Fase 4):
  1. Cada ruta es una función con tipos: FastAPI valida la petición contra el
     modelo (si no encaja, 422 sin entrar en la función) y serializa la respuesta.
  2. Lo caro se carga UNA vez, al arrancar (lifespan): el modelo e5, la conexión
     con el almacén y el cliente del LLM. Es el @st.cache_resource de la demo.
  3. Las rutas son `def` y NO `async def`: el RAG bloquea (e5 en la CPU, 12-20 s
     esperando a Ollama). Con `def`, FastAPI las ejecuta en hilos aparte y el
     servidor sigue atendiendo; con `async def` se quedaría congelado.
  4. El código HTTP dice de quién es la culpa: 422 la petición (o pide demasiados
     trozos para la ventana del modelo), 503 una dependencia caída (Ollama, la base).

Uso (desde la raíz del repo, con el entorno activado; Ollama solo para /ask):
  python -m pip install -e ".[api]"
  set HF_HUB_OFFLINE=1
  uvicorn rag_normainst.api:app --port 8000
  -> http://localhost:8000/docs
"""

from __future__ import annotations

import time
from contextlib import asynccontextmanager

import openai
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from rag_normainst.generate import DEFAULT_LLM, Answer, build_messages, generate
from rag_normainst.retrieve import Hit, cited_units


# ------------------------------ Modelos de la API ------------------------------
# Los de PETICIÓN limitan lo que se acepta; los de RESPUESTA fijan lo que se promete.

class SearchRequest(BaseModel):
    # Quita los espacios de los extremos ANTES de validar: "   " no pasa como pregunta.
    model_config = ConfigDict(str_strip_whitespace=True)

    question: str = Field(min_length=3, max_length=1000,
                          description="pregunta sobre el RITE (máx. 1000 caracteres, unos 300 tokens)",
                          examples=["¿Qué temperatura operativa se exige en invierno?"])
    # Como en la demo: entre 1 y 10. Con más, el prompt se acerca a la ventana de 4096 tokens.
    k: int = Field(default=5, ge=1, le=10, description="cuántos trozos se recuperan (la evaluación usa 5)")
    lookup: bool = Field(default=True,
                         description="si la pregunta cita «IT x.y.z» o «artículo N», ese trozo entra primero por su id")


class AskRequest(SearchRequest):
    # Hereda question, k y lookup, y añade el modelo del LLM.
    llm: str = Field(default=DEFAULT_LLM, min_length=1, description="modelo de Ollama")


class HitOut(BaseModel):
    """Un trozo recuperado, tal como lo ve la interfaz. Hit es un dataclass interno:
    este modelo es su versión «de frontera», con el número [n] que verá el LLM."""
    label: int = Field(description="número del trozo en el prompt: [1], [2]...")
    id: str
    score: float = Field(description="similitud coseno con la pregunta (1 = idéntico; 1,00 si entró por su id)")
    unit: str
    title: str
    page: int
    text: str


class SearchResponse(BaseModel):
    question: str
    cited_units: list[str] = Field(description="unidades que nombra la pregunta y se buscaron por id")
    hits: list[HitOut]
    seconds_retrieve: float


class Message(BaseModel):
    role: str
    content: str


class AskResponse(BaseModel):
    answer: Answer                     # el contrato de la tarea 2, anidado tal cual
    cited_units: list[str]
    hits: list[HitOut]                 # paso ③ de la demo: qué encontró la búsqueda
    prompt: list[Message]              # paso ④: exactamente lo que se envió al modelo


class ErrorOut(BaseModel):
    """Forma de los errores 422 «a mano» y 503: un mensaje que dice qué hacer."""
    detail: str


# Respuestas de error que /docs debe enseñar además del 200. El 422 de validación
# (campo a campo) lo documenta FastAPI solo; aquí se añaden los que provocamos nosotros.
ERR_LLM = {503: {"model": ErrorOut, "description": "Ollama no responde"},
           422: {"description": "Petición no válida, modelo no descargado o prompt que no cabe en la ventana"}}
ERR_DB = {503: {"model": ErrorOut, "description": "Postgres (almacén vectorial) no responde"}}


class Health(BaseModel):
    status: str = Field(description="ok | degraded (sin LLM: /search funciona, /ask no) | down")
    vector_store: str = Field(description="ok o el error")
    llm: str = Field(description="ok, «falta el modelo» o el error")
    llm_model: str


# ------------------------------ Arranque ------------------------------

def make_rag():
    """El RAG real: e5 + almacén (VECTOR_STORE) + cliente de Ollama. Tarda unos segundos."""
    from rag_normainst.pipeline import RAG
    return RAG()


def create_app(rag=None) -> FastAPI:
    """Crea la aplicación. Las pruebas pasan un `rag` falso; uvicorn usa el real.

    Una función que FABRICA la app (y no solo una variable global) permite probar
    la API sin cargar e5 ni tener Postgres u Ollama en marcha.
    """

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # Lo que va antes del yield se ejecuta al ARRANCAR el servidor, una sola vez;
        # lo de después, al pararlo. app.state es el sitio para guardar lo compartido.
        app.state.rag = rag if rag is not None else make_rag()
        yield

    app = FastAPI(
        title="RAG del RITE",
        version="0.4.0",
        description="Preguntas sobre el Reglamento de Instalaciones Térmicas en los Edificios, "
                    "respondidas solo con sus artículos y citándolos.",
        lifespan=lifespan,
    )

    # ---- Errores de las dependencias -> códigos HTTP con sentido ----
    # Se registran una vez y valen para todas las rutas: el código de las rutas
    # no se llena de try/except.

    @app.exception_handler(openai.APIConnectionError)   # incluye APITimeoutError
    def llm_unreachable(request: Request, exc: openai.APIConnectionError):
        return JSONResponse(status_code=503, content={
            "detail": "No se puede conectar con el LLM. ¿Está Ollama en marcha?"})

    @app.exception_handler(openai.NotFoundError)
    def llm_model_missing(request: Request, exc: openai.NotFoundError):
        # Ollama responde 404 si el modelo pedido no está descargado: la petición
        # nombra un modelo que no existe aquí -> culpa de la petición, 422.
        return JSONResponse(status_code=422, content={
            "detail": f"Ollama no tiene ese modelo ({exc.message}). Descárgalo con 'ollama pull <modelo>'."})

    try:
        import psycopg

        @app.exception_handler(psycopg.OperationalError)
        def db_unreachable(request: Request, exc: psycopg.OperationalError):
            return JSONResponse(status_code=503, content={
                "detail": "No se puede conectar con Postgres (almacén vectorial)."})
    except ImportError:          # sin psycopg (almacén Chroma): nada que registrar
        pass

    # ---- Rutas ----

    @app.get("/health", response_model=Health, tags=["sistema"],
             responses={503: {"model": Health, "description": "El almacén vectorial no responde"}})
    def health(request: Request):
        """¿Está listo? Almacén y LLM en milisegundos, sin generar texto.

        ok: todo funciona · degraded (200): sin LLM, /search sí funciona · down (503): sin almacén.
        """
        r = request.app.state.rag
        store = check_vector_store(r.retriever)
        llm = check_llm(r.client, r.llm)
        if store != "ok":
            status, code = "down", 503       # sin almacén no funciona nada
        elif llm != "ok":
            status, code = "degraded", 200   # /search sí funciona
        else:
            status, code = "ok", 200
        body = Health(status=status, vector_store=store, llm=llm, llm_model=r.llm)
        # 503 para que el healthcheck del compose marque el servicio como no listo.
        return JSONResponse(status_code=code, content=body.model_dump())

    @app.post("/search", response_model=SearchResponse, tags=["rag"], responses=ERR_DB)
    def search(req: SearchRequest, request: Request) -> SearchResponse:
        """Solo recuperación: los k trozos más parecidos a la pregunta. No llama al LLM."""
        hits, seconds = retrieve(request.app.state.rag.retriever, req)
        return SearchResponse(question=req.question,
                              cited_units=cited_units(req.question) if req.lookup else [],
                              hits=to_hits_out(hits), seconds_retrieve=seconds)

    @app.post("/ask", response_model=AskResponse, tags=["rag"], responses={**ERR_LLM, **ERR_DB})
    def ask(req: AskRequest, request: Request) -> AskResponse:
        """Recuperación + LLM: la respuesta citando el RITE, los trozos usados y el prompt enviado (10-20 s)."""
        r = request.app.state.rag
        hits, seconds = retrieve(r.retriever, req)
        try:
            answer = generate(req.question, hits, r.client, req.llm)
        except RuntimeError as exc:
            # generate() lanza RuntimeError si el prompt llena la ventana del modelo
            # (Ollama recortaría el principio sin avisar). Que pida menos trozos.
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        answer.seconds_retrieve = seconds
        return AskResponse(answer=answer,
                           cited_units=cited_units(req.question) if req.lookup else [],
                           hits=to_hits_out(hits),
                           prompt=[Message(**m) for m in build_messages(req.question, hits)])

    return app


# ------------------------------ Funciones auxiliares ------------------------------

def retrieve(retriever, req: SearchRequest) -> tuple[list[Hit], float]:
    """La recuperación de las dos rutas, con o sin búsqueda por id, y su tiempo."""
    t0 = time.perf_counter()
    if req.lookup:
        hits = retriever.search_with_lookup(req.question, req.k)
    else:
        hits = retriever.search(req.question, req.k)
    return hits, time.perf_counter() - t0


def to_hits_out(hits: list[Hit]) -> list[HitOut]:
    """Hit (dataclass interno) -> HitOut (modelo de la API), numerados como en el prompt."""
    return [HitOut(label=n, id=h.id, score=h.score, unit=h.unit, title=h.title,
                   page=h.page_start, text=h.text)
            for n, h in enumerate(hits, start=1)]


def check_vector_store(retriever) -> str:
    """Una consulta mínima al almacén, sin calcular ningún embedding."""
    try:
        if hasattr(retriever, "conn"):           # PgRetriever (Postgres)
            retriever.conn.execute("SELECT 1")
        elif hasattr(retriever, "collection"):   # Retriever (Chroma)
            retriever.collection.count()
        return "ok"
    except Exception as exc:                     # cualquier fallo es «no listo»
        return f"error: {exc.__class__.__name__}"


def check_llm(client, model: str) -> str:
    """Pregunta a Ollama qué modelos tiene (unos 50 ms) en vez de generar texto.

    timeout corto y sin reintentos: /health tiene que contestar rápido aunque
    Ollama esté apagado (el cliente reintenta 2 veces por defecto).
    """
    try:
        ids = {m.id for m in client.with_options(timeout=2.0, max_retries=0).models.list().data}
    except Exception as exc:
        return f"error: {exc.__class__.__name__}"
    return "ok" if model in ids else "falta el modelo"


# La aplicación que arranca uvicorn: `uvicorn rag_normainst.api:app`.
# Crearla no carga nada: el RAG se carga en el lifespan, al arrancar el servidor.
app = create_app()
