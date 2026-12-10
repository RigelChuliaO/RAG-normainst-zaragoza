"""Pruebas de la API (api.py) con un RAG falso: sin e5, sin Postgres y sin Ollama.

TestClient hace peticiones HTTP a la app en memoria, sin abrir ningún puerto.
Usarlo con `with` ejecuta el lifespan (el arranque), igual que uvicorn.
"""

from __future__ import annotations

import inspect
from types import SimpleNamespace

import httpx
import openai
import pytest
from fastapi.testclient import TestClient

from rag_normainst.api import create_app
from rag_normainst.generate import DEFAULT_LLM, NUM_CTX
from rag_normainst.retrieve import Hit

QUESTION = "¿Qué temperatura operativa se exige en invierno?"


def _hits(n: int = 3) -> list[Hit]:
    return [Hit(f"RITE:IT-1.{i}", 0.9 - i / 10, f"IT 1.{i}", f"Título {i}", 20 + i, f"texto {i}")
            for i in range(1, n + 1)]


class FakeRetriever:
    """Imita PgRetriever: search, search_with_lookup y la conexión para /health."""

    def __init__(self, db_ok: bool = True):
        self.calls = []
        self.conn = SimpleNamespace(execute=self._execute)
        self.db_ok = db_ok

    def _execute(self, sql):
        if not self.db_ok:
            raise ConnectionError("db caída")

    def search(self, question, k):
        self.calls.append(("search", k))
        return _hits(k)

    def search_with_lookup(self, question, k):
        self.calls.append(("lookup", k))
        return _hits(k)


class FakeClient:
    """Imita el cliente openai: chat.completions.create y models.list."""

    def __init__(self, reply="Entre 21 y 23 °C [1].", prompt_tokens=500, error=None,
                 models=(DEFAULT_LLM,), llm_up=True):
        self.reply, self.prompt_tokens, self.error = reply, prompt_tokens, error
        self.model_ids, self.llm_up = models, llm_up
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))
        self.models = SimpleNamespace(list=self._list)

    def _create(self, model, messages, temperature):
        if self.error:
            raise self.error
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=self.reply))],
            usage=SimpleNamespace(prompt_tokens=self.prompt_tokens, completion_tokens=20))

    def with_options(self, **kwargs):          # check_llm pide timeout corto y sin reintentos
        return self

    def _list(self):
        if not self.llm_up:
            raise ConnectionError("Ollama apagado")
        return SimpleNamespace(data=[SimpleNamespace(id=m) for m in self.model_ids])


def _request(method, path, retriever=None, client=None, **kwargs):
    """Crea la app con un RAG falso, hace UNA petición y devuelve (respuesta, retriever)."""
    retriever = retriever or FakeRetriever()
    rag = SimpleNamespace(retriever=retriever, client=client or FakeClient(), llm=DEFAULT_LLM)
    with TestClient(create_app(rag)) as tc:    # `with` ejecuta el lifespan, como uvicorn
        return getattr(tc, method)(path, **kwargs), retriever


# ------------------------------ /health ------------------------------

def test_health_ok():
    r, _ = _request("get", "/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "vector_store": "ok", "llm": "ok", "llm_model": DEFAULT_LLM}


def test_health_sin_llm_es_degradado_pero_200():
    r, _ = _request("get", "/health", client=FakeClient(llm_up=False))
    assert r.status_code == 200
    assert r.json()["status"] == "degraded"
    assert r.json()["llm"].startswith("error")


def test_health_avisa_si_falta_el_modelo():
    r, _ = _request("get", "/health", client=FakeClient(models=("otro:1b",)))
    assert r.json()["llm"] == "falta el modelo"


def test_health_sin_base_es_503():
    r, _ = _request("get", "/health", retriever=FakeRetriever(db_ok=False))
    assert r.status_code == 503
    assert r.json()["status"] == "down"


# ------------------------------ /search ------------------------------

def test_search_devuelve_trozos_numerados_sin_llamar_al_llm():
    client = FakeClient(error=AssertionError("/search no debe llamar al LLM"))
    r, retriever = _request("post", "/search", client=client, json={"question": QUESTION, "k": 3})
    assert r.status_code == 200
    body = r.json()
    assert [h["label"] for h in body["hits"]] == [1, 2, 3]
    assert body["hits"][0]["page"] == 21
    assert retriever.calls == [("lookup", 3)]


def test_search_sin_lookup_usa_solo_la_busqueda_semantica():
    r, retriever = _request("post", "/search", json={"question": "¿Qué dice la IT 1.2.4.7.4?", "lookup": False})
    assert retriever.calls == [("search", 5)]
    assert r.json()["cited_units"] == []


# ------------------------------ /ask ------------------------------

def test_ask_devuelve_answer_trozos_y_prompt():
    r, _ = _request("post", "/ask", json={"question": QUESTION})
    assert r.status_code == 200
    body = r.json()
    assert body["answer"]["text"] == "Entre 21 y 23 °C [1]."
    assert body["answer"]["citations"][0]["unit"] == "IT 1.1"
    assert len(body["hits"]) == 5
    assert [m["role"] for m in body["prompt"]] == ["system", "user"]


def test_peticion_mal_formada_es_422_y_no_toca_el_rag():
    # El «check» de la Fase 4: la API dice QUÉ campo falla y no llega a buscar.
    r, retriever = _request("post", "/ask", json={"question": "   ", "k": 50})
    assert r.status_code == 422
    campos = sorted(e["loc"][-1] for e in r.json()["detail"])
    assert campos == ["k", "question"]
    assert retriever.calls == []


def test_ollama_apagado_es_503():
    error = openai.APIConnectionError(request=httpx.Request("POST", "http://ollama/v1/chat/completions"))
    r, _ = _request("post", "/ask", client=FakeClient(error=error), json={"question": QUESTION})
    assert r.status_code == 503
    assert "Ollama" in r.json()["detail"]


def test_modelo_no_descargado_es_422():
    request = httpx.Request("POST", "http://ollama/v1/chat/completions")
    error = openai.NotFoundError("model 'x' not found", response=httpx.Response(404, request=request), body=None)
    r, _ = _request("post", "/ask", client=FakeClient(error=error), json={"question": QUESTION, "llm": "x"})
    assert r.status_code == 422
    assert "ollama pull" in r.json()["detail"]


def test_prompt_que_llena_la_ventana_es_422():
    r, _ = _request("post", "/ask", client=FakeClient(prompt_tokens=NUM_CTX), json={"question": QUESTION})
    assert r.status_code == 422
    assert "ventana" in r.json()["detail"]


# ------------------------------ La trampa de async ------------------------------

@pytest.mark.parametrize("path", ["/health", "/search", "/ask"])
def test_las_rutas_son_def_y_no_async(path):
    # El RAG bloquea (e5 en CPU, Ollama 12-20 s): con `async def` congelaría el servidor.
    app = create_app(SimpleNamespace())
    endpoint = next(r.endpoint for r in app.routes if getattr(r, "path", None) == path)
    assert not inspect.iscoroutinefunction(endpoint)
