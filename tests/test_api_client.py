"""Pruebas del cliente de la API (api_client.py) que usa la interfaz.

httpx.MockTransport sustituye a la red: cada petición la contesta una función
nuestra. Así se prueban los casos de fallo (API apagada, 422, 503) sin servidor.
"""

from __future__ import annotations

import httpx

from rag_normainst.api_client import (
    DEFAULT_API_URL,
    api_url,
    citation_text,
    health,
    make_http,
    run_turn,
)

HITS = [{"label": n, "id": f"c{n}", "score": 0.8, "unit": f"IT 1.{n}", "title": f"Título {n}",
         "page": 20 + n, "text": f"texto {n}"} for n in (1, 2)]
SEARCH = {"question": "q", "cited_units": [], "hits": HITS, "seconds_retrieve": 0.05}
ASK = {
    "answer": {"question": "q", "text": "Así es [1].", "retrieved_ids": ["c1", "c2"],
               "citations": [{"label": 1, "id": "c1", "unit": "IT 1.1", "title": "Título 1", "page": 21}],
               "invalid_labels": [], "no_consta": False, "mixed_no_consta": False,
               "prompt_tokens": 900, "completion_tokens": 12, "seconds_retrieve": 0.05,
               "seconds_generate": 14.2},
    "cited_units": [], "hits": HITS,
    "prompt": [{"role": "system", "content": "reglas"}, {"role": "user", "content": "trozos"}],
}


def fake_api(routes: dict):
    """Un cliente cuya «API» responde según `routes`: {ruta: (código, json)} o una excepción."""
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.path)
        answer = routes[request.url.path]
        if isinstance(answer, Exception):
            raise answer
        code, body = answer
        return httpx.Response(code, json=body)

    return make_http("http://api.test", transport=httpx.MockTransport(handler)), calls


def test_api_url_por_defecto_y_variable(monkeypatch):
    monkeypatch.delenv("API_URL", raising=False)
    assert api_url() == DEFAULT_API_URL == "http://127.0.0.1:8000"
    monkeypatch.setenv("API_URL", "")                 # vacía = ausente
    assert api_url() == DEFAULT_API_URL
    monkeypatch.setenv("API_URL", "http://api:8000")
    assert api_url() == "http://api:8000"


def test_turno_con_llm():
    http, calls = fake_api({"/ask": (200, ASK)})
    turn = run_turn(http, "q", 2, True, True, "qwen3:4b-instruct")
    assert calls == ["/ask"]
    assert turn["error"] is None
    assert turn["answer"] == "Así es [1]."
    assert turn["citations"] == ["[1] RITE, IT 1.1. Título 1 (pág. 21)"]
    assert turn["cited_labels"] == [1]
    assert turn["t_generate"] == 14.2
    assert len(turn["prompt"]) == 2


def test_turno_solo_recuperacion_no_llama_a_ask():
    http, calls = fake_api({"/search": (200, SEARCH)})
    turn = run_turn(http, "q", 2, True, False, "x")
    assert calls == ["/search"]
    assert turn["answer"] is None and turn["prompt"] == []
    assert turn["t_retrieve"] == 0.05


def test_ollama_apagado_enseña_el_error_y_los_trozos():
    http, calls = fake_api({"/ask": (503, {"detail": "No se puede conectar con el LLM. ¿Está Ollama en marcha?"}),
                            "/search": (200, SEARCH)})
    turn = run_turn(http, "q", 2, True, True, "x")
    assert calls == ["/ask", "/search"]
    assert "Ollama" in turn["error"]
    assert len(turn["hits"]) == 2                      # los trozos se ven igualmente


def test_api_apagada_es_un_mensaje_no_una_traza():
    http, _ = fake_api({"/ask": httpx.ConnectError("refused"), "/search": httpx.ConnectError("refused")})
    turn = run_turn(http, "q", 2, True, True, "x")
    assert turn["error"].startswith("No se puede conectar con la API en http://api.test")
    assert turn["hits"] == []


def test_422_de_validacion_dice_que_campo_falla():
    detail = [{"loc": ["body", "k"], "msg": "Input should be less than or equal to 10"}]
    http, _ = fake_api({"/search": (422, {"detail": detail})})
    turn = run_turn(http, "q", 50, True, False, "x")
    assert turn["error"] == "Petición no válida (k: Input should be less than or equal to 10)"


def test_health_nunca_lanza():
    http, _ = fake_api({"/health": httpx.ConnectError("refused")})
    assert health(http)["status"] == "unreachable"
    http, _ = fake_api({"/health": (503, {"status": "down", "vector_store": "error: X", "llm": "ok",
                                          "llm_model": "m"})})
    assert health(http)["status"] == "down"


def test_formato_de_cita_igual_que_generate():
    from rag_normainst.generate import Citation
    c = {"label": 3, "id": "x", "unit": "Artículo 18", "title": "Inspección", "page": 12}
    assert citation_text(c) == str(Citation(**c))
