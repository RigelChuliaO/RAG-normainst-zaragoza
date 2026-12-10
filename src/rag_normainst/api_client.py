"""Cliente de la API del RAG para la interfaz (Fase 4).

La demo de Streamlit ya no importa el RAG: le pregunta a la API por HTTP. Este
módulo es la única parte que sabe de HTTP; demo/app.py solo dibuja.

Solo importa httpx: ni torch, ni el modelo e5, ni siquiera el resto del paquete.
Por eso la interfaz puede ir en una imagen Docker pequeña.

Tres cosas que la red añade y que aquí se resuelven:
  - La API apagada            -> httpx.ConnectError     -> ApiError con un mensaje claro.
  - La API tarda demasiado    -> httpx.TimeoutException -> ApiError.
  - La API responde un error  -> 422 o 503              -> ApiError con su "detail".
La interfaz solo tiene que capturar ApiError y enseñar el mensaje.

Dirección de la API: variable API_URL. Por defecto http://127.0.0.1:8000
(127.0.0.1 y no "localhost": en Windows "localhost" prueba antes ::1 y cuesta
2 s por conexión, medido en la Fase 4). En el compose: http://api:8000.
"""

from __future__ import annotations

import os

import httpx

DEFAULT_API_URL = "http://127.0.0.1:8000"

# Tiempos separados: si la API no CONECTA en 5 s, no está; pero una vez conectada,
# /ask puede tardar 10-20 s (y mucho más la primera vez que Ollama carga el modelo).
TIMEOUT = httpx.Timeout(connect=5.0, read=180.0, write=10.0, pool=5.0)


class ApiError(Exception):
    """Un fallo de la API explicado en una frase, listo para enseñarlo en la interfaz."""


def api_url() -> str:
    """La variable API_URL o, si no hay (o está vacía), la API local."""
    return os.environ.get("API_URL") or DEFAULT_API_URL


def make_http(base_url: str | None = None, transport: httpx.BaseTransport | None = None) -> httpx.Client:
    """Un cliente HTTP para toda la sesión: reutiliza la conexión (keep-alive).

    `transport` solo lo usan las pruebas, para responder sin un servidor de verdad.
    """
    return httpx.Client(base_url=base_url or api_url(), timeout=TIMEOUT, transport=transport)


def health(http: httpx.Client) -> dict:
    """Estado de la API. Nunca lanza: si no hay API, devuelve status "unreachable"."""
    try:
        r = http.get("/health", timeout=5.0)
    except httpx.TransportError as exc:   # no conecta, tiempo agotado...
        return {"status": "unreachable", "detail": f"{exc.__class__.__name__} en {http.base_url}"}
    try:
        return r.json()                   # 200 (ok / degraded) y 503 (down) traen el mismo cuerpo
    except ValueError:
        return {"status": "unreachable", "detail": f"respuesta no válida ({r.status_code})"}


def search(http: httpx.Client, question: str, k: int = 5, lookup: bool = True) -> dict:
    """POST /search: solo recuperación."""
    return _post(http, "/search", {"question": question, "k": k, "lookup": lookup})


def ask(http: httpx.Client, question: str, k: int = 5, lookup: bool = True, llm: str | None = None) -> dict:
    """POST /ask: recuperación + LLM. Sin `llm`, la API usa su modelo por defecto."""
    payload = {"question": question, "k": k, "lookup": lookup}
    if llm:
        payload["llm"] = llm
    return _post(http, "/ask", payload)


def _post(http: httpx.Client, path: str, payload: dict) -> dict:
    """Envía el JSON y traduce cualquier fallo a ApiError."""
    try:
        r = http.post(path, json=payload)
    except httpx.ConnectError as exc:
        raise ApiError(f"No se puede conectar con la API en {http.base_url}. "
                       "¿Está en marcha (uvicorn o el servicio api del compose)?") from exc
    except httpx.TimeoutException as exc:
        raise ApiError("La API no ha respondido a tiempo. ¿Está Ollama cargando el modelo?") from exc
    if r.status_code >= 400:
        raise ApiError(describe_error(r))
    return r.json()


def describe_error(r: httpx.Response) -> str:
    """El "detail" de una respuesta de error, en una frase.

    Puede venir de dos formas: un texto (los 422 y 503 que escribimos en la API)
    o una lista de errores por campo (los 422 de validación de Pydantic).
    """
    try:
        detail = r.json().get("detail")
    except ValueError:                    # un 500 sin JSON, un proxy...
        return f"Error {r.status_code} de la API: {r.text[:200]}"
    if isinstance(detail, list):          # [{"loc": ["body", "k"], "msg": "..."}, ...]
        fields = "; ".join(f"{e['loc'][-1]}: {e['msg']}" for e in detail)
        return f"Petición no válida ({fields})"
    return f"Error {r.status_code}: {detail}"


def citation_text(c: dict) -> str:
    """Una cita del JSON en el mismo formato que Citation.__str__ de generate.py."""
    return f"[{c['label']}] RITE, {c['unit']}. {c['title']} (pág. {c['page']})"


def run_turn(http: httpx.Client, question: str, k: int, lookup: bool, use_llm: bool, llm: str) -> dict:
    """Un turno del chat: llama a la API y deja todo lo que la interfaz va a dibujar.

    Si el LLM falla (Ollama apagado: 503), se pide /search para enseñar al menos
    los trozos recuperados, como hacía la demo antes de la API.
    """
    turn = {"question": question, "k": k, "lookup": lookup, "cited_units": [], "hits": [],
            "prompt": [], "t_retrieve": None, "answer": None, "error": None}
    data = None
    if use_llm:
        try:
            data = ask(http, question, k, lookup, llm)
        except ApiError as exc:
            turn["error"] = str(exc)
    if data is None:                      # modo «solo recuperación» o el LLM ha fallado
        try:
            data = search(http, question, k, lookup)
        except ApiError as exc:
            turn["error"] = turn["error"] or str(exc)
            return turn
    turn.update(cited_units=data["cited_units"], hits=data["hits"], prompt=data.get("prompt", []))
    a = data.get("answer")
    if a is None:                         # respuesta de /search
        turn["t_retrieve"] = data["seconds_retrieve"]
        return turn
    turn.update(answer=a["text"], t_retrieve=a["seconds_retrieve"],
                citations=[citation_text(c) for c in a["citations"]],
                cited_labels=[c["label"] for c in a["citations"]],
                invalid=a["invalid_labels"], no_consta=a["no_consta"], mixed=a["mixed_no_consta"],
                t_generate=a["seconds_generate"], prompt_tokens=a["prompt_tokens"],
                completion_tokens=a["completion_tokens"])
    return turn
