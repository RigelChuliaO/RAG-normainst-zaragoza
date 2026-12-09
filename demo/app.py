"""Demo de chat del RAG del RITE con Streamlit: pregunta, mira qué trozos encuentra y cómo responde.

Para qué sirve: ver por dentro lo que mide la evaluación. En cada respuesta se
enseñan los trozos recuperados (con su similitud y si el modelo los citó), el
prompt que se envía y los tiempos. El esquema de arriba numera los pasos, y
cada número corresponde a una parte de la respuesta.

Cómo funciona Streamlit (lo justo para leer este fichero):
  - El script ENTERO se vuelve a ejecutar de arriba abajo con cada interacción.
  - st.session_state guarda lo que debe sobrevivir a eso: el historial del chat.
  - @st.cache_resource carga una sola vez lo caro: el modelo e5 y el índice.

Uso (desde la raíz del repo, con el entorno activado y Ollama en marcha si
quieres respuestas del LLM; el modo «solo recuperación» no lo necesita):
  python -m pip install -e ".[demo]"
  set HF_HUB_OFFLINE=1
  streamlit run demo/app.py
"""

from __future__ import annotations

import time

import streamlit as st

from rag_normainst.generate import DEFAULT_LLM, NO_CONSTA, build_messages, generate, make_client
from rag_normainst.retrieve import BaseRetriever, cited_units, make_retriever

st.set_page_config(page_title="RAG del RITE · demo", layout="wide")

# --- El esquema del pipeline (SVG): cada número es una parte de la respuesta ---
PIPELINE_SVG = """
<svg viewBox="0 0 960 150" width="100%" role="img" aria-label="Pasos del RAG" style="max-width:960px;font-family:sans-serif">
  <defs><marker id="a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto">
    <path d="M0 0L10 5L0 10z" fill="#888"/></marker></defs>
  <g font-size="13" text-anchor="middle">
    <rect x="5" y="30" width="135" height="80" rx="10" fill="#EEF2F7" stroke="#8A9BB0"/>
    <text x="72" y="58" font-weight="bold" fill="#1F2D3D">① Pregunta</text>
    <text x="72" y="80" fill="#3B4A5C">la escribes tú</text>

    <rect x="165" y="30" width="145" height="80" rx="10" fill="#EEEDFE" stroke="#7F77DD"/>
    <text x="237" y="58" font-weight="bold" fill="#26215C">② Embedding</text>
    <text x="237" y="80" fill="#3C3489">e5: 768 números</text>
    <text x="237" y="98" fill="#3C3489">«query: …»</text>

    <rect x="335" y="30" width="165" height="80" rx="10" fill="#EEEDFE" stroke="#7F77DD"/>
    <text x="417" y="58" font-weight="bold" fill="#26215C">③ Búsqueda</text>
    <text x="417" y="80" fill="#3C3489">417 trozos del RITE</text>
    <text x="417" y="98" fill="#3C3489">los k más parecidos</text>

    <rect x="525" y="30" width="135" height="80" rx="10" fill="#E1F5EE" stroke="#1D9E75"/>
    <text x="592" y="58" font-weight="bold" fill="#04342C">④ Prompt</text>
    <text x="592" y="80" fill="#085041">6 reglas + trozos</text>
    <text x="592" y="98" fill="#085041">numerados [1]…[k]</text>

    <rect x="685" y="30" width="125" height="80" rx="10" fill="#FAECE7" stroke="#D85A30"/>
    <text x="747" y="58" font-weight="bold" fill="#4A1B0C">⑤ LLM local</text>
    <text x="747" y="80" fill="#712B13">qwen3 4B</text>
    <text x="747" y="98" fill="#712B13">en Ollama</text>

    <rect x="835" y="30" width="120" height="80" rx="10" fill="#EAF3DE" stroke="#639922"/>
    <text x="895" y="58" font-weight="bold" fill="#173404">⑥ Respuesta</text>
    <text x="895" y="80" fill="#27500A">[n] → artículo</text>
    <text x="895" y="98" fill="#27500A">o «No consta»</text>
  </g>
  <g stroke="#888" stroke-width="1.5">
    <line x1="140" y1="70" x2="163" y2="70" marker-end="url(#a)"/>
    <line x1="310" y1="70" x2="333" y2="70" marker-end="url(#a)"/>
    <line x1="500" y1="70" x2="523" y2="70" marker-end="url(#a)"/>
    <line x1="660" y1="70" x2="683" y2="70" marker-end="url(#a)"/>
    <line x1="810" y1="70" x2="833" y2="70" marker-end="url(#a)"/>
  </g>
  <text x="417" y="135" font-size="12" text-anchor="middle" fill="#888">si la pregunta cita «IT x.y.z» o «artículo N», ese trozo entra primero por su código</text>
</svg>
"""

EXAMPLES = [
    "¿Qué temperatura operativa se exige en invierno?",
    "¿Cada cuánto hay que revisar una caldera mural de gas en una vivienda?",
    "¿Qué dice la IT 1.2.4.7.4?",
    "¿Puedo instalar una caldera de carbón en una casa nueva?",
    "¿Qué sección mínima de cable debe tener el circuito de una vivienda?",
]


@st.cache_resource(show_spinner="Cargando el modelo de embeddings y el índice (solo la primera vez)…")
def load_retriever() -> BaseRetriever:
    return make_retriever()     # e5-base en CPU + Chroma o pgvector, según VECTOR_STORE


@st.cache_resource
def load_client():
    return make_client()        # cliente OpenAI contra Ollama (LLM_BASE_URL o http://localhost:11434/v1)


def ask(question: str, k: int, lookup: bool, use_llm: bool, llm: str) -> dict:
    """Ejecuta el RAG paso a paso y guarda TODO lo que se va a enseñar."""
    retriever = load_retriever()
    t0 = time.perf_counter()
    hits = retriever.search_with_lookup(question, k) if lookup else retriever.search(question, k)
    t_retrieve = time.perf_counter() - t0
    turn = {
        "question": question, "k": k, "lookup": lookup,
        "cited_units": cited_units(question) if lookup else [],
        "hits": [{"id": h.id, "score": h.score, "unit": h.unit, "title": h.title,
                  "page": h.page_start, "text": h.text} for h in hits],
        "prompt": build_messages(question, hits),
        "t_retrieve": t_retrieve, "answer": None, "error": None,
    }
    if use_llm:
        try:
            a = generate(question, hits, load_client(), llm)
            turn.update(answer=a.text, citations=[str(c) for c in a.citations],
                        cited_labels=[c.label for c in a.citations], invalid=a.invalid_labels,
                        no_consta=a.no_consta, mixed=a.mixed_no_consta, t_generate=a.seconds_generate,
                        prompt_tokens=a.prompt_tokens, completion_tokens=a.completion_tokens)
        except Exception as exc:     # Ollama apagado, modelo no descargado, prompt demasiado largo…
            turn["error"] = str(exc)
    return turn


def render_turn(turn: dict) -> None:
    """Dibuja una respuesta con sus pasos numerados como en el esquema."""
    with st.chat_message("user"):
        st.write(turn["question"])
    with st.chat_message("assistant"):
        # ⑥ La respuesta
        if turn["error"]:
            st.error(f"No se pudo generar la respuesta: {turn['error']}\n\n"
                     "¿Está Ollama en marcha? Los trozos recuperados se ven igualmente abajo.")
        elif turn["answer"] is None:
            st.info("Modo «solo recuperación»: no se ha llamado al LLM. Mira abajo qué trozos encontró la búsqueda.")
        else:
            st.markdown("**⑥ Respuesta**")
            st.markdown(turn["answer"])
            if turn["citations"]:
                st.caption("Fuentes (las construye el código a partir de las marcas [n], no el modelo):")
                for c in turn["citations"]:
                    st.caption(f"• {c}")
            if turn["no_consta"]:
                st.warning("El modelo dice que el RITE no lo recoge en los trozos que recibió (regla 3 del prompt).")
            if turn.get("mixed"):
                st.warning("Respuesta mixta: responde y además añade «No consta» (un defecto medido en la Fase 2).")
            if turn.get("invalid"):
                st.error(f"El modelo citó fragmentos que no existen: {turn['invalid']}")
            if not turn["citations"] and not turn["no_consta"]:
                st.warning("Respuesta sin ninguna cita: no se puede comprobar.")

        # Tiempos
        cols = st.columns(4)
        cols[0].metric("③ Búsqueda", f"{turn['t_retrieve']*1000:.0f} ms")
        if turn.get("t_generate") is not None:
            cols[1].metric("⑤ LLM", f"{turn['t_generate']:.1f} s")
            cols[2].metric("Tokens del prompt", turn.get("prompt_tokens") or "—")
            cols[3].metric("Tokens de la respuesta", turn.get("completion_tokens") or "—")

        # ③ Los trozos recuperados
        cited = set(turn.get("cited_labels") or [])
        with st.expander(f"③ Trozos recuperados ({len(turn['hits'])}): qué ha encontrado la búsqueda", expanded=True):
            if turn["cited_units"]:
                st.caption(f"La pregunta cita {', '.join(turn['cited_units'])}: ese trozo entra primero por su código (similitud 1,00).")
            st.caption("La barra es la similitud coseno entre tu pregunta y el trozo (1 = idéntico). "
                       "En verde, los que el modelo ha citado en la respuesta.")
            for n, h in enumerate(turn["hits"], start=1):
                c1, c2, c3 = st.columns([1, 3, 6])
                c1.markdown(f"**[{n}]**" + ("  \n:green[citado]" if n in cited else ""))
                c2.progress(min(max(h["score"], 0.0), 1.0), text=f"similitud {h['score']:.3f}")
                c3.markdown(f"**{h['unit']}**. {h['title']} · pág. {h['page']}  \n`{h['id']}`")
                with st.expander(f"Ver el texto de [{n}]"):
                    st.text(h["text"])

        # ④ El prompt
        with st.expander("④ El prompt que se envía al modelo (exactamente esto, nada más)"):
            for m in turn["prompt"]:
                st.markdown(f"**{m['role']}**")
                st.code(m["content"], language=None)


# ------------------------------ La página ------------------------------

st.title("RAG del RITE · ¿cómo responde por dentro?")
st.caption("Pregunta sobre el Reglamento de Instalaciones Térmicas en los Edificios y mira cada paso.")
st.markdown(PIPELINE_SVG, unsafe_allow_html=True)

with st.sidebar:
    st.header("Ajustes")
    use_llm = st.toggle("Generar respuesta con el LLM", value=True,
                        help="Apágalo para ver solo la búsqueda: es instantáneo y no necesita Ollama.")
    k = st.slider("k: cuántos trozos se pasan al modelo", 1, 10, 5,
                  help="La evaluación usa k = 5. Más trozos = prompt más largo y más lento.")
    lookup = st.toggle("Búsqueda por id de «IT x.y.z» y «artículo N»", value=True,
                       help="Sin ella, «¿Qué dice la IT 1.2.4.7.4?» no se encuentra (q04 de la evaluación).")
    llm = st.text_input("Modelo de Ollama", value=DEFAULT_LLM)
    st.divider()
    st.subheader("Preguntas de ejemplo")
    st.caption("Las dos últimas son trampas medidas en la Fase 2: brecha de vocabulario y pregunta sin respuesta.")
    for ex in EXAMPLES:
        if st.button(ex, use_container_width=True):
            st.session_state.pending = ex
    st.divider()
    if st.button("Borrar la conversación", use_container_width=True):
        st.session_state.turns = []

st.session_state.setdefault("turns", [])
for turn in st.session_state.turns:
    render_turn(turn)

question = st.chat_input("Escribe tu pregunta sobre el RITE…") or st.session_state.pop("pending", None)
if question:
    with st.spinner("Buscando en el RITE…" + (" y esperando al LLM (10-20 s)…" if use_llm else "")):
        turn = ask(question, k, lookup, use_llm, llm)
    st.session_state.turns.append(turn)
    render_turn(turn)
