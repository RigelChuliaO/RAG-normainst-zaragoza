"""El port a LangChain debe recuperar EXACTAMENTE lo mismo que la Fase 1 (modelo falso)."""

from __future__ import annotations

import pytest

pytest.importorskip("langchain_core")
pytest.importorskip("langchain_chroma")
pytest.importorskip("chromadb")

from rag_normainst.langchain_port.retrieval import LCRetrieval  # noqa: E402
from rag_normainst.retrieve import Retriever  # noqa: E402
from rag_normainst.store import build_index  # noqa: E402
from test_retrieve import FakeModel, FakeTokenizer, _chunks  # noqa: E402


@pytest.fixture()
def index(tmp_path):
    model = FakeModel()
    build_index(_chunks(12), "e5-base", model, FakeTokenizer(), tmp_path)
    return tmp_path, model


def test_misma_recuperacion_que_la_fase_1(index):
    path, model = index
    pure = Retriever("e5-base", persist_dir=path, model=model)
    lc = LCRetrieval("e5-base", persist_dir=path, model=model)
    for q in ["texto del artículo 3", "¿qué dice el artículo 7?", "otra pregunta"]:
        assert [h.id for h in lc.search(q, 5)] == [h.id for h in pure.search(q, 5)]
        assert [h.id for h in lc.search_with_lookup(q, 5)] == [h.id for h in pure.search_with_lookup(q, 5)]


def test_puntuaciones_iguales_y_k_respetado(index):
    path, model = index
    pure = Retriever("e5-base", persist_dir=path, model=model)
    lc = LCRetrieval("e5-base", persist_dir=path, model=model)
    a, b = pure.search("texto del artículo 5", 5), lc.search("texto del artículo 5", 5)
    assert len(b) == 5
    assert max(abs(x.score - y.score) for x, y in zip(a, b)) < 1e-6


def test_la_busqueda_por_id_pone_primero_el_articulo_citado(index):
    path, model = index
    lc = LCRetrieval("e5-base", persist_dir=path, model=model)
    assert lc.search_with_lookup("¿Qué dice el artículo 9?", 5)[0].id == "RITE:art-9"


# --- paso 3: generación ---------------------------------------------------------

from types import SimpleNamespace  # noqa: E402

from langchain_core.documents import Document  # noqa: E402
from langchain_core.language_models.fake_chat_models import FakeListChatModel  # noqa: E402
from langchain_core.runnables import RunnableLambda  # noqa: E402

from rag_normainst.generate import build_messages  # noqa: E402
from rag_normainst.langchain_port.pipeline import PROMPT, build_chain  # noqa: E402
from rag_normainst.generate import format_context  # noqa: E402

DOCS = [Document(page_content=f"texto {i}", id=f"RITE:art-{i}",
                 metadata={"unit": f"Artículo {i}", "title": f"Título {i}", "page_start": i, "score": 0.9})
        for i in (1, 2, 3)]
HITS = [SimpleNamespace(id=d.id, unit=d.metadata["unit"], title=d.metadata["title"],
                        page_start=d.metadata["page_start"], text=d.page_content) for d in DOCS]


def test_el_prompt_de_langchain_es_identico_al_de_la_fase_1():
    """La trampa típica de la 2B: un prompt distinto. Aquí debe coincidir carácter a carácter."""
    q = "¿Qué dice el artículo 2?"
    lc = PROMPT.format_messages(context=format_context(HITS), question=q)
    pure = build_messages(q, HITS)
    assert [m.content for m in lc] == [m["content"] for m in pure]
    assert [m.type for m in lc] == ["system", "human"]


def test_la_cadena_devuelve_un_answer_con_citas_reales():
    llm = FakeListChatModel(responses=["Lo dice el artículo 2 [2]. Y [7]."])
    chain = build_chain(RunnableLambda(lambda q: DOCS), llm)
    a = chain.invoke("¿Qué dice el artículo 2?")
    assert a.retrieved_ids == ["RITE:art-1", "RITE:art-2", "RITE:art-3"]
    assert [c.id for c in a.citations] == ["RITE:art-2"] and a.invalid_labels == [7]
    assert not a.no_consta


def test_la_cadena_detecta_el_no_consta():
    chain = build_chain(RunnableLambda(lambda q: DOCS), FakeListChatModel(responses=["No consta en el RITE."]))
    a = chain.invoke("¿Sección de cable?")
    assert a.no_consta and a.citations == []
