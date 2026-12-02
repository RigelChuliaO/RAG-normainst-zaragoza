"""Recuperación con piezas de LangChain, conectada a TU índice de Chroma.

Equivalencias con la Fase 1:
  E5Embeddings (interfaz Embeddings)   <- embeddings.py: query_input / passage_input
  Chroma (langchain_chroma)            <- store.py: la misma colección rite_<modelo>
  CitedUnitRetriever (BaseRetriever)   <- retrieve.py: Retriever.search_with_lookup
  LCRetrieval                          <- adaptador para que run_eval lo use igual

Las tres trampas de los valores por defecto, y cómo se evitan aquí:
  1. Prefijos de e5: HuggingFaceEmbeddings no pone "query: "/"passage: ". Aquí
     los pone E5Embeddings (use_prefixes=False los quita, para medir el error).
  2. Distancia: el Chroma de LangChain crea colecciones con L2. Aquí se conecta
     a la colección ya creada por store.py, que mide coseno.
  3. k: as_retriever() devuelve 4 por defecto. Aquí k=5, como en pipeline.py.
"""

from __future__ import annotations

from pathlib import Path

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.retrievers import BaseRetriever

from rag_normainst.embeddings import DEFAULT_MODEL, MODELS
from rag_normainst.retrieve import Hit, cited_units
from rag_normainst.store import DEFAULT_PERSIST_DIR, collection_name


class E5Embeddings(Embeddings):
    """Tu modelo de embeddings detrás de la interfaz de LangChain (solo dos métodos)."""

    def __init__(self, model_key: str = DEFAULT_MODEL, model=None, use_prefixes: bool = True):
        self.spec = MODELS[model_key]
        self.use_prefixes = use_prefixes
        if model is None:
            from sentence_transformers import SentenceTransformer
            model = SentenceTransformer(self.spec.name, device="cpu")
        self.model = model

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        prefix = self.spec.passage_prefix if self.use_prefixes else ""
        vectors = self.model.encode([prefix + t for t in texts], normalize_embeddings=True)
        return [list(map(float, v)) for v in vectors]

    def embed_query(self, text: str) -> list[float]:
        prefix = self.spec.query_prefix if self.use_prefixes else ""
        return list(map(float, self.model.encode([prefix + text], normalize_embeddings=True)[0]))


def make_vectorstore(embeddings: E5Embeddings, model_key: str = DEFAULT_MODEL,
                     persist_dir: Path = DEFAULT_PERSIST_DIR):
    """El Chroma de LangChain apuntando a la colección que ya creó store.py."""
    import chromadb
    from langchain_chroma import Chroma

    client = chromadb.PersistentClient(path=str(persist_dir))
    name = collection_name(model_key)
    if name not in [c.name for c in client.list_collections()]:
        raise ValueError(f"no existe la colección {name}: indexa antes con rag_normainst.store")
    store = Chroma(client=client, collection_name=name, embedding_function=embeddings)
    indexed_with = (store._collection.metadata or {}).get("model")
    if indexed_with != embeddings.spec.name:
        raise ValueError(f"el índice se creó con {indexed_with}, no con {embeddings.spec.name}")
    return store


class CitedUnitRetriever(BaseRetriever):
    """Retriever de LangChain con tu regla: la IT o el artículo citado va primero, por id.

    LangChain no trae esto: los embeddings no entienden de códigos ("IT 1.2.4.7.4"),
    y sin esta regla q04 deja de encontrarse (se midió en la Fase 2: hit@5 0,86 -> 0,83).
    """

    vectorstore: object
    k: int = 5
    lookup: bool = True

    def _get_relevant_documents(self, query: str, *,
                                run_manager: CallbackManagerForRetrieverRun) -> list[Document]:
        exact: list[Document] = []
        if self.lookup:
            for unit in cited_units(query):
                got = self.vectorstore.get(where={"unit": unit}, include=["documents", "metadatas"])
                for cid, doc, meta in sorted(zip(got["ids"], got["documents"], got["metadatas"]),
                                             key=lambda x: x[2]["piece"]):
                    exact.append(Document(page_content=doc, metadata={**meta, "score": 1.0}, id=cid))
        seen = {d.id for d in exact}
        semantic = []
        # Con la colección en coseno, Chroma devuelve distancia = 1 - similitud.
        for doc, distance in self.vectorstore.similarity_search_with_score(query, k=self.k):
            if doc.id not in seen:
                doc.metadata = {**doc.metadata, "score": 1.0 - distance}
                semantic.append(doc)
        return (exact + semantic)[:max(self.k, len(exact))]


def doc_to_hit(d: Document) -> Hit:
    """Document de LangChain -> tu Hit, para reutilizar generate.py y la evaluación."""
    m = d.metadata
    return Hit(d.id, float(m.get("score", 0.0)), m["unit"], m["title"], m["page_start"], d.page_content)


class LCRetrieval:
    """Adaptador: misma forma que tu Retriever (search / search_with_lookup) para run_eval."""

    def __init__(self, model_key: str = DEFAULT_MODEL, persist_dir: Path = DEFAULT_PERSIST_DIR,
                 use_prefixes: bool = True, model=None):
        self.embeddings = E5Embeddings(model_key, model=model, use_prefixes=use_prefixes)
        self.vectorstore = make_vectorstore(self.embeddings, model_key, persist_dir)

    def retriever(self, k: int = 5, lookup: bool = True) -> CitedUnitRetriever:
        return CitedUnitRetriever(vectorstore=self.vectorstore, k=k, lookup=lookup)

    def search(self, question: str, k: int = 5) -> list[Hit]:
        return [doc_to_hit(d) for d in self.retriever(k, lookup=False).invoke(question)]

    def search_with_lookup(self, question: str, k: int = 5) -> list[Hit]:
        return [doc_to_hit(d) for d in self.retriever(k, lookup=True).invoke(question)]
