"""answer(pregunta) -> Answer con una cadena LCEL de LangChain (Fase 2B).

Equivalencias con la Fase 1:
  CitedUnitRetriever (paso 2)          <- retrieve.py: search_with_lookup
  ChatPromptTemplate con SYSTEM_PROMPT <- generate.py: build_messages + format_context
  ChatOllama (temperatura 0, 4096)     <- generate.py: make_client + chat.completions
  to_answer (código propio)            <- generate.py: parse_citations, is_no_consta...

La cadena, leída de izquierda a derecha:
  pregunta -> {hits, question} -> + context -> + message (prompt | llm) -> Answer

Lo que LangChain NO hace y sigue haciendo tu código: traducir [n] a citas,
el «No consta» estricto y parar si el prompt llena la ventana del modelo.

Uso (con Ollama en marcha y el entorno activado):
  python -m rag_normainst.langchain_port.pipeline "¿Qué temperatura operativa se exige en invierno?"
  python -m rag_normainst.langchain_port.pipeline "¿Qué dice la IT 1.2.4.7.4?" --show-prompt
"""

from __future__ import annotations

import argparse
import time

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda, RunnableParallel, RunnablePassthrough

from rag_normainst.generate import (DEFAULT_LLM, NUM_CTX, SYSTEM_PROMPT, Answer, format_context,
                                    is_no_consta, mentions_no_consta, parse_citations, strip_thinking)
from rag_normainst.langchain_port.retrieval import LCRetrieval, doc_to_hit

# El MISMO prompt que la Fase 1: system = tus 6 reglas; user = fragmentos + pregunta.
# Ojo: en una plantilla de LangChain las llaves {} son huecos. SYSTEM_PROMPT no
# tiene llaves; si algún día las tuviera, habría que escribirlas dobles: {{ }}.
PROMPT = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_PROMPT),
    ("human", "FRAGMENTOS\n\n{context}\n\nPREGUNTA\n{question}"),
])


def make_llm(model: str = DEFAULT_LLM):
    """ChatOllama alineado con la Fase 1: temperatura 0 y la misma ventana."""
    from langchain_ollama import ChatOllama
    return ChatOllama(model=model, temperature=0, num_ctx=NUM_CTX)


def to_answer(x: dict) -> Answer:
    """Último eslabón (código propio): mensaje del modelo -> Answer con citas reales."""
    hits, msg = x["hits"], x["message"]
    text = strip_thinking(msg.content or "")
    citations, invalid = parse_citations(text, hits)
    usage = getattr(msg, "usage_metadata", None) or {}
    prompt_tokens = usage.get("input_tokens")
    if prompt_tokens is not None and prompt_tokens >= NUM_CTX - 64:
        raise RuntimeError(f"el prompt ocupa {prompt_tokens} tokens y la ventana es de {NUM_CTX}: "
                           "se ha truncado. Usa menos chunks (k) o amplía la ventana.")
    return Answer(question=x["question"], text=text, citations=citations,
                  retrieved_ids=[h.id for h in hits], invalid_labels=invalid,
                  no_consta=is_no_consta(text),
                  mixed_no_consta=mentions_no_consta(text) and not is_no_consta(text),
                  prompt_tokens=prompt_tokens, completion_tokens=usage.get("output_tokens"))


def build_chain(retriever, llm):
    """La cadena LCEL. `retriever` es cualquier Runnable que devuelva Documents."""
    to_hits = RunnableLambda(lambda q: [doc_to_hit(d) for d in retriever.invoke(q)])
    return (
        RunnableParallel(hits=to_hits, question=RunnablePassthrough())
        | RunnablePassthrough.assign(context=lambda x: format_context(x["hits"]))
        | RunnablePassthrough.assign(message=PROMPT | llm)
        | RunnableLambda(to_answer)
    )


class LCRAG:
    """Misma interfaz que rag_normainst.pipeline.RAG: answer(pregunta) -> Answer."""

    def __init__(self, llm: str = DEFAULT_LLM, k: int = 5, retrieval: LCRetrieval | None = None,
                 chat_model=None):
        self.retrieval = retrieval or LCRetrieval()
        self.k = k
        self.chain = build_chain(self.retrieval.retriever(k=k, lookup=True), chat_model or make_llm(llm))

    def answer(self, question: str) -> Answer:
        t0 = time.perf_counter()
        a = self.chain.invoke(question)
        # La cadena no separa los tiempos: se guarda el total como tiempo de generación.
        a.seconds_generate = time.perf_counter() - t0
        return a

    def prompt_messages(self, question: str):
        """El prompt REAL que se envía al modelo (para comprobarlo a ojo)."""
        hits = [doc_to_hit(d) for d in self.retrieval.retriever(k=self.k).invoke(question)]
        return PROMPT.format_messages(context=format_context(hits), question=question)


def main() -> None:
    from rag_normainst.pipeline import print_answer

    parser = argparse.ArgumentParser(description="RAG con LangChain (Fase 2B).")
    parser.add_argument("question")
    parser.add_argument("-k", type=int, default=5)
    parser.add_argument("--llm", default=DEFAULT_LLM)
    parser.add_argument("--show-prompt", action="store_true", help="imprime el prompt real y no llama al LLM")
    args = parser.parse_args()
    if args.show_prompt:
        rag = LCRAG(args.llm, args.k, chat_model=RunnableLambda(lambda _: None))
        for m in rag.prompt_messages(args.question):
            print(f"===== {m.type} =====\n{m.content}\n")
        return
    print_answer(LCRAG(args.llm, args.k).answer(args.question))


if __name__ == "__main__":
    main()
