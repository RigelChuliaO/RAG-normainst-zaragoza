"""Pruebas del contrato de Answer y Citation como modelos Pydantic (Fase 4).

Lo que se fija aquí es lo que la API y la interfaz dan por supuesto:
  - el JSON va y vuelve sin perder nada (citas anidadas incluidas);
  - un tipo incorrecto se rechaza al crear el objeto (un dataclass lo aceptaba);
  - una marca inválida [7] NO es un error de validación, es un dato;
  - las listas por defecto no se comparten entre objetos.
No necesitan el modelo de embeddings ni Ollama.
"""

import pytest
from pydantic import ValidationError

from rag_normainst.generate import Answer, Citation, parse_citations
from rag_normainst.retrieve import Hit


def make_answer() -> Answer:
    return Answer(
        question="¿Qué temperatura operativa se exige en invierno?",
        text="Entre 21 y 23 °C [1].",
        citations=[Citation(label=1, id="RITE:IT_1.1.4.1.2", unit="IT 1.1.4.1.2",
                            title="Temperatura operativa y humedad relativa", page=29)],
        retrieved_ids=["RITE:IT_1.1.4.1.2", "RITE:IT_1.1.4.1.1"],
        prompt_tokens=1200,
    )


def test_json_ida_y_vuelta():
    a = make_answer()
    b = Answer.model_validate_json(a.model_dump_json())
    assert b == a
    assert isinstance(b.citations[0], Citation)   # vuelve como objeto, no como dict


def test_tipo_incorrecto_se_rechaza():
    with pytest.raises(ValidationError) as exc:
        Citation(label=1, id="x", unit="IT 1", title="t", page="no es un número")
    assert exc.value.errors()[0]["loc"] == ("page",)


def test_citation_solo_con_nombre():
    # Un BaseModel no admite argumentos posicionales: por eso cambió parse_citations.
    with pytest.raises(TypeError):
        Citation(1, "x", "IT 1", "t", 3)


def test_marca_invalida_es_un_dato_no_un_error():
    hits = [Hit(id=f"c{i}", score=0.8, unit=f"IT {i}", title="t", page_start=i, text="...")
            for i in range(1, 6)]
    citations, invalid = parse_citations("Algo [2] y algo más [7].", hits)
    a = Answer(question="q", text="Algo [2] y algo más [7].",
               citations=citations, invalid_labels=invalid)
    assert [c.label for c in a.citations] == [2]
    assert a.invalid_labels == [7]


def test_listas_por_defecto_no_compartidas():
    a, b = Answer(question="a", text="x"), Answer(question="b", text="y")
    a.citations.append(Citation(label=1, id="x", unit="u", title="t", page=1))
    assert b.citations == []
