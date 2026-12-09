"""Pruebas de pgstore.py y de la elección de almacén (Fase 3).

No necesitan Postgres: prueban las partes que no tocan la base (nombres de tabla,
conversión de metadatos de Chroma a filas, make_retriever). Que la búsqueda en
Postgres da lo mismo que NumPy lo comprueba "pgstore check" contra la base real.
"""

from __future__ import annotations

import pytest

from rag_normainst.pgstore import COLUMNS, meta_to_row, table_name
from rag_normainst.retrieve import make_retriever


def test_una_tabla_por_modelo():
    assert table_name("e5-base") == "chunks_e5_base"
    assert table_name("bge-m3") == "chunks_bge_m3"


def test_meta_to_row_deshace_las_limitaciones_de_chroma():
    meta = {"doc": "RITE", "version": "", "part": "RITE", "unit": "IT 1.1", "title": "T",
            "path": "A › B", "piece": 1, "pieces": 2, "page_start": -1, "page_end": 30,
            "has_table": False, "refs": "RITE:art-2,RITE:IT-1.2", "n_words": 120}
    row = dict(zip(COLUMNS, meta_to_row("RITE:IT-1.1#1", meta, "texto")))
    assert row["id"] == "RITE:IT-1.1#1" and row["text"] == "texto"
    assert row["version"] is None                     # "" -> NULL
    assert row["page_start"] is None                  # -1 -> NULL
    assert row["page_end"] == 30
    assert row["refs"] == ["RITE:art-2", "RITE:IT-1.2"]   # texto con comas -> array


def test_meta_to_row_sin_referencias_da_lista_vacia():
    meta = {"doc": "RITE", "unit": "Artículo 1", "refs": ""}
    assert dict(zip(COLUMNS, meta_to_row("RITE:art-1", meta, "t")))["refs"] == []


def test_make_retriever_rechaza_un_almacen_desconocido(monkeypatch):
    monkeypatch.setenv("VECTOR_STORE", "faiss")
    with pytest.raises(ValueError, match="VECTOR_STORE"):
        make_retriever(model=object())
