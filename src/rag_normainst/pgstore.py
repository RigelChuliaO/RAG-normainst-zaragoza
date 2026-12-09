"""Almacén vectorial en Postgres + pgvector (Fase 3): migración desde Chroma y búsqueda.

Qué hace:
  - migrate: copia los vectores de la colección de Chroma a la tabla chunks_<modelo>.
    No recalcula embeddings: así SOLO cambia el almacén y cualquier diferencia en
    los resultados es culpa del almacén, no del modelo.
  - PgRetriever: la misma interfaz que retrieve.Retriever (search, lookup_units,
    search_with_lookup), con búsqueda EXACTA en SQL (sin índice HNSW).
  - check: compara PgRetriever.search con la búsqueda exacta de NumPy sobre Chroma
    para todas las preguntas del golden set. Deben dar lo mismo.

Conexión: psycopg lee las variables estándar de libpq (PGHOST, PGPORT, PGUSER,
PGPASSWORD, PGDATABASE), las mismas que usa psql. En Docker las pone el compose
a partir del .env. El código no contiene ninguna contraseña.

Uso (dentro de Docker, con el servicio db en marcha):
  docker compose run --rm app python -m rag_normainst.pgstore migrate
  docker compose run --rm app python -m rag_normainst.pgstore check
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from rag_normainst.embeddings import DEFAULT_MODEL, MODELS
from rag_normainst.retrieve import BaseRetriever, Hit
from rag_normainst.store import DEFAULT_PERSIST_DIR, collection_name

# Columnas de la tabla, en el orden del INSERT. "embedding" se añade aparte.
COLUMNS = ["id", "doc", "version", "part", "unit", "title", "path", "piece", "pieces",
           "page_start", "page_end", "has_table", "refs", "n_words", "text"]

# Las columnas que hacen falta para construir un Hit.
HIT_COLUMNS = "id, unit, title, page_start, text"


def table_name(model_key: str) -> str:
    """Una tabla por modelo, como Chroma tenía una colección por modelo: chunks_e5_base."""
    return "chunks_" + model_key.replace("-", "_")


def connect():
    """Conexión con Postgres (datos de las variables PG*) que entiende el tipo vector."""
    import psycopg
    from pgvector.psycopg import register_vector

    conn = psycopg.connect()          # sin argumentos: host, usuario, clave... salen de PG*
    register_vector(conn)             # numpy.ndarray <-> vector de pgvector
    return conn


def create_table(conn, model_key: str) -> None:
    """Extensión y tabla, si no existen. vector(dim) rechaza vectores de otra dimensión."""
    from psycopg import sql

    spec = MODELS[model_key]
    conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
    # El nombre de una tabla no puede ir como parámetro (%s): se compone con
    # sql.Identifier, que lo escapa (nada de pegar texto en el SQL: inyección).
    conn.execute(sql.SQL("""
        CREATE TABLE IF NOT EXISTS {table} (
            id          text PRIMARY KEY,
            doc         text NOT NULL,
            version     text,
            part        text,
            unit        text NOT NULL,
            title       text,
            path        text,
            piece       int,
            pieces      int,
            page_start  int,
            page_end    int,
            has_table   boolean,
            refs        text[],
            n_words     int,
            text        text NOT NULL,
            embedding   vector({dim}) NOT NULL
        )""").format(table=sql.Identifier(table_name(model_key)), dim=sql.Literal(spec.dim)))
    # Sin índice HNSW a propósito: con unos cientos de filas, el escaneo completo es
    # exacto, determinista y tarda milisegundos. Con cientos de miles se añadiría:
    #   CREATE INDEX ON chunks_e5_base USING hnsw (embedding vector_cosine_ops);


def meta_to_row(cid: str, meta: dict, text: str) -> tuple:
    """Metadatos de Chroma -> fila de la tabla.

    Chroma no admite None ni listas: guardaba -1 sin página, "" sin versión y las
    referencias como texto separado por comas. En Postgres vuelven a ser NULL y array.
    """
    def page(v):
        return None if v is None or v < 0 else v

    return (cid, meta["doc"], meta.get("version") or None, meta.get("part"), meta["unit"],
            meta.get("title"), meta.get("path"), meta.get("piece"), meta.get("pieces"),
            page(meta.get("page_start")), page(meta.get("page_end")), meta.get("has_table"),
            [r for r in meta.get("refs", "").split(",") if r], meta.get("n_words"), text)


def migrate(model_key: str = DEFAULT_MODEL, persist_dir: Path = DEFAULT_PERSIST_DIR) -> int:
    """Copia la colección de Chroma a Postgres. Idempotente: vacía la tabla y la rellena."""
    import chromadb
    from psycopg import sql

    spec = MODELS[model_key]
    collection = chromadb.PersistentClient(path=str(persist_dir)).get_collection(collection_name(model_key))
    if collection.metadata.get("model") != spec.name:
        raise ValueError(f"la colección se creó con {collection.metadata.get('model')}, no con {spec.name}")
    data = collection.get(include=["embeddings", "documents", "metadatas"])
    rows = [meta_to_row(cid, meta, doc) + (np.asarray(vec, dtype=np.float32),)
            for cid, meta, doc, vec in zip(data["ids"], data["metadatas"], data["documents"], data["embeddings"])]

    table = sql.Identifier(table_name(model_key))
    insert = sql.SQL("INSERT INTO {table} ({cols}, embedding) VALUES ({vals})").format(
        table=table,
        cols=sql.SQL(", ").join(map(sql.Identifier, COLUMNS)),
        vals=sql.SQL(", ").join(sql.Placeholder() * (len(COLUMNS) + 1)))
    # "with conn" = una transacción: o se carga todo, o no cambia nada.
    with connect() as conn:
        create_table(conn, model_key)
        conn.execute(sql.SQL("TRUNCATE {table}").format(table=table))
        with conn.cursor() as cur:
            cur.executemany(insert, rows)
    return len(rows)


class PgRetriever(BaseRetriever):
    """Busca en Postgres. Misma interfaz que retrieve.Retriever (Chroma)."""

    def __init__(self, model_key: str = DEFAULT_MODEL, model=None):
        from psycopg import sql

        super().__init__(model_key, model)
        self.conn = connect()
        self.conn.autocommit = True        # solo lecturas: sin transacciones abiertas
        self.table = sql.Identifier(table_name(model_key))
        n = self.conn.execute(sql.SQL("SELECT count(*) FROM {t}").format(t=self.table)).fetchone()[0]
        if n == 0:
            raise ValueError(f"la tabla {table_name(model_key)} está vacía: ejecuta "
                             "'python -m rag_normainst.pgstore migrate'")

    def search(self, question: str, k: int = 5) -> list[Hit]:
        """Los k chunks más parecidos. Exacta: compara con todas las filas y ordena.

        <=> es la distancia coseno de pgvector; la similitud es 1 - distancia (como en Chroma).
        """
        from psycopg import sql

        qv = self.embed_query(question).astype(np.float32)
        query = sql.SQL(f"SELECT {HIT_COLUMNS}, 1 - (embedding <=> %(q)s) AS score "
                        "FROM {t} ORDER BY embedding <=> %(q)s LIMIT %(k)s").format(t=self.table)
        rows = self.conn.execute(query, {"q": qv, "k": k}).fetchall()
        return [Hit(cid, float(score), unit, title, page, text)
                for cid, unit, title, page, text, score in rows]

    def lookup_units(self, units: list[str]) -> list[Hit]:
        """Chunks de las unidades citadas, por metadato (un WHERE, no similitud)."""
        from psycopg import sql

        query = sql.SQL(f"SELECT {HIT_COLUMNS} FROM {{t}} WHERE unit = %s ORDER BY piece").format(t=self.table)
        hits: list[Hit] = []
        for unit in units:                     # en el orden en que los cita la pregunta
            for cid, u, title, page, text in self.conn.execute(query, (unit,)).fetchall():
                hits.append(Hit(cid, 1.0, u, title, page, text))
        return hits


def check(model_key: str, golden: Path, k: int = 5) -> bool:
    """¿Postgres devuelve lo mismo que la búsqueda exacta con NumPy sobre Chroma?"""
    from rag_normainst.retrieve import Retriever

    chroma = Retriever(model_key)
    pg = PgRetriever(model_key, model=chroma.model)     # el mismo modelo: se carga una vez
    questions = [json.loads(line)["question"] for line in golden.read_text(encoding="utf-8").splitlines() if line.strip()]
    same, max_diff = 0, 0.0
    for q in questions:
        a, b = chroma.search_numpy(q, k), pg.search(q, k)
        if [h.id for h in a] == [h.id for h in b]:
            same += 1
        else:
            print(f"  distinto: {q[:60]}\n    numpy: {[h.id for h in a]}\n    pg:    {[h.id for h in b]}")
        max_diff = max(max_diff, max(abs(x.score - y.score) for x, y in zip(a, b)))
    print(f"mismas listas: {same}/{len(questions)} · diferencia máxima de puntuación: {max_diff:.2e}")
    return same == len(questions)


def main() -> None:
    parser = argparse.ArgumentParser(description="Almacén en Postgres + pgvector: migrar y comprobar.")
    parser.add_argument("action", choices=["migrate", "check"])
    parser.add_argument("--model", choices=sorted(MODELS), default=DEFAULT_MODEL)
    parser.add_argument("--golden", type=Path, default=Path("eval/golden_set.jsonl"))
    args = parser.parse_args()
    if args.action == "migrate":
        print(f"migrados {migrate(args.model)} chunks a {table_name(args.model)}")
    else:
        raise SystemExit(0 if check(args.model, args.golden) else 1)


if __name__ == "__main__":
    main()
