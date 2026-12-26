import functools
import importlib.util
import os
import random
import sys
import uuid

import psycopg
import pytest
from pgvector import Vector
from psycopg import sql
from psycopg.conninfo import make_conninfo

from kaprag.access.rules import DocumentAccess
from kaprag.chunking.base import Chunk
from kaprag.corpus import REPO_ROOT, Document
from kaprag.index import store
from kaprag.index.store import EMBEDDING_DIM, connect, ensure_schema, row_counts
from kaprag.retrieval import DEFAULT_HNSW_EF_SEARCH, SqlFilter, dense_search, fts_search

pytestmark = pytest.mark.db

# These tests are about storage and search, not roles: no restricted pages.
replace_document = functools.partial(store.replace_document, access=DocumentAccess())


@pytest.fixture
def conn():
    """A connection whose search_path points at a throwaway schema with fresh tables."""
    schema = f"kaprag_test_{uuid.uuid4().hex[:12]}"
    with connect(os.environ["DATABASE_URL"], create_extension=True) as c:
        c.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema)))
        c.execute(sql.SQL("SET search_path TO {}, public").format(sql.Identifier(schema)))
        c.commit()
        ensure_schema(c)
        try:
            yield c
        finally:
            c.rollback()
            c.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(schema)))
            c.commit()


@pytest.fixture
def empty_database():
    """The DSN of a new database without the pgvector extension, dropped afterwards."""
    name = f"kaprag_test_{uuid.uuid4().hex[:12]}"
    with psycopg.connect(os.environ["DATABASE_URL"], autocommit=True) as c:
        c.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(name)))
        try:
            yield make_conninfo(os.environ["DATABASE_URL"], dbname=name)
        finally:
            c.execute(sql.SQL("DROP DATABASE {} WITH (FORCE)").format(sql.Identifier(name)))


def test_build_index_sets_up_an_empty_database(empty_database, monkeypatch):
    path = REPO_ROOT / "scripts" / "build_index.py"
    spec = importlib.util.spec_from_file_location("build_index", path)
    build_index = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(build_index)
    monkeypatch.setenv("DATABASE_URL", empty_database)
    monkeypatch.setattr(build_index, "read_manifest", lambda path: [])  # schema step only
    monkeypatch.setattr(sys, "argv", ["build_index.py", "--variant", "fixed"])
    assert build_index.main() == 0
    with connect(empty_database) as c:
        assert row_counts(c, "fixed") == {}


def doc(doc_id: str) -> Document:
    bank, year = doc_id.split("-")
    return Document(doc_id, bank, int(year), "https://example.test", None, None, "")


def chunk(doc_id: str, ordinal: int, text: str, page: int = 1) -> Chunk:
    return Chunk(doc_id, ordinal, page, page + 1, "text", ("Bölüm",), text, 3)


def one_hot(i: int, weight: float = 1.0) -> list[float]:
    v = [0.0] * EMBEDDING_DIM
    v[i] = weight
    return v


def current_schema(conn) -> str:
    return conn.execute("SELECT current_schema()").fetchone()[0]


def test_schema_creation_is_idempotent_and_complete(conn):
    ensure_schema(conn)  # second time: no error
    schema = current_schema(conn)
    for table in ("chunks_fixed", "chunks_structure"):
        cols = dict(
            conn.execute(
                "SELECT column_name, is_generated FROM information_schema.columns"
                " WHERE table_schema = %s AND table_name = %s",
                (schema, table),
            ).fetchall()
        )
        assert set(cols) == {
            "chunk_id", "doc_id", "ordinal", "bank", "year", "page_start", "page_end",
            "section_path", "chunk_type", "access_roles", "text", "embedding", "tsv",
        }  # fmt: skip
        assert cols["tsv"] == "ALWAYS"
        indexes = " ".join(
            row[0]
            for row in conn.execute(
                "SELECT indexdef FROM pg_indexes WHERE schemaname = %s AND tablename = %s",
                (schema, table),
            ).fetchall()
        )
        assert "USING hnsw (embedding vector_cosine_ops)" in indexes
        assert "USING gin (tsv)" in indexes


def test_replace_document_replaces_only_that_document(conn):
    a, b = doc("akbank-2023"), doc("garanti-2023")
    replace_document(conn, "fixed", a, [chunk(a.doc_id, i, f"a{i}") for i in range(3)],
                     [one_hot(i) for i in range(3)])  # fmt: skip
    replace_document(conn, "fixed", b, [chunk(b.doc_id, i, f"b{i}") for i in range(2)],
                     [one_hot(i) for i in range(2)])  # fmt: skip
    assert row_counts(conn, "fixed") == {"akbank-2023": 3, "garanti-2023": 2}

    written = replace_document(conn, "fixed", a, [chunk(a.doc_id, 0, "new")], [one_hot(5)])
    assert written == 1
    assert row_counts(conn, "fixed") == {"akbank-2023": 1, "garanti-2023": 2}
    row = conn.execute(
        "SELECT chunk_id, bank, year, page_start, page_end, section_path, access_roles, text"
        " FROM chunks_fixed WHERE doc_id = 'akbank-2023'"
    ).fetchone()
    assert row == ("akbank-2023:fixed:0", "akbank", 2023, 1, 2, ["Bölüm"], ["public"], "new")
    assert row_counts(conn, "structure") == {}


def test_replace_document_rolls_back_on_error(conn):
    a = doc("akbank-2023")
    replace_document(conn, "fixed", a, [chunk(a.doc_id, 0, "keep")], [one_hot(0)])
    duplicate = [chunk(a.doc_id, 0, "x"), chunk(a.doc_id, 0, "y")]
    with pytest.raises(Exception, match="duplicate key"):
        replace_document(conn, "fixed", a, duplicate, [one_hot(0), one_hot(1)])
    assert conn.execute("SELECT text FROM chunks_fixed").fetchall() == [("keep",)]


def committed_counts(conn) -> dict[str, int]:
    """Row counts of chunks_fixed as seen from a second connection (committed data only)."""
    with connect(os.environ["DATABASE_URL"]) as other:
        other.execute(sql.SQL("SET search_path TO {}, public").format(sql.Identifier(
            current_schema(conn))))  # fmt: skip
        return row_counts(other, "fixed")


def test_each_document_is_committed_even_after_a_read_and_a_later_failure(conn):
    # The resume path of the build CLI: a read first, which leaves a transaction open.
    a, b = doc("akbank-2023"), doc("garanti-2023")
    assert row_counts(conn, "fixed") == {}
    replace_document(conn, "fixed", a, [chunk(a.doc_id, 0, "a")], [one_hot(0)])
    assert committed_counts(conn) == {"akbank-2023": 1}

    # A later document fails (here: inside the write) and the caller rolls back.
    with pytest.raises(Exception, match="duplicate key"):
        replace_document(
            conn, "fixed", b, [chunk(b.doc_id, 0, "x"), chunk(b.doc_id, 0, "y")],
            [one_hot(0), one_hot(1)],
        )  # fmt: skip
    conn.rollback()
    assert committed_counts(conn) == {"akbank-2023": 1}

    # A failure before the write (e.g. while embedding), after another read.
    row_counts(conn, "fixed")
    with pytest.raises(ValueError):
        replace_document(conn, "fixed", b, [chunk(b.doc_id, 0, "x")], [])
    conn.rollback()
    assert committed_counts(conn) == {"akbank-2023": 1}


def test_dense_search_ranks_by_cosine(conn):
    a = doc("akbank-2023")
    chunks = [chunk(a.doc_id, i, f"t{i}", page=i + 1) for i in range(3)]
    replace_document(conn, "structure", a, chunks, [one_hot(0), one_hot(1), one_hot(2)])
    query = one_hot(1, 0.8)
    query[2] = 0.6
    hits = dense_search(conn, "structure", query, k=2)
    assert [h.chunk_id for h in hits] == ["akbank-2023:structure:1", "akbank-2023:structure:2"]
    assert hits[0].score == pytest.approx(0.8, abs=1e-5)
    assert (hits[0].page_start, hits[0].page_end) == (2, 3)
    assert hits[0].section_path == ("Bölüm",)
    item = hits[0].to_retrieved_item()
    assert (item.doc, item.page_start, item.text) == ("akbank-2023", 2, "t1")


def test_fts_ranks_partial_matches_of_a_natural_question(conn):
    a = doc("akbank-2023")
    texts = [
        "Bankanın net kârı 2023 yılında yüzde 40 artarak 66 milyar TL oldu.",
        "Kredi kartı müşteri sayısı 2023 yılında arttı.",
        "Sürdürülebilirlik stratejimiz iklim riskini kapsar.",
    ]
    chunks = [chunk(a.doc_id, i, t) for i, t in enumerate(texts)]
    replace_document(conn, "fixed", a, chunks, [one_hot(i) for i in range(3)])

    hits = fts_search(conn, "fixed", "Akbank'ın 2023 yılı net kârı ne kadar oldu?", k=5)
    assert hits[0].text == texts[0]
    assert texts[2] not in [h.text for h in hits]  # no shared lexeme
    assert all(h.score > 0 for h in hits)
    assert hits == sorted(hits, key=lambda h: -h.score)


def test_fts_query_of_only_stop_words_returns_nothing(conn):
    a = doc("akbank-2023")
    replace_document(conn, "fixed", a, [chunk(a.doc_id, 0, "ve ile bu")], [one_hot(0)])
    assert fts_search(conn, "fixed", "ve ile bu", k=5) == []


def test_where_condition_applies_before_ranking(conn):
    a, b = doc("akbank-2023"), doc("garanti-2023")
    replace_document(conn, "fixed", a, [chunk(a.doc_id, 0, "net kâr")], [one_hot(0)])
    replace_document(conn, "fixed", b, [chunk(b.doc_id, 0, "net kâr arttı")], [one_hot(1)])
    where = sql.SQL("bank = {}").format(sql.Literal("akbank"))
    assert [h.doc_id for h in fts_search(conn, "fixed", "net kâr", where=where)] == ["akbank-2023"]
    assert [h.doc_id for h in dense_search(conn, "fixed", one_hot(1), where=where)] == [
        "akbank-2023"
    ]


def test_dense_search_returns_more_than_the_default_ef_search_on_autocommit(conn):
    # pgvector's HNSW scan yields at most `hnsw.ef_search` (default 40) rows; the raised
    # value must reach the query on a long-lived autocommit connection too.
    a = doc("akbank-2023")
    n = DEFAULT_HNSW_EF_SEARCH + 20
    chunks = [chunk(a.doc_id, i, f"t{i}") for i in range(n)]
    vectors = [one_hot(i % EMBEDDING_DIM, 1.0) for i in range(n)]
    for i, v in enumerate(vectors):
        v[(i + 1) % EMBEDDING_DIM] = 0.5
    replace_document(conn, "fixed", a, chunks, vectors)
    conn.commit()
    conn.autocommit = True
    conn.execute("SET enable_seqscan = off")  # force the HNSW index on this tiny table
    hits = dense_search(conn, "fixed", one_hot(0), k=n - 5)
    assert len(hits) == n - 5
    assert conn.execute("SHOW hnsw.ef_search").fetchone()[0] == str(DEFAULT_HNSW_EF_SEARCH)


def _filter_corpus(conn, rows_per_doc: int):
    """12 documents (4 banks x 3 years) of `rows_per_doc` chunks with seeded random
    unit vectors, so a document's chunks are scattered across the HNSW graph."""
    rng = random.Random(7)
    for bank in ("garanti", "akbank", "isbank", "yapikredi"):
        for year in (2023, 2024, 2025):
            d = doc(f"{bank}-{year}")
            chunks = [chunk(d.doc_id, i, f"net kâr {bank} {year} {i}") for i in range(rows_per_doc)]
            replace_document(conn, "structure", d, chunks, [random_unit(rng) for _ in chunks])
    conn.commit()
    conn.autocommit = True
    conn.execute("SET enable_seqscan = off")  # force the index paths on this small table


def random_unit(rng: random.Random) -> list[float]:
    v = [rng.gauss(0.0, 1.0) for _ in range(EMBEDDING_DIM)]
    norm = sum(x * x for x in v) ** 0.5
    return [x / norm for x in v]


def test_filtered_dense_search_returns_k_matching_rows_through_the_hnsw_index(conn):
    # One document in twelve passes the filter; the HNSW scan alone yields only
    # ef_search (40) candidates, about 3 of them matching, so without pgvector's
    # iterative scan the query would return far fewer than k rows.
    _filter_corpus(conn, rows_per_doc=40)
    where = SqlFilter().any_of("bank", ["akbank"]).any_of("year", [2024])
    query = random_unit(random.Random(99))
    plan = " ".join(
        row[0]
        for row in conn.execute(
            "EXPLAIN SELECT chunk_id FROM chunks_structure"
            " WHERE bank = ANY(%s) AND year = ANY(%s)"
            " ORDER BY embedding <=> %s, chunk_id LIMIT 30",
            (["akbank"], [2024], Vector(query)),
        ).fetchall()
    )
    assert "chunks_structure_embedding_hnsw" in plan

    # Set, not assumed: the default is off in pgvector 0.8 and strict_order in 1.0.
    conn.execute("SET hnsw.iterative_scan = off")
    conn.commit()
    hits = dense_search(conn, "structure", query, k=30, where=where)
    assert len(hits) == 30
    assert {h.doc_id for h in hits} == {"akbank-2024"}
    assert [h.score for h in hits] == sorted((h.score for h in hits), reverse=True)
    # transaction-local: the session is unchanged afterwards
    assert conn.execute("SHOW hnsw.iterative_scan").fetchone()[0] == "off"

    unfiltered = dense_search(conn, "structure", query, k=30)
    assert len(unfiltered) == 30 and len({h.doc_id for h in unfiltered}) > 1


def test_filtered_fts_search_returns_k_matching_rows(conn):
    _filter_corpus(conn, rows_per_doc=40)
    where = SqlFilter().any_of("bank", ["isbank", "garanti"]).any_of("year", [2025])
    hits = fts_search(conn, "structure", "net kâr", k=30, where=where)
    assert len(hits) == 30
    assert {h.doc_id for h in hits} <= {"isbank-2025", "garanti-2025"}


def test_filter_values_are_bound_not_interpolated(conn):
    _filter_corpus(conn, rows_per_doc=2)
    where = SqlFilter().any_of("bank", ["akbank' OR '1'='1"])
    assert dense_search(conn, "structure", one_hot(0), k=5, where=where) == []
    assert fts_search(conn, "structure", "net kâr", k=5, where=where) == []
