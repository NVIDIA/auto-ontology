# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Postgres + pgvector vector store for the data and semantic layers.

Backed by :class:`langchain_postgres.PGVectorStore` (the v2 vector store API).
Records are carried as :class:`langchain_core.documents.Document` objects
throughout. Per-database identification is stored in a real ``database_name``
column so it can be used as a delete/search filter.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import os
import threading
import time
import uuid
from typing import Any, Iterable, Optional

import psycopg
from psycopg import sql
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_postgres import Column, PGEngine, PGVectorStore

logger = logging.getLogger(__name__)

_DATABASE_METADATA_COLUMN = "database_name"
_LABEL_METADATA_COLUMN = "label"
#: ``PGVectorStore``'s default, which ``_get_store`` does not override.
_CONTENT_COLUMN = "content"

#: Namespace for row ids derived from a record's own ``id``. Fixed, so the same
#: record maps to the same row on every run.
_ROW_ID_NAMESPACE = uuid.UUID("6f1d3c52-8e0a-4b7e-9a51-2c4f0d7b9e13")


#: Prefix of the reserved ``database_name`` a refresh's rows carry until they are
#: published. Readers filter on a real database name, so rows under this one are
#: invisible to them; publishing is a rename, not a copy. The name is
#: ``~pending~<epoch>~<database tag>~<token>``: the epoch lets a later run sweep
#: what a killed run left behind, the tag lets a delete of that database find its
#: in-flight rows, and the whole stays inside the column's ``VARCHAR(100)``.
_PENDING_PREFIX = "~pending~"

#: Per-database counter of refresh attempts, in the collection's schema. See
#: :meth:`PostgresVDB.begin_attempt`.
_ATTEMPTS_TABLE = "ingest_attempts"


def _database_tag(database_name: str) -> str:
    """A short, ``LIKE``-safe tag naming *database_name* inside a pending name."""
    return hashlib.sha256(database_name.encode()).hexdigest()[:10]


def _pending_pattern(database_name: str) -> str:
    """The ``LIKE`` pattern matching every pending name made for *database_name*."""
    return f"{_PENDING_PREFIX}%~{_database_tag(database_name)}~%"


def new_pending_name(database_name: str) -> str:
    """A fresh reserved ``database_name`` for one refresh's unpublished rows."""
    tag = _database_tag(database_name)
    return f"{_PENDING_PREFIX}{int(time.time())}~{tag}~{uuid.uuid4().hex[:12]}"


def _hide_pending(where: dict[str, Any] | None) -> dict[str, Any] | None:
    """*where*, narrowed so a search never returns an unpublished refresh's rows.

    Applied to every filter, including one that names a database: an equality
    match excludes pending rows by itself, but ``{"$ne": ...}`` or ``{"$nin":
    ...}`` would match them, and the extra clause changes nothing for a real
    database name. A row with no database at all is kept: ``NOT LIKE`` alone
    would drop it, since it is NULL, not false.
    """
    visible: dict[str, Any] = {
        "$or": [
            {_DATABASE_METADATA_COLUMN: {"$exists": False}},
            {
                "$not": {
                    _DATABASE_METADATA_COLUMN: {"$like": f"{_PENDING_PREFIX}%"},
                }
            },
        ]
    }
    if not where:
        return visible
    return {"$and": [{key: value} for key, value in where.items()] + [visible]}


def _row_id(metadata: dict[str, Any]) -> str | None:
    """The row id for a record, or ``None`` to let the store pick one.

    Hashed exactly as given. ``'turn-1'`` and ``' turn-1'`` are two ids as far
    as every other reader of this metadata is concerned, and folding them
    together here would have the second write replace the first row outright.
    An id that is only whitespace is no id, and the store picks instead.
    """
    record_id = str(metadata.get("id") or "")
    if not record_id.strip():
        return None
    return str(uuid.uuid5(_ROW_ID_NAMESPACE, record_id))


class _UnusableEmbeddings(Embeddings):
    """Placeholder used when no query-side embedder is supplied.

    Ingestion via :meth:`PGVectorStore.add_embeddings` does not call this — it
    only fires if someone tries to run :meth:`PostgresVDB.retrieval` without
    passing an ``embeddings`` instance to the constructor.
    """

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        raise RuntimeError(
            "PostgresVDB has no embeddings function configured. "
            "Pass `embeddings=<Embeddings>` to the constructor to enable retrieval."
        )

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


def _flatten(records: Iterable) -> Iterable[dict]:
    """Yield record dicts from a possibly-nested list of records."""
    for item in records:
        if isinstance(item, dict):
            yield item
        elif isinstance(item, list):
            yield from _flatten(item)


def _to_async_url(url: str) -> str:
    """Convert a libpq-style URL to an async-SQLAlchemy URL for ``PGEngine``."""
    if "+asyncpg" in url or "+psycopg" in url:
        return url
    if url.startswith("postgresql://"):
        return url.replace("postgresql://", "postgresql+asyncpg://", 1)
    if url.startswith("postgres://"):
        return url.replace("postgres://", "postgresql+asyncpg://", 1)
    return url


def _instrument_engine(engine: PGEngine) -> None:
    """Time every SQL statement this engine executes.

    Attached to ``sync_engine`` because that is where SQLAlchemy emits events
    even for an async engine.
    """
    try:
        from sqlalchemy import event

        target = getattr(engine, "_pool", None) or getattr(engine, "_engine", None)
        sync_engine = getattr(target, "sync_engine", None) or target
        if sync_engine is None:
            return

        # The connection, cursor, bind parameters and execution context are
        # typed ``Any``: they are DBAPI and SQLAlchemy internals whose concrete
        # types vary by dialect, and the timestamp below is stashed on the
        # context as a private attribute, which a precise type would reject.
        @event.listens_for(sync_engine, "before_cursor_execute")
        def _before(
            conn: Any,
            cursor: Any,
            statement: str,
            parameters: Any,
            context: Any,
            executemany: bool,
        ) -> None:
            context._auto_ontology_started = time.perf_counter()

        @event.listens_for(sync_engine, "after_cursor_execute")
        def _after(
            conn: Any,
            cursor: Any,
            statement: str,
            parameters: Any,
            context: Any,
            executemany: bool,
        ) -> None:
            started = getattr(context, "_auto_ontology_started", None)
            if started is None:
                return
            elapsed = time.perf_counter() - started
            # Logged, not accumulated. A running total would need a lock on
            # every statement, and the total is not the useful number anyway:
            # per-statement duration is the only figure that is attributable.
            # A caller cannot subtract "SQL time during my window" from its own
            # wall time: the statements run on a shared event-loop thread, so
            # that window also contains every concurrent caller's queries and
            # over-counts by roughly the concurrency level.
            logger.debug("vdb.sql %.4fs", elapsed)
    except Exception:  # pragma: no cover - instrumentation must never break I/O
        logger.debug("Could not instrument VDB engine timing", exc_info=True)


def _pool_status(engine: PGEngine) -> str:
    """One-line pool occupancy, or '?' when it cannot be read."""
    try:
        target = getattr(engine, "_pool", None) or getattr(engine, "_engine", None)
        sync_engine = getattr(target, "sync_engine", None) or target
        return sync_engine.pool.status()
    except Exception:  # pragma: no cover - status is diagnostic, never load-bearing
        logger.debug("Could not read VDB pool status", exc_info=True)
        return "?"


class PostgresVDB:
    """Vector store backed by Postgres + pgvector via LangChain v2.

    Each record becomes a :class:`Document` whose ``page_content`` is
    the searchable text and whose ``metadata`` carries the original record
    metadata plus ``document_type``. Embeddings produced upstream by the NIM
    pipeline are bulk-loaded into PGVectorStore via ``add_embeddings`` so we
    don't re-run the embedder on the write path.

    The metadata field ``database_name`` is promoted to a real column on the
    underlying table so it can be used as a filter for bulk deletes and
    similarity searches.
    """

    # Tells upstream ``search_semantic_index`` to build per-query metadata
    # filters as a flat ``{column: value | [values]}`` mapping instead of a
    # SQL ``LIKE`` predicate over the JSON metadata column. The dict is fed
    # straight into ``PGVectorStore.similarity_search_with_score_by_vector``.
    metadata_filter_format = "dict"

    def __init__(self, *, reset: bool = False, **kwargs: Any) -> None:
        connection_string = kwargs.get("connection_string")
        if not connection_string:
            raise ValueError(
                "PostgresVDB requires a 'connection_string' kwarg "
                "(e.g. postgresql://user:pass@host:5432/dbname)."
            )
        self.connection_string: str = connection_string

        self.collection_name: str = kwargs.get(
            "collection_name", kwargs.get("index_name", "data_objects_layer")
        )
        self.schema_name: str = kwargs.get("schema_name", "public")
        self.embeddings: Embeddings = kwargs.get("embeddings") or _UnusableEmbeddings()

        self._engine: Optional[PGEngine] = None
        self._store: Optional[PGVectorStore] = None
        self.vector_size: Optional[int] = kwargs.get("vector_size", 2048)
        # Resetting the database embeddings prior to ingestion
        # In order to support without recreate:
        # 1. The ingestion should return which tables/columns were added/updated/deleted
        # 2. The implemtation should support be fault tolerant and support incremental ingestion, which is challenging.
        self.database_name = kwargs.get("database_name")
        if self.database_name and reset:
            ids = self.delete_by_database(self.database_name)
            logger.info(
                "PostgresVDB.delete_by_database: deleted %d rows for database %s",
                len(ids),
                self.database_name,
            )

    # ------------------------------------------------------------------
    # Engine / store lifecycle
    # ------------------------------------------------------------------

    def _get_engine(self) -> PGEngine:
        if self._engine is None:
            # from_connection_string forwards **kwargs to create_async_engine.
            # Passing none leaves SQLAlchemy's default pool_size=5, the ceiling
            # every concurrent retrieval shares: at 12 concurrent questions a
            # small share of retrievals found it full. Raising it did not move
            # wall clock -- the queries were not what those callers were waiting
            # on -- so the default is set to clear the ceiling, not for headroom
            # nothing used.
            #
            # Budget connections before raising these. Auto Ontology opens two of these
            # stores (data and semantic), each able to reach
            # pool_size + max_overflow, and the catalog pool in auto_ontology.dal.session
            # is separate and not covered by AUTO_ONTOLOGY_PG_POOL_SIZE.
            self._engine = PGEngine.from_connection_string(
                _to_async_url(self.connection_string),
                pool_size=int(os.environ.get("AUTO_ONTOLOGY_VDB_POOL_SIZE", "10")),
                max_overflow=int(
                    os.environ.get("AUTO_ONTOLOGY_VDB_MAX_OVERFLOW", "10")
                ),
                pool_pre_ping=True,
            )
            _instrument_engine(self._engine)
        return self._engine

    def _table_exists(self) -> bool:
        with psycopg.connect(self.connection_string) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT 1
                    FROM information_schema.tables
                    WHERE table_schema = %s AND table_name = %s
                    """,
                    (self.schema_name, self.collection_name),
                )
                return cur.fetchone() is not None

    def _ensure_schema(self) -> None:
        """Create the target schema if it doesn't exist.

        ``init_vectorstore_table`` creates the table (and the pgvector
        extension) but not its containing schema, so it must exist first.
        """
        with psycopg.connect(self.connection_string) as conn:
            with conn.cursor() as cur:
                # `schema_name` is internal config (defaults to 'public');
                # psycopg can't parameterise identifiers, so it's interpolated
                # via the identifier-safe quote. Not user input.
                cur.execute(
                    sql.SQL("CREATE SCHEMA IF NOT EXISTS {}").format(
                        sql.Identifier(self.schema_name)
                    )
                )
            conn.commit()

    def _get_store(self) -> Optional[PGVectorStore]:
        """Return the vector store, creating the table on first write.

        If the table doesn't exist and ``vector_size`` is not provided (e.g.
        on read paths), returns ``None`` so callers can short-circuit.
        """
        if self._store is not None:
            return self._store

        engine = self._get_engine()
        if not self._table_exists():
            self._ensure_schema()
            engine.init_vectorstore_table(
                table_name=self.collection_name,
                vector_size=self.vector_size,
                schema_name=self.schema_name,
                metadata_columns=[
                    Column(_DATABASE_METADATA_COLUMN, "VARCHAR(100)", nullable=True),
                    Column(_LABEL_METADATA_COLUMN, "VARCHAR(100)", nullable=True),
                ],
            )
            self._create_vector_index()

        self._store = PGVectorStore.create_sync(
            engine=engine,
            embedding_service=self.embeddings,
            table_name=self.collection_name,
            schema_name=self.schema_name,
            metadata_columns=[_DATABASE_METADATA_COLUMN, _LABEL_METADATA_COLUMN],
        )
        return self._store

    def _create_vector_index(self) -> None:
        """Convert the embedding column to ``halfvec`` and index it with HNSW.

        Without an index every similarity search is a sequential scan over the
        whole collection -- measured at 175ms against 0.36ms indexed on 51,200
        rows, and it degrades linearly from there.

        **The column has to become ``halfvec`` for the index to be reachable**,
        which is not obvious and is worth the ALTER. pgvector caps HNSW at 2000
        dimensions for ``vector`` and the embedding model emits 2048, so the
        only index that can be built over a ``vector(2048)`` column is one over
        a cast expression -- and an expression index is matched *syntactically*,
        so it serves ``embedding::halfvec(2048) <=> $1`` and not the plain
        ``embedding <=> $1`` that ``PGVectorStore`` generates. Postgres then
        silently plans a sequential scan and nothing reports it. Typing the
        column ``halfvec`` instead lets a plain index serve the query the store
        actually writes: the *parameter* is cast (``embedding <=> ($1)::halfvec``),
        which costs nothing, rather than the indexed column.

        The tradeoff is that stored vectors are float16 rather than float32.
        Cosine ranking over 2048 dimensions tolerates that -- it is the same
        approximation the index itself would apply -- but it is a real precision
        change, not just an index.

        Best-effort: a failure here costs latency, not correctness, so it is
        logged and the store still works.
        """
        qualified = sql.Identifier(self.schema_name, self.collection_name)
        index_name = sql.Identifier(f"ix_hnsw_{self.collection_name}_embedding")
        try:
            with psycopg.connect(self.connection_string) as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        sql.SQL(
                            "ALTER TABLE {table} "
                            "ALTER COLUMN embedding TYPE halfvec({dim})"
                        ).format(
                            table=qualified,
                            dim=sql.Literal(self.vector_size),
                        )
                    )
                    cur.execute(
                        sql.SQL(
                            "CREATE INDEX IF NOT EXISTS {name} ON {table} "
                            "USING hnsw (embedding halfvec_cosine_ops)"
                        ).format(name=index_name, table=qualified)
                    )
                conn.commit()
        except Exception:
            logger.warning(
                "PostgresVDB: could not build the HNSW index on %s.%s; "
                "similarity search will fall back to a sequential scan",
                self.schema_name,
                self.collection_name,
                exc_info=True,
            )

    def create_index(self, **kwargs: Any) -> str:
        """Ensure the pgvector extension and underlying table exist."""
        self._get_store()
        return self.collection_name

    # ------------------------------------------------------------------
    # Read / write
    # ------------------------------------------------------------------

    def write_to_index(
        self,
        records: list,
        batch_size: int = 500,
        *,
        upsert: bool = False,
        database_name: str | None = None,
        **kwargs: Any,
    ) -> int:
        """Bulk-insert records, returning the number of rows written.

        *database_name*, when given, replaces each row's ``database_name`` -- how
        a refresh writes under a pending name (see :func:`new_pending_name`).

        With *upsert*, each row's id is derived from its metadata ``id``, so
        writing a record again replaces its vector rather than adding a copy
        beside it. Off by default: it relies on that ``id`` naming one row.
        """
        documents: list[Document] = []
        embeddings: list[list[float]] = []
        skipped = 0

        for record in _flatten(records):
            metadata = record.get("metadata") or {}
            embedding = metadata.get("embedding")
            text = (
                record.get("text") or record.get("content") or metadata.get("content")
            )
            if not embedding:
                skipped += 1
                continue

            doc_metadata = {
                "document_type": record.get("document_type"),
                **{k: v for k, v in metadata.items() if k != "embedding"},
            }
            if database_name is not None:
                doc_metadata[_DATABASE_METADATA_COLUMN] = database_name
            documents.append(Document(page_content=text, metadata=doc_metadata))
            embeddings.append([float(v) for v in embedding])

        if not documents:
            logger.info(
                "PostgresVDB.write_to_index: no rows to insert (skipped %d)", skipped
            )
            return 0

        store = self._get_store()
        assert store is not None  # vector_size was provided

        inserted = 0
        for start in range(0, len(documents), batch_size):
            chunk_docs = documents[start : start + batch_size]
            chunk_embs = embeddings[start : start + batch_size]
            store.add_embeddings(
                texts=[d.page_content for d in chunk_docs],
                embeddings=chunk_embs,
                metadatas=[d.metadata for d in chunk_docs],
                ids=[_row_id(d.metadata) for d in chunk_docs] if upsert else None,
            )
            inserted += len(chunk_docs)

        logger.info(
            "PostgresVDB.write_to_index: inserted %d rows into %s (skipped %d)",
            inserted,
            self.collection_name,
            skipped,
        )
        return inserted

    def delete_by_database(self, database_name: str) -> list[str]:
        """Delete all rows whose ``database_name`` column matches ``database_name``.

        Returns the list of deleted row IDs (empty if the table doesn't exist
        or no rows match).
        """
        store = self._get_store()
        if store is None:
            logger.info(
                "PostgresVDB.delete_by_database: collection %s not found, "
                "nothing to delete",
                self.collection_name,
            )
            return []

        filter: dict[str, Any] = {
            _DATABASE_METADATA_COLUMN: database_name,
        }

        # A refresh of this database may be running right now. Cancel it first:
        # its attempt is superseded, so it cannot publish and bring the deleted
        # catalog back, and the rows it has staged are removed.
        self._cancel_refreshes(database_name)

        existing = store.get(
            where=filter,
            include=[],
        )
        ids = list(existing.get("ids", []) or [])
        if not ids:
            return []

        store.delete(filter=filter)
        return ids

    def _lock_key(self, database_name: str) -> str:
        """The advisory-lock key shared by everything that decides what is live.

        Attempt numbering, publishing and cancelling a refresh all take it, so
        none of them can interleave with another for the same database.
        """
        return f"{self.collection_name}:{database_name}"

    def _attempts_table_exists(self, cur: psycopg.Cursor) -> bool:
        cur.execute(
            "SELECT to_regclass(%s) IS NOT NULL",
            (f"{self.schema_name}.{_ATTEMPTS_TABLE}",),
        )
        return bool(cur.fetchone()[0])

    def _cancel_refreshes(self, database_name: str) -> int:
        """Supersede every running refresh of *database_name* and drop its rows.

        Removing the staged rows alone is not enough: a refresh that has its
        attempt number but has not written a chunk yet has none to remove, and
        would stage and publish after the delete. Bumping the counter makes it
        superseded, so its publish fails. The lock is the one publishing holds,
        so a publish is either finished before this, or sees the new number.
        """
        with psycopg.connect(self.connection_string) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT pg_advisory_xact_lock(hashtext(%s))",
                    (self._lock_key(database_name),),
                )
                if self._attempts_table_exists(cur):
                    cur.execute(
                        sql.SQL(
                            "UPDATE {t} SET latest = latest + 1"
                            " WHERE collection = %s AND database_name = %s"
                        ).format(t=self._attempts_table()),
                        (self.collection_name, database_name),
                    )
                cur.execute(
                    sql.SQL("DELETE FROM {t} WHERE {c} LIKE %s").format(
                        t=sql.Identifier(self.schema_name, self.collection_name),
                        c=sql.Identifier(_DATABASE_METADATA_COLUMN),
                    ),
                    (_pending_pattern(database_name),),
                )
                return cur.rowcount

    def delete_all(self) -> int:
        """Delete every row in the collection.

        Returns the number of rows deleted (``0`` when the collection table
        doesn't exist yet).
        """
        # Every running refresh in the collection is superseded first, so none can
        # publish a catalog that was just reset. Before the table check: a refresh
        # can hold a number before the first row it writes creates the table.
        with psycopg.connect(self.connection_string) as conn:
            with conn.cursor() as cur:
                if self._attempts_table_exists(cur):
                    cur.execute(
                        sql.SQL(
                            "UPDATE {t} SET latest = latest + 1 WHERE collection = %s"
                        ).format(t=self._attempts_table()),
                        (self.collection_name,),
                    )

        if not self._table_exists():
            logger.info(
                "PostgresVDB.delete_all: collection %s not found, nothing to delete",
                self.collection_name,
            )
            return 0

        with psycopg.connect(self.connection_string) as conn:
            with conn.cursor() as cur:
                # `schema_name`/`collection_name` are internal config; psycopg
                # can't parameterise identifiers, so they're composed via the
                # identifier-safe API. Not user input.
                cur.execute(
                    sql.SQL("DELETE FROM {table}").format(
                        table=sql.Identifier(self.schema_name, self.collection_name)
                    )
                )
                deleted = cur.rowcount

        logger.info(
            "PostgresVDB.delete_all: deleted %d rows from %s",
            deleted,
            self.collection_name,
        )
        return deleted

    def delete_by_id(self, node_id: str) -> int:
        """Delete every row whose metadata ``id`` matches ``node_id``.

        ``id`` lives in the JSONB ``langchain_metadata`` column (it is not
        a promoted real column — only ``database_name`` and ``label`` are),
        so the match goes through ``langchain_metadata ->> 'id'`` rather
        than the typed-filter path used by :meth:`delete_by_database`.
        Going through ``PGVectorStore.delete(filter=...)`` would be a
        no-op for this case because the dict-format filter only resolves
        declared metadata columns.

        Returns the number of rows deleted (``0`` when the collection
        table doesn't exist yet or nothing matched).
        """
        if not self._table_exists():
            logger.info(
                "PostgresVDB.delete_by_id: collection %s not found, nothing to delete",
                self.collection_name,
            )
            return 0

        with psycopg.connect(self.connection_string) as conn:
            with conn.cursor() as cur:
                # `schema_name`/`collection_name` are internal config; psycopg
                # can't parameterise identifiers, so they're composed via the
                # identifier-safe API. Not user input.
                cur.execute(
                    sql.SQL(
                        """
                        DELETE FROM {table}
                        WHERE langchain_metadata ->> 'id' = %s
                        """
                    ).format(
                        table=sql.Identifier(self.schema_name, self.collection_name)
                    ),
                    (node_id,),
                )
                deleted = cur.rowcount

        logger.info(
            "PostgresVDB.delete_by_id: deleted %d rows from %s for id=%s",
            deleted,
            self.collection_name,
            node_id,
        )
        return deleted

    def delete_by_conversation(self, database_name: str, conversation_id: str) -> int:
        """Delete one transcript's rows in *database_name*; returns how many.

        Narrower than :meth:`delete_by_database`, which would take every other
        transcript sharing the database with it.
        """
        if not self._table_exists():
            return 0
        with psycopg.connect(self.connection_string) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    sql.SQL(
                        """
                        DELETE FROM {table}
                        WHERE {database} = %s
                          AND langchain_metadata ->> 'conversation_id' = %s
                        """
                    ).format(
                        table=sql.Identifier(self.schema_name, self.collection_name),
                        database=sql.Identifier(_DATABASE_METADATA_COLUMN),
                    ),
                    (database_name, conversation_id),
                )
                deleted = cur.rowcount
        logger.info(
            "PostgresVDB.delete_by_conversation: deleted %d rows from %s for %s/%s",
            deleted,
            self.collection_name,
            database_name,
            conversation_id,
        )
        return deleted

    def ids_with_content_containing(
        self, node_ids: list[str], fragment: str
    ) -> list[str]:
        """The metadata ``id`` of each row among *node_ids* whose text holds *fragment*.

        Matched through ``langchain_metadata ->> 'id'`` for the reason
        :meth:`delete_by_id` is, and with ``strpos`` rather than ``LIKE`` so a
        ``%`` or ``_`` in *fragment* is literal. Empty when the collection
        table does not exist yet.
        """
        if not node_ids or not self._table_exists():
            return []

        with psycopg.connect(self.connection_string) as conn:
            with conn.cursor() as cur:
                # Identifiers are internal config, composed as in delete_by_id.
                cur.execute(
                    sql.SQL(
                        """
                        SELECT DISTINCT langchain_metadata ->> 'id'
                        FROM {table}
                        WHERE langchain_metadata ->> 'id' = ANY(%s)
                          AND strpos({content}, %s) > 0
                          AND ({database} IS NULL OR {database} NOT LIKE %s)
                        """
                    ).format(
                        table=sql.Identifier(self.schema_name, self.collection_name),
                        content=sql.Identifier(_CONTENT_COLUMN),
                        database=sql.Identifier(_DATABASE_METADATA_COLUMN),
                    ),
                    (list(node_ids), fragment, f"{_PENDING_PREFIX}%"),
                )
                return [row[0] for row in cur.fetchall()]

    def retrieval(
        self,
        queries: list,
        top_k: int = 10,
        **kwargs: Any,
    ) -> list[list[dict]]:
        """Cosine-similarity k-NN search for each query vector.

        ``kwargs["where"]`` is a langchain-postgres filter dict
        (e.g. ``{"label": "CustomAnalysis", "database_name": "prod"}``)
        applied to the declared metadata columns; passed straight through to
        ``PGVectorStore.similarity_search_with_score_by_vector``.

        Requires an ``embeddings`` instance from the constructor.
        """
        store = self._get_store()
        if store is None:
            return [[] for _ in queries]

        # Wall time for this call. Server-side time is deliberately not
        # summarised here: a global SQL accumulator sampled around this window
        # also captures every concurrent caller's statements, so any per-call
        # figure derived that way over-reports by roughly the concurrency
        # level. The attributable number is the per-statement `vdb.sql` line.
        _started = time.perf_counter()

        results: list[list[dict]] = []
        for query in queries:
            try:
                hits = store.similarity_search_with_score_by_vector(
                    embedding=query,
                    filter=_hide_pending(kwargs.get("where")),
                    k=top_k,
                )
                results.append(
                    [
                        {
                            "text": doc.page_content,
                            "metadata": doc.metadata,
                            "_distance": float(score),
                        }
                        for doc, score in hits
                    ]
                )
            except Exception as e:
                logger.error(f"Error in retrieval: {e}")
                return [[] for _ in queries]

        logger.debug(
            "vdb.retrieval total=%.3fs queries=%d pool=%s",
            time.perf_counter() - _started,
            len(queries),
            _pool_status(self._get_engine()),
        )
        return results

    def run(
        self,
        records: list,
        *,
        upsert: bool = False,
        database_name: str | None = None,
    ) -> int:
        """Create the collection if needed, then write records to it."""
        self.create_index()
        return self.write_to_index(records, upsert=upsert, database_name=database_name)

    # ------------------------------------------------------------------
    # Pending refreshes
    # ------------------------------------------------------------------

    def _attempts_table(self) -> sql.Identifier:
        return sql.Identifier(self.schema_name, _ATTEMPTS_TABLE)

    def begin_attempt(self, database_name: str) -> int:
        """Number a new refresh of *database_name*, newer than every earlier one.

        The number comes from the database, not a clock, so two refreshes that
        start in the same instant still get an order. Taking it supersedes every
        refresh already running for this database: :meth:`publish_pending` only
        lets the latest one through.
        """
        self._ensure_schema()
        with psycopg.connect(self.connection_string) as conn:
            with conn.cursor() as cur:
                # The lock publishing holds. Without it a publish could pass its
                # "am I the latest" check, a newer attempt could then take the
                # next number, and the older publish would still commit.
                cur.execute(
                    "SELECT pg_advisory_xact_lock(hashtext(%s))",
                    (self._lock_key(database_name),),
                )
                # Serialises the lazy CREATE TABLE; two concurrent IF NOT EXISTS
                # can still collide on the catalog entry otherwise.
                cur.execute(
                    "SELECT pg_advisory_xact_lock(hashtext(%s))",
                    (f"{self.schema_name}.{_ATTEMPTS_TABLE}",),
                )
                cur.execute(
                    sql.SQL(
                        "CREATE TABLE IF NOT EXISTS {t} ("
                        " collection text NOT NULL,"
                        " database_name text NOT NULL,"
                        " latest bigint NOT NULL,"
                        " PRIMARY KEY (collection, database_name))"
                    ).format(t=self._attempts_table())
                )
                cur.execute(
                    sql.SQL(
                        "INSERT INTO {t} AS a (collection, database_name, latest)"
                        " VALUES (%s, %s, 1)"
                        " ON CONFLICT (collection, database_name)"
                        " DO UPDATE SET latest = a.latest + 1"
                        " RETURNING latest"
                    ).format(t=self._attempts_table()),
                    (self.collection_name, database_name),
                )
                return cur.fetchone()[0]

    def publish_pending(
        self,
        pending_name: str,
        database_name: str,
        expected_rows: int,
        attempt: int,
    ) -> int:
        """Replace *database_name*'s rows with the rows written under *pending_name*.

        One transaction: the live rows are deleted and the pending ones renamed
        into place, so a reader sees the old catalog or the new one, never a mix
        and never neither. Nothing is copied -- the rows keep their vectors and
        their place in the index.

        Raises, and changes nothing, when the pending rows are not exactly
        *expected_rows*. Those are this refresh's own rows -- the name is unique
        to it -- so a shortfall means something removed them (a reset mid-run),
        and publishing would install a partial catalog.

        Raises, and changes nothing, when *attempt* is no longer the latest
        number given out by :meth:`begin_attempt` for this database: a newer
        refresh has started, so this one is superseded and must not make its
        older snapshot live, whatever order the two finish in. Publishes for one
        database queue on an advisory lock, so that check and the swap are one
        step.
        """
        if not pending_name.startswith(_PENDING_PREFIX):
            raise ValueError(f"not a pending name: {pending_name!r}")
        if not self._table_exists():
            raise RuntimeError(f"collection {self.collection_name} does not exist")

        table = sql.Identifier(self.schema_name, self.collection_name)
        column = sql.Identifier(_DATABASE_METADATA_COLUMN)
        with psycopg.connect(self.connection_string) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT pg_advisory_xact_lock(hashtext(%s))",
                    (self._lock_key(database_name),),
                )
                cur.execute(
                    sql.SQL(
                        "SELECT latest FROM {t}"
                        " WHERE collection = %s AND database_name = %s"
                    ).format(t=self._attempts_table()),
                    (self.collection_name, database_name),
                )
                row = cur.fetchone()
                latest = row[0] if row else None
                if latest != attempt:
                    conn.rollback()
                    raise RuntimeError(
                        f"refresh {attempt} of {database_name} was superseded by "
                        f"refresh {latest}; the live catalog was kept"
                    )
                cur.execute(
                    sql.SQL("SELECT count(*) FROM {t} WHERE {c} = %s").format(
                        t=table, c=column
                    ),
                    (pending_name,),
                )
                staged = cur.fetchone()[0]
                if staged != expected_rows:
                    conn.rollback()
                    raise RuntimeError(
                        f"refresh of {database_name} has {staged} staged row(s), "
                        f"expected {expected_rows}; the live catalog was kept"
                    )
                cur.execute(
                    sql.SQL("DELETE FROM {t} WHERE {c} = %s").format(t=table, c=column),
                    (database_name,),
                )
                replaced = cur.rowcount
                cur.execute(
                    sql.SQL("UPDATE {t} SET {c} = %s WHERE {c} = %s").format(
                        t=table, c=column
                    ),
                    (database_name, pending_name),
                )
                renamed = cur.rowcount
                if renamed != expected_rows:
                    # The sweep and a database delete do not take the advisory
                    # lock, so they can remove the staged rows between the count
                    # above and this rename. Committing then would leave the
                    # database with no rows at all.
                    conn.rollback()
                    raise RuntimeError(
                        f"refresh of {database_name} renamed {renamed} staged "
                        f"row(s), expected {expected_rows}; the live catalog "
                        "was kept"
                    )
        logger.info(
            "PostgresVDB.publish_pending: %s now has %d row(s), replacing %d",
            database_name,
            staged,
            replaced,
        )
        return staged

    def discard_pending(self, pending_name: str) -> int:
        """Delete the rows written under *pending_name*; returns how many."""
        if not pending_name.startswith(_PENDING_PREFIX):
            raise ValueError(f"not a pending name: {pending_name!r}")
        if not self._table_exists():
            return 0
        with psycopg.connect(self.connection_string) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    sql.SQL("DELETE FROM {t} WHERE {c} = %s").format(
                        t=sql.Identifier(self.schema_name, self.collection_name),
                        c=sql.Identifier(_DATABASE_METADATA_COLUMN),
                    ),
                    (pending_name,),
                )
                return cur.rowcount

    def purge_stale_pending(self, older_than_s: float) -> int:
        """Delete pending rows whose refresh began more than *older_than_s* ago.

        A run killed mid-embed (OOM, pod restart) never reaches its own discard,
        so its rows would otherwise stay until a reset. The epoch in the name is
        what says how old they are.
        """
        if not self._table_exists():
            return 0
        cutoff = int(time.time() - older_than_s)
        with psycopg.connect(self.connection_string) as conn:
            with conn.cursor() as cur:
                # CASE, not AND: the cast must not run on rows that are not
                # pending, and Postgres does not promise AND short-circuits.
                cur.execute(
                    sql.SQL(
                        """
                        DELETE FROM {t}
                        WHERE {c} LIKE '~pending~%%'
                          AND CASE WHEN {c} ~ '^~pending~[0-9]+~'
                                   THEN split_part({c}, '~', 3)::bigint < %s
                                   ELSE false END
                        """
                    ).format(
                        t=sql.Identifier(self.schema_name, self.collection_name),
                        c=sql.Identifier(_DATABASE_METADATA_COLUMN),
                    ),
                    (cutoff,),
                )
                purged = cur.rowcount
        if purged:
            logger.warning(
                "PostgresVDB.purge_stale_pending: removed %d abandoned row(s)", purged
            )
        return purged

    #: Seconds to wait for the pool to dispose before giving up on it.
    #:
    #: Disposal is a courtesy: the pool's sockets are closed by the OS when the
    #: process exits either way. Waiting longer than this buys nothing and risks
    #: the hang described on :meth:`close`.
    _DISPOSE_TIMEOUT = 5.0

    def close(self) -> None:
        """Dispose the engine's connection pool, without ever blocking forever.

        Three paths, because disposal has to cross a thread boundary and each
        way of doing that can wedge:

        * **On the engine's own loop thread** -- scheduled, never waited on, or
          it would join itself.
        * **Off it, with the loop alive** -- submitted and waited on with a
          timeout.
        * **Off it, with the loop gone** -- skipped entirely.

        That last case is the one that matters, and it is why this does not use
        ``engine._run_as_sync``: that helper waits on ``future.result()`` with
        no timeout, and at interpreter shutdown the loop thread is already gone,
        so the future is never resolved by anyone. Reached through
        :meth:`__del__`, it hung ``python -m auto_ontology.semantic`` for 45+ minutes
        after the work had finished and committed, and the ``try/except`` around
        it cannot catch a hang.
        """
        self._store = None
        engine = self._engine
        if engine is None:
            return
        self._engine = None

        loop = getattr(engine, "_loop", None)
        thread = getattr(engine, "_thread", None)

        on_loop_thread = thread is not None and thread is threading.current_thread()
        if not on_loop_thread:
            try:
                running = asyncio.get_running_loop()
            except RuntimeError:
                running = None
            on_loop_thread = running is not None and running is loop

        if on_loop_thread:
            # Can't block on the loop from within it; schedule dispose
            # non-blocking so it runs once the loop is free again.
            if loop is not None and loop.is_running():
                try:
                    asyncio.run_coroutine_threadsafe(engine._pool.dispose(), loop)
                except Exception:
                    pass
            return

        # Nobody is left to run the coroutine: submitting it would wait on a
        # future that can never resolve.
        if loop is None or not loop.is_running():
            return
        if thread is not None and not thread.is_alive():
            return

        try:
            future = asyncio.run_coroutine_threadsafe(engine._pool.dispose(), loop)
            future.result(timeout=self._DISPOSE_TIMEOUT)
        except Exception:
            # Includes the timeout: the pool outliving the process by a few
            # seconds is not worth blocking a shutdown over.
            logger.debug("PostgresVDB.close: pool dispose did not complete")

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
