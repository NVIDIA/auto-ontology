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
#: Metadata key tagging every staged row with the ingest attempt -- one
#: ``run_ingest`` call -- that wrote it. The staging collection is shared
#: by every run on a database; the tag is what makes a run's staged rows
#: its own, so a publish can move exactly its own set and a discard can
#: drop exactly its own rows, whatever else is staged alongside.
INGEST_ATTEMPT_METADATA_KEY = "ingest_attempt"
#: ``PGVectorStore``'s default, which ``_get_store`` does not override.
_CONTENT_COLUMN = "content"

#: Namespace for row ids derived from a record's own ``id``. Fixed, so the same
#: record maps to the same row on every run.
_ROW_ID_NAMESPACE = uuid.UUID("6f1d3c52-8e0a-4b7e-9a51-2c4f0d7b9e13")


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
        **kwargs: Any,
    ) -> int:
        """Bulk-insert records, returning the number of rows written.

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

    def delete_by_database(
        self, database_name: str, *, attempt: str | None = None
    ) -> list[str]:
        """Delete all rows whose ``database_name`` column matches ``database_name``.

        With *attempt*, only the rows that ingest attempt staged are
        deleted -- the discard one run makes of its own staged rows must
        not take a concurrent run's rows out of the shared staging
        collection with them.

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
        if attempt is not None:
            filter[INGEST_ATTEMPT_METADATA_KEY] = attempt

        existing = store.get(
            where=filter,
            include=[],
        )
        ids = list(existing.get("ids", []) or [])
        if not ids:
            return []

        store.delete(filter=filter)
        return ids

    def publish_from(
        self,
        staging: "PostgresVDB",
        expected: int | None = None,
        *,
        attempt: str | None = None,
    ) -> int:
        """Replace this database's rows with the ones staged in *staging*.

        One transaction: delete this database's live rows, copy the staged
        rows in, then clear them from staging — so a reader sees the old
        index or the new one, never a mix, and a failure part-way leaves the
        old index in place. Publishes for the same database are serialized
        on an advisory lock, so two of them cannot interleave into a live
        index holding both runs' rows. Returns the number of rows
        published.

        Both stores must be bound to the same database and the same
        Postgres: the copy is a single statement against both tables, and
        the staged rows it moves are this database's only.

        When *attempt* is given, the copy moves only that ingest attempt's
        rows and the staging clear removes only those rows. The staging
        collection is shared by every run on this database, and a count
        alone cannot tell one run's rows from another's: two runs that
        stage the same number of rows are indistinguishable to it, so
        without the attempt filter the swap can install the other run's
        set -- complete, and the wrong rows entirely -- while this run
        reports success. The attempt tag is the ownership check: a run
        publishes the rows it staged, identified as its own, or fails.

        When *expected* is given, the copy must move exactly that many rows
        or the transaction rolls back and the publish raises. Even scoped
        to an attempt, what staging holds at publish time may be less
        than the calling run wrote -- a reset swept the collection, or a
        chunk write never landed -- and the caller's own count cannot see
        the shortfall, so without this check the swap would install a
        partial index while the run still reports success.

        Rows staged before attempt tagging existed carry no tag: no
        publish or discard scoped to an attempt will ever match them,
        and only a reset of the data layer removes them.
        """
        database_name = self.database_name
        if not database_name:
            raise ValueError("publish_from requires a database-bound store")
        if staging.database_name != database_name:
            raise ValueError(
                "publish_from requires the staging store for the same database"
            )

        # Creates the live table on a first publish, when nothing has ever
        # been written to it.
        self._get_store()
        if not staging._table_exists():
            if expected:
                raise RuntimeError(
                    "PostgresVDB.publish_from: no staging table for database "
                    f"{database_name}, expected {expected} staged row(s); "
                    "refusing to publish"
                )
            return 0

        live_table = sql.Identifier(self.schema_name, self.collection_name)
        staging_table = sql.Identifier(staging.schema_name, staging.collection_name)
        with psycopg.connect(self.connection_string) as conn:
            with conn.cursor() as cur:
                # Serialize publishes for one database. Under READ
                # COMMITTED, a second publish's DELETE can miss the rows
                # a still-uncommitted first publish is inserting, so both
                # swaps would commit and the live index would end up
                # holding both runs' rows while both report success. The
                # advisory lock is held to commit, so publishes for this
                # database queue instead of interleaving; other databases
                # hash to other locks and are unaffected.
                cur.execute(
                    "SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))",
                    (database_name,),
                )
                columns = self._shared_columns(cur, staging)
                if not columns:
                    if expected:
                        raise RuntimeError(
                            "PostgresVDB.publish_from: no columns shared with "
                            f"staging for database {database_name}, expected "
                            f"{expected} staged row(s); refusing to publish"
                        )
                    return 0
                column_list = sql.SQL(", ").join(
                    sql.Identifier(name) for name in columns
                )
                database_column = sql.Identifier(_DATABASE_METADATA_COLUMN)
                # With an attempt, both the copy and the staging clear are
                # scoped to that attempt's rows: the rest of staging is
                # other runs' work, not this publish's to move or remove.
                attempt_filter = sql.SQL("")
                attempt_params: tuple[str, ...] = ()
                if attempt is not None:
                    attempt_filter = sql.SQL(
                        " AND langchain_metadata ->> {} = %s"
                    ).format(sql.Literal(INGEST_ATTEMPT_METADATA_KEY))
                    attempt_params = (attempt,)
                cur.execute(
                    sql.SQL("DELETE FROM {table} WHERE {database} = %s").format(
                        table=live_table, database=database_column
                    ),
                    (database_name,),
                )
                cur.execute(
                    sql.SQL(
                        "INSERT INTO {live} ({columns}) "
                        "SELECT {columns} FROM {staging} "
                        "WHERE {database} = %s"
                    ).format(
                        live=live_table,
                        staging=staging_table,
                        columns=column_list,
                        database=database_column,
                    )
                    + attempt_filter,
                    (database_name, *attempt_params),
                )
                published = cur.rowcount
                if expected is not None and published != expected:
                    # Staging held more or fewer rows than the caller
                    # wrote — a concurrent run shares the collection.
                    # Raising here rolls the whole swap back: the live
                    # rows the DELETE above removed are restored, and the
                    # staged rows stay staged.
                    raise RuntimeError(
                        "PostgresVDB.publish_from: copied "
                        f"{published} staged row(s) for database "
                        f"{database_name}, expected {expected}; the staged "
                        "set is not the caller's complete index, so the "
                        "publish was rolled back"
                    )
                cur.execute(
                    sql.SQL("DELETE FROM {table} WHERE {database} = %s").format(
                        table=staging_table, database=database_column
                    )
                    + attempt_filter,
                    (database_name, *attempt_params),
                )
            conn.commit()

        logger.info(
            "PostgresVDB.publish_from: published %d rows for database %s "
            "from %s into %s",
            published,
            database_name,
            staging.collection_name,
            self.collection_name,
        )
        return published

    def _shared_columns(self, cur: Any, staging: "PostgresVDB") -> list[str]:
        """Columns both this store's table and *staging*'s carry, in this
        table's order — the set an ``INSERT ... SELECT`` can copy."""

        def _columns(schema_name: str, table_name: str) -> list[str]:
            cur.execute(
                """
                SELECT column_name
                FROM information_schema.columns
                WHERE table_schema = %s AND table_name = %s
                ORDER BY ordinal_position
                """,
                (schema_name, table_name),
            )
            return [row[0] for row in cur.fetchall()]

        staged = set(_columns(staging.schema_name, staging.collection_name))
        return [
            name
            for name in _columns(self.schema_name, self.collection_name)
            if name in staged
        ]

    def delete_all(self) -> int:
        """Delete every row in the collection.

        Returns the number of rows deleted (``0`` when the collection table
        doesn't exist yet).
        """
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
                        """
                    ).format(
                        table=sql.Identifier(self.schema_name, self.collection_name),
                        content=sql.Identifier(_CONTENT_COLUMN),
                    ),
                    (list(node_ids), fragment),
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
                    filter=kwargs.get("where", None),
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

    def run(self, records: list, *, upsert: bool = False) -> int:
        """Create the collection if needed, then write records to it."""
        self.create_index()
        return self.write_to_index(records, upsert=upsert)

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
