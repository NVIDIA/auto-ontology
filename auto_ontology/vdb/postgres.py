# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Postgres + pgvector vector store for the data and semantic layers.

Backed by :class:`langchain_postgres.PGVectorStore` (the v2 vector store API).
Writes are converted to COPY rows; reads still go through
:class:`PGVectorStore`. Per-database identification is stored in a real
``database_name`` column so it can be used as a delete/search filter.
"""

from __future__ import annotations

import asyncio
import atexit
import functools
import json
import logging
import math
import os
import re
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any, Iterable, Optional

import psycopg
from psycopg import sql
from langchain_core.embeddings import Embeddings
from langchain_postgres import Column, PGEngine, PGVectorStore

from auto_ontology.vdb.records import stored_metadata

logger = logging.getLogger(__name__)

_DATABASE_METADATA_COLUMN = "database_name"
_LABEL_METADATA_COLUMN = "label"
_PROMOTED_METADATA_LENGTH = 100
#: ``PGVectorStore``'s default, which ``_get_store`` does not override.
_CONTENT_COLUMN = "content"

#: Namespace for row ids derived from a record's own ``id``. Fixed, so the same
#: record maps to the same row on every run.
_ROW_ID_NAMESPACE = uuid.UUID("6f1d3c52-8e0a-4b7e-9a51-2c4f0d7b9e13")

# VDB transport / envelope fields excluded when checking whether domain metadata drifted.
_ENVELOPE_METADATA_KEYS = frozenset(
    {
        "embedding",
        "content",
        "content_metadata",
        "source_metadata",
        "document_type",
        "embed_model",
        _DATABASE_METADATA_COLUMN,
    }
)


class PlacementModelConflict(RuntimeError):
    """A concurrent rebuild published a different model for this placement."""


def domain_metadata(
    metadata: dict[str, Any] | None, *, label: str | None = None
) -> dict[str, Any]:
    """Normalize stored or built metadata down to comparable domain fields."""
    cleaned: dict[str, Any] = {}
    for key, value in (metadata or {}).items():
        if key in _ENVELOPE_METADATA_KEYS or value is None:
            continue
        if key == "schema_names" and isinstance(value, list):
            normalized = sorted(str(item) for item in value if item)
            if normalized:
                cleaned[key] = normalized
            continue
        cleaned[key] = value
    if label:
        cleaned[_LABEL_METADATA_COLUMN] = label
    return cleaned


#: Width of the embedding column, which must equal the embedding model's output
#: size. 2048 is what the default NVIDIA embedding models emit.
_DEFAULT_EMBED_DIMENSIONS = 2048

#: The widest column the HNSW index can hold: pgvector caps HNSW over halfvec
#: at 4000 dimensions (see ``_create_vector_index``).
_MAX_EMBED_DIMENSIONS = 4000


def _embed_dimensions() -> int:
    """The ``EMBED_DIMENSIONS`` env var as an int, or the default.

    Set it when ``EMBED_MODEL`` emits another size (bge-m3 emits 1024). A
    mismatch fails every insert with a pgvector dimension error, and a column
    wider than the HNSW index can hold would make every search a sequential
    scan, so a bad value raises here instead of later.
    """
    raw = os.environ.get("EMBED_DIMENSIONS", "").strip()
    if not raw:
        return _DEFAULT_EMBED_DIMENSIONS
    if not (raw.isascii() and raw.isdigit()) or not (
        1 <= int(raw) <= _MAX_EMBED_DIMENSIONS
    ):
        raise ValueError(
            f"EMBED_DIMENSIONS must be a whole number from 1 to "
            f"{_MAX_EMBED_DIMENSIONS} (the widest an HNSW index over halfvec "
            f"holds), got {raw!r}"
        )
    return int(raw)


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


def placement_row_id(node_id: str, database_name: str | None) -> str:
    """The row id for one ``(metadata id, database_name)`` placement.

    Unlike :func:`_row_id`, two databases' rows for one id get two ids, so an
    upsert by placement replaces only that database's vector.
    """
    return str(uuid.uuid5(_ROW_ID_NAMESPACE, f"{node_id}\x1f{database_name or ''}"))


class _UnusableEmbeddings(Embeddings):
    """Placeholder used when no query-side embedder is supplied.

    The write path uses COPY and does not call this — it only fires if someone
    tries to run :meth:`PostgresVDB.retrieval` without passing an
    ``embeddings`` instance to the constructor.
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


_COPY_COLUMN_NAMES = (
    "langchain_id",
    "content",
    "embedding",
    "database_name",
    "label",
    "langchain_metadata",
)
_COPY_COLUMNS = sql.SQL("({})").format(
    sql.SQL(", ").join(sql.Identifier(name) for name in _COPY_COLUMN_NAMES)
)
_COPY_SELECT_COLUMNS = sql.SQL(", ").join(
    sql.Identifier(name) for name in _COPY_COLUMN_NAMES
)
_CREATE_STAGE_SQL = sql.SQL(
    "CREATE TEMP TABLE {} (LIKE {} INCLUDING DEFAULTS) ON COMMIT DROP"
)
_COPY_SQL = sql.SQL("COPY {} {} FROM STDIN")
_UPSERT_SQL = sql.SQL(
    "INSERT INTO {} {} SELECT {} FROM {} "
    "ORDER BY langchain_id "
    "ON CONFLICT (langchain_id) DO UPDATE SET "
    "content = EXCLUDED.content, "
    "embedding = EXCLUDED.embedding, "
    "database_name = EXCLUDED.database_name, "
    "label = EXCLUDED.label, "
    "langchain_metadata = EXCLUDED.langchain_metadata"
)

_CopyRow = tuple[str, str, Iterable[float], Any, Any, str]


def _build_copy_rows(
    records: Iterable, *, upsert: bool, by_placement: bool = False
) -> tuple[list[_CopyRow], int, int]:
    """Convert records to COPY rows; returns (rows, skipped, missing_ids)."""
    rows: list[_CopyRow] = []
    skipped = 0
    missing_ids = 0

    for record in _flatten(records):
        metadata = record.get("metadata") or {}
        embedding = metadata.get("embedding")
        text = record.get("text") or record.get("content") or metadata.get("content")
        if embedding is None or len(embedding) == 0:
            skipped += 1
            continue

        doc_metadata = {
            "document_type": record.get("document_type"),
            **{k: v for k, v in metadata.items() if k != "embedding"},
        }
        database_name = doc_metadata.pop(_DATABASE_METADATA_COLUMN, None)
        label = doc_metadata.pop(_LABEL_METADATA_COLUMN, None)
        record_id_label = doc_metadata.get("id")
        _reject_nul(str(text or ""), record_id_label, "text")
        for position, value in enumerate(embedding):
            try:
                number = float(value)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"record id {record_id_label!r} has a non-numeric embedding "
                    f"value at position {position}: {value!r}"
                ) from exc
            if not math.isfinite(number):
                raise ValueError(
                    f"record id {record_id_label!r} has a non-finite embedding "
                    f"value at position {position}: {value!r}"
                )
        for field_name, field_value in (
            (_DATABASE_METADATA_COLUMN, database_name),
            (_LABEL_METADATA_COLUMN, label),
        ):
            if field_value is not None:
                value_text = str(field_value)
                _reject_nul(value_text, record_id_label, field_name)
                if len(value_text) > _PROMOTED_METADATA_LENGTH:
                    raise ValueError(
                        f"record id {record_id_label!r} has {field_name} longer "
                        f"than {_PROMOTED_METADATA_LENGTH} characters"
                    )

        if by_placement:
            record_id = str(doc_metadata.get("id") or "")
            row_id = (
                placement_row_id(record_id, database_name)
                if record_id.strip()
                else None
            )
        else:
            row_id = _row_id(doc_metadata) if upsert else None
        if (upsert or by_placement) and row_id is None:
            missing_ids += 1
        row_id = row_id or str(uuid.uuid4())

        rows.append(
            (
                row_id,
                str(text or ""),
                embedding,
                database_name,
                label,
                _metadata_json(doc_metadata, record_id_label),
            )
        )

    return rows, skipped, missing_ids


def _dedupe_copy_rows(rows: list[_CopyRow]) -> tuple[list[_CopyRow], int]:
    """Keep the last row per stable id; returns (rows, duplicate_count)."""
    deduped: dict[str, _CopyRow] = {}
    for row in rows:
        deduped[row[0]] = row
    return list(deduped.values()), len(rows) - len(deduped)


def _reject_nul(value: str, record_id: Any, field: str) -> None:
    if "\x00" in value:
        raise ValueError(f"record id {record_id!r} has NUL in {field}")


def _metadata_json(metadata: dict[str, Any], record_id: Any) -> str:
    try:
        payload = json.dumps(metadata, default=str, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"record id {record_id!r} has metadata that is not JSON-safe"
        ) from exc
    if _NUL_ESCAPE.search(payload):
        raise ValueError(f"record id {record_id!r} has NUL in metadata")
    return payload


_NUL_ESCAPE = re.compile(r"(?<!\\)(?:\\\\)*\\u0000")


def _copy_rows(
    cur: Any,
    table: Any,
    rows: list[_CopyRow],
    batch_size: int,
) -> None:
    """COPY *rows* into *table* in chunks."""
    for start in range(0, len(rows), batch_size):
        chunk = rows[start : start + batch_size]
        with cur.copy(_COPY_SQL.format(table, _COPY_COLUMNS)) as copy:
            for row in chunk:
                # pgvector's text input format is ``[v1,v2,...]``. Format one
                # row at a time so the text does not duplicate every input
                # vector for the lifetime of the whole write.
                embedding_text = (
                    "[" + ",".join(repr(float(value)) for value in row[2]) + "]"
                )
                copy.write_row((row[0], row[1], embedding_text, *row[3:]))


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


#: Seconds to wait for in-flight users, and then for the pool, at disposal.
#:
#: Disposal is a courtesy: the pool's sockets are closed by the OS when the
#: process exits either way. Waiting longer than this buys nothing and risks
#: the hang described on :func:`_dispose`.
_DISPOSE_TIMEOUT = 5.0

# One engine, so one connection pool, for the whole process (#553). Every
# store points at the same Postgres -- ``get_vdb`` builds them all from
# ``get_postgres_connection_string()`` -- and differs only in its table, which
# the engine does not depend on. A pool per store was a pool per call on the
# paths that build a store per call, and a catalog build exhausted
# ``max_connections`` with them.
_engine: Optional[PGEngine] = None
_engine_users = 0
_registered_atexit = False
# Guards the three below. Reentrant, so a store that sets itself up inside a
# search can count itself in twice.
_engine_cond = threading.Condition(threading.RLock())
# (connection string, schema, table) of collections known to exist, so a
# store built per call skips the existence check after the first.
_known_tables: set[tuple[str, str, str]] = set()
# Two stores' first writes on the same collection would both find the table
# missing and both create it, and one would fail on a duplicate type.
_table_creation_lock = threading.Lock()


def _build_engine(connection_string: str) -> PGEngine:
    # from_connection_string forwards **kwargs to create_async_engine.
    #
    # One pool serves every collection: searches, store setup and
    # delete_by_database. Writes do not use it -- they COPY over their own
    # short psycopg connections -- so build workers do not queue here.
    #
    # Sized from what used to be two pools: the data and semantic stores each
    # allowed 10 + 10, and a retrieval searches both, so the retrieval path had
    # up to 40. At 12 concurrent questions the old default of 5 per store was
    # occasionally full and 10 was not; 20 + 10 keeps that headroom for both
    # collections at once. Budget max_connections for this plus the catalog
    # pool in auto_ontology.dal.session (AUTO_ONTOLOGY_PG_POOL_SIZE).
    engine = PGEngine.from_connection_string(
        _to_async_url(connection_string),
        pool_size=int(os.environ.get("AUTO_ONTOLOGY_VDB_POOL_SIZE", "20")),
        max_overflow=int(os.environ.get("AUTO_ONTOLOGY_VDB_MAX_OVERFLOW", "10")),
        pool_pre_ping=True,
    )
    _instrument_engine(engine)
    return engine


@contextmanager
def _engine_in_use(connection_string: str) -> Iterator[PGEngine]:
    """The process's engine, counted as in use until the block exits.

    :func:`dispose_engine` waits for these to finish before it disposes the
    pool, so a shutdown does not pull it from under a running query.
    """
    global _engine, _engine_users, _registered_atexit
    with _engine_cond:
        if _engine is None:
            _engine = _build_engine(connection_string)
            if not _registered_atexit:
                # Processes with no shutdown hook of their own (the rebuild
                # CLI, scripts) dispose theirs at exit too.
                atexit.register(dispose_engine)
                _registered_atexit = True
        _engine_users += 1
        engine = _engine
    try:
        yield engine
    finally:
        with _engine_cond:
            _engine_users -= 1
            _engine_cond.notify_all()


def _holds_engine(method: Any) -> Any:
    """Count the store as using the engine for the whole call.

    For methods that query through the store after setting it up, so that
    :func:`dispose_engine` waits for the query rather than only the setup.
    """

    @functools.wraps(method)
    def wrapper(self: "PostgresVDB", *args: Any, **kwargs: Any) -> Any:
        with _engine_in_use(self.connection_string):
            return method(self, *args, **kwargs)

    return wrapper


def dispose_engine(timeout: float = _DISPOSE_TIMEOUT) -> None:
    """Dispose the process's connection pool; for shutdown.

    Waits up to *timeout* for searches and other users of the pool to finish,
    then disposes it whether or not they have. A later use builds a new engine,
    and stores built on the old one rebuild themselves on theirs.
    """
    global _engine
    with _engine_cond:
        _engine_cond.wait_for(lambda: _engine_users == 0, timeout=timeout)
        engine, _engine = _engine, None
        _known_tables.clear()
    if engine is not None:
        _dispose(engine, timeout)


def _forget_engine_after_fork() -> None:
    """In a forked child: drop the parent's engine without touching its pool.

    The pool's connections and loop thread belong to the parent, and either
    lock may have been held by another thread at the fork, which the child
    does not have.

    ``PGEngine`` also keeps its event loop on the *class*, shared by every
    engine it builds. The child inherits that loop but not the thread running
    it, so an engine built in the child would submit to a loop nobody runs and
    wait forever. Clearing it makes the child's first engine start its own.
    These are private attributes of langchain-postgres;
    ``test_a_forked_child_can_search`` fails if they stop meaning this.
    """
    global _engine, _engine_users, _engine_cond, _table_creation_lock
    _engine = None
    _engine_users = 0
    _engine_cond = threading.Condition(threading.RLock())
    _table_creation_lock = threading.Lock()
    _known_tables.clear()
    PGEngine._default_loop = None
    PGEngine._default_thread = None


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_forget_engine_after_fork)


def _dispose(engine: PGEngine, timeout: float) -> None:
    """Dispose *engine*'s connection pool, without ever blocking forever.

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
    so the future is never resolved by anyone. It once hung
    ``python -m auto_ontology.semantic`` for 45+ minutes after the work had
    finished and committed, and a ``try/except`` around it cannot catch a hang.
    """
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
                logger.debug(
                    "dispose_engine: could not schedule pool dispose", exc_info=True
                )
        return

    # Nobody is left to run the coroutine: submitting it would wait on a
    # future that can never resolve.
    if loop is None or not loop.is_running():
        return
    if thread is not None and not thread.is_alive():
        return

    try:
        future = asyncio.run_coroutine_threadsafe(engine._pool.dispose(), loop)
        future.result(timeout=timeout)
    except Exception:
        # Includes the timeout: the pool outliving the process by a few
        # seconds is not worth blocking a shutdown over.
        logger.debug("dispose_engine: pool dispose did not complete")


class PostgresVDB:
    """Vector store backed by Postgres + pgvector via LangChain v2.

    Each record becomes a row whose ``content`` is the searchable text and
    whose ``langchain_metadata`` carries the original record metadata plus
    ``document_type``. Embeddings produced upstream by the NIM pipeline are
    bulk-loaded via COPY; upserts stage those rows in a temporary table and
    apply ``INSERT ... ON CONFLICT`` so we don't re-run the embedder on the
    write path.

    The metadata field ``database_name`` is promoted to a real column on the
    underlying table so it can be used as a filter for bulk deletes and
    similarity searches.

    COPY writes open a short-lived ``psycopg`` connection for each write call.
    The connection is closed when the write transaction exits.
    """

    # Tells upstream ``search_semantic_index`` to build per-query metadata
    # filters as a flat ``{column: value | [values]}`` mapping instead of a
    # SQL ``LIKE`` predicate over the JSON metadata column. The dict is fed
    # straight into ``PGVectorStore.similarity_search_with_score_by_vector``.
    metadata_filter_format = "dict"

    def __init__(self, **kwargs: Any) -> None:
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

        self._store: Optional[PGVectorStore] = None
        # The engine the store was built on: after dispose_engine() a store
        # held across it rebuilds on the new one rather than reopening a pool
        # nothing would dispose.
        self._store_engine: Optional[PGEngine] = None
        self.vector_size: Optional[int] = (
            kwargs["vector_size"] if "vector_size" in kwargs else _embed_dimensions()
        )

    # ------------------------------------------------------------------
    # Engine / store lifecycle
    # ------------------------------------------------------------------

    def _get_engine(self) -> PGEngine:
        """The process's engine (see :func:`dispose_engine`)."""
        with _engine_in_use(self.connection_string) as engine:
            return engine

    def _table_exists(self) -> bool:
        key = (self.connection_string, self.schema_name, self.collection_name)
        if key in _known_tables:
            return True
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
                exists = cur.fetchone() is not None
        if exists:
            # Only what exists is remembered: a missing table is created by
            # the first write, which a cached "missing" would hide.
            with _engine_cond:
                _known_tables.add(key)
        return exists

    def _table_width(self) -> Optional[int]:
        """The width of the existing table's embedding column, if it has one.

        For ``vector`` and ``halfvec`` columns the type modifier is the width.
        """
        with psycopg.connect(self.connection_string) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT a.atttypmod
                    FROM pg_attribute a
                    JOIN pg_class c ON c.oid = a.attrelid
                    JOIN pg_namespace n ON n.oid = c.relnamespace
                    WHERE n.nspname = %s AND c.relname = %s
                      AND a.attname = 'embedding' AND NOT a.attisdropped
                    """,
                    (self.schema_name, self.collection_name),
                )
                row = cur.fetchone()
        return row[0] if row and row[0] > 0 else None

    def _check_table_width(self) -> None:
        """Refuse a table whose embedding width differs from ``vector_size``.

        The table keeps the width it was created with. Without this check a
        changed ``EMBED_DIMENSIONS`` fails every later write with a pgvector
        dimension error that names neither the setting nor the table.
        """
        if self.vector_size is None:
            return
        width = self._table_width()
        if width is not None and width != self.vector_size:
            raise ValueError(
                f"{self.schema_name}.{self.collection_name} holds {width}-wide "
                f"embeddings, but EMBED_DIMENSIONS is {self.vector_size}. Set "
                f"EMBED_DIMENSIONS to {width}, or drop the table and ingest again "
                "with the new embedding model."
            )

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
        with _engine_in_use(self.connection_string) as engine:
            if self._store is not None and self._store_engine is engine:
                return self._store
            return self._build_store(engine)

    def _build_store(self, engine: PGEngine) -> PGVectorStore:
        if not self._table_exists():
            with _table_creation_lock:
                if not self._table_exists():
                    self._create_table(engine)
                    _known_tables.add(
                        (self.connection_string, self.schema_name, self.collection_name)
                    )
        # After creation too: another process may have created the table first
        # with a different EMBED_DIMENSIONS.
        self._check_table_width()
        self._store = PGVectorStore.create_sync(
            engine=engine,
            embedding_service=self.embeddings,
            table_name=self.collection_name,
            schema_name=self.schema_name,
            metadata_columns=[_DATABASE_METADATA_COLUMN, _LABEL_METADATA_COLUMN],
        )
        self._store_engine = engine
        return self._store

    def _create_table(self, engine: PGEngine) -> None:
        """Create the collection's schema, table and vector index."""
        self._ensure_schema()
        engine.init_vectorstore_table(
            table_name=self.collection_name,
            vector_size=self.vector_size,
            schema_name=self.schema_name,
            metadata_columns=[
                Column(
                    _DATABASE_METADATA_COLUMN,
                    f"VARCHAR({_PROMOTED_METADATA_LENGTH})",
                    nullable=True,
                ),
                Column(
                    _LABEL_METADATA_COLUMN,
                    f"VARCHAR({_PROMOTED_METADATA_LENGTH})",
                    nullable=True,
                ),
            ],
        )
        self._create_vector_index()
        self._create_metadata_id_index()

    def _create_metadata_id_index(self) -> None:
        """Index equality lookups by logical id, including random row UUIDs.

        Only on new collections: never start a blocking index build on an
        existing table during a read or while publishing a chunk. A hash
        index avoids a B-tree size limit on long metadata values.
        """
        try:
            with psycopg.connect(self.connection_string) as conn:
                conn.execute(
                    sql.SQL(
                        "CREATE INDEX ON {} USING hash ((langchain_metadata ->> 'id'))"
                    ).format(sql.Identifier(self.schema_name, self.collection_name))
                )
        except psycopg.Error:
            logger.warning(
                "PostgresVDB: metadata id lookups on %s.%s may scan the collection",
                self.schema_name,
                self.collection_name,
                exc_info=True,
            )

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
        by_placement: bool = False,
        **kwargs: Any,
    ) -> int:
        """Bulk-write records via COPY, returning the number of rows written.

        ``upsert=False`` copies directly into the collection. ``upsert=True``
        copies into a temporary staging table and then applies
        ``INSERT ... ON CONFLICT``, so COPY's throughput and stable-id upsert
        semantics stay together.

        With *upsert*, each row's id is derived from its metadata ``id``, so
        writing a record again replaces its vector rather than adding a copy
        beside it. Off by default: it relies on that ``id`` naming one row.
        *by_placement* upserts too, with the id derived from the ``id`` and
        ``database_name`` instead (:func:`placement_row_id`), for an id stored
        once per database.

        Duplicate metadata ids in one upsert batch use last-row-wins semantics.
        The returned count is the number of rows written after deduplication,
        so it can be smaller than the number of input records.

        All COPY chunks in one call share one transaction and commit together.
        A failure rolls back every row written by this call. Callers that need
        partial progress must split their input into separate calls.
        """
        if batch_size < 1:
            raise ValueError("batch_size must be a positive integer")

        rows, skipped, missing_ids = _build_copy_rows(
            records, upsert=upsert, by_placement=by_placement
        )
        upsert = upsert or by_placement

        if not rows:
            logger.info(
                "PostgresVDB.write_to_index: no rows to insert (skipped %d)", skipped
            )
            return 0

        if upsert:
            rows, duplicate_count = _dedupe_copy_rows(rows)
            if missing_ids:
                logger.warning(
                    "PostgresVDB.write_to_index: %d row(s) have no metadata id; "
                    "using a random id, so they cannot be upserted",
                    missing_ids,
                )
            if duplicate_count:
                logger.warning(
                    "PostgresVDB.write_to_index: %d duplicate row id(s) in one "
                    "upsert batch; keeping the last row for each id",
                    duplicate_count,
                )

        # Ensure the collection exists (and its index is attempted) first.
        if self._get_store() is None:
            raise RuntimeError(
                "PostgresVDB.write_to_index requires vector_size to create "
                "the collection"
            )

        started = time.perf_counter()
        if upsert:
            self._upsert_copy(rows, batch_size)
        else:
            self._direct_copy(rows, batch_size)

        elapsed = time.perf_counter() - started
        rate = len(rows) / elapsed if elapsed > 0 else float("inf")

        logger.info(
            "PostgresVDB.write_to_index: %s %d rows into %s "
            "(skipped %d, %.0f rows/s, %.2fs)",
            "upserted" if upsert else "copied",
            len(rows),
            self.collection_name,
            skipped,
            rate,
            elapsed,
        )
        return len(rows)

    def _direct_copy(self, rows: list[_CopyRow], batch_size: int) -> None:
        """COPY rows straight into the target table."""
        target = sql.Identifier(self.schema_name, self.collection_name)
        with psycopg.connect(
            self.connection_string,
            connect_timeout=int(
                os.environ.get("AUTO_ONTOLOGY_VDB_WRITE_CONNECT_TIMEOUT", "3")
            ),
        ) as conn:
            with conn.cursor() as cur:
                _copy_rows(cur, target, rows, batch_size)
            conn.commit()

    def _upsert_copy_with_cursor(
        self, cur: Any, target: Any, rows: list[_CopyRow], batch_size: int
    ) -> None:
        stage = sql.Identifier(f"_vdb_stage_{uuid.uuid4().hex}")
        cur.execute(_CREATE_STAGE_SQL.format(stage, target))
        _copy_rows(cur, stage, rows, batch_size)
        cur.execute(
            _UPSERT_SQL.format(target, _COPY_COLUMNS, _COPY_SELECT_COLUMNS, stage)
        )

    def _upsert_copy(self, rows: list[_CopyRow], batch_size: int) -> None:
        """COPY rows to a temporary table, then upsert them into the target."""
        target = sql.Identifier(self.schema_name, self.collection_name)
        with psycopg.connect(
            self.connection_string,
            connect_timeout=int(
                os.environ.get("AUTO_ONTOLOGY_VDB_WRITE_CONNECT_TIMEOUT", "3")
            ),
        ) as conn:
            with conn.cursor() as cur:
                self._upsert_copy_with_cursor(cur, target, rows, batch_size)
            conn.commit()

    def copy_vectors(
        self,
        pairs: list[tuple[str, str]],
        metadata_by_new_id: dict[str, dict[str, Any]],
        batch_size: int = 1000,
    ) -> set[str]:
        """Store each old row's vector and text again under a new id.

        *pairs* is ``(old id, new id)``, both metadata ids, for text that is the
        same under both, so it needs no second embedding call. A new row takes
        nothing from the old one's metadata: it is stored with its own, an
        embed row's ``metadata``, in the shape
        :func:`auto_ontology.vdb.records.write_embedded_rows` gives a written row.
        The old rows stay.

        Returns the new ids stored. One whose old row is missing is left out,
        for the caller to embed. Copying again replaces the earlier copy.
        """
        if not pairs or not self._table_exists():
            return set()

        rows: dict[str, tuple[str, str, str | None, str | None, str]] = {}
        new_ids: dict[str, str] = {}
        for old_id, new_id in pairs:
            # The text is not known here; the statement fills it in.
            metadata = {
                "document_type": "text",
                **stored_metadata({"metadata": metadata_by_new_id[new_id]}, ""),
                "id": new_id,
            }
            database_name = metadata.pop(_DATABASE_METADATA_COLUMN, None)
            label = metadata.pop(_LABEL_METADATA_COLUMN, None)
            row_id = _row_id(metadata)
            if row_id is None:
                raise ValueError("copy_vectors needs a non-blank new id")
            new_ids[row_id] = new_id
            rows[row_id] = (
                old_id,
                row_id,
                database_name,
                label,
                _metadata_json(metadata, new_id),
            )

        copied: set[str] = set()
        ordered = [rows[row_id] for row_id in sorted(rows)]
        with psycopg.connect(self.connection_string) as conn:
            with conn.cursor() as cur:
                for start in range(0, len(ordered), batch_size):
                    batch = ordered[start : start + batch_size]
                    # DISTINCT ON: an id can have several rows, which would
                    # make the upsert touch one row twice.
                    cur.execute(
                        sql.SQL(
                            """
                            INSERT INTO {table} AS t {columns}
                            SELECT DISTINCT ON (new.row_id)
                                   new.row_id::uuid, old.content, old.embedding,
                                   new.database_name, new.label,
                                   (new.metadata::jsonb || jsonb_build_object(
                                       'content', old.content))::json
                            FROM unnest(
                                %s::text[], %s::text[], %s::text[], %s::text[],
                                %s::text[]
                            ) AS new(old_id, row_id, database_name, label, metadata)
                            JOIN {table} old
                              ON old.langchain_metadata ->> 'id' = new.old_id
                            WHERE old.langchain_metadata ->> 'id' = ANY(%s)
                            ORDER BY new.row_id
                            ON CONFLICT (langchain_id) DO UPDATE SET
                                content = EXCLUDED.content,
                                embedding = EXCLUDED.embedding,
                                database_name = EXCLUDED.database_name,
                                label = EXCLUDED.label,
                                langchain_metadata = EXCLUDED.langchain_metadata
                            RETURNING t.langchain_id::text
                            """
                        ).format(
                            table=sql.Identifier(
                                self.schema_name, self.collection_name
                            ),
                            columns=_COPY_COLUMNS,
                        ),
                        (
                            *(list(column) for column in zip(*batch)),
                            [row[0] for row in batch],
                        ),
                    )
                    copied.update(new_ids[row_id] for (row_id,) in cur.fetchall())
        logger.info(
            "PostgresVDB.copy_vectors: copied %d of %d rows within %s",
            len(copied),
            len(ordered),
            self.collection_name,
        )
        return copied

    @_holds_engine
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

        existing = store.get(
            where=filter,
            include=[],
        )
        ids = list(existing.get("ids", []) or [])
        if not ids:
            return []

        store.delete(filter=filter)
        return ids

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

    def fetch_rows_for_diff(
        self, database_name: str, labels: list[str]
    ) -> dict[str, list[tuple[str, str | None, str]]]:
        """``{metadata id: [(content, embed_model, row id), ...]}`` for a database.

        One entry per stored row, so an id with more than one row -- left by an
        interrupted run -- shows as a list longer than one and can be told apart
        from a clean row. ``embed_model`` is ``None`` for rows written before the
        marker existed. The row id names exactly the version that was read, which
        is what :meth:`delete_superseded` removes. Empty when the collection table
        does not exist yet.
        """
        if not self._table_exists():
            return {}

        with psycopg.connect(self.connection_string) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    sql.SQL(
                        """
                        SELECT langchain_metadata ->> 'id',
                               {content},
                               langchain_metadata ->> 'embed_model',
                               langchain_id::text
                        FROM {table}
                        WHERE {database} = %s AND {label} = ANY(%s)
                        """
                    ).format(
                        table=sql.Identifier(self.schema_name, self.collection_name),
                        content=sql.Identifier(_CONTENT_COLUMN),
                        database=sql.Identifier(_DATABASE_METADATA_COLUMN),
                        label=sql.Identifier(_LABEL_METADATA_COLUMN),
                    ),
                    (database_name, list(labels)),
                )
                rows: dict[str, list[tuple[str, str | None, str]]] = {}
                for node_id, content, embed_model, row_id in cur.fetchall():
                    if node_id is not None:
                        rows.setdefault(node_id, []).append(
                            (content, embed_model, row_id)
                        )
                return rows

    def fetch_placement_rows_for_diff(
        self,
        labels: list[str],
        *,
        database_name: str | None = None,
    ) -> dict[tuple[str, str], list[tuple[str, str | None, str, dict[str, Any]]]]:
        """``{(metadata id, database_name): [(content, embed_model, row id, domain_metadata), ...]}``.

        Placement-keyed twin of :meth:`fetch_rows_for_diff`: a ``NULL`` database
        reads as ``""``, matching :meth:`stored_placements` and
        :func:`placement_row_id`. When *database_name* is given, returns only
        rows placed in that database; otherwise returns every placement of
        *labels*.
        """
        if not labels or not self._table_exists():
            return {}

        db_filter = (
            sql.SQL("AND COALESCE({database}, '') = %s").format(
                database=sql.Identifier(_DATABASE_METADATA_COLUMN)
            )
            if database_name is not None
            else sql.SQL("")
        )
        params: tuple[Any, ...] = (
            (list(labels), database_name)
            if database_name is not None
            else (list(labels),)
        )
        with psycopg.connect(self.connection_string) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    sql.SQL(
                        """
                        SELECT langchain_metadata ->> 'id',
                               COALESCE({database}, ''),
                               {content},
                               langchain_metadata ->> 'embed_model',
                               langchain_id::text,
                               {label},
                               langchain_metadata
                        FROM {table}
                        WHERE {label} = ANY(%s)
                          {db_filter}
                        """
                    ).format(
                        table=sql.Identifier(self.schema_name, self.collection_name),
                        content=sql.Identifier(_CONTENT_COLUMN),
                        database=sql.Identifier(_DATABASE_METADATA_COLUMN),
                        label=sql.Identifier(_LABEL_METADATA_COLUMN),
                        db_filter=db_filter,
                    ),
                    params,
                )
                rows: dict[
                    tuple[str, str], list[tuple[str, str | None, str, dict[str, Any]]]
                ] = {}
                for (
                    node_id,
                    db_name,
                    content,
                    embed_model,
                    row_id,
                    row_label,
                    raw_meta,
                ) in cur.fetchall():
                    if node_id is not None:
                        meta = raw_meta if isinstance(raw_meta, dict) else {}
                        rows.setdefault((node_id, db_name), []).append(
                            (
                                content,
                                embed_model,
                                row_id,
                                domain_metadata(meta, label=row_label),
                            )
                        )
                return rows

    def delete_by_ids(self, node_ids: list[str], batch_size: int = 1000) -> int:
        """Delete every row whose metadata ``id`` is among *node_ids*.

        The bulk form of :meth:`delete_by_id`, for the same reason it goes
        through ``langchain_metadata ->> 'id'``. Returns the rows deleted.
        """
        if not node_ids or not self._table_exists():
            return 0

        deleted = 0
        with psycopg.connect(self.connection_string) as conn:
            with conn.cursor() as cur:
                for start in range(0, len(node_ids), batch_size):
                    cur.execute(
                        sql.SQL(
                            """
                            DELETE FROM {table}
                            WHERE langchain_metadata ->> 'id' = ANY(%s)
                            """
                        ).format(
                            table=sql.Identifier(self.schema_name, self.collection_name)
                        ),
                        (list(node_ids[start : start + batch_size]),),
                    )
                    deleted += cur.rowcount
        logger.info(
            "PostgresVDB.delete_by_ids: deleted %d rows from %s for %d id(s)",
            deleted,
            self.collection_name,
            len(node_ids),
        )
        return deleted

    def _delete_superseded_pairs_with_cursor(
        self, cur: Any, pairs: list[tuple[str, str]], batch_size: int
    ) -> int:
        deleted = 0
        for start in range(0, len(pairs), batch_size):
            batch = pairs[start : start + batch_size]
            old = [row_id for row_id, _ in batch]
            keep = [keep_id for _, keep_id in batch]
            cur.execute(
                sql.SQL(
                    """
                    DELETE FROM {table}
                    WHERE langchain_id::text = ANY(%s)
                      AND langchain_id::text <> ALL(%s)
                    """
                ).format(table=sql.Identifier(self.schema_name, self.collection_name)),
                (old, keep),
            )
            deleted += cur.rowcount
        return deleted

    def _delete_superseded_pairs(
        self, pairs: list[tuple[str, str]], batch_size: int
    ) -> int:
        """Delete exact ``old_row_id`` values while sparing each paired ``keep_id``."""
        if not pairs or not self._table_exists():
            return 0

        with psycopg.connect(self.connection_string) as conn:
            with conn.cursor() as cur:
                return self._delete_superseded_pairs_with_cursor(cur, pairs, batch_size)

    def delete_superseded(
        self, old_rows: dict[str, list[str]], batch_size: int = 1000
    ) -> int:
        """Delete the given old rows of each node, sparing the row an upsert wrote.

        *old_rows* maps a node id to the ids of the rows that were read for it
        before the replacement was written (:meth:`fetch_rows_for_diff`). Only
        those exact rows go, never "everything else under the node id": a writer
        that appended its own row for the node in the meantime has made the node's
        newer vector, and deleting it would leave the node with none.

        The row an upsert writes has the id :func:`_row_id` derives from the node
        id, and an earlier upsert's row has that same id, so it is kept even when
        it is among the rows read.
        """
        pairs = [
            (row_id, str(_row_id({"id": node_id})))
            for node_id, rows in old_rows.items()
            for row_id in rows
        ]
        deleted = self._delete_superseded_pairs(pairs, batch_size)
        if pairs:
            logger.info(
                "PostgresVDB.delete_superseded: deleted %d old rows from %s for %d node(s)",
                deleted,
                self.collection_name,
                len(old_rows),
            )
        return deleted

    def delete_superseded_placements(
        self, old_rows: dict[tuple[str, str], list[str]], batch_size: int = 1000
    ) -> int:
        """Placement-keyed twin of :meth:`delete_superseded`.

        *old_rows* maps ``(metadata id, database_name)`` to the row ids read
        before the placement replacement was written. Spares each placement's
        own deterministic :func:`placement_row_id` rather than :func:`_row_id`.
        """
        pairs = [
            (row_id, placement_row_id(node_id, database_name))
            for (node_id, database_name), rows in old_rows.items()
            for row_id in rows
        ]
        deleted = self._delete_superseded_pairs(pairs, batch_size)
        if pairs:
            logger.info(
                "PostgresVDB.delete_superseded_placements: deleted %d old rows from %s for %d placement(s)",
                deleted,
                self.collection_name,
                len(old_rows),
            )
        return deleted

    def delete_by_conversation(
        self,
        database_name: str,
        conversation_id: str,
        *,
        keep_ids: list[str] | None = None,
    ) -> int:
        """Delete one transcript's rows in *database_name*; returns how many.

        Narrower than :meth:`delete_by_database`, which would take every other
        transcript sharing the database with it. With *keep_ids*, rows whose
        metadata ``id`` is among them are spared, so a caller that has just
        written the current rows can drop only the stale ones.
        """
        if not self._table_exists():
            return 0
        keep = sql.SQL("")
        params: tuple[Any, ...] = (database_name, conversation_id)
        if keep_ids is not None:
            # COALESCE: a row with no id is never one to keep.
            keep = sql.SQL("AND COALESCE(langchain_metadata ->> 'id', '') <> ALL(%s)")
            params = (*params, list(keep_ids))
        with psycopg.connect(self.connection_string) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    sql.SQL(
                        """
                        DELETE FROM {table}
                        WHERE {database} = %s
                          AND langchain_metadata ->> 'conversation_id' = %s
                          {keep}
                        """
                    ).format(
                        table=sql.Identifier(self.schema_name, self.collection_name),
                        database=sql.Identifier(_DATABASE_METADATA_COLUMN),
                        keep=keep,
                    ),
                    params,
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

    @_holds_engine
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

    def retrieval_within(
        self,
        query: list[float],
        within: set[tuple[str, str]],
        *,
        field: str,
        label: str,
        top_k: int,
    ) -> list[dict]:
        """The *top_k* rows nearest *query* among *within*, measured exactly.

        *within* is ``(database_name, value)`` pairs, a row matching one when
        its ``database_name`` and its metadata *field* equal the pair. Hits are
        shaped as :meth:`retrieval` shapes them.

        **The HNSW index is turned off for the query**, which is the point of
        this method. The index hands at most ``hnsw.ef_search`` candidates to
        the ``WHERE``, so when *within* is a small slice of the collection every
        candidate can fall outside it and a search that has matches returns
        none. Without the index Postgres measures every row in *within* and
        returns the true nearest; the cost is that slice's size, not the
        collection's.
        """
        if not within or top_k <= 0 or not self._table_exists():
            return []

        databases, values = zip(*sorted(within))
        try:
            with psycopg.connect(self.connection_string) as conn:
                with conn.cursor() as cur:
                    cur.execute("SET LOCAL enable_indexscan = off")
                    # Identifiers are internal config, composed as in delete_by_id.
                    cur.execute(
                        sql.SQL(
                            """
                            SELECT t.content, t.langchain_metadata,
                                   t.{database}, t.{label},
                                   t.embedding <=> %s AS distance
                            FROM {table} t
                            JOIN unnest(%s::text[], %s::text[]) AS w(db, value)
                              ON t.{database} = w.db
                             AND t.langchain_metadata ->> %s = w.value
                            WHERE t.{label} = %s
                            ORDER BY distance
                            LIMIT %s
                            """
                        ).format(
                            table=sql.Identifier(
                                self.schema_name, self.collection_name
                            ),
                            database=sql.Identifier(_DATABASE_METADATA_COLUMN),
                            label=sql.Identifier(_LABEL_METADATA_COLUMN),
                        ),
                        (
                            "[" + ",".join(str(float(x)) for x in query) + "]",
                            list(databases),
                            list(values),
                            field,
                            label,
                            top_k,
                        ),
                    )
                    rows = cur.fetchall()
        except Exception as e:
            logger.error(f"Error in retrieval_within: {e}")
            return []

        return [
            {
                "text": content,
                "metadata": {
                    **(metadata or {}),
                    _DATABASE_METADATA_COLUMN: database,
                    _LABEL_METADATA_COLUMN: row_label,
                },
                "_distance": float(distance),
            }
            for content, metadata, database, row_label, distance in rows
        ]

    def stored_placements(
        self, node_ids: list[str], batch_size: int = 5000
    ) -> set[tuple[str, str]]:
        """The ``(metadata id, database_name)`` pairs stored for *node_ids*.

        A ``NULL`` database reads as ``""``, the value rows without one are
        built with. Matched through ``langchain_metadata ->> 'id'`` for the
        reason :meth:`delete_by_id` is. Empty when the collection table does
        not exist yet.
        """
        if not node_ids or not self._table_exists():
            return set()

        found: set[tuple[str, str]] = set()
        with psycopg.connect(self.connection_string) as conn:
            with conn.cursor() as cur:
                for start in range(0, len(node_ids), batch_size):
                    # Identifiers are internal config, composed as in delete_by_id.
                    cur.execute(
                        sql.SQL(
                            """
                            SELECT DISTINCT langchain_metadata ->> 'id',
                                            COALESCE({database}, '')
                            FROM {table}
                            WHERE langchain_metadata ->> 'id' = ANY(%s)
                            """
                        ).format(
                            table=sql.Identifier(
                                self.schema_name, self.collection_name
                            ),
                            database=sql.Identifier(_DATABASE_METADATA_COLUMN),
                        ),
                        (list(node_ids[start : start + batch_size]),),
                    )
                    found.update(cur.fetchall())
        return found

    def _delete_placements_with_cursor(
        self,
        cur: Any,
        placements: list[tuple[str, str]],
        batch_size: int,
        *,
        keep_placement_rows: bool,
        live_placements_sql: str | None = None,
    ) -> int:
        live_guard = (
            sql.SQL(
                "AND NOT EXISTS ("
                "SELECT 1 FROM ({live_sql}) AS live(id, db) "
                "WHERE live.id = p.id AND live.db = p.db"
                ")"
            ).format(live_sql=sql.SQL(live_placements_sql))
            if live_placements_sql is not None
            else sql.SQL("")
        )
        deleted = 0
        for start in range(0, len(placements), batch_size):
            batch = placements[start : start + batch_size]
            cur.execute(
                sql.SQL(
                    """
                    DELETE FROM {table} t
                    USING unnest(%s::text[], %s::text[], %s::text[])
                        AS p(id, db, keep)
                    WHERE t.langchain_metadata ->> 'id' = p.id
                      AND COALESCE(t.{database}, '') = p.db
                      AND t.langchain_id::text IS DISTINCT FROM p.keep
                      {live_guard}
                    """
                ).format(
                    table=sql.Identifier(self.schema_name, self.collection_name),
                    database=sql.Identifier(_DATABASE_METADATA_COLUMN),
                    live_guard=live_guard,
                ),
                (
                    [i for i, _ in batch],
                    [d for _, d in batch],
                    [
                        placement_row_id(i, d) if keep_placement_rows else None
                        for i, d in batch
                    ],
                ),
            )
            deleted += cur.rowcount
        return deleted

    def delete_placements(
        self,
        placements: list[tuple[str, str]],
        batch_size: int = 5000,
        *,
        keep_placement_rows: bool = False,
    ) -> int:
        """Delete the rows of each ``(metadata id, database_name)`` in *placements*.

        Narrower than :meth:`delete_by_id`, which takes the id's rows in every
        database. A ``NULL`` database matches ``""``, as in
        :meth:`stored_placements`. *keep_placement_rows* spares each
        placement's own row (:func:`placement_row_id`), so a write by placement
        followed by this leaves exactly one. Returns the rows deleted.
        """
        if not placements or not self._table_exists():
            return 0

        with psycopg.connect(self.connection_string) as conn:
            with conn.cursor() as cur:
                return self._delete_placements_with_cursor(
                    cur,
                    placements,
                    batch_size,
                    keep_placement_rows=keep_placement_rows,
                )

    def prune_placements(
        self,
        placements: list[tuple[str, str]],
        confirm_removed: Callable[[set[tuple[str, str]]], set[tuple[str, str]]]
        | None = None,
        batch_size: int = 5000,
        *,
        advisory_locks: tuple[int, ...] = (),
        live_placements_sql: str | None = None,
    ) -> int:
        """Lock the collection before re-confirming and pruning *placements*.

        Acquires any transaction-scoped *advisory_locks* first (matching the
        model-import lock hierarchy), then acquires ``SHARE ROW EXCLUSIVE MODE``
        on the VDB table so any concurrent ``SHARE`` lock or VDB write
        finishes before *confirm_removed* reads live state. When
        *live_placements_sql* is provided, the ``DELETE`` itself re-checks
        ``NOT EXISTS`` against live committed rows in the same statement.
        """
        if not placements or not self._table_exists():
            return 0

        target = sql.Identifier(self.schema_name, self.collection_name)
        with psycopg.connect(self.connection_string) as conn:
            with conn.cursor() as cur:
                for lock_id in advisory_locks:
                    cur.execute("SELECT pg_advisory_xact_lock(%s)", (lock_id,))
                cur.execute(
                    sql.SQL("LOCK TABLE {table} IN SHARE ROW EXCLUSIVE MODE").format(
                        table=target
                    )
                )
                confirmed = (
                    sorted(confirm_removed(set(placements)))
                    if confirm_removed is not None
                    else list(placements)
                )
                if not confirmed:
                    return 0
                return self._delete_placements_with_cursor(
                    cur,
                    confirmed,
                    batch_size,
                    keep_placement_rows=False,
                    live_placements_sql=live_placements_sql,
                )

    def publish_placements(
        self,
        records: list[list[dict[str, Any]]],
        superseded: dict[tuple[str, str], list[str]],
        *,
        expected_models: dict[str, str | None] | None = None,
        filter_current: Callable[[list[dict[str, Any]]], list[dict[str, Any]]]
        | None = None,
        batch_size: int = 500,
    ) -> int:
        """Serialize vector publication and cleanup; the lock does not cover source edits.

        When provided, expected_models maps stored row IDs to the stamps seen
        before embedding. An absent key means the placement row did not exist.
        """
        flat = [r for batch in records for r in batch]
        if not flat:
            return 0

        self.create_index()
        target = sql.Identifier(self.schema_name, self.collection_name)
        with psycopg.connect(
            self.connection_string,
            connect_timeout=int(
                os.environ.get("AUTO_ONTOLOGY_VDB_WRITE_CONNECT_TIMEOUT", "3")
            ),
        ) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    sql.SQL("LOCK TABLE {table} IN SHARE ROW EXCLUSIVE MODE").format(
                        table=target
                    )
                )
                current = filter_current(flat) if filter_current is not None else flat
                if not current:
                    return 0
                rows, _, _ = _build_copy_rows(
                    [current], upsert=False, by_placement=True
                )
                if not rows:
                    return 0
                rows, _ = _dedupe_copy_rows(rows)
                if expected_models is not None:
                    # Inline writers use random row UUIDs. Check every copy of
                    # each logical placement under the writer lock.
                    incoming = {
                        (
                            str(meta["id"]),
                            meta.get(_DATABASE_METADATA_COLUMN) or "",
                        ): meta.get("embed_model")
                        for item in current
                        if (meta := item.get("metadata")) and meta.get("id")
                    }
                    cur.execute(
                        sql.SQL(
                            "SELECT langchain_id::text, langchain_metadata ->> 'embed_model', "
                            "langchain_metadata ->> 'id', COALESCE({database}, '') "
                            "FROM {table} WHERE langchain_metadata ->> 'id' = ANY(%s)"
                        ).format(
                            table=target,
                            database=sql.Identifier(_DATABASE_METADATA_COLUMN),
                        ),
                        (list({node_id for node_id, _ in incoming}),),
                    )
                    for row_id, model, node_id, db_name in cur.fetchall():
                        placement = (node_id, db_name)
                        if placement not in incoming:
                            continue
                        if model != incoming[placement] and (
                            row_id not in expected_models
                            or expected_models[row_id] != model
                        ):
                            raise PlacementModelConflict(
                                "Embedding model changed during rebuild"
                            )
                self._upsert_copy_with_cursor(cur, target, rows, batch_size)
                written_placements = {
                    (
                        str((r.get("metadata") or {}).get("id") or ""),
                        (r.get("metadata") or {}).get(_DATABASE_METADATA_COLUMN) or "",
                    )
                    for r in current
                }
                pairs = [
                    (row_id, placement_row_id(node_id, db_name))
                    for (node_id, db_name), old_ids in superseded.items()
                    if (node_id, db_name) in written_placements
                    for row_id in old_ids
                ]
                if pairs:
                    self._delete_superseded_pairs_with_cursor(
                        cur, pairs, batch_size=1000
                    )
            conn.commit()
        return len(rows)

    def run(
        self, records: list, *, upsert: bool = False, by_placement: bool = False
    ) -> int:
        """Create the collection if needed, then write records to it."""
        self.create_index()
        return self.write_to_index(records, upsert=upsert, by_placement=by_placement)

    def close(self) -> None:
        """Release this store's handle; the process's pool stays open.

        Stores are cheap handles on one shared engine, so closing one has no
        pool to give back. :func:`dispose_engine` disposes the pool at shutdown.
        """
        self._store = None
        self._store_engine = None

    def __del__(self) -> None:
        self._store = None
