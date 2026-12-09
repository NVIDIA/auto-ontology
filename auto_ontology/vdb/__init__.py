# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""VDB initialization — data layer, semantic layer and conversation collections."""

import threading

from auto_ontology.infra.postgres import get_postgres_connection_string
from auto_ontology.vdb.postgres import PostgresVDB

DATA_VDB_COLLECTION: str = "data_objects_layer"
SEMANTIC_VDB_COLLECTION: str = "semantic_layer"

#: Chat transcripts, one vector per question/answer pair.
#:
#: Its own collection rather than a ``label`` inside the data layer. The two
#: hold different kinds of thing and are searched for different reasons --
#: "which table holds invoices" against a catalog, "what did I say about the
#: deadline" against a transcript -- and sharing an index means every tabular
#: query competes with however many turns a conversation happens to have. A
#: hundred-turn chat would outnumber a small catalog's nodes on its own, and
#: the losing side would be the catalog.
CONVERSATION_VDB_COLLECTION: str = "conversation"

#: What a transcript is about, one vector per graph node.
#:
#: Separate from the turn collection because the two are searched against
#: different things. A turn vector carries a transcript's wording, so it matches
#: a question that reuses it; a node vector carries a *concept*, so it matches a
#: question that asks for the thing by another name. Pooling them would also let
#: a hundred turns outvote the dozen nodes that summarise them, which is the
#: retrieval the node route exists to avoid.
CONVERSATION_SEMANTIC_VDB_COLLECTION: str = "conversation_semantic"

#: One vector per edge, embedded as the whole path it spells out:
#: ``source (type) [info] --role--> target (type) [info]``.
#:
#: A third collection rather than more rows in the node one, because a path is
#: not a node and matching it answers a different question. "What is the project
#: built with" names neither endpoint's description and no statement at all --
#: it names the *relation*, and only a vector carrying both ends and the verb
#: between them can match it. Searching nodes for that question returns the
#: project, the framework, or both, and the reader still has to guess what joins
#: them.
#:
#: One hop, hence the name. Two-hop paths are the obvious extension and are
#: quadratic in the node count, so the collection is named for its depth rather
#: than for the idea, leaving room for a sibling rather than a silent change of
#: meaning.
ONE_HOP_PATH_VDB_COLLECTION: str = "1hop_pathes"

VDB_SCHEMA: str = "vdb"


def get_vdb(
    *,
    collection_name: str = DATA_VDB_COLLECTION,
    shared: bool = False,
) -> PostgresVDB:
    """Build a PostgresVDB pointed at the local pgvector-enabled Postgres.

    The store is not bound to a database: a write takes its ``database_name``
    from each row's metadata and a search from its ``where`` filter. Replacing a
    database's rows is the caller's job, by id (see
    :func:`auto_ontology.utils.catalog_embed_sync.sync_catalog_embeddings`) or
    through the ``delete_by_*`` methods.
    """
    connection_string = get_postgres_connection_string()
    kwargs: dict = {
        "connection_string": connection_string,
        "collection_name": collection_name,
        "schema_name": VDB_SCHEMA,
        "shared": shared,
    }
    return PostgresVDB(**kwargs)


_shared: dict[str, PostgresVDB] = {}
_shared_lock = threading.Lock()


def shared_vdb(collection_name: str) -> PostgresVDB:
    """One store per collection, shared by the whole process.

    Each store holds its own connection pool, so a store built per call is a
    pool per call, and a build makes one per table (#553). Searches and the
    build's writes share this one instead: one pool per collection, created
    lazily, with the table check and store setup done once. A call scopes
    itself by the rows' ``database_name`` or a ``where`` filter, so the store
    needs no database of its own.

    The store is shared, so ``close()`` and ``with`` leave it open; only
    :func:`close_shared_vdbs` disposes it.
    """
    store = _shared.get(collection_name)
    if store is not None:
        return store
    with _shared_lock:
        store = _shared.get(collection_name)
        if store is None:
            store = get_vdb(collection_name=collection_name, shared=True)
            _shared[collection_name] = store
        return store


def close_shared_vdbs() -> None:
    """Dispose every shared store's pool; for process shutdown.

    A later :func:`shared_vdb` call builds a fresh store.
    """
    with _shared_lock:
        stores = list(_shared.values())
        _shared.clear()
    for store in stores:
        store.dispose()


def get_data_vdb() -> PostgresVDB:
    """Backward-compatible alias for :func:`get_vdb` (tabular / data layer)."""
    return get_vdb()


def get_semantic_vdb() -> PostgresVDB:
    """Build a PostgresVDB for the semantic layer."""
    return get_vdb(
        collection_name=SEMANTIC_VDB_COLLECTION,
    )


def get_conversation_vdb() -> PostgresVDB:
    """Build a PostgresVDB for chat transcripts."""
    return get_vdb(
        collection_name=CONVERSATION_VDB_COLLECTION,
    )


def get_conversation_semantic_vdb() -> PostgresVDB:
    """Build a PostgresVDB for a transcript's graph nodes."""
    return get_vdb(
        collection_name=CONVERSATION_SEMANTIC_VDB_COLLECTION,
    )


def get_one_hop_path_vdb() -> PostgresVDB:
    """Build a PostgresVDB for a transcript's edges, embedded as paths."""
    return get_vdb(
        collection_name=ONE_HOP_PATH_VDB_COLLECTION,
    )
