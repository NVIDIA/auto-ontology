# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""VDB initialization — data layer, semantic layer and conversation collections.

``VDB_BACKEND`` picks the store: ``postgres`` (pgvector, the default) or
``elasticsearch`` (``semantic_text`` over an NVIDIA inference endpoint). Both
implement :class:`~auto_ontology.vdb.base.VectorStore`. ``VDB_SEARCH_MODE=hybrid``
(Elasticsearch only) fuses BM25 over row names with the vector search;
``HYBRID_LEXICAL_WEIGHT`` and ``HYBRID_RANK_WINDOW`` tune the fusion.

The conversation collections stay on pgvector whichever backend is set: their
writes upsert by id and delete one conversation at a time, and their searches
embed the query in the app, none of which the Elasticsearch store does.
"""

import functools
import os

from auto_ontology.infra.elasticsearch import (
    get_elasticsearch_client,
    get_elasticsearch_config,
    get_embed_endpoint,
)
from auto_ontology.infra.postgres import get_postgres_connection_string
from auto_ontology.vdb.backend import vdb_backend, vdb_search_mode
from auto_ontology.vdb.base import VectorStore
from auto_ontology.vdb.elasticsearch import (
    DEFAULT_LEXICAL_WEIGHT,
    DEFAULT_RANK_WINDOW,
    ElasticsearchVDB,
)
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
) -> VectorStore:
    """Build the configured store for *collection_name*.

    The store is not bound to a database: a write takes its ``database_name``
    from each row's metadata and a search from its ``where`` filter. Replacing a
    database's rows is the caller's job, by id (see
    :func:`auto_ontology.utils.catalog_embed_sync.sync_catalog_embeddings`) or
    through the ``delete_by_*`` methods.
    """
    # Checked on every backend, so that hybrid on Postgres fails here.
    search_mode = vdb_search_mode()
    if vdb_backend() == "elasticsearch":
        config = get_elasticsearch_config()
        return ElasticsearchVDB(
            client=get_elasticsearch_client(config),
            index_name=f"{config.index_prefix}-{collection_name}",
            endpoint=get_embed_endpoint(config.inference_id),
            search_mode=search_mode,
            lexical_weight=float(
                os.environ.get("HYBRID_LEXICAL_WEIGHT") or DEFAULT_LEXICAL_WEIGHT
            ),
            rank_window=int(
                os.environ.get("HYBRID_RANK_WINDOW") or DEFAULT_RANK_WINDOW
            ),
        )
    return _postgres_vdb(collection_name=collection_name)


def _postgres_vdb(*, collection_name: str) -> PostgresVDB:
    """A pgvector store for *collection_name*, whatever ``VDB_BACKEND`` says."""
    return PostgresVDB(
        connection_string=get_postgres_connection_string(),
        collection_name=collection_name,
        schema_name=VDB_SCHEMA,
    )


@functools.cache
def shared_vdb(collection_name: str) -> PostgresVDB:
    """One store per conversation collection for searching, shared by the whole process.

    Each store holds its own connection pool, so a store built per query is a
    pool per query that nothing closes. A search scopes itself with a
    ``where`` filter, so the store needs no database of its own.
    """
    return _postgres_vdb(collection_name=collection_name)


def get_data_vdb() -> VectorStore:
    """Backward-compatible alias for :func:`get_vdb` (tabular / data layer)."""
    return get_vdb()


def get_semantic_vdb() -> VectorStore:
    """Build the configured store for the semantic layer."""
    return get_vdb(collection_name=SEMANTIC_VDB_COLLECTION)


def get_conversation_vdb() -> PostgresVDB:
    """Build a PostgresVDB for chat transcripts."""
    return _postgres_vdb(collection_name=CONVERSATION_VDB_COLLECTION)


def get_conversation_semantic_vdb() -> PostgresVDB:
    """Build a PostgresVDB for a transcript's graph nodes."""
    return _postgres_vdb(collection_name=CONVERSATION_SEMANTIC_VDB_COLLECTION)


def get_one_hop_path_vdb() -> PostgresVDB:
    """Build a PostgresVDB for a transcript's edges, embedded as paths."""
    return _postgres_vdb(collection_name=ONE_HOP_PATH_VDB_COLLECTION)
