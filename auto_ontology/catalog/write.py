# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Write an extracted catalog into the store, diffing against what is there."""

from datetime import datetime, timezone
import logging
import time
from typing import Any

from auto_ontology.catalog.store.db import (
    db_exists,
    update_node_property,
    delete_schema,
    delete_table,
    update_diff_from_existing_schema,
)
from auto_ontology.catalog.store.indexes import add_indices
from concurrent.futures import ThreadPoolExecutor
from auto_ontology.catalog.extract import RelationNames
from auto_ontology.catalog.model.schema import Schema
from auto_ontology.catalog.parsers import schemas_parser
from auto_ontology.catalog.sql_parse import populate_queries
from auto_ontology.catalog.store.schemas import (
    get_schemas_ids_and_names,
    add_fks,
    add_pks,
    delete_old_fks,
    reset_pks,
    existing_table_ids,
    get_schema_tables,
)
from auto_ontology.catalog.services.schema import add_schema
from auto_ontology.dal.session import write_transaction
from auto_ontology.infra.refresh_fence import inherit_refresh_fence

logger = logging.getLogger(__name__)


def populate_tabular_data(data: dict[str, Any], num_workers: int, dialect: str) -> dict:
    logger.info("Using Dialect: " + dialect)

    add_indices()

    tables_df = data["tables"]
    columns_df = data["columns"]
    unreadable: RelationNames = data.get("unreadable_tables", frozenset())

    if (tables_df is None or tables_df.empty) and not unreadable:
        if data.get("confirmed_empty") and (database := data.get("database_name")):
            # A complete empty extract means nothing in the source scope
            # survived. Keep the source itself and use the normal cascade and
            # PII cleanup for its schemas.
            with write_transaction():
                for schema in get_schemas_ids_and_names(database_name=database):
                    delete_schema(schema["schema_id"])
            logger.info("Source %s has no relations in scope", database)
        else:
            logger.warning("No complete table inventory; skipping graph population.")
        return {}

    database = data["database_name"]
    logger.info(f"Started parsing db {database}.")

    all_schemas = populate_db(tables_df, columns_df, database, num_workers, unreadable)
    unreadable_ids = existing_table_ids(database, unreadable)

    if "fks" in data:
        populate_fks(
            fks=data["fks"], database_name=database, unreadable_ids=unreadable_ids
        )

    if "pks" in data:
        populate_pks(
            pks=data["pks"], database_name=database, unreadable_ids=unreadable_ids
        )

    if "queries" in data and all_schemas:
        populate_queries(all_schemas, data["queries"], num_workers, [dialect])

    return all_schemas


def populate_db(
    tables_df,
    columns_df,
    database: str,
    num_workers: int,
    unreadable: RelationNames = frozenset(),
) -> dict[str, Schema]:
    unreadable_by_schema: dict[str, set[str]] = {}
    for schema_name, table_name in unreadable:
        unreadable_by_schema.setdefault(schema_name, set()).add(table_name)

    schemas, db_node = schemas_parser.parse_df(
        tables_df, columns_df, database_name=database
    )
    existing_db_id, loaded = db_exists(db_node)
    if not schemas and not loaded:
        # Only unreadable relations and nothing stored to preserve. Marking the
        # source as pulled would record a load that never happened.
        logger.warning(
            "No readable relations in %s and none cataloged; nothing to write.",
            database,
        )
        return schemas

    latest_timestamp = datetime.now(timezone.utc).replace(microsecond=0)

    if existing_db_id is None or not loaded:
        if existing_db_id is not None:
            db_node.replace_id(existing_db_id)

        before_adding_schemas = time.time()
        for schema_name, schema in schemas.items():
            add_schema(schema, latest_timestamp, num_workers)
            logger.info(f"Added schema {schema_name} to db.")

        update_node_property("db", str(db_node.get_id()), {"pulled": latest_timestamp})

        logger.info(f"Time took to add schemas:{time.time() - before_adding_schemas}")
        return schemas

    before_adding_schema = time.time()
    existing_schemas = get_schemas_ids_and_names(existing_db_id)
    existing_schema_names = [s["schema_name"] for s in existing_schemas]
    new_schemas = schemas.keys()
    schemas_to_add = [
        schema[1]
        for schema in schemas.items()
        if schema[0] in (set(new_schemas) - set(existing_schema_names))
    ]
    for schema in schemas_to_add:
        schema.get_db_node().replace_id(existing_db_id)
        add_schema(schema, latest_timestamp, num_workers)
        logger.info(f"Added schema {schema.get_schema_name()} to db.")

    schemas_to_update = [
        schema[1]
        for schema in schemas.items()
        if schema[0]
        in (set(new_schemas) - (set(new_schemas) - set(existing_schema_names)))
    ]
    for schema in schemas_to_update:
        schema.get_db_node().replace_id(existing_db_id)
    with ThreadPoolExecutor(num_workers) as executor:
        # list() is load-bearing: executor.map returns a lazy iterator, and an
        # exception raised in a worker is stored in its future and re-raised
        # only when that future is consumed. Left unconsumed, every failure to
        # update a schema was discarded in silence -- which is how the column
        # diff could raise on every single re-ingest without anyone noticing.
        list(
            executor.map(
                inherit_refresh_fence(
                    lambda schema: _update_schema(
                        schema,
                        latest_timestamp,
                        frozenset(
                            unreadable_by_schema.get(schema.get_schema_name(), ())
                        ),
                    )
                ),
                schemas_to_update,
            )
        )

    # delete existing - new
    schemas_to_delete = [
        schema_name
        for schema_name in existing_schema_names
        if schema_name in (set(existing_schema_names) - set(new_schemas))
    ]
    for row in existing_schemas:
        schema_name = row["schema_name"]
        if schema_name not in schemas_to_delete:
            continue
        protected = unreadable_by_schema.get(schema_name)
        if protected:
            # No tables in this schema were readable, but successful listing
            # still distinguishes confirmed drops from unreadable survivors.
            stored = get_schema_tables(database, schema_name)
            if not stored.empty and stored["table_name"].isin(protected).any():
                dropped = stored.loc[~stored["table_name"].isin(protected), "id"]
                with write_transaction():
                    for table_id in dropped:
                        delete_table(table_id)
                continue
        delete_schema(row["schema_id"])

    logger.info(f"Time took to update schemas:{time.time() - before_adding_schema}")

    # With no readable relation, only confirmed drops were applied: nothing
    # was pulled.
    if schemas:
        update_node_property("db", existing_db_id, {"pulled": latest_timestamp})
    return schemas


def populate_fks(
    fks, database_name: str, unreadable_ids: frozenset[str] = frozenset()
) -> None:
    logger.info("Adding FKs.")
    last_seen = datetime.now(timezone.utc)
    # One unit: between the insert and the sweep, the catalog holds both the
    # new FKs and the superseded ones. Failing there is less destructive than
    # the pk case below -- a re-ingest corrects it -- but the window is the
    # same and so is the fix.
    with write_transaction():
        add_fks(fks, last_seen, database_name)
        delete_old_fks(last_seen, database_name, unreadable_ids)


def populate_pks(
    pks, database_name: str, unreadable_ids: frozenset[str] = frozenset()
) -> None:
    logger.info("Adding PKs.")
    # `reset_pks` NULLs the pk of every table in the database before `add_pks`
    # writes the new ones. Autocommitted separately, a failure in between --
    # a dropped connection, a bad row -- leaves *every* table with pk = NULL
    # and nothing to recover it but a full re-ingest. The prediction graph keys
    # its entities on pk, so those tables silently stop being usable.
    with write_transaction():
        reset_pks(database_name, unreadable_ids)
        add_pks(pks, database_name)


def _update_schema(
    schema: Schema, latest_timestamp: datetime, unreadable: frozenset[str]
) -> None:
    update_diff_from_existing_schema(schema, latest_timestamp, unreadable)
    logger.info(f"Updated schema {schema.get_schema_name()} to db.")
