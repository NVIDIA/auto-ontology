# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Model YAML export and import.

Two things carry the weight here.

**The round trip must be idempotent.** Export a catalog, import it back, import
it again — the second import must create nothing. That is the plan's Done
criterion, and it exercises the `imported_id` matching that the
whole import turns on: an entity is found by the YAML id against `imported_id`
*or* the live id, so a document lands once however many times it is applied.

**Bug 3.** The catalog stores `'YES'`/`'NO'` and the old reader was `bool(...)`,
so every column in every export claimed to be nullable. It is asserted directly
against both stored values, because the failure was invisible — a bool is what
the schema expects, and `True` is a plausible one.
"""

from __future__ import annotations

from datetime import datetime, timezone
import os
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from fastapi.testclient import TestClient
    from httpx import Response

import pytest

pytest.importorskip("sqlalchemy")

from sqlalchemy import select  # noqa: E402

from auto_ontology.dal import model_interchange as mi  # noqa: E402
from auto_ontology.dal import schema as s  # noqa: E402
from auto_ontology.dal.column_attribute_reviews import (  # noqa: E402
    record_column_review,
    review_status as column_review_status,
    with_review as column_with_review,
)
from auto_ontology.dal.session import store, write_transaction  # noqa: E402
from auto_ontology.server.model_interchange.schemas import (  # noqa: E402
    AutoOntologyModelDocument,
    ModelColumnAttribute,
    ModelSemanticFk,
)
from auto_ontology.semantic.constants import SEMANTIC_SOURCE  # noqa: E402


@pytest.fixture(scope="module", autouse=True)
def require_schema():
    if not os.environ.get("POSTGRES_USER"):
        pytest.skip("POSTGRES_* not set")
    try:
        store().query_read("SELECT 1 FROM catalog_database LIMIT 1")
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"auto_ontology schema unavailable (alembic upgrade head): {exc}")


def _add(table, **values) -> str:
    return store().query_write(table.insert().values(**values).returning(table.c.id))[
        0
    ]["id"]


def _link(table, **values) -> None:
    store().query_write(table.insert().values(**values))


class World:
    """A small but complete catalog: two tables, a key, a term, an attribute."""

    def __init__(self, prefix: str) -> None:
        self.prefix = prefix
        self.database = _add(s.catalog_database, name=prefix)
        self.schema = _add(s.catalog_schema, database_id=self.database, name="public")

        self.orders = _add(
            s.catalog_table,
            schema_id=self.schema,
            name="orders",
            description="an order",
            table_type="base table",
            pk=["id"],
        )
        self.customers = _add(s.catalog_table, schema_id=self.schema, name="customers")
        self.order_id = _add(
            s.catalog_column,
            table_id=self.orders,
            name="id",
            data_type="integer",
            ordinal_position=1,
            is_nullable=False,
        )
        self.customer_ref = _add(
            s.catalog_column,
            table_id=self.orders,
            name="customer_id",
            data_type="integer",
            ordinal_position=2,
            is_nullable=True,
        )
        self.customer_id = _add(
            s.catalog_column,
            table_id=self.customers,
            name="id",
            data_type="integer",
            ordinal_position=1,
            is_nullable=False,
        )
        _link(
            s.column__foreign_key,
            source_column_id=self.customer_ref,
            target_column_id=self.customer_id,
        )
        _link(
            s.table__join,
            source_table_id=self.orders,
            target_table_id=self.customers,
            join_columns=[{"source": "customer_id", "target": "id"}],
        )

        self.term = _add(
            s.term,
            name=f"{prefix}-Order",
            description="a purchase",
            source=SEMANTIC_SOURCE,
        )
        _link(s.table__term, table_id=self.orders, term_id=self.term)
        self.attribute = _add(
            s.column_attribute,
            name=f"{prefix}-order-id",
            description="the identifier",
            source_column="id",
            term_name=f"{prefix}-Order",
            table_id=self.orders,
        )
        _link(
            s.column__has_attribute,
            column_id=self.order_id,
            attribute_id=self.attribute,
        )
        _link(s.column_attribute__term, attribute_id=self.attribute, term_id=self.term)
        _link(
            s.column__semantic_fk,
            column_id=self.customer_ref,
            attribute_id=self.attribute,
        )


def _cleanup(prefix: str) -> None:
    store().query_write(
        s.catalog_database.delete().where(s.catalog_database.c.name.like(f"{prefix}%"))
    )
    for table in (s.term, s.column_attribute, s.sql_attribute, s.custom_analysis):
        store().query_write(table.delete().where(table.c.name.like(f"{prefix}%")))


@pytest.fixture
def world():
    prefix = f"m-{uuid.uuid4().hex[:8]}"
    w = World(prefix)
    yield w
    _cleanup(prefix)


def _reid(document, seed: str):
    """Rewrite every id, as an export from another deployment would look.

    A document exported here carries this store's live ids, and the import
    matches those against `catalog_table.id` — so re-importing it *adopts* the
    rows rather than copying them, which is correct and is what
    `test_importing_onto_the_source_catalog_adopts_it` asserts. To exercise the
    create path the ids have to be foreign, which is exactly what a document
    from a different deployment has.
    """
    mapping: dict[str, str] = {}

    def new(old: str) -> str:
        return mapping.setdefault(old, f"{seed}-{uuid.uuid4().hex[:8]}")

    for database in document.data_layer.databases:
        database.id = new(database.id)
        for schema in database.schemas:
            schema.id = new(schema.id)
            for table in schema.tables:
                table.id = new(table.id)
                for column in table.columns:
                    column.id = new(column.id)
    for fk in document.data_layer.foreign_keys:
        fk.source_column_id = new(fk.source_column_id)
        fk.target_column_id = new(fk.target_column_id)
    for join in document.data_layer.joins:
        join.source_table_id = new(join.source_table_id)
        join.target_table_id = new(join.target_table_id)
    for term in document.semantic_layer.terms:
        term.id = new(term.id)
        term.represents = [new(table_id) for table_id in term.represents]
        # Names are re-seeded too. `term` is UNIQUE(name, source) and
        # `column_attribute` has a five-part merge key, so a document whose
        # entities merely *look* like existing ones collides — which is the
        # constraint doing its job, and is pinned separately below rather than
        # fought here. A genuinely foreign document has foreign names.
        term.name = f"{seed}-{term.name}"
        for attr in term.columns_attributes:
            attr.id = new(attr.id)
            attr.column_id = new(attr.column_id)
            attr.name = f"{seed}-{attr.name}"
    for fk in document.semantic_layer.semantic_fks:
        fk.column_id = new(fk.column_id)
        fk.column_attribute_id = new(fk.column_attribute_id)
    return document


def _document(world: World):
    rows = mi.fetch_export_rows([world.database])
    return mi.assemble_export_document(
        rows,
        dialect_by_db_name={world.prefix: "postgres"},
        sql_column_resolver=lambda sql, database_name: [],
    )


def _export_database(world: World, database_id: str) -> AutoOntologyModelDocument:
    return mi.assemble_export_document(
        mi.fetch_export_rows([database_id]),
        dialect_by_db_name={f"{world.prefix}-other": "postgres"},
        sql_column_resolver=lambda sql, database_name: [],
    )


@pytest.mark.parametrize(
    ("condition_column", "should_publish"),
    [("customer_id", True), ("missing_customer_id", False)],
    ids=["valid-control", "unresolved-column"],
)
def test_bound_import_does_not_publish_analysis_with_an_unresolved_column(
    world: World,
    monkeypatch: pytest.MonkeyPatch,
    condition_column: str,
    should_publish: bool,
) -> None:
    import yaml
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from sqlalchemy.exc import ProgrammingError

    from auto_ontology.connectors.postgres import PostgresDatabase
    from auto_ontology.infra.postgres import get_postgres_connection_string
    from auto_ontology.server import sql_utils
    from auto_ontology.server.model_interchange.router import router
    from auto_ontology.server.model_interchange.schemas import ModelCustomAnalysis

    # The real Postgres source and the already-ingested catalog agree. Only the
    # imported expression names a nonexistent column, not the catalog payload.
    schema = f"import_680_{uuid.uuid4().hex}"
    store().query_write(f"CREATE SCHEMA {schema}")
    try:
        store().query_write(
            f"CREATE TABLE {schema}.orders (id integer, customer_id integer)"
        )
        store().query_write(f"INSERT INTO {schema}.orders VALUES (1, 9), (2, 20)")
        store().query_write(
            s.catalog_schema.update()
            .where(s.catalog_schema.c.id == world.schema)
            .values(name=schema)
        )
        sql = (
            f"SELECT SUM(CASE WHEN {condition_column} >= 20 THEN customer_id END) "
            f"AS bulk_units FROM {schema}.orders"
        )
        # These are fixed fixture queries. The importer itself must not execute
        # user-provided SQL to determine whether it is valid.
        if should_publish:
            assert store().query_read(sql)[0]["bulk_units"] == 20
        else:
            with pytest.raises(ProgrammingError, match="does not exist"):
                store().query_read(sql)

        document = _document(world)
        name = f"{world.prefix}-bulk-units"
        document.semantic_layer.custom_analyses.append(
            ModelCustomAnalysis(
                id=f"{world.prefix}-analysis",
                name=name,
                sql=sql,
                sql_column_is=[world.customer_ref],
            )
        )
        app = FastAPI()
        app.include_router(router, prefix="/api")
        with (
            PostgresDatabase(get_postgres_connection_string()) as connector,
            TestClient(app) as client,
        ):
            # This catalog fixture has its own logical name but shares the
            # disposable PostgreSQL database with the metadata store.
            monkeypatch.setattr(connector, "_database_name", world.prefix)
            monkeypatch.setattr(sql_utils, "get_connectors", lambda: [connector])
            assert sql_utils.get_dialects(world.prefix) == ["postgres"]
            response = client.post(
                "/api/model/import?replace=false&embed=false",
                content=yaml.safe_dump(document.model_dump()),
                headers={"Content-Type": "application/yaml"},
            )
        exported = [
            analysis.sql
            for analysis in _document(world).semantic_layer.custom_analyses
            if analysis.name == name
        ]
        if should_publish:
            assert response.status_code == 200
            assert exported == [sql]
        else:
            assert response.status_code == 422
            detail = response.json()["detail"]
            assert name in detail
            assert condition_column in detail
            assert exported == [], f"HTTP {response.status_code} published {exported}"
    finally:
        store().query_write(f"DROP SCHEMA {schema} CASCADE")


# --------------------------------------------------------------------------
# Bug 3 — nullability
# --------------------------------------------------------------------------


def test_nullability_survives_the_export(world) -> None:
    """Bug 3, asserted against both stored values.

    `bool('NO')` is `True`, so before this every column exported as nullable —
    and nothing failed, because a bool is exactly what the schema expects.
    """
    document = _document(world)
    columns = {
        column.name: column
        for database in document.data_layer.databases
        for schema in database.schemas
        for table in schema.tables
        if table.name == "orders"
        for column in table.columns
    }
    assert columns["id"].is_nullable is False
    assert columns["customer_id"].is_nullable is True


def test_an_undetermined_column_exports_as_nullable() -> None:
    """NULL means the connector could not tell, and absent has always meant
    nullable — the permissive reading for a constraint we cannot prove.

    The export schema types ``is_nullable`` as a plain ``bool``, so this is the
    one place the store's three states collapse into two.
    """
    assert mi._nullable_or_default(None) is True
    assert mi._nullable_or_default(True) is True
    assert mi._nullable_or_default(False) is False


# --------------------------------------------------------------------------
# Export
# --------------------------------------------------------------------------


def test_export_carries_the_catalog(world) -> None:
    document = _document(world)
    database = document.data_layer.databases[0]

    assert database.id == world.database
    assert database.dialect == "postgres"
    tables = {table.name: table for table in database.schemas[0].tables}
    assert set(tables) == {"orders", "customers"}
    assert tables["orders"].description == "an order"
    assert tables["orders"].pk == ["id"]
    assert [c.name for c in tables["orders"].columns] == ["id", "customer_id"]


def test_export_carries_keys_joins_and_semantics(world) -> None:
    document = _document(world)

    assert [
        (fk.source_column_id, fk.target_column_id)
        for fk in document.data_layer.foreign_keys
    ] == [(world.customer_ref, world.customer_id)]
    assert [
        (j.source_table_id, j.target_table_id, j.join_columns)
        for j in document.data_layer.joins
    ] == [(world.orders, world.customers, [{"source": "customer_id", "target": "id"}])]

    term = document.semantic_layer.terms[0]
    assert term.id == world.term
    assert term.represents == [world.orders]
    assert [a.id for a in term.columns_attributes] == [world.attribute]
    assert [
        (fk.column_id, fk.column_attribute_id, fk.use_in_join_paths)
        for fk in document.semantic_layer.semantic_fks
    ] == [(world.customer_ref, world.attribute, True)]


def test_an_empty_id_list_exports_everything_not_nothing(world) -> None:
    """

    Reading it the other way would silently produce an empty document, which
    looks like a successful export of a catalog with nothing in it.
    """
    ids = {
        database.id
        for database in mi.assemble_export_document(
            mi.fetch_export_rows([]),
            dialect_by_db_name={},
            sql_column_resolver=lambda sql, database_name: [],
        ).data_layer.databases
    }
    assert world.database in ids
    # A *second* database, created here rather than assumed: the fixture builds
    # exactly one, so asserting `> 1` against whatever else happens to be in the
    # store passes only on a developer's dirty database and fails on a clean one.
    other = _add(s.catalog_database, name=f"{world.prefix}-second")
    # Down to a column: the export walks the whole hierarchy and joins through
    # catalog_column, so a database with no columns does not appear at all.
    other_schema = _add(s.catalog_schema, database_id=other, name="shop")
    other_table = _add(s.catalog_table, schema_id=other_schema, name="elsewhere")
    _add(
        s.catalog_column,
        table_id=other_table,
        name="id",
        data_type="integer",
        ordinal_position=1,
    )
    try:
        ids_again = {
            database.id
            for database in mi.assemble_export_document(
                mi.fetch_export_rows([]),
                dialect_by_db_name={},
                sql_column_resolver=lambda sql, database_name: [],
            ).data_layer.databases
        }
        assert {world.database, other} <= ids_again
    finally:
        store().query_write(
            s.catalog_database.delete().where(s.catalog_database.c.id == other)
        )


def test_validate_database_ids_rejects_an_unknown_one(world) -> None:
    mi.validate_database_ids([world.database])
    with pytest.raises(mi.UnknownDatabaseIdsError) as raised:
        mi.validate_database_ids([world.database, "no-such-database"])
    assert raised.value.database_ids == ["no-such-database"]


def test_validate_accepts_an_empty_list() -> None:
    """Empty means everything, so there is nothing to validate."""
    mi.validate_database_ids([])


def test_a_join_leaving_the_scope_is_not_exported(world) -> None:
    """Otherwise the document carries a join the importer cannot resolve."""
    other_prefix = f"{world.prefix}-other"
    other_db = _add(s.catalog_database, name=other_prefix)
    other_schema = _add(s.catalog_schema, database_id=other_db, name="public")
    outside = _add(s.catalog_table, schema_id=other_schema, name="elsewhere")
    _link(
        s.table__join,
        source_table_id=world.orders,
        target_table_id=outside,
        join_columns=[{"source": "x", "target": "y"}],
    )

    document = _document(world)
    targets = {join.target_table_id for join in document.data_layer.joins}
    assert outside not in targets
    assert world.customers in targets


# --------------------------------------------------------------------------
# The round trip
# --------------------------------------------------------------------------


def test_importing_an_export_into_an_empty_store_recreates_it(world) -> None:
    target = f"{world.prefix}-copy"
    document = _reid(_document(world), target)
    document.data_layer.databases[0].schemas[0].database_name = target
    document.semantic_layer.semantic_fks[0].use_in_join_paths = False

    try:
        summary = mi.apply_import_model(document, replace=False)

        assert summary["created"]["databases"] == 1
        assert summary["created"]["tables"] == 2
        assert summary["created"]["columns"] == 3
        assert summary["created"]["terms"] == 1
        assert summary["created"]["column_attributes"] == 1

        copied = store().query_read(
            select(s.catalog_database.c.id).where(s.catalog_database.c.name == target)
        )
        assert copied
        copied_semantic_fk = store().query_read(
            select(s.column__semantic_fk.c.use_in_join_paths)
            .select_from(
                s.column__semantic_fk.join(
                    s.catalog_column,
                    s.catalog_column.c.id == s.column__semantic_fk.c.column_id,
                )
            )
            .where(
                s.catalog_column.c.imported_id
                == document.semantic_layer.semantic_fks[0].column_id
            )
        )
        assert copied_semantic_fk == [{"use_in_join_paths": False}]
    finally:
        _cleanup(f"{world.prefix}-copy")


def test_fallback_term_provenance_survives_the_round_trip(world) -> None:
    store().query_write(
        s.term.update()
        .where(s.term.c.id == world.term)
        .values(
            generation_status="fallback",
            generation_note="the model returned no structured result",
        )
    )
    target = f"{world.prefix}-copy"
    document = _reid(_document(world), target)
    document.data_layer.databases[0].schemas[0].database_name = target
    exported_term = document.semantic_layer.terms[0]

    try:
        assert exported_term.generation_status == "fallback"
        assert (
            exported_term.generation_note == "the model returned no structured result"
        )

        mi.apply_import_model(document, replace=False)

        imported = store().query_read(
            select(s.term.c.generation_status, s.term.c.generation_note).where(
                s.term.c.imported_id == exported_term.id
            )
        )
        assert imported == [
            {
                "generation_status": "fallback",
                "generation_note": "the model returned no structured result",
            }
        ]
    finally:
        _cleanup(f"{world.prefix}-copy")


def test_the_round_trip_is_idempotent(world) -> None:
    """Idempotence.

    A second import of the same document must create nothing. This is what
    `imported_id` buys, and it is the difference between a re-import being a
    no-op and a re-import doubling the catalog.
    """
    target = f"{world.prefix}-copy"
    document = _reid(_document(world), target)
    document.data_layer.databases[0].schemas[0].database_name = target

    try:
        mi.apply_import_model(document, replace=False)
        second = mi.apply_import_model(document, replace=False)

        assert sum(second["created"].values()) == 0, second["created"]
        assert second["skipped"]["databases"] == 1
        assert second["skipped"]["tables"] == 2
        assert second["skipped"]["columns"] == 3
        assert second["skipped"]["terms"] == 1
    finally:
        _cleanup(f"{world.prefix}-copy")


def test_importing_onto_the_source_catalog_adopts_it(world) -> None:
    """The YAML ids *are* the live ids here, so nothing should be created.

    This is the `n.id = imported_id` half of the match, and the reason a first
    import onto an existing catalog does not duplicate every row.
    """
    summary = mi.apply_import_model(_document(world), replace=False)
    assert sum(summary["created"].values()) == 0, summary["created"]


def _column_review_status(attr_id: str) -> str:
    return store().query_read(
        select(column_review_status().label("status"))
        .select_from(column_with_review(s.column_attribute))
        .where(s.column_attribute.c.id == attr_id)
    )[0]["status"]


@pytest.mark.parametrize("replace", [False, True], ids=["merge", "replace"])
def test_an_import_that_adds_an_owning_column_needs_a_new_review(
    world: World, replace: bool
) -> None:
    store().query_write(
        s.column_attribute.update()
        .where(s.column_attribute.c.id == world.attribute)
        .values(certified=True)
    )
    with write_transaction():
        record_column_review(world.attribute)
    assert _column_review_status(world.attribute) == "current"
    document = _document(world)
    [term] = document.semantic_layer.terms
    [attribute] = term.columns_attributes
    term.columns_attributes.append(
        attribute.model_copy(update={"column_id": world.customer_ref})
    )

    mi.apply_import_model(document, replace=replace)

    owners = store().query_read(
        select(s.column__has_attribute.c.column_id).where(
            s.column__has_attribute.c.attribute_id == world.attribute
        )
    )
    assert {row["column_id"] for row in owners} == {
        world.order_id,
        world.customer_ref,
    }
    assert _column_review_status(world.attribute) == "incompatible"

    with write_transaction():
        record_column_review(world.attribute)
    assert _column_review_status(world.attribute) == "current"


def test_reimport_updates_semantic_fk_join_path_selection(world) -> None:
    document = _document(world)
    document.semantic_layer.semantic_fks[0].use_in_join_paths = False

    mi.apply_import_model(document, replace=False)

    selected = store().query_read(
        select(s.column__semantic_fk.c.use_in_join_paths).where(
            s.column__semantic_fk.c.column_id == world.customer_ref,
            s.column__semantic_fk.c.attribute_id == world.attribute,
        )
    )
    assert selected == [{"use_in_join_paths": False}]


def test_an_omitted_join_path_flag_preserves_a_disabled_review(world) -> None:
    """Omitted enablement is unspecified, like omitted evidence: only an
    explicit true reactivates a reviewed join a curator disabled."""
    reviewed_at = datetime(2026, 12, 15, tzinfo=timezone.utc)
    store().query_write(
        s.column__semantic_fk.update()
        .where(
            s.column__semantic_fk.c.column_id == world.customer_ref,
            s.column__semantic_fk.c.attribute_id == world.attribute,
        )
        .values(
            use_in_join_paths=False,
            method="reviewed",
            reviewed_by="curator-1",
            reviewed_at=reviewed_at,
        )
    )
    document = _document(world)
    fk = document.semantic_layer.semantic_fks[0]
    fk.use_in_join_paths = None
    fk.method = None
    fk.reviewed_by = None
    fk.reviewed_at = None

    mi.apply_import_model(document, replace=False)

    def stored() -> list[dict]:
        return store().query_read(
            select(
                s.column__semantic_fk.c.use_in_join_paths,
                s.column__semantic_fk.c.method,
                s.column__semantic_fk.c.reviewed_by,
                s.column__semantic_fk.c.reviewed_at,
            ).where(
                s.column__semantic_fk.c.column_id == world.customer_ref,
                s.column__semantic_fk.c.attribute_id == world.attribute,
            )
        )

    assert stored() == [
        {
            "use_in_join_paths": False,
            "method": "reviewed",
            "reviewed_by": "curator-1",
            "reviewed_at": reviewed_at,
        }
    ]

    fk.use_in_join_paths = True
    mi.apply_import_model(document, replace=False)
    assert stored()[0]["use_in_join_paths"] is True
    assert stored()[0]["method"] == "reviewed"


def _record_evidence(world) -> None:
    store().query_write(
        s.column__semantic_fk.update()
        .where(
            s.column__semantic_fk.c.column_id == world.customer_ref,
            s.column__semantic_fk.c.attribute_id == world.attribute,
        )
        .values(
            method="value_confirmed",
            containment=0.97,
            vector_distance=0.12,
            join_verified=True,
            rationale="holds the key's values",
        )
    )


def _stored_evidence(world) -> list[dict]:
    return store().query_read(
        select(
            s.column__semantic_fk.c.method,
            s.column__semantic_fk.c.containment,
            s.column__semantic_fk.c.vector_distance,
            s.column__semantic_fk.c.join_verified,
            s.column__semantic_fk.c.rationale,
        ).where(
            s.column__semantic_fk.c.column_id == world.customer_ref,
            s.column__semantic_fk.c.attribute_id == world.attribute,
        )
    )


def _stored_review(world) -> list[dict]:
    return store().query_read(
        select(
            s.column__semantic_fk.c.method,
            s.column__semantic_fk.c.reviewed_by,
            s.column__semantic_fk.c.reviewed_at,
        ).where(
            s.column__semantic_fk.c.column_id == world.customer_ref,
            s.column__semantic_fk.c.attribute_id == world.attribute,
        )
    )


def test_semantic_fk_evidence_is_exported(world) -> None:
    _record_evidence(world)

    fk = _document(world).semantic_layer.semantic_fks[0]

    assert (
        fk.method,
        fk.containment,
        fk.vector_distance,
        fk.join_verified,
        fk.rationale,
    ) == ("value_confirmed", 0.97, 0.12, True, "holds the key's values")


def test_reimport_replaces_semantic_fk_evidence_it_carries(world) -> None:
    _record_evidence(world)
    document = _document(world)
    fk = document.semantic_layer.semantic_fks[0]
    fk.method = "declared"
    fk.containment = fk.vector_distance = fk.join_verified = fk.rationale = None

    mi.apply_import_model(document, replace=False)

    assert _stored_evidence(world) == [
        {
            "method": "declared",
            "containment": None,
            "vector_distance": None,
            "join_verified": None,
            "rationale": None,
        }
    ]


_REVIEWED_AT = datetime(2026, 12, 9, 14, 30, tzinfo=timezone.utc)


def _record_review(world) -> None:
    store().query_write(
        s.column__semantic_fk.update()
        .where(
            s.column__semantic_fk.c.column_id == world.customer_ref,
            s.column__semantic_fk.c.attribute_id == world.attribute,
        )
        .values(method="reviewed", reviewed_by="user-1", reviewed_at=_REVIEWED_AT)
    )


def _copied_review(document) -> list[dict]:
    return store().query_read(
        select(
            s.column__semantic_fk.c.method,
            s.column__semantic_fk.c.reviewed_by,
            s.column__semantic_fk.c.reviewed_at,
        )
        .select_from(
            s.column__semantic_fk.join(
                s.catalog_column,
                s.catalog_column.c.id == s.column__semantic_fk.c.column_id,
            )
        )
        .where(
            s.catalog_column.c.imported_id
            == document.semantic_layer.semantic_fks[0].column_id
        )
    )


def test_a_review_is_exported_with_who_and_when(world) -> None:
    _record_review(world)

    fk = _document(world).semantic_layer.semantic_fks[0]

    assert fk.method == "reviewed"
    assert fk.reviewed_by == "user-1"
    assert fk.reviewed_at == _REVIEWED_AT


def test_a_review_survives_export_and_reimport(world) -> None:
    _record_review(world)
    target = f"{world.prefix}-copy"
    document = _reid(_document(world), target)
    document.data_layer.databases[0].schemas[0].database_name = target

    try:
        mi.apply_import_model(document, replace=False)

        assert _copied_review(document) == [
            {
                "method": "reviewed",
                "reviewed_by": "user-1",
                "reviewed_at": _REVIEWED_AT,
            }
        ]
    finally:
        _cleanup(f"{world.prefix}-copy")


def test_import_marks_no_link_reviewed_unless_the_file_says_so(world) -> None:
    """The world's own edge carries no review, so neither may its copy: an
    import is not a review, however often the file round-trips."""
    target = f"{world.prefix}-copy"
    document = _reid(_document(world), target)
    document.data_layer.databases[0].schemas[0].database_name = target

    try:
        mi.apply_import_model(document, replace=False)

        assert _copied_review(document) == [
            {"method": None, "reviewed_by": None, "reviewed_at": None}
        ]
    finally:
        _cleanup(f"{world.prefix}-copy")


def test_reimport_without_evidence_keeps_the_stored_evidence(world) -> None:
    _record_evidence(world)
    document = _document(world)
    fk = document.semantic_layer.semantic_fks[0]
    fk.method = fk.containment = fk.vector_distance = fk.rationale = None
    fk.join_verified = None

    mi.apply_import_model(document, replace=False)

    assert _stored_evidence(world) == [
        {
            "method": "value_confirmed",
            "containment": 0.97,
            "vector_distance": 0.12,
            "join_verified": True,
            "rationale": "holds the key's values",
        }
    ]


def test_import_drops_review_metadata_for_a_non_reviewed_method(world) -> None:
    """A document may pair review attribution with any method; only a
    reviewed edge stores it, on insertion as well as on reimport."""
    target = f"{world.prefix}-copy"
    document = _reid(_document(world), target)
    document.data_layer.databases[0].schemas[0].database_name = target
    fk = document.semantic_layer.semantic_fks[0]
    fk.method = "declared"
    fk.reviewed_by = "user-1"
    fk.reviewed_at = _REVIEWED_AT

    try:
        mi.apply_import_model(document, replace=False)

        assert _copied_review(document) == [
            {"method": "declared", "reviewed_by": None, "reviewed_at": None}
        ]
    finally:
        _cleanup(f"{world.prefix}-copy")


def test_reimport_with_an_explicit_method_clears_the_stored_review(
    world,
) -> None:
    _record_review(world)
    document = _document(world)
    fk = document.semantic_layer.semantic_fks[0]
    assert fk.method == "reviewed"
    fk.method = "declared"

    mi.apply_import_model(document, replace=False)

    assert _stored_review(world) == [
        {"method": "declared", "reviewed_by": None, "reviewed_at": None}
    ]


def test_reimport_without_a_method_keeps_the_stored_review(world) -> None:
    """The conflict rule still preserves stored evidence when the incoming
    method is absent, review included: an old export carries no method."""
    _record_review(world)
    document = _document(world)
    fk = document.semantic_layer.semantic_fks[0]
    fk.method = None
    fk.reviewed_by = None
    fk.reviewed_at = None

    mi.apply_import_model(document, replace=False)

    assert _stored_review(world) == [
        {
            "method": "reviewed",
            "reviewed_by": "user-1",
            "reviewed_at": _REVIEWED_AT,
        }
    ]


def test_an_adopted_row_is_stamped_so_the_next_import_is_faster(world) -> None:
    mi.apply_import_model(_document(world), replace=False)
    row = store().query_read(
        select(s.catalog_table.c.imported_id).where(
            s.catalog_table.c.id == world.orders
        )
    )[0]
    assert row["imported_id"] == world.orders


def test_nullability_survives_the_whole_round_trip(world) -> None:
    """Bug 3 again, end to end: export, import, re-export.

    The export path alone can look correct while the import path writes a value
    that reads back inverted; only a round trip catches that.
    """
    target = f"{world.prefix}-copy"
    document = _reid(_document(world), target)
    document.data_layer.databases[0].schemas[0].database_name = target

    try:
        mi.apply_import_model(document, replace=False)
        copied_id = store().query_read(
            select(s.catalog_database.c.id).where(s.catalog_database.c.name == target)
        )[0]["id"]

        reexported = mi.assemble_export_document(
            mi.fetch_export_rows([copied_id]),
            dialect_by_db_name={},
            sql_column_resolver=lambda sql, database_name: [],
        )
        columns = {
            column.name: column
            for schema in reexported.data_layer.databases[0].schemas
            for table in schema.tables
            if table.name == "orders"
            for column in table.columns
        }
        assert columns["id"].is_nullable is False
        assert columns["customer_id"].is_nullable is True
    finally:
        _cleanup(f"{world.prefix}-copy")


def test_an_unresolvable_reference_is_rejected(world) -> None:
    """A payload naming an id it does not carry must fail, not half-apply."""
    document = _document(world)
    document.data_layer.foreign_keys[0].target_column_id = "no-such-column"

    with pytest.raises(mi.ModelImportValidationError, match="foreign-key"):
        mi.apply_import_model(document, replace=False)


def test_a_failed_import_leaves_nothing_behind(world) -> None:
    """The whole import is one transaction — the simplification Phase 10 banked.

    A failure anywhere rolls back everything, so an import cannot leave a
    catalog with half its semantics on top.
    """
    target = f"{world.prefix}-copy"
    document = _reid(_document(world), target)
    document.data_layer.databases[0].schemas[0].database_name = target
    # A structural reference, not a `represents` entry: an unresolvable foreign
    # key endpoint is a corrupt document and still raises, whereas a term
    # representing a table outside the export is expected and now skipped.
    document.data_layer.foreign_keys[0].target_column_id = "no-such-column"

    try:
        with pytest.raises(mi.ModelImportValidationError):
            mi.apply_import_model(document, replace=False)

        assert (
            store().query_read(
                select(s.catalog_database.c.id).where(
                    s.catalog_database.c.name == target
                )
            )
            == []
        )
    finally:
        _cleanup(f"{world.prefix}-copy")


def test_two_joins_between_the_same_tables_are_rejected(world) -> None:
    """``table__join`` holds one join per table pair.

    A second join for the same pair used to reach the batched upsert, which
    Postgres refuses with a CardinalityViolation -- a 500. An Apache Ossie model
    with two relationships between the same datasets converts into exactly this.
    """
    target = f"{world.prefix}-copy"
    document = _reid(_document(world), target)
    document.data_layer.databases[0].schemas[0].database_name = target
    join = document.data_layer.joins[0]
    document.data_layer.joins.append(
        join.model_copy(update={"join_columns": [{"source": "id", "target": "id"}]})
    )

    try:
        with pytest.raises(
            mi.ModelImportValidationError,
            match=rf"{target}\.public\.orders -> {target}\.public\.customers \(2\)",
        ):
            mi.apply_import_model(document, replace=True)

        assert (
            store().query_read(
                select(s.catalog_database.c.id).where(
                    s.catalog_database.c.name == target
                )
            )
            == []
        )
    finally:
        _cleanup(f"{world.prefix}-copy")


# --------------------------------------------------------------------------
# replace
# --------------------------------------------------------------------------


def test_replacing_with_a_reexport_of_an_imported_catalog_keeps_its_ids(
    world,
) -> None:
    """Export what an import created, then replace with it: nothing is re-created.

    Rows an import created carry an ``imported_id`` that differs from their live
    id, and the export emits the live id. Replacement used to keep only the rows
    whose ``imported_id`` the payload named, so it deleted every such term and
    attribute and created it again under a new id.
    """
    target = f"{world.prefix}-copy"
    document = _reid(_document(world), target)
    document.data_layer.databases[0].schemas[0].database_name = target

    try:
        mi.apply_import_model(document, replace=False)
        copy_id = store().query_read(
            select(s.catalog_database.c.id).where(s.catalog_database.c.name == target)
        )[0]["id"]
        reexport = mi.assemble_export_document(
            mi.fetch_export_rows([copy_id]),
            dialect_by_db_name={target: "postgres"},
            sql_column_resolver=lambda sql, database_name: [],
        )
        term_ids = {term.id for term in reexport.semantic_layer.terms}
        attribute_ids = {
            attribute.id
            for term in reexport.semantic_layer.terms
            for attribute in term.columns_attributes
        }

        summary = mi.apply_import_model(reexport, replace=True)

        assert sum(summary["created"].values()) == 0, summary["created"]
        after = mi.assemble_export_document(
            mi.fetch_export_rows([copy_id]),
            dialect_by_db_name={target: "postgres"},
            sql_column_resolver=lambda sql, database_name: [],
        )
        assert {term.id for term in after.semantic_layer.terms} == term_ids
        assert {
            attribute.id
            for term in after.semantic_layer.terms
            for attribute in term.columns_attributes
        } == attribute_ids
    finally:
        _cleanup(f"{world.prefix}-copy")


def _add_semantic_fk_target(world: World) -> str:
    attribute = _add(
        s.column_attribute,
        name=f"{world.prefix}-customer-id",
        description="the customer identifier",
        source_column="id",
        term_name=f"{world.prefix}-Order",
        table_id=world.customers,
    )
    _link(s.column__has_attribute, column_id=world.customer_id, attribute_id=attribute)
    _link(s.column_attribute__term, attribute_id=attribute, term_id=world.term)
    return attribute


def _semantic_fk_pairs(column_id: str) -> set[tuple[str, bool]]:
    fk = s.column__semantic_fk.c
    return {
        (row["attribute_id"], row["use_in_join_paths"])
        for row in store().query_read(
            select(fk.attribute_id, fk.use_in_join_paths).where(
                fk.column_id == column_id
            )
        )
    }


@pytest.mark.parametrize("replace", [True, False])
def test_reimport_repoints_only_authoritative_semantic_fks(
    world: World, replace: bool
) -> None:
    target = _add_semantic_fk_target(world)
    outside = World(f"{world.prefix}-outside")
    _link(
        s.column__semantic_fk,
        column_id=world.customer_ref,
        attribute_id=outside.attribute,
    )
    _link(
        s.column__semantic_fk,
        column_id=outside.customer_ref,
        attribute_id=world.attribute,
    )

    document = _document(world)
    document.semantic_layer.semantic_fks = [
        mi.ModelSemanticFk(
            column_id=world.customer_ref,
            column_attribute_id=target,
            use_in_join_paths=False,
        )
    ]
    expected = {(target, False), (outside.attribute, True)}
    if not replace:
        expected.add((world.attribute, True))

    for _ in range(2):
        mi.apply_import_model(document, replace=replace)
        assert _semantic_fk_pairs(world.customer_ref) == expected

    assert _semantic_fk_pairs(outside.customer_ref) == {
        (outside.attribute, True),
        (world.attribute, True),
    }
    assert {
        (fk.column_attribute_id, fk.use_in_join_paths)
        for fk in _document(world).semantic_layer.semantic_fks
    } == expected - {(outside.attribute, True)}


def test_replace_with_empty_semantic_fk_list_removes_in_scope_edge(
    world: World,
) -> None:
    document = _document(world)
    document.semantic_layer.semantic_fks.clear()

    mi.apply_import_model(document, replace=True)

    assert _semantic_fk_pairs(world.customer_ref) == set()


def test_replace_keeps_existing_links_if_the_new_target_cannot_be_resolved(
    world: World,
) -> None:
    document = _document(world)
    document.semantic_layer.semantic_fks[0].column_attribute_id = "outside-the-document"

    mi.apply_import_model(document, replace=True)

    assert _semantic_fk_pairs(world.customer_ref) == {(world.attribute, True)}


@pytest.mark.parametrize("replace", [True, False])
def test_import_rejects_catalog_children_outside_the_database_scope(
    world: World, replace: bool
) -> None:
    outside = World(f"{world.prefix}-outside")
    target = _add_semantic_fk_target(world)
    document = _document(world)
    document.data_layer.databases[0].id = outside.database
    document.semantic_layer.semantic_fks[0].column_attribute_id = target

    before = _semantic_fk_pairs(world.customer_ref)
    with pytest.raises(mi.ModelImportConflictError) as error:
        mi.apply_import_model(document, replace=replace)
    assert any(
        conflict["kind"] == "identity_path_mismatch"
        and conflict["entity_type"] == "catalog_schema"
        for conflict in error.value.conflicts
    )

    assert _semantic_fk_pairs(world.customer_ref) == before
    assert _semantic_fk_pairs(outside.customer_ref) == {(outside.attribute, True)}


def test_replace_rolls_back_semantic_fk_changes_when_a_later_write_fails(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = _add_semantic_fk_target(world)
    document = _document(world)
    document.semantic_layer.semantic_fks[0].column_attribute_id = target

    def fail(*_args: object, **_kwargs: object) -> None:
        assert _semantic_fk_pairs(world.customer_ref) == {(target, True)}
        raise RuntimeError("SQL attribute import failed")

    monkeypatch.setattr(mi, "_import_sql_attributes", fail)
    with pytest.raises(RuntimeError, match="SQL attribute import failed"):
        mi.apply_import_model(document, replace=True)

    assert _semantic_fk_pairs(world.customer_ref) == {(world.attribute, True)}


def test_concurrent_replacements_do_not_merge_their_semantic_fks(world: World) -> None:
    target = _add_semantic_fk_target(world)
    first = _document(world)
    second = first.model_copy(deep=True)
    second.semantic_layer.semantic_fks[0].column_attribute_id = target
    # Prime imported IDs so incidental locks from stamping them cannot make
    # this test pass. Start with no edge for either DELETE to lock.
    mi.apply_import_model(first, replace=False)
    edge = s.column__semantic_fk
    store().query_write(edge.delete().where(edge.c.column_id == world.customer_ref))

    first_applied, release_first, second_started = Event(), Event(), Event()
    second_pid: int | None = None

    def apply_first() -> None:
        with write_transaction():
            mi.apply_import_model(first, replace=True)
            first_applied.set()
            assert release_first.wait(10)

    def apply_second() -> None:
        nonlocal second_pid
        with write_transaction():
            second_pid = store().query_read("SELECT pg_backend_pid() AS pid")[0]["pid"]
            second_started.set()
            mi.apply_import_model(second, replace=True)

    with ThreadPoolExecutor(max_workers=2) as pool:
        first_future = pool.submit(apply_first)
        try:
            assert first_applied.wait(5)
            second_future = pool.submit(apply_second)
            assert second_started.wait(5)
            deadline = time.monotonic() + 5
            while not second_future.done() and time.monotonic() < deadline:
                blocked = store().query_read(
                    "SELECT cardinality(pg_blocking_pids(:pid)) > 0 AS blocked",
                    {"pid": second_pid},
                )[0]["blocked"]
                if blocked:
                    break
                time.sleep(0.02)
            else:
                pytest.fail("the second import did not wait for the first transaction")
        finally:
            release_first.set()
        first_future.result(timeout=5)
        second_future.result(timeout=5)

    assert _semantic_fk_pairs(world.customer_ref) == {(target, True)}


def test_replace_drops_a_term_the_payload_omits(world) -> None:
    document = _document(world)
    stale = _add(
        s.term,
        name=f"{world.prefix}-Stale",
        source=SEMANTIC_SOURCE,
    )
    _link(s.table__term, table_id=world.orders, term_id=stale)

    mi.apply_import_model(document, replace=True)

    assert store().query_read(select(s.term.c.id).where(s.term.c.id == stale)) == []
    assert store().query_read(select(s.term.c.id).where(s.term.c.id == world.term))


def test_a_cross_database_term_stays_importable(world) -> None:
    """A scoped export must be importable on its own.

    A Term can be represented by tables in more than one database. `_scoped_ids`
    drops the out-of-scope ones at export, so the document only references
    tables it carries; the importer is *also* tolerant of ids it cannot resolve
    (`_remap_optional`), so a document produced elsewhere still imports.

    Belt and braces, and deliberately so: the export half keeps documents
    self-contained, the import half stops one bad reference aborting a whole
    import. Either alone leaves a gap — before both, such an export raised
    ModelImportValidationError and could not be imported anywhere.
    """
    other_prefix = f"{world.prefix}-other"
    other_db = _add(s.catalog_database, name=other_prefix)
    other_schema = _add(s.catalog_schema, database_id=other_db, name="public")
    outside = _add(s.catalog_table, schema_id=other_schema, name="elsewhere")

    shared = _add(s.term, name=f"{world.prefix}-Shared", source=SEMANTIC_SOURCE)
    _link(s.table__term, table_id=world.orders, term_id=shared)
    _link(s.table__term, table_id=outside, term_id=shared)

    document = _document(world)
    represents = {term.id: term.represents for term in document.semantic_layer.terms}
    assert represents[shared] == [world.orders], (
        "the export carries only the table this document also carries"
    )
    assert outside not in represents[shared], (
        "the out-of-scope table is dropped, so the document imports anywhere"
    )

    mi.apply_import_model(document, replace=True)

    linked = {
        row["table_id"]
        for row in store().query_read(
            select(s.table__term.c.table_id).where(s.table__term.c.term_id == shared)
        )
    }
    assert world.orders in linked, "the in-scope table is represented"


def test_replace_keeps_a_term_that_left_this_databases_scope(world) -> None:
    """A term representing a table outside the import is not `replace`'s to drop.

    The same all-or-nothing rule the reads and the reset apply: it belongs to
    that other database too.
    """
    other_prefix = f"{world.prefix}-other"
    other_db = _add(s.catalog_database, name=other_prefix)
    other_schema = _add(s.catalog_schema, database_id=other_db, name="public")
    outside = _add(s.catalog_table, schema_id=other_schema, name="elsewhere")

    document = _document(world)

    # Created *after* the export, so the payload does not mention it at all.
    shared = _add(s.term, name=f"{world.prefix}-Shared", source=SEMANTIC_SOURCE)
    _link(s.table__term, table_id=world.orders, term_id=shared)
    _link(s.table__term, table_id=outside, term_id=shared)

    mi.apply_import_model(document, replace=True)

    assert store().query_read(select(s.term.c.id).where(s.term.c.id == shared))


def test_replace_leaves_the_catalog_alone(world) -> None:
    """`replace` is about semantics; a table the payload omits is not deleted."""
    extra = _add(s.catalog_table, schema_id=world.schema, name="untouched")
    document = _document(world)
    document.data_layer.databases[0].schemas[0].tables = [
        table
        for table in document.data_layer.databases[0].schemas[0].tables
        if table.name != "untouched"
    ]

    mi.apply_import_model(document, replace=True)

    assert store().query_read(
        select(s.catalog_table.c.id).where(s.catalog_table.c.id == extra)
    )


def test_an_import_cannot_duplicate_a_term_name(world) -> None:
    """A constraint the graph did not have, and a behaviour change.

    `term` is `UNIQUE(name, source)`, so importing a document whose term shares
    a name with an existing one raises rather than creating a duplicate.

    Preflight reports the conflict before database mutation, rather than
    exposing the constraint violation to the HTTP caller.
    """
    document = _reid(_document(world), f"{world.prefix}-copy")
    document.data_layer.databases[0].schemas[0].database_name = f"{world.prefix}-copy"
    # Same name as the term already in the store, but a foreign id.
    document.semantic_layer.terms[0].name = f"{world.prefix}-Order"

    try:
        with pytest.raises(mi.ModelImportConflictError) as error:
            mi.apply_import_model(document, replace=False)
        assert any(
            conflict["entity_type"] == "term"
            and conflict["kind"] == "natural_name_conflict"
            for conflict in error.value.conflicts
        )
    finally:
        _cleanup(f"{world.prefix}-copy")


# --------------------------------------------------------------------------
# #525 — replace=true applies edits to matched terms and column attributes
# --------------------------------------------------------------------------


def _term_row(term_id: str) -> dict:
    return store().query_read(
        select(s.term.c.name, s.term.c.description).where(s.term.c.id == term_id)
    )[0]


def _attribute_row(attr_id: str) -> dict:
    return store().query_read(
        select(
            s.column_attribute.c.name,
            s.column_attribute.c.description,
            s.column_attribute.c.term_name,
        ).where(s.column_attribute.c.id == attr_id)
    )[0]


def _edited(world: World, **term_edits):
    """Export, then edit the term and its attribute as a person would."""
    document = _document(world)
    term = document.semantic_layer.terms[0]
    for field, value in term_edits.items():
        setattr(term, field, value)
    term.columns_attributes[0].description = "the order's identifier, edited"
    return document


def test_replace_applies_edits_to_matched_terms_and_attributes(world) -> None:
    """The issue's reproduction: export, edit descriptions, import with replace."""
    summary = mi.apply_import_model(
        _edited(world, description="a customer's purchase, edited"), replace=True
    )

    assert _term_row(world.term)["description"] == "a customer's purchase, edited"
    assert (
        _attribute_row(world.attribute)["description"]
        == "the order's identifier, edited"
    )
    assert summary["updated"]["terms"] == 1
    assert summary["updated"]["column_attributes"] == 1
    assert summary["skipped"]["terms"] == 0
    assert summary["conflicts"] == []


def test_replace_keeps_certified_fields_and_reports_them(world) -> None:
    store().query_write(
        s.term.update()
        .where(s.term.c.id == world.term)
        .values(description_certified=True)
    )
    store().query_write(
        s.column_attribute.update()
        .where(s.column_attribute.c.id == world.attribute)
        .values(certified=True)
    )

    summary = mi.apply_import_model(
        _edited(world, description="overwritten?"), replace=True
    )

    assert _term_row(world.term)["description"] == "a purchase"
    assert _attribute_row(world.attribute)["description"] == "the identifier"
    reported = {(c["entity"], c["field"], c["reason"]) for c in summary["conflicts"]}
    assert reported == {
        ("term", "description", "certified"),
        ("column_attribute", "description", "certified"),
    }
    assert summary["updated"]["terms"] == 0


def test_replace_renames_a_term_and_its_attributes_follow(world) -> None:
    new_name = f"{world.prefix}-Purchase"

    mi.apply_import_model(_edited(world, name=new_name), replace=True)

    assert _term_row(world.term)["name"] == new_name
    assert _attribute_row(world.attribute)["term_name"] == new_name


def test_preflight_projects_attribute_keys_through_term_renames(world: World) -> None:
    """A retained attribute moves with its renamed Term before new rows insert."""
    old_name = f"{world.prefix}-Order"
    new_name = f"{world.prefix}-Purchase"
    other_name = f"{world.prefix}-Other"
    other_term = _add(
        s.term,
        name=other_name,
        description="another concept",
        source=SEMANTIC_SOURCE,
    )
    _link(s.table__term, table_id=world.orders, term_id=other_term)

    document = _document(world)
    terms = {term.id: term for term in document.semantic_layer.terms}
    terms[world.term].name = new_name
    terms[other_term].name = old_name
    terms[other_term].columns_attributes.append(
        ModelColumnAttribute(
            id=f"{world.prefix}-new-attribute",
            name=f"{world.prefix}-order-id",
            description="the replacement identifier",
            column_id=world.order_id,
        )
    )
    document.semantic_layer.terms.sort(key=lambda term: term.id != world.term)

    mi.apply_import_model(document, replace=True)

    assert _attribute_row(world.attribute)["term_name"] == new_name
    rows = store().query_read(
        select(s.column_attribute.c.term_name).where(
            s.column_attribute.c.name == f"{world.prefix}-order-id"
        )
    )
    assert {row["term_name"] for row in rows} == {new_name, old_name}


def test_a_rename_onto_another_terms_name_is_reported_not_fatal(world) -> None:
    taken = f"{world.prefix}-Taken"
    _add(s.term, name=taken, source=SEMANTIC_SOURCE)

    summary = mi.apply_import_model(_edited(world, name=taken), replace=True)

    assert _term_row(world.term)["name"] == f"{world.prefix}-Order"
    assert ("term", "name", "name in use") in {
        (c["entity"], c["field"], c["reason"]) for c in summary["conflicts"]
    }


def test_an_additive_import_still_leaves_matched_rows_alone(world) -> None:
    summary = mi.apply_import_model(
        _edited(world, description="not applied without replace"), replace=False
    )

    assert _term_row(world.term)["description"] == "a purchase"
    assert summary["skipped"]["terms"] == 1
    assert summary["updated"]["terms"] == 0


def test_an_identical_replace_import_updates_nothing(world) -> None:
    summary = mi.apply_import_model(_document(world), replace=True)

    assert sum(summary["updated"].values()) == 0
    assert summary["skipped"]["terms"] == 1


def test_replace_queues_changed_rows_for_reembedding(world) -> None:
    from auto_ontology.server.model_interchange.embed import ImportEmbedBuffer

    buffer = ImportEmbedBuffer()

    mi.apply_import_model(
        _edited(world, description="re-embed me"), replace=True, embed_buffer=buffer
    )

    assert {world.term, world.attribute} <= buffer.replaced_semantic_ids
    assert _queued(buffer, world.term)


def test_an_identical_import_records_its_matched_ids_for_backfill(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#970: a retry of an import whose embed failed must reach the rows it
    committed, which it now matches and creates nothing for. Only ids are
    recorded; the flush finds which placements are missing."""
    from auto_ontology.server.model_interchange.embed import ImportEmbedBuffer

    monkeypatch.setattr(mi, "embeddings_configured", lambda: True)

    buffer = ImportEmbedBuffer()

    mi.apply_import_model(_document(world), replace=True, embed_buffer=buffer)

    assert buffer.semantic_rows == []
    assert buffer.data_rows == []
    assert {world.term, world.attribute} <= set(buffer.backfill_semantic_ids)
    assert set(buffer.matched_table_ids) == {world.orders, world.customers}
    assert len(buffer.matched_table_ids) == len(set(buffer.matched_table_ids))


def test_semantic_placements_match_the_rows_built(world: World) -> None:
    """The cheap lookup must name exactly the placements the rows will have."""
    ids = [world.term, world.attribute]

    built = {
        (row["metadata"]["id"], row["metadata"]["database_name"] or "")
        for row in mi.build_semantic_rows(ids)
    }

    assert mi.fetch_semantic_placements(ids) == built
    assert (world.term, world.prefix) in built
    assert (world.attribute, world.prefix) in built


def test_catalog_placements_match_the_rows_built(world: World) -> None:
    tables = [world.orders, world.customers]

    built = {
        (row["metadata"]["id"], row["metadata"]["database_name"])
        for row in mi.build_catalog_rows(tables)
    }
    placements = mi.fetch_catalog_placements(tables)

    assert set(placements) == built
    assert placements[(world.customer_ref, world.prefix)] == world.orders
    assert placements[(world.orders, world.prefix)] == world.orders


def test_matched_tables_are_labelled_with_their_stored_database(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Not with whatever name the document gave the schema's database."""
    from auto_ontology.server.model_interchange.embed import ImportEmbedBuffer

    monkeypatch.setattr(mi, "embeddings_configured", lambda: True)
    document = _document(world)
    for db in document.data_layer.databases:
        for schema in db.schemas:
            schema.database_name = "an-alias"
    buffer = ImportEmbedBuffer()

    mi.apply_import_model(document, replace=True, embed_buffer=buffer)

    rows = mi.build_catalog_rows(buffer.matched_table_ids)
    assert rows
    assert {row["metadata"]["database_name"] for row in rows} == {world.prefix}
    assert {name for _, name in mi.fetch_catalog_placements([world.orders])} == {
        world.prefix
    }


def test_committed_rows_are_read_in_batches(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each id is a bind parameter; one read of every id fails past 65,535."""
    ids = [world.term, world.attribute]
    whole = mi._committed_semantic_rows(ids)
    placements = mi.fetch_semantic_placements(ids)

    monkeypatch.setattr(mi, "_ID_BATCH", 1)

    assert mi._committed_semantic_rows(ids) == whole
    assert mi.fetch_semantic_placements(ids) == placements


def test_committed_rows_for_more_ids_than_postgres_binds(world: World) -> None:
    ids = [world.term, *(f"absent-{i}" for i in range(70_000))]

    rows, built = mi._committed_semantic_rows(ids)

    assert built == {world.term}
    assert {node_id for node_id, _ in mi.fetch_semantic_placements(ids)} == {world.term}
    assert set(mi.fetch_catalog_placements([world.orders, *ids[1:]])) == set(
        mi.fetch_catalog_placements([world.orders])
    )


def test_an_additive_import_records_nothing_for_backfill(world: World) -> None:
    """Only a replacing import, which needs catalog-wide edit rights, repairs."""
    from auto_ontology.server.model_interchange.embed import ImportEmbedBuffer

    buffer = ImportEmbedBuffer()

    mi.apply_import_model(_document(world), replace=False, embed_buffer=buffer)

    assert buffer.backfill_semantic_ids == []
    assert buffer.matched_table_ids == []


def test_nothing_is_recorded_for_backfill_without_an_embed_key(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The flush would skip it."""
    from auto_ontology.server.model_interchange.embed import ImportEmbedBuffer

    monkeypatch.setattr(mi, "embeddings_configured", lambda: False)
    buffer = ImportEmbedBuffer()

    mi.apply_import_model(_document(world), replace=True, embed_buffer=buffer)

    assert buffer.backfill_semantic_ids == []
    assert buffer.matched_table_ids == []


def test_replaced_rows_are_not_also_recorded_for_backfill(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    from auto_ontology.server.model_interchange.embed import ImportEmbedBuffer

    monkeypatch.setattr(mi, "embeddings_configured", lambda: True)

    buffer = ImportEmbedBuffer()

    mi.apply_import_model(
        _edited(world, description="re-embed me"), replace=True, embed_buffer=buffer
    )

    assert not set(buffer.backfill_semantic_ids) & buffer.replaced_semantic_ids


def _attribute_columns(attr_id: str) -> set[str]:
    return {
        row["column_id"]
        for row in store().query_read(
            select(s.column__has_attribute.c.column_id).where(
                s.column__has_attribute.c.attribute_id == attr_id
            )
        )
    }


def test_a_rename_alone_reembeds_the_terms_attributes(world: World) -> None:
    """The rename rewrites each attribute's term_name, which its vector embeds,
    so the attribute is re-embedded even when nothing else about it changed."""
    from auto_ontology.server.model_interchange.embed import ImportEmbedBuffer

    document = _document(world)
    new_name = f"{world.prefix}-Purchase"
    document.semantic_layer.terms[0].name = new_name
    buffer = ImportEmbedBuffer()

    summary = mi.apply_import_model(document, replace=True, embed_buffer=buffer)

    assert _attribute_row(world.attribute)["term_name"] == new_name
    assert world.attribute in buffer.replaced_semantic_ids
    assert _queued(buffer, world.attribute)
    assert summary["updated"]["column_attributes"] == 1


def test_a_rejected_rename_keeps_attributes_on_the_stored_name(world: World) -> None:
    """A certified name keeps its value, so the attributes must keep copying it:
    the Term's attribute list is matched through term_name."""
    from auto_ontology.dal.terms import fetch_column_attributes_by_term_id

    store().query_write(
        s.term.update().where(s.term.c.id == world.term).values(name_certified=True)
    )
    document = _document(world)
    document.semantic_layer.terms[0].name = f"{world.prefix}-Rejected"

    summary = mi.apply_import_model(document, replace=True)

    stored = f"{world.prefix}-Order"
    assert _term_row(world.term)["name"] == stored
    assert _attribute_row(world.attribute)["term_name"] == stored
    assert [a["id"] for a in fetch_column_attributes_by_term_id(world.term)] == [
        world.attribute
    ]
    assert ("term", "name", "certified") in {
        (c["entity"], c["field"], c["reason"]) for c in summary["conflicts"]
    }


def test_moving_an_attribute_replaces_its_column_link(world: World) -> None:
    document = _document(world)
    document.semantic_layer.terms[0].columns_attributes[
        0
    ].column_id = world.customer_ref

    mi.apply_import_model(document, replace=True)
    again = mi.apply_import_model(document, replace=True)

    assert _attribute_columns(world.attribute) == {world.customer_ref}
    assert _attribute_row(world.attribute)["term_name"] == f"{world.prefix}-Order"
    assert again["updated"]["column_attributes"] == 0


def _shared_attribute_document(world: World) -> AutoOntologyModelDocument:
    """The attribute linked to orders.id and orders.customer_id, declared once
    per column, the stored source (orders.id) first and the other last."""
    _link(
        s.column__has_attribute,
        column_id=world.customer_ref,
        attribute_id=world.attribute,
    )
    document = _document(world)
    declarations = document.semantic_layer.terms[0].columns_attributes
    order = {world.order_id: 0, world.customer_ref: 1}
    declarations.sort(key=lambda declaration: order[declaration.column_id])
    assert [d.column_id for d in declarations] == [world.order_id, world.customer_ref]
    return document


def test_a_shared_attribute_keeps_every_declared_link(world: World) -> None:
    """An unchanged export of an attribute on two columns re-imports as is:
    neither link is dropped, and nothing counts as updated or re-embedded."""
    from auto_ontology.server.model_interchange.embed import ImportEmbedBuffer

    document = _shared_attribute_document(world)
    buffer = ImportEmbedBuffer()

    summary = mi.apply_import_model(document, replace=True, embed_buffer=buffer)

    assert _attribute_columns(world.attribute) == {world.order_id, world.customer_ref}
    stored_source = store().query_read(
        select(s.column_attribute.c.source_column).where(
            s.column_attribute.c.id == world.attribute
        )
    )[0]["source_column"]
    assert stored_source == "id"
    assert summary["updated"]["column_attributes"] == 0
    assert world.attribute not in buffer.replaced_semantic_ids


def test_every_declared_column_is_linked(world: World) -> None:
    document = _shared_attribute_document(world)
    store().query_write(
        s.column__has_attribute.delete().where(
            s.column__has_attribute.c.column_id == world.customer_ref
        )
    )

    summary = mi.apply_import_model(document, replace=True)

    assert _attribute_columns(world.attribute) == {world.order_id, world.customer_ref}
    assert summary["updated"]["column_attributes"] == 1


def test_a_link_the_document_drops_is_removed(world: World) -> None:
    from auto_ontology.server.model_interchange.embed import ImportEmbedBuffer

    document = _shared_attribute_document(world)
    declarations = document.semantic_layer.terms[0].columns_attributes
    del declarations[1]
    buffer = ImportEmbedBuffer()

    summary = mi.apply_import_model(document, replace=True, embed_buffer=buffer)

    assert _attribute_columns(world.attribute) == {world.order_id}
    assert summary["updated"]["column_attributes"] == 1
    # The vectors follow the links, so a removed link re-embeds.
    assert world.attribute in buffer.replaced_semantic_ids


def test_a_scoped_import_keeps_links_to_other_databases(world: World) -> None:
    """The document describes only its own database's columns, so a shared
    attribute's link into another database is not the import's to remove."""
    other_db = _add(s.catalog_database, name=f"{world.prefix}-other")
    other_schema = _add(s.catalog_schema, database_id=other_db, name="public")
    other_table = _add(s.catalog_table, schema_id=other_schema, name="returns")
    other_column = _add(
        s.catalog_column,
        table_id=other_table,
        name="order_id",
        data_type="integer",
        ordinal_position=1,
        is_nullable=True,
    )
    _link(s.column__has_attribute, column_id=other_column, attribute_id=world.attribute)
    document = _document(world)

    summary = mi.apply_import_model(document, replace=True)

    assert _attribute_columns(world.attribute) == {world.order_id, other_column}
    assert summary["updated"]["column_attributes"] == 0


def test_a_scoped_import_keeps_an_out_of_scope_attribute_source(
    world: World,
) -> None:
    """A retained external link remains the shared attribute's merge identity."""
    other_db = _add(s.catalog_database, name=f"{world.prefix}-other")
    other_schema = _add(s.catalog_schema, database_id=other_db, name="public")
    other_table = _add(s.catalog_table, schema_id=other_schema, name="returns")
    other_column = _add(
        s.catalog_column,
        table_id=other_table,
        name="return_id",
        data_type="integer",
        ordinal_position=1,
        is_nullable=False,
    )
    _link(s.column__has_attribute, column_id=other_column, attribute_id=world.attribute)
    store().query_write(
        s.column_attribute.update()
        .where(s.column_attribute.c.id == world.attribute)
        .values(source_column="return_id", table_id=other_table)
    )
    document = _document(world)

    summary = mi.apply_import_model(document, replace=True)

    row = store().query_read(
        select(
            s.column_attribute.c.source_column,
            s.column_attribute.c.table_id,
        ).where(s.column_attribute.c.id == world.attribute)
    )[0]
    assert _attribute_columns(world.attribute) == {world.order_id, other_column}
    assert (row["source_column"], row["table_id"]) == ("return_id", other_table)
    assert summary["updated"]["column_attributes"] == 0


def _other_database_column(world: World) -> tuple[str, str]:
    """A table and column in a second database, which the world's Term also
    represents. Named under the world's prefix so the fixture cleans it up."""
    other_db = _add(s.catalog_database, name=f"{world.prefix}-other")
    other_schema = _add(s.catalog_schema, database_id=other_db, name="sales")
    other_table = _add(s.catalog_table, schema_id=other_schema, name="returns")
    other_column = _add(
        s.catalog_column,
        table_id=other_table,
        name="order_id",
        data_type="integer",
        ordinal_position=1,
        is_nullable=True,
    )
    return other_table, other_column


def _queued(buffer, live_id: str) -> list[dict]:
    # The transaction queues ids; the flush builds each group's rows
    # from committed state, so build them here the same way.
    rows = list(buffer.semantic_rows)
    for ids in (
        buffer.replaced_semantic_ids,
        buffer.own_repair_semantic_ids,
        buffer.repair_semantic_ids,
    ):
        if live_id in ids:
            rows.extend(mi.build_committed_semantic_rows([live_id])[0])
    return [r for r in rows if r["metadata"].get("id") == live_id]


@pytest.mark.parametrize("outside_link", ["has_attribute", "semantic_fk", None])
def test_replace_keeps_an_omitted_attribute_used_outside_scope(
    world: World, outside_link: str | None
) -> None:
    """An attribute anchored in scope but used by a column in another
    database is shared, like a Term represented there. A scoped replacement
    that omits it must not delete it and cascade to the outside database's
    link, including a reviewed semantic FK. With no outside use (the None
    case, where its only links are the world's in-scope ones) the omitted
    attribute is still deleted, so the guard cannot widen into keeping
    every linked attribute."""
    other_table, other_column = _other_database_column(world)
    if outside_link == "has_attribute":
        _link(
            s.column__has_attribute,
            column_id=other_column,
            attribute_id=world.attribute,
        )
    elif outside_link == "semantic_fk":
        _link(
            s.column__semantic_fk,
            column_id=other_column,
            attribute_id=world.attribute,
            method="reviewed",
            reviewed_by="reviewer-1",
            reviewed_at=datetime(2026, 12, 15, tzinfo=timezone.utc),
        )
    document = _document(world)
    declarations = document.semantic_layer.terms[0].columns_attributes
    declarations[:] = [d for d in declarations if d.id != world.attribute]
    document.semantic_layer.semantic_fks[:] = [
        fk
        for fk in document.semantic_layer.semantic_fks
        if fk.column_attribute_id != world.attribute
    ]

    mi.apply_import_model(document, replace=True)

    stored = store().query_read(
        select(s.column_attribute.c.id).where(
            s.column_attribute.c.id == world.attribute
        )
    )
    if outside_link is None:
        assert stored == []
        assert _attribute_columns(world.attribute) == set()
        return
    assert stored
    # The document dropped the attribute, so its undeclared in-scope
    # semantic FK goes either way.
    in_scope_edge = store().query_read(
        select(s.column__semantic_fk.c.column_id).where(
            s.column__semantic_fk.c.column_id == world.customer_ref,
            s.column__semantic_fk.c.attribute_id == world.attribute,
        )
    )
    assert in_scope_edge == []
    if outside_link == "has_attribute":
        # An outside owner remains, so the in-scope owner link goes and
        # the attribute re-anchors on the outside column.
        assert _attribute_columns(world.attribute) == {other_column}
        anchor = store().query_read(
            select(
                s.column_attribute.c.source_column,
                s.column_attribute.c.table_id,
            ).where(s.column_attribute.c.id == world.attribute)
        )
        assert anchor == [{"source_column": "order_id", "table_id": other_table}]
    else:
        # The in-scope owner link is the attribute's only one, and the
        # outside reviewed edge resolves its target column through it, so
        # it stays and the edge still resolves end to end.
        from auto_ontology.dal.attributes import fetch_semantic_fk_ends

        assert _attribute_columns(world.attribute) == {world.order_id}
        edge = store().query_read(
            select(
                s.column__semantic_fk.c.method,
                s.column__semantic_fk.c.reviewed_by,
            ).where(s.column__semantic_fk.c.column_id == other_column)
        )
        assert edge == [{"method": "reviewed", "reviewed_by": "reviewer-1"}]
        ends = fetch_semantic_fk_ends(f"{world.prefix}-other")
        assert [
            (e["source_column_id"], e["target_attribute_id"], e["target_table_name"])
            for e in ends
        ] == [(other_column, world.attribute, "orders")]


def test_replace_keeps_a_declared_fk_to_an_omitted_shared_attribute(
    world: World,
) -> None:
    """Export emits semantic FKs by source column and attributes by Term,
    so a document can declare an FK against an attribute it does not
    declare. That partial reference is protected: the edge and the owner
    link it resolves through survive a scoped replacement, even when an
    outside owner would otherwise let both be removed."""
    _, other_column = _other_database_column(world)
    _link(
        s.column__has_attribute,
        column_id=other_column,
        attribute_id=world.attribute,
    )
    document = _document(world)
    declarations = document.semantic_layer.terms[0].columns_attributes
    declarations[:] = [d for d in declarations if d.id != world.attribute]
    assert any(
        fk.column_attribute_id == world.attribute
        for fk in document.semantic_layer.semantic_fks
    )

    mi.apply_import_model(document, replace=True)

    assert _attribute_columns(world.attribute) == {world.order_id, other_column}
    edge = store().query_read(
        select(s.column__semantic_fk.c.column_id).where(
            s.column__semantic_fk.c.column_id == world.customer_ref,
            s.column__semantic_fk.c.attribute_id == world.attribute,
        )
    )
    assert edge == [{"column_id": world.customer_ref}]


def test_replace_keeps_a_declared_fk_target_with_no_outside_use(
    world: World,
) -> None:
    """The same partial reference with no outside use at all: the declared
    FK target must not be deleted as an omitted attribute, or the delete
    cascades to the very FK row the document declares."""
    document = _document(world)
    declarations = document.semantic_layer.terms[0].columns_attributes
    declarations[:] = [d for d in declarations if d.id != world.attribute]
    assert any(
        fk.column_attribute_id == world.attribute
        for fk in document.semantic_layer.semantic_fks
    )

    mi.apply_import_model(document, replace=True)

    stored = store().query_read(
        select(s.column_attribute.c.id).where(
            s.column_attribute.c.id == world.attribute
        )
    )
    assert stored
    assert _attribute_columns(world.attribute) == {world.order_id}
    edge = store().query_read(
        select(s.column__semantic_fk.c.column_id).where(
            s.column__semantic_fk.c.column_id == world.customer_ref,
            s.column__semantic_fk.c.attribute_id == world.attribute,
        )
    )
    assert edge == [{"column_id": world.customer_ref}]


def test_replace_removes_undeclared_fks_to_a_protected_attribute(
    world: World,
) -> None:
    """Protecting a declared FK's omitted target covers only that row: an
    undeclared in-scope FK to the same attribute is still replaced away,
    reviewed or not."""
    document = _document(world)
    declarations = document.semantic_layer.terms[0].columns_attributes
    declarations[:] = [d for d in declarations if d.id != world.attribute]
    # Linked after the export, so the document does not declare this pair.
    _link(
        s.column__semantic_fk,
        column_id=world.customer_id,
        attribute_id=world.attribute,
        method="reviewed",
        reviewed_by="reviewer-1",
        reviewed_at=datetime(2026, 12, 15, tzinfo=timezone.utc),
    )

    mi.apply_import_model(document, replace=True)

    edges = store().query_read(
        select(s.column__semantic_fk.c.column_id).where(
            s.column__semantic_fk.c.attribute_id == world.attribute
        )
    )
    assert edges == [{"column_id": world.customer_ref}]
    assert _attribute_columns(world.attribute) == {world.order_id}


@pytest.mark.parametrize("declared_by", ["live_id", "imported_id"])
def test_replace_keeps_undeclared_fk_to_attribute_declared_by_either_id(
    world: World, declared_by: str
) -> None:
    """Mixed identities must classify consistently: the document declares
    the attribute by one of its ids and names it in a semantic FK by the
    other. The attribute is declared either way, so it is not a protected
    omitted target and an undeclared reviewed FK to it survives."""
    foreign = f"{world.prefix}-foreign-attribute"
    store().query_write(
        s.column_attribute.update()
        .where(s.column_attribute.c.id == world.attribute)
        .values(imported_id=foreign)
    )
    document = _document(world)
    declarations = document.semantic_layer.terms[0].columns_attributes
    assert any(d.id == world.attribute for d in declarations)
    if declared_by == "imported_id":
        for declaration in declarations:
            if declaration.id == world.attribute:
                declaration.id = foreign
    else:
        for fk in document.semantic_layer.semantic_fks:
            if fk.column_attribute_id == world.attribute:
                fk.column_attribute_id = foreign
    # Linked after the export from a column the document does not declare,
    # so no authoritative replacement covers this pair. Only the
    # protected-target deletion could remove it, and the attribute is
    # declared, so it must not.
    returns = _add(s.catalog_table, schema_id=world.schema, name="returns")
    return_ref = _add(
        s.catalog_column,
        table_id=returns,
        name="order_ref",
        data_type="integer",
        ordinal_position=1,
        is_nullable=True,
    )
    _link(
        s.column__semantic_fk,
        column_id=return_ref,
        attribute_id=world.attribute,
        method="reviewed",
        reviewed_by="reviewer-1",
        reviewed_at=datetime(2026, 12, 15, tzinfo=timezone.utc),
    )

    mi.apply_import_model(document, replace=True)

    edges = store().query_read(
        select(
            s.column__semantic_fk.c.column_id,
            s.column__semantic_fk.c.method,
            s.column__semantic_fk.c.reviewed_by,
        )
        .where(s.column__semantic_fk.c.attribute_id == world.attribute)
        .order_by(s.column__semantic_fk.c.column_id)
    )
    assert {edge["column_id"] for edge in edges} == {
        world.customer_ref,
        return_ref,
    }
    reviewed = [edge for edge in edges if edge["column_id"] == return_ref]
    assert reviewed[0]["method"] == "reviewed"
    assert reviewed[0]["reviewed_by"] == "reviewer-1"


def test_scoped_replacement_keep_lists_bind_as_single_arrays() -> None:
    """Keep lists travel as one array parameter each, deduplicated, however
    many ids the document declares: an expanding ``NOT IN`` binds one
    parameter per id (twice, for live and imported ids) and PostgreSQL
    rejects a statement past 65,535 of them."""
    from sqlalchemy.dialects import postgresql

    from auto_ontology.server.model_interchange.schemas import (
        ModelColumnAttribute,
        ModelCustomAnalysis,
        ModelSqlAttribute,
        ModelTerm,
    )

    ids = [f"keep-{n}" for n in range(3000)] * 2
    document = AutoOntologyModelDocument()
    document.semantic_layer.terms = [
        ModelTerm(
            id="term-1",
            columns_attributes=[ModelColumnAttribute(id=i) for i in ids],
        )
    ]
    document.semantic_layer.sql_attributes.manual = [
        ModelSqlAttribute(id=i) for i in ids
    ]
    document.semantic_layer.custom_analyses = [ModelCustomAnalysis(id=i) for i in ids]

    deletions = mi._scoped_semantic_deletions(document, ["db-1"])

    assert deletions
    for table, predicate in deletions:
        compiled = select(1).where(predicate).compile(dialect=postgresql.dialect())
        binds = {id(bind): bind for bind in compiled.binds.values()}.values()
        assert not any(bind.expanding for bind in binds), table.name
        for bind in binds:
            if isinstance(bind.value, list):
                assert bind.value == sorted(set(bind.value)), table.name


def test_replace_protects_a_declared_fk_named_by_live_id(world: World) -> None:
    """Export emits live ids even on rows an earlier import created under a
    foreign id, so declared-pair protection must match live id or
    imported_id, not coalesce(imported_id, id). The document carries no
    evidence for the declared pair, so if protection misses it and the row
    is deleted and re-inserted, its reviewed evidence is gone."""
    store().query_write(
        s.catalog_column.update()
        .where(s.catalog_column.c.id == world.customer_ref)
        .values(imported_id=f"{world.prefix}-foreign-customer-ref")
    )
    store().query_write(
        s.column__semantic_fk.update()
        .where(s.column__semantic_fk.c.column_id == world.customer_ref)
        .values(
            method="reviewed",
            reviewed_by="reviewer-1",
            reviewed_at=datetime(2026, 12, 15, tzinfo=timezone.utc),
        )
    )
    document = _document(world)
    declarations = document.semantic_layer.terms[0].columns_attributes
    declarations[:] = [d for d in declarations if d.id != world.attribute]
    # Linked after the export, so the document does not declare this pair;
    # the retained declaration carries no evidence (method=None below).
    _link(
        s.column__semantic_fk,
        column_id=world.customer_id,
        attribute_id=world.attribute,
    )
    for fk in document.semantic_layer.semantic_fks:
        fk.method = None
        fk.reviewed_by = None
        fk.reviewed_at = None

    mi.apply_import_model(document, replace=True)

    edges = store().query_read(
        select(
            s.column__semantic_fk.c.column_id,
            s.column__semantic_fk.c.method,
            s.column__semantic_fk.c.reviewed_by,
        ).where(s.column__semantic_fk.c.attribute_id == world.attribute)
    )
    assert edges == [
        {
            "column_id": world.customer_ref,
            "method": "reviewed",
            "reviewed_by": "reviewer-1",
        }
    ]


def test_replace_keeps_fks_to_an_out_of_scope_attribute(world: World) -> None:
    """An attribute anchored and owned in another database is not this
    import's to replace FKs against: declaring one pair must not make the
    undeclared pair replaceable."""
    other_table, other_column = _other_database_column(world)
    _link(
        s.column__has_attribute,
        column_id=other_column,
        attribute_id=world.attribute,
    )
    store().query_write(
        s.column__has_attribute.delete().where(
            s.column__has_attribute.c.column_id == world.order_id
        )
    )
    store().query_write(
        s.column_attribute.update()
        .where(s.column_attribute.c.id == world.attribute)
        .values(source_column="order_id", table_id=other_table)
    )
    _link(
        s.column__semantic_fk,
        column_id=world.customer_id,
        attribute_id=world.attribute,
        method="reviewed",
        reviewed_by="reviewer-1",
        reviewed_at=datetime(2026, 12, 15, tzinfo=timezone.utc),
    )
    document = _document(world)
    declarations = document.semantic_layer.terms[0].columns_attributes
    declarations[:] = [d for d in declarations if d.id != world.attribute]
    # Declare exactly one pair against the outside attribute, as a
    # hand-edited scoped document would.
    from auto_ontology.server.model_interchange.schemas import ModelSemanticFk

    document.semantic_layer.semantic_fks[:] = [
        ModelSemanticFk(
            column_id=world.customer_ref,
            column_attribute_id=world.attribute,
        )
    ]

    mi.apply_import_model(document, replace=True)

    edges = store().query_read(
        select(s.column__semantic_fk.c.column_id)
        .where(s.column__semantic_fk.c.attribute_id == world.attribute)
        .order_by(s.column__semantic_fk.c.column_id)
    )
    assert {e["column_id"] for e in edges} == {world.customer_ref, world.customer_id}


def test_replace_reattempts_a_blocked_anchor_transfer(world: World) -> None:
    """When the surviving owner's merge key collides, the first replacement
    keeps the stale in-scope anchor. A repeat after the collision clears
    must reattempt the transfer instead of leaving split ownership."""
    from auto_ontology.server.model_interchange.embed import ImportEmbedBuffer

    other_table, other_column = _other_database_column(world)
    _link(
        s.column__has_attribute,
        column_id=other_column,
        attribute_id=world.attribute,
    )
    stored = store().query_read(
        select(
            s.column_attribute.c.name,
            s.column_attribute.c.term_name,
            s.column_attribute.c.source,
        ).where(s.column_attribute.c.id == world.attribute)
    )[0]
    collision = _add(
        s.column_attribute,
        name=stored["name"],
        term_name=stored["term_name"],
        source=stored["source"],
        source_column="order_id",
        table_id=other_table,
    )
    document = _document(world)
    declarations = document.semantic_layer.terms[0].columns_attributes
    declarations[:] = [d for d in declarations if d.id != world.attribute]
    document.semantic_layer.semantic_fks[:] = [
        fk
        for fk in document.semantic_layer.semantic_fks
        if fk.column_attribute_id != world.attribute
    ]

    mi.apply_import_model(document, replace=True)

    anchor = store().query_read(
        select(s.column_attribute.c.table_id).where(
            s.column_attribute.c.id == world.attribute
        )
    )
    assert anchor == [{"table_id": world.orders}]
    assert _attribute_columns(world.attribute) == {other_column}

    store().query_write(
        s.column_attribute.delete().where(s.column_attribute.c.id == collision)
    )
    buffer = ImportEmbedBuffer()
    mi.apply_import_model(document, replace=True, embed_buffer=buffer)

    anchor = store().query_read(
        select(
            s.column_attribute.c.source_column,
            s.column_attribute.c.table_id,
        ).where(s.column_attribute.c.id == world.attribute)
    )
    assert anchor == [{"source_column": "order_id", "table_id": other_table}]
    assert world.attribute in buffer.repair_semantic_ids


def test_replace_does_not_requeue_an_outside_only_attribute(world: World) -> None:
    """Outside-only ownership under a declared Term is not a handoff: an
    attribute that never had an owner in scope keeps its vectors untouched."""
    from auto_ontology.server.model_interchange.embed import ImportEmbedBuffer

    other_table, other_column = _other_database_column(world)
    outside = _add(
        s.column_attribute,
        name=f"{world.prefix}-returned-order",
        description="the returned order",
        source_column="order_id",
        term_name=f"{world.prefix}-Order",
        table_id=other_table,
    )
    _link(s.column__has_attribute, column_id=other_column, attribute_id=outside)
    _link(s.column_attribute__term, attribute_id=outside, term_id=world.term)
    buffer = ImportEmbedBuffer()

    mi.apply_import_model(_document(world), replace=True, embed_buffer=buffer)

    assert outside not in buffer.repair_semantic_ids
    assert _queued(buffer, outside) == []
    pending = store().query_read(
        select(s.column_attribute.c.embedding_repair_pending).where(
            s.column_attribute.c.id == outside
        )
    )
    assert pending == [{"embedding_repair_pending": False}]


def test_repeat_replace_requeues_a_successors_vectors(world: World) -> None:
    """A successor kept under another database's ownership is rediscovered
    on a repeat import, so a skipped or interrupted embedding flush can be
    repaired by re-running the same document."""
    from auto_ontology.server.model_interchange.embed import ImportEmbedBuffer

    _, other_column = _other_database_column(world)
    _link(
        s.column__has_attribute,
        column_id=other_column,
        attribute_id=world.attribute,
    )
    document = _document(world)
    declarations = document.semantic_layer.terms[0].columns_attributes
    declarations[:] = [d for d in declarations if d.id != world.attribute]
    document.semantic_layer.semantic_fks[:] = [
        fk
        for fk in document.semantic_layer.semantic_fks
        if fk.column_attribute_id != world.attribute
    ]

    mi.apply_import_model(document, replace=True)
    pending = store().query_read(
        select(s.column_attribute.c.embedding_repair_pending).where(
            s.column_attribute.c.id == world.attribute
        )
    )
    assert pending == [{"embedding_repair_pending": True}]
    buffer = ImportEmbedBuffer()
    mi.apply_import_model(document, replace=True, embed_buffer=buffer)

    assert world.attribute in buffer.repair_semantic_ids
    assert {
        r["metadata"]["database_name"] for r in _queued(buffer, world.attribute)
    } == {f"{world.prefix}-other"}


def test_surviving_owners_unchanged_replace_requeues_pending_repair(
    world: World,
) -> None:
    """A pending handoff is also repaired by the surviving owner's own
    unchanged replacing import, not only by repeating the omitting import.
    Backfill alone would keep stale-but-present vectors and the former
    owner's obsolete placement, so the attribute must be replaced."""
    from auto_ontology.server.model_interchange.embed import ImportEmbedBuffer

    other_table, other_column = _other_database_column(world)
    _link(s.table__term, table_id=other_table, term_id=world.term)
    _link(
        s.column__has_attribute,
        column_id=other_column,
        attribute_id=world.attribute,
    )
    document = _document(world)
    declarations = document.semantic_layer.terms[0].columns_attributes
    declarations[:] = [d for d in declarations if d.id != world.attribute]
    document.semantic_layer.semantic_fks[:] = [
        fk
        for fk in document.semantic_layer.semantic_fks
        if fk.column_attribute_id != world.attribute
    ]

    mi.apply_import_model(document, replace=True)
    pending = store().query_read(
        select(s.column_attribute.c.embedding_repair_pending).where(
            s.column_attribute.c.id == world.attribute
        )
    )
    assert pending == [{"embedding_repair_pending": True}]

    other_db = store().query_read(
        select(s.catalog_schema.c.database_id)
        .select_from(
            s.catalog_table.join(
                s.catalog_schema,
                s.catalog_schema.c.id == s.catalog_table.c.schema_id,
            )
        )
        .where(s.catalog_table.c.id == other_table)
    )[0]["database_id"]
    survivor = mi.assemble_export_document(
        mi.fetch_export_rows([other_db]),
        dialect_by_db_name={f"{world.prefix}-other": "postgres"},
        sql_column_resolver=lambda sql, database_name: [],
    )
    assert world.attribute in {
        attr.id
        for term in survivor.semantic_layer.terms
        for attr in term.columns_attributes
    }
    buffer = ImportEmbedBuffer()
    summary = mi.apply_import_model(survivor, replace=True, embed_buffer=buffer)

    assert summary["updated"]["column_attributes"] == 0
    assert world.attribute in buffer.repair_semantic_ids
    assert world.attribute not in buffer.backfill_semantic_ids
    assert {
        r["metadata"]["database_name"] for r in _queued(buffer, world.attribute)
    } == {f"{world.prefix}-other"}


def _make_pending(world: World) -> tuple[str, str]:
    """Take the attribute's in-scope owner so it is pending repair under
    the other database's owner, with no embedding flush."""
    other_table, other_column = _other_database_column(world)
    _link(s.table__term, table_id=other_table, term_id=world.term)
    _link(
        s.column__has_attribute,
        column_id=other_column,
        attribute_id=world.attribute,
    )
    document = _document(world)
    declarations = document.semantic_layer.terms[0].columns_attributes
    declarations[:] = [d for d in declarations if d.id != world.attribute]
    document.semantic_layer.semantic_fks[:] = [
        fk
        for fk in document.semantic_layer.semantic_fks
        if fk.column_attribute_id != world.attribute
    ]
    mi.apply_import_model(document, replace=True)
    pending = store().query_read(
        select(s.column_attribute.c.embedding_repair_pending).where(
            s.column_attribute.c.id == world.attribute
        )
    )
    assert pending == [{"embedding_repair_pending": True}]
    return other_table, other_column


def test_pending_repair_requeues_when_only_a_semantic_fk_names_it(
    world: World,
) -> None:
    """A pending attribute referenced only by a semantic FK, not declared
    as a term attribute, is still owed repair by a replacing import. An
    additive import does not repair it and leaves the marker set."""
    from auto_ontology.server.model_interchange.embed import ImportEmbedBuffer

    _make_pending(world)
    document = _document(world)
    for term in document.semantic_layer.terms:
        term.columns_attributes[:] = [
            d for d in term.columns_attributes if d.id != world.attribute
        ]
    document.semantic_layer.semantic_fks[:] = [
        fk
        for fk in document.semantic_layer.semantic_fks
        if fk.column_attribute_id != world.attribute
    ]
    document.semantic_layer.semantic_fks.append(
        ModelSemanticFk(
            column_id=world.customer_ref, column_attribute_id=world.attribute
        )
    )

    additive = ImportEmbedBuffer()
    mi.apply_import_model(document, replace=False, embed_buffer=additive)
    assert world.attribute not in additive.repair_semantic_ids
    pending = store().query_read(
        select(s.column_attribute.c.embedding_repair_pending).where(
            s.column_attribute.c.id == world.attribute
        )
    )
    assert pending == [{"embedding_repair_pending": True}]

    buffer = ImportEmbedBuffer()
    mi.apply_import_model(document, replace=True, embed_buffer=buffer)

    assert world.attribute in buffer.repair_semantic_ids
    assert world.attribute not in buffer.backfill_semantic_ids
    assert {
        r["metadata"]["database_name"] for r in _queued(buffer, world.attribute)
    } == {f"{world.prefix}-other"}


def test_pending_repair_requeues_fk_only_with_owner_in_scope(
    world: World,
) -> None:
    """Same invariant when the surviving owner is inside the import scope:
    the attribute is neither declared nor omitted, only named by an FK
    from an in-scope column, and must still be repaired."""
    from auto_ontology.server.model_interchange.embed import ImportEmbedBuffer

    other_table, other_column = _make_pending(world)
    other_db = store().query_read(
        select(s.catalog_schema.c.database_id)
        .select_from(
            s.catalog_table.join(
                s.catalog_schema,
                s.catalog_schema.c.id == s.catalog_table.c.schema_id,
            )
        )
        .where(s.catalog_table.c.id == other_table)
    )[0]["database_id"]
    survivor = mi.assemble_export_document(
        mi.fetch_export_rows([other_db]),
        dialect_by_db_name={f"{world.prefix}-other": "postgres"},
        sql_column_resolver=lambda sql, database_name: [],
    )
    for term in survivor.semantic_layer.terms:
        term.columns_attributes[:] = [
            d for d in term.columns_attributes if d.id != world.attribute
        ]
    survivor.semantic_layer.semantic_fks[:] = [
        fk
        for fk in survivor.semantic_layer.semantic_fks
        if fk.column_attribute_id != world.attribute
    ]
    survivor.semantic_layer.semantic_fks.append(
        ModelSemanticFk(column_id=other_column, column_attribute_id=world.attribute)
    )

    buffer = ImportEmbedBuffer()
    mi.apply_import_model(survivor, replace=True, embed_buffer=buffer)

    assert world.attribute in buffer.repair_semantic_ids
    assert world.attribute not in buffer.backfill_semantic_ids
    assert {
        r["metadata"]["database_name"] for r in _queued(buffer, world.attribute)
    } == {f"{world.prefix}-other"}


def test_pending_repair_changed_by_the_import_stays_in_its_own_bucket(
    world: World,
) -> None:
    """A pending attribute this import itself changes -- here through a
    Term rename rewriting its term_name -- is still published by the
    repair protocol (write before prune, marker cleared only on a
    complete write), in its own bucket apart from both the import's
    unmarked rows and the backlog, so no flush step can delete another
    step's fresh vectors or lose this one's placements to an
    interruption. Its rows come from committed state."""
    from auto_ontology.server.model_interchange.embed import ImportEmbedBuffer

    _make_pending(world)
    document = _document(world)
    document.semantic_layer.terms[0].name = f"{world.prefix}-Purchase"
    buffer = ImportEmbedBuffer()

    summary = mi.apply_import_model(document, replace=True, embed_buffer=buffer)

    assert world.attribute in buffer.own_repair_semantic_ids
    assert world.attribute not in buffer.replaced_semantic_ids
    assert world.attribute not in buffer.repair_semantic_ids
    assert world.attribute not in buffer.backfill_semantic_ids
    assert [
        r for r in buffer.semantic_rows if r["metadata"].get("id") == world.attribute
    ] == []
    own_rows = _queued(buffer, world.attribute)
    assert {r["metadata"]["database_name"] for r in own_rows} == {
        f"{world.prefix}-other"
    }
    assert all(f"{world.prefix}-Purchase" in r["text"] for r in own_rows)
    assert summary["pending_embed"]["own_repair_ids"] == len(
        buffer.own_repair_semantic_ids
    )


def test_scoped_deletion_handoff_is_own_repair_not_backlog(world: World) -> None:
    """A handoff this import causes by removing the in-scope owner is
    this import's own repair, apart from unrelated pending backlog."""
    from auto_ontology.server.model_interchange.embed import ImportEmbedBuffer

    other_table, other_column = _other_database_column(world)
    _link(s.table__term, table_id=other_table, term_id=world.term)
    _link(
        s.column__has_attribute,
        column_id=other_column,
        attribute_id=world.attribute,
    )
    backlog = _add(
        s.column_attribute,
        name=f"{world.prefix}-backlog",
        description="already pending",
        source_column="order_id",
        term_name=f"{world.prefix}-Order",
        table_id=other_table,
        embedding_repair_pending=True,
    )
    _link(s.column__has_attribute, column_id=other_column, attribute_id=backlog)
    _link(s.column_attribute__term, attribute_id=backlog, term_id=world.term)
    document = _document(world)
    declarations = document.semantic_layer.terms[0].columns_attributes
    declarations[:] = [d for d in declarations if d.id != world.attribute]
    document.semantic_layer.semantic_fks[:] = [
        fk
        for fk in document.semantic_layer.semantic_fks
        if fk.column_attribute_id != world.attribute
    ]
    buffer = ImportEmbedBuffer()

    summary = mi.apply_import_model(document, replace=True, embed_buffer=buffer)

    assert world.attribute in buffer.own_repair_semantic_ids
    assert world.attribute not in buffer.repair_semantic_ids
    assert backlog in buffer.repair_semantic_ids
    assert backlog not in buffer.own_repair_semantic_ids
    assert summary["pending_embed"]["own_repair_ids"] == len(
        buffer.own_repair_semantic_ids
    )
    assert summary["pending_embed"]["repair_ids"] == len(buffer.repair_semantic_ids)


def test_repeat_replace_requeues_a_successor_when_the_term_is_omitted(
    world: World,
) -> None:
    """The repeat document may omit the shared Term itself, not just the
    attribute: the pending marker, not a declared Term, is what rediscovers
    the successor. An outside-only attribute with no marker stays untouched,
    so the marker remains the bound."""
    from auto_ontology.server.model_interchange.embed import ImportEmbedBuffer

    other_table, other_column = _other_database_column(world)
    _link(s.table__term, table_id=other_table, term_id=world.term)
    _link(
        s.column__has_attribute,
        column_id=other_column,
        attribute_id=world.attribute,
    )
    outside = _add(
        s.column_attribute,
        name=f"{world.prefix}-returned-order",
        description="the returned order",
        source_column="order_id",
        term_name=f"{world.prefix}-Order",
        table_id=other_table,
    )
    _link(s.column__has_attribute, column_id=other_column, attribute_id=outside)
    _link(s.column_attribute__term, attribute_id=outside, term_id=world.term)
    document = _document(world)
    declarations = document.semantic_layer.terms[0].columns_attributes
    declarations[:] = [d for d in declarations if d.id != world.attribute]
    document.semantic_layer.semantic_fks[:] = [
        fk
        for fk in document.semantic_layer.semantic_fks
        if fk.column_attribute_id != world.attribute
    ]

    mi.apply_import_model(document, replace=True)
    pending = store().query_read(
        select(s.column_attribute.c.embedding_repair_pending).where(
            s.column_attribute.c.id == world.attribute
        )
    )
    assert pending == [{"embedding_repair_pending": True}]

    document.semantic_layer.terms[:] = []
    document.semantic_layer.semantic_fks[:] = []
    buffer = ImportEmbedBuffer()
    mi.apply_import_model(document, replace=True, embed_buffer=buffer)

    assert world.attribute in buffer.repair_semantic_ids
    assert {
        r["metadata"]["database_name"] for r in _queued(buffer, world.attribute)
    } == {f"{world.prefix}-other"}
    assert outside not in buffer.repair_semantic_ids
    assert _queued(buffer, outside) == []


@pytest.mark.parametrize("outside_owner", [True, False])
@pytest.mark.parametrize("anchor_outside", [True, False])
def test_replace_keeps_links_a_scoped_export_cannot_carry(
    world: World, outside_owner: bool, anchor_outside: bool
) -> None:
    """Re-importing an unchanged scoped export must not delete what the
    export could not contain: the attribute's Term is represented only in
    the other database, so the export carries neither the attribute nor
    the reviewed FK to it. The FK and its attribution, the owner links,
    the anchor and the attribute itself all survive, and no pending
    handoff is created."""
    other_table, other_column = _other_database_column(world)
    store().query_write(
        s.table__term.delete().where(s.table__term.c.term_id == world.term)
    )
    _link(s.table__term, table_id=other_table, term_id=world.term)
    if outside_owner:
        _link(
            s.column__has_attribute,
            column_id=other_column,
            attribute_id=world.attribute,
        )
    if anchor_outside:
        store().query_write(
            s.column_attribute.update()
            .where(s.column_attribute.c.id == world.attribute)
            .values(source_column="order_id", table_id=other_table)
        )
    reviewed_at = datetime(2026, 12, 15, tzinfo=timezone.utc)
    store().query_write(
        s.column__semantic_fk.update()
        .where(s.column__semantic_fk.c.attribute_id == world.attribute)
        .values(method="reviewed", reviewed_by="reviewer-1", reviewed_at=reviewed_at)
    )
    document = _document(world)
    assert document.semantic_layer.terms == []
    assert document.semantic_layer.semantic_fks == []

    mi.apply_import_model(document, replace=True)

    edges = store().query_read(
        select(
            s.column__semantic_fk.c.column_id,
            s.column__semantic_fk.c.method,
            s.column__semantic_fk.c.reviewed_by,
            s.column__semantic_fk.c.reviewed_at,
        ).where(s.column__semantic_fk.c.attribute_id == world.attribute)
    )
    assert edges == [
        {
            "column_id": world.customer_ref,
            "method": "reviewed",
            "reviewed_by": "reviewer-1",
            "reviewed_at": reviewed_at,
        }
    ]
    owners = {world.order_id, other_column} if outside_owner else {world.order_id}
    assert _attribute_columns(world.attribute) == owners
    stored = store().query_read(
        select(
            s.column_attribute.c.source_column,
            s.column_attribute.c.table_id,
            s.column_attribute.c.embedding_repair_pending,
        ).where(s.column_attribute.c.id == world.attribute)
    )
    assert stored == [
        {
            "source_column": "order_id" if anchor_outside else "id",
            "table_id": other_table if anchor_outside else world.orders,
            "embedding_repair_pending": False,
        }
    ]


@pytest.mark.parametrize("outside_owner", [False, True])
def test_scoped_replace_removes_a_visible_attribute_anchored_outside(
    world: World, outside_owner: bool
) -> None:
    """The exporter carries an attribute by its represented Term and its
    in-scope owner, ignoring the anchor, so a scoped replacement that
    drops it must remove it even when the anchor sits in another
    database. With no outside use the stale-anchored attribute goes
    whole, or the next export would emit it again; with an outside
    owner, only the in-scope owner link and FK go and the handoff is
    marked pending."""
    other_table, other_column = _other_database_column(world)
    if outside_owner:
        _link(
            s.column__has_attribute,
            column_id=other_column,
            attribute_id=world.attribute,
        )
    store().query_write(
        s.column_attribute.update()
        .where(s.column_attribute.c.id == world.attribute)
        .values(source_column="order_id", table_id=other_table)
    )
    store().query_write(
        s.column__semantic_fk.update()
        .where(s.column__semantic_fk.c.attribute_id == world.attribute)
        .values(
            method="reviewed",
            reviewed_by="reviewer-1",
            reviewed_at=datetime(2026, 12, 15, tzinfo=timezone.utc),
        )
    )
    document = _document(world)
    declarations = document.semantic_layer.terms[0].columns_attributes
    assert any(d.id == world.attribute for d in declarations)
    assert any(
        fk.column_attribute_id == world.attribute
        for fk in document.semantic_layer.semantic_fks
    )
    declarations[:] = [d for d in declarations if d.id != world.attribute]
    document.semantic_layer.semantic_fks[:] = [
        fk
        for fk in document.semantic_layer.semantic_fks
        if fk.column_attribute_id != world.attribute
    ]

    mi.apply_import_model(document, replace=True)

    edges = store().query_read(
        select(s.column__semantic_fk.c.column_id).where(
            s.column__semantic_fk.c.attribute_id == world.attribute
        )
    )
    assert edges == []
    stored = store().query_read(
        select(s.column_attribute.c.embedding_repair_pending).where(
            s.column_attribute.c.id == world.attribute
        )
    )
    if outside_owner:
        assert _attribute_columns(world.attribute) == {other_column}
        assert stored == [{"embedding_repair_pending": True}]
    else:
        assert stored == []
        assert _attribute_columns(world.attribute) == set()


def test_scoped_replace_keeps_only_the_declared_pair_for_an_outside_anchored_target(
    world: World,
) -> None:
    """A partial document declaring one FK against an omitted attribute
    anchored outside the scope protects only that pair: every other
    in-scope FK to the attribute is replaced away, reviewed or not."""
    other_table, _ = _other_database_column(world)
    store().query_write(
        s.column_attribute.update()
        .where(s.column_attribute.c.id == world.attribute)
        .values(source_column="order_id", table_id=other_table)
    )
    document = _document(world)
    declarations = document.semantic_layer.terms[0].columns_attributes
    declarations[:] = [d for d in declarations if d.id != world.attribute]
    assert any(
        fk.column_attribute_id == world.attribute
        for fk in document.semantic_layer.semantic_fks
    )
    # Linked after the export, so the document does not declare this pair.
    _link(
        s.column__semantic_fk,
        column_id=world.customer_id,
        attribute_id=world.attribute,
        method="reviewed",
        reviewed_by="reviewer-1",
        reviewed_at=datetime(2026, 12, 15, tzinfo=timezone.utc),
    )

    mi.apply_import_model(document, replace=True)

    edges = store().query_read(
        select(s.column__semantic_fk.c.column_id).where(
            s.column__semantic_fk.c.attribute_id == world.attribute
        )
    )
    assert edges == [{"column_id": world.customer_ref}]
    assert _attribute_columns(world.attribute) == {world.order_id}


def test_scoped_replace_removes_in_scope_fk_when_only_outside_fk_keeps_attribute(
    world: World,
) -> None:
    """An attribute anchored outside the scope, owned only inside it and
    targeted by an FK from outside: the dropped in-scope FK goes, but
    the attribute and its only owner link stay, because the outside
    edge resolves its target column through that link."""
    other_table, other_column = _other_database_column(world)
    store().query_write(
        s.column_attribute.update()
        .where(s.column_attribute.c.id == world.attribute)
        .values(source_column="order_id", table_id=other_table)
    )
    _link(
        s.column__semantic_fk,
        column_id=other_column,
        attribute_id=world.attribute,
        method="reviewed",
        reviewed_by="reviewer-1",
        reviewed_at=datetime(2026, 12, 15, tzinfo=timezone.utc),
    )
    document = _document(world)
    declarations = document.semantic_layer.terms[0].columns_attributes
    assert any(d.id == world.attribute for d in declarations)
    declarations[:] = [d for d in declarations if d.id != world.attribute]
    document.semantic_layer.semantic_fks[:] = [
        fk
        for fk in document.semantic_layer.semantic_fks
        if fk.column_attribute_id != world.attribute
    ]

    mi.apply_import_model(document, replace=True)

    edges = store().query_read(
        select(s.column__semantic_fk.c.column_id).where(
            s.column__semantic_fk.c.attribute_id == world.attribute
        )
    )
    assert edges == [{"column_id": other_column}]
    assert _attribute_columns(world.attribute) == {world.order_id}


def test_unchanged_round_trip_keeps_a_visible_attribute_anchored_outside(
    world: World,
) -> None:
    """Guard: re-importing the unchanged export of a scope whose visible
    attribute is anchored outside it deletes nothing. The stale anchor
    settles onto the declared owner, which marks the repair pending
    until its vectors publish."""
    other_table, _ = _other_database_column(world)
    store().query_write(
        s.column_attribute.update()
        .where(s.column_attribute.c.id == world.attribute)
        .values(source_column="order_id", table_id=other_table)
    )
    document = _document(world)
    assert any(
        d.id == world.attribute
        for d in document.semantic_layer.terms[0].columns_attributes
    )

    mi.apply_import_model(document, replace=True)

    assert _attribute_columns(world.attribute) == {world.order_id}
    edges = store().query_read(
        select(s.column__semantic_fk.c.column_id).where(
            s.column__semantic_fk.c.attribute_id == world.attribute
        )
    )
    assert edges == [{"column_id": world.customer_ref}]
    stored = store().query_read(
        select(
            s.column_attribute.c.source_column,
            s.column_attribute.c.table_id,
            s.column_attribute.c.embedding_repair_pending,
        ).where(s.column_attribute.c.id == world.attribute)
    )
    assert stored == [
        {
            "source_column": "id",
            "table_id": world.orders,
            "embedding_repair_pending": True,
        }
    ]


def test_anchor_retry_does_not_take_a_key_the_import_creates(world: World) -> None:
    """A pending anchor retry must not reserve the merge key a new
    attribute in the same document needs: the document's writes win, the
    retry stays pending while its destination is occupied, and a later
    import settles it once the key is free again. The repair marker
    clears only once the anchor is settled."""
    from auto_ontology.server.model_interchange import embed

    other_table, other_column = _other_database_column(world)
    _link(s.table__term, table_id=other_table, term_id=world.term)
    _link(
        s.column__has_attribute,
        column_id=other_column,
        attribute_id=world.attribute,
    )
    stored = store().query_read(
        select(
            s.column_attribute.c.name,
            s.column_attribute.c.term_name,
            s.column_attribute.c.source,
        ).where(s.column_attribute.c.id == world.attribute)
    )[0]
    collision = _add(
        s.column_attribute,
        name=stored["name"],
        term_name=stored["term_name"],
        source=stored["source"],
        source_column="order_id",
        table_id=other_table,
    )
    document = _document(world)
    declarations = document.semantic_layer.terms[0].columns_attributes
    declarations[:] = [d for d in declarations if d.id != world.attribute]
    document.semantic_layer.semantic_fks[:] = [
        fk
        for fk in document.semantic_layer.semantic_fks
        if fk.column_attribute_id != world.attribute
    ]
    mi.apply_import_model(document, replace=True)
    assert _attribute_columns(world.attribute) == {other_column}

    store().query_write(
        s.column_attribute.delete().where(s.column_attribute.c.id == collision)
    )
    other_db = store().query_read(
        select(s.catalog_schema.c.database_id)
        .select_from(
            s.catalog_table.join(
                s.catalog_schema,
                s.catalog_schema.c.id == s.catalog_table.c.schema_id,
            )
        )
        .where(s.catalog_table.c.id == other_table)
    )[0]["database_id"]

    # X stays declared: omitting a visible attribute from a replacing
    # import deletes it, anchor outside the scope or not, so the
    # collision is built by declaring the replacement beside it.
    survivor = _export_database(world, other_db)
    term = next(t for t in survivor.semantic_layer.terms if t.id == world.term)
    survivor.semantic_layer.semantic_fks[:] = [
        fk
        for fk in survivor.semantic_layer.semantic_fks
        if fk.column_attribute_id != world.attribute
    ]
    term.columns_attributes.append(
        ModelColumnAttribute(
            id=f"{world.prefix}-replacement-attribute",
            name=stored["name"],
            description="the replacement",
            column_id=other_column,
        )
    )

    mi.apply_import_model(survivor, replace=True)

    created = store().query_read(
        select(s.column_attribute.c.id).where(
            s.column_attribute.c.imported_id == f"{world.prefix}-replacement-attribute"
        )
    )
    assert len(created) == 1
    assert _attribute_columns(created[0]["id"]) == {other_column}
    pending = store().query_read(
        select(
            s.column_attribute.c.source_column,
            s.column_attribute.c.table_id,
            s.column_attribute.c.embedding_repair_pending,
        ).where(s.column_attribute.c.id == world.attribute)
    )
    assert pending == [
        {
            "source_column": "id",
            "table_id": world.orders,
            "embedding_repair_pending": True,
        }
    ]
    # Vectors alone do not settle a handoff whose anchor is still stale.
    embed._clear_embedding_repair_pending({world.attribute})
    marker = store().query_read(
        select(s.column_attribute.c.embedding_repair_pending).where(
            s.column_attribute.c.id == world.attribute
        )
    )
    assert marker == [{"embedding_repair_pending": True}]

    # Once the document no longer needs the key, the retry settles.
    # X stays declared, for the same reason as above.
    settled_document = _export_database(world, other_db)
    for settled_term in settled_document.semantic_layer.terms:
        settled_term.columns_attributes[:] = [
            d for d in settled_term.columns_attributes if d.id != created[0]["id"]
        ]
    mi.apply_import_model(settled_document, replace=True)
    settled = store().query_read(
        select(
            s.column_attribute.c.source_column,
            s.column_attribute.c.table_id,
        ).where(s.column_attribute.c.id == world.attribute)
    )
    assert settled == [{"source_column": "order_id", "table_id": other_table}]
    embed._clear_embedding_repair_pending({world.attribute})
    marker = store().query_read(
        select(s.column_attribute.c.embedding_repair_pending).where(
            s.column_attribute.c.id == world.attribute
        )
    )
    assert marker == [{"embedding_repair_pending": False}]


def _pending_declared_collision(world: World) -> tuple[str, str, str, str, dict]:
    """Pending X anchored in the first database, linked only to the second,
    where a replacement attribute occupies X's destination merge key.

    Returns (other_db, other_table, other_column, replacement_id, stored).
    """
    other_table, other_column = _other_database_column(world)
    _link(s.table__term, table_id=other_table, term_id=world.term)
    _link(
        s.column__has_attribute,
        column_id=other_column,
        attribute_id=world.attribute,
    )
    stored = store().query_read(
        select(
            s.column_attribute.c.name,
            s.column_attribute.c.term_name,
            s.column_attribute.c.source,
        ).where(s.column_attribute.c.id == world.attribute)
    )[0]
    collision = _add(
        s.column_attribute,
        name=stored["name"],
        term_name=stored["term_name"],
        source=stored["source"],
        source_column="order_id",
        table_id=other_table,
    )
    document = _document(world)
    declarations = document.semantic_layer.terms[0].columns_attributes
    declarations[:] = [d for d in declarations if d.id != world.attribute]
    document.semantic_layer.semantic_fks[:] = [
        fk
        for fk in document.semantic_layer.semantic_fks
        if fk.column_attribute_id != world.attribute
    ]
    mi.apply_import_model(document, replace=True)
    assert _attribute_columns(world.attribute) == {other_column}

    store().query_write(
        s.column_attribute.delete().where(s.column_attribute.c.id == collision)
    )
    other_db = store().query_read(
        select(s.catalog_schema.c.database_id)
        .select_from(
            s.catalog_table.join(
                s.catalog_schema,
                s.catalog_schema.c.id == s.catalog_table.c.schema_id,
            )
        )
        .where(s.catalog_table.c.id == other_table)
    )[0]["database_id"]

    # X stays declared beside the replacement: omitting a visible
    # attribute from a replacing import deletes it, anchor outside
    # the scope or not.
    survivor = _export_database(world, other_db)
    term = next(t for t in survivor.semantic_layer.terms if t.id == world.term)
    survivor.semantic_layer.semantic_fks[:] = [
        fk
        for fk in survivor.semantic_layer.semantic_fks
        if fk.column_attribute_id != world.attribute
    ]
    term.columns_attributes.append(
        ModelColumnAttribute(
            id=f"{world.prefix}-replacement-attribute",
            name=stored["name"],
            description="the replacement",
            column_id=other_column,
        )
    )
    mi.apply_import_model(survivor, replace=True)
    created = store().query_read(
        select(s.column_attribute.c.id).where(
            s.column_attribute.c.imported_id == f"{world.prefix}-replacement-attribute"
        )
    )
    assert len(created) == 1
    return other_db, other_table, other_column, created[0]["id"], stored


def test_a_declared_pending_anchor_waits_for_an_occupied_key(world: World) -> None:
    """Reimporting the surviving database's unchanged export, which declares
    both the pending attribute and the attribute occupying its destination
    merge key, must not abort on the unique constraint: the document's other
    updates apply, the anchor stays stale with its marker and a conflict,
    and the move settles once the occupying declaration is removed."""
    other_db, other_table, other_column, created_id, stored = (
        _pending_declared_collision(world)
    )
    del other_column, stored

    # The unchanged export declares both attributes; only X's description
    # is edited, and that edit must still land.
    declared = _export_database(world, other_db)
    declared_ids = {
        d.id for t in declared.semantic_layer.terms for d in t.columns_attributes
    }
    assert world.attribute in declared_ids
    assert created_id in declared_ids
    for t in declared.semantic_layer.terms:
        for d in t.columns_attributes:
            if d.id == world.attribute:
                d.description = "edited while pending"
    summary = mi.apply_import_model(declared, replace=True)

    assert _attribute_row(world.attribute)["description"] == "edited while pending"
    pending = store().query_read(
        select(
            s.column_attribute.c.source_column,
            s.column_attribute.c.table_id,
            s.column_attribute.c.embedding_repair_pending,
        ).where(s.column_attribute.c.id == world.attribute)
    )
    assert pending == [
        {
            "source_column": "id",
            "table_id": world.orders,
            "embedding_repair_pending": True,
        }
    ]
    reported = {(c["entity"], c["field"], c["reason"]) for c in summary["conflicts"]}
    assert ("column_attribute", "source_column", "merge key in use") in reported

    # Removing the occupying declaration frees the key in the same import.
    freed = _export_database(world, other_db)
    for t in freed.semantic_layer.terms:
        t.columns_attributes[:] = [
            d for d in t.columns_attributes if d.id != created_id
        ]
    mi.apply_import_model(freed, replace=True)
    settled = store().query_read(
        select(
            s.column_attribute.c.source_column,
            s.column_attribute.c.table_id,
        ).where(s.column_attribute.c.id == world.attribute)
    )
    assert settled == [{"source_column": "order_id", "table_id": other_table}]


def test_a_deferred_anchor_settle_marks_the_repair_pending(world: World) -> None:
    """A settle move fixes the anchor but writes no vectors, so the
    marker must be set afterwards even when it was not set before:
    otherwise a failed embed leaves stale vectors that presence
    backfill accepts as current. Here the destination key is occupied
    when the matched writer runs and vacated later in the same import,
    so the move happens in the settle step."""
    from auto_ontology.server.model_interchange.schemas import ModelColumn

    other_db, other_table, other_column, created_id, _stored = (
        _pending_declared_collision(world)
    )
    del other_column
    store().query_write(
        s.column_attribute.update()
        .where(s.column_attribute.c.id == world.attribute)
        .values(embedding_repair_pending=False)
    )
    document = _export_database(world, other_db)
    # The pending attribute is matched first, while the occupant still
    # holds its destination key; the occupant then moves to a new
    # column the same document adds, freeing the key for the settle.
    new_column_id = f"{world.prefix}-return-id-column"
    for database in document.data_layer.databases:
        for schema in database.schemas:
            for table in schema.tables:
                if table.id == other_table:
                    table.columns.append(
                        ModelColumn(id=new_column_id, name="return_id")
                    )
    for term in document.semantic_layer.terms:
        term.columns_attributes.sort(key=lambda d: d.id != world.attribute)
        for declaration in term.columns_attributes:
            if declaration.id == created_id:
                declaration.column_id = new_column_id

    mi.apply_import_model(document, replace=True)

    settled = store().query_read(
        select(
            s.column_attribute.c.source_column,
            s.column_attribute.c.table_id,
            s.column_attribute.c.embedding_repair_pending,
        ).where(s.column_attribute.c.id == world.attribute)
    )
    assert settled == [
        {
            "source_column": "order_id",
            "table_id": other_table,
            "embedding_repair_pending": True,
        }
    ]


def test_a_direct_stale_anchor_move_marks_the_repair_pending(world: World) -> None:
    """The same marker gap on the direct path: a document move of a
    stale, unmarked anchor onto a free key settles the anchor but
    writes no vectors, so the repair stays owed until publication."""
    other_table, _other_column = _make_pending(world)
    # The handoff settled the anchor; stale it again, unmarked, so the
    # document move below is the one that settles it.
    store().query_write(
        s.column_attribute.update()
        .where(s.column_attribute.c.id == world.attribute)
        .values(
            embedding_repair_pending=False,
            source_column="id",
            table_id=world.orders,
        )
    )
    other_db = store().query_read(
        select(s.catalog_database.c.id).where(
            s.catalog_database.c.name == f"{world.prefix}-other"
        )
    )[0]["id"]
    document = _export_database(world, other_db)
    assert any(
        d.id == world.attribute
        for term in document.semantic_layer.terms
        for d in term.columns_attributes
    )

    mi.apply_import_model(document, replace=True)

    settled = store().query_read(
        select(
            s.column_attribute.c.source_column,
            s.column_attribute.c.table_id,
            s.column_attribute.c.embedding_repair_pending,
        ).where(s.column_attribute.c.id == world.attribute)
    )
    assert settled == [
        {
            "source_column": "order_id",
            "table_id": other_table,
            "embedding_repair_pending": True,
        }
    ]


def test_a_fresh_anchor_move_onto_a_taken_key_is_rejected(world: World) -> None:
    """Deferral is only for an existing handoff. Moving a settled, unmarked
    attribute onto a taken merge key keeps the old behaviour: the import
    is rejected whole and nothing is written."""
    from sqlalchemy.exc import IntegrityError

    other_table, other_column = _other_database_column(world)
    _link(s.table__term, table_id=other_table, term_id=world.term)
    stored = store().query_read(
        select(
            s.column_attribute.c.name,
            s.column_attribute.c.term_name,
            s.column_attribute.c.source,
        ).where(s.column_attribute.c.id == world.attribute)
    )[0]
    occupant = _add(
        s.column_attribute,
        name=stored["name"],
        term_name=stored["term_name"],
        source=stored["source"],
        source_column="order_id",
        table_id=other_table,
    )
    _link(s.column__has_attribute, column_id=other_column, attribute_id=occupant)
    _link(s.column_attribute__term, attribute_id=occupant, term_id=world.term)
    other_db = store().query_read(
        select(s.catalog_schema.c.database_id)
        .select_from(
            s.catalog_table.join(
                s.catalog_schema,
                s.catalog_schema.c.id == s.catalog_table.c.schema_id,
            )
        )
        .where(s.catalog_table.c.id == other_table)
    )[0]["database_id"]
    document = mi.assemble_export_document(
        mi.fetch_export_rows([world.database, other_db]),
        dialect_by_db_name={
            world.prefix: "postgres",
            f"{world.prefix}-other": "postgres",
        },
        sql_column_resolver=lambda sql, database_name: [],
    )
    for term in document.semantic_layer.terms:
        for declaration in term.columns_attributes:
            if declaration.id == world.attribute:
                declaration.column_id = other_column

    with pytest.raises(IntegrityError):
        mi.apply_import_model(document, replace=True)

    assert _attribute_columns(world.attribute) == {world.order_id}
    anchor = store().query_read(
        select(
            s.column_attribute.c.source_column,
            s.column_attribute.c.table_id,
            s.column_attribute.c.embedding_repair_pending,
        ).where(s.column_attribute.c.id == world.attribute)
    )
    assert anchor == [
        {
            "source_column": "id",
            "table_id": world.orders,
            "embedding_repair_pending": False,
        }
    ]


def test_a_rename_taken_at_the_old_anchor_waits_with_the_move(
    world: World,
) -> None:
    """A deferred move plus a rename whose new key is taken at the old
    anchor: the rename waits too, reported as a conflict, instead of
    aborting the import on the intermediate key."""
    other_db, other_table, other_column, _created_id, stored = (
        _pending_declared_collision(world)
    )
    # The renamed key is taken at the destination as well as the old anchor.
    destination = _add(
        s.column_attribute,
        name=f"{world.prefix}-renamed-id",
        term_name=stored["term_name"],
        source=stored["source"],
        source_column="order_id",
        table_id=other_table,
    )
    _link(s.column__has_attribute, column_id=other_column, attribute_id=destination)
    _link(s.column_attribute__term, attribute_id=destination, term_id=world.term)
    blocker = _add(
        s.column_attribute,
        name=f"{world.prefix}-renamed-id",
        term_name=stored["term_name"],
        source=stored["source"],
        source_column="id",
        table_id=world.orders,
    )
    _link(s.column__has_attribute, column_id=world.order_id, attribute_id=blocker)
    declared = _export_database(world, other_db)
    for term in declared.semantic_layer.terms:
        for declaration in term.columns_attributes:
            if declaration.id == world.attribute:
                declaration.name = f"{world.prefix}-renamed-id"

    summary = mi.apply_import_model(declared, replace=True)

    assert _attribute_row(world.attribute)["name"] == stored["name"]
    reported = {(c["entity"], c["field"], c["reason"]) for c in summary["conflicts"]}
    assert ("column_attribute", "name", "merge key in use") in reported
    assert ("column_attribute", "source_column", "merge key in use") in reported
    pending = store().query_read(
        select(s.column_attribute.c.embedding_repair_pending).where(
            s.column_attribute.c.id == world.attribute
        )
    )
    assert pending == [{"embedding_repair_pending": True}]


def test_a_shared_terms_vector_is_rebuilt_in_every_database(world: World) -> None:
    """The flush deletes a replaced Term's vectors by id, which removes the
    copy in every database it represents, so each copy must be rebuilt."""
    from auto_ontology.server.model_interchange.embed import ImportEmbedBuffer

    other_table, _ = _other_database_column(world)
    _link(s.table__term, table_id=other_table, term_id=world.term)
    document = _document(world)
    document.semantic_layer.terms[0].description = "an order a customer placed"
    buffer = ImportEmbedBuffer()

    mi.apply_import_model(document, replace=True, embed_buffer=buffer)

    assert world.term in buffer.replaced_semantic_ids
    assert {r["metadata"]["database_name"] for r in _queued(buffer, world.term)} == {
        world.prefix,
        f"{world.prefix}-other",
    }


def test_a_rename_reembeds_attributes_outside_the_document(world: World) -> None:
    """A database-scoped document leaves out the shared Term's attribute in
    the other database, but the rename rewrote its term_name too."""
    from auto_ontology.server.model_interchange.embed import ImportEmbedBuffer

    other_table, other_column = _other_database_column(world)
    outside = _add(
        s.column_attribute,
        name=f"{world.prefix}-returned-order",
        description="the returned order",
        source_column="order_id",
        term_name=f"{world.prefix}-Order",
        table_id=other_table,
    )
    _link(s.column__has_attribute, column_id=other_column, attribute_id=outside)
    _link(s.column_attribute__term, attribute_id=outside, term_id=world.term)
    document = _document(world)
    new_name = f"{world.prefix}-Purchase"
    document.semantic_layer.terms[0].name = new_name
    buffer = ImportEmbedBuffer()

    mi.apply_import_model(document, replace=True, embed_buffer=buffer)

    assert outside in buffer.replaced_semantic_ids
    rows = _queued(buffer, outside)
    assert rows and all(new_name in r["text"] for r in rows)
    assert {r["metadata"]["database_name"] for r in rows} == {f"{world.prefix}-other"}


def test_a_rename_reembeds_the_terms_sql_attributes(world: World) -> None:
    from auto_ontology.server.model_interchange.embed import ImportEmbedBuffer
    from auto_ontology.server.model_interchange.schemas import ModelSqlAttribute

    document = _document(world)
    document.semantic_layer.sql_attributes.manual.append(
        ModelSqlAttribute(
            id=f"{world.prefix}-order-count",
            name=f"{world.prefix}-order-count",
            description="orders placed",
            sql="SELECT COUNT(*) FROM public.orders",
            term_id=document.semantic_layer.terms[0].id,
        )
    )
    mi.apply_import_model(document, replace=True)
    sql_attr = store().query_read(
        select(s.sql_attribute.c.id).where(
            s.sql_attribute.c.name == f"{world.prefix}-order-count"
        )
    )[0]["id"]
    new_name = f"{world.prefix}-Purchase"
    document.semantic_layer.terms[0].name = new_name
    buffer = ImportEmbedBuffer()

    mi.apply_import_model(document, replace=True, embed_buffer=buffer)

    assert sql_attr in buffer.replaced_semantic_ids
    rows = _queued(buffer, sql_attr)
    assert len(rows) == 1 and f"term: {new_name}" in rows[0]["text"]


def test_a_move_to_a_column_named_like_the_old_one_replaces_the_link(
    world: World,
) -> None:
    """The document gives the new column the old one's name, so source_column
    doesn't change; the live column ids still decide which link goes."""
    document = _document(world)
    document.semantic_layer.terms[0].columns_attributes[
        0
    ].column_id = world.customer_ref
    for database in document.data_layer.databases:
        for schema in database.schemas:
            for table in schema.tables:
                for column in table.columns:
                    if column.id == world.customer_ref:
                        column.name = "id"

    mi.apply_import_model(document, replace=True)

    assert _attribute_columns(world.attribute) == {world.customer_ref}


def test_a_created_sql_attribute_embeds_the_name_the_term_kept(world: World) -> None:
    from auto_ontology.server.model_interchange.embed import ImportEmbedBuffer
    from auto_ontology.server.model_interchange.schemas import ModelSqlAttribute

    store().query_write(
        s.term.update().where(s.term.c.id == world.term).values(name_certified=True)
    )
    document = _document(world)
    document.semantic_layer.terms[0].name = f"{world.prefix}-Rejected"
    document.semantic_layer.sql_attributes.manual.append(
        ModelSqlAttribute(
            id=f"{world.prefix}-order-count",
            name=f"{world.prefix}-order-count",
            sql="SELECT COUNT(*) FROM public.orders",
            term_id=document.semantic_layer.terms[0].id,
        )
    )
    buffer = ImportEmbedBuffer()

    mi.apply_import_model(document, replace=True, embed_buffer=buffer)

    texts = [
        r["text"] for r in buffer.semantic_rows if r["text"].startswith("sql_attribute")
    ]
    assert texts and all(f"term: {world.prefix}-Order," in t for t in texts)


def test_a_term_moved_to_another_database_is_rebuilt_there(world: World) -> None:
    """The vectors follow the representation the import commits, not the one
    the Term had when its description changed."""
    from auto_ontology.server.model_interchange.embed import ImportEmbedBuffer

    other_table, _ = _other_database_column(world)
    other_db = store().query_read(
        select(s.catalog_database.c.id).where(
            s.catalog_database.c.name == f"{world.prefix}-other"
        )
    )[0]["id"]
    rows = mi.fetch_export_rows([world.database, other_db])
    document = mi.assemble_export_document(
        rows,
        dialect_by_db_name={
            world.prefix: "postgres",
            f"{world.prefix}-other": "postgres",
        },
        sql_column_resolver=lambda sql, database_name: [],
    )
    term = document.semantic_layer.terms[0]
    term.represents = [other_table]
    term.description = "a returned order"
    buffer = ImportEmbedBuffer()

    mi.apply_import_model(document, replace=True, embed_buffer=buffer)

    represented = {
        row["table_id"]
        for row in store().query_read(
            select(s.table__term.c.table_id).where(
                s.table__term.c.term_id == world.term
            )
        )
    }
    assert represented == {other_table}
    assert world.term in buffer.replaced_semantic_ids
    assert {r["metadata"]["database_name"] for r in _queued(buffer, world.term)} == {
        f"{world.prefix}-other"
    }


def test_a_rename_rebuilds_an_attribute_in_each_of_its_databases(world: World) -> None:
    """One attribute with columns in two databases has a vector in each; a
    scoped rename must rebuild both, since the flush deletes by id."""
    from auto_ontology.server.model_interchange.embed import ImportEmbedBuffer

    _, other_column = _other_database_column(world)
    _link(s.column__has_attribute, column_id=other_column, attribute_id=world.attribute)
    document = _document(world)
    new_name = f"{world.prefix}-Purchase"
    document.semantic_layer.terms[0].name = new_name
    buffer = ImportEmbedBuffer()

    mi.apply_import_model(document, replace=True, embed_buffer=buffer)

    rows = _queued(buffer, world.attribute)
    assert world.attribute in buffer.replaced_semantic_ids
    assert {r["metadata"]["database_name"] for r in rows} == {
        world.prefix,
        f"{world.prefix}-other",
    }
    assert all(new_name in r["text"] for r in rows)


def test_a_term_leaving_a_database_is_reembedded(world: World) -> None:
    """Only the representation changes, but the Term's vector in the database
    it left must go, so the move alone re-embeds it and counts as an update."""
    from auto_ontology.server.model_interchange.embed import ImportEmbedBuffer
    from auto_ontology.server.model_interchange.schemas import ModelSqlAttribute

    other_table, _ = _other_database_column(world)
    _link(s.table__term, table_id=other_table, term_id=world.term)
    other_db = store().query_read(
        select(s.catalog_database.c.id).where(
            s.catalog_database.c.name == f"{world.prefix}-other"
        )
    )[0]["id"]
    rows = mi.fetch_export_rows([world.database, other_db])
    document = mi.assemble_export_document(
        rows,
        dialect_by_db_name={
            world.prefix: "postgres",
            f"{world.prefix}-other": "postgres",
        },
        sql_column_resolver=lambda sql, database_name: [],
    )
    document.semantic_layer.terms[0].represents = [world.orders]
    document.semantic_layer.sql_attributes.manual.append(
        ModelSqlAttribute(
            id=f"{world.prefix}-order-count",
            name=f"{world.prefix}-order-count",
            sql="SELECT COUNT(*) FROM public.orders",
            term_id=document.semantic_layer.terms[0].id,
        )
    )
    mi.apply_import_model(document, replace=False)
    sql_attr = store().query_read(
        select(s.sql_attribute.c.id).where(
            s.sql_attribute.c.name == f"{world.prefix}-order-count"
        )
    )[0]["id"]
    _link(s.table__term, table_id=other_table, term_id=world.term)
    buffer = ImportEmbedBuffer()

    summary = mi.apply_import_model(document, replace=True, embed_buffer=buffer)

    assert summary["updated"]["terms"] == 1
    assert world.term in buffer.replaced_semantic_ids
    # The SqlAttribute is placed by its Term's databases, so it moves too.
    assert sql_attr in buffer.replaced_semantic_ids
    assert {r["metadata"]["database_name"] for r in _queued(buffer, sql_attr)} == {
        world.prefix
    }
    assert {r["metadata"]["database_name"] for r in _queued(buffer, world.term)} == {
        world.prefix
    }

    again = ImportEmbedBuffer()
    repeat = mi.apply_import_model(document, replace=True, embed_buffer=again)
    assert world.term not in again.replaced_semantic_ids
    assert repeat["updated"]["terms"] == 0


def test_an_entity_with_no_buildable_vector_keeps_its_old_one(world: World) -> None:
    """An attribute with no name builds no vector; replacing would delete its
    old one and write nothing."""
    from auto_ontology.server.model_interchange.embed import ImportEmbedBuffer

    store().query_write(
        s.column_attribute.update()
        .where(s.column_attribute.c.id == world.attribute)
        .values(name="")
    )
    document = _document(world)
    document.semantic_layer.terms[0].name = f"{world.prefix}-Purchase"
    buffer = ImportEmbedBuffer()

    mi.apply_import_model(document, replace=True, embed_buffer=buffer)

    # The id stays queued; the flush drops it from the delete set
    # when its snapshot builds nothing, keeping the old vector.
    assert world.term in buffer.replaced_semantic_ids
    assert world.attribute in buffer.replaced_semantic_ids
    _rows, built = mi.build_committed_semantic_rows(
        sorted(buffer.replaced_semantic_ids)
    )
    assert world.term in built
    assert world.attribute not in built


@pytest.mark.parametrize("replace", [True, False])
def test_foreign_ids_on_existing_paths_report_all_conflicts(
    world: World, replace: bool
) -> None:
    """A different deployment's IDs must not cause a partial import or a raw DB error."""
    before = mi.fetch_export_rows([world.database])
    document = _reid(_document(world), f"{world.prefix}-foreign")
    with pytest.raises(mi.ModelImportConflictError) as error:
        mi.apply_import_model(document, replace=replace)
    assert (
        len(error.value.conflicts) == 7
    )  # Database, schema, two tables, three columns.
    assert {c["kind"] for c in error.value.conflicts} == {"natural_name_conflict"}
    assert mi.fetch_export_rows([world.database]) == before


def _http_client() -> TestClient:
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from auto_ontology.server.model_interchange.router import router

    app = FastAPI()
    app.include_router(router, prefix="/api")
    return TestClient(app)


def _post_document(
    document: mi.AutoOntologyModelDocument, *, replace: bool = False
) -> Response:
    import yaml

    return _http_client().post(
        f"/api/model/import?embed=false&replace={str(replace).lower()}",
        content=yaml.safe_dump(document.model_dump()),
        headers={"Content-Type": "application/yaml"},
    )


def test_http_export_and_bind_recovers_from_foreign_physical_ids(world: World) -> None:
    import yaml
    from auto_ontology.server.model_interchange.schemas import ModelColumn

    def rewrite(value: Any, mapping: dict[str, str], key: str = "") -> Any:
        if isinstance(value, dict):
            return {k: rewrite(v, mapping, k) for k, v in value.items()}
        if isinstance(value, list):
            return [rewrite(v, mapping, key) for v in value]
        if isinstance(value, str) and (
            key == "id" or key.endswith("_id") or key in ("represents", "sql_column_is")
        ):
            return mapping.get(value, value)
        return value

    def identities(
        document: mi.AutoOntologyModelDocument,
    ) -> dict[tuple[str, ...], str]:
        paths: dict[tuple[str, ...], str] = {}
        for db in document.data_layer.databases:
            name = db.schemas[0].database_name
            paths[("database", name)] = db.id
            for schema in db.schemas:
                paths[("schema", name, schema.name)] = schema.id
                for table in schema.tables:
                    paths[("table", name, schema.name, table.name)] = table.id
                    for column in table.columns:
                        paths[
                            ("column", name, schema.name, table.name, column.name)
                        ] = column.id
        for term in document.semantic_layer.terms:
            paths[("term", term.name)] = term.id
            for attr in term.columns_attributes:
                paths[("attribute", term.name, attr.name)] = attr.id
        return paths

    source = _document(world)
    foreign_ids = {
        identity: f"foreign-{identity}" for identity in identities(source).values()
    }
    rejected = mi.AutoOntologyModelDocument.model_validate(
        rewrite(source.model_dump(), foreign_ids)
    )
    orders = next(
        t
        for t in rejected.data_layer.databases[0].schemas[0].tables
        if t.name == "orders"
    )
    new_column_id = f"{world.prefix}-new-column"
    orders.columns.append(
        ModelColumn(
            id=new_column_id, name="new_evidence", description="Keep this new field"
        )
    )
    response = _post_document(rejected)
    assert response.status_code == 409
    exported = _http_client().post(
        "/api/model/export", json={"databases": [world.database]}
    )
    assert exported.status_code == 200
    target = identities(
        mi.AutoOntologyModelDocument.model_validate(yaml.safe_load(exported.text))
    )
    mapping = {
        identity: target[path]
        for path, identity in identities(rejected).items()
        if path in target
    }
    rebound = mi.AutoOntologyModelDocument.model_validate(
        rewrite(rejected.model_dump(), mapping)
    )
    result = _post_document(rebound, replace=True)
    assert result.status_code == 200, result.text
    created = result.json()["summary"]["created"]
    assert created["columns"] == 1
    assert all(value == 0 for key, value in created.items() if key != "columns")
    added = store().query_read(
        select(s.catalog_column).where(s.catalog_column.c.imported_id == new_column_id)
    )
    assert len(added) == 1
    assert added[0]["table_id"] == world.orders
    assert added[0]["description"] == "Keep this new field"
    assert [
        (fk.source_column_id, fk.target_column_id)
        for fk in rebound.data_layer.foreign_keys
    ] == [(world.customer_ref, world.customer_id)]
    assert rebound.semantic_layer.terms[0].represents == [world.orders]
    assert (
        rebound.semantic_layer.terms[0].columns_attributes[0].column_id
        == world.order_id
    )
    assert rebound.semantic_layer.semantic_fks[0].column_attribute_id == world.attribute
    repeated = _post_document(rebound, replace=True)
    assert repeated.status_code == 200
    assert all(value == 0 for value in repeated.json()["summary"]["created"].values())


def test_http_replacement_cannot_delete_a_cross_database_term(world: World) -> None:
    other_db = _add(s.catalog_database, name=f"{world.prefix}-other")
    other_schema = _add(s.catalog_schema, name="public", database_id=other_db)
    other_table = _add(s.catalog_table, name="orders", schema_id=other_schema)
    _link(s.table__term, table_id=other_table, term_id=world.term)
    document = _document(world)
    document.semantic_layer.terms[0].id = "replacement-term"
    response = _post_document(document, replace=True)
    assert response.status_code == 409
    assert any(
        c["entity_type"] == "term" and world.term in c["existing_ids"]
        for c in response.json()["detail"]["conflicts"]
    )
    assert store().query_read(
        select(s.table__term).where(s.table__term.c.table_id == other_table)
    )


def test_http_real_integrity_failure_rolls_back_and_redacts(world: World) -> None:
    from unittest.mock import patch

    document = _document(world)
    before = mi.fetch_export_rows([world.database])
    alias_tables = (
        (s.catalog_database, world.database),
        (s.catalog_schema, world.schema),
    )

    def aliases() -> list[str | None]:
        return [
            store().query_read(
                select(table.c.imported_id).where(table.c.id == identity)
            )[0]["imported_id"]
            for table, identity in alias_tables
        ]

    before_aliases = aliases()
    original = mi._import_terms

    def violate_constraint(*args: Any, **kwargs: Any) -> None:
        # Simulate a writer racing preflight: earlier catalog stamps/writes
        # must roll back when a real Postgres uniqueness constraint fails.
        store().query_write(s.term.insert().values(name=f"{world.prefix}-Order"))
        original(*args, **kwargs)

    with patch.object(mi, "_import_terms", side_effect=violate_constraint):
        response = _post_document(document, replace=True)
    assert response.status_code == 409
    assert response.json()["detail"]["conflicts"] == [
        {"kind": "integrity_conflict", "existing_ids": []}
    ]
    assert "INSERT INTO" not in response.text
    assert "uq_term" not in response.text
    assert mi.fetch_export_rows([world.database]) == before
    assert aliases() == before_aliases


def test_http_import_returns_503_while_publication_lock_is_held(world: World) -> None:
    import psycopg

    from auto_ontology.infra.postgres import get_postgres_connection_string
    from auto_ontology.server.model_interchange import service

    with psycopg.connect(
        get_postgres_connection_string(), autocommit=True
    ) as connection:
        assert connection.execute(
            "SELECT pg_try_advisory_lock(%s)",
            (service._IMPORT_ADVISORY_LOCK,),
        ).fetchone() == (True,)
        try:
            response = _post_document(_document(world), replace=True)
        finally:
            connection.execute(
                "SELECT pg_advisory_unlock(%s)",
                (service._IMPORT_ADVISORY_LOCK,),
            )
    assert response.status_code == 503
    assert response.headers["retry-after"] == "5"


@pytest.mark.parametrize("match", ["id", "imported_id"])
def test_wrong_parent_committed_after_preflight_is_not_reused(
    world: World, match: str
) -> None:
    from unittest.mock import patch
    from auto_ontology.dal.session import get_engine
    from auto_ontology.server.model_interchange.schemas import ModelTable, ModelColumn

    outside_schema = _add(s.catalog_schema, database_id=world.database, name="outside")
    document = _document(world)
    proposed_id = f"{world.prefix}-late-table"
    proposed_column = f"{world.prefix}-late-column"
    document.data_layer.databases[0].schemas[0].tables.append(
        ModelTable(
            id=proposed_id,
            name="late_table",
            columns=[ModelColumn(id=proposed_column, name="id")],
        )
    )
    original = mi._import_catalog
    other_id = proposed_id if match == "id" else f"{world.prefix}-other-live-id"
    before = mi.fetch_export_rows([world.database])

    def aliases() -> list[list[dict[str, Any]]]:
        return [
            store().query_read(
                select(table.c.id, table.c.imported_id).where(table.c.id == identity)
            )
            for table, identity in (
                (s.catalog_database, world.database),
                (s.catalog_schema, world.schema),
            )
        ]

    before_aliases = aliases()
    assert all(row[0]["imported_id"] is None for row in before_aliases)

    def concurrent_insert(*args: Any, **kwargs: Any) -> list[str]:
        # A different transaction commits after preflight but before resolution.
        with get_engine().begin() as connection:
            connection.execute(
                s.catalog_table.insert().values(
                    id=other_id,
                    imported_id=proposed_id if match == "imported_id" else None,
                    name="late_table",
                    schema_id=outside_schema,
                )
            )
        return original(*args, **kwargs)

    with patch.object(mi, "_import_catalog", side_effect=concurrent_insert):
        response = _post_document(document)
    assert response.status_code == 409
    assert any(
        c["kind"] == "identity_path_mismatch" and c["proposed_id"] == proposed_id
        for c in response.json()["detail"]["conflicts"]
    )
    # The concurrent writer's row remains, but this import must not attach or
    # create columns on it. Earlier stamps in our transaction are rolled back.
    row = store().query_read(
        select(s.catalog_table).where(s.catalog_table.c.id == other_id)
    )[0]
    assert row["schema_id"] == outside_schema
    assert not store().query_read(
        select(s.catalog_column.c.id).where(s.catalog_column.c.table_id == other_id)
    )
    assert not store().query_read(
        select(s.catalog_column.c.id).where(
            s.catalog_column.c.imported_id == proposed_column
        )
    )
    assert mi.fetch_export_rows([world.database]) == before
    assert aliases() == before_aliases
