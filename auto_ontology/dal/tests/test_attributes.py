# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""ColumnAttribute, SEMANTIC_FK, and the join-path traversal.

The traversal gets most of the attention here, and one case in it gets more than
the rest: **two columns that both point at the same attribute must not be joined
to each other.** It is a wrong answer that looks completely reasonable — a join between two
``customer_id`` columns is exactly the sort of thing a reviewer nods at.
"""

from __future__ import annotations

import json
import os
import re
from contextlib import closing
from typing import Any
import uuid

import pytest

pytest.importorskip("sqlalchemy")

from sqlalchemy import func, select  # noqa: E402
from sqlalchemy.dialects.postgresql import insert  # noqa: E402

from auto_ontology.dal import attributes as a  # noqa: E402
from auto_ontology.dal import datasources as d  # noqa: E402
from auto_ontology.dal import schema as s  # noqa: E402
from auto_ontology.dal.session import store  # noqa: E402
from auto_ontology.dal.tags import PII_TAG_NAME, get_or_create_tag  # noqa: E402
from auto_ontology.retrieval.text_to_sql.react import catalog as react_catalog  # noqa: E402
from auto_ontology.retrieval.text_to_sql.react.context import ToolContext  # noqa: E402
from auto_ontology.semantic.constants import SEMANTIC_SOURCE  # noqa: E402


@pytest.fixture(scope="module", autouse=True)
def require_schema():
    if not os.environ.get("POSTGRES_USER"):
        pytest.skip("POSTGRES_* not set")
    try:
        store().query_read("SELECT 1 FROM catalog_table LIMIT 1")
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"auto_ontology schema unavailable (alembic upgrade head): {exc}")


def _add(table, **values) -> str:
    return store().query_write(table.insert().values(**values).returning(table.c.id))[
        0
    ]["id"]


def _link(table, **values) -> None:
    store().query_write(table.insert().values(**values))


class World:
    def __init__(self, prefix: str, database: str = "shopdb") -> None:
        self.prefix = prefix
        self.databases: dict[str, str] = {}
        self.schemas: dict[str, str] = {}
        self.tables: dict[str, str] = {}
        self.columns: dict[str, str] = {}
        self.attributes: dict[str, str] = {}
        # Cleaned up by id, not by name pattern: `update_column_attribute`
        # renames rows, and a renamed row no longer matches the prefix -- which
        # leaks it into the next test and collides on the 5-part merge key.
        self.created: list[tuple] = []
        self.database(database)

    def database(self, name: str) -> str:
        did = _add(s.catalog_database, name=f"{self.prefix}-{name}")
        self.databases[name] = did
        sid = _add(s.catalog_schema, database_id=did, name="public")
        self.schemas[name] = sid
        return did

    def table(
        self, name: str, database: str = "shopdb", pk: list[str] | None = None
    ) -> str:
        tid = _add(s.catalog_table, schema_id=self.schemas[database], name=name, pk=pk)
        self.tables[name] = tid
        return tid

    def column(
        self, table: str, name: str, position: int = 1, **properties: Any
    ) -> str:
        cid = _add(
            s.catalog_column,
            table_id=self.tables[table],
            name=name,
            ordinal_position=position,
            **properties,
        )
        self.columns[f"{table}.{name}"] = cid
        return cid

    def term(self, name: str, description: str | None = None) -> str:
        tid = _add(
            s.term,
            name=f"{self.prefix}-{name}",
            description=description,
            source=SEMANTIC_SOURCE,
        )
        self.created.append((s.term, tid))
        return tid

    def attribute(self, key: str, owner: str | None = None) -> str:
        """An attribute, optionally owned (HAS_ATTRIBUTE) by a column."""
        aid = _add(
            s.column_attribute,
            name=f"{self.prefix}-{key}",
            source_column=key,
            term_name=key,
            table_id="",
        )
        self.attributes[key] = aid
        self.created.append((s.column_attribute, aid))
        if owner:
            _link(
                s.column__has_attribute, column_id=self.columns[owner], attribute_id=aid
            )
        return aid

    def references(
        self,
        column: str,
        attribute: str,
        *,
        use_in_join_paths: bool = True,
        **evidence: Any,
    ) -> None:
        _link(
            s.column__semantic_fk,
            column_id=self.columns[column],
            attribute_id=self.attributes[attribute],
            use_in_join_paths=use_in_join_paths,
            **evidence,
        )


@pytest.fixture
def world():
    w = World(f"a-{uuid.uuid4().hex[:8]}")
    yield w
    for database_id in w.databases.values():
        store().query_write(
            s.catalog_database.delete().where(s.catalog_database.c.id == database_id)
        )
    for table, row_id in w.created:
        store().query_write(table.delete().where(table.c.id == row_id))
    # Anything merge_column_attribute created, which World never saw.
    store().query_write(
        s.column_attribute.delete().where(
            s.column_attribute.c.term_name.like(f"{w.prefix}%")
        )
    )


# --------------------------------------------------------------------------
# find_join_path
# --------------------------------------------------------------------------


def test_finds_one_hop_junctions_over_declared_and_semantic_fks(world) -> None:
    world.table("customers", pk=["id"])
    world.column("customers", "id")
    world.attribute("customer-id", owner="customers.id")
    world.table("tags", pk=["id"])
    world.column("tags", "id")

    world.table("customer_tag")
    world.column("customer_tag", "customer_id", 1)
    world.column("customer_tag", "tag_id", 2)
    store().query_write(
        s.catalog_table.update()
        .where(s.catalog_table.c.id == world.tables["customer_tag"])
        .values(is_junction_table=True)
    )
    world.references("customer_tag.customer_id", "customer-id")
    _link(
        s.column__foreign_key,
        source_column_id=world.columns["customer_tag.tag_id"],
        target_column_id=world.columns["tags.id"],
    )

    # Connected through the same semantic FK shape, but not classified as a
    # junction, so it must not be expanded.
    world.table("customer_profile")
    world.column("customer_profile", "customer_id")
    world.references("customer_profile.customer_id", "customer-id")

    junctions, paths = a.find_connected_junction_tables(
        [world.tables["customers"], world.tables["tags"]]
    )

    assert junctions == [{"id": world.tables["customer_tag"], "name": "customer_tag"}]
    joins = {
        (
            path[0]["source_table"],
            path[0]["source_column"],
            path[0]["target_table"],
            path[0]["target_column"],
        )
        for path in paths
    }
    assert joins == {
        ("customer_tag", "customer_id", "customers", "id"),
        ("customer_tag", "tag_id", "tags", "id"),
    }


def test_connected_junctions_require_at_least_one_table() -> None:
    assert a.find_connected_junction_tables([]) == ([], [])


def test_connected_junctions_ignore_unselected_semantic_fks(world) -> None:
    world.table("customers", pk=["id"])
    world.column("customers", "id")
    world.attribute("customer-id", owner="customers.id")
    world.table("customer_tag")
    world.column("customer_tag", "customer_id")
    store().query_write(
        s.catalog_table.update()
        .where(s.catalog_table.c.id == world.tables["customer_tag"])
        .values(is_junction_table=True)
    )
    world.references(
        "customer_tag.customer_id",
        "customer-id",
        use_in_join_paths=False,
    )

    assert a.find_connected_junction_tables([world.tables["customers"]]) == ([], [])


@pytest.fixture
def joined(world):
    """`orders.customer_id` references the attribute `customers.id` owns."""
    world.table("customers", pk=["id"])
    world.column("customers", "id")
    world.table("orders")
    world.column("orders", "customer_id")
    world.attribute("customer-id", owner="customers.id")
    world.references("orders.customer_id", "customer-id")
    return world


def test_a_two_column_join_is_one_hop(joined) -> None:
    hops = a.find_join_path(
        joined.columns["orders.customer_id"], joined.columns["customers.id"]
    )
    assert hops == [
        {
            "source_database": f"{joined.prefix}-shopdb",
            "source_schema": "public",
            "source_table": "orders",
            "source_column": "customer_id",
            "source_type": "",
            "target_database": f"{joined.prefix}-shopdb",
            "target_schema": "public",
            "target_table": "customers",
            "target_column": "id",
            "target_type": "",
            "trim": False,
            "method": None,
        }
    ]


def test_a_join_on_padded_values_is_marked_to_trim(world) -> None:
    """`M_Cast.PID` stores `" nm0000288"` for `Person.PID`'s `"nm0000288"`."""
    world.table("person", pk=["pid"])
    world.column("person", "pid", distinct_values='["nm0000288", "nm0000289"]')
    world.table("m_cast")
    world.column("m_cast", "pid", distinct_values='[" nm0000288", " nm0000289"]')
    world.attribute("person-id", owner="person.pid")
    world.references("m_cast.pid", "person-id")

    hops = a.find_join_path(world.columns["m_cast.pid"], world.columns["person.pid"])

    assert [hop["trim"] for hop in hops] == [True]


def _superstore_keys(world: World, constraint_name: str | None = "fk_1") -> None:
    """``orders`` declares ``(product_id, region) REFERENCES product``; the
    route crosses it over ``product_id`` alone, as a semantic FK."""
    world.table("product", pk=["product_id", "region"])
    world.column("product", "product_id", 1)
    world.column("product", "region", 2)
    world.table("orders")
    world.column("orders", "product_id", 1)
    world.column("orders", "region", 2)
    world.attribute("product-id", owner="product.product_id")
    world.references("orders.product_id", "product-id")
    for name in ("product_id", "region"):
        _declare_fk(world, f"orders.{name}", f"product.{name}", constraint_name)


def _declare_fk(world: World, source: str, target: str, *names: str | None) -> None:
    """A declared foreign-key pair, belonging to each named constraint."""
    pair = {
        "source_column_id": world.columns[source],
        "target_column_id": world.columns[target],
    }
    store().query_write(
        insert(s.column__foreign_key).values(**pair).on_conflict_do_nothing()
    )
    for name in names:
        if name:
            _link(s.column__foreign_key_constraint, **pair, constraint_name=name)


def test_a_hop_over_a_declared_composite_key_carries_its_other_columns(
    world: World,
) -> None:
    _superstore_keys(world)

    hops = a.find_join_path(
        world.columns["orders.product_id"], world.columns["product.product_id"]
    )

    assert [hop["also"] for hop in hops] == [
        [
            {
                "source_column": "region",
                "source_type": "",
                "target_column": "region",
                "target_type": "",
                "trim": False,
            }
        ]
    ]


def test_a_route_crossing_a_composite_key_backwards_is_oriented_too(
    world: World,
) -> None:
    _superstore_keys(world)

    hops = a.find_join_path(
        world.columns["product.product_id"], world.columns["orders.product_id"]
    )

    assert [(h["source_table"], h["also"][0]["source_column"]) for h in hops] == [
        ("product", "region")
    ]


def test_unnamed_foreign_key_pairs_are_not_taken_for_one_key(world: World) -> None:
    """Two keys to one table (``from_airport``, ``to_airport``) look the same
    as one composite key unless the source names the constraint."""
    _superstore_keys(world, constraint_name=None)

    hops = a.find_join_path(
        world.columns["orders.product_id"], world.columns["product.product_id"]
    )

    assert hops and all("also" not in hop for hop in hops)


def _flights_to_airports(world: World) -> None:
    """``flights`` declares two keys onto ``airports (code, region)``:
    ``fk_origin (origin_code, region)`` and ``fk_dest (dest_code, region)``,
    which share the ``region`` pair."""
    world.table("airports", pk=["code", "region"])
    world.column("airports", "code", 1)
    world.column("airports", "region", 2)
    world.table("flights")
    for position, name in enumerate(("origin_code", "dest_code", "region"), 1):
        world.column("flights", name, position)
    world.attribute("airport-code", owner="airports.code")
    world.references("flights.origin_code", "airport-code")
    world.references("flights.dest_code", "airport-code")
    _declare_fk(world, "flights.origin_code", "airports.code", "fk_origin")
    _declare_fk(world, "flights.dest_code", "airports.code", "fk_dest")
    _declare_fk(world, "flights.region", "airports.region", "fk_origin", "fk_dest")


def _other_pairs(world: World) -> dict[str, list[str]]:
    """Each flights column's crossing onto airports, and the key columns it adds."""
    found = a._composite_key_pairs({world.tables["flights"], world.tables["airports"]})
    target = {"origin_code": "code", "dest_code": "code", "region": "region"}
    return {
        source: [
            p["source_column"]
            for p in found.get(
                (world.columns[f"flights.{source}"], world.columns[f"airports.{t}"]),
                [],
            )
        ]
        for source, t in target.items()
    }


def test_two_keys_sharing_a_pair_each_join_on_their_own_columns(
    world: World,
) -> None:
    """Each key's own pair adds the shared region; the shared pair, which
    cannot say which key it means, adds neither key's code."""
    _flights_to_airports(world)

    assert _other_pairs(world) == {
        "origin_code": ["region"],
        "dest_code": ["region"],
        "region": [],
    }


def test_a_pair_also_in_a_one_column_key_keeps_its_one_column_join(
    world: World,
) -> None:
    """``fk_x (x)`` and ``fk_xy (x, y)``: a join over x alone may be fk_x's,
    which A = (1, NULL), B = (1, 2) satisfies but ``AND a.y = b.y`` does not."""
    world.table("b", pk=["x"])
    world.column("b", "x", 1)
    world.column("b", "y", 2)
    world.table("a")
    world.column("a", "x", 1)
    world.column("a", "y", 2)
    _declare_fk(world, "a.x", "b.x", "fk_x", "fk_xy")
    _declare_fk(world, "a.y", "b.y", "fk_xy")

    found = a._composite_key_pairs({world.tables["a"], world.tables["b"]})

    assert (world.columns["a.x"], world.columns["b.x"]) not in found
    assert [
        p["source_column"] for p in found[(world.columns["a.y"], world.columns["b.y"])]
    ] == ["x"]


def test_ingest_keeps_both_keys_that_share_a_pair(world: World) -> None:
    import pandas as pd

    from auto_ontology.catalog.store import schemas as store_schemas

    world.table("airports", pk=["code", "region"])
    world.column("airports", "code", 1)
    world.column("airports", "region", 2)
    world.table("flights")
    for position, name in enumerate(("origin_code", "dest_code", "region"), 1):
        world.column("flights", name, position)

    def ingest(keys: dict[str, list[tuple[str, str]]]) -> None:
        rows = [
            {
                "table_schema": "public",
                "table_name": "flights",
                "column_name": source,
                "referenced_schema": "public",
                "referenced_table": "airports",
                "referenced_column": target,
                "constraint_name": name,
            }
            for name, pairs in keys.items()
            for source, target in pairs
        ]
        store_schemas.add_fks(
            pd.DataFrame(rows), pd.Timestamp.now(tz="UTC"), f"{world.prefix}-shopdb"
        )

    def keys() -> dict[str, list[str]]:
        return {
            tuple(p["source_column"] for p in key["pairs"])[0]: [
                p["source_column"] for p in key["pairs"]
            ]
            for key in d.fetch_composite_foreign_keys([world.tables["flights"]])
        }

    origin = [("origin_code", "code"), ("region", "region")]
    dest = [("dest_code", "code"), ("region", "region")]
    ingest({"fk_origin": origin, "fk_dest": dest})
    assert keys() == {
        "origin_code": ["origin_code", "region"],
        "dest_code": ["dest_code", "region"],
    }

    # The warehouse dropped fk_dest: region keeps only fk_origin's name.
    ingest({"fk_origin": origin})
    assert keys() == {"origin_code": ["origin_code", "region"]}


def test_the_rendered_predicates_of_two_keys_sharing_a_pair(world: World) -> None:
    _flights_to_airports(world)
    found = a._composite_key_pairs({world.tables["flights"], world.tables["airports"]})

    conditions = {
        role: react_catalog._hop_text(
            {
                "source_schema": "public",
                "source_table": "flights",
                "source_column": role,
                "target_schema": "public",
                "target_table": "airports",
                "target_column": "code",
                "also": found[
                    (world.columns[f"flights.{role}"], world.columns["airports.code"])
                ],
            }
        )
        for role in ("origin_code", "dest_code")
    }

    assert conditions == {
        "origin_code": "public.flights.origin_code = public.airports.code "
        "AND public.flights.region = public.airports.region",
        "dest_code": "public.flights.dest_code = public.airports.code "
        "AND public.flights.region = public.airports.region",
    }


def test_a_hop_carries_each_sides_data_type(world) -> None:
    """A text key on an integer column is joined as text, which needs both types."""
    world.table("customers", pk=["id"])
    world.column("customers", "id", data_type="integer")
    world.table("orders")
    world.column("orders", "customer_ref", data_type="character varying")
    world.attribute("customer-id", owner="customers.id")
    world.references("orders.customer_ref", "customer-id")

    hops = a.find_join_path(
        world.columns["orders.customer_ref"], world.columns["customers.id"]
    )

    assert [(hop["source_type"], hop["target_type"]) for hop in hops] == [
        ("character varying", "integer")
    ]


def test_join_path_uses_only_the_selected_parallel_semantic_fk(world) -> None:
    world.table("customers", pk=["id"])
    world.column("customers", "id")
    world.attribute("customer-id", owner="customers.id")
    world.table("orders")
    world.column("orders", "billing_customer_id", 1)
    world.column("orders", "customer_id", 2)
    world.references(
        "orders.billing_customer_id",
        "customer-id",
        use_in_join_paths=False,
    )
    world.references("orders.customer_id", "customer-id")

    hops = a.find_join_path(
        world.columns["orders.billing_customer_id"],
        world.columns["customers.id"],
    )

    assert len(hops) == 1
    assert hops[0]["source_column"] == "customer_id"
    assert hops[0]["target_column"] == "id"


def test_setting_join_default_disables_every_other_group_member(world) -> None:
    world.table("customers", pk=["id"])
    world.column("customers", "id")
    world.attribute("customer-id", owner="customers.id")
    world.table("orders")
    world.column("orders", "billing_customer_id", 1)
    world.column("orders", "customer_id", 2)
    world.references("orders.billing_customer_id", "customer-id")
    world.references("orders.customer_id", "customer-id")

    group = a.fetch_semantic_fk_join_groups(f"{world.prefix}-shopdb")
    assert {
        (row["source_column_name"], row["target_column_name"]) for row in group
    } == {
        ("billing_customer_id", "id"),
        ("customer_id", "id"),
    }

    a.set_semantic_fk_join_defaults(
        [(row["source_column_id"], row["target_attribute_id"]) for row in group],
        {(world.columns["orders.customer_id"], world.attributes["customer-id"])},
    )

    rows = store().query_read(
        select(
            s.column__semantic_fk.c.column_id,
            s.column__semantic_fk.c.use_in_join_paths,
        ).where(s.column__semantic_fk.c.attribute_id == world.attributes["customer-id"])
    )
    assert {row["column_id"]: row["use_in_join_paths"] for row in rows} == {
        world.columns["orders.billing_customer_id"]: False,
        world.columns["orders.customer_id"]: True,
    }


def test_join_groups_mark_the_semantic_fks_the_database_declares(world) -> None:
    world.table("cards", pk=["id"])
    world.column("cards", "id", 1)
    world.column("cards", "uuid", 2)
    world.column("cards", "tcgplayerProductId", 3)
    world.attribute("cards-uuid", owner="cards.uuid")
    world.table("foreign_data", pk=["id"])
    world.column("foreign_data", "id", 1)
    world.column("foreign_data", "uuid", 2)
    world.attribute("foreign-data-id", owner="foreign_data.id")
    world.references("foreign_data.uuid", "cards-uuid")
    world.references("cards.tcgplayerProductId", "foreign-data-id")
    _link(
        s.column__foreign_key,
        source_column_id=world.columns["foreign_data.uuid"],
        target_column_id=world.columns["cards.uuid"],
    )

    group = a.fetch_semantic_fk_join_groups(f"{world.prefix}-shopdb")

    assert {
        (row["source_table_name"], row["source_column_name"]): row["is_declared_fk"]
        for row in group
    } == {
        ("foreign_data", "uuid"): True,
        ("cards", "tcgplayerProductId"): False,
    }


def test_setting_join_defaults_rejects_an_edge_outside_the_set() -> None:
    with pytest.raises(ValueError):
        a.set_semantic_fk_join_defaults([("col-a", "attr")], {("col-b", "attr")})


def test_two_referencing_tables_join_through_the_attribute_owner(joined) -> None:
    """Sibling FKs route through their owner table, never directly to each other."""
    joined.table("invoices")
    joined.column("invoices", "customer_id")
    joined.references("invoices.customer_id", "customer-id")

    hops = a.find_join_path(
        joined.columns["orders.customer_id"],
        joined.columns["invoices.customer_id"],
    )
    assert [(hop["source_table"], hop["source_column"]) for hop in hops] == [
        ("orders", "customer_id"),
        ("customers", "id"),
    ]
    assert [(hop["target_table"], hop["target_column"]) for hop in hops] == [
        ("customers", "id"),
        ("invoices", "customer_id"),
    ]


def test_sibling_fks_do_not_join_through_a_non_identity_shared_attribute(
    world,
) -> None:
    """The fabrication risk routing-through-the-owner has to guard against.

    `buyers.buyer_status_id` and `sellers.seller_status_id` both reference
    `lookup.status_code` -- but `status_code` is *not* `lookup`'s own declared
    PK, just an attribute they happen to share. Unlike the customers/orders/
    invoices case above, joining these two columns through `lookup` would be
    fabricated: nothing says a buyer and a seller with the same status code
    are related. Entering a table from its owner side (as opposed to via a
    real outgoing FK) is only ever legitimate when the shared attribute is
    that table's own identity -- see `_find_table_join_hops`'s docstring, and
    `find_shared_hub_bridge`, which applies the identical discipline for the
    one shape this still can't reach.
    """
    world.table("lookup")
    world.column("lookup", "id", 1)
    world.column("lookup", "status_code", 2)
    world.attribute("status-code", owner="lookup.status_code")

    world.table("buyers")
    world.column("buyers", "buyer_status_id")
    world.references("buyers.buyer_status_id", "status-code")

    world.table("sellers")
    world.column("sellers", "seller_status_id")
    world.references("sellers.seller_status_id", "status-code")

    assert (
        a.find_join_path(
            world.columns["buyers.buyer_status_id"],
            world.columns["sellers.seller_status_id"],
        )
        == []
    )


@pytest.fixture
def unique_natural_key(world):
    """`cards.uuid` is unique but `cards` is keyed by a surrogate `id`.

    `rulings` and `foreign_data` reference `uuid`, so the only way from
    `cards` to either of them is to enter it from the `uuid` side.
    """
    world.table("cards", pk=["id"])
    world.column("cards", "id", 1)
    world.column("cards", "uuid", 2, is_unique=True, distinct_ratio=1.0)
    world.attribute("card-uuid", owner="cards.uuid")
    for spoke in ("rulings", "foreign_data"):
        world.table(spoke)
        world.column(spoke, "uuid")
        world.references(f"{spoke}.uuid", "card-uuid")
    return world


def test_a_unique_column_beside_a_surrogate_key_is_joined_from_its_own_table(
    unique_natural_key,
) -> None:
    hops = a.find_join_path(
        unique_natural_key.columns["cards.id"],
        unique_natural_key.columns["rulings.uuid"],
    )
    assert [
        (h["source_table"], h["source_column"], h["target_table"], h["target_column"])
        for h in hops
    ] == [("cards", "uuid", "rulings", "uuid")]


def test_two_tables_referencing_a_unique_column_join_through_its_table(
    unique_natural_key,
) -> None:
    hops = a.find_join_path(
        unique_natural_key.columns["rulings.uuid"],
        unique_natural_key.columns["foreign_data.uuid"],
    )
    assert [(h["source_table"], h["target_table"]) for h in hops] == [
        ("rulings", "cards"),
        ("cards", "foreign_data"),
    ]
    assert a.find_shared_hub_bridge(
        unique_natural_key.columns["rulings.uuid"],
        unique_natural_key.columns["foreign_data.uuid"],
    ) == {"hub_table": "cards", "hub_column": "uuid"}


def test_a_unique_flag_with_a_repeat_in_the_sample_is_not_an_identity(world) -> None:
    """`is_unique` alone does not open the owner side; the measured ratio decides."""
    world.table("team", pk=["id"])
    world.column("team", "id", 1)
    world.column("team", "fifa_id", 2, is_unique=True, distinct_ratio=0.99)
    world.attribute("team-fifa-id", owner="team.fifa_id")
    world.table("team_attributes")
    world.column("team_attributes", "fifa_id")
    world.references("team_attributes.fifa_id", "team-fifa-id")

    assert (
        a.find_join_path(
            world.columns["team.id"], world.columns["team_attributes.fifa_id"]
        )
        == []
    )


def test_join_path_is_oriented_from_anchor_table_in_both_directions(joined) -> None:
    forward = a.find_join_path(
        joined.columns["orders.customer_id"], joined.columns["customers.id"]
    )
    backward = a.find_join_path(
        joined.columns["customers.id"], joined.columns["orders.customer_id"]
    )
    assert (forward[0]["source_table"], forward[0]["target_table"]) == (
        "orders",
        "customers",
    )
    assert (backward[0]["source_table"], backward[0]["target_table"]) == (
        "customers",
        "orders",
    )


def test_a_column_has_no_path_to_itself(joined) -> None:
    column = joined.columns["orders.customer_id"]
    assert a.find_join_path(column, column) == []


def test_unconnected_columns_yield_no_path(world) -> None:
    world.table("alpha")
    world.column("alpha", "x")
    world.table("beta")
    world.column("beta", "y")
    assert a.find_join_path(world.columns["alpha.x"], world.columns["beta.y"]) == []


def test_a_missing_column_yields_no_path(joined) -> None:
    assert a.find_join_path("no-such-column", joined.columns["customers.id"]) == []


def test_two_schemas_are_not_connected_through_their_schema(world) -> None:
    """Schemas are not nodes in the view, so no path can route through one.

    `CONTAINS` is traversed undirected, so a Schema node in the graph would let
    a path walk up from one table and out to every other table in the database.
    Two tables in the same schema, unconnected by anything else, must not find
    each other.
    """
    world.table("alpha")
    world.column("alpha", "x")
    world.table("beta")
    world.column("beta", "y")
    # Same schema, so a Schema hop would connect them.
    assert (
        store().query_read(
            select(s.catalog_table.c.schema_id).where(
                s.catalog_table.c.id.in_([world.tables["alpha"], world.tables["beta"]])
            )
        )[0]["schema_id"]
        == world.schemas["shopdb"]
    )
    assert a.find_join_path(world.columns["alpha.x"], world.columns["beta.y"]) == []


def test_two_columns_in_the_same_table_need_no_join(world) -> None:
    """Two columns in one table resolve to the same table_id, so find_join_path
    returns early before any traversal -- no path to mistake for a join.

    This used to be reachable via `join_path_edge`'s unconditional
    `column <-> table` containment edges: naively pairing every column-kind
    node on a BFS path by position would find the 2-edge path
    `column -> table -> column` and mistake co-location for a real crossing
    (confirmed live case: `therapy_details`/`medchg`, no FK between them,
    reported as a false "1 hop" join). `find_join_path` and `find_table_bridge`
    both now work at table granularity via `_find_table_join_hops`, which only
    ever walks real semantic FK/owner edges and never the old containment
    edges -- so the bug can no longer occur for either function.
    """
    world.table("customers")
    world.column("customers", "id", 1)
    world.column("customers", "name", 2)

    assert (
        a.find_join_path(world.columns["customers.id"], world.columns["customers.name"])
        == []
    )


def test_endpoints_are_tables_to_connect_not_required_join_columns(world) -> None:
    """Return real join keys even when neither input column is a join key."""
    world.table("customers")
    world.column("customers", "name", 1)
    world.column("customers", "address_id", 2)
    world.table("addresses")
    world.column("addresses", "id", 1)
    world.column("addresses", "city", 2)

    world.attribute("address-id", owner="addresses.id")
    world.references("customers.address_id", "address-id")

    assert a.find_join_path(
        world.columns["customers.name"], world.columns["addresses.city"]
    ) == [
        {
            "source_database": f"{world.prefix}-shopdb",
            "source_schema": "public",
            "source_table": "customers",
            "source_column": "address_id",
            "source_type": "",
            "target_database": f"{world.prefix}-shopdb",
            "target_schema": "public",
            "target_table": "addresses",
            "target_column": "id",
            "target_type": "",
            "trim": False,
            "method": None,
        }
    ]


def test_path_can_enter_and_leave_an_intermediate_fk_table(world) -> None:
    """Cities -> suppliers -> categories requires opposite FK directions."""
    world.table("cities", pk=["id"])
    world.column("cities", "id", 1)
    world.column("cities", "name", 2)
    world.table("suppliers")
    world.column("suppliers", "city_id", 1)
    world.column("suppliers", "category_id", 2)
    world.table("categories", pk=["id"])
    world.column("categories", "id", 1)
    world.column("categories", "name", 2)

    world.attribute("city-id", owner="cities.id")
    world.attribute("category-id", owner="categories.id")
    world.references("suppliers.city_id", "city-id")
    world.references("suppliers.category_id", "category-id")

    hops = a.find_join_path(
        world.columns["cities.name"], world.columns["categories.name"]
    )
    assert [(hop["source_table"], hop["source_column"]) for hop in hops] == [
        ("cities", "id"),
        ("suppliers", "category_id"),
    ]
    assert [(hop["target_table"], hop["target_column"]) for hop in hops] == [
        ("suppliers", "city_id"),
        ("categories", "id"),
    ]


def test_react_join_uses_the_selected_schema_for_same_named_tables(
    world: World,
) -> None:
    world.table("locations", pk=["id"])
    world.column("locations", "id")
    world.attribute("location-id", owner="locations.id")
    world.table("devices", pk=["id"])
    world.column("devices", "id")
    world.column("devices", "location_id", 2)
    world.references("devices.location_id", "location-id", method="llm_pick")

    archive_schema = _add(
        s.catalog_schema, database_id=world.databases["shopdb"], name="archive"
    )
    archived_devices = _add(s.catalog_table, schema_id=archive_schema, name="devices")
    _add(s.catalog_column, table_id=archived_devices, name="id", ordinal_position=1)

    tables = {
        row["id"]: row
        for row in d.fetch_tables_by_ids(
            [archived_devices, world.tables["devices"], world.tables["locations"]]
        )
    }
    for device_id in (archived_devices, world.tables["devices"]):
        ctx = ToolContext(
            connectors=[],
            database_name=f"{world.prefix}-shopdb",
            seen_tables={world.tables["locations"]: tables[world.tables["locations"]]},
        )
        routes = react_catalog._join_lines(ctx, [tables[device_id]], [device_id])
        if device_id == archived_devices:
            assert routes == []
        else:
            assert [route.line for route in routes] == [
                "JOIN public.devices ↔ public.locations: "
                "public.devices.location_id = public.locations.id /* unverified */"
            ]


def test_a_multi_hop_path_pairs_its_columns_correctly(world) -> None:
    """`orders -> customers -> addresses`, with only semantic crossings emitted."""
    world.table("addresses")
    world.column("addresses", "id")
    world.table("customers")
    world.column("customers", "id", 1)
    world.column("customers", "address_id", 2)
    world.table("orders")
    world.column("orders", "customer_id")

    world.attribute("address-id", owner="addresses.id")
    world.attribute("customer-id", owner="customers.id")
    world.references("customers.address_id", "address-id")
    world.references("orders.customer_id", "customer-id")

    hops = a.find_join_path(
        world.columns["orders.customer_id"], world.columns["addresses.id"]
    )
    assert [(h["source_table"], h["source_column"]) for h in hops] == [
        ("orders", "customer_id"),
        ("customers", "address_id"),
    ]
    assert [(h["target_table"], h["target_column"]) for h in hops] == [
        ("customers", "id"),
        ("addresses", "id"),
    ]


def test_a_cycle_terminates(world) -> None:
    """Two tables referencing each other's attributes, plus an unreachable target.

    Without a shared visited set this walks the loop until the depth bound; with
    one it exhausts the component and stops. Either way it must return, and the
    assertion is that it does so with the right answer.
    """
    world.table("alpha")
    world.column("alpha", "id", 1)
    world.column("alpha", "beta_id", 2)
    world.table("beta")
    world.column("beta", "id", 1)
    world.column("beta", "alpha_id", 2)
    world.table("island")
    world.column("island", "x")

    world.attribute("alpha-id", owner="alpha.id")
    world.attribute("beta-id", owner="beta.id")
    world.references("beta.alpha_id", "alpha-id")
    world.references("alpha.beta_id", "beta-id")

    assert a.find_join_path(world.columns["alpha.id"], world.columns["island.x"]) == []


def test_the_depth_bound_is_enforced(world, monkeypatch) -> None:
    """A chain longer than the bound returns nothing rather than searching on.

    This test is why `MAX_PATH_DEPTH` is 30 and not 10: a *hop* is four edges,
    so even a short chain outruns a bound picked by counting hops.
    """
    length = 3
    for i in range(length):
        world.table(f"t{i}")
        world.column(f"t{i}", "id", 1)
        world.column(f"t{i}", "next_id", 2)
    for i in range(length):
        world.attribute(f"id{i}", owner=f"t{i}.id")
    for i in range(length - 1):
        world.references(f"t{i}.next_id", f"id{i + 1}")

    anchor = world.columns["t0.next_id"]
    dest = world.columns[f"t{length - 1}.id"]
    assert a.find_join_path(anchor, dest) != []

    monkeypatch.setattr(a, "MAX_PATH_DEPTH", 2)
    assert a.find_join_path(anchor, dest) == []


@pytest.mark.parametrize("declared", ["billing_id", "customer_id"])
def test_of_parallel_edges_the_better_supported_one_joins(world, declared) -> None:
    world.table("customers", pk=["id"])
    world.column("customers", "id")
    world.attribute("customer-id", owner="customers.id")
    world.table("orders")
    world.column("orders", "billing_id", 1)
    world.column("orders", "customer_id", 2)
    guessed = "customer_id" if declared == "billing_id" else "billing_id"
    world.references(f"orders.{declared}", "customer-id", method="declared")
    world.references(f"orders.{guessed}", "customer-id", method="llm_pick")

    hops = a.find_join_path(
        world.columns["orders.customer_id"], world.columns["customers.id"]
    )

    assert [(hop["source_column"], hop["method"]) for hop in hops] == [
        (declared, "declared")
    ]


@pytest.mark.parametrize("confirmed", ["left", "right"])
def test_of_equally_short_routes_the_better_supported_one_wins(
    world, confirmed
) -> None:
    """``orders`` reaches ``regions`` through ``left`` or ``right``, one hop each way."""
    world.table("regions", pk=["id"])
    world.column("regions", "id")
    world.attribute("region-id", owner="regions.id")
    world.table("orders")
    for via in ("left", "right"):
        world.table(via, pk=["id"])
        world.column(via, "id", 1)
        world.column(via, "region_id", 2)
        world.attribute(f"{via}-id", owner=f"{via}.id")
        world.column("orders", f"{via}_id")
        world.references(f"orders.{via}_id", f"{via}-id", method="declared")
    guessed = "right" if confirmed == "left" else "left"
    world.references(
        f"{confirmed}.region_id",
        "region-id",
        method="value_confirmed",
        containment=1.0,
        join_verified=True,
    )
    world.references(f"{guessed}.region_id", "region-id", method="llm_pick")

    hops = a.find_join_path(
        world.columns[f"orders.{confirmed}_id"], world.columns["regions.id"]
    )

    assert [(hop["target_table"], hop["method"]) for hop in hops] == [
        (confirmed, "declared"),
        ("regions", "value_confirmed"),
    ]


@pytest.mark.parametrize("confirmed", ["left", "right"])
def test_routes_sharing_their_weakest_edge_keep_the_better_supported_start(
    world, confirmed
) -> None:
    """``orders`` reaches ``hub`` through ``left`` or ``right``, then ``regions``
    through the same guessed edge; the confirmed side wins in either id order."""
    world.table("regions", pk=["id"])
    world.column("regions", "id")
    world.attribute("region-id", owner="regions.id")
    world.table("hub", pk=["id"])
    world.column("hub", "id", 1)
    world.column("hub", "region_id", 2)
    world.attribute("hub-id", owner="hub.id")
    world.references("hub.region_id", "region-id", method="llm_pick")
    world.table("orders")
    for via in ("left", "right"):
        world.table(via, pk=["id"])
        world.column(via, "id", 1)
        world.column(via, "hub_id", 2)
        world.attribute(f"{via}-id", owner=f"{via}.id")
        world.column("orders", f"{via}_id")
        world.references(f"orders.{via}_id", f"{via}-id", method="declared")
    matched = "right" if confirmed == "left" else "left"
    world.references(f"{confirmed}.hub_id", "hub-id", method="value_confirmed")
    world.references(f"{matched}.hub_id", "hub-id", method="value_match")

    hops = a.find_join_path(
        world.columns[f"orders.{confirmed}_id"], world.columns["regions.id"]
    )

    assert [hop["target_table"] for hop in hops] == [confirmed, "hub", "regions"]


def test_find_table_join_hops_queries_once_regardless_of_fan_out(world) -> None:
    """The property that separates this from a recursive CTE.

    A hub attribute referenced by many columns creates many distinct routes to
    the same table. The whole database's semantic edges are fetched in one
    query and walked in memory from there, so the query count never grows
    with the number of routes through the hub, of which there are 8 here --
    unlike a per-path traversal, which would re-expand the hub once per route.
    """
    world.table("hub", pk=["id"])
    world.column("hub", "id")
    world.attribute("hub-id", owner="hub.id")
    for i in range(8):
        world.table(f"spoke{i}")
        world.column(f"spoke{i}", "hub_id")
        world.references(f"spoke{i}.hub_id", "hub-id")
    world.table("island")
    world.column("island", "x")

    calls = 0
    original = a.store

    def counting_store():
        nonlocal calls
        calls += 1
        return original()

    a.store = counting_store
    try:
        a._find_table_join_hops(
            world.tables["spoke0"], world.tables["island"], world.databases["shopdb"]
        )
    finally:
        a.store = original

    assert calls == 1


# --------------------------------------------------------------------------
# merge_column_attribute
# --------------------------------------------------------------------------


def test_merge_creates_and_links(world) -> None:
    world.table("customers")
    world.column("customers", "id")
    world.term("Customer")

    attr_id = a.merge_column_attribute(
        term_name=f"{world.prefix}-Customer",
        table_id=world.tables["customers"],
        source_column="id",
        attr_name="customer id",
        datatype="integer",
        description="the identifier",
    )
    assert attr_id

    assert (
        a.find_column_attribute_by_column_id(world.columns["customers.id"]) == attr_id
    )
    linked = store().query_read(
        select(s.column_attribute__term.c.term_id).where(
            s.column_attribute__term.c.attribute_id == attr_id
        )
    )
    assert len(linked) == 1


def test_merge_is_idempotent_and_preserves_a_curated_description(world) -> None:
    """A second merge with nothing to say must not erase what a human wrote."""
    world.table("customers")
    world.column("customers", "id")
    world.term("Customer")
    common = {
        "term_name": f"{world.prefix}-Customer",
        "table_id": world.tables["customers"],
        "source_column": "id",
        "attr_name": "customer id",
    }

    first = a.merge_column_attribute(**common, datatype="integer", description="mine")
    second = a.merge_column_attribute(**common, datatype="bigint", description=None)

    assert first == second
    row = store().query_read(
        select(s.column_attribute.c.description, s.column_attribute.c.datatype).where(
            s.column_attribute.c.id == first
        )
    )[0]
    assert row["description"] == "mine"
    # datatype describes the column, not an opinion about it, so it is assigned.
    assert row["datatype"] == "bigint"


def _merge_customer_id(world, **kwargs) -> str:
    return a.merge_column_attribute(
        term_name=f"{world.prefix}-Customer",
        table_id=world.tables["customers"],
        source_column="id",
        attr_name="customer id",
        **kwargs,
    )


def test_a_recompile_keeps_a_certified_attribute_description(world) -> None:
    """#259: a person's certified description outlives the next compile."""
    world.table("customers")
    world.column("customers", "id")
    world.term("Customer")
    attr_id = _merge_customer_id(world, datatype="integer", description="reviewed")
    store().query_write(
        s.column_attribute.update()
        .where(s.column_attribute.c.id == attr_id)
        .values(certified=True)
    )

    _merge_customer_id(world, datatype="bigint", description="compiled again")

    row = store().query_read(
        select(s.column_attribute.c.description, s.column_attribute.c.datatype).where(
            s.column_attribute.c.id == attr_id
        )
    )[0]
    assert row["description"] == "reviewed"
    assert row["datatype"] == "bigint"


def test_an_uncertified_attribute_description_takes_the_compiled_one(world) -> None:
    world.table("customers")
    world.column("customers", "id")
    world.term("Customer")
    attr_id = _merge_customer_id(world, datatype="integer", description="first")

    _merge_customer_id(world, datatype="integer", description="compiled again")

    row = store().query_read(
        select(s.column_attribute.c.description).where(
            s.column_attribute.c.id == attr_id
        )
    )[0]
    assert row["description"] == "compiled again"


def test_merge_writes_nothing_when_the_column_is_missing(world) -> None:
    world.table("customers")
    world.term("Customer")
    assert (
        a.merge_column_attribute(
            term_name=f"{world.prefix}-Customer",
            table_id=world.tables["customers"],
            source_column="no_such_column",
            attr_name="x",
            datatype="integer",
            description=None,
        )
        is None
    )
    assert (
        store().query_read(
            select(s.column_attribute.c.id).where(
                s.column_attribute.c.name == f"{world.prefix}-x"
            )
        )
        == []
    )


def test_merge_writes_nothing_when_the_term_is_missing(world) -> None:
    world.table("customers")
    world.column("customers", "id")
    assert (
        a.merge_column_attribute(
            term_name=f"{world.prefix}-NoSuchTerm",
            table_id=world.tables["customers"],
            source_column="id",
            attr_name="x",
            datatype="integer",
            description=None,
        )
        is None
    )


# --------------------------------------------------------------------------
# update_column_attribute
# --------------------------------------------------------------------------


@pytest.fixture
def attributed(world):
    world.table("customers")
    world.column("customers", "id")
    term = world.term("Customer")
    attr = world.attribute("customer-id", owner="customers.id")
    _link(s.column_attribute__term, attribute_id=attr, term_id=term)
    world.term_id = term
    world.attr_id = attr
    return world


def test_update_returns_the_embedding_context(attributed) -> None:
    result = a.update_column_attribute(
        attributed.attr_id,
        attributed.term_id,
        name="customer identifier",
        description="the id",
        certified=True,
    )
    assert result["name"] == "customer identifier"
    assert result["description"] == "the id"
    assert result["certified"] is True
    assert result["column_id"] == attributed.columns["customers.id"]
    assert result["term_id"] == attributed.term_id
    assert result["database_name"] == f"{attributed.prefix}-shopdb"


def test_update_leaves_omitted_fields_alone(attributed) -> None:
    """A PATCH, not a PUT — every field is coalesced."""
    a.update_column_attribute(
        attributed.attr_id, attributed.term_id, description="first", certified=True
    )
    result = a.update_column_attribute(
        attributed.attr_id, attributed.term_id, name="renamed"
    )
    assert result["name"] == "renamed"
    assert result["description"] == "first"
    assert result["certified"] is True


def test_update_rejects_a_term_that_does_not_own_the_attribute(attributed) -> None:
    """Both ids come from a URL; a mismatched pair must not edit anything."""
    other_term = attributed.term("Unrelated")
    assert (
        a.update_column_attribute(attributed.attr_id, other_term, name="hijacked")
        is None
    )
    row = store().query_read(
        select(s.column_attribute.c.name).where(
            s.column_attribute.c.id == attributed.attr_id
        )
    )[0]
    assert row["name"] != "hijacked"


def test_update_of_a_missing_attribute_is_none(attributed) -> None:
    assert a.update_column_attribute("no-such-attr", attributed.term_id) is None


# --------------------------------------------------------------------------
# fetch_attr_column_contexts
# --------------------------------------------------------------------------


def test_contexts_read_semantic_fk_backwards(joined) -> None:
    """Binds the attribute and finds the column pointing *at* it.

    This is the traversal `join_path_edge` deliberately omits, which is why this
    function queries `column__semantic_fk` directly. If it ever starts reading
    the view, this test is what fails.
    """
    contexts = a.fetch_attr_column_contexts(
        [joined.attributes["customer-id"]], database_name=None
    )
    context = contexts[joined.attributes["customer-id"]]
    assert context["table_name"] in {"customers", "orders"}
    assert context["schema_name"] == "public"
    assert context["database_name"] == f"{joined.prefix}-shopdb"
    assert isinstance(context["table_description"], str)


def test_contexts_are_empty_for_an_empty_list() -> None:
    assert a.fetch_attr_column_contexts([], database_name=None) == {}


def test_an_attribute_with_no_columns_still_gets_an_entry(world) -> None:
    """Nulls become empty strings; the attribute does not vanish."""
    orphan = world.attribute("orphan")
    context = a.fetch_attr_column_contexts([orphan], database_name=None)[orphan]
    assert context["col_id"] is None
    assert context["table_name"] == ""
    assert context["attr_name"] == f"{world.prefix}-orphan"


def test_a_database_filter_does_not_drop_the_attribute(joined) -> None:
    """The attribute survives with blank context rather than disappearing.

    Filtering in a plain WHERE over an outer join would delete the row entirely
    instead of blanking its context — a silent difference, since the caller's
    `.get` would return the same empty strings either way until something
    downstream noticed a missing key.
    """
    contexts = a.fetch_attr_column_contexts(
        [joined.attributes["customer-id"]], database_name="some-other-database"
    )
    assert joined.attributes["customer-id"] in contexts


# --------------------------------------------------------------------------
# fetch_attr_sample_values
# --------------------------------------------------------------------------


def test_sample_values_come_from_the_owning_column(world) -> None:
    world.table("repos")
    world.column("repos", "repo_name", 1, sample_values='["astrolabe", "chorecraft"]')
    world.column("repos", "plain", 2)
    named = world.attribute("repo-name", owner="repos.repo_name")
    plain = world.attribute("plain", owner="repos.plain")

    values = a.fetch_attr_sample_values([named, plain])

    assert values == {named: ["astrolabe", "chorecraft"]}


def test_sample_values_exclude_columns_tagged_pii_after_profiling(world) -> None:
    world.table("accounts")
    world.column("accounts", "login", 1, sample_values='["synthetic-name"]')
    world.column("accounts", "status", 2, sample_values='["active"]')
    login = world.attribute("login", owner="accounts.login")
    status = world.attribute("status", owner="accounts.status")
    pii = get_or_create_tag(name=PII_TAG_NAME)
    _link(s.tag_target, tag_id=pii["id"], column_id=world.columns["accounts.login"])

    assert a.fetch_attr_sample_values([login, status]) == {status: ["active"]}


def test_sample_values_render_numbers_and_merge_two_column_profiles(world) -> None:
    world.table("accounts")
    world.column("accounts", "low", 1, sample_values="[10, null]")
    world.column("accounts", "high", 2, sample_values="[10, 20]")
    bound = world.attribute("bound", owner="accounts.low")
    _link(
        s.column__has_attribute,
        column_id=world.columns["accounts.high"],
        attribute_id=bound,
    )

    assert sorted(a.fetch_attr_sample_values([bound])[bound]) == ["10", "10", "20"]


def test_sample_values_are_empty_for_an_empty_list() -> None:
    assert a.fetch_attr_sample_values([]) == {}


# --------------------------------------------------------------------------
# find_unlinked_fk_columns
# --------------------------------------------------------------------------


def test_unlinked_excludes_columns_with_either_link(world) -> None:
    world.table("customers")
    world.column("customers", "id", 1)
    world.column("customers", "name", 2)
    world.column("customers", "plain", 3)
    world.table("orders")
    world.column("orders", "customer_id")

    world.attribute("customer-id", owner="customers.id")
    world.references("orders.customer_id", "customer-id")

    names = {r["name"] for r in a.find_unlinked_fk_columns(f"{world.prefix}-shopdb")}
    assert names == {"name", "plain"}


def test_dual_role_column_does_not_get_an_unmatched_attribute(world: World) -> None:
    from auto_ontology.semantic.unmatched_fks import attach_unmatched_fk_columns

    world.table("zones")
    world.column("zones", "name")
    world.table("sessions")
    world.column("sessions", "name")
    world.attribute("zone-key", owner="zones.name")
    world.attribute("login-zone", owner="sessions.name")
    world.references("sessions.name", "zone-key")
    database = f"{world.prefix}-shopdb"
    assert not a.find_unlinked_fk_columns(database)
    assert attach_unmatched_fk_columns(database) == 0


def test_unlinked_reports_a_declared_fk_target_when_there_is_one(world) -> None:
    world.table("customers")
    world.column("customers", "id")
    world.table("orders")
    world.column("orders", "customer_id")
    _link(
        s.column__foreign_key,
        source_column_id=world.columns["orders.customer_id"],
        target_column_id=world.columns["customers.id"],
    )

    rows = {r["name"]: r for r in a.find_unlinked_fk_columns(f"{world.prefix}-shopdb")}
    assert rows["customer_id"]["fk_target_col_id"] == world.columns["customers.id"]
    # A column with no declared key still appears -- those are the ones the
    # semantic resolver exists for.
    assert rows["id"]["fk_target_col_id"] is None


def test_unlinked_scopes_to_one_database(world) -> None:
    world.database("otherdb")
    world.table("here")
    world.column("here", "x")
    world.table("there", database="otherdb")
    world.column("there", "y")

    scoped = {r["name"] for r in a.find_unlinked_fk_columns(f"{world.prefix}-shopdb")}
    assert scoped == {"x"}
    assert "y" in {r["name"] for r in a.find_unlinked_fk_columns()}


def test_unlinked_carries_the_columns_stored_distinct_values(world) -> None:
    world.table("orders")
    world.column("orders", "customer_ref")
    store().query_write(
        s.catalog_column.update()
        .where(s.catalog_column.c.id == world.columns["orders.customer_ref"])
        .values(distinct_values="[1001, 1002]", data_type="integer")
    )

    (row,) = a.find_unlinked_fk_columns(f"{world.prefix}-shopdb")
    assert row["distinct_values"] == "[1001, 1002]"
    assert row["data_type"] == "integer"
    assert row["schema_name"] == "public"


def test_key_probe_only_replaces_evidence_after_a_successful_read(world: World) -> None:
    from unittest.mock import MagicMock, patch

    import pandas as pd
    from auto_ontology.semantic import semantic_fk, visit_enter

    database = f"{world.prefix}-shopdb"
    table_id = world.table("orders")
    for pos, name in enumerate("abcdefgh", 1):
        world.column(
            "orders",
            name,
            pos,
            is_unique=True,
            distinct_values="[777]",
            sample_values="[42]",
        )
    target = world.attribute("g", owner="orders.g")
    connector = MagicMock(dialect="postgres", database_name=database)
    connector.qualify.return_value = "public.orders"
    connector.execute.side_effect = [
        pd.DataFrame({"id": [1]}),
        pd.DataFrame(),
        TimeoutError("cancelled"),
        TimeoutError("cancelled"),
        TimeoutError("cancelled"),
    ]
    with (
        patch.object(
            visit_enter, "_sampling_breaker", visit_enter._SamplingCircuitBreaker()
        ),
        patch.object(visit_enter, "_MAX_PROBE_TIMEOUTS", 3),
    ):
        visit_enter._store_key_distinct_values(
            {"id": table_id, "schema_name": "public", "name": "orders"},
            connector,
            set("abcdefg"),
        )
        keys = semantic_fk._KeyIndex(database, connector)
        assert keys.values(target) == [777]  # kept, and still compared
    assert connector.execute.call_count == 5
    rows = {r["name"]: r for r in a.find_unlinked_fk_columns(database)}
    assert rows["a"]["distinct_values"] == "[1]"
    assert rows["b"]["distinct_values"] is None  # successful empty read
    assert rows["c"]["distinct_values"] == "[777]"  # timed out
    assert rows["f"]["distinct_values"] == "[777]"  # budget exhausted
    assert rows["h"]["distinct_values"] == "[777]"  # not requested
    assert all(r["sample_values"] == "[42]" for r in rows.values())


def _mark_not_useful(column: str, world: World) -> None:
    store().query_write(
        s.catalog_column.update()
        .where(s.catalog_column.c.id == world.columns[column])
        .values(is_not_useful=True)
    )


def test_unlinked_excludes_not_useful_columns(world) -> None:
    world.table("orders")
    world.column("orders", "customer_id", 1)
    world.column("orders", "legacy_code", 2)
    _mark_not_useful("orders.legacy_code", world)

    names = {r["name"] for r in a.find_unlinked_fk_columns(f"{world.prefix}-shopdb")}
    assert names == {"customer_id"}


def test_set_not_useful_columns_flags_exactly_the_given_names(world) -> None:
    world.table("orders")
    world.column("orders", "a", 1)
    world.column("orders", "b", 2)
    _mark_not_useful("orders.a", world)

    d.set_not_useful_columns(world.tables["orders"], {"b"})

    flags = {
        r["name"]: r["is_not_useful"]
        for r in store().query_read(
            select(s.catalog_column.c.name, s.catalog_column.c.is_not_useful).where(
                s.catalog_column.c.table_id == world.tables["orders"]
            )
        )
    }
    assert flags == {"a": False, "b": True}


# --------------------------------------------------------------------------
# fetch_value_key_candidates
# --------------------------------------------------------------------------


def _mark_unique(column: str, world: World, distinct_values: str | None) -> None:
    store().query_write(
        s.catalog_column.update()
        .where(s.catalog_column.c.id == world.columns[column])
        .values(is_unique=True, distinct_values=distinct_values)
    )


def test_value_key_candidates_are_unique_attribute_owners(world) -> None:
    world.table("customers")
    world.column("customers", "id", 1)
    world.column("customers", "email", 2)
    world.column("customers", "status", 3)
    world.attribute("customer-id", owner="customers.id")
    world.attribute("customer-email", owner="customers.email")
    _mark_unique("customers.id", world, "[1, 2]")
    _mark_unique("customers.status", world, '["a"]')

    (row,) = a.fetch_value_key_candidates(f"{world.prefix}-shopdb")

    assert row == {
        "attribute_id": world.attributes["customer-id"],
        "column_id": world.columns["customers.id"],
        "column_name": "id",
        "data_type": None,
        "distinct_values": "[1, 2]",
        "table_id": world.tables["customers"],
        "table_name": "customers",
        "schema_name": "public",
    }


def test_value_key_candidates_exclude_pii_tagged_columns(world) -> None:
    world.table("customers")
    world.column("customers", "id", 1)
    world.column("customers", "email", 2)
    world.attribute("customer-id", owner="customers.id")
    world.attribute("customer-email", owner="customers.email")
    _mark_unique("customers.id", world, None)
    _mark_unique("customers.email", world, None)
    pii_tag = get_or_create_tag(name=PII_TAG_NAME)
    _link(
        s.tag_target, tag_id=pii_tag["id"], column_id=world.columns["customers.email"]
    )

    rows = a.fetch_value_key_candidates(f"{world.prefix}-shopdb")

    assert [row["column_name"] for row in rows] == ["id"]


def test_value_key_candidates_exclude_not_useful_columns(world) -> None:
    world.table("customers")
    world.column("customers", "id", 1)
    world.column("customers", "old_id", 2)
    world.attribute("customer-id", owner="customers.id")
    world.attribute("customer-old-id", owner="customers.old_id")
    _mark_unique("customers.id", world, None)
    _mark_unique("customers.old_id", world, None)
    _mark_not_useful("customers.old_id", world)

    rows = a.fetch_value_key_candidates(f"{world.prefix}-shopdb")

    assert [row["column_name"] for row in rows] == ["id"]


def test_value_key_candidates_scope_to_one_database(world) -> None:
    world.database("otherdb")
    world.table("there", database="otherdb")
    world.column("there", "id")
    attribute = world.attribute("there-id", owner="there.id")
    _mark_unique("there.id", world, None)
    world.table("here")
    local = world.column("here", "id", is_unique=False)
    _link(s.column__has_attribute, column_id=local, attribute_id=attribute)

    assert a.fetch_value_key_candidates(f"{world.prefix}-shopdb") == []
    (row,) = a.fetch_value_key_candidates(f"{world.prefix}-otherdb")


# --------------------------------------------------------------------------
# Extension-table candidates
# --------------------------------------------------------------------------


def _keyed_table(world, name: str, pk: list[str] | None = None) -> str:
    """A table keyed by ``id``, with a Term and an attribute on its key."""
    world.table(name, pk=pk or ["id"])
    world.column(name, "id")
    attribute_id = world.attribute(f"{name}-id", owner=f"{name}.id")
    term_id = world.term(name)
    _link(s.table__term, table_id=world.tables[name], term_id=term_id)
    _link(s.column_attribute__term, attribute_id=attribute_id, term_id=term_id)
    return world.tables[name]


@pytest.mark.parametrize("skipped", ["clients", "crm_accounts"])
def test_skipped_key_keeps_value_only_parent_in_shortlist(
    world: World, skipped: str
) -> None:
    from unittest.mock import MagicMock, patch

    from auto_ontology.semantic import extension_tables, visit_enter

    database = f"{world.prefix}-shopdb"
    for name in ("clients", "crm_accounts"):
        table_id = _keyed_table(world, name)
        d.store_column_distinct_values(table_id, {"id": ["ACC-001", "ACC-002"]})
    with patch.object(
        visit_enter, "probe_ascending_distinct_values", return_value=None
    ):
        visit_enter._store_key_distinct_values(
            {"id": world.tables[skipped], "name": skipped}, MagicMock(), {"id"}
        )
    rows = a.fetch_extension_candidates(database)
    child = next(r for r in rows if r["table_name"] == "crm_accounts")
    parents = extension_tables.shortlist_parents(child, rows, {})
    assert [r["table_name"] for r in parents] == ["clients"]


def test_extension_candidates_are_single_key_tables_with_a_term(world) -> None:
    _keyed_table(world, "customers")
    world.table("no_term", pk=["id"])
    world.column("no_term", "id")
    world.attribute("no_term-id", owner="no_term.id")
    world.table("composite", pk=["a", "b"])
    world.column("composite", "a", 1)
    world.column("composite", "b", 2)
    world.attribute("composite-a", owner="composite.a")
    _link(s.table__term, table_id=world.tables["composite"], term_id=world.term("c"))

    (row,) = a.fetch_extension_candidates(f"{world.prefix}-shopdb")

    assert row["table_name"] == "customers"
    assert row["pk_column"] == "id"
    assert row["pk_column_id"] == world.columns["customers.id"]
    assert row["attribute_ids"] == [world.attributes["customers-id"]]
    assert row["protected"] is False
    assert row["key_attribute_id"] == world.attributes["customers-id"]


def test_extension_candidates_skip_a_key_that_is_a_declared_fk(world) -> None:
    _keyed_table(world, "customers")
    _keyed_table(world, "customer_details")
    _link(
        s.column__foreign_key,
        source_column_id=world.columns["customer_details.id"],
        target_column_id=world.columns["customers.id"],
    )

    rows = a.fetch_extension_candidates(f"{world.prefix}-shopdb")

    assert [row["table_name"] for row in rows] == ["customers"]


def test_extension_candidates_protect_certified_and_edited_attributes(world) -> None:
    _keyed_table(world, "customers")
    _keyed_table(world, "orders")
    store().query_write(
        s.column_attribute.update()
        .where(s.column_attribute.c.id == world.attributes["customers-id"])
        .values(certified=True)
    )
    store().query_write(
        s.column_attribute.update()
        .where(s.column_attribute.c.id == world.attributes["orders-id"])
        .values(modified=func.now())
    )

    rows = a.fetch_extension_candidates(f"{world.prefix}-shopdb")

    assert {
        (r["table_name"], tuple(r["attribute_ids"]), r["protected"]) for r in rows
    } == {
        ("customers", (), True),
        ("orders", (), True),
    }
    assert {r["key_attribute_id"] for r in rows} == {
        world.attributes["customers-id"],
        world.attributes["orders-id"],
    }


def test_deleting_attributes_unlinks_both_sides(world) -> None:
    _keyed_table(world, "customers")
    world.table("orders")
    world.column("orders", "customer_id")
    world.references("orders.customer_id", "customers-id")
    attribute_id = world.attributes["customers-id"]

    assert a.delete_column_attributes(
        world.columns["customers.id"], [attribute_id, "missing"]
    ) == [attribute_id]

    unlinked = {
        row["id"] for row in a.find_unlinked_fk_columns(f"{world.prefix}-shopdb")
    }
    assert {
        world.columns["customers.id"],
        world.columns["orders.customer_id"],
    } <= unlinked
    assert not store().query_read(
        select(s.column_attribute__term).where(
            s.column_attribute__term.c.attribute_id == attribute_id
        )
    )
    assert a.delete_column_attributes(world.columns["customers.id"], []) == []


def _attribute_exists(attribute_id: str) -> bool:
    return bool(
        store().query_read(
            select(s.column_attribute.c.id).where(
                s.column_attribute.c.id == attribute_id
            )
        )
    )


def test_an_attribute_certified_since_the_read_is_not_deleted(world) -> None:
    _keyed_table(world, "customers")
    attribute_id = world.attributes["customers-id"]
    (row,) = a.fetch_extension_candidates(f"{world.prefix}-shopdb")
    assert row["attribute_ids"] == [attribute_id]
    store().query_write(
        s.column_attribute.update()
        .where(s.column_attribute.c.id == attribute_id)
        .values(certified=True)
    )

    assert a.delete_column_attributes(row["pk_column_id"], row["attribute_ids"]) == []
    assert _attribute_exists(attribute_id)


def test_a_key_that_gained_a_protected_attribute_is_left_whole(world) -> None:
    _keyed_table(world, "customers")
    attribute_id = world.attributes["customers-id"]
    (row,) = a.fetch_extension_candidates(f"{world.prefix}-shopdb")
    edited = world.attribute("customers-id-edited", owner="customers.id")
    store().query_write(
        s.column_attribute.update()
        .where(s.column_attribute.c.id == edited)
        .values(modified=func.now())
    )

    assert a.delete_column_attributes(row["pk_column_id"], row["attribute_ids"]) == []
    assert _attribute_exists(attribute_id)
    assert _attribute_exists(edited)


def _semantic_fk_targets(column_id: str) -> set[str]:
    rows = store().query_read(
        select(s.column__semantic_fk.c.attribute_id).where(
            s.column__semantic_fk.c.column_id == column_id
        )
    )
    return {row["attribute_id"] for row in rows}


def test_demoting_an_extension_key_points_it_at_the_parent(world) -> None:
    _keyed_table(world, "customers")
    _keyed_table(world, "dim_customer")
    child = world.attributes["dim_customer-id"]
    parent = world.attributes["customers-id"]

    assert a.demote_extension_key(
        world.columns["dim_customer.id"], [child], parent, rationale="same entity"
    ) == [child]

    assert not _attribute_exists(child)
    assert _semantic_fk_targets(world.columns["dim_customer.id"]) == {parent}
    edge = store().query_read(
        select(
            s.column__semantic_fk.c.method,
            s.column__semantic_fk.c.rationale,
            s.column__semantic_fk.c.containment,
            s.column__semantic_fk.c.join_verified,
        ).where(s.column__semantic_fk.c.column_id == world.columns["dim_customer.id"])
    )
    assert [dict(row) for row in edge] == [
        {
            "method": "extension_key",
            "rationale": "same entity",
            "containment": None,
            "join_verified": None,
        }
    ]


def test_demoting_writes_no_edge_when_nothing_is_deleted(world) -> None:
    _keyed_table(world, "customers")
    _keyed_table(world, "dim_customer")
    child = world.attributes["dim_customer-id"]
    store().query_write(
        s.column_attribute.update()
        .where(s.column_attribute.c.id == child)
        .values(certified=True)
    )

    assert (
        a.demote_extension_key(
            world.columns["dim_customer.id"], [child], world.attributes["customers-id"]
        )
        == []
    )
    assert _semantic_fk_targets(world.columns["dim_customer.id"]) == set()


def test_a_refused_edge_rolls_the_demotion_back(world, monkeypatch) -> None:
    _keyed_table(world, "customers")
    _keyed_table(world, "dim_customer")
    child = world.attributes["dim_customer-id"]
    monkeypatch.setattr(a, "merge_semantic_fk", lambda *args: False)

    with pytest.raises(ValueError):
        a.demote_extension_key(
            world.columns["dim_customer.id"], [child], world.attributes["customers-id"]
        )

    assert _attribute_exists(child)


# --------------------------------------------------------------------------
# Attribute descriptions
# --------------------------------------------------------------------------


@pytest.fixture
def describable(world):
    """``orders.customer_id`` -> ``customers.id``; the Customer Term in family NEW_."""
    world.table("customers")
    world.column("customers", "id", 1)
    world.column("customers", "name", 2)
    world.table("orders")
    world.column("orders", "customer_id")
    term = world.term("Customer", description="A buyer")
    for key, owner in (("customer-id", "customers.id"), ("name", "customers.name")):
        _link(
            s.column_attribute__term,
            attribute_id=world.attribute(key, owner=owner),
            term_id=term,
        )
    world.references("orders.customer_id", "customer-id")
    family = _add(s.term_family, schema_id=world.schemas["shopdb"], prefix="NEW_")
    _link(s.term__term_family, term_id=term, family_id=family, base_name="customers")
    return world


def _describe(world, key: str, text: str | None) -> None:
    store().query_write(
        s.column_attribute.update()
        .where(s.column_attribute.c.id == world.attributes[key])
        .values(description=text)
    )


def test_attributes_to_describe_skip_described_ones(describable) -> None:
    _describe(describable, "name", "Curated")
    _describe(describable, "customer-id", "  ")

    (row,) = a.fetch_attributes_to_describe(f"{describable.prefix}-shopdb")

    assert row["attribute_id"] == describable.attributes["customer-id"]
    assert row["column_id"] == describable.columns["customers.id"]
    assert row["term_description"] == "A buyer"
    assert row["table_name"] == "customers"
    assert row["family_prefix"] == "NEW_"


@pytest.mark.parametrize("reverse", [False, True])
def test_documented_scales_survive_attribute_generation_and_scoped_retrieval(
    world: World, monkeypatch: pytest.MonkeyPatch, reverse: bool
) -> None:
    from auto_ontology.retrieval.text_to_sql.react import information
    from auto_ontology.semantic import attribute_descriptions

    score = (
        "Higher scores mean earlier delivery. Delay risk is High below 30, "
        "Medium from 30 through 69, and Low at 70 or above. Timeliness and "
        "delay risk use the same cutoffs in opposite directions."
    )
    vendor = "Vendor risk is low below 5 points and high at 5 points or above."
    columns = [("score", score), ("vendor_risk", vendor)]
    if reverse:
        columns.reverse()
    world.table("deliveries")
    term = world.term("Delivery")
    for position, (name, description) in enumerate(columns, 1):
        world.column(
            "deliveries", name, position, data_type="INT", description=description
        )
        attribute = world.attribute(name, owner=f"deliveries.{name}")
        _link(s.column_attribute__term, attribute_id=attribute, term_id=term)

    monkeypatch.setattr(
        attribute_descriptions,
        "describe_columns",
        lambda *_args, **_kwargs: {
            "score": "Delay risk is high below 30 and low at 70 or above.",
            "vendor_risk": "Uses the same cutoffs as timeliness.",
        },
    )
    database = f"{world.prefix}-shopdb"
    assert attribute_descriptions.describe_column_attributes(database) == 2
    monkeypatch.setenv("TEXT_TO_SQL_REACT_MAX_INFORMATION_DESCRIPTION_CHARS", "200")
    reader = ToolContext(connectors=[], database_name=database)
    other = ToolContext(connectors=[], database_name="other")
    for name, description in columns:
        hits = [
            {
                "label": react_catalog.LABEL_COLUMN_ATTRIBUTE,
                "id": world.attributes[name],
            }
        ]
        assert description in information.render_hits(reader, name, hits)
        assert description not in information.render_hits(other, name, hits)

    monkeypatch.setenv("TEXT_TO_SQL_REACT_ATTRIBUTE_DESCRIPTIONS", "true")
    monkeypatch.setenv("TEXT_TO_SQL_REACT_CLIP_CATALOG", "true")
    monkeypatch.setenv("TEXT_TO_SQL_REACT_MAX_DESCRIPTION_CHARS", "160")
    (table,) = d.fetch_tables_by_ids([world.tables["deliveries"]])
    text = react_catalog._table_block(table, set(), seen_before=False)
    assert (
        "Higher scores mean earlier delivery. Delay risk is High <30, Medium 30–69, and Low ≥70."
        in text
    )
    assert (
        "Timeliness and delay risk use the same cutoffs in opposite directions." in text
    )
    assert vendor in text


@pytest.mark.parametrize("reverse", [False, True])
def test_water_tiers_from_the_persisted_description(
    world: World, monkeypatch: pytest.MonkeyPatch, reverse: bool
) -> None:
    from auto_ontology.retrieval.text_to_sql.react import information, loop
    from auto_ontology.retrieval.text_to_sql.tests.react_fakes import SQLiteConnector
    from auto_ontology.semantic import attribute_descriptions

    rule = (
        "Turbidity in NTU. Clarity is High below 3, Medium from 3 through 6, Low at 7 or above. "
        "Cloudiness is Low below 3, Medium from 3 through 6, High at 7 or above. "
        "The measures run in opposite directions."
    )
    columns = ["turbidity", "station"]
    if reverse:
        columns.reverse()
    world.table("water_samples")
    term = world.term("Water")
    for position, name in enumerate(columns, 1):
        world.column(
            "water_samples",
            name,
            position,
            data_type="INT",
            description=rule if name == "turbidity" else "Monitoring station code.",
        )
        attr = world.attribute(name, owner=f"water_samples.{name}")
        _link(s.column_attribute__term, attribute_id=attr, term_id=term)
    monkeypatch.setattr(
        attribute_descriptions,
        "describe_columns",
        lambda *_a, **_kw: {
            "turbidity": "Cloudiness is high at 7 or above.",
            "station": "Station code.",
        },
    )
    db = f"{world.prefix}-shopdb"
    assert attribute_descriptions.describe_column_attributes(db) == 2
    attr_id = world.attributes["turbidity"]
    stored = store().query_read(
        select(s.column_attribute.c.description).where(
            s.column_attribute.c.id == attr_id
        )
    )
    assert stored[0]["description"] == rule

    reader = ToolContext(connectors=[], database_name=db)
    other = ToolContext(connectors=[], database_name="other")
    hits = [{"label": react_catalog.LABEL_COLUMN_ATTRIBUTE, "id": attr_id}]
    monkeypatch.setenv("TEXT_TO_SQL_REACT_MAX_INFORMATION_DESCRIPTION_CHARS", "200")
    evidence = information.render_hits(reader, "water", hits)
    assert rule in evidence
    assert rule not in information.render_hits(other, "water", hits)
    monkeypatch.setenv("TEXT_TO_SQL_REACT_MAX_INFORMATION_DESCRIPTION_CHARS", "80")
    assert rule[:79] + "…" in information.render_hits(reader, "water", hits)

    # A deterministic reader takes both the bounds and labels from what it saw.
    connector = SQLiteConnector(f"CREATE TABLE water_samples ({', '.join(columns)});")
    connector.database_name = db
    reader.connectors.append(connector)
    reader.show_table("public", "water_samples")
    with closing(connector._conn) as conn:
        conn.executemany(
            "INSERT INTO water_samples (turbidity) VALUES (?)",
            [(v,) for v in (1, 2, 3, 3, 5, 6, 7, 9, 10, 11, 14)],
        )
        for measure, expected in [("Clarity", [2, 4, 5]), ("Cloudiness", [5, 4, 2])]:
            match = re.search(
                rf"{measure} is (High|Low) below (\d+), Medium from \d+ through (\d+), (High|Low) at",
                evidence,
            )
            assert match
            low, start, end, high = match.groups()
            sql = (
                "SELECT tier, COUNT(*) AS n FROM (SELECT CASE "
                f"WHEN turbidity < {start} THEN '{low}' WHEN turbidity > {end} THEN '{high}' "
                "ELSE 'Medium' END AS tier FROM water_samples) t GROUP BY tier"
            )
            observation, answer = loop.submit(reader, sql)
            assert answer is not None, observation
            counts = {
                row["tier"]: row["n"]
                for row in json.loads("".join(answer.db_response.result))
            }
            assert [counts[tier] for tier in ("High", "Medium", "Low")] == expected


@pytest.mark.parametrize("target_format", [None, "YYMMDD"])
def test_a_referenced_scale_identifies_which_column_uses_the_format(
    world: World, monkeypatch: pytest.MonkeyPatch, target_format: str | None
) -> None:
    from auto_ontology.semantic import attribute_descriptions

    world.table("days")
    world.column(
        "days",
        "day_key",
        data_type="INT",
        format=target_format,
        description="Keys below 240101 refer to archived orders.",
    )
    world.table("orders")
    world.column("orders", "placed", data_type="INT", format="YYYYMMDD")
    _link(
        s.column_attribute__term,
        attribute_id=world.attribute("day", owner="days.day_key"),
        term_id=world.term("Day"),
    )
    world.references("orders.placed", "day")
    monkeypatch.setattr(
        attribute_descriptions,
        "describe_columns",
        lambda *_args, **_kwargs: {"day_key": "Calendar day."},
    )
    assert (
        attribute_descriptions.describe_column_attributes(f"{world.prefix}-shopdb") == 1
    )

    (orders,) = d.fetch_tables_by_ids([world.tables["orders"]])
    line = react_catalog._column_line(orders["columns"][0], {})
    if target_format:
        assert "Format of days.day_key: YYMMDD." in line
    assert "Scale of days.day_key: Keys below 240101" in line
    assert "format: YYYYMMDD" in line


@pytest.mark.parametrize(
    "source", ["generated", "curated", "blank_local", "local", "certified"]
)
def test_late_reference_does_not_turn_a_target_scale_into_a_local_rule(
    world: World, monkeypatch: pytest.MonkeyPatch, source: str
) -> None:
    from auto_ontology.semantic import attribute_descriptions

    database = f"{world.prefix}-shopdb"
    rule = "Keys below 240101 refer to archived orders."
    local = "Keys below 20240101 refer to older records."
    world.table("days")
    world.column("days", "day_key", data_type="INT", description=rule)
    attr = world.attribute("day", owner="days.day_key")
    _link(s.column_attribute__term, attribute_id=attr, term_id=world.term("Day"))
    monkeypatch.setattr(
        attribute_descriptions,
        "describe_columns",
        lambda *a, **kw: {"day_key": "Calendar day."},
    )
    if source == "generated":
        assert attribute_descriptions.describe_column_attributes(database) == 1
    else:
        _describe(world, "day", rule)
    assert attribute_descriptions.describe_column_attributes(database) == 0
    world.table("orders")
    world.column(
        "orders",
        "placed",
        data_type="INT",
        format="YYYYMMDD",
        description=local if source == "certified" else None,
        description_certified=source == "certified",
    )
    world.references("orders.placed", "day")
    if source in ("blank_local", "local"):
        world.attribute("placed", owner="orders.placed")
        if source == "local":
            _describe(world, "placed", local)
    assert attribute_descriptions.describe_column_attributes(database) == 0
    monkeypatch.setenv("TEXT_TO_SQL_REACT_ATTRIBUTE_DESCRIPTIONS", "true")
    (orders,) = d.fetch_tables_by_ids([world.tables["orders"]])
    line = react_catalog._column_line(
        react_catalog._with_own_descriptions(orders)["columns"][0], {}
    )
    assert "format: YYYYMMDD" in line and "references public.days.day_key" in line
    if source in ("certified", "local"):
        assert local in line and rule not in line and "Referenced scale:" not in line
    else:
        assert f"Referenced scale: {rule}" in line
    (days,) = d.fetch_tables_by_ids([world.tables["days"]])
    assert days["columns"][0]["description"] == rule
    monkeypatch.setenv("TEXT_TO_SQL_REACT_ATTRIBUTE_DESCRIPTIONS", "false")
    assert rule not in react_catalog._column_line(
        react_catalog._with_own_descriptions(orders)["columns"][0], {}
    )


@pytest.mark.parametrize(
    "change", ["shared", "replace", "edit", "format", "late_share"]
)
@pytest.mark.parametrize(
    ("source", "draft"),
    [
        ("Keys below 240101 are archived.", "Calendar day."),
        ("High risk at 90 or above.", "High risk above 90."),
    ],
)
def test_generated_scale_requires_unchanged_single_owner(
    world: World, monkeypatch: pytest.MonkeyPatch, change: str, source: str, draft: str
) -> None:
    from auto_ontology.semantic import attribute_descriptions as stage

    world.table("days")
    src = world.column("days", "code", description=source, format="YYMMDD")
    attr = world.attribute("day", owner="days.code")
    _link(s.column_attribute__term, attribute_id=attr, term_id=world.term("Day"))
    world.database("another")
    world.table("history", database="another")
    other = world.column(
        "history",
        "date_key",
        description="Keys below 20240101 are archived.",
        format="YYYYMMDD",
    )
    links = s.column__has_attribute
    if change == "shared":
        _link(links, attribute_id=attr, column_id=other)

    def generate(*args: object, **kwargs: object) -> dict[str, str]:
        if change == "replace":
            store().query_write(links.delete().where(links.c.attribute_id == attr))
        if change in ("replace", "late_share"):
            _link(links, attribute_id=attr, column_id=other)
        if change in ("edit", "format"):
            data = (
                {"format": "YYYYMMDD"}
                if change == "format"
                else {"description": "Keys below 230101 are archived."}
            )
            store().query_write(
                s.catalog_column.update()
                .where(s.catalog_column.c.id == src)
                .values(**data)
            )
        return {"code": draft}

    monkeypatch.setattr(stage, "describe_columns", generate)
    assert stage.describe_column_attributes(f"{world.prefix}-shopdb") == 0
    assert (
        store().query_read(
            select(s.column_attribute.c.description).where(
                s.column_attribute.c.id == attr
            )
        )[0]["description"]
        is None
    )
    (table,) = d.fetch_tables_by_ids([world.tables["history"]])
    assert source not in table["columns"][0]["description"]


@pytest.mark.parametrize("aligned", [True, False])
def test_referenced_cutoff_belongs_to_displayed_target(
    world: World, aligned: bool
) -> None:
    world.table("orders")
    world.column("orders", "code")
    keys = sorted([world.attribute(k) for k in ("alpha", "omega")])
    if aligned:
        keys.reverse()
    for key, table, cutoff in zip(keys, ["z_days", "a_days"], [300, 100], strict=True):
        world.table(table)
        cid = world.column(table, "id")
        _link(s.column__has_attribute, column_id=cid, attribute_id=key)
        _link(
            s.column__semantic_fk,
            column_id=world.columns["orders.code"],
            attribute_id=key,
        )
        store().query_write(
            s.column_attribute.update()
            .where(s.column_attribute.c.id == key)
            .values(description=f"Keys below {cutoff} are archived.", certified=True)
        )
    (orders,) = d.fetch_tables_by_ids([world.tables["orders"]])
    line = react_catalog._column_line(orders["columns"][0], {})
    assert "references public.a_days.id" in line and "below 300" not in line
    assert "below 100" in line


@pytest.mark.parametrize("reviewed", [True, False])
def test_after_scale_edit_the_old_cutoff_is_not_shown(
    world: World, monkeypatch: pytest.MonkeyPatch, reviewed: bool
) -> None:
    from auto_ontology.semantic import attribute_descriptions as stage

    world.table("days")
    cid = world.column("days", "code", description="Keys below 100 are archived.")
    attr = world.attribute("code", owner="days.code")
    _link(s.column_attribute__term, attribute_id=attr, term_id=world.term("Day"))
    monkeypatch.setattr(
        stage, "describe_columns", lambda *a, **kw: {"code": "Calendar day."}
    )
    db = f"{world.prefix}-shopdb"
    assert stage.describe_column_attributes(db) == 1
    if reviewed:
        store().query_write(
            s.column_attribute.update()
            .where(s.column_attribute.c.id == attr)
            .values(description="Reviewed rule: below 150.", modified=func.now())
        )
    assert d.patch_catalog_node(cid, {"description": "Keys below 200 are archived."})
    stage.describe_column_attributes(db)
    (days,) = d.fetch_tables_by_ids([world.tables["days"]])
    line = days["columns"][0]["description"]
    assert "below 100" not in line
    assert ("below 150" if reviewed else "below 200") in line


def test_semantic_fk_ends_name_the_owning_column(describable) -> None:
    (end,) = a.fetch_semantic_fk_ends(f"{describable.prefix}-shopdb")

    assert end == {
        "source_column_id": describable.columns["orders.customer_id"],
        "source_table_name": "orders",
        "source_column_name": "customer_id",
        "target_attribute_id": describable.attributes["customer-id"],
        "target_table_name": "customers",
        "target_column_name": "id",
    }


def test_storing_attribute_descriptions_keeps_a_curated_one(describable) -> None:
    _describe(describable, "name", "Curated")

    written = a.store_attribute_descriptions(
        {
            describable.attributes["customer-id"]: "Identifies the customer.",
            describable.attributes["name"]: "Generated",
        }
    )

    assert written == 1
    rows = store().query_read(
        select(s.column_attribute.c.id, s.column_attribute.c.description).where(
            s.column_attribute.c.id.in_(list(describable.attributes.values()))
        )
    )
    assert {r["id"]: r["description"] for r in rows} == {
        describable.attributes["customer-id"]: "Identifies the customer.",
        describable.attributes["name"]: "Curated",
    }


def test_update_context_carries_the_column_description_and_family(
    describable,
) -> None:
    store().query_write(
        s.catalog_column.update()
        .where(s.catalog_column.c.id == describable.columns["customers.name"])
        .values(description="Full name")
    )
    term_id = store().query_read(
        select(s.column_attribute__term.c.term_id).where(
            s.column_attribute__term.c.attribute_id == describable.attributes["name"]
        )
    )[0]["term_id"]

    row = a.update_column_attribute(describable.attributes["name"], term_id)

    assert row["column_description"] == "Full name"
    assert row["family_prefix"] == "NEW_"


# --------------------------------------------------------------------------
# fetch_column_attribute_columns_map
# --------------------------------------------------------------------------


def test_columns_map_separates_primary_from_referenced(joined) -> None:
    result = a.fetch_column_attribute_columns_map([joined.attributes["customer-id"]])
    entry = result[joined.attributes["customer-id"]]

    assert entry["primary_column"]["column_name"] == "id"
    assert entry["primary_column"]["table_name"] == "customers"
    assert entry["primary_column"]["db_id"] == joined.databases["shopdb"]
    assert [c["table_name"] for c in entry["referenced_columns"]] == ["orders"]


def test_columns_map_defaults_every_requested_id(world) -> None:
    """Callers read these keys directly rather than defaulting them."""
    result = a.fetch_column_attribute_columns_map(["no-such-attr"])
    assert result == {
        "no-such-attr": {"primary_column": None, "referenced_columns": []}
    }


def test_columns_map_is_empty_for_an_empty_list() -> None:
    assert a.fetch_column_attribute_columns_map([]) == {}


# --------------------------------------------------------------------------
# merge_semantic_fk
# --------------------------------------------------------------------------


@pytest.mark.parametrize("change", ["stable", "moved", "shared", "declared"])
def test_merge_requires_the_checked_owner(world: World, change: str) -> None:
    world.table("customers")
    original = world.column("customers", "id")
    attr = world.attribute("customer-id", owner="customers.id")
    world.table("orders")
    src = world.column("orders", "buyer")
    if change != "stable":
        world.table("other")
        new = world.column("other", "id")
        if change == "declared":
            _link(s.column__foreign_key, source_column_id=src, target_column_id=new)
        else:
            _link(s.column__has_attribute, column_id=new, attribute_id=attr)
    if change == "moved":
        store().query_write(
            s.column__has_attribute.delete().where(
                s.column__has_attribute.c.column_id == original
            )
        )
    assert a.merge_semantic_fk(
        src,
        attr,
        a.SemanticFkEvidence(method="value_confirmed", join_verified=True),
        expected_owner=original,
    ) == (change in {"stable", "shared"})
    assert _semantic_fk_targets(src) == (
        {attr} if change in {"stable", "shared"} else set()
    )


def test_owner_bound_fallback_requires_the_same_declarations(world: World) -> None:
    world.table("accounts")
    owner = world.column("accounts", "id")
    attr = world.attribute("account-id", owner="accounts.id")
    world.table("orders")
    src = world.column("orders", "buyer")
    old = world.column("accounts", "legacy")
    other = world.column("accounts", "external")
    _link(s.column__foreign_key, source_column_id=src, target_column_id=old)

    def publish(*targets: str) -> bool:
        return a.merge_semantic_fk(
            src,
            attr,
            a.SemanticFkEvidence(method="value_confirmed", join_verified=True),
            expected_owner=owner,
            expected_declarations=frozenset(targets),
        )

    assert not publish(other)
    assert not publish(old, other)
    assert not _semantic_fk_targets(src)
    assert publish(old)
    assert _semantic_fk_targets(src) == {attr}


def test_merge_semantic_fk_is_idempotent(world) -> None:
    world.table("customers")
    world.column("customers", "id")
    world.table("orders")
    world.column("orders", "customer_id")
    attr = world.attribute("customer-id", owner="customers.id")

    for _ in range(2):
        a.merge_semantic_fk(world.columns["orders.customer_id"], attr)

    rows = store().query_read(
        select(s.column__semantic_fk.c.column_id).where(
            s.column__semantic_fk.c.attribute_id == attr
        )
    )
    assert len(rows) == 1


def test_merge_semantic_fk_stores_evidence_with_a_new_edge_only(world) -> None:
    world.table("customers")
    world.column("customers", "id")
    world.table("orders")
    world.column("orders", "customer_id")
    attr = world.attribute("customer-id", owner="customers.id")
    column = world.columns["orders.customer_id"]

    a.merge_semantic_fk(
        column,
        attr,
        a.SemanticFkEvidence(
            method="value_confirmed",
            containment=0.95,
            vector_distance=0.3,
            join_verified=True,
            rationale="named after the key",
        ),
    )
    a.merge_semantic_fk(column, attr, a.SemanticFkEvidence(method="llm_pick"))

    rows = store().query_read(
        select(
            s.column__semantic_fk.c.method,
            s.column__semantic_fk.c.containment,
            s.column__semantic_fk.c.vector_distance,
            s.column__semantic_fk.c.join_verified,
            s.column__semantic_fk.c.rationale,
        ).where(s.column__semantic_fk.c.attribute_id == attr)
    )
    assert rows == [
        {
            "method": "value_confirmed",
            "containment": 0.95,
            "vector_distance": 0.3,
            "join_verified": True,
            "rationale": "named after the key",
        }
    ]


def test_merge_semantic_fk_without_evidence_leaves_it_null(world) -> None:
    world.table("customers")
    world.column("customers", "id")
    world.table("orders")
    world.column("orders", "customer_id")
    attr = world.attribute("customer-id", owner="customers.id")

    a.merge_semantic_fk(world.columns["orders.customer_id"], attr)

    rows = store().query_read(
        select(s.column__semantic_fk.c.method, s.column__semantic_fk.c.rationale).where(
            s.column__semantic_fk.c.attribute_id == attr
        )
    )
    assert rows == [{"method": None, "rationale": None}]


def test_merge_semantic_fk_refuses_a_cross_database_edge(world) -> None:
    """A column and attribute in different ingested databases must never link.

    This is the only place a SEMANTIC_FK edge is created, so it is the only
    place that has to enforce this — every other writer (compilation, test
    fixtures, dev tooling) relies on this guard instead of checking first.
    """
    world.database("otherdb")
    world.table("customers")
    world.column("customers", "id")
    world.table("remote_orders", database="otherdb")
    world.column("remote_orders", "customer_id")
    attr = world.attribute("customer-id", owner="customers.id")

    written = a.merge_semantic_fk(world.columns["remote_orders.customer_id"], attr)
    assert written is False

    rows = store().query_read(
        select(s.column__semantic_fk.c.column_id).where(
            s.column__semantic_fk.c.attribute_id == attr
        )
    )
    assert rows == []


@pytest.mark.parametrize("flagged", ["orders.customer_id", "customers.id"])
def test_merge_semantic_fk_refuses_a_not_useful_column_on_either_end(
    world, flagged: str
) -> None:
    world.table("customers")
    world.column("customers", "id")
    world.table("orders")
    world.column("orders", "customer_id")
    attr = world.attribute("customer-id", owner="customers.id")
    _mark_not_useful(flagged, world)

    assert a.merge_semantic_fk(world.columns["orders.customer_id"], attr) is False
    assert _semantic_fk_targets(world.columns["orders.customer_id"]) == set()


# --------------------------------------------------------------------------
# find_shared_hub_bridge
# --------------------------------------------------------------------------


@pytest.fixture
def hub_and_spokes(world):
    """A real identity hub with a declared PK, and two spokes FK-ing into it.

    `robot_record` (docstring's own example) is the hub: its own declared PK
    is `id`, and both `spoke_a.hub_id` and `spoke_b.hub_id` hold a *forward*
    SEMANTIC_FK to the attribute that column owns -- the exact shape
    find_join_path's forward-only guard cannot connect.
    """
    world.table("hub", pk=["id"])
    world.column("hub", "id")
    world.attribute("hub-id", owner="hub.id")

    world.table("spoke_a")
    world.column("spoke_a", "hub_id")
    world.references("spoke_a.hub_id", "hub-id")

    world.table("spoke_b")
    world.column("spoke_b", "hub_id")
    world.references("spoke_b.hub_id", "hub-id")
    return world


def test_finds_the_shared_pk_anchored_hub(hub_and_spokes) -> None:
    result = a.find_shared_hub_bridge(
        hub_and_spokes.columns["spoke_a.hub_id"],
        hub_and_spokes.columns["spoke_b.hub_id"],
    )
    assert result == {"hub_table": "hub", "hub_column": "id"}


def test_shared_hub_bridge_is_order_independent(hub_and_spokes) -> None:
    assert a.find_shared_hub_bridge(
        hub_and_spokes.columns["spoke_b.hub_id"],
        hub_and_spokes.columns["spoke_a.hub_id"],
    ) == {"hub_table": "hub", "hub_column": "id"}


def test_hub_helpers_ignore_unselected_semantic_fks(hub_and_spokes) -> None:
    store().query_write(
        s.column__semantic_fk.update()
        .where(
            s.column__semantic_fk.c.column_id
            == hub_and_spokes.columns["spoke_b.hub_id"]
        )
        .values(use_in_join_paths=False)
    )

    assert (
        a.find_shared_hub_bridge(
            hub_and_spokes.columns["spoke_a.hub_id"],
            hub_and_spokes.columns["spoke_b.hub_id"],
        )
        == {}
    )
    assert a.find_anchor_hub_siblings(hub_and_spokes.tables["spoke_a"]) == ([], 0)


def test_shared_hub_bridge_returns_empty_for_the_same_column_twice(
    hub_and_spokes,
) -> None:
    col = hub_and_spokes.columns["spoke_a.hub_id"]
    assert a.find_shared_hub_bridge(col, col) == {}


def test_shared_hub_bridge_requires_the_targets_own_declared_pk(world) -> None:
    """Two FKs sharing a target that is NOT that table's declared PK must not bridge.

    Same shape as `hub_and_spokes`, but `hub.id` is never declared as the
    table's PK -- this is what keeps the function from treating "any
    attribute two FK columns happen to share" as a hub.
    """
    world.table("hub")  # no pk=...
    world.column("hub", "id")
    world.attribute("hub-id", owner="hub.id")
    world.table("spoke_a")
    world.column("spoke_a", "hub_id")
    world.references("spoke_a.hub_id", "hub-id")
    world.table("spoke_b")
    world.column("spoke_b", "hub_id")
    world.references("spoke_b.hub_id", "hub-id")

    result = a.find_shared_hub_bridge(
        world.columns["spoke_a.hub_id"], world.columns["spoke_b.hub_id"]
    )
    assert result == {}


def test_shared_hub_bridge_returns_empty_when_fks_target_different_attributes(
    world,
) -> None:
    world.table("hub_x", pk=["id"])
    world.column("hub_x", "id")
    world.attribute("hub-x-id", owner="hub_x.id")
    world.table("hub_y", pk=["id"])
    world.column("hub_y", "id")
    world.attribute("hub-y-id", owner="hub_y.id")
    world.table("spoke_a")
    world.column("spoke_a", "x_id")
    world.references("spoke_a.x_id", "hub-x-id")
    world.table("spoke_b")
    world.column("spoke_b", "y_id")
    world.references("spoke_b.y_id", "hub-y-id")

    result = a.find_shared_hub_bridge(
        world.columns["spoke_a.x_id"], world.columns["spoke_b.y_id"]
    )
    assert result == {}


# --------------------------------------------------------------------------
# find_anchor_hub_siblings
# --------------------------------------------------------------------------


def test_finds_the_hub_and_its_sibling(hub_and_spokes) -> None:
    results, truncated = a.find_anchor_hub_siblings(hub_and_spokes.tables["spoke_a"])
    assert truncated == 0
    by_target = {r["target_table"]: r for r in results}
    assert by_target["hub"]["is_hub"] is True
    assert by_target["hub"]["source_table"] == "spoke_a"
    assert by_target["spoke_b"]["is_hub"] is False
    assert by_target["spoke_b"]["hub_table"] == "hub"
    # The anchor itself and any non-sibling table must not show up.
    assert "spoke_a" not in by_target


def test_hub_siblings_are_empty_for_a_table_with_no_outgoing_fk(world) -> None:
    world.table("lonely")
    world.column("lonely", "id")
    results, truncated = a.find_anchor_hub_siblings(world.tables["lonely"])
    assert results == []
    assert truncated == 0


def test_hub_siblings_caps_and_reports_the_truncated_count(world) -> None:
    world.table("hub", pk=["id"])
    world.column("hub", "id")
    world.attribute("hub-id", owner="hub.id")
    world.table("anchor")
    world.column("anchor", "hub_id")
    world.references("anchor.hub_id", "hub-id")
    for i in range(3):
        name = f"sib{i}"
        world.table(name)
        world.column(name, "hub_id")
        world.references(f"{name}.hub_id", "hub-id")

    results, truncated = a.find_anchor_hub_siblings(
        world.tables["anchor"], max_siblings=2
    )
    siblings = [r for r in results if not r["is_hub"]]
    assert len(siblings) == 2
    assert truncated == 1


def test_hub_siblings_uncapped_when_max_siblings_is_none(world) -> None:
    world.table("hub", pk=["id"])
    world.column("hub", "id")
    world.attribute("hub-id", owner="hub.id")
    world.table("anchor")
    world.column("anchor", "hub_id")
    world.references("anchor.hub_id", "hub-id")
    for i in range(3):
        name = f"sib{i}"
        world.table(name)
        world.column(name, "hub_id")
        world.references(f"{name}.hub_id", "hub-id")

    results, truncated = a.find_anchor_hub_siblings(
        world.tables["anchor"], max_siblings=None
    )
    siblings = [r for r in results if not r["is_hub"]]
    assert len(siblings) == 3
    assert truncated == 0


def test_table_bridge_reaches_across_a_pk_anchored_shared_hub(hub_and_spokes) -> None:
    """A genuine identity hub is a real bridge, same as find_shared_hub_bridge finds.

    Two spokes connected only through a shared hub (both FKs point *at* the
    hub, neither points *out* of it) are reachable precisely because the hub
    column is the hub table's own declared PK -- the same discipline
    find_shared_hub_bridge applies. Without that PK check, this would be the
    exact "two unrelated FK columns coincidentally sharing a target"
    fabrication risk covered by
    test_sibling_fks_do_not_join_through_a_non_identity_shared_attribute.
    """
    bridge_tables, hops = a.find_table_bridge(
        hub_and_spokes.tables["spoke_a"], hub_and_spokes.tables["spoke_b"]
    )
    assert [t["name"] for t in bridge_tables] == ["hub"]
    assert [(h["source_table"], h["source_column"]) for h in hops] == [
        ("spoke_a", "hub_id"),
        ("hub", "id"),
    ]
    assert [(h["target_table"], h["target_column"]) for h in hops] == [
        ("hub", "id"),
        ("spoke_b", "hub_id"),
    ]


# --------------------------------------------------------------------------
# find_table_bridge
# --------------------------------------------------------------------------


@pytest.fixture
def bridged(world):
    """`orders -> customers -> addresses`, same shape as the join-path fixture.

    `customers` is a genuine intermediate bridge table: reachable by the
    ordinary forward-FK BFS, unlike the hub/spoke shape above.
    """
    world.table("orders")
    world.column("orders", "customer_id")
    world.table("customers")
    world.column("customers", "id", 1)
    world.column("customers", "address_id", 2)
    world.table("addresses")
    world.column("addresses", "id")
    world.attribute("customer-id", owner="customers.id")
    world.attribute("address-id", owner="addresses.id")
    world.references("orders.customer_id", "customer-id")
    world.references("customers.address_id", "address-id")
    return world


def test_finds_a_genuine_intermediate_bridge_table(bridged) -> None:
    bridge_tables, hops = a.find_table_bridge(
        bridged.tables["orders"], bridged.tables["addresses"]
    )
    assert [t["name"] for t in bridge_tables] == ["customers"]
    assert [(h["source_table"], h["source_column"]) for h in hops] == [
        ("orders", "customer_id"),
        ("customers", "address_id"),
    ]
    assert [(h["target_table"], h["target_column"]) for h in hops] == [
        ("customers", "id"),
        ("addresses", "id"),
    ]


def test_table_bridge_tries_both_directions(bridged) -> None:
    """SEMANTIC_FK is forward-only, so the reverse start must also be tried."""
    bridge_tables, hops = a.find_table_bridge(
        bridged.tables["addresses"], bridged.tables["orders"]
    )
    assert [t["name"] for t in bridge_tables] == ["customers"]
    assert hops


def test_table_bridge_restricts_to_allowed_table_ids(bridged) -> None:
    """A real bridge that was never a pre-filter candidate must be discarded."""
    bridge_tables, hops = a.find_table_bridge(
        bridged.tables["orders"],
        bridged.tables["addresses"],
        allowed_table_ids={bridged.tables["orders"], bridged.tables["addresses"]},
    )
    assert (bridge_tables, hops) == ([], [])


def test_table_bridge_allows_when_the_bridge_is_in_the_allowed_set(bridged) -> None:
    bridge_tables, hops = a.find_table_bridge(
        bridged.tables["orders"],
        bridged.tables["addresses"],
        allowed_table_ids={
            bridged.tables["orders"],
            bridged.tables["customers"],
            bridged.tables["addresses"],
        },
    )
    assert [t["name"] for t in bridge_tables] == ["customers"]


def test_table_bridge_returns_empty_for_unconnected_tables(world) -> None:
    world.table("alpha")
    world.column("alpha", "x")
    world.table("beta")
    world.column("beta", "y")
    assert a.find_table_bridge(world.tables["alpha"], world.tables["beta"]) == (
        [],
        [],
    )


# --------------------------------------------------------------------------
# find_kept_table_bridges
# --------------------------------------------------------------------------


def test_kept_table_bridges_finds_a_bridge_between_a_pair(bridged) -> None:
    bridge_tables, bridge_paths, skipped = a.find_kept_table_bridges(
        [bridged.tables["orders"], bridged.tables["addresses"]]
    )
    assert [t["name"] for t in bridge_tables] == ["customers"]
    assert len(bridge_paths) == 1
    assert skipped == 0


def test_kept_table_bridges_excludes_tables_already_kept(bridged) -> None:
    """A bridge table already in the kept set must not be "rediscovered"."""
    bridge_tables, bridge_paths, skipped = a.find_kept_table_bridges(
        [
            bridged.tables["orders"],
            bridged.tables["customers"],
            bridged.tables["addresses"],
        ]
    )
    assert bridge_tables == []
    # The join hops for both pairs touching customers are still surfaced.
    assert len(bridge_paths) >= 1


def test_kept_table_bridges_requires_at_least_two_tables(bridged) -> None:
    assert a.find_kept_table_bridges([]) == ([], [], 0)
    assert a.find_kept_table_bridges([bridged.tables["orders"]]) == ([], [], 0)


def test_kept_table_bridges_respects_the_cap(bridged) -> None:
    """max_bridge_tables=0 means no pair is ever checked."""
    bridge_tables, bridge_paths, skipped = a.find_kept_table_bridges(
        [bridged.tables["orders"], bridged.tables["addresses"]],
        max_bridge_tables=0,
    )
    assert (bridge_tables, bridge_paths) == ([], [])
    assert skipped == 1


def test_not_useful_column_ids_returns_only_flagged_columns(world) -> None:
    world.table("orders")
    world.column("orders", "a", 1)
    world.column("orders", "b", 2)
    _mark_not_useful("orders.b", world)

    ids = a.not_useful_column_ids(
        [world.columns["orders.a"], world.columns["orders.b"], ""]
    )
    assert ids == {world.columns["orders.b"]}


# --------------------------------------------------------------------------
# Value labels reach the information view's column results
# --------------------------------------------------------------------------


def _column_result(world, column: str) -> str | None:
    """The information view's line for *column*, read the way a search hit is."""
    from auto_ontology.catalog.constants import Labels
    from auto_ontology.dal.candidates import expand_info
    from auto_ontology.retrieval.text_to_sql.react import information

    column_id = world.columns[column]
    hit = expand_info([{"id": column_id, "label": Labels.COLUMN}])[column_id]
    ctx = ToolContext(connectors=[], database_name=f"{world.prefix}-shopdb")
    return information._column_line(ctx, hit)


def test_a_complete_list_reaches_the_information_view_whole(world) -> None:
    tiers = [f"tier-number-{i:02d}" for i in range(25)]
    world.table("accounts")
    world.column(
        "accounts",
        "tier",
        data_type="text",
        sample_values=json.dumps(tiers),
        sample_values_complete=True,
    )

    line = _column_result(world, "accounts.tier")

    assert "values (all when profiled): " in line
    assert "tier-number-24" in line  # past the 200-character clip


def test_a_partial_list_reaches_the_information_view_labelled(world) -> None:
    world.table("accounts")
    world.column(
        "accounts",
        "city",
        data_type="text",
        sample_values=json.dumps(["Paris", "Lyon"]),
        sample_values_complete=False,
    )

    assert "values (examples, not all): " in _column_result(world, "accounts.city")


def test_a_json_columns_key_names_are_never_shown_as_all(world) -> None:
    """A flag stored while the column was text does not carry over to JSON."""
    world.table("accounts")
    world.column(
        "accounts",
        "profile",
        data_type="jsonb",
        sample_values=json.dumps(["plan", "seats"]),
        sample_values_complete=True,
    )

    assert "values (examples, not all): " in _column_result(world, "accounts.profile")


def _stored_key_values(column_id: str) -> str | None:
    (row,) = store().query_read(
        select(s.catalog_column.c.distinct_values).where(
            s.catalog_column.c.id == column_id
        )
    )
    return row["distinct_values"]


def test_a_key_tagged_pii_during_resolution_keeps_no_values(world: World) -> None:
    from auto_ontology.semantic import semantic_fk

    table_id = world.table("people")
    column_id = world.column("people", "ssn", 1)
    assert semantic_fk._store_key_values(table_id, column_id, "ssn", ["1"])
    assert _stored_key_values(column_id) == '["1"]'

    pii = get_or_create_tag(name=PII_TAG_NAME)
    _link(s.tag_target, tag_id=pii["id"], column_id=column_id)
    assert not semantic_fk._store_key_values(table_id, column_id, "ssn", ["2"])
    assert _stored_key_values(column_id) == '["1"]'  # left to the clean-up


def test_a_key_value_write_waits_for_a_tag_being_added(world: World) -> None:
    """The tag is not committed when the write starts, and is still honoured."""
    from concurrent.futures import ThreadPoolExecutor, TimeoutError

    from auto_ontology.dal.session import write_transaction
    from auto_ontology.semantic import semantic_fk

    table_id = world.table("people")
    column_id = world.column("people", "ssn", 1)
    pii = get_or_create_tag(name=PII_TAG_NAME)
    with ThreadPoolExecutor(max_workers=1) as pool:
        with write_transaction():
            _link(s.tag_target, tag_id=pii["id"], column_id=column_id)
            write = pool.submit(
                semantic_fk._store_key_values, table_id, column_id, "ssn", ["1"]
            )
            with pytest.raises(TimeoutError):
                write.result(timeout=0.5)
        assert write.result(timeout=10) is False
    assert _stored_key_values(column_id) is None
