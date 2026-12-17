# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Model-interchange service tests.

Unit tests for Auto Ontology model YAML export/import, run against mocks.

The storage-level behaviour these do not reach — portable ``imported_id``
matching, and the export/import round-trip — is covered against a live database
by ``auto_ontology/dal/tests/test_model_interchange.py`` and by the recorded golden
reads."""

from __future__ import annotations

import io
import zipfile
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import yaml
from ossie_nvidia_auto_ontology import (
    AutoOntologyConversionError,
    convert_auto_ontology_to_ossie,
)
from pydantic import ValidationError

from auto_ontology.dal.model_interchange import (
    assemble_export_document,
    resolve_sql_column_ids,
)
from auto_ontology.semantic.constants import (
    SQL_ATTR_SOURCE_BRIDGE,
    SQL_ATTR_SOURCE_MANUAL,
    SQL_ATTR_SOURCE_SQL,
    SQL_ATTR_SOURCE_TABLE,
)
from auto_ontology.server.model_interchange import service
from auto_ontology.server.model_interchange.embed import (
    ImportEmbedBuffer,
    build_column_data_row,
    build_table_data_row,
    flush_import_embeddings,
)
from auto_ontology.server.model_interchange.schemas import (
    ExportRequest,
    AutoOntologyModelDocument,
    ModelFormat,
    ModelSemanticFk,
)


@contextmanager
def _null_transaction():
    """Stand in for ``write_transaction`` so unit tests need no live database."""
    yield


@pytest.fixture(autouse=True)
def _no_live_connection_lookup():
    """Sever the two connection lookups ``export_model`` reaches through.

    ``service.export_model`` calls ``_dialect_by_database_name()``, which reads
    ``get_connectors()`` and ``list_connections()`` — and the latter queries
    Postgres. Patching only the ``dal`` calls each test names leaves that path
    live, so these mock-backed tests quietly opened a connection and failed with
    ``OperationalError`` on any machine without the local stack up. CI never
    caught it: the workflow provides a Postgres service, so the call succeeded
    there and returned nothing.

    Autouse rather than per-test decorators so a test added later cannot
    reopen the hole. Both boundaries are stubbed instead of
    ``_dialect_by_database_name`` itself, which keeps its merge logic under
    test; a test that wants real dialects can patch these with its own values.
    """
    with (
        patch(
            "auto_ontology.server.model_interchange.service.get_connectors",
            return_value=[],
        ),
        patch(
            "auto_ontology.server.model_interchange.service.list_connections",
            return_value=[],
        ),
    ):
        yield


def _catalog_rows(*, db_id: str = "db-1", db_name: str = "retail") -> list[dict]:
    return [
        {
            "db_id": db_id,
            "db_name": db_name,
            "schema_id": "sch-1",
            "schema_name": "main",
            "table_id": "tbl-1",
            "table_name": "orders",
            "table_description": "Orders table",
            "pk": ["id"],
            "table_type": "table",
            "column_id": "col-1",
            "column_name": "id",
            "column_description": "",
            "column_type": "INTEGER",
            "sample_values": '["1", "2"]',
            "is_unique": True,
            "is_nullable": False,
            "ordinal_position": 1,
        },
    ]


def _export_rows(*, db_id: str = "db-1", db_name: str = "retail") -> dict:
    return {
        "catalog": _catalog_rows(db_id=db_id, db_name=db_name),
        "foreign_keys": [
            {"source_column_id": "col-1", "target_column_id": "col-2"},
        ],
        "joins": [
            {
                "source_table_id": "tbl-1",
                "target_table_id": "tbl-2",
                "join_columns": [{"source": "customer_id", "target": "id"}],
            },
        ],
        "terms": [
            {
                "id": "term-1",
                "name": "Order",
                "description": "An order",
                "represents": ["tbl-1"],
                "columns_attributes": [
                    {
                        "id": "attr-1",
                        "name": "order id",
                        "description": "",
                        "column_id": "col-1",
                    },
                ],
            },
        ],
        "semantic_fks": [
            {"column_id": "col-3", "column_attribute_id": "attr-1"},
        ],
        "sql_attributes": [
            {
                "id": "sa-manual",
                "name": "manual attr",
                "description": "",
                "expression": "SELECT id FROM orders",
                "source": SQL_ATTR_SOURCE_MANUAL,
                "sql": "SELECT id FROM orders",
                "term_id": "term-1",
                "database_name": db_name,
            },
            {
                "id": "sa-table",
                "name": "table attr",
                "description": "",
                "expression": "SELECT 1",
                "source": SQL_ATTR_SOURCE_TABLE,
                "sql": "SELECT 1",
                "term_id": "term-1",
                "database_name": db_name,
            },
            {
                "id": "sa-sql",
                "name": "sql attr",
                "description": "",
                "expression": "SELECT 2",
                "source": SQL_ATTR_SOURCE_SQL,
                "sql": "SELECT 2",
                "term_id": "term-1",
                "database_name": db_name,
            },
            {
                "id": "sa-bridge",
                "name": "bridge attr",
                "description": "",
                "expression": "SELECT 3",
                "source": SQL_ATTR_SOURCE_BRIDGE,
                "sql": "SELECT 3",
                "term_id": "term-1",
                "database_name": db_name,
            },
        ],
        "custom_analyses": [
            {
                "id": "ca-1",
                "name": "Top orders",
                "description": "Example",
                "sql": "SELECT * FROM orders",
                "database_name": db_name,
            },
        ],
    }


def test_assemble_export_document_groups_sql_attributes_by_source() -> None:
    document = assemble_export_document(
        _export_rows(),
        dialect_by_db_name={"retail": "sqlite"},
        sql_column_resolver=lambda _sql, _db: ["col-1"],
    )

    assert document.data_layer.databases[0].dialect == "sqlite"
    assert document.data_layer.databases[0].schemas[0].tables[0].columns[0].is_unique
    assert len(document.semantic_layer.sql_attributes.manual) == 1
    assert len(document.semantic_layer.sql_attributes.table) == 1
    assert len(document.semantic_layer.sql_attributes.sql) == 1
    assert len(document.semantic_layer.sql_attributes.bridge_table) == 1


def test_semantic_fk_without_join_path_flag_is_unspecified() -> None:
    """Omitted is not enabled: import must preserve a stored disablement."""
    semantic_fk = ModelSemanticFk(
        column_id="source-column",
        column_attribute_id="target-attribute",
    )

    assert semantic_fk.use_in_join_paths is None


def test_assemble_export_document_keeps_sample_value_types() -> None:
    """An integer column must leave as numbers, or a re-import cannot restore them."""
    rows = _export_rows()
    rows["catalog"] = [{**_catalog_rows()[0], "sample_values": [1, 2]}]

    document = assemble_export_document(
        rows,
        dialect_by_db_name={"retail": "sqlite"},
        sql_column_resolver=lambda _sql, _db: [],
    )

    column = document.data_layer.databases[0].schemas[0].tables[0].columns[0]
    assert column.sample_values == [1, 2]
    assert all(type(value) is int for value in column.sample_values)


@pytest.mark.parametrize(
    ("supplied", "expected"),
    [
        ([1, 2], "[1, 2]"),
        (["1", "2"], '["1", "2"]'),
        ([{"k": 1}], '[{"k": 1}]'),
        # JSON carries the type with each value, so a column whose samples
        # disagree is stored as it arrived rather than narrowed.
        (["a", 1], '["a", 1]'),
        ([], None),
    ],
)
@patch("auto_ontology.dal.model_interchange._resolve_entities_batch")
def test_import_catalog_encodes_supplied_sample_values(
    mock_resolve: MagicMock,
    supplied: list,
    expected: str | None,
) -> None:
    """Types survive the round trip, so a re-import restores what was exported."""
    from collections import defaultdict

    from auto_ontology.dal import schema as s
    from auto_ontology.dal.model_interchange import _import_catalog

    mock_resolve.side_effect = lambda _table, items, **_kw: {
        imported_id: (f"live-{imported_id}", True) for imported_id, _ in items
    }
    rows = _export_rows()
    rows["catalog"] = [{**_catalog_rows()[0], "sample_values": supplied}]
    document = assemble_export_document(
        rows,
        dialect_by_db_name={"retail": "sqlite"},
        sql_column_resolver=lambda _sql, _db: [],
    )

    _import_catalog(document, {}, defaultdict(int), defaultdict(int), None, {})

    column_calls = [
        call for call in mock_resolve.call_args_list if call[0][0] is s.catalog_column
    ]
    props = column_calls[0][0][1][0][1]
    assert props["sample_values"] == expected


def _in_scope_export_rows() -> dict:
    """Export rows whose semantic layer stays inside the exported catalog."""
    rows = _export_rows()
    rows["catalog"] = [
        *_catalog_rows(),
        {
            **_catalog_rows()[0],
            "column_id": "col-2",
            "column_name": "customer_id",
            "column_description": "",
            "sample_values": "[]",
            "is_unique": False,
            "is_nullable": True,
            "ordinal_position": 2,
        },
    ]
    rows["foreign_keys"] = [
        {"source_column_id": "col-2", "target_column_id": "col-1"},
    ]
    rows["joins"] = []
    rows["semantic_fks"] = [
        {
            "column_id": "col-2",
            "column_attribute_id": "attr-1",
            "use_in_join_paths": False,
        },
    ]
    return rows


def test_assemble_export_document_drops_references_outside_the_catalog() -> None:
    """A scoped export must not point at objects its own catalog omits.

    The fixture's foreign key, join and semantic FK all reach for tbl-2/col-2/
    col-3, which no exported database contains; keeping them would make the
    importer reject the file this very export produced.
    """
    document = assemble_export_document(
        _export_rows(),
        dialect_by_db_name={"retail": "sqlite"},
        sql_column_resolver=lambda _sql, _db: ["col-1", "col-outside"],
    )

    assert document.data_layer.foreign_keys == []
    assert document.data_layer.joins == []
    assert document.semantic_layer.semantic_fks == []
    assert document.semantic_layer.sql_attributes.manual[0].sql_column_is == ["col-1"]
    assert document.semantic_layer.custom_analyses[0].sql_column_is == ["col-1"]


def test_assemble_export_document_keeps_in_scope_references() -> None:
    document = assemble_export_document(
        _in_scope_export_rows(),
        dialect_by_db_name={"retail": "sqlite"},
        sql_column_resolver=lambda _sql, _db: [],
    )

    assert document.data_layer.foreign_keys[0].source_column_id == "col-2"
    assert document.semantic_layer.semantic_fks[0].column_attribute_id == "attr-1"
    assert document.semantic_layer.semantic_fks[0].use_in_join_paths is False
    assert document.semantic_layer.terms[0].represents == ["tbl-1"]


def test_assemble_export_document_keeps_term_generation_provenance() -> None:
    rows = _export_rows()
    rows["terms"][0]["generation_status"] = "fallback"
    rows["terms"][0]["generation_note"] = "the model returned no structured result"

    document = assemble_export_document(
        rows,
        dialect_by_db_name={"retail": "sqlite"},
        sql_column_resolver=lambda _sql, _db: [],
    )

    term = document.semantic_layer.terms[0]
    assert term.generation_status == "fallback"
    assert term.generation_note == "the model returned no structured result"


def test_legacy_term_without_generation_fields_defaults_to_generated() -> None:
    document = AutoOntologyModelDocument.model_validate(
        {
            "semantic_layer": {
                "terms": [{"id": "term-1", "name": "Order"}],
            }
        }
    )

    term = document.semantic_layer.terms[0]
    assert term.generation_status == "generated"
    assert term.generation_note is None


def test_unknown_term_generation_status_is_rejected() -> None:
    with pytest.raises(ValidationError):
        AutoOntologyModelDocument.model_validate(
            {
                "semantic_layer": {
                    "terms": [
                        {
                            "id": "term-1",
                            "name": "Order",
                            "generation_status": "unknown",
                        }
                    ],
                }
            }
        )


def test_assemble_export_document_drops_sql_attributes_of_absent_terms() -> None:
    rows = _export_rows()
    rows["terms"] = []
    document = assemble_export_document(
        rows,
        dialect_by_db_name={"retail": "sqlite"},
        sql_column_resolver=lambda _sql, _db: [],
    )

    assert document.semantic_layer.sql_attributes.manual == []
    assert document.semantic_layer.sql_attributes.table == []


def test_export_yaml_round_trips_through_safe_load() -> None:
    document = assemble_export_document(
        _export_rows(),
        dialect_by_db_name={"retail": "sqlite"},
        sql_column_resolver=lambda _sql, _db: [],
    )
    yaml_text = yaml.safe_dump(
        document.model_dump(mode="python"),
        sort_keys=False,
        default_flow_style=False,
    )
    loaded = yaml.safe_load(yaml_text)
    round_tripped = AutoOntologyModelDocument.model_validate(loaded)
    assert round_tripped.data_layer.databases[0].id == "db-1"
    assert (
        round_tripped.semantic_layer.terms[0].columns_attributes[0].column_id == "col-1"
    )


@patch(
    "auto_ontology.server.model_interchange.service.dal.make_cached_sql_column_resolver",
    return_value=lambda *args, **kwargs: [],
)
@patch("auto_ontology.server.model_interchange.service.dal.fetch_export_rows")
@patch("auto_ontology.server.model_interchange.service.dal.validate_database_ids")
def test_export_model_filters_by_database_id(
    mock_validate: MagicMock,
    mock_fetch: MagicMock,
    _mock_resolver: MagicMock,
) -> None:
    mock_fetch.return_value = _export_rows(db_id="db-2", db_name="inventory")

    yaml_text = service.export_model(ExportRequest(databases=["db-2"]))
    payload = yaml.safe_load(yaml_text)

    mock_validate.assert_called_once_with(["db-2"])
    mock_fetch.assert_called_once_with(["db-2"])
    assert payload["data_layer"]["databases"][0]["id"] == "db-2"
    assert (
        payload["data_layer"]["databases"][0]["schemas"][0]["database_name"]
        == "inventory"
    )


@patch(
    "auto_ontology.server.model_interchange.service.dal.make_cached_sql_column_resolver",
    return_value=lambda *args, **kwargs: [],
)
@patch("auto_ontology.server.model_interchange.service.dal.fetch_export_rows")
@patch("auto_ontology.server.model_interchange.service.dal.validate_database_ids")
def test_export_model_all_databases_uses_empty_filter(
    mock_validate: MagicMock,
    mock_fetch: MagicMock,
    _mock_resolver: MagicMock,
) -> None:
    mock_fetch.return_value = _export_rows()

    service.export_model(ExportRequest(databases=[]))

    mock_validate.assert_called_once_with([])
    mock_fetch.assert_called_once_with([])


@patch(
    "auto_ontology.server.model_interchange.service.dal.make_cached_sql_column_resolver",
    return_value=lambda *args, **kwargs: [],
)
@patch("auto_ontology.server.model_interchange.service.dal.fetch_export_rows")
@patch("auto_ontology.server.model_interchange.service.dal.validate_database_ids")
def test_export_model_ossie_format_emits_ossie_document(
    _mock_validate: MagicMock,
    mock_fetch: MagicMock,
    _mock_resolver: MagicMock,
) -> None:
    mock_fetch.return_value = _export_rows()

    yaml_text = service.export_model(
        ExportRequest(databases=[], format=ModelFormat.OSSIE),
    )
    payload = yaml.safe_load(yaml_text)

    assert "data_layer" not in payload
    model = payload
    assert [dataset["name"] for dataset in model["datasets"]] == ["order"]
    assert model["datasets"][0]["source"] == "retail.main.orders"


@patch(
    "auto_ontology.server.model_interchange.service.dal.make_cached_sql_column_resolver",
    return_value=lambda *args, **kwargs: [],
)
@patch("auto_ontology.server.model_interchange.service.dal.fetch_export_rows")
@patch("auto_ontology.server.model_interchange.service.dal.validate_database_ids")
def test_export_ossie_documents_zips_the_model_its_ontology_and_mapping(
    _mock_validate: MagicMock,
    mock_fetch: MagicMock,
    _mock_resolver: MagicMock,
) -> None:
    mock_fetch.return_value = _export_rows()
    request = ExportRequest(
        databases=[], format=ModelFormat.OSSIE, include_ontology=True
    )

    with zipfile.ZipFile(io.BytesIO(service.export_ossie_documents(request))) as zf:
        files = {name: zf.read(name).decode("utf-8") for name in zf.namelist()}

    semantic_model, ontology, mapping = service.OSSIE_EXPORT_FILES
    assert set(files) == {semantic_model, ontology, mapping}
    # The zip carries the same semantic model the single-file export returns.
    assert files[semantic_model] == service.export_model(request)
    concepts = [item["concept"] for item in yaml.safe_load(files[ontology])["ontology"]]
    assert concepts == ["Order"]
    references = yaml.safe_load(files[mapping])
    assert references["ontology_ref"]["iri"] == f"./{ontology}"
    assert references["semantic_model_ref"]["iri"] == f"./{semantic_model}"


def test_include_ontology_requires_the_ossie_format() -> None:
    with pytest.raises(ValidationError, match="only to the ossie format"):
        ExportRequest(databases=[], include_ontology=True)


@patch(
    "auto_ontology.server.model_interchange.service.dal.make_cached_sql_column_resolver",
    return_value=lambda *args, **kwargs: [],
)
@patch("auto_ontology.server.model_interchange.service.dal.fetch_export_rows")
@patch("auto_ontology.server.model_interchange.service.dal.validate_database_ids")
def test_export_model_ossie_reports_all_duplicate_custom_analysis_names(
    _mock_validate: MagicMock,
    mock_fetch: MagicMock,
    _mock_resolver: MagicMock,
) -> None:
    rows = _export_rows()
    rows["custom_analyses"] = [
        {
            "id": "ca-1",
            "name": "name25",
            "description": "",
            "sql": "SELECT 1",
            "database_name": "retail",
        },
        {
            "id": "ca-2",
            "name": "name25",
            "description": "",
            "sql": "SELECT 1",
            "database_name": "retail",
        },
        {
            "id": "ca-3",
            "name": "name3",
            "description": "",
            "sql": "SELECT 1",
            "database_name": "retail",
        },
        {
            "id": "ca-4",
            "name": "name3",
            "description": "",
            "sql": "SELECT 1",
            "database_name": "retail",
        },
    ]
    mock_fetch.return_value = rows

    with pytest.raises(
        AutoOntologyConversionError,
        match=r"duplicate names.*'name25' \(2\), 'name3' \(2\)",
    ):
        service.export_model(ExportRequest(databases=[], format=ModelFormat.OSSIE))


def _multi_table_term_rows() -> dict:
    """A term representing two tables, as a junction concept usually does."""
    rows = _export_rows()
    rows["catalog"] = [
        *_catalog_rows(),
        {
            **_catalog_rows()[0],
            "table_id": "tbl-2",
            "table_name": "categories",
            "table_description": "Categories table",
            "column_id": "col-2",
            "column_name": "category_id",
            "column_description": "",
            "sample_values": "[]",
            "is_unique": False,
            "is_nullable": True,
            "ordinal_position": 1,
        },
    ]
    rows["joins"] = []
    rows["semantic_fks"] = []
    rows["sql_attributes"] = []
    rows["terms"] = [
        {
            "id": "term-1",
            "name": "Category",
            "description": "A category",
            "represents": ["tbl-1", "tbl-2"],
            "columns_attributes": [
                {
                    "id": "attr-1",
                    "name": "order id",
                    "description": "",
                    "column_id": "col-1",
                },
                {
                    "id": "attr-2",
                    "name": "category id",
                    "description": "",
                    "column_id": "col-2",
                },
                {
                    "id": "attr-3",
                    "name": "category id again",
                    "description": "",
                    "column_id": "col-2",
                },
            ],
        },
    ]
    return rows


@patch(
    "auto_ontology.server.model_interchange.service.dal.make_cached_sql_column_resolver",
    return_value=lambda *args, **kwargs: [],
)
@patch("auto_ontology.server.model_interchange.service.dal.fetch_export_rows")
@patch("auto_ontology.server.model_interchange.service.dal.validate_database_ids")
def test_export_model_ossie_keeps_one_table_per_term(
    _mock_validate: MagicMock,
    mock_fetch: MagicMock,
    _mock_resolver: MagicMock,
) -> None:
    """A multi-table term exports as the single dataset Ossie can hold.

    The table contributing most of the term's column attributes wins, and the
    attributes of the other table go with it — an Ossie field may only name a
    column of its own dataset.
    """
    mock_fetch.return_value = _multi_table_term_rows()

    payload = yaml.safe_load(
        service.export_model(ExportRequest(databases=[], format=ModelFormat.OSSIE)),
    )

    datasets = payload["datasets"]
    assert [dataset["name"] for dataset in datasets] == ["category"]
    assert datasets[0]["source"] == "retail.main.categories"
    # The primary-key column no attribute exposes is exported as a field too.
    assert [field["name"] for field in datasets[0]["fields"]] == [
        "category_id",
        "category_id_again",
        "id",
    ]


@patch(
    "auto_ontology.server.model_interchange.service.dal.make_cached_sql_column_resolver",
    return_value=lambda *args, **kwargs: [],
)
@patch("auto_ontology.server.model_interchange.service.dal.fetch_export_rows")
@patch("auto_ontology.server.model_interchange.service.dal.validate_database_ids")
def test_export_model_auto_ontology_keeps_every_represented_table(
    _mock_validate: MagicMock,
    mock_fetch: MagicMock,
    _mock_resolver: MagicMock,
) -> None:
    mock_fetch.return_value = _multi_table_term_rows()

    payload = yaml.safe_load(service.export_model(ExportRequest(databases=[])))

    term = payload["semantic_layer"]["terms"][0]
    assert term["represents"] == ["tbl-1", "tbl-2"]
    assert len(term["columns_attributes"]) == 3


def test_dialects_fall_back_to_saved_settings_when_a_database_is_unreachable(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """One unreachable database must not fail the whole export."""
    with (
        patch(
            "auto_ontology.server.model_interchange.service.get_connectors",
            side_effect=ConnectionError("Can't connect to MySQL server"),
        ),
        patch(
            "auto_ontology.server.model_interchange.service.list_connections",
            return_value=[
                {"name": "dw", "type": "mysql"},
                {"name": "wwi", "type": "postgresql"},
            ],
        ),
    ):
        dialects = service._dialect_by_database_name()

    assert dialects == {"dw": "mysql", "wwi": "postgresql"}
    assert "Can't connect to MySQL server" in caplog.text


@patch(
    "auto_ontology.server.model_interchange.service.dal.make_cached_sql_column_resolver",
    return_value=lambda *args, **kwargs: [],
)
@patch("auto_ontology.server.model_interchange.service.dal.fetch_export_rows")
@patch("auto_ontology.server.model_interchange.service.dal.validate_database_ids")
@patch(
    "auto_ontology.server.model_interchange.service.get_connectors",
    side_effect=ConnectionError("Can't connect to MySQL server"),
)
@pytest.mark.parametrize("model_format", list(ModelFormat))
def test_export_model_succeeds_with_an_unreachable_database(
    _mock_connectors: MagicMock,
    _mock_validate: MagicMock,
    mock_fetch: MagicMock,
    _mock_resolver: MagicMock,
    model_format: ModelFormat,
) -> None:
    mock_fetch.return_value = _export_rows()

    yaml_text = service.export_model(ExportRequest(databases=[], format=model_format))

    assert yaml.safe_load(yaml_text)


def test_detect_model_format_tells_the_vocabularies_apart() -> None:
    assert service.detect_model_format({"data_layer": {}}) is ModelFormat.AUTO_ONTOLOGY
    assert (
        service.detect_model_format({"semantic_layer": {}}) is ModelFormat.AUTO_ONTOLOGY
    )
    flat_ossie = {"version": "0.2.0", "name": "retail", "datasets": []}
    assert service.detect_model_format(flat_ossie) is ModelFormat.OSSIE
    assert service.detect_model_format({"semantic_model": []}) is ModelFormat.OSSIE


@pytest.mark.parametrize(
    "document",
    [
        {"semantic_model": [{"name": "retail", "datasets": []}]},
        {"unrelated": "mapping"},
    ],
)
@patch("auto_ontology.server.model_interchange.service.dal.apply_import_model")
def test_import_model_rejects_unreadable_documents_before_touching_data(
    mock_apply: MagicMock,
    document: dict,
) -> None:
    """Read as native, these would validate as an empty model and wipe the
    catalog on a replacing import."""
    with pytest.raises(AutoOntologyConversionError):
        service.import_model(yaml.safe_dump(document), replace=True, embed=False)

    mock_apply.assert_not_called()


@patch("auto_ontology.server.model_interchange.service.dal.apply_import_model")
def test_import_model_converts_ossie_document_back_to_auto_ontology(
    mock_apply: MagicMock,
) -> None:
    """An Ossie file must reach the DAL as the Auto Ontology document it describes."""
    mock_apply.return_value = {}
    document = assemble_export_document(
        _export_rows(),
        dialect_by_db_name={"retail": "sqlite"},
        sql_column_resolver=lambda _sql, _db: [],
    )
    auto_ontology_yaml = yaml.safe_dump(
        document.model_dump(mode="python"), sort_keys=False
    )
    ossie_yaml = convert_auto_ontology_to_ossie(auto_ontology_yaml)

    summary = service.import_model(ossie_yaml, replace=True, embed=False)

    assert summary["format"] == ModelFormat.OSSIE.value
    imported = mock_apply.call_args[0][0]
    assert isinstance(imported, AutoOntologyModelDocument)
    assert [term.name for term in imported.semantic_layer.terms] == ["Order"]
    table = imported.data_layer.databases[0].schemas[0].tables[0]
    assert table.name == "orders"
    assert [column.name for column in table.columns] == ["id"]


@patch("auto_ontology.server.model_interchange.service.dal.apply_import_model")
def test_import_model_reports_auto_ontology_format(mock_apply: MagicMock) -> None:
    mock_apply.return_value = {}
    document = assemble_export_document(
        _export_rows(),
        dialect_by_db_name={"retail": "sqlite"},
        sql_column_resolver=lambda _sql, _db: [],
    )
    yaml_text = yaml.safe_dump(document.model_dump(mode="python"))

    summary = service.import_model(yaml_text, replace=True, embed=False)

    assert summary["format"] == ModelFormat.AUTO_ONTOLOGY.value


@patch("auto_ontology.server.model_interchange.service.flush_import_embeddings")
@patch("auto_ontology.server.model_interchange.service.dal.apply_import_model")
def test_import_model_flushes_embeddings_when_embed_true(
    mock_apply: MagicMock,
    mock_flush: MagicMock,
) -> None:
    mock_apply.return_value = {"terms": 1}
    mock_flush.return_value = {"skipped": False, "data_rows": 2, "semantic_rows": 3}
    document = assemble_export_document(
        _export_rows(),
        dialect_by_db_name={"retail": "sqlite"},
        sql_column_resolver=lambda _sql, _db: [],
    )
    yaml_text = yaml.safe_dump(document.model_dump(mode="python"))

    summary = service.import_model(yaml_text, replace=True, embed=True)

    mock_flush.assert_called_once()
    assert summary["embeddings"]["semantic_rows"] == 3


@patch("auto_ontology.server.model_interchange.service.flush_import_embeddings")
@patch("auto_ontology.server.model_interchange.service.dal.apply_import_model")
def test_import_model_skips_flush_when_embed_false(
    mock_apply: MagicMock,
    mock_flush: MagicMock,
) -> None:
    mock_apply.return_value = {"terms": 1}
    document = assemble_export_document(
        _export_rows(),
        dialect_by_db_name={"retail": "sqlite"},
        sql_column_resolver=lambda _sql, _db: [],
    )
    yaml_text = yaml.safe_dump(document.model_dump(mode="python"))

    service.import_model(yaml_text, replace=True, embed=False)

    mock_flush.assert_not_called()
    mock_apply.assert_called_once()
    assert mock_apply.call_args.kwargs["embed_buffer"] is None


@patch("auto_ontology.server.model_interchange.embed.resolve", return_value="")
def test_flush_import_embeddings_skips_without_api_key(
    _mock_resolve: MagicMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No key, no snapshot reads: queued repair ids must not make a
    skipped flush touch the store."""
    from auto_ontology.server.model_interchange import embed

    def build(ids: list[str]) -> tuple[list[dict], set[str]]:
        raise AssertionError("snapshot read on a skipped flush")

    monkeypatch.setattr(embed, "_committed_rows", build)
    buffer = ImportEmbedBuffer(
        data_rows=[{"text": "x"}],
        replaced_semantic_ids={"replaced"},
        own_repair_semantic_ids={"own"},
        repair_semantic_ids={"backlog"},
    )
    result = flush_import_embeddings(buffer)
    assert result["skipped"] is True
    assert result["data_rows"] == 0


def test_build_catalog_embed_rows_match_tabular_shape() -> None:
    column_row = build_column_data_row(
        live_id="col-live",
        column_name="id",
        column_description="pk",
        data_type="INTEGER",
        sample_values=["1", "2"],
        table_name="orders",
        schema_name="main",
        database_name="retail",
    )
    table_row = build_table_data_row(
        live_id="tbl-live",
        table_name="orders",
        table_description="Orders",
        schema_name="main",
        database_name="retail",
        columns=[{"column_name": "id", "data_type": "INTEGER", "description": "pk"}],
    )
    assert column_row["metadata"]["label"] == "Column"
    assert column_row["metadata"]["id"] == "col-live"
    assert "column_name: id" in column_row["text"]
    assert table_row["metadata"]["label"] == "Table"
    assert "columns:" in table_row["text"]


@patch("auto_ontology.dal.model_interchange.get_schemas")
@patch("auto_ontology.dal.model_interchange.get_dialects")
@patch("auto_ontology.dal.model_interchange.parse_query_single")
def test_resolve_sql_column_ids_returns_parser_column_ids(
    mock_parse: MagicMock,
    mock_dialects: MagicMock,
    mock_schemas: MagicMock,
) -> None:
    mock_dialects.return_value = ["sqlite"]
    mock_schemas.return_value = {}
    mock_parse.return_value.get_column_ids.return_value = ["col-1", "col-2"]

    assert resolve_sql_column_ids("SELECT id FROM orders", "retail") == [
        "col-1",
        "col-2",
    ]


def test_flush_embeds_then_replaces_vectors(monkeypatch: pytest.MonkeyPatch) -> None:
    """#525: embed first, then delete the replaced rows' old vectors, then
    write: the store appends, so the old vector must go, but only once its
    replacement exists. No repair marker clears here: marked ids publish
    through the pending protocol, never this path."""
    from auto_ontology.server.model_interchange import embed

    calls: list[tuple[str, object]] = []

    class FakeVDB:
        def delete_by_id(self, node_id: str) -> int:
            calls.append(("delete", node_id))
            return 1

    monkeypatch.setattr(embed, "resolve", lambda *_: "key")
    monkeypatch.setattr(
        embed, "get_embed_params", lambda: SimpleNamespace(model_name="m")
    )
    monkeypatch.setattr(embed, "get_semantic_vdb", FakeVDB)
    monkeypatch.setattr(
        embed,
        "embed_rows",
        lambda rows, params, what: calls.append(("embed", len(rows))) or rows,
    )
    monkeypatch.setattr(
        embed,
        "write_embedded_rows",
        lambda vdb, rows: calls.append(("write", len(rows))),
    )
    monkeypatch.setattr(
        embed,
        "_clear_embedding_repair_pending",
        lambda ids: calls.append(("clear-repair", set(ids))),
    )
    monkeypatch.setattr(embed, "_outstanding_repairs", lambda ids: set())
    buffer = embed.ImportEmbedBuffer(
        semantic_rows=[{"text": "t1", "metadata": {"id": "t1", "embedding": [0.1]}}],
        replaced_semantic_ids={"t1"},
    )

    embed.flush_import_embeddings(buffer)

    assert calls == [
        ("embed", 1),
        ("delete", "t1"),
        ("write", 1),
    ]


def test_flush_keeps_repair_state_for_rows_that_did_not_embed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An empty embedding drops its row without failing the flush. Every
    unmarked replaced id is still deleted and its embedded rows written --
    a missing placement heals by backfill on a repeat import. No repair
    marker clears on this path: a marked id is queued as an own repair
    and publishes write-before-prune instead."""
    from auto_ontology.server.model_interchange import embed

    calls: list[tuple[str, object]] = []

    class FakeVDB:
        def delete_by_id(self, node_id: str) -> int:
            calls.append(("delete", node_id))
            return 1

    def partial_embed(rows: list, params: object, what: str) -> list:
        embedded = [
            row
            for row in rows
            if (row["metadata"]["id"], row["metadata"]["database_name"])
            in {("done", "a"), ("partial", "a")}
        ]
        for row in embedded:
            row["metadata"]["embedding"] = [0.1]
        return embedded

    monkeypatch.setattr(embed, "resolve", lambda *_: "key")
    monkeypatch.setattr(
        embed, "get_embed_params", lambda: SimpleNamespace(model_name="m")
    )
    monkeypatch.setattr(embed, "get_semantic_vdb", FakeVDB)
    monkeypatch.setattr(embed, "embed_rows", partial_embed)
    monkeypatch.setattr(
        embed,
        "write_embedded_rows",
        lambda vdb, rows: calls.append(
            ("write", [row["metadata"]["id"] for row in rows])
        ),
    )
    monkeypatch.setattr(
        embed,
        "_clear_embedding_repair_pending",
        lambda ids: calls.append(("clear-repair", set(ids))),
    )
    monkeypatch.setattr(embed, "_outstanding_repairs", lambda ids: {"partial"})
    buffer = embed.ImportEmbedBuffer(
        semantic_rows=[
            _row("done", "a"),
            _row("partial", "a"),
            _row("partial", "b"),
            _row("dropped", "a"),
        ],
        replaced_semantic_ids={"done", "partial", "dropped"},
    )

    result = embed.flush_import_embeddings(buffer)

    assert calls == [
        ("delete", "done"),
        ("delete", "dropped"),
        ("delete", "partial"),
        ("write", ["done", "partial"]),
    ]
    assert result["semantic_rows"] == 2
    assert result["backfill_failed"] is False


def test_a_failed_embed_keeps_the_old_vectors(monkeypatch: pytest.MonkeyPatch) -> None:
    from auto_ontology.server.model_interchange import embed

    deleted: list[str] = []

    class FakeVDB:
        def delete_by_id(self, node_id: str) -> int:
            deleted.append(node_id)
            return 1

    def failing_embed(rows: list, params: object, what: str) -> list:
        raise RuntimeError("embedding endpoint down")

    cleared: list[set[str]] = []
    monkeypatch.setattr(embed, "resolve", lambda *_: "key")
    monkeypatch.setattr(
        embed, "get_embed_params", lambda: SimpleNamespace(model_name="m")
    )
    monkeypatch.setattr(embed, "get_semantic_vdb", FakeVDB)
    monkeypatch.setattr(embed, "embed_rows", failing_embed)
    monkeypatch.setattr(
        embed, "_clear_embedding_repair_pending", lambda ids: cleared.append(set(ids))
    )
    buffer = embed.ImportEmbedBuffer(
        semantic_rows=[{"metadata": {"id": "t1"}}], replaced_semantic_ids={"t1"}
    )

    with pytest.raises(RuntimeError):
        embed.flush_import_embeddings(buffer)

    assert deleted == []
    assert cleared == []


class _PlacementVDB:
    """Stores rows by (id, database), as placement writes and deletes see them."""

    def __init__(self, name: str, stored: set[tuple[str, str]]) -> None:
        self.name = name
        self.stored = set(stored)
        self.calls: list[tuple[str, object]] = []

    def stored_placements(self, node_ids: list[str]) -> set[tuple[str, str]]:
        self.calls.append(("lookup", sorted(node_ids)))
        return {pair for pair in self.stored if pair[0] in node_ids}

    def run(self, records: list, *, by_placement: bool = False) -> int:
        placements = _ids([record for batch in records for record in batch])
        self.calls.append(("write", placements, by_placement))
        self.stored.update(placements)
        return len(placements)

    def delete_placements(
        self, placements: list[tuple[str, str]], *, keep_placement_rows: bool = False
    ) -> int:
        self.calls.append(("dedupe", placements, keep_placement_rows))
        if not keep_placement_rows:
            self.stored -= set(placements)
        return 0

    def delete_by_id(self, node_id: str) -> int:
        self.calls.append(("delete", node_id))
        self.stored = {pair for pair in self.stored if pair[0] != node_id}
        return 1


def _ids(rows: list[dict]) -> list[tuple[str, str]]:
    return [(r["metadata"]["id"], r["metadata"]["database_name"] or "") for r in rows]


def _row(node_id: str, database: str | None) -> dict:
    return {"text": node_id, "metadata": {"id": node_id, "database_name": database}}


def _embedded(rows: list[dict], params: object, what: str) -> list[dict]:
    for row in rows:
        row["metadata"]["embedding"] = [0.1]
    return rows


def test_a_refused_row_clears_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    """With no row of ours written, its placement may hold another writer's."""
    vdb = _PlacementVDB("semantic", set())

    result, _ = _flush_backfill(
        monkeypatch,
        semantic=vdb,
        semantic_rows=[_row("t1", "a")],
        embedder=lambda rows, params, what: rows,
    )

    assert [call[0] for call in vdb.calls] == ["lookup"]
    assert result["backfilled"] == 0


def _flush_backfill(
    monkeypatch: pytest.MonkeyPatch,
    *,
    semantic: _PlacementVDB,
    data: _PlacementVDB | None = None,
    semantic_rows: list[dict] | None = None,
    catalog: dict[tuple[str, str], str] | None = None,
    catalog_rows: list[dict] | None = None,
    buffer: object | None = None,
    embedder: object = _embedded,
) -> tuple[dict, list[list[str]]]:
    from auto_ontology.server.model_interchange import embed

    built_for: list[list[str]] = []
    rows = semantic_rows or []

    def semantic_rows_for(ids: list[str]) -> list[dict]:
        built_for.append(ids)
        return [r for r in rows if r["metadata"]["id"] in ids]

    monkeypatch.setattr(embed, "resolve", lambda *_: "key")
    monkeypatch.setattr(
        embed, "get_embed_params", lambda: SimpleNamespace(model_name="m")
    )
    monkeypatch.setattr(embed, "get_semantic_vdb", lambda: semantic)
    monkeypatch.setattr(embed, "get_data_vdb", lambda: data)
    monkeypatch.setattr(
        embed,
        "_semantic_placements",
        lambda ids: {
            _ids([r])[0]: r["metadata"]["id"]
            for r in rows
            if r["metadata"]["id"] in ids
        },
    )
    monkeypatch.setattr(embed, "_semantic_rows", semantic_rows_for)
    monkeypatch.setattr(embed, "_catalog_placements", lambda ids: catalog or {})
    monkeypatch.setattr(embed, "_catalog_rows", lambda ids: catalog_rows or [])
    monkeypatch.setattr(embed, "embed_rows", embedder)
    if buffer is None:
        buffer = embed.ImportEmbedBuffer(
            backfill_semantic_ids=sorted({r["metadata"]["id"] for r in rows})
        )
    return embed.flush_import_embeddings(buffer), built_for


def test_a_retry_embeds_only_the_placements_with_no_vector(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """#970: a vector for t1 in database a must not stop its repair in b."""
    vdb = _PlacementVDB("semantic", {("t1", "a")})
    rows = [_row("t1", "a"), _row("t1", "b"), _row("s1", None)]

    result, built_for = _flush_backfill(monkeypatch, semantic=vdb, semantic_rows=rows)

    missing = [("s1", ""), ("t1", "b")]
    assert built_for == [["s1", "t1"]]
    assert vdb.calls[1:] == [
        ("write", [("t1", "b"), ("s1", "")], True),
        ("dedupe", missing, True),
    ]
    assert result["backfilled"] == 2
    # The import's own counts are its own rows only.
    assert result["semantic_rows"] == 0
    assert result["backfill_failed"] is False


def test_a_retry_with_every_vector_in_place_builds_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The lookup comes first, so an unchanged re-import builds no rows."""
    vdb = _PlacementVDB("semantic", {("t1", "a"), ("t1", "b"), ("s1", "")})
    rows = [_row("t1", "a"), _row("t1", "b"), _row("s1", None)]

    result, built_for = _flush_backfill(monkeypatch, semantic=vdb, semantic_rows=rows)

    assert built_for == []
    assert [call[0] for call in vdb.calls] == ["lookup"]
    assert result["backfilled"] == 0


def test_a_placement_built_twice_is_written_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Duplicate ids or rows must not leave a placement two vectors."""
    from auto_ontology.server.model_interchange import embed

    vdb = _PlacementVDB("semantic", set())
    rows = [_row("t1", "a"), _row("t1", "a")]
    buffer = embed.ImportEmbedBuffer(backfill_semantic_ids=["t1", "t1"])

    result, built_for = _flush_backfill(
        monkeypatch, semantic=vdb, semantic_rows=rows, buffer=buffer
    )

    assert built_for == [["t1"]]
    assert ("write", [("t1", "a")], True) in vdb.calls
    assert result["backfilled"] == 1


def test_matched_tables_are_repaired_in_the_data_collection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from auto_ontology.server.model_interchange import embed

    semantic = _PlacementVDB("semantic", set())
    data = _PlacementVDB("data", {("t1", "a")})
    rows = [_row("t1", "a"), _row("c1", "a")]
    buffer = embed.ImportEmbedBuffer(matched_table_ids=["t1"])

    result, _ = _flush_backfill(
        monkeypatch,
        semantic=semantic,
        data=data,
        catalog={("t1", "a"): "t1", ("c1", "a"): "t1"},
        catalog_rows=rows,
        buffer=buffer,
    )

    assert ("write", [("c1", "a")], True) in data.calls
    assert semantic.calls == []
    # Stamped like any catalog writer's rows, so a model switch is still seen.
    assert rows[1]["metadata"]["embed_model"] == "m"
    assert result["data_rows"] == 0
    assert result["backfilled"] == 1


def test_a_failed_backfill_does_not_cost_the_import_its_own_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from auto_ontology.server.model_interchange import embed

    written: list[list] = []

    class FakeVDB:
        def stored_placements(self, node_ids: list[str]) -> set[tuple[str, str]]:
            return set()

        def delete_by_id(self, node_id: str) -> int:
            return 1

    def embed_or_fail(rows: list, params: object, what: str) -> list:
        if what == "backfilled":
            raise RuntimeError("embedding endpoint down")
        return rows

    monkeypatch.setattr(embed, "resolve", lambda *_: "key")
    monkeypatch.setattr(
        embed, "get_embed_params", lambda: SimpleNamespace(model_name="m")
    )
    monkeypatch.setattr(embed, "get_semantic_vdb", FakeVDB)
    monkeypatch.setattr(
        embed, "_semantic_placements", lambda ids: {("old", "a"): "old"}
    )
    monkeypatch.setattr(embed, "_semantic_rows", lambda ids: [_row("old", "a")])
    monkeypatch.setattr(embed, "embed_rows", embed_or_fail)
    monkeypatch.setattr(
        embed, "write_embedded_rows", lambda vdb, rows: written.append(rows)
    )
    buffer = embed.ImportEmbedBuffer(
        semantic_rows=[{"metadata": {"id": "new"}}],
        backfill_semantic_ids=["old"],
    )

    result = embed.flush_import_embeddings(buffer)

    assert written == [[{"metadata": {"id": "new"}}]]
    assert result["semantic_rows"] == 1
    assert result["backfilled"] == 0
    assert result["backfill_failed"] is True
    assert result["failed"] == ["semantic backfill"]


def test_a_failed_repair_does_not_cost_the_import_its_own_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pending repairs from an earlier handoff publish on their own: a
    backlog batch the endpoint refuses must not discard this import's
    own semantic rows, delete the pending rows' old vectors, or clear
    their marker."""
    from auto_ontology.server.model_interchange import embed

    deleted: list[str] = []
    written: list[list] = []
    cleared: list[set[str]] = []

    class FakeVDB:
        def delete_by_id(self, node_id: str) -> int:
            deleted.append(node_id)
            return 1

    def embed_or_fail(rows: list, params: object, what: str) -> list:
        if any(row["metadata"]["id"] == "old" for row in rows):
            raise RuntimeError("embedding endpoint refuses the backlog")
        for row in rows:
            row["metadata"]["embedding"] = [0.1]
        return rows

    monkeypatch.setattr(embed, "resolve", lambda *_: "key")
    monkeypatch.setattr(
        embed, "get_embed_params", lambda: SimpleNamespace(model_name="m")
    )
    monkeypatch.setattr(embed, "get_semantic_vdb", FakeVDB)
    monkeypatch.setattr(embed, "embed_rows", embed_or_fail)
    monkeypatch.setattr(
        embed, "write_embedded_rows", lambda vdb, rows: written.append(rows)
    )
    monkeypatch.setattr(
        embed, "_clear_embedding_repair_pending", lambda ids: cleared.append(set(ids))
    )
    monkeypatch.setattr(embed, "_outstanding_repairs", lambda ids: set(ids) & {"old"})
    buffer = embed.ImportEmbedBuffer(
        semantic_rows=[_row("new", "a")],
        replaced_semantic_ids={"new"},
        repair_rows=[_row("old", "b")],
        repair_semantic_ids={"old"},
    )

    result = embed.flush_import_embeddings(buffer)

    assert deleted == ["new"]
    assert [[row["metadata"]["id"] for row in rows] for rows in written] == [["new"]]
    assert cleared == []
    assert result["semantic_rows"] == 1
    assert result["backfilled"] == 0
    assert result["backfill_failed"] is True


def test_a_partly_embedded_repair_is_left_pending(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A repair id is replaced only when every queued placement embeds:
    a partly embedded successor keeps its old vectors and its marker,
    while a fully embedded repair beside it still publishes."""
    from auto_ontology.server.model_interchange import embed

    cleared: list[set[str]] = []
    vdb = _PlacementVDB(
        "semantic", {("done", "a"), ("done", "old"), ("partial", "a"), ("partial", "b")}
    )

    def partial_embed(rows: list, params: object, what: str) -> list:
        embedded = [
            row
            for row in rows
            if (row["metadata"]["id"], row["metadata"]["database_name"])
            in {("done", "a"), ("partial", "a")}
        ]
        for row in embedded:
            row["metadata"]["embedding"] = [0.1]
        return embedded

    monkeypatch.setattr(embed, "resolve", lambda *_: "key")
    monkeypatch.setattr(
        embed, "get_embed_params", lambda: SimpleNamespace(model_name="m")
    )
    monkeypatch.setattr(embed, "get_semantic_vdb", lambda: vdb)
    monkeypatch.setattr(embed, "embed_rows", partial_embed)
    monkeypatch.setattr(
        embed, "_clear_embedding_repair_pending", lambda ids: cleared.append(set(ids))
    )
    monkeypatch.setattr(
        embed, "_outstanding_repairs", lambda ids: set(ids) & {"partial"}
    )
    buffer = embed.ImportEmbedBuffer(
        repair_rows=[_row("done", "a"), _row("partial", "a"), _row("partial", "b")],
        repair_semantic_ids={"done", "partial"},
    )

    result = embed.flush_import_embeddings(buffer)

    # Written by placement before any prune; the partly embedded id's
    # placements are never touched.
    assert vdb.calls == [
        ("write", [("done", "a")], True),
        ("dedupe", [("done", "a")], True),
        ("lookup", ["done"]),
        ("dedupe", [("done", "old")], False),
    ]
    assert cleared == [{"done"}]
    assert result["semantic_rows"] == 0
    assert result["backfilled"] == 1
    assert result["backfill_failed"] is True


def _repair_flush(
    monkeypatch: pytest.MonkeyPatch,
    vdb: _PlacementVDB,
    buffer: ImportEmbedBuffer,
    outstanding: set[str],
    cleared: list[set[str]],
) -> dict:
    from auto_ontology.server.model_interchange import embed

    monkeypatch.setattr(embed, "resolve", lambda *_: "key")
    monkeypatch.setattr(
        embed, "get_embed_params", lambda: SimpleNamespace(model_name="m")
    )
    monkeypatch.setattr(embed, "get_semantic_vdb", lambda: vdb)
    monkeypatch.setattr(embed, "embed_rows", _embedded)
    monkeypatch.setattr(
        embed, "_clear_embedding_repair_pending", lambda ids: cleared.append(set(ids))
    )
    monkeypatch.setattr(
        embed,
        "_outstanding_repairs",
        lambda ids: set(ids) & outstanding,
    )
    return embed.flush_import_embeddings(buffer)


def test_a_repair_with_an_unsettled_anchor_is_reported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every placement embeds, but the anchor is still stale, so the marker
    stays set and the result must say repair is still owed. The new vectors
    are written before the old placements are pruned, never deleted by id
    first, so an interruption cannot leave the id with no placements."""
    vdb = _PlacementVDB("semantic", {("old", "a"), ("old", "gone")})
    cleared: list[set[str]] = []
    from auto_ontology.server.model_interchange import embed

    buffer = embed.ImportEmbedBuffer(
        repair_rows=[_row("old", "b")],
        repair_semantic_ids={"old"},
    )

    result = _repair_flush(monkeypatch, vdb, buffer, {"old"}, cleared)

    assert result["backfilled"] == 1
    assert result["backfill_failed"] is True
    assert cleared == [{"old"}]
    assert [call[0] for call in vdb.calls] == ["write", "dedupe", "lookup", "dedupe"]
    assert vdb.calls[0] == ("write", [("old", "b")], True)
    assert vdb.calls[1] == ("dedupe", [("old", "b")], True)
    assert vdb.calls[3] == ("dedupe", [("old", "a"), ("old", "gone")], False)


def test_an_own_pending_row_left_unsettled_is_reported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A pending id this import itself changed publishes by placement,
    never delete-by-id, and keeps its marker while its anchor is stale;
    that is still owed repair and must be reported. It counts with the
    import's own semantic rows, not as backfill."""
    from auto_ontology.server.model_interchange import embed

    vdb = _PlacementVDB("semantic", {("own", "gone")})
    cleared: list[set[str]] = []
    buffer = embed.ImportEmbedBuffer(
        own_repair_rows=[_row("own", "a")],
        own_repair_semantic_ids={"own"},
    )

    result = _repair_flush(monkeypatch, vdb, buffer, {"own"}, cleared)

    assert ("delete", "own") not in vdb.calls
    assert vdb.stored == {("own", "a")}
    assert cleared == [{"own"}]
    assert result["semantic_rows"] == 1
    assert result["backfilled"] == 0
    assert result["backfill_failed"] is True


def test_a_failed_repair_write_keeps_old_vectors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If writing the replacement placements fails, nothing is pruned and
    no marker clears: the old vectors stay searchable."""
    from auto_ontology.server.model_interchange import embed

    class FailingVDB(_PlacementVDB):
        def run(self, records: list, *, by_placement: bool = False) -> int:
            self.calls.append(("write", [], by_placement))
            raise RuntimeError("vector store down")

    vdb = FailingVDB("semantic", {("old", "a")})
    cleared: list[set[str]] = []
    buffer = embed.ImportEmbedBuffer(
        repair_rows=[_row("old", "b")],
        repair_semantic_ids={"old"},
    )

    result = _repair_flush(monkeypatch, vdb, buffer, {"old"}, cleared)

    assert [call[0] for call in vdb.calls] == ["write"]
    assert cleared == []
    assert result["backfilled"] == 0
    assert result["backfill_failed"] is True


def test_a_failed_marker_read_back_reports_repair_owed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If the marker read-back itself fails, report owed rather than guess."""
    from auto_ontology.server.model_interchange import embed

    vdb = _PlacementVDB("semantic", {("old", "b")})
    cleared: list[set[str]] = []
    buffer = embed.ImportEmbedBuffer(
        repair_rows=[_row("old", "b")],
        repair_semantic_ids={"old"},
    )
    monkeypatch.setattr(embed, "resolve", lambda *_: "key")
    monkeypatch.setattr(
        embed, "get_embed_params", lambda: SimpleNamespace(model_name="m")
    )
    monkeypatch.setattr(embed, "get_semantic_vdb", lambda: vdb)
    monkeypatch.setattr(embed, "embed_rows", _embedded)
    monkeypatch.setattr(
        embed, "_clear_embedding_repair_pending", lambda ids: cleared.append(set(ids))
    )

    def unreadable(ids: set[str]) -> set[str]:
        raise RuntimeError("store down")

    monkeypatch.setattr(embed, "_outstanding_repairs", unreadable)

    result = embed.flush_import_embeddings(buffer)

    assert result["backfill_failed"] is True


def test_a_failed_own_pending_write_keeps_old_placements(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A pending id this import itself changed must not go through the
    own-row delete-by-id path: when its publication fails, its old
    placements stay stored, its marker stays set, and the import's
    unmarked rows are still written."""
    from auto_ontology.server.model_interchange import embed

    written: list[list] = []
    cleared: list[set[str]] = []

    class FailingVDB(_PlacementVDB):
        def run(self, records: list, *, by_placement: bool = False) -> int:
            placements = _ids([record for batch in records for record in batch])
            if any(node_id == "own" for node_id, _ in placements):
                raise RuntimeError("vector store down")
            return super().run(records, by_placement=by_placement)

    vdb = FailingVDB("semantic", {("own", "a"), ("new", "a")})

    monkeypatch.setattr(embed, "resolve", lambda *_: "key")
    monkeypatch.setattr(
        embed, "get_embed_params", lambda: SimpleNamespace(model_name="m")
    )
    monkeypatch.setattr(embed, "get_semantic_vdb", lambda: vdb)
    monkeypatch.setattr(embed, "embed_rows", _embedded)
    monkeypatch.setattr(
        embed, "write_embedded_rows", lambda vdb_, rows: written.append(rows)
    )
    monkeypatch.setattr(
        embed, "_clear_embedding_repair_pending", lambda ids: cleared.append(set(ids))
    )
    monkeypatch.setattr(embed, "_outstanding_repairs", lambda ids: set(ids) & {"own"})
    buffer = embed.ImportEmbedBuffer(
        semantic_rows=[_row("new", "a")],
        replaced_semantic_ids={"new"},
        own_repair_rows=[_row("own", "b")],
        own_repair_semantic_ids={"own"},
    )

    result = embed.flush_import_embeddings(buffer)

    assert ("delete", "own") not in vdb.calls
    assert ("own", "a") in vdb.stored
    assert cleared == []
    assert [[row["metadata"]["id"] for row in rows] for rows in written] == [["new"]]
    assert result["semantic_rows"] == 1
    assert result["backfilled"] == 0
    assert result["backfill_failed"] is True


def test_a_partly_embedded_own_pending_repair_is_left_pending(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A partly embedded own-pending id keeps its old vectors and its
    marker, while a complete own-pending id beside it still publishes
    and counts with the import's semantic rows."""
    from auto_ontology.server.model_interchange import embed

    vdb = _PlacementVDB(
        "semantic",
        {("done", "old"), ("partial", "a"), ("partial", "b")},
    )
    cleared: list[set[str]] = []

    def partial_embed(rows: list, params: object, what: str) -> list:
        embedded = [
            row
            for row in rows
            if (row["metadata"]["id"], row["metadata"]["database_name"])
            in {("done", "a"), ("partial", "a")}
        ]
        for row in embedded:
            row["metadata"]["embedding"] = [0.1]
        return embedded

    monkeypatch.setattr(embed, "resolve", lambda *_: "key")
    monkeypatch.setattr(
        embed, "get_embed_params", lambda: SimpleNamespace(model_name="m")
    )
    monkeypatch.setattr(embed, "get_semantic_vdb", lambda: vdb)
    monkeypatch.setattr(embed, "embed_rows", partial_embed)
    monkeypatch.setattr(
        embed, "_clear_embedding_repair_pending", lambda ids: cleared.append(set(ids))
    )
    monkeypatch.setattr(
        embed, "_outstanding_repairs", lambda ids: set(ids) & {"partial"}
    )
    buffer = embed.ImportEmbedBuffer(
        own_repair_rows=[
            _row("done", "a"),
            _row("partial", "a"),
            _row("partial", "b"),
        ],
        own_repair_semantic_ids={"done", "partial"},
    )

    result = embed.flush_import_embeddings(buffer)

    assert ("done", "a") in vdb.stored
    assert ("done", "old") not in vdb.stored
    assert {pair for pair in vdb.stored if pair[0] == "partial"} == {
        ("partial", "a"),
        ("partial", "b"),
    }
    assert not any(
        call[0] == "write" and any(node_id == "partial" for node_id, _ in call[1])
        for call in vdb.calls
    )
    assert cleared == [{"done"}]
    assert result["semantic_rows"] == 1
    assert result["backfilled"] == 0
    assert result["backfill_failed"] is True


@pytest.mark.parametrize("failing", ["own", "backlog"])
def test_own_and_backlog_repairs_do_not_share_fate(
    monkeypatch: pytest.MonkeyPatch, failing: str
) -> None:
    """Own-pending and backlog repairs publish apart: either group
    failing leaves the other written and cleared, with the failure
    reported and the counts kept in their own buckets."""
    from auto_ontology.server.model_interchange import embed

    vdb = _PlacementVDB("semantic", {("own", "old"), ("backlog", "old")})
    cleared: list[set[str]] = []

    def embed_or_fail(rows: list, params: object, what: str) -> list:
        if any(row["metadata"]["id"] == failing for row in rows):
            raise RuntimeError("embedding endpoint refuses the batch")
        return _embedded(rows, params, what)

    monkeypatch.setattr(embed, "resolve", lambda *_: "key")
    monkeypatch.setattr(
        embed, "get_embed_params", lambda: SimpleNamespace(model_name="m")
    )
    monkeypatch.setattr(embed, "get_semantic_vdb", lambda: vdb)
    monkeypatch.setattr(embed, "embed_rows", embed_or_fail)
    monkeypatch.setattr(embed, "write_embedded_rows", lambda vdb_, rows: len(rows))
    monkeypatch.setattr(
        embed, "_clear_embedding_repair_pending", lambda ids: cleared.append(set(ids))
    )
    monkeypatch.setattr(embed, "_outstanding_repairs", lambda ids: set(ids) & {failing})
    buffer = embed.ImportEmbedBuffer(
        semantic_rows=[_row("new", "a")],
        replaced_semantic_ids={"new"},
        own_repair_rows=[_row("own", "a")],
        own_repair_semantic_ids={"own"},
        repair_rows=[_row("backlog", "a")],
        repair_semantic_ids={"backlog"},
    )

    result = embed.flush_import_embeddings(buffer)

    surviving = "backlog" if failing == "own" else "own"
    assert (surviving, "a") in vdb.stored
    assert (failing, "old") in vdb.stored
    assert cleared == [{surviving}]
    assert result["semantic_rows"] == (1 if failing == "own" else 2)
    assert result["backfilled"] == (1 if failing == "own" else 0)
    assert result["backfill_failed"] is True


def test_an_ordinary_flush_failure_does_not_strand_repairs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The catalog has committed before the flush, so a failure in the
    import's ordinary data rows must not exit before its semantic rows,
    either repair group, either backfill, or the marker read-back. The
    ordinary failure still raises, after the independent groups run."""
    from auto_ontology.server.model_interchange import embed

    semantic = _PlacementVDB("semantic", {("own", "old"), ("backlog", "old")})
    data = _PlacementVDB("data", set())
    cleared: list[set[str]] = []
    read_back: list[set[str]] = []
    written: list[list] = []

    def embed_or_fail(rows: list, params: object, what: str) -> list:
        if any(row["metadata"]["id"] == "data" for row in rows):
            raise RuntimeError("embedding endpoint refuses the data rows")
        return _embedded(rows, params, what)

    monkeypatch.setattr(embed, "resolve", lambda *_: "key")
    monkeypatch.setattr(
        embed, "get_embed_params", lambda: SimpleNamespace(model_name="m")
    )
    monkeypatch.setattr(embed, "get_data_vdb", lambda: data)
    monkeypatch.setattr(embed, "get_semantic_vdb", lambda: semantic)
    monkeypatch.setattr(embed, "embed_rows", embed_or_fail)
    monkeypatch.setattr(
        embed, "write_embedded_rows", lambda vdb_, rows: written.append(rows)
    )
    monkeypatch.setattr(
        embed, "_clear_embedding_repair_pending", lambda ids: cleared.append(set(ids))
    )
    monkeypatch.setattr(
        embed,
        "_outstanding_repairs",
        lambda ids: read_back.append(set(ids)) or set(),
    )
    monkeypatch.setattr(
        embed, "_semantic_placements", lambda ids: {("missing", "a"): "missing"}
    )
    monkeypatch.setattr(embed, "_semantic_rows", lambda ids: [_row("missing", "a")])
    monkeypatch.setattr(
        embed, "_catalog_placements", lambda ids: {("table", "a"): "table"}
    )
    monkeypatch.setattr(embed, "_catalog_rows", lambda ids: [_row("table", "a")])
    buffer = embed.ImportEmbedBuffer(
        data_rows=[_row("data", "a")],
        semantic_rows=[_row("new", "a")],
        replaced_semantic_ids={"new"},
        own_repair_rows=[_row("own", "a")],
        own_repair_semantic_ids={"own"},
        repair_rows=[_row("backlog", "a")],
        repair_semantic_ids={"backlog"},
        backfill_semantic_ids=["missing"],
        matched_table_ids=["table"],
    )

    with pytest.raises(RuntimeError, match="refuses the data rows") as raised:
        embed.flush_import_embeddings(buffer)

    assert any(
        "embedding flush result before re-raising" in note
        and "'failed': ['data rows']" in note
        for note in raised.value.__notes__
    )

    assert [[row["metadata"]["id"] for row in rows] for rows in written] == [["new"]]
    assert {("own", "a"), ("backlog", "a"), ("missing", "a")} <= semantic.stored
    assert ("table", "a") in data.stored
    assert cleared == [{"own"}, {"backlog"}]
    assert read_back == [{"own", "backlog"}]


def test_a_failed_unmarked_embed_still_publishes_repairs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A refused unmarked semantic batch keeps its old vectors (no
    delete-by-id) and still raises, but only after the marked repair
    groups have published and cleared."""
    from auto_ontology.server.model_interchange import embed

    vdb = _PlacementVDB(
        "semantic", {("new", "old"), ("own", "old"), ("backlog", "old")}
    )
    cleared: list[set[str]] = []

    def embed_or_fail(rows: list, params: object, what: str) -> list:
        if any(row["metadata"]["id"] == "new" for row in rows):
            raise RuntimeError("embedding endpoint refuses the import")
        return _embedded(rows, params, what)

    monkeypatch.setattr(embed, "resolve", lambda *_: "key")
    monkeypatch.setattr(
        embed, "get_embed_params", lambda: SimpleNamespace(model_name="m")
    )
    monkeypatch.setattr(embed, "get_semantic_vdb", lambda: vdb)
    monkeypatch.setattr(embed, "embed_rows", embed_or_fail)
    monkeypatch.setattr(embed, "write_embedded_rows", lambda vdb_, rows: len(rows))
    monkeypatch.setattr(
        embed, "_clear_embedding_repair_pending", lambda ids: cleared.append(set(ids))
    )
    monkeypatch.setattr(embed, "_outstanding_repairs", lambda ids: set())
    buffer = embed.ImportEmbedBuffer(
        semantic_rows=[_row("new", "a")],
        replaced_semantic_ids={"new"},
        own_repair_rows=[_row("own", "a")],
        own_repair_semantic_ids={"own"},
        repair_rows=[_row("backlog", "a")],
        repair_semantic_ids={"backlog"},
    )

    with pytest.raises(RuntimeError, match="refuses the import"):
        embed.flush_import_embeddings(buffer)

    assert ("delete", "new") not in vdb.calls
    assert ("new", "old") in vdb.stored
    assert {("own", "a"), ("backlog", "a")} <= vdb.stored
    assert cleared == [{"own"}, {"backlog"}]


@pytest.mark.parametrize("failing", ["replaced", "own", "backlog"])
def test_a_failed_snapshot_read_does_not_strand_other_groups(
    monkeypatch: pytest.MonkeyPatch, failing: str
) -> None:
    """Post-commit snapshot reads prepare inside the flush, one group at
    a time: a backlog read failure cannot strand this import's own
    handoff or ordinary rows, and likewise for the other groups. The
    marker read-back still sees every queued repair id."""
    from auto_ontology.server.model_interchange import embed

    vdb = _PlacementVDB(
        "semantic",
        {("replaced", "old"), ("own", "old"), ("backlog", "old")},
    )
    cleared: list[set[str]] = []
    read_back: list[set[str]] = []
    written: list[list[dict]] = []

    def build(ids: list[str]) -> tuple[list[dict], set[str]]:
        if failing in ids:
            raise RuntimeError(f"snapshot read fails for {failing}")
        return [_row(node_id, "a") for node_id in ids], set(ids)

    monkeypatch.setattr(embed, "resolve", lambda *_: "key")
    monkeypatch.setattr(
        embed, "get_embed_params", lambda: SimpleNamespace(model_name="m")
    )
    monkeypatch.setattr(embed, "get_semantic_vdb", lambda: vdb)
    monkeypatch.setattr(embed, "embed_rows", _embedded)
    monkeypatch.setattr(
        embed,
        "write_embedded_rows",
        lambda vdb_, rows: written.append(rows) or len(rows),
    )
    monkeypatch.setattr(embed, "_committed_rows", build)
    monkeypatch.setattr(
        embed, "_clear_embedding_repair_pending", lambda ids: cleared.append(set(ids))
    )
    monkeypatch.setattr(
        embed,
        "_outstanding_repairs",
        lambda ids: read_back.append(set(ids)) or (set(ids) & {failing}),
    )
    buffer = embed.ImportEmbedBuffer(
        data_rows=[_row("data", "a")],
        semantic_rows=[_row("created", "a")],
        replaced_semantic_ids={"replaced"},
        own_repair_semantic_ids={"own"},
        repair_semantic_ids={"backlog"},
    )
    monkeypatch.setattr(embed, "get_data_vdb", lambda: _PlacementVDB("data", set()))

    if failing == "replaced":
        with pytest.raises(RuntimeError, match="snapshot read fails"):
            embed.flush_import_embeddings(buffer)
    else:
        result = embed.flush_import_embeddings(buffer)
        assert result["failed"] == [
            "own pending repairs" if failing == "own" else "backlog pending repairs"
        ]
        assert result["backfill_failed"] is True

    for node_id in ("own", "backlog"):
        expected = "old" if node_id == failing else "a"
        assert (node_id, expected) in vdb.stored
    written_ids = {row["metadata"]["id"] for rows in written for row in rows}
    assert ("replaced" in written_ids) is (failing != "replaced")
    # Created rows share the semantic group: held with it on a
    # snapshot failure, published with it otherwise.
    assert ("created" in written_ids) is (failing != "replaced")
    assert ("delete", "replaced") in vdb.calls or failing == "replaced"
    assert cleared == [
        {node_id} for node_id in ("own", "backlog") if node_id != failing
    ]
    assert read_back == [{"own", "backlog"}]


def test_unbuilt_snapshot_ids_keep_vectors_and_report_owed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An id whose snapshot builds nothing drops out of the delete set,
    and a marked id that builds nothing stays in the read-back."""
    from auto_ontology.server.model_interchange import embed

    vdb = _PlacementVDB("semantic", {("built", "old"), ("unbuilt", "old")})
    read_back: list[set[str]] = []
    monkeypatch.setattr(embed, "resolve", lambda *_: "key")
    monkeypatch.setattr(
        embed, "get_embed_params", lambda: SimpleNamespace(model_name="m")
    )
    monkeypatch.setattr(embed, "get_semantic_vdb", lambda: vdb)
    monkeypatch.setattr(embed, "embed_rows", _embedded)
    monkeypatch.setattr(embed, "write_embedded_rows", lambda vdb_, rows: len(rows))
    monkeypatch.setattr(
        embed,
        "_committed_rows",
        lambda ids: (
            [_row(node_id, "a") for node_id in ids if node_id == "built"],
            {node_id for node_id in ids if node_id == "built"},
        ),
    )
    monkeypatch.setattr(embed, "_clear_embedding_repair_pending", lambda ids: None)
    monkeypatch.setattr(
        embed,
        "_outstanding_repairs",
        lambda ids: read_back.append(set(ids)) or set(ids),
    )
    buffer = embed.ImportEmbedBuffer(
        replaced_semantic_ids={"built", "unbuilt"},
        repair_semantic_ids={"missing"},
    )

    result = embed.flush_import_embeddings(buffer)

    assert ("delete", "built") in vdb.calls
    assert ("delete", "unbuilt") not in vdb.calls
    assert ("unbuilt", "old") in vdb.stored
    assert read_back == [{"missing"}]
    assert result["backfill_failed"] is True
