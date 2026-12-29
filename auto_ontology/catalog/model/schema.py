# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The Schema aggregate: one schema's tables, columns and edges."""

import logging
import uuid
from auto_ontology.catalog.model.node import CatalogNode
import pandas as pd
import numpy as np
from auto_ontology.catalog.constants import Labels, TableTypes

pd.options.mode.chained_assignment = None

logger = logging.getLogger(__name__)


class Schema:
    def __init__(
        self,
        db_node: CatalogNode = None,
        schema_tables_df: pd.DataFrame = None,
        schema_columns_df: pd.DataFrame = None,
        schema_name: str = None,
        is_creation_mode: bool = True,
    ):
        self.db_node = db_node
        self.schema_node = None
        self.schema_name = ""

        self.tables_to_columns = {}  # key - table node object, value - list of exact column names
        self.tables_columns_pos = {}  # key - tuple of the form (exact table name, ordinal position), value - column name
        self.table_nodes = {}  # key - exact table name, value - table node object
        self.column_nodes = {}  # key - tuple of the form (exact column name, exact table name), value - column node object
        self.id_to_node = {}  # key - node id, value - column or table "full" names (schema_name.table_name.column_name
        # Folded-name resolution is asked once per SQL column reference, so
        # memoise it instead of rescanning the frames every time. Cleared
        # when a node is created, since a new name can make a folded lookup
        # that used to be unique ambiguous.
        self._table_resolution_cache: dict[str, str | None] = {}
        self._column_resolution_cache: dict[tuple[str, str], tuple[str, str]] = {}

        self.tables_df = schema_tables_df
        self.columns_df = schema_columns_df
        if schema_tables_df is not None and schema_columns_df is not None:
            table_names = self.tables_df.table_name.unique()
            self.columns_df = self.columns_df.loc[
                self.columns_df["table_name"].isin(table_names)
            ]

            self.tables_df["table_name_lower"] = self.tables_df["table_name"].apply(
                lambda x: x.lower()
            )
            if "table_type" not in self.tables_df.columns:
                self.tables_df["table_type"] = TableTypes.BASE_TABLE
            self.tables_df["table_type"] = (
                self.tables_df["table_type"]
                .astype(object)
                .fillna(TableTypes.BASE_TABLE)
                .apply(lambda x: str(x).lower())
            )
            if "id" not in self.tables_df.columns:
                self.tables_df["id"] = None
            mask = self.tables_df["id"].isna()
            self.tables_df.loc[mask, "id"] = [
                str(uuid.uuid4()) for _ in range(mask.sum())
            ]

            self.tables_df["full_name"] = self.tables_df.apply(
                lambda x: f"{x.table_schema}.{x.table_name}",
                axis=1,
            )

            self.id_to_node.update(
                self.tables_df.set_index("id")["full_name"].to_dict()
            )

            self.columns_df["table_name_lower"] = self.columns_df["table_name"].apply(
                lambda x: x.lower()
            )

            self.columns_df["column_name_lower"] = self.columns_df["column_name"].apply(
                lambda x: x.strip('"').lower()
            )
            if "id" not in self.columns_df.columns:
                self.columns_df["id"] = None
            mask = self.columns_df["id"].isna()
            self.columns_df.loc[mask, "id"] = [
                str(uuid.uuid4()) for _ in range(mask.sum())
            ]
            self.columns_df["data_type"] = self.columns_df["data_type"].str.strip('"')
            self.columns_df["full_name"] = self.columns_df.apply(
                lambda x: f"{x.table_schema}.{x.table_name}.{x.column_name}",
                axis=1,
            )
            self.id_to_node.update(
                self.columns_df.set_index("id")["full_name"].to_dict()
            )

            # Exact names only: "Stock" and "stock" in one schema are two
            # tables (PostgreSQL quoted identifiers), and keying this on the
            # lowercased name merged their columns into whichever table a
            # lookup happened to find first.
            self.columns_map = {}
            for _, row in self.columns_df.iterrows():
                table_columns = self.columns_map.setdefault(row["table_name"], {})
                table_columns[str(row["column_name"]).strip('"')] = True

            if is_creation_mode:  # ingestion mode
                self.reset_tables_props()
                self.reset_columns_props()

    def reset_tables_props(self):
        self.tables_df["props"] = self.tables_df.apply(
            lambda x: {
                "name": x["table_name"].strip('"'),
                "table_type": x["table_type"].lower(),
                "created": None if pd.isna(x["created"]) else x["created"],
                "description": None if pd.isna(x["description"]) else x["description"],
                "id": x.id,
            },
            axis=1,
        )
        self.tables_df["match_props"] = self.tables_df.apply(
            lambda x: {"id": x.id},
            axis=1,
        )

    def reset_columns_props(self):
        self.columns_df["props"] = self.columns_df.apply(
            lambda x: {
                "name": x["column_name"].strip('"'),
                "data_type": (
                    None if pd.isna(x["data_type"]) else x["data_type"].strip('"')
                ),
                # `pd.isna`, not a truthiness test: after normalize_columns
                # these are pandas' nullable dtypes, so a missing value is
                # pd.NA, which psycopg cannot adapt -- it aborts the whole
                # schema write rather than storing NULL. A connector is allowed
                # to omit is_nullable; see SQLDatabase.get_columns.
                "is_nullable": (
                    None if pd.isna(x["is_nullable"]) else bool(x["is_nullable"])
                ),
                "ordinal_position": (
                    None
                    if pd.isna(x["ordinal_position"])
                    else int(x["ordinal_position"])
                ),
                "description": None if pd.isna(x["description"]) else x["description"],
                "id": x.id,
            },
            axis=1,
        )
        self.columns_df["match_props"] = self.columns_df.apply(
            lambda x: {"id": x.id},
            axis=1,
        )

    def get_schema_name(self):
        return self.schema_name

    def get_db_node(self):
        return self.db_node

    def get_database_name(self):
        return self.db_node.get_name()

    def _resolve_table_name(self, table_name: str) -> str | None:
        """The stored spelling of *table_name*, or ``None``.

        Exact match first. A case-insensitive match is accepted only when it
        names exactly one table: SQL-derived names arrive lowercased, so a
        unique ``Customers`` must resolve from ``customers``. But when
        ``"Stock"`` and ``stock`` coexist, a lowercased lookup cannot say
        which one was meant, and guessing merged their columns in the
        persisted catalog.
        """
        if table_name in self.table_nodes:
            return table_name
        if table_name in self._table_resolution_cache:
            return self._table_resolution_cache[table_name]
        candidates = set()
        if self.tables_df is not None:
            exact = self.tables_df.loc[self.tables_df["table_name"] == table_name]
            if not exact.empty:
                self._table_resolution_cache[table_name] = table_name
                return table_name
            lowered = self.tables_df.loc[
                self.tables_df["table_name_lower"] == table_name.lower()
            ]
            candidates.update(lowered["table_name"].unique())
        candidates.update(
            name for name in self.table_nodes if name.lower() == table_name.lower()
        )
        resolved = candidates.pop() if len(candidates) == 1 else None
        self._table_resolution_cache[table_name] = resolved
        return resolved

    def _table_rows(self, table_name: str) -> pd.DataFrame | None:
        resolved = self._resolve_table_name(table_name)
        if resolved is None or self.tables_df is None:
            return self.tables_df.iloc[0:0] if self.tables_df is not None else None
        return self.tables_df.loc[self.tables_df["table_name"] == resolved].replace(
            np.nan, None
        )

    def _column_rows(self, column_name: str, table_name: str) -> pd.DataFrame | None:
        """Rows for *column_name* in the resolved table, exact case first."""
        resolved_table = self._resolve_table_name(table_name)
        if resolved_table is None or self.columns_df is None:
            return self.columns_df.iloc[0:0] if self.columns_df is not None else None
        rows = self.columns_df.loc[
            self.columns_df["table_name"] == resolved_table
        ].replace(np.nan, None)
        wanted = str(column_name).strip('"')
        exact = rows.loc[
            rows["column_name"].apply(lambda name: str(name).strip('"')) == wanted
        ]
        if not exact.empty:
            return exact
        lowered = rows.loc[rows["column_name_lower"] == wanted.lower()]
        spellings = {str(name).strip('"') for name in lowered["column_name"].unique()}
        return lowered if len(spellings) == 1 else rows.iloc[0:0]

    def get_table_nodes(self):
        if self.tables_df is not None:
            return self.tables_df.to_dict(orient="records")
        return []

    def get_column_nodes(self):
        if self.columns_df is not None:
            return self.columns_df.to_dict(orient="records")
        return []

    def get_table_columns_by_table_name(self, table_name):
        resolved = self._resolve_table_name(table_name)
        if resolved is None:
            return self.columns_df.column_name.iloc[0:0].unique()
        columns_df = self.columns_df.loc[
            self.columns_df["table_name"] == resolved
        ].replace(np.nan, None)
        return columns_df.column_name.unique()

    def add_column_to_table(self, table_node, column_node, ordinal_position=None):
        column_name = column_node.get_name()
        if table_node not in self.tables_to_columns.keys():
            self.tables_to_columns[table_node] = []
        if column_name not in self.tables_to_columns[table_node]:
            self.tables_to_columns[table_node].append(column_name)
            self.tables_columns_pos.update(
                {(table_node.name, ordinal_position): column_name}
            )

    def get_db_schema_edge(self):
        if self.db_node is None:
            raise Exception("No db node exists in the given schema object.")
        else:
            db_node = self.db_node
        if self.schema_node is None:
            raise Exception("No schema node exists in the given schema object.")
        else:
            schema_node = self.schema_node
        edge = (db_node, schema_node, {})
        return edge

    def get_schema_to_tables_edges(self):
        if self.tables_df is not None:
            edges_to_tables = [
                {
                    "vid": str(self.schema_node.get_id()),
                    "uid": table_id,
                    "props": {},
                }
                for table_id in [x["id"] for x in list(self.tables_df["props"])]
            ]
            return edges_to_tables
        return []

    def get_edges_per_table(self):
        edges_per_table = []

        if self.tables_df is not None:
            unique_tables = self.tables_df.drop_duplicates(
                subset=["table_schema", "table_name"]
            )
            for _, table in unique_tables.iterrows():
                # Exact name: a lowercased match handed every column of both
                # "Stock" and stock to whichever table came first, and the
                # other table got none.
                column_df = self.columns_df.loc[
                    self.columns_df["table_name"] == table["table_name"]
                ].replace(np.nan, None)
                column_df = column_df.loc[
                    column_df["table_schema"] == table["table_schema"]
                ]
                table_edges = [
                    {
                        "vid": table["props"]["id"],
                        "uid": column_id,
                        "props": {},
                    }
                    for column_id in [x["id"] for x in list(column_df["props"])]
                ]
                edges_per_table.append(table_edges)
        return edges_per_table

    def create_column_node(
        self,
        column_name,
        table_name="",
        data_type=None,
        id=None,
        description=None,
        is_nullable=None,
        ordinal_position=None,
    ):
        props = {"name": column_name}
        match_props = {"id": id}
        props = self.update_column_props_by_arguments(
            props,
            data_type,
            description,
            is_nullable,
            ordinal_position,
        )
        column_node = CatalogNode(
            column_name,
            label=Labels.COLUMN,
            props=props,
            existing_id=id,
            match_props=match_props,
        )
        self.column_nodes.update({(column_name, table_name): column_node})
        self._column_resolution_cache.clear()
        if str(column_node.get_id()) not in self.id_to_node:
            self.id_to_node.update(
                {
                    str(
                        column_node.get_id()
                    ): f"{self.schema_name}.{table_name}.{column_name}"
                }
            )

    def get_column_node(self, column_name, table_name):
        if (column_name, table_name) in self.column_nodes:
            return self.column_nodes[(column_name, table_name)]
        cached = self._column_resolution_cache.get((column_name, table_name))
        if cached is not None and cached in self.column_nodes:
            return self.column_nodes[cached]
        column_df = self._column_rows(column_name, table_name)
        if column_df is None or column_df.empty:
            raise ValueError(f"Column {column_name} is not in table {table_name}.")

        row = column_df.iloc[0]
        exact_column = str(row["column_name"]).strip('"')
        exact_table = row["table_name"]
        self._column_resolution_cache[(column_name, table_name)] = (
            exact_column,
            exact_table,
        )
        if (exact_column, exact_table) not in self.column_nodes:
            id = row["props"]["id"] if "props" in row.index else row["id"]
            data_type = (
                None if pd.isna(row["data_type"]) else str(row["data_type"]).strip('"')
            )
            description = (
                None
                if "description" not in row.index or pd.isna(row["description"])
                else row["description"]
            )
            is_nullable = (
                None
                if "is_nullable" not in row.index or pd.isna(row["is_nullable"])
                else row["is_nullable"]
            )
            ordinal_position = (
                None if "ordinal_position" not in row.index else row["ordinal_position"]
            )
            self.create_column_node(
                exact_column,
                exact_table,
                data_type,
                id=id,
                description=description,
                is_nullable=is_nullable,
                ordinal_position=ordinal_position,
            )
            self.add_column_to_table(
                self.get_table_node(exact_table),
                self.column_nodes[(exact_column, exact_table)],
                ordinal_position,
            )
        return self.column_nodes[(exact_column, exact_table)]

    def table_exists(self, table_name):
        return self._resolve_table_name(table_name) is not None

    def create_table_node(
        self,
        table_name,
        id=None,
        table_type=None,
        created=None,
        description=None,
    ):
        props = {"name": table_name}
        match_props = {"id": id}
        props = self.update_table_props_by_arguments(
            props,
            table_type,
            created,
            description,
        )
        table_node = CatalogNode(
            name=table_name,
            label=Labels.TABLE,
            props=props,
            existing_id=id,
            match_props=match_props,
        )
        self.table_nodes.update({table_name: table_node})
        self._table_resolution_cache.clear()
        self._column_resolution_cache.clear()
        if str(table_node.get_id()) not in self.id_to_node:
            self.id_to_node.update(
                {str(table_node.get_id()): f"{self.schema_name}.{table_name}"}
            )

    def get_table_node_props(self, table_name):
        table_df = self._table_rows(table_name)

        if table_df is None or table_df.empty:
            raise Exception(f"Table {table_name} is not in schema {self.schema_name}.")

        table = table_df.to_dict(orient="records")[0]
        return table["props"]

    def get_table_node_match_props(self, table_name):
        table_df = self._table_rows(table_name)

        if table_df is None or table_df.empty:
            raise Exception(f"Table {table_name} is not in schema {self.schema_name}.")

        table = table_df.to_dict(orient="records")[0]
        return table["match_props"]

    def get_table_node(self, table_name):
        resolved = self._resolve_table_name(table_name)
        if resolved is None:
            raise ValueError(f"Table {table_name} is not in schema {self.schema_name}.")
        if resolved not in self.table_nodes:
            table_df = self._table_rows(resolved)
            row = table_df.iloc[0]
            id = row["props"]["id"] if "props" in row.index else row["id"]
            created = (
                None
                if "created" not in row.index or pd.isna(row["created"])
                else row["created"]
            )
            description = (
                None
                if "description" not in row.index or pd.isna(row["description"])
                else row["description"]
            )
            node_table_type = (
                None
                if "table_type" not in row.index or pd.isna(row["table_type"])
                else row["table_type"]
            )
            self.create_table_node(
                row["table_name"],
                id,
                node_table_type,
                created,
                description,
            )
        return self.table_nodes[resolved]

    def get_schema_node(self):
        return self.schema_node

    def create_schema_node(self, schema_name, id=None):
        if self.schema_node is None:
            self.schema_name = schema_name
            props = {"name": schema_name}
            match_props = {
                "database_name": self.get_database_name(),
                "name": schema_name,
            }
            self.schema_node = CatalogNode(
                name=schema_name,
                label=Labels.SCHEMA,
                props=props,
                existing_id=id,
                match_props=match_props,
            )

    def is_column_in_table(self, table_node, column_name):
        if self.columns_df is not None:
            resolved = self._resolve_table_name(table_node.name)
            if resolved is None:
                return False
            columns = self.columns_map.get(resolved, {})
        else:
            columns = dict.fromkeys(self.tables_to_columns.get(table_node, []))
        if column_name in columns:
            return True
        lowered = [name for name in columns if name.lower() == column_name.lower()]
        return len(set(lowered)) == 1

    def replace_id(self, old_id, new_id):
        if old_id in self.id_to_node:
            name = self.id_to_node.pop(old_id)
            self.id_to_node.update({new_id: name})
        # the replace will work only for the dataframe that contains the old_id value
        table = self.tables_df.loc[self.tables_df["id"] == old_id].replace(np.nan, None)
        if not table.empty:
            table_props = table.iloc[0]["props"]
            table_props["id"] = new_id
            self.tables_df.replace(old_id, new_id, inplace=True)
        column = self.columns_df.loc[self.columns_df["id"] == old_id].replace(
            np.nan, None
        )
        if not column.empty:
            column_props = column.iloc[0]["props"]
            column_props["id"] = new_id
            self.columns_df.replace(old_id, new_id, inplace=True)

    def update_table_props_by_arguments(
        self,
        props,
        table_type,
        created,
        description,
    ):
        if table_type:
            props.update({"table_type": table_type.lower()})
        if created:
            props.update({"created": created})
        if description:
            props.update({"description": description})
        return props

    def update_column_props_by_arguments(
        self,
        props,
        data_type,
        description,
        is_nullable,
        ordinal_position,
    ):
        if data_type:
            props.update({"data_type": data_type})
        if description:
            props.update({"description": description})
        # `is not None`, not truthiness: `is_nullable` is a boolean, and a
        # falsy-skip would drop every NOT NULL column's value on the floor and
        # leave it NULL -- which reads back as nullable, the exact bug this
        # column's type change was meant to end.
        if is_nullable is not None and not pd.isna(is_nullable):
            props.update({"is_nullable": bool(is_nullable)})
        if not pd.isna(ordinal_position):
            props.update({"ordinal_position": ordinal_position})
        return props
