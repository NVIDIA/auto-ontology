// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import type { TableType } from '@/enums/datasources';
import type { TagChip } from '@/types/tags';

export type Column = {
	id: string;
	column_name: string;
	/** Null when the connector could not read a type for the column. */
	data_type: string | null;
	database_name: string;
	schema_name: string;
	table_name: string;
	ordinal_position: number;
	description?: string;
	sample_values?: string[];
	description_certified?: boolean;
	/** Absent until the table's columns have been read. */
	tags?: TagChip[];
};

export type Table = {
	id: string;
	name: string;
	database_name: string;
	schema_name: string;
	columns_count: number;
	sql_count?: number;
	terms_count?: number;
	columns: Column[];
	table_type: TableType | null;
	description?: string;
	description_certified?: boolean;
	/** A user id or a group id. Null when the table is unassigned. */
	owner_id?: string | null;
	/**
	 * Read with the schema's table list, since the catalog has no table detail
	 * endpoint of its own. Absent on a table the tree only knows a count for.
	 */
	tags?: TagChip[];
};

export type Schema = {
	id: string;
	schema_name: string;
	tables_count: number;
	tables: Table[];
	description?: string;
	/** A user id or a group id. Null when the schema is unassigned. */
	owner_id?: string | null;
	/** ISO timestamp the schema was added to the catalog. Null for one that predates it. */
	created?: string | null;
	/** The tags on the schema; its page is built from the database's list, as a table's is. */
	tags?: TagChip[];
};

export type Database = {
	id: string;
	name: string;
	num_of_schemas: number;
	schemas: Schema[];
	description?: string;
	/** A user id or a group id. Null when the database is unassigned. */
	owner_id?: string | null;
	/** The connector kind, e.g. `snowflake`, when one was recorded. */
	dialect?: string | null;
	connector_type?: string | null;
	/** ISO timestamp the database was added to the catalog. */
	created?: string | null;
	/** ISO timestamp of the last catalog pull. Null when never pulled. */
	pulled?: string | null;
};
