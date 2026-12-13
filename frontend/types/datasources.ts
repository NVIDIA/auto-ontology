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
	/** ISO timestamp the database was added to the catalog. */
	created?: string | null;
	/** ISO timestamp of the last catalog pull. Null when never pulled. */
	pulled?: string | null;
};

type RefreshChange<T> = { before: T; after: T };

type RefreshTableRef = { schema: string; table: string };

type RefreshColumnRef = RefreshTableRef & { column: string };

type RefreshForeignKey = { source: string; target: string };

type SemanticObjectResults<T> = Record<'created' | 'updated' | 'retained' | 'removed', T[]>;

type SemanticId = { id: string };
type SemanticRelationshipRef = { column_id: string; attribute_id: string };

type SemanticReconciliation =
	| { status: 'pending'; table_ids: string[]; pending_embedding_tables?: string[] }
	| { status: 'failed'; error: string; failed_tables?: string[] }
	| { status: 'cancelled' }
	| { status: 'superseded'; superseded_by: number }
	| {
			status: 'completed';
			table_ids: string[];
			objects: {
				terms: SemanticObjectResults<SemanticId>;
				column_attributes: SemanticObjectResults<SemanticId>;
				sql_attributes: SemanticObjectResults<SemanticId>;
				relationships: SemanticObjectResults<SemanticRelationshipRef>;
			};
			unresolved: { kind: string; id?: string; column_id?: string; reason: string }[];
			summary: Record<string, Record<string, number> | number>;
	  };

/** What one catalog refresh of a source changed. A rename is a column removed and one added. */
export type CatalogRefresh = {
	id: number;
	database_name: string;
	started_at: string;
	finished_at: string;
	report: {
		tables: {
			added: RefreshTableRef[];
			removed: RefreshTableRef[];
			changed: (RefreshTableRef & {
				changes: Partial<{
					table_type: RefreshChange<string | null>;
					pk: RefreshChange<string[] | null>;
				}>;
			})[];
		};
		columns: {
			added: (RefreshColumnRef & { data_type: string | null })[];
			removed: (RefreshColumnRef & { data_type: string | null })[];
			changed: (RefreshColumnRef & {
				/** False when the column was dropped and re-added under the same name. */
				id_kept: boolean;
				changes: Partial<{
					data_type: RefreshChange<string | null>;
					is_nullable: RefreshChange<boolean | null>;
				}>;
			})[];
		};
		foreign_keys: { added: RefreshForeignKey[]; removed: RefreshForeignKey[] };
		summary: Record<string, Record<string, number>>;
		/** Ids of reviewed definitions this refresh made incompatible. */
		incompatible: { sql_attributes: string[]; column_attributes: string[] };
		/** True if the refresh verified that the source has no relations in scope. */
		catalog_empty?: true;
		/** Listed relations that could not be read; cataloged ones kept their previous metadata. */
		unreadable_tables?: { schema: string; table: string }[];
		/** True if the PK/FK review check did not finish during this refresh. */
		key_check_pending?: true;
		/** Semantic readback is published only after a complete rebuild. */
		semantic_reconciliation?: SemanticReconciliation;
	};
};
