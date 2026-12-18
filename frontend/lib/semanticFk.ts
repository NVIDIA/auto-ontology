// SPDX-FileCopyrightText: Copyright (c) 2026 workdd
// SPDX-License-Identifier: Apache-2.0

import type { TableSemanticFk } from '@/types/exploration';

/** Whether a semantic FK leaves the table being viewed or reaches it. */
export type SemanticFkDirection = 'outgoing' | 'incoming';

/** One row of the table-detail Semantic FKs list, ready to render. */
export type SemanticFkRow = {
	key: string;
	direction: SemanticFkDirection;
	/** `schema.table.column` on this table's side. */
	here: string;
	/** `schema.table.column` on the other table's side. */
	there: string;
	method: string;
	/** Plain-language meaning of `method`, for a tooltip. */
	methodHint: string;
	dataBacked: boolean;
	containment: string;
	distance: string;
	joinVerified: string;
	rationale: string | null;
	/** Edges compile left out of join routes, e.g. a self-reference. */
	usedInJoinPaths: boolean;
};

const METHOD_HINTS: Record<string, string> = {
	declared: 'A foreign key constraint in the database.',
	extension_key:
		"The source table was judged an extension of the target's, and its key demoted to reference it.",
	value_confirmed: "A vector-search hit whose key holds the FK's values.",
	value_match: "The model's pick among keys found by the FK's values alone.",
	meaning_judged:
		"The values matched only because the key holds nearly every value in the FK's range, so the model judged names and descriptions alone.",
	llm_pick: "The model's pick among vector-search hits, not checked against the values.",
};

const UNKNOWN_METHOD_HINT = 'The edge was made before the method was recorded.';

/** Fallback for a missing number or flag. */
export const NOT_MEASURED = '—';

const qualified = (schema: string | null, table: string | null, column: string | null): string =>
	[schema, table, column].filter((part) => part != null && part !== '').join('.');

/** Share of the FK's compared values found in the key, as a whole percent. */
export const formatContainment = (containment: number | null): string =>
	containment == null ? NOT_MEASURED : `${Math.round(containment * 100)}%`;

/** The chosen hit's retriever distance, to two decimals. */
export const formatDistance = (distance: number | null): string =>
	distance == null ? NOT_MEASURED : distance.toFixed(2);

/** Whether joining the two columns returned a row. */
export const formatJoinVerified = (joinVerified: boolean | null): string =>
	joinVerified == null ? NOT_MEASURED : joinVerified ? 'Yes' : 'No';

/**
 * Rows for one table's semantic FKs, from that table's point of view.
 *
 * The server lists outgoing edges first; the order is kept. A self-reference is
 * outgoing, so it is listed once.
 */
export const semanticFkRows = (tableId: string, fks: TableSemanticFk[]): SemanticFkRow[] =>
	fks.map((fk) => {
		const direction: SemanticFkDirection =
			fk.source_table_id === tableId ? 'outgoing' : 'incoming';
		const source = qualified(
			fk.source_schema_name,
			fk.source_table_name,
			fk.source_column_name,
		);
		const target = qualified(
			fk.target_schema_name,
			fk.target_table_name,
			fk.target_column_name,
		);
		const method = fk.method ?? 'unknown';
		return {
			key: `${fk.source_column_id}|${fk.column_attribute_id}`,
			direction,
			here: direction === 'outgoing' ? source : target,
			there: direction === 'outgoing' ? target : source,
			method,
			methodHint: fk.method == null ? UNKNOWN_METHOD_HINT : (METHOD_HINTS[method] ?? method),
			dataBacked: fk.data_backed,
			containment: formatContainment(fk.containment),
			distance: formatDistance(fk.vector_distance),
			joinVerified: formatJoinVerified(fk.join_verified),
			rationale: fk.rationale?.trim() || null,
			usedInJoinPaths: fk.use_in_join_paths,
		};
	});
