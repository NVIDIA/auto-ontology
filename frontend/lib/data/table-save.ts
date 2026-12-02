// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Relative imports keep this module loadable by the plain vitest run, which
// has no `@/` alias.
import type { Table } from '../../types/datasources';
import type { TableEdit } from '../../types/dataConnectors';
import type { TagChip } from '../../types/tags';

/** What a table save reports back: the error, and what it did write before failing. */
export type TableSaveResult = {
	error?: boolean;
	message?: string;
	tags?: TagChip[];
	applied?: Omit<TableEdit, 'tags'>;
};

/**
 * What a failed save left on its table: the fields that were written before it failed, and the
 * tags as far as they got. Null when it reported neither, so there is nothing to show.
 */
export const partialTableEdit = (result: TableSaveResult): TableEdit | null =>
	result.tags == null && result.applied == null
		? null
		: { ...result.applied, ...(result.tags != null ? { tags: result.tags } : {}) };

/**
 * The tables a schema page shows.
 *
 * Tables from the tree already carry what was saved, partial tag results included, since a save
 * patches the tree, so they are used as they are. Tables read outside it have no such patch, and
 * the `saved` overlay stands in for it.
 */
export const shownTables = (
	treeTables: Table[],
	fetchedTables: Table[],
	saved: Record<string, TableEdit>,
): Table[] =>
	treeTables.length > 0
		? treeTables
		: fetchedTables.map((table): Table => ({ ...table, ...saved[table.id] }));

/** Lays one save's outcome over the overlay: fully saved edits, then what a failed one left. */
export const mergeSaved = (
	saved: Record<string, TableEdit>,
	done: Record<string, TableEdit>,
	partial: Record<string, TableEdit>,
): Record<string, TableEdit> => {
	const next = { ...saved };
	for (const id of Object.keys(done)) next[id] = { ...next[id], ...done[id] };
	for (const id of Object.keys(partial)) next[id] = { ...next[id], ...partial[id] };
	return next;
};
