// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Relative imports keep this module loadable by the plain vitest run, which
// has no `@/` alias.
import type { Owner } from '../../types/owners';
import type { Table } from '../../types/datasources';
import { toCsv } from './connector-list';

/** The tables whose name contains `query`, ignoring case; all when it is blank. */
export const searchTables = (tables: Table[], query: string): Table[] => {
	const needle = query.trim().toLowerCase();
	return needle === ''
		? tables
		: tables.filter((table) => table.name.toLowerCase().includes(needle));
};

/** The given tables as CSV text: name, tags, owner, certified, columns. */
export const tablesToCsv = (tables: Table[], owners: Owner[]): string =>
	toCsv(
		['Name', 'Tags', 'Owner', 'Certified', 'Columns'],
		tables.map((table) => [
			table.name,
			(table.tags ?? []).map((tag) => tag.name).join('; '),
			owners.find((owner) => owner.id === table.owner_id)?.name ?? 'Unassigned',
			table.description_certified === true ? 'Yes' : 'No',
			String(table.columns_count ?? 0),
		]),
	);
