// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Relative imports keep this module loadable by the plain vitest run, which
// has no `@/` alias.
import type { Owner } from '../../types/owners';
import type { Schema } from '../../types/datasources';
import { toCsv } from './connector-list';

/** The schemas whose name contains `query`, ignoring case; all when it is blank. */
export const searchSchemas = (schemas: Schema[], query: string): Schema[] => {
	const needle = query.trim().toLowerCase();
	return needle === ''
		? schemas
		: schemas.filter((schema) => schema.schema_name.toLowerCase().includes(needle));
};

/** The given schemas as CSV text: name, owner, tables. */
export const schemasToCsv = (schemas: Schema[], owners: Owner[]): string =>
	toCsv(
		['Name', 'Owner', 'Tables', 'Added'],
		schemas.map((schema) => [
			schema.schema_name,
			owners.find((owner) => owner.id === schema.owner_id)?.name ?? 'Unassigned',
			String(schema.tables_count ?? 0),
			schema.created ?? '',
		]),
	);
