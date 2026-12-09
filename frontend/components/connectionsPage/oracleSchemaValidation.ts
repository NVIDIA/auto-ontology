// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

const normalizeOracleSchemaName = (raw: string): string => {
	const trimmed = raw.trim();
	if (trimmed.length > 2 && trimmed.startsWith('"') && trimmed.endsWith('"')) {
		return trimmed.slice(1, -1);
	}
	return trimmed;
};

/**
 * Match Python's `str.casefold()` for Unicode case-folding pairs where
 * `toLowerCase()` alone diverges (e.g. `Σ` vs `ς`, `ß` vs `SS`).
 */
const caseFold = (value: string): string => value.toLowerCase().toUpperCase().toLowerCase();

/**
 * Return the first pair of Oracle schema names that differ only in case, or
 * `null` when the selection has no case collision.
 *
 * Mirrors `validate_oracle_schemas` in `auto_ontology/connectors/oracle.py`:
 * the catalog keys schemas case-insensitively, so selecting both `HR` and
 * `"hr"` would collapse onto one key during ingestion.
 */
export const findOracleSchemaCaseConflict = (
	schemas: readonly string[],
): [string, string] | null => {
	const unique = Array.from(
		new Set(schemas.map(normalizeOracleSchemaName).filter((name) => name.length > 0)),
	).sort();

	const byFolded = new Map<string, string>();
	for (const name of unique) {
		const key = caseFold(name);
		const existing = byFolded.get(key);
		if (existing != null && existing !== name) {
			return [existing, name];
		}
		byFolded.set(key, name);
	}
	return null;
};

export const oracleSchemaConflictMessage = (schemas: readonly string[]): string | null => {
	const conflict = findOracleSchemaCaseConflict(schemas);
	if (conflict == null) return null;
	const [first, second] = conflict;
	return `Oracle schemas "${first}" and "${second}" differ only in case, and the catalog cannot hold both. Select only one of them.`;
};
