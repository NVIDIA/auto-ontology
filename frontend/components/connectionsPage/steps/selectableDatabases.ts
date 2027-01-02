// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { ConnectionType } from '../../../enums/connection';
import type { SelectableDatabaseItem } from '../../../types/connection';

/**
 * Map SQL Server aliases (such as an API-created `sqlserver` record) onto the
 * canonical `ConnectionType.MSSQL` so the edit modal always finds its fields.
 */
export const normalizeConnectionType = (type: string): ConnectionType => {
	const cleaned = type.trim().toLowerCase();
	if (cleaned === 'mssql' || cleaned === 'sqlserver') {
		return ConnectionType.MSSQL;
	}
	return type as ConnectionType;
};

/**
 * Whether whitespace in a field value is significant and must not be trimmed
 * before validation or submission (SQL Server passwords keep leading/trailing spaces).
 */
export const preservesFieldWhitespace = (type: ConnectionType, key: string): boolean =>
	type === ConnectionType.MSSQL && key === 'password';

/**
 * Combine discovered entries with any saved or currently selected allowlist
 * entries that discovery did not return. Undiscovered entries are only appended
 * when `includeUnavailable` is true (SQL Server) so other connectors keep
 * existing picker behavior until cross-connector schema matching lands.
 */
export const buildSelectableDatabaseItems = (
	availableDatabases: string[],
	selectedDatabases: string[],
	savedDatabases: string[] = [],
	includeUnavailable = false,
): SelectableDatabaseItem[] => {
	const availableSet = new Set(availableDatabases);
	const seen = new Set<string>();
	const items: SelectableDatabaseItem[] = [];

	for (const name of availableDatabases) {
		if (!seen.has(name)) {
			seen.add(name);
			items.push({ name, available: true });
		}
	}

	if (includeUnavailable) {
		for (const name of [...selectedDatabases, ...savedDatabases]) {
			if (!availableSet.has(name) && !seen.has(name)) {
				seen.add(name);
				items.push({ name, available: false });
			}
		}
	}

	return items;
};

// Resolve both lists for display and toggling. Keep the stored spelling on
// untouched forms and preserve genuinely missing entries for removal.
export const resolvePickerNames = (names: string[], matches: Record<string, string[]>) => [
	...new Set(
		names.flatMap((name) =>
			Object.hasOwn(matches, name) && matches[name].length ? matches[name] : [name],
		),
	),
];
