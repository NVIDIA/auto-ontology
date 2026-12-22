// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

export type SelectableDatabaseItem = {
	name: string;
	available: boolean;
};

/**
 * Combine discovered entries with any saved or currently selected allowlist
 * entries that discovery did not return. Undiscovered entries stay visible and
 * removable rather than being hidden or silently dropped.
 */
export const buildSelectableDatabaseItems = (
	availableDatabases: string[],
	selectedDatabases: string[],
	savedDatabases: string[] = [],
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

	for (const name of [...selectedDatabases, ...savedDatabases]) {
		if (!availableSet.has(name) && !seen.has(name)) {
			seen.add(name);
			items.push({ name, available: false });
		}
	}

	return items;
};
