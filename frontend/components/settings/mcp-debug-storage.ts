// SPDX-License-Identifier: Apache-2.0
'use client';

import { useState } from 'react';
import { z } from 'zod';

// Move all drafts from an open pre-upgrade tab, including unselected operations.
export function migrateDebugEntries(prefix: string) {
	for (const key of Object.keys(sessionStorage)) {
		if (!key.startsWith(prefix + ':')) continue;
		const previous = sessionStorage.getItem(key);
		if (previous !== null && localStorage.getItem(key) === null) {
			localStorage.setItem(key, previous);
		}
		sessionStorage.removeItem(key);
	}
}

export function clearAccountDebugEntries(prefix: string) {
	for (const storage of [localStorage, sessionStorage]) {
		for (const key of Object.keys(storage)) {
			if (key.startsWith(prefix + ':')) storage.removeItem(key);
		}
	}
}

// Mount after hydration. The caller scopes keys to the signed-in account.
export function useDebugEntry<T>(key: string, schema: z.ZodType<T>, initial: T) {
	const [value, setValue] = useState<T>(() => {
		try {
			const raw = localStorage.getItem(key) ?? sessionStorage.getItem(key);
			if (raw === null) return initial;
			const stored = schema.safeParse(JSON.parse(raw));
			return stored.success ? stored.data : initial;
		} catch {
			return initial;
		}
	});
	const [saveFailed, setSaveFailed] = useState(false);
	const save = (next: T) => {
		setValue(next);
		try {
			localStorage.setItem(key, JSON.stringify(next));
			setSaveFailed(false);
		} catch {
			setSaveFailed(true);
		}
	};
	const clear = () => {
		setValue(initial);
		try {
			sessionStorage.removeItem(key);
			localStorage.removeItem(key);
			setSaveFailed(false);
		} catch {
			setSaveFailed(true);
		}
	};
	return [value, save, saveFailed, clear] as const;
}

export const selectionSchema = z.object({
	tool: z.string(),
	operations: z.record(z.string(), z.string()),
});
export const fieldsSchema = z.record(z.string(), z.string());
export const outcomeSchema = z.object({
	result: z.object({ status: z.number(), body: z.string() }).optional(),
	error: z
		.object({
			message: z.enum([
				'Enter a value for {name}.',
				'Enter a valid path parameter.',
				'Enter a JSON request body.',
				'Enter a valid JSON request body.',
				'Unable to send the API request.',
			]),
			field: z.string().optional(),
			parameter: z.string().optional(),
		})
		.optional(),
});
