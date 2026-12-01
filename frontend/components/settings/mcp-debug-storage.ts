// SPDX-License-Identifier: Apache-2.0
'use client';

import { useState, useSyncExternalStore } from 'react';
import { z } from 'zod';

// A durable reset marker also invalidates requests in tabs that have not yet
// received their storage event (including suspended tabs).
const resetKey = (scope: string) => 'ao:debug-clear:' + scope;
export function readClearVersion(scope: string) {
	try {
		return localStorage.getItem(resetKey(scope)) ?? '';
	} catch {
		return '';
	}
}
export function markCleared(scope: string) {
	localStorage.setItem(
		resetKey(scope),
		Array.from(crypto.getRandomValues(new Uint32Array(4))).join('-'),
	);
	window.dispatchEvent(new Event('ao:debug-cleared'));
}
function subscribeToClears(notify: () => void) {
	window.addEventListener('storage', notify);
	window.addEventListener('ao:debug-cleared', notify);
	return () => {
		window.removeEventListener('storage', notify);
		window.removeEventListener('ao:debug-cleared', notify);
	};
}
export const useClearVersion = (scope: string) =>
	useSyncExternalStore(
		subscribeToClears,
		() => readClearVersion(scope),
		() => '',
	);

function legacyEntry(key: string) {
	const saved = sessionStorage.getItem(key);
	if (saved === null) return null;
	const match = key.match(/^(ao:mcp-debug:v1:[^:]+):(?:selection|(?:outcome|fields):(.+))$/);
	if (
		match &&
		(readClearVersion(match[1]) || (match[2] && readClearVersion(match[1] + ':' + match[2])))
	)
		return null;
	return saved;
}

// Move all drafts from an open pre-upgrade tab, including unselected operations.
export function migrateDebugEntries(prefix: string) {
	for (const key of Object.keys(sessionStorage)) {
		if (!key.startsWith(prefix + ':')) continue;
		const previous = legacyEntry(key);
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
	markCleared(prefix);
}

// Mount after hydration. The caller scopes keys to the signed-in account.
export function useDebugEntry<T>(
	key: string,
	schema: z.ZodType<T>,
	initial: T,
	current?: () => boolean,
) {
	const [value, setValue] = useState<T>(() => {
		try {
			const raw = localStorage.getItem(key) ?? legacyEntry(key);
			if (raw === null) return initial;
			const stored = schema.safeParse(JSON.parse(raw));
			return stored.success ? stored.data : initial;
		} catch {
			return initial;
		}
	});
	const [saveFailed, setSaveFailed] = useState(false);
	const save = (next: T) => {
		if (current && !current()) return;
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
			return true;
		} catch {
			setSaveFailed(true);
			return false;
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
