// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import { useSyncExternalStore } from 'react';
import { GLOBAL_SEARCH_MIN_QUERY_LENGTH } from '@/constants/search';
import type { RecentSearch } from '@/types/search';

/** The design's list shows eight rows; older searches fall off the end. */
export const RECENT_SEARCHES_LIMIT = 8;

const STORAGE_KEY = 'auto_ontology.recentSearches';

const EMPTY: readonly RecentSearch[] = [];

// `useSyncExternalStore` needs a stable snapshot between changes, so the parsed
// list is cached against the raw string it came from.
let cachedRaw: string | null = null;
let cachedList: readonly RecentSearch[] = EMPTY;
const listeners = new Set<() => void>();

const isRecentSearch = (value: unknown): value is RecentSearch =>
	typeof value === 'object' &&
	value !== null &&
	typeof (value as RecentSearch).term === 'string' &&
	((value as RecentSearch).summary === null ||
		typeof (value as RecentSearch).summary === 'string');

const readRaw = (): string | null => {
	try {
		return window.localStorage.getItem(STORAGE_KEY);
	} catch {
		return null;
	}
};

const snapshot = (): readonly RecentSearch[] => {
	const raw = readRaw();
	if (raw === cachedRaw) return cachedList;
	cachedRaw = raw;
	try {
		const parsed: unknown = raw === null ? [] : JSON.parse(raw);
		cachedList = Array.isArray(parsed)
			? parsed.filter(isRecentSearch).slice(0, RECENT_SEARCHES_LIMIT)
			: EMPTY;
	} catch {
		cachedList = EMPTY;
	}
	return cachedList;
};

const notify = () => listeners.forEach((listener) => listener());

const subscribe = (listener: () => void) => {
	listeners.add(listener);
	// Another tab's searches arrive as a storage event.
	const handleStorage = (event: StorageEvent) => {
		if (event.key === STORAGE_KEY) listener();
	};
	window.addEventListener('storage', handleStorage);
	return () => {
		listeners.delete(listener);
		window.removeEventListener('storage', handleStorage);
	};
};

const sameSearch = (a: RecentSearch, b: RecentSearch) =>
	a.term === b.term && JSON.stringify(a.filters) === JSON.stringify(b.filters);

/**
 * Remember a search, newest first. Running the same search again moves it to
 * the top instead of listing it twice. A term too short to search is not kept unless filters carry it.
 */
export const addRecentSearch = (search: RecentSearch): void => {
	const term = search.term.trim();
	// A search by filters alone has no term, which Discovery runs all the same.
	if (term.length < GLOBAL_SEARCH_MIN_QUERY_LENGTH && search.filters === null) return;
	const entry = { ...search, term };
	const next = [entry, ...snapshot().filter((existing) => !sameSearch(existing, entry))].slice(
		0,
		RECENT_SEARCHES_LIMIT,
	);
	try {
		window.localStorage.setItem(STORAGE_KEY, JSON.stringify(next));
	} catch {
		// Storage full or blocked: the list is a convenience, so searching goes on without it.
		return;
	}
	notify();
};

/** The searches this browser has run, newest first. Empty on the server. */
export const useRecentSearches = (): readonly RecentSearch[] =>
	useSyncExternalStore(subscribe, snapshot, () => EMPTY);
