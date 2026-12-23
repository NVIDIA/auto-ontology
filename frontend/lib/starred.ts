// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import { useSyncExternalStore } from 'react';
import type { StarredItem } from '@/types/starred';
import type { GlobalSearchItem } from '@/types/search';

/**
 * Starred items, kept in this browser's localStorage.
 *
 * The backend has no starred/bookmark endpoint yet, so this is a stand-in with
 * the shape the UI needs: when one exists, replace the reads and writes in
 * this file and nothing that renders a star has to change.
 */
const STORAGE_KEY = 'ao.starred.v1';

const NONE: StarredItem[] = [];

/** What the last write did, for the toast that confirms it. */
export type StarredEvent = { kind: 'added' | 'removed'; nonce: number };

let items: StarredItem[] | null = null;
let lastEvent: StarredEvent | null = null;
const listeners = new Set<() => void>();

export const starredKey = (item: Pick<GlobalSearchItem, 'type' | 'id'>): string =>
	`${item.type}:${item.id}`;

const isStarredItem = (value: unknown): value is StarredItem =>
	typeof value === 'object' &&
	value !== null &&
	typeof (value as StarredItem).key === 'string' &&
	typeof (value as StarredItem).item === 'object' &&
	(value as StarredItem).item !== null;

const read = (): StarredItem[] => {
	if (items !== null) return items;
	try {
		const parsed: unknown = JSON.parse(window.localStorage.getItem(STORAGE_KEY) ?? '[]');
		items = Array.isArray(parsed) ? parsed.filter(isStarredItem) : [];
	} catch {
		// Unreadable or blocked storage: start empty rather than break the app.
		items = [];
	}
	return items;
};

const write = (next: StarredItem[]) => {
	items = next;
	try {
		window.localStorage.setItem(STORAGE_KEY, JSON.stringify(next));
	} catch {
		// Storage full or blocked: the list still works for this session.
	}
	listeners.forEach((listener) => listener());
};

const subscribe = (listener: () => void): (() => void) => {
	listeners.add(listener);
	// Another tab's change.
	const onStorage = (event: StorageEvent) => {
		if (event.key !== STORAGE_KEY) return;
		items = null;
		listener();
	};
	window.addEventListener('storage', onStorage);
	return () => {
		listeners.delete(listener);
		window.removeEventListener('storage', onStorage);
	};
};

const emitEvent = (kind: StarredEvent['kind']) => {
	lastEvent = { kind, nonce: (lastEvent?.nonce ?? 0) + 1 };
};

export const starItem = (hit: GlobalSearchItem) => {
	const key = starredKey(hit);
	if (read().some((entry) => entry.key === key)) return;
	const snapshot: StarredItem = {
		key,
		starredAt: Date.now(),
		item: {
			id: hit.id,
			name: hit.name,
			type: hit.type,
			table_type: hit.table_type,
			parent_id: hit.parent_id,
			breadcrumbs: hit.breadcrumbs,
			certified: hit.certified,
			certification_status: hit.certification_status,
		},
	};
	emitEvent('added');
	// Newest first, so a new star is the first card in the list.
	write([snapshot, ...read()]);
};

export const unstarItem = (key: string) => {
	if (!read().some((entry) => entry.key === key)) return;
	emitEvent('removed');
	write(read().filter((entry) => entry.key !== key));
};

/** Moves the card at `from` to the place `to` holds in the whole list. */
export const moveStarred = (fromKey: string, toKey: string) => {
	const list = read();
	const from = list.findIndex((entry) => entry.key === fromKey);
	const to = list.findIndex((entry) => entry.key === toKey);
	if (from < 0 || to < 0 || from === to) return;
	const next = [...list];
	const [moved] = next.splice(from, 1);
	if (moved === undefined) return;
	next.splice(to, 0, moved);
	write(next);
};

export const useStarredItems = (): StarredItem[] =>
	useSyncExternalStore(subscribe, read, () => NONE);

export const useIsStarred = (hit: Pick<GlobalSearchItem, 'type' | 'id'>): boolean => {
	const key = starredKey(hit);
	return useStarredItems().some((entry) => entry.key === key);
};

/** The latest star or unstar, which changes identity on every write so a toast can follow it. */
export const useStarredEvent = (): StarredEvent | null =>
	useSyncExternalStore(
		subscribe,
		() => lastEvent,
		() => null,
	);
