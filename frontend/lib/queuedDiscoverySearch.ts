// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import type { RecentSearch } from '@/types/search';

// A `?q=` URL can carry a term but not a filter set, so a recent search that ran with filters is
// handed to Discovery through the module instead, under the token its URL carries. Each stays
// available for its own token, so Back to an earlier hand-over reopens that search. Like the
// page's own saved state it lives only as long as the document.
const QUEUE_LIMIT = 20;
const queued = new Map<string, RecentSearch>();

/**
 * Leave a search for the Discovery page to open with, and give the URL that opens it. The token
 * makes every hand-over a different URL, so the page starts over even if it is already showing.
 */
export const queueDiscoverySearch = (search: RecentSearch): string => {
	const token = String(Date.now());
	queued.set(token, search);
	// Oldest first: a Map keeps insertion order.
	if (queued.size > QUEUE_LIMIT) queued.delete(queued.keys().next().value as string);
	// The term rides in the URL too: once the entry has fallen out of the queue, Back still
	// reopens the search by its term instead of whatever Discovery last showed.
	const term = search.term.trim();
	return term === ''
		? `/discovery?n=${token}`
		: `/discovery?q=${encodeURIComponent(term)}&n=${token}`;
};

/** The search left under this token, or null when the URL did not come from a hand-over. */
export const queuedDiscoverySearch = (token: string): RecentSearch | null =>
	token === '' ? null : (queued.get(token) ?? null);

/** Forget every queued search: they belong to the account that chose them. */
export const clearQueuedDiscoverySearches = (): void => {
	queued.clear();
};
