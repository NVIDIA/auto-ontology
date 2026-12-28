// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import type { RecentSearch } from '@/types/search';

// A `?q=` URL can carry a term but not a filter set, so a recent search that ran with filters is
// handed to Discovery through the module instead. Like the page's own saved state it lives only
// as long as the document.
let queued: RecentSearch | null = null;

/**
 * Leave a search for the Discovery page to open with, and give the URL that opens it. The `n`
 * makes every hand-over a different URL, so the page starts over even if it is already showing.
 */
export const queueDiscoverySearch = (search: RecentSearch): string => {
	queued = search;
	return `/discovery?n=${Date.now()}`;
};

/** The queued search, left in place so a repeated render reads the same one. */
export const peekQueuedDiscoverySearch = (): RecentSearch | null => queued;

/** Forget the queued search once the page has opened with it. */
export const clearQueuedDiscoverySearch = (): void => {
	queued = null;
};
