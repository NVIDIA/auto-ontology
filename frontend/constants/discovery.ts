// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import type { DiscoveryFilters } from '@/types/discovery';

/**
 * What Discovery searches with until somebody narrows it.
 *
 * Description matching on, which is what `DEFAULT_SEARCH_FILTERS` in
 * `common/GlobalSearch.tsx` runs with rather than what the backend defaults to
 * — the same query has to find the same things whether it was typed here or in
 * the top bar's dialog. Synonym matching is on for both too, and the
 * panel's Synonyms Included box can turn it off.
 */
export const DEFAULT_DISCOVERY_FILTERS: DiscoveryFilters = {
	// Null rather than every option listed, which is also what makes this a
	// usable default for the tags: the vocabulary is read over the network, so
	// there is no list of them to spell out at module scope.
	objects: null,
	description: true,
	tags: null,
	data: null,
	owners: null,
	modified: null,
	documentation: null,
	dataTypes: null,
	columnsCount: null,
	certification: null,
	attributesCount: null,
	synonyms: true,
};
