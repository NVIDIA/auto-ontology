// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import type { DiscoveryFilters } from '@/types/discovery';

/**
 * What Discovery searches with until somebody narrows it.
 *
 * Match descriptions, aliases, and tag names by default, just like the
 * top bar's search. The panel can turn off tag names without disabling aliases.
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
	tagNames: true,
};
