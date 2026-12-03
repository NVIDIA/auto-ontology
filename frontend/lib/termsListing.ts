// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import type { SortDirection } from '@/common/SortMenu';
import { findOwner } from '@/lib/owners';
import type { Owner } from '@/types/owners';
import type { Term } from '@/types/terms';
import type { TermFilters } from '@/types/termsListing';

export const EMPTY_TERM_FILTERS: TermFilters = {
	ownerIds: [],
	certifications: [],
	tagIds: [],
};

export const hasActiveFilters = (filters: TermFilters): boolean =>
	filters.ownerIds.length > 0 || filters.certifications.length > 0 || filters.tagIds.length > 0;

/** Orders already-loaded terms by their owner's name, an unassigned term last whichever way the list runs. */
export const sortByOwner = (terms: Term[], owners: Owner[], direction: SortDirection): Term[] => {
	const sign = direction === 'asc' ? 1 : -1;
	const nameOf = (term: Term) => findOwner(owners, term.owner_id)?.name ?? '';
	return [...terms].sort((a, b) => {
		const nameA = nameOf(a);
		const nameB = nameOf(b);
		if (nameA === '' || nameB === '') {
			if (nameA === nameB) return 0;
			return nameA === '' ? 1 : -1;
		}
		return sign * nameA.localeCompare(nameB, undefined, { sensitivity: 'base', numeric: true });
	});
};
