// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import type { CertificationStatus } from '@/enums/certification';
import type { TermSortKey, TermsViewMode } from '@/enums/termsListing';
import type { CatalogToolbarProps } from '@/types/dataConnectors';
import type { SortDirection } from '@/types/sortMenu';
import type { TagChip } from '@/types/tags';
import type { Owner } from '@/types/owners';
import type { Term } from '@/types/terms';

/** The glossary's Filter By choices. A term must match one value of every non-empty group. */
export type TermFilters = {
	ownerIds: string[];
	certifications: CertificationStatus[];
	tagIds: string[];
};

/** One choice in a Filter By group. */
export type TermFilterOption = { value: string; label: string; owner?: Owner };

/** The choices offered in each Filter By group. */
export type TermFilterOptions = {
	owners: TermFilterOption[];
	certifications: TermFilterOption[];
	tags: TermFilterOption[];
};

/** The attribute totals shown on a card and in the table. */
export type TermAttributeCounts = {
	columnAttributes: Map<string, number>;
	sqlAttributes: Map<string, number>;
	related: Map<string, number>;
};

/** What edit mode has changed on one term and not yet saved. A field left out is unchanged. */
export type TermDraft = {
	description?: string;
	/** Null clears the owner. */
	owner_id?: string | null;
	tags?: TagChip[];
};

/** What the list needs in edit mode: the drafts, how to change one, and who may be edited. */
export type TermsEditing = {
	drafts: Record<string, TermDraft>;
	canEdit: (term: Term) => boolean;
	onChange: (term: Term, patch: TermDraft) => void;
	/** True while a save is pending, so a change cannot slip in behind it. */
	disabled: boolean;
};

/** The three counts a term card shows under its description. */
export type TermStatValues = {
	columnAttributes: number;
	sqlAttributes: number;
	relatedTerms: number;
};

/** The glossary toolbar: search, Filter By, sort, view switch and the edit buttons. */
export type TermsToolbarProps = {
	searchQuery: string;
	onSearchChange: (value: string) => void;
	filters: TermFilters;
	onFiltersChange: (filters: TermFilters) => void;
	filterOptions: TermFilterOptions;
	sortBy: TermSortKey;
	direction: SortDirection;
	onSortChange: (sortBy: TermSortKey, direction: SortDirection) => void;
	viewMode: TermsViewMode;
	onViewModeChange: (mode: TermsViewMode) => void;
	/** Shows the Edit button when given. */
	onEdit?: CatalogToolbarProps['onEdit'];
	/** Edit mode: Discard and Save replace Edit. */
	editing?: CatalogToolbarProps['editing'];
};
