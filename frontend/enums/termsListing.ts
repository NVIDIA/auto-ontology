// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/** How the glossary lists its terms. */
export enum TermsViewMode {
	Card = 'card',
	Table = 'table',
}

/** What the glossary's Sort By menu can order the terms by. */
export enum TermSortKey {
	Name = 'name',
	Owner = 'owner',
	Certification = 'certification',
	ColumnAttributes = 'column_attributes',
	SqlAttributes = 'sql_attributes',
	RelatedTerms = 'related_terms',
}
