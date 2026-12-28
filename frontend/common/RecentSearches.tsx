// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import { useQuery } from '@tanstack/react-query';
import { Icon, IconName } from '@/common/icons';
import { UNTAGGED_TAG_FILTER } from '@/constants/search';
import { tagQueries } from '@/lib/queries/tags';
import type { RecentSearch, RecentSearchesProps } from '@/types/search';

/**
 * "GSV2 - Recent" from the Global Search design: a muted "Recent searches..."
 * caption over one 28px row per search — the history clock, the term, and the
 * filters it ran with as a grey tag.
 */
// On a hovered row the chip loses its grey and takes the row's colour, as in the design.
const CHIP =
	'shrink-0 rounded-lg bg-surface-header px-2 py-0.5 text-sm text-body transition-colors group-hover:bg-transparent group-hover:text-action-text group-focus-visible:bg-transparent group-focus-visible:text-action-text';

export const RecentSearches = ({ searches, onSelect, className = '' }: RecentSearchesProps) => {
	// Tags are kept as ids, so their names are read from the vocabulary the rest of the app holds.
	const { data: vocabulary = [] } = useQuery(tagQueries.vocabulary());
	if (searches.length === 0) return null;

	// The "#ends-2023" chips: one per tag the search was narrowed to, in the order they were ticked.
	const tagLabels = (search: RecentSearch): string[] =>
		(search.filters?.tags ?? []).flatMap((id) => {
			if (id === UNTAGGED_TAG_FILTER) return ['Untagged'];
			const tag = vocabulary.find((candidate) => candidate.id === id);
			return tag === undefined ? [] : [`#${tag.name}`];
		});

	return (
		<section
			aria-label="Recent searches"
			className={`flex flex-col gap-2 bg-surface-default px-4 py-3 ${className}`}
		>
			<p className="text-xs text-secondary">Recent searches...</p>
			<ul className="flex flex-col gap-2">
				{searches.map((search) => (
					<li key={`${search.term}\u0000${JSON.stringify(search.filters)}`}>
						<button
							type="button"
							onClick={() => onSelect(search)}
							className="group flex h-7 w-full cursor-pointer items-center gap-1 rounded-lg px-0.5 text-left text-sm text-body transition-colors hover:bg-action-light-hover hover:text-action-text focus-visible:bg-action-light-hover focus-visible:text-action-text focus-visible:outline-none"
						>
							<Icon
								name={IconName.History}
								className="h-6 w-6 shrink-0"
								aria-hidden
							/>
							{search.term !== '' && <span className="truncate">{search.term}</span>}
							{tagLabels(search).map((label) => (
								<span key={label} className={CHIP}>
									{label}
								</span>
							))}
							{search.summary !== null && (
								<span className={CHIP}>{search.summary}</span>
							)}
							{/* Deselect All leaves a search with no term, no chips and no summary. */}
							{search.term === '' &&
								search.summary === null &&
								search.filters?.tags?.length === 0 && (
									<span className={CHIP}>No tags selected</span>
								)}
						</button>
					</li>
				))}
			</ul>
		</section>
	);
};
