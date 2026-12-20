// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import { Icon, IconName } from '@/common/icons';
import type { RecentSearch } from '@/types/search';

export type RecentSearchesProps = {
	searches: readonly RecentSearch[];
	/** Runs the chosen search again. */
	onSelect: (search: RecentSearch) => void;
	className?: string;
};

/**
 * "GSV2 - Recent" from the Global Search design: a muted "Recent searches..."
 * caption over one 28px row per search — the history clock, the term, and the
 * filters it ran with as a grey tag.
 */
export const RecentSearches = ({ searches, onSelect, className = '' }: RecentSearchesProps) => {
	if (searches.length === 0) return null;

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
							className="flex h-7 w-full cursor-pointer items-center gap-1 rounded text-left text-sm text-body transition-colors hover:text-action-text focus-visible:text-action-text focus-visible:outline-none"
						>
							<Icon
								name={IconName.History}
								className="h-6 w-6 shrink-0"
								aria-hidden
							/>
							<span className="truncate">{search.term}</span>
							{search.summary !== null && (
								<span className="shrink-0 rounded-lg bg-surface-header px-2 py-0.5 text-sm text-body">
									{search.summary}
								</span>
							)}
						</button>
					</li>
				))}
			</ul>
		</section>
	);
};
