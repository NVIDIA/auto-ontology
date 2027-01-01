// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import type { MouseEvent } from 'react';
import { Hint } from '@/common/Hint';
import { Icon, IconName } from '@/common/icons';
import { useStarredEnabled } from '@/contexts/StarredContext';
import { starItem, unstarItem, starredKey, useIsStarred } from '@/lib/starred';
import type { GlobalSearchItem } from '@/types/search';

/**
 * The star on a card: outlined until the object is starred, then filled.
 * It sits beside a card's own link, not inside it, so a click here never opens the card.
 */
export const StarToggle = ({
	item,
	className = '',
}: {
	item: GlobalSearchItem;
	className?: string;
}) => {
	const enabled = useStarredEnabled();
	const starred = useIsStarred(item);
	const label = starred ? 'Remove from Starred' : 'Add to Starred';

	const handleClick = (event: MouseEvent<HTMLButtonElement>) => {
		event.preventDefault();
		event.stopPropagation();
		if (starred) unstarItem(starredKey(item));
		else starItem(item);
	};

	if (!enabled) return null;

	return (
		<Hint text={label}>
			<button
				type="button"
				onClick={handleClick}
				aria-pressed={starred}
				aria-label={`${label}: ${item.name ?? item.id}`}
				className={`flex h-6 w-6 cursor-pointer items-center justify-center rounded transition-colors hover:bg-action-light-hover focus-visible:bg-action-light-hover focus-visible:outline-none ${
					starred ? 'text-warning' : 'text-body hover:text-action-text'
				} ${className}`}
			>
				<Icon
					name={starred ? IconName.StarFilled : IconName.Star}
					className="h-6 w-6"
					aria-hidden
				/>
			</button>
		</Hint>
	);
};
