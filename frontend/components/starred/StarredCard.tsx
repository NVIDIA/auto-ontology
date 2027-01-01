// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import Link from 'next/link';
import { CertificationBadge } from '@/common/CertificationBadge';
import { certificationStatus, hrefForGlobalSearchItem } from '@/common/GlobalSearchResults';
import {
	SEARCH_TYPE_ICON,
	SEARCH_TYPE_LABEL,
	SEARCH_TYPE_TAG_CLASS,
	searchObjectTypeFromHit,
} from '@/common/globalSearchMeta';
import { HeaderIcon } from '@/common/HeaderIcon';
import { Hint } from '@/common/Hint';
import { Icon, IconName } from '@/common/icons';
import { SearchObjectType } from '@/enums/search';
import type { GlobalSearchItem } from '@/types/search';
import type { StarredItem } from '@/types/starred';

type StarredCardProps = {
	starred: StarredItem;
	/** Edit mode: the drag handle gives way to a remove button. */
	editing: boolean;
	/** Shows the drag handle: the list is whole, so a card can be moved within it. */
	reorderable: boolean;
	onNavigate: () => void;
	onRemove: () => void;
};

// A card's own links need the fields of a whole hit; a snapshot has none of the rest.
const asHit = (starred: StarredItem): GlobalSearchItem => ({
	description: null,
	modified: null,
	...starred.item,
});

/** The AO "Bookmark Card Types UI": type tag over icon and name, with the object's location under a line. */
export const StarredCard = ({
	starred,
	editing,
	reorderable,
	onNavigate,
	onRemove,
}: StarredCardProps) => {
	const hit = asHit(starred);
	const kind = searchObjectTypeFromHit(hit);
	const status = certificationStatus(hit);
	const name = hit.name ?? hit.id;
	const crumbs = hit.breadcrumbs;

	return (
		<div className="group relative min-w-0 overflow-hidden rounded-lg bg-surface-default ring-1 ring-inset ring-divider transition-shadow hover:shadow-menu">
			<Link
				href={hrefForGlobalSearchItem(hit)}
				onClick={onNavigate}
				className="flex min-w-0 flex-col focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-inset focus-visible:ring-action"
			>
				<div className="flex min-w-0 flex-col gap-2 p-3">
					<span
						className={`inline-flex h-6 w-fit max-w-[70%] items-center rounded-lg px-2 text-sm font-semibold ${SEARCH_TYPE_TAG_CLASS[kind]}`}
					>
						<span className="truncate">#{SEARCH_TYPE_LABEL[kind]}</span>
					</span>
					<div className="flex min-w-0 items-center gap-1">
						<Icon
							name={SEARCH_TYPE_ICON[kind]}
							className="h-6 w-6 shrink-0 text-secondary"
							aria-hidden
						/>
						<span className="min-w-0 truncate text-sm text-body">{name}</span>
						{status != null && (
							<CertificationBadge status={status} iconOnly focusable={false} />
						)}
					</div>
				</div>
				{crumbs.length > 0 && (
					<div
						className="flex min-w-0 items-center gap-0.5 border-t border-divider px-2 py-1.5"
						aria-label="Location"
					>
						{crumbs.map((crumb, index) => {
							const icon = SEARCH_TYPE_ICON[crumb.type as SearchObjectType];
							return (
								<span
									key={`${crumb.type}:${crumb.id ?? crumb.name}:${index}`}
									className="contents"
								>
									{index > 0 && <HeaderIcon name="arrows" />}
									<span className="flex min-w-0 items-center gap-1 py-1 pr-2 pl-1 text-sm text-body">
										{icon != null && (
											<Icon
												name={icon}
												className="h-6 w-6 shrink-0 text-secondary"
												aria-hidden
											/>
										)}
										<span className="truncate">{crumb.name}</span>
									</span>
								</span>
							);
						})}
					</div>
				)}
			</Link>
			<div className="absolute top-3 right-3 z-10 flex h-6 items-center gap-1">
				{reorderable ? (
					<span
						className="flex h-6 w-6 cursor-grab flex-col items-center justify-center gap-[3px]"
						aria-hidden
					>
						<span className="h-px w-3 bg-action" />
						<span className="h-px w-3 bg-action" />
						<span className="h-px w-3 bg-action" />
					</span>
				) : null}
				{editing ? (
					<Hint text="Remove from Starred">
						<button
							type="button"
							onClick={onRemove}
							aria-label={`Remove ${name} from Starred`}
							className="flex h-6 w-6 cursor-pointer items-center justify-center rounded text-body transition-colors hover:text-error focus-visible:text-error focus-visible:outline-none"
						>
							<Icon name={IconName.Trash} className="h-6 w-6" aria-hidden />
						</button>
					</Hint>
				) : null}
			</div>
		</div>
	);
};
