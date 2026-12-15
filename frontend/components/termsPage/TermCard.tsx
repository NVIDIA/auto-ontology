// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import { CertificationBadge } from '@/common/CertificationBadge';
import { CARD_SURFACE, TagsRow } from '@/components/dataPage/CatalogListParts';
import { Icon, IconName } from '@/common/icons';
import { OwnerLabel } from '@/common/OwnerLabel';
import { findOwner } from '@/lib/owners';
import type { Owner } from '@/types/owners';
import type { Term } from '@/types/terms';
import type { TermStatValues } from '@/types/termsListing';

import { TermStats } from './TermStats';

type TermCardProps = {
	term: Term;
	owners: Owner[];
	stats: TermStatValues;
	onClick: (term: Term) => void;
};

/**
 * "Glossary Card View" (Terms / Normal): a white 8px card with a Grey 200
 * stroke, the term's title row, its description, then the Zones and
 * Attributes stat boxes, the same ones the Data cards use.
 */
export const TermCard = ({ term, owners, stats, onClick }: TermCardProps) => {
	return (
		<li
			role="button"
			tabIndex={0}
			onClick={() => onClick(term)}
			onKeyDown={(e) => (e.key === 'Enter' || e.key === ' ') && onClick(term)}
			className={`${CARD_SURFACE} cursor-pointer p-5`}
		>
			<div className="flex flex-wrap items-center justify-between gap-x-5 gap-y-2">
				<div className="flex min-w-0 items-center gap-1">
					<Icon name={IconName.Terms} className="h-6 w-6 shrink-0 text-body" />
					<h2
						className="min-w-0 truncate text-xl leading-7 font-semibold text-body"
						title={term.name}
					>
						{term.name}
					</h2>
					<CertificationBadge status={term.certification} iconOnly focusable={false} />
				</div>
				<div className="flex shrink-0 flex-wrap items-center justify-end gap-3">
					<TagsRow tags={term.tags ?? []} />
					<OwnerLabel owner={findOwner(owners, term.owner_id)} />
				</div>
			</div>

			<div className="py-1">
				{term.description != null && term.description.trim() !== '' ? (
					<p className="text-sm whitespace-pre-wrap wrap-anywhere text-body">
						{term.description}
					</p>
				) : (
					<p className="text-sm italic text-secondary">No Description Available</p>
				)}
			</div>

			<TermStats values={stats} />
		</li>
	);
};
