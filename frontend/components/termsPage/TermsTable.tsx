// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import Link from 'next/link';

import { CertificationBadge } from '@/common/CertificationBadge';
import { OwnerLabel } from '@/common/OwnerLabel';
import { OwnersSelect } from '@/common/OwnersSelect';
import { TagOverflow } from '@/common/TagOverflow';
import {
	LinkRow,
	TABLE_CELL,
	TABLE_FRAME,
	TABLE_HEADER_CELL,
} from '@/components/dataPage/CatalogListParts';
import { findOwner, ownerChoices } from '@/lib/owners';
import { OwnerPermission, type Owner } from '@/types/owners';
import type { Term } from '@/types/terms';
import type { TermAttributeCounts, TermsEditing } from '@/types/termsListing';

type TermsTableProps = {
	terms: Term[];
	owners: Owner[];
	counts: TermAttributeCounts;
	/** Set in edit mode: rows stop opening the term, and the owner becomes a dropdown for terms the account may edit. */
	edit?: TermsEditing;
};

const termPath = (term: Term): string => `/terms?focus=${encodeURIComponent(term.id)}`;

/**
 * "Glossary Table View" (Terms): the Data tables' list, cell for cell — 32px headers with a
 * divider, 36px rows, a row that opens its term wherever it is clicked. Tags take what the other
 * columns leave and give way with "…". The design's Usage column is left out: the terms list does
 * not carry usage.
 */
export const TermsTable = ({ terms, owners, counts, edit }: TermsTableProps) => (
	<div className={TABLE_FRAME}>
		<table className="w-full border-collapse text-sm">
			<thead>
				<tr>
					<th className={TABLE_HEADER_CELL}>Term Name</th>
					<th className={`${TABLE_HEADER_CELL} w-px`}>Owner</th>
					<th className={`${TABLE_HEADER_CELL} w-px text-center`}>Certification</th>
					<th className={`${TABLE_HEADER_CELL} w-px text-center`}>Column Attributes</th>
					<th className={`${TABLE_HEADER_CELL} w-px text-center`}>SQL Attributes</th>
					<th className={`${TABLE_HEADER_CELL} w-px text-center`}>Related Terms</th>
					<th className={`${TABLE_HEADER_CELL} w-80`}>Tags</th>
				</tr>
			</thead>
			<tbody>
				{terms.map((term) => (
					<LinkRow key={term.id} href={termPath(term)} disabled={edit != null}>
						<td className={`${TABLE_CELL} max-w-0 truncate`}>
							{edit != null ? (
								<span>{term.name}</span>
							) : (
								<Link href={termPath(term)}>{term.name}</Link>
							)}
						</td>
						<td className={`${TABLE_CELL} whitespace-nowrap`}>
							{edit?.canEdit(term) ? (
								<OwnersSelect
									owners={ownerChoices(
										owners,
										OwnerPermission.catalog,
										term.owner_id,
									)}
									value={
										(edit.drafts[term.id]?.owner_id !== undefined
											? edit.drafts[term.id]?.owner_id
											: term.owner_id) ?? ''
									}
									onChange={(next) =>
										edit.onChange(term, { owner_id: next === '' ? null : next })
									}
									disabled={edit.disabled}
									variant="cell"
								/>
							) : (
								<OwnerLabel owner={findOwner(owners, term.owner_id)} inheritColor />
							)}
						</td>
						<td className={TABLE_CELL}>
							<div className="flex items-center justify-center">
								<CertificationBadge
									status={term.certification}
									iconOnly
									decorative
								/>
							</div>
						</td>
						<td className={`${TABLE_CELL} text-center`}>
							{counts.columnAttributes.get(term.id) ?? 0}
						</td>
						<td className={`${TABLE_CELL} text-center`}>
							{counts.sqlAttributes.get(term.id) ?? 0}
						</td>
						<td className={`${TABLE_CELL} text-center`}>
							{counts.related.get(term.id) ?? 0}
						</td>
						<td className={`${TABLE_CELL} max-w-0 whitespace-nowrap`}>
							<TagOverflow tags={(term.tags ?? []).map((tag) => tag.name)} />
						</td>
					</LinkRow>
				))}
			</tbody>
		</table>
	</div>
);
