// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import Link from 'next/link';

import { CertificationBadge } from '@/common/CertificationBadge';
import { OwnerLabel } from '@/common/OwnerLabel';
import { TextInput } from '@/common/Input';
import { OwnersSelect } from '@/common/OwnersSelect';
import { TagOverflow } from '@/common/TagOverflow';
import { Table } from '@/common/Table';
import { findOwner, ownerChoices } from '@/lib/owners';
import { OwnerPermission, type Owner } from '@/types/owners';
import type { TableColumn } from '@/types/table';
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
 * "Glossary Table View" (Terms): a row opens its term wherever it is clicked. Tags take what the
 * other columns leave and give way with "…". The design's Usage column is left out: the terms
 * list does not carry usage.
 */
export const TermsTable = ({ terms, owners, counts, edit }: TermsTableProps) => {
	const columns: TableColumn<Term>[] = [
		{
			key: 'name',
			header: 'Term Name',
			truncate: true,
			cell: (term) =>
				edit != null ? (
					edit.canEdit(term) ? (
						<div className="flex min-h-7 items-center rounded-lg border border-dashed border-[var(--color-text-edit)] bg-[var(--color-surface-text-edit)] px-2 focus-within:ring-1 focus-within:ring-link">
							<TextInput
								value={edit.drafts[term.id]?.name ?? term.name}
								readOnly={edit.disabled}
								onChange={(event) =>
									edit.onChange(term, { name: event.target.value })
								}
								aria-label={`Name of ${term.name}`}
								className="min-w-0 flex-1"
								fieldClassName="h-auto! border-transparent! bg-transparent! px-0! py-0.5! focus:border-transparent! focus:ring-0!"
							/>
						</div>
					) : (
						<span>{term.name}</span>
					)
				) : (
					<Link href={termPath(term)}>{term.name}</Link>
				),
			title: (term) => term.name,
		},
		{
			key: 'owner',
			header: 'Owner',
			width: 'w-px',
			nowrap: true,
			cell: (term) =>
				edit?.canEdit(term) ? (
					<OwnersSelect
						owners={ownerChoices(owners, OwnerPermission.catalog, term.owner_id)}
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
				),
		},
		{
			key: 'certification',
			header: 'Certification',
			width: 'w-px',
			cell: (term) => <CertificationBadge status={term.certification} iconOnly decorative />,
		},
		{
			key: 'columnAttributes',
			header: 'Column Attributes',
			width: 'w-px',
			cell: (term) => counts.columnAttributes.get(term.id) ?? 0,
		},
		{
			key: 'sqlAttributes',
			header: 'SQL Attributes',
			width: 'w-px',
			cell: (term) => counts.sqlAttributes.get(term.id) ?? 0,
		},
		{
			key: 'related',
			header: 'Related Terms',
			width: 'w-px',
			cell: (term) => counts.related.get(term.id) ?? 0,
		},
		{
			key: 'tags',
			header: 'Tags',
			width: 'w-80',
			className: 'max-w-0 whitespace-nowrap',
			cell: (term) => <TagOverflow tags={(term.tags ?? []).map((tag) => tag.name)} />,
		},
	];
	return (
		<Table
			layout="auto"
			columns={columns}
			rows={terms}
			rowKey={(term) => term.id}
			rowHref={(term) => (edit != null ? undefined : termPath(term))}
		/>
	);
};
