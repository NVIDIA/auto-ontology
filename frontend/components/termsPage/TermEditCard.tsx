// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import { Textarea, TextInput } from '@/common/Input';
import { useEffect, useRef } from 'react';
import { useQuery, useQueryClient } from '@tanstack/react-query';

import { tagsApi } from '@/api/tags';
import { CertificationBadge } from '@/common/CertificationBadge';
import { Icon, IconName } from '@/common/icons';
import { OwnersSelect } from '@/common/OwnersSelect';
import { TagPicker } from '@/common/TagPicker';
import { TagsRow } from '@/components/dataPage/CatalogListParts';
import { ownerChoices } from '@/lib/owners';
import { addTagToVocabulary, tagQueries } from '@/lib/queries/tags';
import { OwnerPermission, type Owner } from '@/types/owners';
import type { TagChip } from '@/types/tags';
import type { Term } from '@/types/terms';
import type { TermStatValues } from '@/types/termsListing';

import { TermStats } from './TermStats';
import type { TermDraft } from '@/types/termsListing';

type TermEditCardProps = {
	term: Term;
	owners: Owner[];
	stats: TermStatValues;
	draft: TermDraft;
	onChange: (patch: TermDraft) => void;
	/** True while a save is pending, so a change cannot slip in behind it. */
	disabled: boolean;
};

/** The pencil beside a term's tags: opens the tag picker, which edits the card's draft. */
const TermTagsEditor = ({
	tags,
	onChange,
	disabled,
}: {
	tags: TagChip[];
	onChange: (tags: TagChip[]) => void;
	disabled: boolean;
}) => {
	const queryClient = useQueryClient();
	const { data: vocabulary = [] } = useQuery(tagQueries.vocabulary());
	// Read after `create` has awaited the API, so tags picked meanwhile survive.
	const latest = useRef(tags);
	useEffect(() => {
		latest.current = tags;
	}, [tags]);
	const apply = (next: TagChip[]) => {
		latest.current = next;
		onChange(next);
	};
	const create = async (name: string): Promise<{ error?: string }> => {
		const response = await tagsApi.create({ name });
		if (response.error) return { error: response.message ?? 'Failed to create the tag.' };
		const tag = response.data;
		if (tag == null) return { error: 'Failed to create the tag.' };
		const chip = { id: tag.id, name: tag.name, created: tag.created };
		await addTagToVocabulary(queryClient, chip);
		apply([...latest.current, chip]);
		return {};
	};
	return (
		<div className={disabled ? 'pointer-events-none opacity-60' : undefined}>
			<TagPicker
				disabled={disabled}
				trigger="edit"
				selected={tags}
				options={vocabulary}
				onAdd={(tag) => apply([...latest.current, tag])}
				onRemove={(tag) => apply(latest.current.filter((item) => item.id !== tag.id))}
				onCreate={create}
			/>
		</div>
	);
};

/**
 * "Glossary Card View" (Terms / Edit Mode): the same card with the description
 * as the design's dashed "Text Edit" field, the owner as a dropdown, and a
 * pencil beside the tags.
 */
export const TermEditCard = ({
	term,
	owners,
	stats,
	draft,
	onChange,
	disabled,
}: TermEditCardProps) => {
	const name = draft.name ?? term.name;
	const ownerId = draft.owner_id !== undefined ? draft.owner_id : term.owner_id;
	const description = draft.description ?? term.description ?? '';
	const tags = draft.tags ?? term.tags ?? [];
	return (
		<li
			className="rounded-lg border border-divider bg-surface-default p-5  "
			data-testid={`term-edit-card-${term.id}`}
		>
			<div className="flex flex-wrap items-center justify-between gap-x-5 gap-y-2">
				<div className="flex min-w-0 items-center gap-1">
					<Icon name={IconName.Terms} className="h-6 w-6 shrink-0 text-body" />
					{/* "Background/Text Edit" with a dashed "Text/Text Edit" border; the field inside draws no box of its own. */}
					<div className="flex min-h-9 min-w-0 items-center rounded-lg border border-dashed border-[var(--color-text-edit)] bg-[var(--color-surface-text-edit)] px-3 focus-within:ring-1 focus-within:ring-link">
						<TextInput
							value={name}
							readOnly={disabled}
							onChange={(event) => onChange({ name: event.target.value })}
							aria-label={`Name of ${term.name}`}
							className="min-w-0 flex-1"
							fieldClassName="h-auto! border-transparent! bg-transparent! px-0! py-0.5! text-xl! font-semibold text-heading focus:border-transparent! focus:ring-0!"
						/>
					</div>
					<CertificationBadge status={term.certification} iconOnly focusable={false} />
				</div>
				<div className="flex shrink-0 flex-wrap items-center justify-end gap-3">
					<TagsRow
						tags={tags}
						editor={
							<TermTagsEditor
								tags={tags}
								onChange={(next) => onChange({ tags: next })}
								disabled={disabled}
							/>
						}
					/>
					<div className="w-56 shrink-0">
						<OwnersSelect
							owners={ownerChoices(owners, OwnerPermission.catalog, term.owner_id)}
							value={ownerId ?? ''}
							onChange={(next) => onChange({ owner_id: next === '' ? null : next })}
							disabled={disabled}
						/>
					</div>
				</div>
			</div>

			{/* "Background/Text Edit" with a dashed "Text/Text Edit" border, as in the design; the field inside draws no box of its own. */}
			<div className="mt-1 flex min-h-[38px] items-center rounded-lg border border-dashed border-[var(--color-text-edit)] bg-[var(--color-surface-text-edit)] px-2 focus-within:ring-1 focus-within:ring-link">
				<Textarea
					fieldClassName="block resize-none overflow-hidden border-transparent! bg-transparent! px-0! py-px! leading-5 focus:border-transparent! focus:ring-0!"
					autoGrow
					value={description}
					readOnly={disabled}
					onChange={(event) => onChange({ description: event.target.value })}
					rows={Math.max(1, description.split('\n').length)}
					placeholder="Add a description"
					aria-label={`Description of ${term.name}`}
				/>
			</div>

			<TermStats values={stats} />
		</li>
	);
};
