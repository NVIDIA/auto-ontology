// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import { createContext, useContext, useEffect, useRef, useState, type ReactNode } from 'react';
import Link from 'next/link';
import { useQuery, useQueryClient } from '@tanstack/react-query';
import { tagPath } from '@/app/settings/tags/tags-path';
import { tagsApi } from '@/api/tags';
import { TagPicker } from '@/common/TagPicker';
import { addTagToVocabulary } from '@/lib/queries/tags';
import { isProtectedTag } from '@/lib/tags';

import { Button } from '@/common/Button';
import { Text } from '@/common/Text';
import { Icon, IconName } from '@/common/icons';
import { Label } from '@/common/Label';
import { OwnerLabel } from '@/common/OwnerLabel';
import { OwnersSelect } from '@/common/OwnersSelect';
import { PopoverMenu } from '@/common/PopoverMenu';
import { formatDate } from '@/common/date';
import { AUTO_GENERATED_LABEL } from '@/constants/tags';
import { Size, ButtonTheme } from '@/enums/button';
import { ownerChoices } from '@/lib/owners';
import { ownerQueries } from '@/lib/queries/owners';
import type {
	ComposerEntityTagsSection,
	ComposerOwnerOption,
	ComposerOwnerSection,
	ComposerTagChip,
} from '@/types/composer-section';
import type { Owner } from '@/types/owners';
import type { TagAuthor } from '@/types/tags';
import type { GlossaryActivity } from '@/types/terms';

export const SIDE_PANEL_WIDTH = '280px';

export type SidePanelActivity = {
	kind: 'activity';
	title: string;
	author: TagAuthor | null;
	date: string | null;
};

export type SidePanelBulk =
	| { kind: 'owner'; section: ComposerOwnerSection }
	| { kind: 'tags'; section: ComposerEntityTagsSection }
	| SidePanelActivity;

const byName = (a: ComposerTagChip, b: ComposerTagChip) =>
	a.name.toLowerCase().localeCompare(b.name.toLowerCase()) || a.id.localeCompare(b.id);

const ownerOption = (owner: Owner): ComposerOwnerOption => ({
	id: owner.id,
	name: owner.name,
	kind: owner.kind,
	color: owner.color,
});

/**
 * Owner and tags for a detail page, on the left or the right.
 * Pass `activity` for Last Modified. Created By is only for a row a person
 * can insert, such as a SQL attribute.
 */
export const entitySidePanel = ({
	owner,
	tags,
	activity,
	showCreatedBy = false,
}: {
	owner: ComposerOwnerSection;
	tags: ComposerEntityTagsSection;
	activity?: GlossaryActivity;
	showCreatedBy?: boolean;
}): { bulks: SidePanelBulk[]; width: string } => ({
	width: SIDE_PANEL_WIDTH,
	bulks: [
		{ kind: 'owner', section: owner },
		...(showCreatedBy
			? [
					{
						kind: 'activity' as const,
						title: 'Created By',
						author: activity?.created_by_user ?? null,
						date: activity?.created ?? null,
					},
				]
			: []),
		...(activity != null
			? [
					{
						kind: 'activity' as const,
						title: 'Last Modified',
						author: activity.modified_by_user ?? null,
						date: activity.modified ?? null,
					},
				]
			: []),
		{ kind: 'tags', section: tags },
	],
});

const useLiveOwnerOptions = (section: ComposerOwnerSection): ComposerOwnerOption[] => {
	const { data } = useQuery(ownerQueries.all());
	if (data == null) return section.options;
	const source =
		section.editable === false ? data : ownerChoices(data, section.permission, section.ownerId);
	return source.map(ownerOption);
};

/** "AO-IL Tags": the design's pill, in the action's green tint; a protected tag is semibold. */
const AO_TAG_PILL =
	'inline-flex h-6 max-w-full items-center rounded-lg border border-[#76b900] bg-[var(--color-action-selected)] px-2 text-sm text-[#76b900] dark:border-[#8ad21a] dark:text-[#8ad21a]';

/** Set by a page drawn in the design's catalog style, so its side cards match its main cards. */
export const CatalogPanelContext = createContext(false);

/**
 * How the tags editor tells the page that a tag is being made: `+1` when it starts and `-1` when it
 * ends, for the edit session it started in. The page holds Save until none is pending in the open
 * session, so a tag cannot finish after the save has read the staged selection.
 */
export const CatalogTagCreationContext = createContext<{
	track: (delta: number, session: number) => void;
	/** The open edit session, as a number that changes each time one starts or ends. */
	session: () => number;
	/** A save is running, so the tag selection must not change: the save has already read it. */
	saving: boolean;
}>({ track: () => {}, session: () => 0, saving: false });

const PanelBlock = ({
	title,
	editing = false,
	action,
	bodyClassName = 'p-4',
	children,
}: {
	title: string;
	editing?: boolean;
	/** Padding of the body on a catalog page. */
	bodyClassName?: string;
	/** A control at the right of the title row, on a catalog page. */
	action?: ReactNode;
	children: ReactNode;
}) => {
	const catalog = useContext(CatalogPanelContext);
	if (catalog) {
		return (
			<section className="min-w-0 overflow-hidden rounded-lg border border-[#e9eaea] bg-surface-default dark:border-[#2e2e33] dark:bg-[#18181b]">
				<div className="flex h-9 items-center justify-between gap-2 border-b border-[#e9eaea] px-3 py-0.5 dark:border-[#2e2e33]">
					<h2 className="text-sm font-semibold text-body">{title}</h2>
					{action}
				</div>
				<div className={`min-w-0 ${bodyClassName}`}>{children}</div>
			</section>
		);
	}
	return (
		<section className="min-w-0">
			<h2 className="mb-2 text-sm font-semibold text-heading">{title}</h2>
			<div
				className={`min-w-0 rounded-lg border bg-surface-default p-3.5 dark:bg-zinc-950 ${
					editing
						? 'border-[#76b900]/60 ring-1 ring-[#76b900]/10'
						: 'border-zinc-200/90 dark:border-zinc-700/90'
				}`}
			>
				{children}
			</div>
		</section>
	);
};

const CalendarIcon = () => (
	<svg
		viewBox="0 0 24 24"
		fill="none"
		stroke="currentColor"
		strokeWidth="1.5"
		aria-hidden="true"
		className="h-4 w-4 shrink-0 text-secondary"
	>
		<path
			strokeLinecap="round"
			strokeLinejoin="round"
			d="M6.75 3v2.25M17.25 3v2.25M3 18.75V7.5a2.25 2.25 0 0 1 2.25-2.25h13.5A2.25 2.25 0 0 1 21 7.5v11.25m-18 0A2.25 2.25 0 0 0 5.25 21h13.5A2.25 2.25 0 0 0 21 18.75m-18 0v-7.5A2.25 2.25 0 0 1 5.25 9h13.5A2.25 2.25 0 0 1 21 11.25v7.5"
		/>
	</svg>
);

const ActivityBody = ({ bulk }: { bulk: SidePanelActivity }) => {
	const name = bulk.author?.name || bulk.author?.email || '';
	const neverModified = bulk.title === 'Last Modified' && name === '' && bulk.date == null;
	if (neverModified) {
		return <p className="text-sm text-secondary">—</p>;
	}
	const label = name || AUTO_GENERATED_LABEL;
	return (
		<div className="space-y-3">
			<span className="flex min-w-0 items-center gap-2 text-sm text-body">
				<span
					aria-hidden="true"
					className={`flex h-6 w-6 shrink-0 items-center justify-center rounded-full text-xs font-semibold ${
						name === ''
							? 'bg-zinc-200 text-secondary dark:bg-zinc-700'
							: 'bg-action text-brand-foreground'
					}`}
				>
					{label.charAt(0).toUpperCase()}
				</span>
				<span className="truncate">{label}</span>
			</span>
			{bulk.date != null && (
				<span className="flex items-center gap-2 text-sm text-body">
					<CalendarIcon />
					{formatDate(bulk.date, 'MMM DD, YYYY')}
				</span>
			)}
		</div>
	);
};

const OwnerEditor = ({
	section,
	options,
	onChange,
}: {
	section: ComposerOwnerSection;
	options: ComposerOwnerOption[];
	onChange: (id: string, value: string) => void;
}) => {
	const [ownerId, setOwnerId] = useState(section.ownerId ?? '');
	return (
		<OwnersSelect
			owners={options}
			value={ownerId}
			onChange={(next) => {
				setOwnerId(next);
				onChange(section.id, next);
			}}
		/>
	);
};

const OwnerBulk = ({
	section,
	editing,
	onChange,
}: {
	section: ComposerOwnerSection;
	editing: boolean;
	onChange: (id: string, value: string) => void;
}) => {
	const options = useLiveOwnerOptions(section);
	const canEdit = editing && section.editable !== false;
	const owner = options.find((option) => option.id === section.ownerId);
	return (
		<PanelBlock title={section.title} editing={canEdit}>
			{canEdit ? (
				<OwnerEditor section={section} options={options} onChange={onChange} />
			) : (
				<OwnerLabel owner={owner} />
			)}
		</PanelBlock>
	);
};

const TagEditor = ({
	section,
	onChange,
}: {
	section: ComposerEntityTagsSection;
	onChange: (id: string, value: string[]) => void;
}) => {
	const [tags, setTags] = useState<ComposerTagChip[]>(() => [...section.tags].sort(byName));
	const assigned = new Set(tags.map((tag) => tag.id));
	const unassigned = section.options.filter((tag) => !assigned.has(tag.id));

	const apply = (next: ComposerTagChip[]) => {
		setTags(next);
		onChange(
			section.id,
			next.map((tag) => tag.id),
		);
	};

	return (
		<>
			<div className="mb-2 flex justify-end">
				<PopoverMenu
					items={unassigned.map((tag) => ({
						label: tag.name,
						onClick: () => apply([...tags, tag].sort(byName)),
					}))}
					header={
						unassigned.length === 0 ? (
							<p className="px-3 py-1.5 text-xs text-secondary">
								{section.options.length === 0
									? 'No tags exist yet'
									: 'Every tag is already applied'}
							</p>
						) : undefined
					}
					trigger={({ toggle }) => (
						<Button
							theme={ButtonTheme.Soft}
							size={Size.SMALL}
							type="button"
							onClick={toggle}
							iconPosition="left"
						>
							<Icon name={IconName.Plus} className="h-3.5 w-3.5" />
							Add Tag
						</Button>
					)}
				/>
			</div>
			{tags.length === 0 ? (
				<p className="text-sm text-secondary">No Tags Added</p>
			) : (
				<ul className="flex w-full min-w-0 flex-wrap gap-1.5">
					{tags.map((tag) => (
						<li key={tag.id} className="flex max-w-full min-w-0">
							<Label
								label={tag.name}
								onRemove={() => apply(tags.filter((item) => item.id !== tag.id))}
							/>
						</li>
					))}
				</ul>
			)}
		</>
	);
};

const TagList = ({ tags }: { tags: ComposerTagChip[] }) => {
	const catalog = useContext(CatalogPanelContext);
	if (tags.length === 0) {
		return <p className="text-sm text-secondary">No Tags Added</p>;
	}
	return (
		<ul className={`flex w-full min-w-0 flex-wrap ${catalog ? 'gap-2' : 'gap-1.5'}`}>
			{[...tags].sort(byName).map((tag) => (
				<li key={tag.id} className="flex max-w-full min-w-0">
					{catalog ? (
						// A tag opens its page in the tag settings; filled on hover, as the AO
						// outline buttons are.
						<Link
							href={tagPath(tag.id)}
							className={`${AO_TAG_PILL} transition-colors hover:bg-[#4f8a00] hover:text-white dark:hover:bg-[#8ad21a] dark:hover:text-[#18181b] ${isProtectedTag(tag) ? 'font-semibold' : ''}`}
						>
							<Text text={tag.name} />
						</Link>
					) : (
						<Label label={tag.name} />
					)}
				</li>
			))}
		</ul>
	);
};

/** The catalog page's tags card in edit mode: the picked tags in a text-edit field, the picker behind the plus. */
const CatalogTagsEditor = ({
	section,
	onChange,
}: {
	section: ComposerEntityTagsSection;
	onChange: (id: string, value: string[]) => void;
}) => {
	const queryClient = useQueryClient();
	const { track: trackCreation, session, saving } = useContext(CatalogTagCreationContext);
	// The field opens the picker too, by pressing the plus button the picker hangs from.
	const plusRef = useRef<HTMLButtonElement>(null);
	const fieldRef = useRef<HTMLDivElement>(null);
	const [tags, setTags] = useState<ComposerTagChip[]>(() => [...section.tags].sort(byName));
	// The latest selection, read after `create` has awaited the API: the picker stays usable
	// while a tag is being made, and what was picked in the meantime must survive it.
	const tagsRef = useRef(tags);
	// Whether this editor is still on screen: a tag can finish being made after Discard, and the
	// selection it would stage belongs to an edit that is over.
	const mountedRef = useRef(true);
	useEffect(() => {
		mountedRef.current = true;
		return () => {
			mountedRef.current = false;
		};
	}, []);
	// Tags made from the picker, which `section.options` was built before.
	const [created, setCreated] = useState<ComposerTagChip[]>([]);
	const options = [
		...section.options,
		...created.filter((tag) => !section.options.some((option) => option.id === tag.id)),
	].sort(byName);

	// A tag added goes to the end, so the card reads in the order they were picked.
	const apply = (next: ComposerTagChip[]) => {
		if (saving) return;
		tagsRef.current = next;
		setTags(next);
		onChange(
			section.id,
			next.map((tag) => tag.id),
		);
	};

	const createTag = async (name: string, started: number): Promise<{ error?: string }> => {
		const response = await tagsApi.create({ name });
		if (response.error) return { error: response.message ?? 'Failed to create the tag.' };
		const tag = response.data;
		if (tag == null) return { error: 'Failed to create the tag.' };
		const chip = { id: tag.id, name: tag.name, created: tag.created };
		// Into the shared vocabulary, so every other picker and the tag settings know of it.
		await addTagToVocabulary(queryClient, chip);
		// The tag exists either way; staging it is only for an edit still open.
		if (!mountedRef.current || session() !== started) return {};
		setCreated((current) => [...current, chip]);
		apply([...tagsRef.current, chip]);
		return {};
	};
	// Save is held back while this runs, so the selection it stages is one the save will read.
	const create = async (name: string): Promise<{ error?: string }> => {
		const started = session();
		trackCreation(1, started);
		try {
			return await createTag(name, started);
		} finally {
			trackCreation(-1, started);
		}
	};

	return (
		<PanelBlock
			title={section.title}
			editing
			bodyClassName="p-0"
			action={
				<TagPicker
					triggerRef={plusRef}
					ignorePress={(target) => fieldRef.current?.contains(target) ?? false}
					selected={tags}
					options={options}
					onAdd={(tag) => apply([...tags, tag])}
					onRemove={(tag) => apply(tags.filter((item) => item.id !== tag.id))}
					onCreate={create}
					disabled={saving}
				/>
			}
		>
			{/* "Background/Text Edit" with a dashed "Text/Text Edit" border, as in the design. */}
			<div
				ref={fieldRef}
				role="button"
				tabIndex={0}
				aria-label="Add tags"
				aria-disabled={saving || undefined}
				onClick={() => {
					if (!saving) plusRef.current?.click();
				}}
				onKeyDown={(event) => {
					if (!saving && (event.key === 'Enter' || event.key === ' ')) {
						event.preventDefault();
						plusRef.current?.click();
					}
				}}
				className="cursor-pointer rounded-b-[7px] border border-dashed border-[var(--color-text-edit)] bg-[var(--color-surface-text-edit)] p-5"
			>
				{tags.length === 0 ? (
					<p className="text-sm text-[#5a5e64] dark:text-[#b8b8c1]">Add Tags</p>
				) : (
					<ul className="flex w-full min-w-0 flex-wrap gap-2">
						{tags.map((tag) => (
							<li key={tag.id} className="flex max-w-full min-w-0">
								<span
									className={`${AO_TAG_PILL} ${isProtectedTag(tag) ? 'font-semibold' : ''}`}
								>
									<Text text={tag.name} />
								</span>
							</li>
						))}
					</ul>
				)}
			</div>
		</PanelBlock>
	);
};

const TagBulk = ({
	section,
	editing,
	onChange,
}: {
	section: ComposerEntityTagsSection;
	editing: boolean;
	onChange: (id: string, value: string[]) => void;
}) => {
	const canEdit = editing && section.editable !== false;
	const catalog = useContext(CatalogPanelContext);
	if (catalog && canEdit) return <CatalogTagsEditor section={section} onChange={onChange} />;
	return (
		<PanelBlock title={section.title} editing={canEdit} bodyClassName="p-5">
			{canEdit ? (
				<TagEditor section={section} onChange={onChange} />
			) : (
				<TagList tags={section.tags} />
			)}
		</PanelBlock>
	);
};

export const SidePanel = ({
	bulks,
	isEditing,
	onChange,
}: {
	bulks: SidePanelBulk[];
	isEditing: boolean;
	onChange: (id: string, value: string | string[]) => void;
}) => {
	const catalog = useContext(CatalogPanelContext);
	return (
		<div className={`flex w-full min-w-0 flex-col gap-5 ${catalog ? 'p-10' : 'px-4 py-5'}`}>
			{bulks.map((bulk) => {
				if (bulk.kind === 'owner') {
					return (
						<OwnerBulk
							key={bulk.section.id}
							section={bulk.section}
							editing={isEditing}
							onChange={onChange}
						/>
					);
				}
				if (bulk.kind === 'tags') {
					return (
						<TagBulk
							key={bulk.section.id}
							section={bulk.section}
							editing={isEditing}
							onChange={onChange}
						/>
					);
				}
				return (
					<PanelBlock key={bulk.title} title={bulk.title}>
						<ActivityBody bulk={bulk} />
					</PanelBlock>
				);
			})}
		</div>
	);
};
