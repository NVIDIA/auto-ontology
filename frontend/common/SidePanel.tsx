// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import {
	DataExplorationMiniMap,
	ExplorationMiniMap,
	termExplorationHref,
} from '@/common/ExplorationMiniMap';
import { UserAvatar } from '@/common/UserAvatar';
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
import { Tag } from '@/common/Tag';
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
import { initials } from '@/lib/initials';

export const SIDE_PANEL_WIDTH = '280px';

export type SidePanelActivity = {
	kind: 'activity';
	title: string;
	author: TagAuthor | null;
	date: string | null;
};

/** The "View in Exploration" card: a Term with its related Terms, or a table or view. */
export type SidePanelExploration = { kind: 'exploration' } & (
	| { termId: string; termName: string; related: { id: string; name: string }[] }
	| { tableId: string; databaseId: string; tableName: string; tableType?: string | null }
);

type DistributiveOmit<T, K extends keyof T> = T extends unknown ? Omit<T, K> : never;

export type SidePanelBulk =
	| SidePanelExploration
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
	image: owner.image,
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
	exploration,
}: {
	owner: ComposerOwnerSection;
	tags: ComposerEntityTagsSection;
	activity?: GlossaryActivity;
	showCreatedBy?: boolean;
	/** The "View in Exploration" map, under the owner. */
	exploration?: DistributiveOmit<SidePanelExploration, 'kind'>;
}): { bulks: SidePanelBulk[]; width: string } => ({
	width: SIDE_PANEL_WIDTH,
	bulks: [
		{ kind: 'owner', section: owner },
		...(exploration != null ? [{ kind: 'exploration' as const, ...exploration }] : []),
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
	'inline-flex h-6 max-w-full items-center rounded-lg border bg-[var(--color-action-selected)] px-2 text-sm text-action-text';
/** A tag that opens something has the outline; one that does not has no line at all. */
const AO_TAG_PILL_LINK = `${AO_TAG_PILL} border-action`;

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
			<section
				data-panel-block
				className="min-w-0 overflow-hidden rounded-lg border border-divider bg-surface-default  "
			>
				<div className="flex h-9 items-center justify-between gap-2 border-b border-divider px-3 py-1">
					<h2 className="text-sm font-semibold text-secondary">{title}</h2>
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
				className={`min-w-0 rounded-lg border bg-surface-default p-3.5 ${
					editing ? 'border-action/60 ring-1 ring-action/10' : 'border-divider'
				}`}
			>
				{children}
			</div>
		</section>
	);
};

const ActivityBody = ({ bulk }: { bulk: SidePanelActivity }) => {
	const name = bulk.author?.name || bulk.author?.email || '';
	const neverModified = bulk.title === 'Last Modified' && name === '' && bulk.date == null;
	if (neverModified) {
		return <p className="text-sm text-secondary">—</p>;
	}
	const label = name || AUTO_GENERATED_LABEL;
	return (
		<div className="space-y-3">
			<span className="flex min-w-0 items-center gap-1 text-sm text-secondary">
				<UserAvatar size="md" image={bulk.author?.image} muted={name === ''}>
					{initials(label)}
				</UserAvatar>
				<span className="truncate">{label}</span>
			</span>
			{bulk.date != null && (
				<span className="flex items-center gap-1 text-sm text-secondary">
					<Icon
						name={IconName.Date}
						className="h-6 w-6 shrink-0 text-secondary"
						aria-hidden
					/>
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
							<Icon name={IconName.Plus} className="h-6 w-6" />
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
							<Tag
								label={tag.name}
								tagId={tag.id}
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
							className={`${AO_TAG_PILL_LINK} transition-colors hover:bg-action-button hover:text-on-button ${isProtectedTag(tag) ? 'font-semibold' : ''}`}
						>
							<Text text={tag.name} />
						</Link>
					) : (
						<Tag label={tag.name} tagId={tag.id} />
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
					side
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
					<p className="text-sm text-secondary">Add Tags</p>
				) : (
					<ul className="flex w-full min-w-0 flex-wrap gap-2">
						{tags.map((tag) => (
							<li key={tag.id} className="flex max-w-full min-w-0">
								{/* "AO-IL Tags" with the "Close X small" icon on the right: the whole pill takes the
									tag off, outlined like any clickable tag and filled on hover. It must not also
									open the picker. */}
								<button
									type="button"
									aria-label={`Remove ${tag.name}`}
									disabled={saving}
									onClick={(event) => {
										event.stopPropagation();
										apply(tags.filter((item) => item.id !== tag.id));
									}}
									onKeyDown={(event) => event.stopPropagation()}
									className={`${AO_TAG_PILL_LINK} cursor-pointer gap-0 pr-0 transition-colors hover:bg-action-button hover:text-on-button disabled:cursor-default ${isProtectedTag(tag) ? 'font-semibold' : ''}`}
								>
									<Text text={tag.name} />
									<Icon
										name={IconName.CloseXSmall}
										className="h-6 w-6 shrink-0"
									/>
								</button>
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
	children,
}: {
	bulks: SidePanelBulk[];
	isEditing: boolean;
	onChange: (id: string, value: string | string[]) => void;
	/** Extra cards drawn under the bulks. */
	children?: ReactNode;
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
				if (bulk.kind === 'exploration') {
					return 'termId' in bulk ? (
						<ExplorationMiniMap
							key="exploration"
							href={termExplorationHref(bulk.termId)}
							name={bulk.termName}
							related={bulk.related}
						/>
					) : (
						<DataExplorationMiniMap
							key="exploration"
							databaseId={bulk.databaseId}
							tableId={bulk.tableId}
							name={bulk.tableName}
							tableType={bulk.tableType}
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
					<PanelBlock key={bulk.title} title={bulk.title} bodyClassName="p-5">
						<ActivityBody bulk={bulk} />
					</PanelBlock>
				);
			})}
			{children}
		</div>
	);
};
