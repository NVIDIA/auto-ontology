// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import {
	createContext,
	useCallback,
	useContext,
	useEffect,
	useMemo,
	useRef,
	useState,
	type ReactNode,
} from 'react';
import { useQuery, useQueryClient } from '@tanstack/react-query';
import Link from 'next/link';
import { datasources } from '@/api/datasources';
import { tagsApi } from '@/api/tags';
import { CertificationBadge } from '@/common/CertificationBadge';
import { NoResults } from '@/common/EmptyState';
import { Icon, IconName } from '@/common/icons';
import { OwnerLabel } from '@/common/OwnerLabel';
import { SkeletonCard } from '@/common/Skeleton';
import { TagPicker } from '@/common/TagPicker';
import { addTagToVocabulary, tagQueries } from '@/lib/queries/tags';
import { CertificationStatus } from '@/enums/certification';
import { ConnectorView } from '@/enums/connectorList';
import { catalogPathFromFocusId } from '@/lib/data/data-catalog-path';
import { useCatalogView } from '@/lib/data/use-catalog-view';
import { searchTables } from '@/lib/data/table-list';
import { findOwner, ownerChoices } from '@/lib/owners';
import { OwnersSelect } from '@/common/OwnersSelect';
import type {
	SchemaTablesProps,
	TableCardProps,
	TableEdit,
	TableEditCardProps,
	TableListProps,
} from '@/types/dataConnectors';
import type { Table } from '@/types/datasources';
import type { TagChip } from '@/types/tags';
import { OwnerPermission } from '@/types/owners';
import {
	CatalogToolbar,
	RangeFooter,
	StatBox,
	TABLE_CELL,
	TABLE_FRAME,
	TABLE_HEADER_CELL,
	LinkRow,
} from './CatalogListParts';

const certificationOf = (table: Table): CertificationStatus =>
	table.description_certified === true
		? CertificationStatus.Certified
		: CertificationStatus.Pending;

/** "AO-IL Tags": a tag as a pill, in the design system's action colours. */
const TagPill = ({ tag }: { tag: TagChip }) => (
	<span className="inline-flex h-6 max-w-full min-w-0 shrink items-center rounded-lg bg-[var(--color-action-selected)] px-2 text-sm text-[var(--color-action)]">
		<span className="truncate">{tag.name}</span>
	</span>
);

const tablePath = (databaseId: string, schemaId: string, table: Table): string =>
	catalogPathFromFocusId(`${databaseId}|${schemaId}|${table.id}`);

/**
 * "Tags in Cards": the tag icon, the "Tags" label, then one pill each. Read-only
 * it is left out when there are none; in edit mode `editor` (the pencil that
 * opens the tag picker) follows the pills and the row always shows.
 */
const TableTags = ({ tags, editor }: { tags: TagChip[]; editor?: ReactNode }) =>
	tags.length > 0 || editor != null ? (
		<div className="flex items-center gap-2">
			<div className="flex items-center gap-1">
				<Icon name={IconName.Tag} className="h-6 w-6 text-[#5a5e64] dark:text-[#b8b8c1]" />
				<span className="text-sm font-semibold text-[#5a5e64] dark:text-[#b8b8c1]">
					Tags
				</span>
			</div>
			<div className="flex items-start gap-1">
				{tags.map((tag) => (
					<TagPill key={tag.id} tag={tag} />
				))}
				{editor}
			</div>
		</div>
	) : null;

/**
 * How a tags editor tells the page that a tag is being made: `+1` when it starts and `-1` when it
 * ends. Save waits for none to be pending, so a tag cannot land on a draft a save is about to clear.
 */
const TagCreationContext = createContext<{
	track: (delta: number) => void;
	/** Which edit session is open, as a number that changes each time one starts or ends. */
	session: () => number;
	/** Puts a tag on a table's draft, whatever that draft holds by now. */
	addTag: (tableId: string, tag: TagChip) => void;
}>({ track: () => {}, session: () => 0, addTag: () => {} });

/** The pencil beside a table's tags: opens the tag picker, which edits the card's draft. */
const TableTagsEditor = ({
	tableId,
	tags,
	onChange,
	disabled,
}: {
	tableId: string;
	tags: TagChip[];
	onChange: (tags: TagChip[]) => void;
	disabled: boolean;
}) => {
	const queryClient = useQueryClient();
	const { track: trackCreation, session, addTag } = useContext(TagCreationContext);
	const { data: vocabulary = [] } = useQuery(tagQueries.vocabulary());
	// Read after `create` has awaited the API: the picker stays usable meanwhile.
	const latest = useRef(tags);
	useEffect(() => {
		latest.current = tags;
	}, [tags]);
	const apply = (next: TagChip[]) => {
		latest.current = next;
		onChange(next);
	};
	const createTag = async (name: string): Promise<{ error?: string }> => {
		// The edit session that started this: a tag can finish being made after Discard, when the
		// draft it would write belongs to a session that is over. The editor itself may be gone
		// by then (a search can hide its table), which does not end the session.
		const started = session();
		const response = await tagsApi.create({ name });
		if (response.error) return { error: response.message ?? 'Failed to create the tag.' };
		const tag = response.data;
		if (tag == null) return { error: 'Failed to create the tag.' };
		const chip = { id: tag.id, name: tag.name, created: tag.created };
		await addTagToVocabulary(queryClient, chip);
		// The tag exists either way; it is only put on the table in a session still open.
		if (session() !== started) return {};
		// Into the draft as it is now, not as this editor last saw it: tags picked while the tag was
		// being made, or by another editor of the same table, must survive.
		addTag(tableId, chip);
		return {};
	};
	// Save is held back while this runs, so the draft the tag lands on is not one a save clears.
	const create = async (name: string): Promise<{ error?: string }> => {
		trackCreation(1);
		try {
			return await createTag(name);
		} finally {
			trackCreation(-1);
		}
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

/** One table as a card: name, certification, tags and owner, then its columns and terms. */
const TableCard = ({ href, table, owners, blockNavigation = false }: TableCardProps) => (
	<Link
		href={href}
		onClick={blockNavigation ? (event) => event.preventDefault() : undefined}
		aria-disabled={blockNavigation || undefined}
		className="flex flex-col gap-2 rounded-lg border border-[#e9eaea] bg-white p-5 transition-shadow [&:hover]:shadow-menu focus-visible:shadow-menu focus-visible:outline-none dark:border-[#2e2e33] dark:bg-[#18181b]"
		data-testid={`table-card-${table.name}`}
	>
		<div className="flex items-center gap-5">
			<div className="flex min-w-0 flex-1 items-center gap-1">
				<Icon
					name={IconName.Table}
					className="h-6 w-6 shrink-0 text-[#171b20] dark:text-white"
				/>
				<span className="truncate text-xl leading-5 font-semibold text-[#171b20] dark:text-white">
					{table.name}
				</span>
				<CertificationBadge status={certificationOf(table)} iconOnly decorative />
				<span className="sr-only">
					{table.description_certified === true ? 'Certified' : 'Not certified'}
				</span>
			</div>
			<div className="flex shrink-0 items-center gap-3">
				<TableTags tags={table.tags ?? []} />
				<span className="text-sm text-[#2b3036] dark:text-[#f0f0f3]">
					<OwnerLabel owner={findOwner(owners, table.owner_id)} inheritColor />
				</span>
			</div>
		</div>
		{table.description ? (
			<p className="py-1 text-sm text-[#2b3036] dark:text-[#f0f0f3]">{table.description}</p>
		) : null}
		<div className="flex items-center gap-2">
			<StatBox icon={IconName.Column} label="Columns">
				{table.columns_count ?? 0}
			</StatBox>
			<StatBox icon={IconName.Terms} label="Terms">
				{table.terms_count ?? 0}
			</StatBox>
		</div>
	</Link>
);

/** One table in edit mode: the description and owner can change. */
const TableEditCard = ({ table, owners, draft, onChange, disabled }: TableEditCardProps) => {
	const ownerId = draft.owner_id !== undefined ? draft.owner_id : table.owner_id;
	const description = draft.description ?? table.description ?? '';
	const tags = draft.tags ?? table.tags ?? [];
	return (
		<div
			className="flex flex-col gap-2 rounded-lg border border-[#e9eaea] bg-white p-5 dark:border-[#2e2e33] dark:bg-[#18181b]"
			data-testid={`table-edit-card-${table.name}`}
		>
			<div className="flex items-center gap-5">
				<div className="flex min-w-0 flex-1 items-center gap-1">
					<Icon
						name={IconName.Table}
						className="h-6 w-6 shrink-0 text-[#171b20] dark:text-white"
					/>
					<span className="truncate text-xl leading-5 font-semibold text-[#171b20] dark:text-white">
						{table.name}
					</span>
					<CertificationBadge status={certificationOf(table)} iconOnly decorative />
				</div>
				<div className="flex shrink-0 items-center gap-3">
					<TableTags
						tags={tags}
						editor={
							<TableTagsEditor
								tableId={table.id}
								tags={tags}
								onChange={(next) => onChange({ tags: next })}
								disabled={disabled}
							/>
						}
					/>
					<div className="w-56 shrink-0">
						<OwnersSelect
							owners={ownerChoices(owners, OwnerPermission.catalog, table.owner_id)}
							value={ownerId ?? ''}
							onChange={(next) => onChange({ owner_id: next === '' ? null : next })}
							disabled={disabled}
						/>
					</div>
				</div>
			</div>
			{/* "Background/Text Edit" with a dashed "Text/Text Edit" border, as in the design. */}
			<div className="rounded-lg border border-dashed border-[var(--color-text-edit)] bg-[var(--color-surface-text-edit)] px-2 py-1">
				<textarea
					value={description}
					readOnly={disabled}
					onChange={(event) => onChange({ description: event.target.value })}
					rows={Math.max(1, description.split('\n').length)}
					placeholder="Add a description"
					aria-label={`Description of ${table.name}`}
					className="block w-full resize-none bg-transparent text-sm text-[#2b3036] outline-none placeholder:text-[#5a5e64] dark:text-[#f0f0f3] dark:placeholder:text-[#b8b8c1]"
				/>
			</div>
			<div className="flex items-center gap-2">
				<StatBox icon={IconName.Column} label="Columns">
					{table.columns_count ?? 0}
				</StatBox>
				<StatBox icon={IconName.Terms} label="Terms">
					{table.terms_count ?? 0}
				</StatBox>
			</div>
		</div>
	);
};

/** The list layout: one row per table. */
const TableList = ({ databaseId, schemaId, tables, owners, edit }: TableListProps) => (
	<div className={TABLE_FRAME}>
		<table className="w-full border-collapse text-sm">
			<thead>
				<tr>
					<th className={`${TABLE_HEADER_CELL} w-px text-center`}>Type</th>
					{/* Name takes what the other columns leave; every other column hugs its content. */}
					<th className={`${TABLE_HEADER_CELL} w-full`}>Name</th>
					<th className={`${TABLE_HEADER_CELL} w-px`}>Tags</th>
					<th className={`${TABLE_HEADER_CELL} w-px`}>Owner</th>
					<th className={`${TABLE_HEADER_CELL} w-px text-center`}>Certification</th>
					<th className={`${TABLE_HEADER_CELL} w-px text-center`}>Columns</th>
				</tr>
			</thead>
			<tbody>
				{tables.map((table) => (
					<LinkRow
						key={table.id}
						href={tablePath(databaseId, schemaId, table)}
						disabled={edit != null}
					>
						<td className={TABLE_CELL}>
							<Icon name={IconName.Table} className="mx-auto h-6 w-6" aria-hidden />
							<span className="sr-only">Table</span>
						</td>
						{/* The name is always shown in full. */}
						<td className={`${TABLE_CELL} whitespace-nowrap`}>
							{edit != null ? (
								<span>{table.name}</span>
							) : (
								<Link href={tablePath(databaseId, schemaId, table)}>
									{table.name}
								</Link>
							)}
						</td>
						<td className={`${TABLE_CELL} whitespace-nowrap`}>
							<div className="flex items-center gap-1">
								{(table.tags ?? []).map((tag) => (
									<TagPill key={tag.id} tag={tag} />
								))}
							</div>
						</td>
						<td className={`${TABLE_CELL} whitespace-nowrap`}>
							{edit?.canEdit(table) ? (
								<OwnersSelect
									owners={ownerChoices(
										owners,
										OwnerPermission.catalog,
										table.owner_id,
									)}
									value={
										(edit.drafts[table.id]?.owner_id !== undefined
											? edit.drafts[table.id]?.owner_id
											: table.owner_id) ?? ''
									}
									onChange={(next) =>
										edit.onChange(table, {
											owner_id: next === '' ? null : next,
										})
									}
									disabled={edit.disabled}
									variant="cell"
								/>
							) : (
								<OwnerLabel
									owner={findOwner(owners, table.owner_id)}
									inheritColor
								/>
							)}
						</td>
						<td className={TABLE_CELL}>
							<div className="flex items-center justify-center">
								<CertificationBadge
									status={certificationOf(table)}
									iconOnly
									decorative
								/>
								<span className="sr-only">
									{table.description_certified === true
										? 'Certified'
										: 'Not certified'}
								</span>
							</div>
						</td>
						<td className={`${TABLE_CELL} text-center`}>{table.columns_count ?? 0}</td>
					</LinkRow>
				))}
			</tbody>
		</table>
	</div>
);

/** A schema's page: its tables as cards or a list, with a toolbar. */
export const SchemaTables = ({
	database,
	schema,
	owners,
	onSaveTable,
	canEditTable,
}: SchemaTablesProps) => {
	const [query, setQuery] = useState('');
	const [view, setView] = useCatalogView();
	// The tree loads a schema's tables lazily; read them here when it has not. A
	// request is tracked by its settled outcome, so an error or an empty answer
	// ends the loading state and a retry can start another.
	const [fetched, setFetched] = useState<{
		id: string;
		tables: Table[] | null;
		error: boolean;
	} | null>(null);
	const [attempt, setAttempt] = useState(0);
	// Edit mode: the changes not yet saved, by table; the ones saved here, laid
	// over the tables as read; and the tags a table can be given.
	const [editing, setEditing] = useState(false);
	const [drafts, setDrafts] = useState<Record<string, TableEdit>>({});
	const [saved, setSaved] = useState<Record<string, TableEdit>>({});
	const [saving, setSaving] = useState(false);
	const [saveError, setSaveError] = useState<string | null>(null);
	// Tags being made by the editors on the page; Save waits for them.
	const [creatingTags, setCreatingTags] = useState(0);
	const trackCreation = useCallback((delta: number) => setCreatingTags((n) => n + delta), []);
	// Changes each time edit mode starts or ends, for work that outlives the session it began in.
	const editSession = useRef(0);
	useEffect(() => {
		editSession.current += 1;
	}, [editing]);
	// The tables as last rendered, for a draft update that runs after they have changed.
	const tablesRef = useRef<Table[]>([]);
	const addTag = useCallback((tableId: string, tag: TagChip) => {
		setDrafts((current) => {
			const held =
				current[tableId]?.tags ??
				tablesRef.current.find((t) => t.id === tableId)?.tags ??
				[];
			if (held.some((item) => item.id === tag.id)) return current;
			return { ...current, [tableId]: { ...current[tableId], tags: [...held, tag] } };
		});
	}, []);
	const tagCreation = useMemo(
		() => ({ track: trackCreation, session: () => editSession.current, addTag }),
		[trackCreation, addTag],
	);

	const needsFetch = schema.tables.length === 0 && (schema.tables_count ?? 0) > 0;
	useEffect(() => {
		if (!needsFetch) return;
		let cancelled = false;
		void datasources
			.getTablesForSchema(schema.id, { databaseName: database.name })
			.then((response) => {
				if (cancelled) return;
				setFetched(
					response.data
						? { id: schema.id, tables: response.data, error: false }
						: { id: schema.id, tables: null, error: true },
				);
			})
			.catch(() => {
				if (!cancelled) setFetched({ id: schema.id, tables: null, error: true });
			});
		return () => {
			cancelled = true;
		};
	}, [schema.id, database.name, needsFetch, attempt]);

	const settled = fetched?.id === schema.id ? fetched : null;
	// Tables from the tree already carry what was saved, partial tag results included, since a
	// save patches the tree; the saved overlay only stands in for tables read outside it.
	const tables = useMemo(
		() =>
			schema.tables.length > 0
				? schema.tables
				: (settled?.tables ?? []).map((table): Table => ({ ...table, ...saved[table.id] })),
		[schema.tables, settled, saved],
	);
	useEffect(() => {
		tablesRef.current = tables;
	}, [tables]);
	const loading = needsFetch && settled == null;
	const failed = needsFetch && settled?.error === true;
	const retry = () => {
		setFetched(null);
		setAttempt((n) => n + 1);
	};
	const visible = useMemo(() => searchTables(tables, query), [tables, query]);

	const canEdit = (table: Table): boolean => canEditTable?.(table) ?? false;
	const dirtyIds = Object.keys(drafts).filter((id) => Object.keys(drafts[id]).length > 0);
	const startEditing = () => {
		setEditing(true);
	};
	const discard = () => {
		setEditing(false);
		setDrafts({});
		setSaveError(null);
	};
	const save = async () => {
		if (onSaveTable == null) return;
		setSaving(true);
		setSaveError(null);
		const done: Record<string, TableEdit> = {};
		// What a failed save left on a table, for one the tree does not hold.
		const partial: Record<string, TableEdit> = {};
		let failure: string | null = null;
		for (const id of dirtyIds) {
			const table = tables.find((candidate) => candidate.id === id);
			if (table == null) continue;
			const result = await onSaveTable(table, drafts[id]);
			if (result.error) {
				failure = result.message ?? 'Failed to save changes';
				if (result.tags != null || result.applied != null) {
					partial[id] = {
						...result.applied,
						...(result.tags != null ? { tags: result.tags } : {}),
					};
				}
				break;
			}
			done[id] = drafts[id];
		}
		setSaving(false);
		// Whatever landed is shown; the rest stays as a draft to try again.
		setSaved((current) => {
			const next = { ...current };
			for (const id of Object.keys(done)) next[id] = { ...next[id], ...done[id] };
			for (const id of Object.keys(partial)) next[id] = { ...next[id], ...partial[id] };
			return next;
		});
		setDrafts((current) => {
			const next = { ...current };
			for (const id of Object.keys(done)) delete next[id];
			return next;
		});
		if (failure != null) {
			setSaveError(failure);
			return;
		}
		setEditing(false);
	};

	return (
		<TagCreationContext.Provider value={tagCreation}>
			<div className="flex min-h-full flex-col gap-5 bg-[#f5f7f9] px-10 pt-8 pb-10 dark:bg-[#121214]">
				<CatalogToolbar
					query={query}
					onQueryChange={setQuery}
					searchLabel={`Search tables in ${schema.schema_name}`}
					view={view}
					onViewChange={setView}
					onEdit={onSaveTable != null && tables.some(canEdit) ? startEditing : undefined}
					editing={
						editing
							? {
									onDiscard: discard,
									onSave: () => void save(),
									saving,
									canSave: dirtyIds.length > 0 && creatingTags === 0,
								}
							: undefined
					}
				/>
				{saveError != null ? (
					<p role="alert" className="text-sm text-[#d92b48] dark:text-[#f12c2c]">
						{saveError}
					</p>
				) : null}
				{loading ? (
					<div role="status" aria-label="Loading tables">
						<SkeletonCard rows={3} />
					</div>
				) : failed ? (
					<div
						role="alert"
						className="flex flex-1 flex-col items-center justify-center gap-3 text-sm text-[#2b3036] dark:text-[#f0f0f3]"
					>
						<p>Couldn&apos;t load tables.</p>
						<button
							type="button"
							onClick={retry}
							className="inline-flex h-9 items-center rounded-lg border border-[#76b900] px-4 text-[#76b900] transition-colors hover:border-transparent hover:bg-[#4f8a00] hover:text-white dark:border-[#8ad21a] dark:text-[#8ad21a] dark:hover:bg-[#8ad21a] dark:hover:text-[#18181b]"
						>
							Retry
						</button>
					</div>
				) : visible.length === 0 ? (
					<NoResults className="flex-1" />
				) : (
					<div className="flex flex-1 flex-col justify-between gap-5">
						{view === ConnectorView.List ? (
							<TableList
								databaseId={database.id}
								schemaId={schema.id}
								tables={visible}
								owners={owners}
								edit={
									editing
										? {
												drafts,
												canEdit,
												disabled: saving,
												onChange: (table, patch) =>
													setDrafts((current) => ({
														...current,
														[table.id]: {
															...current[table.id],
															...patch,
														},
													})),
											}
										: undefined
								}
							/>
						) : (
							<div className="flex flex-col gap-4">
								{visible.map((table) =>
									editing && canEdit(table) ? (
										<TableEditCard
											key={table.id}
											table={table}
											owners={owners}
											draft={drafts[table.id] ?? {}}
											disabled={saving}
											onChange={(patch) =>
												setDrafts((current) => ({
													...current,
													[table.id]: { ...current[table.id], ...patch },
												}))
											}
										/>
									) : (
										<TableCard
											key={table.id}
											href={tablePath(database.id, schema.id, table)}
											table={table}
											owners={owners}
											// Leaving the page would lose the edits that have not been saved.
											blockNavigation={editing && dirtyIds.length > 0}
										/>
									),
								)}
							</div>
						)}
						<RangeFooter count={visible.length} />
					</div>
				)}
			</div>
		</TagCreationContext.Provider>
	);
};
