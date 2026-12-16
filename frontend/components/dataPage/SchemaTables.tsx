// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import { Table as DataTable } from '@/common/Table';
import type { TableColumn } from '@/types/table';
import { Textarea } from '@/common/Input';
import { Button } from '@/common/Button';
import { ButtonTheme } from '@/enums/button';
import {
	createContext,
	useCallback,
	useContext,
	useEffect,
	useMemo,
	useRef,
	useState,
} from 'react';
import { useQuery, useQueryClient } from '@tanstack/react-query';
import Link from 'next/link';
import { datasources } from '@/api/datasources';
import { tagsApi } from '@/api/tags';
import { CertificationBadge } from '@/common/CertificationBadge';
import { NoResults } from '@/common/EmptyState';
import { TagOverflow } from '@/common/TagOverflow';
import { Icon, IconName } from '@/common/icons';
import { OwnerLabel } from '@/common/OwnerLabel';
import { TagPicker } from '@/common/TagPicker';
import { addTagToVocabulary, tagQueries } from '@/lib/queries/tags';
import { CertificationStatus } from '@/enums/certification';
import { ConnectorView } from '@/enums/connectorList';
import { catalogPathFromFocusId } from '@/lib/data/data-catalog-path';
import { useCatalogView } from '@/lib/data/use-catalog-view';
import { searchTables } from '@/lib/data/table-list';
import type { SortMenuOption } from '@/types/sortMenu';
import { mergeSaved, partialTableEdit, shownTables } from '@/lib/data/table-save';
import { findOwner, ownerChoices } from '@/lib/owners';
import { OwnersSelect } from '@/common/OwnersSelect';
import type {
	SchemaTablesProps,
	TableCardProps,
	TableEdit,
	TableEditCardProps,
	TableListProps,
	TableTagsEditorProps,
	TagCreationContextValue,
} from '@/types/dataConnectors';
import type { Table } from '@/types/datasources';
import type { TagChip } from '@/types/tags';
import { OwnerPermission } from '@/types/owners';
import {
	CatalogCardsSkeleton,
	CatalogToolbar,
	useCatalogSort,
	RangeFooter,
	StatBox,
	CARD_SURFACE,
	TagsRow,
} from './CatalogListParts';

const certificationOf = (table: Table): CertificationStatus =>
	table.description_certified === true
		? CertificationStatus.Certified
		: CertificationStatus.Pending;

const tablePath = (databaseId: string, schemaId: string, table: Table): string =>
	catalogPathFromFocusId(`${databaseId}|${schemaId}|${table.id}`);

/**
 * How a tags editor tells the page that a tag is being made: `+1` when it starts and `-1` when it
 * ends. Save waits for none to be pending, so a tag cannot land on a draft a save is about to clear.
 */
const TagCreationContext = createContext<TagCreationContextValue>({
	track: () => {},
	session: () => 0,
	addTag: () => {},
});

/** The pencil beside a table's tags: opens the tag picker, which edits the card's draft. */
const TableTagsEditor = ({ tableId, tags, onChange, disabled }: TableTagsEditorProps) => {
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
		const started = session();
		trackCreation(1, started);
		try {
			return await createTag(name);
		} finally {
			trackCreation(-1, started);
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

const TABLE_SORT_OPTIONS: SortMenuOption<'name' | 'columns' | 'terms'>[] = [
	{ key: 'name', label: 'Name' },
	{ key: 'columns', label: 'Columns' },
	{ key: 'terms', label: 'Terms' },
];

/** One table as a card: name, certification, tags and owner, then its columns and terms. */
const TableCard = ({ href, table, owners, blockNavigation = false }: TableCardProps) => (
	<Link
		href={href}
		onClick={blockNavigation ? (event) => event.preventDefault() : undefined}
		aria-disabled={blockNavigation || undefined}
		className={`${CARD_SURFACE} flex flex-col gap-2 p-5`}
		data-testid={`table-card-${table.name}`}
	>
		<div className="flex flex-wrap items-center gap-x-5 gap-y-2">
			<div className="flex min-w-40 flex-1 items-center gap-1">
				<Icon name={IconName.Table} className="h-6 w-6 shrink-0 text-heading" />
				<span className="truncate text-xl leading-7 font-semibold text-heading">
					{table.name}
				</span>
				<CertificationBadge status={certificationOf(table)} iconOnly focusable={false} />
				<span className="sr-only">
					{table.description_certified === true ? 'Certified' : 'Not certified'}
				</span>
			</div>
			<div className="flex flex-wrap items-center gap-3">
				<TagsRow tags={table.tags ?? []} />
				<span className="text-sm text-body">
					<OwnerLabel owner={findOwner(owners, table.owner_id)} inheritColor />
				</span>
			</div>
		</div>
		{table.description ? (
			<p className="py-1 text-sm whitespace-pre-wrap wrap-anywhere text-body">
				{table.description}
			</p>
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
			className="flex flex-col gap-2 rounded-lg border border-divider bg-surface-default p-5  "
			data-testid={`table-edit-card-${table.name}`}
		>
			<div className="flex flex-wrap items-center gap-x-5 gap-y-2">
				<div className="flex min-w-40 flex-1 items-center gap-1">
					<Icon name={IconName.Table} className="h-6 w-6 shrink-0 text-heading" />
					<span className="truncate text-xl leading-7 font-semibold text-heading">
						{table.name}
					</span>
					<CertificationBadge status={certificationOf(table)} iconOnly decorative />
					<span className="sr-only">
						{table.description_certified === true ? 'Certified' : 'Not certified'}
					</span>
				</div>
				<div className="flex flex-wrap items-center gap-3">
					<TagsRow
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
			{/* "Background/Text Edit" with a dashed "Text/Text Edit" border, as in the design; the field inside draws no box of its own. */}
			<div className="flex min-h-[38px] items-center rounded-lg border border-dashed border-[var(--color-text-edit)] bg-[var(--color-surface-text-edit)] px-2">
				<Textarea
					fieldClassName="block resize-none overflow-hidden border-transparent! bg-transparent! px-0! py-px! leading-5 focus:border-transparent! focus:ring-0!"
					autoGrow
					value={description}
					readOnly={disabled}
					onChange={(event) => onChange({ description: event.target.value })}
					rows={Math.max(1, description.split('\n').length)}
					placeholder="Add a description"
					aria-label={`Description of ${table.name}`}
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
const TableList = ({ databaseId, schemaId, tables, owners, edit }: TableListProps) => {
	const columns: TableColumn<Table>[] = [
		{
			key: 'type',
			header: 'Type',
			width: 'w-px',
			cell: () => (
				<>
					<Icon name={IconName.Table} className="h-6 w-6" aria-hidden />
					<span className="sr-only">Table</span>
				</>
			),
		},
		{
			// The name is always shown in full.
			key: 'name',
			header: 'Name',
			width: 'w-px',
			nowrap: true,
			cell: (table) =>
				edit != null ? (
					<span>{table.name}</span>
				) : (
					<Link href={tablePath(databaseId, schemaId, table)}>{table.name}</Link>
				),
		},
		{
			// Tags take what the other columns leave, and give way with "…".
			key: 'tags',
			header: 'Tags',
			width: 'w-full',
			className: 'max-w-0 whitespace-nowrap',
			cell: (table) => <TagOverflow tags={(table.tags ?? []).map((tag) => tag.name)} />,
		},
		{
			key: 'owner',
			header: 'Owner',
			width: 'w-px',
			nowrap: true,
			cell: (table) =>
				edit?.canEdit(table) ? (
					<OwnersSelect
						owners={ownerChoices(owners, OwnerPermission.catalog, table.owner_id)}
						value={
							(edit.drafts[table.id]?.owner_id !== undefined
								? edit.drafts[table.id]?.owner_id
								: table.owner_id) ?? ''
						}
						onChange={(next) =>
							edit.onChange(table, { owner_id: next === '' ? null : next })
						}
						disabled={edit.disabled}
						variant="cell"
					/>
				) : (
					<OwnerLabel owner={findOwner(owners, table.owner_id)} inheritColor />
				),
		},
		{
			key: 'certification',
			header: 'Certification',
			width: 'w-px',
			cell: (table) => (
				<>
					<CertificationBadge status={certificationOf(table)} iconOnly decorative />
					<span className="sr-only">
						{table.description_certified === true ? 'Certified' : 'Not certified'}
					</span>
				</>
			),
		},
		{
			key: 'columns',
			header: 'Columns',
			width: 'w-px',
			cell: (table) => table.columns_count ?? 0,
		},
	];
	return (
		<DataTable
			layout="auto"
			columns={columns}
			rows={tables}
			rowKey={(table) => table.id}
			rowHref={(table) => (edit != null ? undefined : tablePath(databaseId, schemaId, table))}
		/>
	);
};

/** A schema's page: its tables as cards or a list, with a toolbar. */
/** The schema's own tags, under the toolbar: read-only until edit mode, then the picker opens. */
const SchemaTagsRow = ({
	tags,
	schemaId,
	editable,
	onChange,
	disabled,
}: {
	tags: TagChip[];
	schemaId: string;
	editable: boolean;
	onChange: (next: TagChip[]) => void;
	disabled: boolean;
}) => (
	<TagsRow
		tags={tags}
		editor={
			editable ? (
				<TableTagsEditor
					tableId={schemaId}
					tags={tags}
					onChange={onChange}
					disabled={disabled}
				/>
			) : undefined
		}
	/>
);

export const SchemaTables = ({
	database,
	schema,
	owners,
	onSaveTable,
	canEditTable,
	onSaveSchemaTags,
	canEditSchemaTags = false,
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
	// The schema's own tags as staged in edit mode, until Save writes them; null when untouched.
	const [schemaTagsDraft, setSchemaTagsDraft] = useState<TagChip[] | null>(null);
	const schemaTagsRef = useRef<TagChip[]>(schema.tags ?? []);
	useEffect(() => {
		schemaTagsRef.current = schema.tags ?? [];
	}, [schema.tags]);
	// Changes each time edit mode starts or ends, for work that outlives the session it began in.
	const [sessionState, setSessionState] = useState({ editing, id: 0 });
	if (sessionState.editing !== editing) setSessionState({ editing, id: sessionState.id + 1 });
	const editSession = useRef(sessionState.id);
	useEffect(() => {
		editSession.current = sessionState.id;
	}, [sessionState.id]);
	// Tags being made by the editors on the page, by the session that started them. Save waits
	// for the open session's: a request left over from a discarded one still updates the shared
	// tag list, but must not hold back Save in the session that follows.
	const [creatingBySession, setCreatingBySession] = useState<Record<number, number>>({});
	const creatingTags = creatingBySession[sessionState.id] ?? 0;
	const trackCreation = useCallback((delta: number, started: number) => {
		setCreatingBySession((held) => ({
			...held,
			[started]: Math.max(0, (held[started] ?? 0) + delta),
		}));
	}, []);
	// The tables as last rendered, for a draft update that runs after they have changed.
	const tablesRef = useRef<Table[]>([]);
	const schemaId = schema.id;
	const addTag = useCallback(
		(tableId: string, tag: TagChip) => {
			if (tableId === schemaId) {
				// The schema's own tags editor shares this context; its draft lives apart from the tables'.
				setSchemaTagsDraft((current) => {
					const held = current ?? schemaTagsRef.current;
					return held.some((item) => item.id === tag.id) ? current : [...held, tag];
				});
				return;
			}
			setDrafts((current) => {
				const held =
					current[tableId]?.tags ??
					tablesRef.current.find((t) => t.id === tableId)?.tags ??
					[];
				if (held.some((item) => item.id === tag.id)) return current;
				return { ...current, [tableId]: { ...current[tableId], tags: [...held, tag] } };
			});
		},
		[schemaId],
	);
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
		() => shownTables(schema.tables, settled?.tables ?? [], saved),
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
	const matching = useMemo(() => searchTables(tables, query), [tables, query]);
	const { sorted: visible, sortControl } = useCatalogSort(
		matching,
		TABLE_SORT_OPTIONS,
		{
			name: (table) => table.name,
			columns: (table) => table.columns_count,
			terms: (table) => table.terms_count,
		},
		'name',
	);

	const canEdit = (table: Table): boolean => canEditTable?.(table) ?? false;
	const dirtyIds = Object.keys(drafts).filter((id) => Object.keys(drafts[id]).length > 0);
	const startEditing = () => {
		setEditing(true);
	};
	const discard = () => {
		setEditing(false);
		setDrafts({});
		setSchemaTagsDraft(null);
		setSaveError(null);
	};
	const save = async () => {
		// Either save can stand alone: a page may edit the schema's tags without editing tables.
		if (onSaveTable == null && onSaveSchemaTags == null) return;
		setSaving(true);
		setSaveError(null);
		const done: Record<string, TableEdit> = {};
		// What a failed save left on a table, for one the tree does not hold.
		const partial: Record<string, TableEdit> = {};
		let failure: string | null = null;
		if (schemaTagsDraft != null && onSaveSchemaTags != null) {
			const result = await onSaveSchemaTags(schema, schemaTagsDraft);
			if (result.error) {
				failure = result.message ?? 'Failed to save changes';
			} else {
				setSchemaTagsDraft(null);
			}
		}
		for (const id of failure == null && onSaveTable != null ? dirtyIds : []) {
			const table = tables.find((candidate) => candidate.id === id);
			if (table == null || onSaveTable == null) continue;
			const result = await onSaveTable(table, drafts[id]);
			if (result.error) {
				failure = result.message ?? 'Failed to save changes';
				const left = partialTableEdit(result);
				if (left != null) partial[id] = left;
				break;
			}
			done[id] = drafts[id];
		}
		setSaving(false);
		// Whatever landed is shown; the rest stays as a draft to try again.
		setSaved((current) => mergeSaved(current, done, partial));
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
			<div className="flex min-h-full shrink-0 flex-col gap-5 bg-surface-system px-10 pt-8 pb-10">
				<CatalogToolbar
					title={{
						icon: IconName.Schema,
						label: schema.schema_name,
						back: { href: catalogPathFromFocusId(database.id), label: database.name },
					}}
					query={query}
					onQueryChange={setQuery}
					searchPlaceholder="Search Tables…"
					searchLabel={`Search tables in ${schema.schema_name}`}
					view={view}
					onViewChange={setView}
					sortControl={sortControl}
					onEdit={
						(onSaveTable != null && tables.some(canEdit)) ||
						(onSaveSchemaTags != null && canEditSchemaTags)
							? startEditing
							: undefined
					}
					editing={
						editing
							? {
									onDiscard: discard,
									onSave: () => void save(),
									saving,
									canSave:
										(dirtyIds.length > 0 || schemaTagsDraft != null) &&
										creatingTags === 0,
								}
							: undefined
					}
				/>
				{saveError != null ? (
					<p role="alert" className="text-sm text-error-text">
						{saveError}
					</p>
				) : null}
				{(editing && onSaveSchemaTags != null) || (schema.tags ?? []).length > 0 ? (
					<SchemaTagsRow
						tags={
							editing ? (schemaTagsDraft ?? schema.tags ?? []) : (schema.tags ?? [])
						}
						schemaId={schema.id}
						editable={editing && canEditSchemaTags && onSaveSchemaTags != null}
						onChange={setSchemaTagsDraft}
						disabled={saving}
					/>
				) : null}
				{loading ? (
					<div role="status" aria-label="Loading tables">
						<CatalogCardsSkeleton count={4} />
					</div>
				) : failed ? (
					<div
						role="alert"
						className="flex flex-1 flex-col items-center justify-center gap-3 text-sm text-body"
					>
						<p>Couldn&apos;t load tables.</p>
						<Button theme={ButtonTheme.Outline} onClick={retry}>
							Retry
						</Button>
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
											blockNavigation={
												editing &&
												(dirtyIds.length > 0 ||
													schemaTagsDraft != null ||
													creatingTags > 0 ||
													saving)
											}
										/>
									),
								)}
							</div>
						)}
						{view === ConnectorView.List ? (
							<RangeFooter count={visible.length} />
						) : null}
					</div>
				)}
			</div>
		</TagCreationContext.Provider>
	);
};
