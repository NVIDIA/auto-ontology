// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import { Table } from '@/common/Table';
import type { TableColumn } from '@/types/table';
import { Textarea } from '@/common/Input';
import { Button } from '@/common/Button';
import { ButtonTheme } from '@/enums/button';
import { useEffect, useMemo, useRef, useState } from 'react';
import Link from 'next/link';
import { datasources } from '@/api/datasources';
import { NoResults } from '@/common/EmptyState';
import { Icon, IconName } from '@/common/icons';
import { OwnerLabel } from '@/common/OwnerLabel';
import { formatDate } from '@/common/date';
import { ConnectorView } from '@/enums/connectorList';
import { useQuery, useQueryClient } from '@tanstack/react-query';
import { tagsApi } from '@/api/tags';
import { TagOverflow } from '@/common/TagOverflow';
import { TagPicker } from '@/common/TagPicker';
import { addTagToVocabulary, tagQueries } from '@/lib/queries/tags';
import { catalogPathFromFocusId } from '@/lib/data/data-catalog-path';
import { useCatalogView } from '@/lib/data/use-catalog-view';
import { searchSchemas } from '@/lib/data/schema-list';
import type { SortMenuOption } from '@/types/sortMenu';
import { findOwner, ownerChoices } from '@/lib/owners';
import { OwnersSelect } from '@/common/OwnersSelect';
import type {
	DatabaseSchemasProps,
	SchemaCardProps,
	SchemaEdit,
	SchemaEditCardProps,
	SchemaListProps,
} from '@/types/dataConnectors';
import { OwnerPermission } from '@/types/owners';
import type { Schema } from '@/types/datasources';
import type { TagChip } from '@/types/tags';
import { connectorIcon } from './DataConnectorCards';
import {
	CatalogCardsSkeleton,
	CatalogToolbar,
	useCatalogSort,
	StatBox,
	RangeFooter,
	CARD_SURFACE,
	TagsRow,
} from './CatalogListParts';

/** The design's date format for a schema's Added. */
const SCHEMA_SORT_OPTIONS: SortMenuOption<'name' | 'tables' | 'created'>[] = [
	{ key: 'name', label: 'Name' },
	{ key: 'tables', label: 'Tables' },
	{ key: 'created', label: 'Created' },
];

const addedOrNa = (value: string | null | undefined): string =>
	value ? formatDate(value, 'DD/MM/YYYY') : 'NA';

const schemaPath = (databaseId: string, schema: Schema): string =>
	catalogPathFromFocusId(`${databaseId}|${schema.id}`);

const SchemaStats = ({ schema }: { schema: Schema }) => (
	<div className="grid grid-cols-2 gap-3">
		<StatBox icon={IconName.Table} label="Tables">
			{schema.tables_count ?? 0}
		</StatBox>
		<StatBox icon={IconName.Date} label="Added">
			{addedOrNa(schema.created)}
		</StatBox>
	</div>
);

/** The pencil beside a schema's tags: opens the tag picker, which edits the card's draft. */
const SchemaTagsEditor = ({
	tags,
	onChange,
	disabled,
	onCreating,
	onCreated,
	getSession,
}: {
	tags: TagChip[];
	onChange: (next: TagChip[]) => void;
	disabled: boolean;
	/** Told when a new tag starts or finishes being created, so Save can wait for it. */
	onCreating?: (creating: boolean) => void;
	/** Appends a freshly created tag to the parent's current draft (never a stale copy). */
	onCreated: (tag: TagChip) => void;
	/** The current edit session, to tell a tag created for one that has since ended. */
	getSession: () => number;
}) => {
	const queryClient = useQueryClient();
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
	const create = async (name: string): Promise<{ error?: string }> => {
		// The session is the parent's, not this editor's: filtering can unmount the editor while
		// the edit goes on, and the tag still belongs in the draft. Discard or Save ends it.
		const session = getSession();
		onCreating?.(true);
		try {
			const response = await tagsApi.create({ name });
			if (response.error) return { error: response.message ?? 'Failed to create the tag.' };
			const tag = response.data;
			if (tag == null) return { error: 'Failed to create the tag.' };
			const chip = { id: tag.id, name: tag.name, created: tag.created };
			await addTagToVocabulary(queryClient, chip);
			if (getSession() === session) onCreated(chip);
			return {};
		} finally {
			onCreating?.(false);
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

/** One schema as a card: its name and owner, then how many tables it holds. */
const SchemaCard = ({ databaseId, schema, owners, disabled = false }: SchemaCardProps) => {
	const className = `${CARD_SURFACE} flex flex-col gap-2 p-5`;
	const testId = `schema-card-${schema.schema_name}`;
	const content = (
		<>
			<div className="flex items-center gap-5">
				<div className="flex min-w-0 flex-1 items-center gap-1">
					<Icon name={IconName.Schema} className="h-6 w-6 shrink-0 text-heading" />
					<span className="truncate text-xl leading-7 font-semibold text-heading">
						{schema.schema_name}
					</span>
				</div>
				<div className="flex shrink-0 flex-wrap items-center gap-3">
					<TagsRow tags={schema.tags ?? []} />
					<span className="text-sm text-body">
						<OwnerLabel owner={findOwner(owners, schema.owner_id)} inheritColor />
					</span>
				</div>
			</div>
			{schema.description ? (
				<p className="py-1 text-sm whitespace-pre-wrap wrap-anywhere text-body">
					{schema.description}
				</p>
			) : null}
			<SchemaStats schema={schema} />
		</>
	);
	return disabled ? (
		<div className={className} data-testid={testId}>
			{content}
		</div>
	) : (
		<Link href={schemaPath(databaseId, schema)} className={className} data-testid={testId}>
			{content}
		</Link>
	);
};

/** One schema in edit mode: the description and owner can change. */
const SchemaEditCard = ({
	schema,
	owners,
	draft,
	onChange,
	disabled,
	onCreatingTag,
	onTagCreated,
	getSession,
}: SchemaEditCardProps) => {
	const ownerId = draft.owner_id !== undefined ? draft.owner_id : schema.owner_id;
	const description = draft.description ?? schema.description ?? '';
	const tags = draft.tags ?? schema.tags ?? [];
	return (
		<div
			className="flex flex-col gap-2 rounded-lg border border-divider bg-surface-default p-5  "
			data-testid={`schema-edit-card-${schema.schema_name}`}
		>
			<div className="flex items-center gap-5">
				<div className="flex min-w-0 flex-1 items-center gap-1">
					<Icon name={IconName.Schema} className="h-6 w-6 shrink-0 text-heading" />
					<span className="truncate text-xl leading-7 font-semibold text-heading">
						{schema.schema_name}
					</span>
				</div>
				<div className="flex shrink-0 flex-wrap items-center gap-3">
					<TagsRow
						tags={tags}
						editor={
							<SchemaTagsEditor
								tags={tags}
								onChange={(next) => onChange({ tags: next })}
								disabled={disabled}
								onCreating={onCreatingTag}
								onCreated={onTagCreated}
								getSession={getSession}
							/>
						}
					/>
					<div className="w-56 shrink-0">
						<OwnersSelect
							owners={ownerChoices(owners, OwnerPermission.catalog, schema.owner_id)}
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
					aria-label={`Description of ${schema.schema_name}`}
				/>
			</div>
			<SchemaStats schema={schema} />
		</div>
	);
};

/** The list layout: one row per schema, same fields as the card. */
const SchemaList = ({ databaseId, schemas, owners, edit }: SchemaListProps) => {
	const columns: TableColumn<Schema>[] = [
		{
			key: 'type',
			header: 'Type',
			width: 'w-px',
			nowrap: true,
			cell: () => (
				<>
					<Icon name={IconName.Schema} className="h-6 w-6" aria-hidden />
					<span className="sr-only">Schema</span>
				</>
			),
		},
		{
			key: 'name',
			header: 'Name',
			cell: (schema) =>
				edit != null ? (
					<span className="block truncate">{schema.schema_name}</span>
				) : (
					<Link href={schemaPath(databaseId, schema)} className="block truncate">
						{schema.schema_name}
					</Link>
				),
		},
		{
			// Tags take what the other columns leave, and give way with "…".
			key: 'tags',
			header: 'Tags',
			width: 'w-full',
			className: 'max-w-0 whitespace-nowrap',
			cell: (schema) => <TagOverflow tags={(schema.tags ?? []).map((tag) => tag.name)} />,
		},
		{
			key: 'owner',
			header: 'Owner',
			width: 'w-px',
			nowrap: true,
			cell: (schema) =>
				edit?.canEdit(schema) ? (
					<OwnersSelect
						owners={ownerChoices(owners, OwnerPermission.catalog, schema.owner_id)}
						value={
							(edit.drafts[schema.id]?.owner_id !== undefined
								? edit.drafts[schema.id]?.owner_id
								: schema.owner_id) ?? ''
						}
						onChange={(next) =>
							edit.onChange(schema, { owner_id: next === '' ? null : next })
						}
						disabled={edit.disabled}
						variant="cell"
					/>
				) : (
					<OwnerLabel owner={findOwner(owners, schema.owner_id)} inheritColor />
				),
		},
		{
			key: 'tables',
			header: 'Tables',
			width: 'w-px',
			nowrap: true,
			cell: (schema) => schema.tables_count ?? 0,
		},
		{
			key: 'added',
			header: 'Added',
			width: 'w-px',
			nowrap: true,
			cell: (schema) => addedOrNa(schema.created),
		},
	];
	return (
		<Table
			layout="auto"
			columns={columns}
			rows={schemas}
			rowKey={(schema) => schema.id}
			rowHref={(schema) => (edit != null ? undefined : schemaPath(databaseId, schema))}
		/>
	);
};

/** A database's page: its schemas as cards or a list, with a toolbar. */
export const DatabaseSchemas = ({
	database,
	owners,
	onSaveSchema,
	canEditSchema,
}: DatabaseSchemasProps) => {
	const [query, setQuery] = useState('');
	const [view, setView] = useCatalogView();
	// The tree loads a database's schemas lazily; read them here when it has not.
	// A request is tracked by its settled outcome, so an error or an empty answer
	// ends the loading state and a retry can start another.
	const [fetched, setFetched] = useState<{
		id: string;
		schemas: Schema[] | null;
		error: boolean;
	} | null>(null);
	const [attempt, setAttempt] = useState(0);
	// Edit mode: the changes not yet saved, by schema; and the ones saved here,
	// laid over the schemas as read, so the cards show them straight away.
	const [editing, setEditing] = useState(false);
	// Counts edit sessions, so a late tag creation can tell it outlived its own.
	const editSession = useRef(0);
	useEffect(() => {
		editSession.current += 1;
	}, [editing]);
	const [drafts, setDrafts] = useState<Record<string, SchemaEdit>>({});
	const [saved, setSaved] = useState<Record<string, SchemaEdit>>({});
	const [saving, setSaving] = useState(false);
	// Tags being created in the open cards: Save waits, or it would go without them.
	const [creatingTags, setCreatingTags] = useState(0);
	const [saveError, setSaveError] = useState<string | null>(null);

	const needsFetch = database.schemas.length === 0 && database.num_of_schemas > 0;
	useEffect(() => {
		if (!needsFetch) return;
		let cancelled = false;
		void datasources
			.getSchemasForDatabase(database.id)
			.then((response) => {
				if (cancelled) return;
				setFetched(
					response.data
						? { id: database.id, schemas: response.data, error: false }
						: { id: database.id, schemas: null, error: true },
				);
			})
			.catch(() => {
				if (!cancelled) setFetched({ id: database.id, schemas: null, error: true });
			});
		return () => {
			cancelled = true;
		};
	}, [database.id, needsFetch, attempt]);

	const settled = fetched?.id === database.id ? fetched : null;
	const schemas = useMemo(
		() =>
			(database.schemas.length > 0 ? database.schemas : (settled?.schemas ?? [])).map(
				(schema) => ({ ...schema, ...saved[schema.id] }),
			),
		[database.schemas, settled, saved],
	);
	const loading = needsFetch && settled == null;
	const failed = needsFetch && settled?.error === true;
	const retry = () => {
		setFetched(null);
		setAttempt((n) => n + 1);
	};
	const matching = useMemo(() => searchSchemas(schemas, query), [schemas, query]);
	const { sorted: visible, sortControl } = useCatalogSort(
		matching,
		SCHEMA_SORT_OPTIONS,
		{
			name: (schema) => schema.schema_name,
			tables: (schema) => schema.tables_count,
			created: (schema) => schema.created,
		},
		'name',
	);

	const dirtyIds = Object.keys(drafts).filter((id) => Object.keys(drafts[id]).length > 0);
	const discard = () => {
		setEditing(false);
		setDrafts({});
		setSaveError(null);
	};
	const save = async () => {
		if (onSaveSchema == null) return;
		setSaving(true);
		setSaveError(null);
		const applied: Record<string, SchemaEdit> = {};
		const completed: string[] = [];
		let failure: string | null = null;
		for (const id of dirtyIds) {
			const draft = drafts[id];
			const result = await onSaveSchema(id, draft);
			const confirmedTags = result.tags == null ? {} : { tags: result.tags };
			if (result.error) {
				applied[id] = confirmedTags;
				failure = result.message ?? 'Failed to save changes';
				break;
			}
			const { owner_id, description } = draft;
			applied[id] = {
				...(owner_id !== undefined ? { owner_id } : {}),
				...(description !== undefined ? { description } : {}),
				...confirmedTags,
			};
			completed.push(id);
		}
		setSaving(false);
		// Whatever landed is shown; the rest stays as a draft to try again.
		setSaved((current) => {
			const next = { ...current };
			for (const id of Object.keys(applied)) next[id] = { ...next[id], ...applied[id] };
			return next;
		});
		setDrafts((current) => {
			const next = { ...current };
			for (const id of completed) delete next[id];
			return next;
		});
		if (failure != null) {
			setSaveError(failure);
			return;
		}
		setEditing(false);
	};

	return (
		<div className="flex min-h-full shrink-0 flex-col gap-5 bg-surface-system px-10 pt-8 pb-10">
			<CatalogToolbar
				title={{
					icon: connectorIcon(database),
					label: database.name,
					back: { href: '/data', label: 'All Data' },
				}}
				query={query}
				onQueryChange={setQuery}
				searchPlaceholder="Search Schemas…"
				searchLabel={`Search schemas in ${database.name}`}
				view={view}
				onViewChange={setView}
				sortControl={sortControl}
				onEdit={
					onSaveSchema != null &&
					schemas.some((schema) => canEditSchema?.(schema) ?? false)
						? () => setEditing(true)
						: undefined
				}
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
				<p role="alert" className="text-sm text-error-text">
					{saveError}
				</p>
			) : null}
			{loading ? (
				<div role="status" aria-label="Loading schemas">
					<CatalogCardsSkeleton count={4} />
				</div>
			) : failed ? (
				<div
					role="alert"
					className="flex flex-1 flex-col items-center justify-center gap-3 text-sm text-body"
				>
					<p>Couldn&apos;t load schemas.</p>
					<Button theme={ButtonTheme.Outline} onClick={retry}>
						Retry
					</Button>
				</div>
			) : visible.length === 0 ? (
				<NoResults className="flex-1" />
			) : (
				<div className="flex flex-1 flex-col justify-between gap-5">
					{view === ConnectorView.List ? (
						<SchemaList
							databaseId={database.id}
							schemas={visible}
							owners={owners}
							edit={
								editing
									? {
											drafts,
											canEdit: (schema) => canEditSchema?.(schema) ?? false,
											disabled: saving,
											onChange: (schema, patch) =>
												setDrafts((current) => ({
													...current,
													[schema.id]: {
														...current[schema.id],
														...patch,
													},
												})),
										}
									: undefined
							}
						/>
					) : (
						<div className="flex flex-col gap-4">
							{visible.map((schema) =>
								editing && canEditSchema?.(schema) ? (
									<SchemaEditCard
										key={schema.id}
										schema={schema}
										owners={owners}
										draft={drafts[schema.id] ?? {}}
										disabled={saving}
										getSession={() => editSession.current}
										onCreatingTag={(creating) =>
											setCreatingTags((count) =>
												Math.max(0, count + (creating ? 1 : -1)),
											)
										}
										onTagCreated={(tag) =>
											setDrafts((current) => {
												const tags =
													current[schema.id]?.tags ?? schema.tags ?? [];
												if (tags.some((item) => item.id === tag.id))
													return current;
												return {
													...current,
													[schema.id]: {
														...current[schema.id],
														tags: [...tags, tag],
													},
												};
											})
										}
										onChange={(patch) =>
											setDrafts((current) => ({
												...current,
												[schema.id]: { ...current[schema.id], ...patch },
											}))
										}
									/>
								) : (
									<SchemaCard
										key={schema.id}
										databaseId={database.id}
										schema={schema}
										owners={owners}
										disabled={editing}
									/>
								),
							)}
						</div>
					)}
					{view === ConnectorView.List ? <RangeFooter count={visible.length} /> : null}
				</div>
			)}
		</div>
	);
};
