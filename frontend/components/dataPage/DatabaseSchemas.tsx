// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import { useEffect, useMemo, useState } from 'react';
import Link from 'next/link';
import { datasources } from '@/api/datasources';
import { NoResults } from '@/common/EmptyState';
import { Icon, IconName } from '@/common/icons';
import { OwnerLabel } from '@/common/OwnerLabel';
import { formatDate } from '@/common/date';
import { SkeletonCard } from '@/common/Skeleton';
import { ConnectorView } from '@/enums/connectorList';
import { catalogPathFromFocusId } from '@/lib/data/data-catalog-path';
import { useCatalogView } from '@/lib/data/use-catalog-view';
import { searchSchemas } from '@/lib/data/schema-list';
import { findOwner, ownerChoices } from '@/lib/owners';
import { OwnersSelect } from '@/common/OwnersSelect';
import type { DatabaseSchemasProps, SchemaEdit } from '@/types/dataConnectors';
import { OwnerPermission, type Owner } from '@/types/owners';
import type { Schema } from '@/types/datasources';
import {
	CatalogToolbar,
	StatBox,
	RangeFooter,
	TABLE_CELL,
	TABLE_FRAME,
	TABLE_HEADER_CELL,
	LinkRow,
	CARD_SURFACE,
} from './CatalogListParts';

/** The design's date format for a schema's Added. */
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

/** One schema as a card: its name and owner, then how many tables it holds. */
const SchemaCard = ({
	databaseId,
	schema,
	owners,
	disabled = false,
}: {
	databaseId: string;
	schema: Schema;
	owners: Owner[];
	/** Edit mode: a read-only card stays put, so leaving does not drop another card's draft. */
	disabled?: boolean;
}) => {
	const className = `${CARD_SURFACE} flex flex-col gap-2 p-5`;
	const testId = `schema-card-${schema.schema_name}`;
	const content = (
		<>
			<div className="flex items-center gap-5">
				<div className="flex min-w-0 flex-1 items-center gap-1">
					<Icon
						name={IconName.Schema}
						className="h-6 w-6 shrink-0 text-[#171b20] dark:text-white"
					/>
					<span className="truncate text-xl leading-5 font-semibold text-[#171b20] dark:text-white">
						{schema.schema_name}
					</span>
				</div>
				<span className="shrink-0 text-sm text-[#2b3036] dark:text-[#f0f0f3]">
					<OwnerLabel owner={findOwner(owners, schema.owner_id)} inheritColor />
				</span>
			</div>
			{schema.description ? (
				<p className="py-1 text-sm text-[#2b3036] dark:text-[#f0f0f3]">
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
}: {
	schema: Schema;
	owners: Owner[];
	draft: SchemaEdit;
	onChange: (patch: SchemaEdit) => void;
	/** True while a save is pending, so a change cannot slip in behind it. */
	disabled: boolean;
}) => {
	const ownerId = draft.owner_id !== undefined ? draft.owner_id : schema.owner_id;
	const description = draft.description ?? schema.description ?? '';
	return (
		<div
			className="flex flex-col gap-2 rounded-lg border border-[#e9eaea] bg-white p-5 dark:border-[#2e2e33] dark:bg-[#18181b]"
			data-testid={`schema-edit-card-${schema.schema_name}`}
		>
			<div className="flex items-center gap-5">
				<div className="flex min-w-0 flex-1 items-center gap-1">
					<Icon
						name={IconName.Schema}
						className="h-6 w-6 shrink-0 text-[#171b20] dark:text-white"
					/>
					<span className="truncate text-xl leading-5 font-semibold text-[#171b20] dark:text-white">
						{schema.schema_name}
					</span>
				</div>
				<div className="w-56 shrink-0">
					<OwnersSelect
						owners={ownerChoices(owners, OwnerPermission.catalog, schema.owner_id)}
						value={ownerId ?? ''}
						onChange={(next) => onChange({ owner_id: next === '' ? null : next })}
						disabled={disabled}
					/>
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
					aria-label={`Description of ${schema.schema_name}`}
					className="block w-full resize-none bg-transparent text-sm text-[#2b3036] outline-none placeholder:text-[#5a5e64] dark:text-[#f0f0f3] dark:placeholder:text-[#b8b8c1]"
				/>
			</div>
			<SchemaStats schema={schema} />
		</div>
	);
};

/** The list layout: one row per schema, same fields as the card. */
const SchemaList = ({
	databaseId,
	schemas,
	owners,
	edit,
}: {
	databaseId: string;
	schemas: Schema[];
	owners: Owner[];
	/** Set in edit mode: the drafts and how to change one; the list stays a list. */
	edit?: {
		drafts: Record<string, SchemaEdit>;
		canEdit: (schema: Schema) => boolean;
		onChange: (schema: Schema, patch: SchemaEdit) => void;
		disabled: boolean;
	};
}) => (
	<div className={TABLE_FRAME}>
		<table className="w-full border-collapse text-sm">
			<thead>
				<tr>
					<th className={`${TABLE_HEADER_CELL} w-px text-center`}>Type</th>
					<th className={TABLE_HEADER_CELL}>Name</th>
					<th className={`${TABLE_HEADER_CELL} w-px`}>Owner</th>
					<th className={`${TABLE_HEADER_CELL} w-px`}>Tables</th>
					<th className={`${TABLE_HEADER_CELL} w-px`}>Added</th>
				</tr>
			</thead>
			<tbody>
				{schemas.map((schema) => (
					<LinkRow
						key={schema.id}
						href={schemaPath(databaseId, schema)}
						disabled={edit != null}
					>
						<td className={`${TABLE_CELL} whitespace-nowrap`}>
							<Icon name={IconName.Schema} className="mx-auto h-6 w-6" aria-hidden />
							<span className="sr-only">Schema</span>
						</td>
						<td className={TABLE_CELL}>
							{edit != null ? (
								<span className="block truncate">{schema.schema_name}</span>
							) : (
								<Link
									href={schemaPath(databaseId, schema)}
									className="block truncate"
								>
									{schema.schema_name}
								</Link>
							)}
						</td>
						<td className={`${TABLE_CELL} whitespace-nowrap`}>
							{edit?.canEdit(schema) ? (
								<OwnersSelect
									owners={ownerChoices(
										owners,
										OwnerPermission.catalog,
										schema.owner_id,
									)}
									value={
										(edit.drafts[schema.id]?.owner_id !== undefined
											? edit.drafts[schema.id]?.owner_id
											: schema.owner_id) ?? ''
									}
									onChange={(next) =>
										edit.onChange(schema, {
											owner_id: next === '' ? null : next,
										})
									}
									disabled={edit.disabled}
									variant="cell"
								/>
							) : (
								<OwnerLabel
									owner={findOwner(owners, schema.owner_id)}
									inheritColor
								/>
							)}
						</td>
						<td className={`${TABLE_CELL} whitespace-nowrap`}>
							{schema.tables_count ?? 0}
						</td>
						<td className={`${TABLE_CELL} whitespace-nowrap`}>
							{addedOrNa(schema.created)}
						</td>
					</LinkRow>
				))}
			</tbody>
		</table>
	</div>
);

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
	const [drafts, setDrafts] = useState<Record<string, SchemaEdit>>({});
	const [saved, setSaved] = useState<Record<string, SchemaEdit>>({});
	const [saving, setSaving] = useState(false);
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
	const visible = useMemo(() => searchSchemas(schemas, query), [schemas, query]);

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
		const done: Record<string, SchemaEdit> = {};
		let failure: string | null = null;
		for (const id of dirtyIds) {
			const result = await onSaveSchema(id, drafts[id]);
			if (result.error) {
				failure = result.message ?? 'Failed to save changes';
				break;
			}
			done[id] = drafts[id];
		}
		setSaving(false);
		// Whatever landed is shown; the rest stays as a draft to try again.
		setSaved((current) => {
			const next = { ...current };
			for (const id of Object.keys(done)) next[id] = { ...next[id], ...done[id] };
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
		<div className="flex min-h-full flex-col gap-5 bg-[#f5f7f9] px-10 pt-8 pb-10 dark:bg-[#0b0b0d]">
			<CatalogToolbar
				query={query}
				onQueryChange={setQuery}
				searchLabel={`Search schemas in ${database.name}`}
				view={view}
				onViewChange={setView}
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
								canSave: dirtyIds.length > 0,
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
				<div role="status" aria-label="Loading schemas">
					<SkeletonCard rows={3} />
				</div>
			) : failed ? (
				<div
					role="alert"
					className="flex flex-1 flex-col items-center justify-center gap-3 text-sm text-[#2b3036] dark:text-[#f0f0f3]"
				>
					<p>Couldn&apos;t load schemas.</p>
					<button
						type="button"
						onClick={retry}
						className="inline-flex h-9 items-center rounded-lg border border-[#76b900] px-4 text-[#76b900] transition-colors hover:border-transparent hover:bg-[var(--color-action-fill-hover)] hover:text-white dark:border-[#8ad21a] dark:text-[#8ad21a] dark:hover:bg-[var(--color-action-fill-hover)] dark:hover:text-[#202026]"
					>
						Retry
					</button>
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
					<RangeFooter count={visible.length} />
				</div>
			)}
		</div>
	);
};
