// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import { useEffect, useMemo, useState, type ReactNode } from 'react';
import Link from 'next/link';
import { datasources } from '@/api/datasources';
import { NoResults } from '@/common/EmptyState';
import { Icon, IconName } from '@/common/icons';
import { OwnerLabel } from '@/common/OwnerLabel';
import { formatDate } from '@/common/date';
import { SkeletonCard } from '@/common/Skeleton';
import { ConnectorView } from '@/enums/connectorList';
import { catalogPathFromFocusId } from '@/lib/data/data-catalog-path';
import { downloadTextFile } from '@/lib/data/connector-list';
import { schemasToCsv, searchSchemas } from '@/lib/data/schema-list';
import { findOwner, ownerChoices } from '@/lib/owners';
import { OwnersSelect } from '@/common/OwnersSelect';
import type { DatabaseSchemasProps, SchemaEdit } from '@/types/dataConnectors';
import { OwnerPermission, type Owner } from '@/types/owners';
import type { Schema } from '@/types/datasources';
import {
	CatalogToolbar,
	RangeFooter,
	TABLE_CELL,
	TABLE_FRAME,
	TABLE_HEADER_CELL,
	TABLE_ROW,
} from './CatalogListParts';

/** The design's date format for a schema's Added. */
const addedOrNa = (value: string | null | undefined): string =>
	value ? formatDate(value, 'DD/MM/YYYY') : 'NA';

const schemaPath = (databaseId: string, schema: Schema): string =>
	catalogPathFromFocusId(`${databaseId}|${schema.id}`);

/** "Tables" and "Added" boxes, as in the design's data card. */
const StatBox = ({
	icon,
	label,
	children,
}: {
	icon: IconName;
	label: string;
	children: ReactNode;
}) => (
	<div className="flex min-w-0 flex-col overflow-hidden rounded-lg border border-[#e9eaea] bg-white dark:border-[#2e2e33] dark:bg-[#18181b]">
		<div className="flex h-8 items-center gap-1 border-b border-[#e9eaea] py-1 pr-[30px] pl-3 text-sm font-semibold text-[#2b3036] dark:border-[#2e2e33] dark:text-[#f0f0f3]">
			<Icon name={icon} className="h-6 w-6" />
			{label}
		</div>
		<div className="px-4 py-2.5 text-sm text-[#2b3036] dark:text-[#f0f0f3]">{children}</div>
	</div>
);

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
}: {
	databaseId: string;
	schema: Schema;
	owners: Owner[];
}) => (
	<Link
		href={schemaPath(databaseId, schema)}
		className="flex flex-col gap-2 rounded-lg border border-[#e9eaea] bg-white p-5 transition-shadow [&:hover]:shadow-menu focus-visible:shadow-menu focus-visible:outline-none dark:border-[#2e2e33] dark:bg-[#18181b]"
		data-testid={`schema-card-${schema.schema_name}`}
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
			<span className="shrink-0 text-sm text-[#2b3036] dark:text-[#f0f0f3]">
				<OwnerLabel
					owner={findOwner(owners, schema.owner_id)}
					brandUnassigned
					inheritColor
				/>
			</span>
		</div>
		{schema.description ? (
			<p className="py-1 text-sm text-[#2b3036] dark:text-[#f0f0f3]">{schema.description}</p>
		) : null}
		<SchemaStats schema={schema} />
	</Link>
);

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
}: {
	databaseId: string;
	schemas: Schema[];
	owners: Owner[];
}) => (
	<div className={TABLE_FRAME}>
		<table className="w-full border-collapse text-sm">
			<thead>
				<tr>
					<th className={`${TABLE_HEADER_CELL} w-[88px] text-center`}>Type</th>
					<th className={TABLE_HEADER_CELL}>Name</th>
					<th className={TABLE_HEADER_CELL}>Owner</th>
					<th className={TABLE_HEADER_CELL}>Tables</th>
					<th className={TABLE_HEADER_CELL}>Added</th>
				</tr>
			</thead>
			<tbody>
				{schemas.map((schema) => (
					<tr key={schema.id} className={TABLE_ROW}>
						<td className={TABLE_CELL}>
							<Icon name={IconName.Schema} className="mx-auto h-6 w-6" aria-hidden />
							<span className="sr-only">Schema</span>
						</td>
						<td className={TABLE_CELL}>
							<Link href={schemaPath(databaseId, schema)} className="block truncate">
								{schema.schema_name}
							</Link>
						</td>
						<td className={TABLE_CELL}>
							<OwnerLabel
								owner={findOwner(owners, schema.owner_id)}
								brandUnassigned
								inheritColor
							/>
						</td>
						<td className={`${TABLE_CELL} whitespace-nowrap`}>
							{schema.tables_count ?? 0}
						</td>
						<td className={`${TABLE_CELL} whitespace-nowrap`}>
							{addedOrNa(schema.created)}
						</td>
					</tr>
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
	onOpenDetails,
}: DatabaseSchemasProps) => {
	const [query, setQuery] = useState('');
	const [view, setView] = useState<ConnectorView>(ConnectorView.Card);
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

	const handleDownload = () =>
		downloadTextFile(
			`${database.name}-schemas.csv`,
			schemasToCsv(visible, owners),
			'text/csv;charset=utf-8',
		);

	// Shown whatever the schema list holds, so the database's own editor is never
	// out of reach: an empty database, a search with no match and a failed load
	// all still show it.
	const detailsLink = onOpenDetails ? (
		<button
			type="button"
			onClick={onOpenDetails}
			// Leaving would discard the schema drafts, so it waits for Save or Discard.
			disabled={editing || saving}
			title={editing || saving ? 'Save or discard your changes first' : undefined}
			className="self-end text-sm text-[#3172c6] hover:underline disabled:cursor-default disabled:text-[#8d9096] disabled:no-underline dark:text-[#589bf2] dark:disabled:text-[#8a8a94]"
		>
			Database details
		</button>
	) : null;

	return (
		<div className="flex min-h-full flex-col gap-5 bg-[#f5f7f9] px-10 pt-8 pb-10 dark:bg-[#121214]">
			<CatalogToolbar
				query={query}
				onQueryChange={setQuery}
				searchLabel={`Search schemas in ${database.name}`}
				view={view}
				onViewChange={setView}
				onDownload={handleDownload}
				downloadDisabled={visible.length === 0}
				onEdit={
					onSaveSchema != null &&
					schemas.some((schema) => canEditSchema?.(schema) ?? false)
						? () => {
								setView(ConnectorView.Card);
								setEditing(true);
							}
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
				<>
					<div role="status" aria-label="Loading schemas">
						<SkeletonCard rows={3} />
					</div>
					<div className="mt-auto flex flex-col">{detailsLink}</div>
				</>
			) : failed ? (
				<div
					role="alert"
					className="flex flex-1 flex-col items-center justify-center gap-3 text-sm text-[#2b3036] dark:text-[#f0f0f3]"
				>
					<p>Couldn&apos;t load schemas.</p>
					<button
						type="button"
						onClick={retry}
						className="inline-flex h-9 items-center rounded-lg border border-[#76b900] px-4 text-[#76b900] transition-colors hover:border-transparent hover:bg-[#4f8a00] hover:text-white dark:border-[#8ad21a] dark:text-[#8ad21a] dark:hover:bg-[#8ad21a] dark:hover:text-[#18181b]"
					>
						Retry
					</button>
					{detailsLink}
				</div>
			) : visible.length === 0 ? (
				<>
					<NoResults className="flex-1" />
					{detailsLink}
				</>
			) : (
				<div className="flex flex-1 flex-col justify-between gap-5">
					{editing ? (
						<div className="flex flex-col gap-4">
							{visible.map((schema) =>
								canEditSchema?.(schema) ? (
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
									/>
								),
							)}
						</div>
					) : view === ConnectorView.List ? (
						<SchemaList databaseId={database.id} schemas={visible} owners={owners} />
					) : (
						<div className="flex flex-col gap-4">
							{visible.map((schema) => (
								<SchemaCard
									key={schema.id}
									databaseId={database.id}
									schema={schema}
									owners={owners}
								/>
							))}
						</div>
					)}
					<div className="flex items-center justify-between gap-4">
						<RangeFooter count={visible.length} />
						{detailsLink}
					</div>
				</div>
			)}
		</div>
	);
};
