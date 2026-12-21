// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import { Table } from '@/common/Table';
import type { TableColumn } from '@/types/table';
import { NoResults } from '@/common/EmptyState';
import { CatalogToolbar, useCatalogSort, RangeFooter, CARD_SURFACE } from './CatalogListParts';
import { useMemo, useState } from 'react';
import Link from 'next/link';
import { Icon, IconName } from '@/common/icons';
import { OwnerLabel } from '@/common/OwnerLabel';
import { formatDate } from '@/common/date';
import { ConnectionType } from '@/enums/connection';
import { ConnectorView } from '@/enums/connectorList';
import { catalogPathFromFocusId } from '@/lib/data/data-catalog-path';
import { useCatalogView } from '@/lib/data/use-catalog-view';
import { connectorKey, connectorLabel, searchConnectors } from '@/lib/data/connector-list';
import type { SortMenuOption } from '@/types/sortMenu';
import { findOwner, ownerChoices } from '@/lib/owners';
import { OwnersSelect } from '@/common/OwnersSelect';
import { OwnerPermission } from '@/types/owners';
import type {
	ConnectorCardProps,
	ConnectorEdit,
	ConnectorEditCardProps,
	ConnectorListProps,
	CardRowProps,
	DataConnectorCardsProps,
} from '@/types/dataConnectors';
import type { Database } from '@/types/datasources';

const CARD_DATE_FORMAT = 'DD MMM, YYYY';

const dateOrDash = (value: string | null | undefined): string =>
	value ? formatDate(value, CARD_DATE_FORMAT) : '—';

const CardRow = ({ label, children }: CardRowProps) => (
	<div className="flex h-8 items-center justify-between py-0.5 text-sm">
		<span className="min-w-[70px] shrink-0 whitespace-nowrap text-secondary">{label}</span>
		<span className="min-w-0 text-body">{children}</span>
	</div>
);

/** The icon for a connector's type; the generic database icon when it has none. */
export const connectorIcon = (database: Database): IconName =>
	database.dialect === ConnectionType.SNOWFLAKE ? IconName.Snowflake : IconName.Database;

/** The connector's type as text, for assistive technology. */
const connectorTypeLabel = (database: Database): string =>
	connectorKey(database) ? connectorLabel(connectorKey(database)) : 'Database';

const CONNECTOR_SORT_OPTIONS: SortMenuOption<'name' | 'created' | 'pulled'>[] = [
	{ key: 'name', label: 'Name' },
	{ key: 'created', label: 'Created' },
	{ key: 'pulled', label: 'Last Pulled' },
];

/** One connector: its icon and name, then owner, created and last-pulled. */
const ConnectorCard = ({ database, owners, disabled = false }: ConnectorCardProps) => {
	return (
		<Link
			href={catalogPathFromFocusId(database.id)}
			aria-disabled={disabled || undefined}
			tabIndex={disabled ? -1 : undefined}
			onClick={disabled ? (event) => event.preventDefault() : undefined}
			className={`${CARD_SURFACE} flex flex-col gap-3 pt-5`}
			data-testid={`connector-card-${database.name}`}
		>
			<div className="flex items-center pr-3 pl-4">
				<div className="flex min-w-0 items-center gap-1">
					<Icon
						name={connectorIcon(database)}
						className="h-6 w-6 shrink-0 text-heading"
					/>
					<span className="truncate text-sm text-heading">{database.name}</span>
					{database.connector_type === ConnectionType.HOLOGRES && (
						<span className="text-xs text-secondary">
							{connectorTypeLabel(database)}
						</span>
					)}
				</div>
			</div>
			<div className="flex flex-col px-5 pb-5">
				<CardRow label="Owner">
					<OwnerLabel owner={findOwner(owners, database.owner_id)} inheritColor />
				</CardRow>
				<CardRow label="Created">{dateOrDash(database.created)}</CardRow>
				<CardRow label="Last Pulled">{dateOrDash(database.pulled)}</CardRow>
			</div>
		</Link>
	);
};

/** One connector in edit mode: the owner can change. */
const ConnectorEditCard = ({
	database,
	owners,
	draft,
	onChange,
	disabled,
}: ConnectorEditCardProps) => {
	const ownerId = draft.owner_id !== undefined ? draft.owner_id : database.owner_id;
	return (
		<div
			className="flex flex-col gap-3 rounded-lg border border-divider bg-surface-default pt-5"
			data-testid={`connector-edit-card-${database.name}`}
		>
			<div className="flex items-center pr-3 pl-4">
				<div className="flex min-w-0 items-center gap-1">
					<Icon
						name={connectorIcon(database)}
						className="h-6 w-6 shrink-0 text-heading"
					/>
					<span className="truncate text-sm text-heading">{database.name}</span>
					{database.connector_type === ConnectionType.HOLOGRES && (
						<span className="text-xs text-secondary">
							{connectorTypeLabel(database)}
						</span>
					)}
				</div>
			</div>
			<div className="flex flex-col px-5 pb-5">
				<div className="flex items-center justify-between gap-3 py-0.5 text-sm">
					<span className="min-w-[70px] shrink-0 whitespace-nowrap text-secondary">
						Owner
					</span>
					<div className="w-56 min-w-0">
						<OwnersSelect
							owners={ownerChoices(
								owners,
								OwnerPermission.catalog,
								database.owner_id,
							)}
							value={ownerId ?? ''}
							onChange={(next) => onChange({ owner_id: next === '' ? null : next })}
							disabled={disabled}
						/>
					</div>
				</div>
				<CardRow label="Created">{dateOrDash(database.created)}</CardRow>
				<CardRow label="Last Pulled">{dateOrDash(database.pulled)}</CardRow>
			</div>
		</div>
	);
};

/** The list layout: one row per connector, same fields as the card. */
const ConnectorList = ({ databases, owners, edit }: ConnectorListProps) => {
	const columns: TableColumn<Database>[] = [
		{
			key: 'type',
			header: 'Type',
			width: 'w-px',
			nowrap: true,
			cell: (database) => (
				<>
					<Icon name={connectorIcon(database)} className="h-6 w-6" aria-hidden />
					<span
						className={
							database.connector_type === ConnectionType.HOLOGRES
								? 'ml-1 text-xs'
								: 'sr-only'
						}
					>
						{connectorTypeLabel(database)}
					</span>
				</>
			),
		},
		{
			key: 'name',
			header: 'Name',
			cell: (database) =>
				// While editing, navigating would unmount the cards and drop the drafts.
				edit != null ? (
					<span className="block truncate">{database.name}</span>
				) : (
					<Link href={catalogPathFromFocusId(database.id)} className="block truncate">
						{database.name}
					</Link>
				),
		},
		{
			key: 'owner',
			header: 'Owner',
			width: 'w-px',
			nowrap: true,
			cell: (database) =>
				edit?.canEdit(database) ? (
					<OwnersSelect
						owners={ownerChoices(owners, OwnerPermission.catalog, database.owner_id)}
						value={
							(edit.drafts[database.id]?.owner_id !== undefined
								? edit.drafts[database.id]?.owner_id
								: database.owner_id) ?? ''
						}
						onChange={(next) =>
							edit.onChange(database, { owner_id: next === '' ? null : next })
						}
						disabled={edit.disabled}
					/>
				) : (
					<OwnerLabel owner={findOwner(owners, database.owner_id)} inheritColor />
				),
		},
		{
			key: 'created',
			header: 'Created At',
			width: 'w-px',
			nowrap: true,
			cell: (database) => dateOrDash(database.created),
		},
		{
			key: 'pulled',
			header: 'Last Pulled',
			width: 'w-px',
			nowrap: true,
			cell: (database) => dateOrDash(database.pulled),
		},
	];
	return (
		<Table
			layout="auto"
			columns={columns}
			rows={databases}
			rowKey={(database) => database.id}
			rowHref={(database) => (edit != null ? undefined : catalogPathFromFocusId(database.id))}
		/>
	);
};

/** The "All Data" landing page: connectors as cards or a list, with a toolbar. */
export const DataConnectorCards = ({
	databases,
	owners,
	onSaveDatabase,
	canEditDatabase,
}: DataConnectorCardsProps) => {
	const [query, setQuery] = useState('');
	const [view, setView] = useCatalogView();
	// Edit mode: the changes not yet saved, by connector.
	const [editing, setEditing] = useState(false);
	const [drafts, setDrafts] = useState<Record<string, ConnectorEdit>>({});
	const [saving, setSaving] = useState(false);
	const [saveError, setSaveError] = useState<string | null>(null);

	const matching = useMemo(() => searchConnectors(databases, query), [databases, query]);
	const { sorted: visible, sortControl } = useCatalogSort(
		matching,
		CONNECTOR_SORT_OPTIONS,
		{
			name: (database) => database.name,
			created: (database) => database.created,
			pulled: (database) => database.pulled,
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
		if (onSaveDatabase == null) return;
		setSaving(true);
		setSaveError(null);
		const done: string[] = [];
		let failure: string | null = null;
		for (const id of dirtyIds) {
			const result = await onSaveDatabase(id, drafts[id]);
			if (result.error) {
				failure = result.message ?? 'Failed to save changes';
				break;
			}
			done.push(id);
		}
		setSaving(false);
		// Whatever landed is in the tree now; the rest stays as a draft to try again.
		setDrafts((current) => {
			const next = { ...current };
			for (const id of done) delete next[id];
			return next;
		});
		if (failure != null) {
			setSaveError(failure);
			return;
		}
		setEditing(false);
	};
	const patchDraft = (database: Database, patch: ConnectorEdit) =>
		setDrafts((current) => ({
			...current,
			[database.id]: { ...current[database.id], ...patch },
		}));

	return (
		<div className="flex min-h-full shrink-0 flex-col gap-5 bg-surface-system px-10 pt-8 pb-10">
			<CatalogToolbar
				title={{ icon: IconName.DataObjects, label: 'All Data' }}
				query={query}
				onQueryChange={setQuery}
				searchPlaceholder="Search Data Models…"
				searchLabel="Search data connectors"
				view={view}
				onViewChange={setView}
				sortControl={sortControl}
				onEdit={
					onSaveDatabase != null && databases.some((d) => canEditDatabase?.(d) ?? false)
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
				<p role="alert" className="text-sm text-error-text">
					{saveError}
				</p>
			) : null}
			{visible.length === 0 ? (
				<NoResults className="flex-1" />
			) : (
				<div className="flex flex-1 flex-col justify-between gap-5">
					{view === ConnectorView.List ? (
						<ConnectorList
							databases={visible}
							owners={owners}
							edit={
								editing
									? {
											drafts,
											canEdit: (database) =>
												canEditDatabase?.(database) ?? false,
											disabled: saving,
											onChange: patchDraft,
										}
									: undefined
							}
						/>
					) : (
						<div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-3">
							{visible.map((database) =>
								editing && canEditDatabase?.(database) ? (
									<ConnectorEditCard
										key={database.id}
										database={database}
										owners={owners}
										draft={drafts[database.id] ?? {}}
										disabled={saving}
										onChange={(patch) => patchDraft(database, patch)}
									/>
								) : (
									<ConnectorCard
										key={database.id}
										database={database}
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
