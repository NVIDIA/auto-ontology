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
import { SkeletonCard } from '@/common/Skeleton';
import { ConnectorView } from '@/enums/connectorList';
import { catalogPathFromFocusId } from '@/lib/data/data-catalog-path';
import { downloadTextFile } from '@/lib/data/connector-list';
import { schemasToCsv, searchSchemas } from '@/lib/data/schema-list';
import { findOwner } from '@/lib/owners';
import type { DatabaseSchemasProps } from '@/types/dataConnectors';
import type { Owner } from '@/types/owners';
import type { Schema } from '@/types/datasources';
import {
	CatalogToolbar,
	RangeFooter,
	TABLE_CELL,
	TABLE_FRAME,
	TABLE_HEADER_CELL,
	TABLE_ROW,
} from './CatalogListParts';

const schemaPath = (databaseId: string, schema: Schema): string =>
	catalogPathFromFocusId(`${databaseId}|${schema.id}`);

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
		<div className="grid grid-cols-2 gap-3">
			<div className="flex flex-col overflow-hidden rounded-lg border border-[#e9eaea] bg-white dark:border-[#2e2e33] dark:bg-[#18181b]">
				<div className="flex h-8 items-center gap-1 border-b border-[#e9eaea] py-1 pr-[30px] pl-3 text-sm font-semibold text-[#2b3036] dark:border-[#2e2e33] dark:text-[#f0f0f3]">
					<Icon name={IconName.Table} className="h-6 w-6" />
					Tables
				</div>
				<div className="px-4 py-2.5 text-sm text-[#2b3036] dark:text-[#f0f0f3]">
					{schema.tables_count ?? 0}
				</div>
			</div>
		</div>
	</Link>
);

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
					</tr>
				))}
			</tbody>
		</table>
	</div>
);

/** A database's page: its schemas as cards or a list, with a toolbar. */
export const DatabaseSchemas = ({ database, owners, onEdit }: DatabaseSchemasProps) => {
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
		() => (database.schemas.length > 0 ? database.schemas : (settled?.schemas ?? [])),
		[database.schemas, settled],
	);
	const loading = needsFetch && settled == null;
	const failed = needsFetch && settled?.error === true;
	const retry = () => {
		setFetched(null);
		setAttempt((n) => n + 1);
	};
	const visible = useMemo(() => searchSchemas(schemas, query), [schemas, query]);

	const handleDownload = () =>
		downloadTextFile(
			`${database.name}-schemas.csv`,
			schemasToCsv(visible, owners),
			'text/csv;charset=utf-8',
		);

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
				onEdit={onEdit}
			/>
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
					<RangeFooter count={visible.length} />
				</div>
			)}
		</div>
	);
};
