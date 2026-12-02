// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import { NoResults } from '@/common/EmptyState';
import {
	CatalogToolbar,
	RangeFooter,
	TABLE_CELL,
	TABLE_FRAME,
	TABLE_HEADER_CELL,
	LinkRow,
} from './CatalogListParts';
import { useMemo, useState } from 'react';
import Link from 'next/link';
import { Icon, IconName } from '@/common/icons';
import { OwnerLabel } from '@/common/OwnerLabel';
import { formatDate } from '@/common/date';
import { ConnectionType } from '@/enums/connection';
import { ConnectorView } from '@/enums/connectorList';
import { catalogPathFromFocusId } from '@/lib/data/data-catalog-path';
import { useCatalogView } from '@/lib/data/use-catalog-view';
import { connectorsToCsv, downloadTextFile, searchConnectors } from '@/lib/data/connector-list';
import { findOwner } from '@/lib/owners';
import type {
	ConnectorCardProps,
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
		<span className="min-w-[70px] shrink-0 whitespace-nowrap text-[#5a5e64] dark:text-[#b8b8c1]">
			{label}
		</span>
		<span className="min-w-0 text-[#2b3036] dark:text-[#f0f0f3]">{children}</span>
	</div>
);

/** The icon for a connector's type; the generic database icon when it has none. */
const connectorIcon = (database: Database): IconName =>
	database.dialect === ConnectionType.SNOWFLAKE ? IconName.Snowflake : IconName.Database;

/** The connector's type as text, for assistive technology. */
const connectorTypeLabel = (database: Database): string =>
	database.dialect === ConnectionType.SNOWFLAKE ? 'Snowflake' : 'Database';

/** One connector: its icon and name, then owner, created and last-pulled. */
const ConnectorCard = ({ database, owners }: ConnectorCardProps) => {
	return (
		<Link
			href={catalogPathFromFocusId(database.id)}
			className="group flex flex-col gap-3 rounded-lg border border-[#e9eaea] bg-white pt-5 transition-shadow [&:hover]:shadow-menu focus-visible:shadow-menu focus-visible:outline-none dark:border-[#2e2e33] dark:bg-[#18181b] dark:hover:border-[#3a3a43] dark:hover:bg-[#27272e] dark:focus-visible:border-[#3a3a43] dark:focus-visible:bg-[#27272e]"
			data-testid={`connector-card-${database.name}`}
		>
			<div className="flex items-center pr-3 pl-4">
				<div className="flex min-w-0 items-center gap-1">
					<Icon
						name={connectorIcon(database)}
						className="h-6 w-6 shrink-0 text-[#171b20] dark:text-white"
					/>
					<span className="truncate text-sm text-[#171b20] dark:text-white">
						{database.name}
					</span>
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

/** The list layout: one row per connector, same fields as the card. */
const ConnectorList = ({ databases, owners }: ConnectorListProps) => {
	return (
		<div className={TABLE_FRAME}>
			<table className="w-full border-collapse text-sm">
				<thead>
					<tr>
						<th className={`${TABLE_HEADER_CELL} w-px text-center`}>Type</th>
						<th className={TABLE_HEADER_CELL}>Name</th>
						<th className={`${TABLE_HEADER_CELL} w-px`}>Owner</th>
						<th className={`${TABLE_HEADER_CELL} w-px`}>Created At</th>
						<th className={`${TABLE_HEADER_CELL} w-px`}>Last Pulled</th>
					</tr>
				</thead>
				<tbody>
					{databases.map((database) => (
						<LinkRow key={database.id} href={catalogPathFromFocusId(database.id)}>
							<td className={`${TABLE_CELL} whitespace-nowrap`}>
								<Icon
									name={connectorIcon(database)}
									className="mx-auto h-6 w-6"
									aria-hidden
								/>
								<span className="sr-only">{connectorTypeLabel(database)}</span>
							</td>
							<td className={TABLE_CELL}>
								<Link
									href={catalogPathFromFocusId(database.id)}
									className="block truncate"
								>
									{database.name}
								</Link>
							</td>
							<td className={`${TABLE_CELL} whitespace-nowrap`}>
								<OwnerLabel
									owner={findOwner(owners, database.owner_id)}
									inheritColor
								/>
							</td>
							<td className={`${TABLE_CELL} whitespace-nowrap`}>
								{dateOrDash(database.created)}
							</td>
							<td className={`${TABLE_CELL} whitespace-nowrap`}>
								{dateOrDash(database.pulled)}
							</td>
						</LinkRow>
					))}
				</tbody>
			</table>
		</div>
	);
};

/** The "All Data" landing page: connectors as cards or a list, with a toolbar. */
export const DataConnectorCards = ({ databases, owners }: DataConnectorCardsProps) => {
	const [query, setQuery] = useState('');
	const [view, setView] = useCatalogView();

	const visible = useMemo(() => searchConnectors(databases, query), [databases, query]);

	const handleDownload = () =>
		downloadTextFile(
			'data-connectors.csv',
			connectorsToCsv(visible, owners),
			'text/csv;charset=utf-8',
		);

	return (
		<div className="flex min-h-full flex-col gap-5 bg-[#f5f7f9] px-10 pt-8 pb-10 dark:bg-[#121214]">
			<CatalogToolbar
				query={query}
				onQueryChange={setQuery}
				searchLabel="Search data connectors"
				view={view}
				onViewChange={setView}
				onDownload={handleDownload}
				downloadDisabled={visible.length === 0}
			/>
			{visible.length === 0 ? (
				<NoResults className="flex-1" />
			) : (
				<div className="flex flex-1 flex-col justify-between gap-5">
					{view === ConnectorView.List ? (
						<ConnectorList databases={visible} owners={owners} />
					) : (
						<div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-3">
							{visible.map((database) => (
								<ConnectorCard
									key={database.id}
									database={database}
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
