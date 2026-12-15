// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import { Button } from '@/common/Button';
import { ButtonTheme } from '@/enums/button';
import { useEffect, useMemo, useState } from 'react';

import { EmptyState, NoResults } from '@/common/EmptyState';
import { FilterMenu, type FilterGroup } from '@/common/FilterMenu';
import { InputsSearch } from '@/common/InputsSearch';
import { PageTitle } from '@/common/PageTitle';
import { SortMenu, TOOLBAR_BUTTON } from '@/common/SortMenu';
import { AnalyticsCard } from './AnalyticsCard';
import { ToastVariant } from '@/enums/toast';
import { Icon, IconName } from '@/common/icons';
import { SkeletonBlock, SkeletonTable } from '@/common/Skeleton';
import { SkeletonVariant } from '@/enums/skeleton';
import { Table, TablePager } from '@/common/Table';
import { Toast } from '@/common/Toast';
import { UserAvatar } from '@/common/UserAvatar';
import { initials } from '@/lib/initials';
import { analyticsApi } from '@/api/analytics';
import { formatDate } from '@/common/date';
import { usePagination } from '@/hooks/usePagination';
import type { ConversationAnalytics } from '@/types/analytics';
import type { SortDirection, SortMenuOption } from '@/types/sortMenu';
import type { TableColumn } from '@/types/table';

const CSV_HEADERS = ['Timestamp', 'User', 'Source', 'Question', 'Reasoning', 'SQL'];
const escapeCsv = (value: string) => `"${value.replace(/"/g, '""')}"`;

const downloadRows = (analytics: ConversationAnalytics[]) => {
	const lines = [
		CSV_HEADERS.join(','),
		...analytics.map((row) =>
			[
				formatDate(row.question_timestamp),
				row.user.name || row.user.email,
				row.source ?? '',
				row.question ?? '',
				row.response ?? '',
				row.sql ?? '',
			]
				.map(escapeCsv)
				.join(','),
		),
	];
	const csv = lines.join('\r\n');

	const blob = new Blob([`\uFEFF${csv}`], { type: 'text/csv;charset=utf-8;' });
	const url = URL.createObjectURL(blob);
	const anchor = document.createElement('a');
	anchor.href = url;
	anchor.download = `auto-ontology-analytics-${formatDate(Date.now(), 'YYYY-MM')}.csv`;
	document.body.appendChild(anchor);
	anchor.click();
	anchor.remove();
	URL.revokeObjectURL(url);
};

const COLUMNS: TableColumn<ConversationAnalytics>[] = [
	{
		key: 'question_timestamp',
		header: 'Timestamp',
		width: 'w-44',
		nowrap: true,
		className: 'text-body',
		cell: (row) => formatDate(row.question_timestamp),
	},
	{
		key: 'user',
		header: 'User',
		width: 'w-56',
		nowrap: true,
		truncate: true,
		className: 'text-body',
		// The person's photo (or their initials) beside the name, as the glossary's owner column shows.
		cell: (row) => (
			<span className="flex min-w-0 items-center gap-1">
				<UserAvatar size="md" image={row.user.image}>
					{initials(row.user.name || row.user.email)}
				</UserAvatar>
				<span className="min-w-0 truncate">{row.user.name || row.user.email}</span>
			</span>
		),
		title: (row) => row.user.name || row.user.email,
	},
	{
		key: 'source',
		header: 'Source',
		width: 'w-24',
		nowrap: true,
		className: 'text-body uppercase',
		cell: (row) => row.source ?? '—',
		title: (row) => row.source ?? '',
	},
	{
		key: 'question',
		header: 'Question',
		truncate: true,
		className: 'text-body',
		cell: (row) => row.question,
		title: (row) => row.question ?? '',
	},
	{
		key: 'response',
		header: 'Reasoning',
		truncate: true,
		className: 'text-body',
		cell: (row) => row.response,
		title: (row) => row.response ?? '',
	},
	{
		key: 'sql',
		header: 'SQL',
		truncate: true,
		cell: (row) => row.sql,
		title: (row) => row.sql ?? '',
	},
];

type SortKey = 'timestamp' | 'user' | 'source' | 'question';

const SORT_OPTIONS: SortMenuOption<SortKey>[] = [
	{ key: 'timestamp', label: 'Timestamp' },
	{ key: 'user', label: 'User' },
	{ key: 'source', label: 'Source' },
	{ key: 'question', label: 'Question' },
];

const userLabel = (row: ConversationAnalytics): string => row.user.name || row.user.email;

const sortValue = (row: ConversationAnalytics, key: SortKey): string => {
	switch (key) {
		case 'timestamp':
			return row.question_timestamp;
		case 'user':
			return userLabel(row);
		case 'source':
			return row.source ?? '';
		case 'question':
			return row.question ?? '';
	}
};

type Filters = { users: string[]; sources: string[] };
const EMPTY_FILTERS: Filters = { users: [], sources: [] };

export const AnalyticsView = () => {
	const [rows, setRows] = useState<ConversationAnalytics[]>([]);
	const [total, setTotal] = useState(0);
	const [loading, setLoading] = useState(true);
	const [error, setError] = useState<string | null>(null);
	const [searchQuery, setSearchQuery] = useState('');
	const [filters, setFilters] = useState<Filters>(EMPTY_FILTERS);
	const [sortBy, setSortBy] = useState<SortKey>('timestamp');
	const [direction, setDirection] = useState<SortDirection>('desc');
	// Whether the list has scrolled, which is when the toolbar's divider shows.
	const [scrolled, setScrolled] = useState(false);
	// Cards are the default, as in the glossary; the button beside Sort switches to the table.
	const [cardView, setCardView] = useState(true);

	// The whole report is read once, as the download does, so that search,
	// filters and sorting work across every row and not only the page on screen.
	useEffect(() => {
		let cancelled = false;

		(async () => {
			setLoading(true);
			const res = await analyticsApi.list();
			if (cancelled) return;
			if (res.error) {
				setError(res.message ?? 'Failed to load analytics');
			} else {
				setError(null);
				setRows(res.data ?? []);
				setTotal(res.total);
			}
			setLoading(false);
		})();

		return () => {
			cancelled = true;
		};
	}, []);

	const needle = searchQuery.trim().toLowerCase();
	const visibleRows = useMemo(() => {
		const matches = rows.filter(
			(row) =>
				(needle === '' ||
					[userLabel(row), row.source, row.question, row.response, row.sql].some(
						(field) => (field ?? '').toLowerCase().includes(needle),
					)) &&
				(filters.users.length === 0 || filters.users.includes(row.user.id)) &&
				(filters.sources.length === 0 || filters.sources.includes(row.source ?? '')),
		);
		return [...matches].sort((left, right) => {
			const order = sortValue(left, sortBy).localeCompare(
				sortValue(right, sortBy),
				undefined,
				{
					numeric: true,
					sensitivity: 'base',
				},
			);
			return direction === 'asc' ? order : -order;
		});
	}, [rows, needle, filters, sortBy, direction]);

	const filterGroups = useMemo<FilterGroup[]>(() => {
		// Names are not unique, so users are told apart by account id, and by email
		// in the label when two accounts share a name.
		const accounts = new Map(rows.map((row) => [row.user.id, row.user] as const));
		const nameCounts = new Map<string, number>();
		accounts.forEach((user) => {
			const name = user.name || user.email;
			nameCounts.set(name, (nameCounts.get(name) ?? 0) + 1);
		});
		const userOptions = [...accounts.values()]
			.map((user) => {
				const name = user.name || user.email;
				const label = (nameCounts.get(name) ?? 0) > 1 ? `${name} (${user.email})` : name;
				return { value: user.id, label };
			})
			.sort((left, right) => left.label.localeCompare(right.label));
		const unique = (values: string[]) =>
			[...new Set(values.filter((value) => value !== ''))]
				.sort((left, right) => left.localeCompare(right))
				.map((value) => ({ value, label: value }));
		return [
			{ key: 'users', label: 'User', options: userOptions },
			{
				key: 'sources',
				label: 'Source',
				options: unique(rows.map((row) => row.source ?? '')),
			},
		];
	}, [rows]);

	const filtering = needle !== '' || filters.users.length > 0 || filters.sources.length > 0;
	const { skip, pageSize, pagination } = usePagination({
		totalItems: visibleRows.length,
		resetKey: `${needle}|${filters.users.join()}|${filters.sources.join()}|${sortBy}|${direction}`,
	});
	const pageRows = visibleRows.slice(skip, skip + pageSize);

	return (
		<div className="flex h-full w-full flex-col bg-surface-default dark:bg-surface-system">
			{/* The toolbar stays put while the table scrolls beneath it. */}
			{!loading && total > 0 && (
				<div
					className={`sticky top-0 z-10 shrink-0 border-b bg-surface-system px-10 pt-10 ${scrolled ? 'border-divider' : 'border-transparent'}`}
				>
					<PageTitle icon={IconName.ChartLine} className="mb-5">
						Analytics
					</PageTitle>
					<div className="mb-5 flex items-center gap-2">
						<InputsSearch
							value={searchQuery}
							onChange={setSearchQuery}
							placeholder="Search Analytics…"
							aria-label="Search analytics"
							className="min-w-0 flex-1"
						/>
						<div className="flex shrink-0 items-center gap-2">
							<FilterMenu
								groups={filterGroups}
								selected={filters}
								onChange={(key, values) =>
									setFilters((current) => ({ ...current, [key]: values }))
								}
								onReset={() => setFilters(EMPTY_FILTERS)}
							/>
							<SortMenu
								bordered
								options={SORT_OPTIONS}
								sortBy={sortBy}
								direction={direction}
								onChange={(nextSortBy, nextDirection) => {
									setSortBy(nextSortBy);
									setDirection(nextDirection);
								}}
							/>
							<button
								type="button"
								onClick={() => setCardView((current) => !current)}
								aria-label={
									cardView ? 'Switch to table view' : 'Switch to card view'
								}
								className={`inline-flex items-center justify-center transition-colors ${TOOLBAR_BUTTON}`}
							>
								<Icon
									name={cardView ? IconName.ViewList : IconName.ViewCard}
									className="h-6 w-6"
								/>
							</button>
							{/* "Green Outline" from the design system's Buttons page. */}
							<Button
								theme={ButtonTheme.Outline}
								iconPosition="left"
								disabled={visibleRows.length === 0}
								onClick={() => downloadRows(visibleRows)}
							>
								<Icon name={IconName.Download} className="h-6 w-6" />
								Download
							</Button>
						</div>
					</div>
				</div>
			)}

			<div
				className="flex min-h-0 flex-1 flex-col overflow-y-auto bg-surface-system px-10 pt-0 pb-10"
				onScroll={(event) => setScrolled(event.currentTarget.scrollTop > 0)}
			>
				{loading && (
					// The toolbar above only appears once there are rows, so the title, search row and
					// table are all drawn here, in the places they will land.
					<div role="status" aria-label="Loading analytics" className="pt-10">
						<div aria-hidden className="mb-5 flex h-9 items-center gap-3">
							<SkeletonBlock
								onPage
								variant={SkeletonVariant.CIRCLE}
								className="h-6 w-6 shrink-0"
							/>
							<SkeletonBlock onPage className="h-6 w-28" />
						</div>
						<div aria-hidden className="mb-5 flex items-center gap-2">
							<SkeletonBlock
								onPage
								variant={SkeletonVariant.RECTANGLE}
								className="h-9 min-w-0 flex-1"
							/>
							<SkeletonBlock
								onPage
								variant={SkeletonVariant.RECTANGLE}
								className="h-9 w-9 shrink-0"
							/>
							<SkeletonBlock
								onPage
								variant={SkeletonVariant.RECTANGLE}
								className="h-9 w-[116px] shrink-0"
							/>
						</div>
						<SkeletonTable columns={6} rows={10} />
					</div>
				)}

				{!loading && error == null && total === 0 && (
					<EmptyState
						icon={IconName.ChartLine}
						title="No Analytics Recorded Yet"
						description="Analytics are captured automatically when you send messages in a conversation."
					/>
				)}

				{!loading &&
					error == null &&
					total > 0 &&
					visibleRows.length === 0 &&
					filtering && <NoResults message="No Analytics Match The Search Or Filters" />}

				{!loading && error == null && pageRows.length > 0 && cardView && (
					<ul className="flex flex-col gap-4 pt-1">
						{pageRows.map((row) => (
							<AnalyticsCard key={row.id} row={row} />
						))}
					</ul>
				)}

				{!loading && error == null && pageRows.length > 0 && !cardView && (
					<Table columns={COLUMNS} rows={pageRows} rowKey={(row) => row.id} />
				)}

				{/* Under the table, as in the glossary's table view, and at the foot of the page when the rows leave room. */}
				{!loading && error == null && pageRows.length > 0 && (
					<TablePager pagination={pagination} className="mt-auto pt-4" />
				)}
			</div>

			<Toast
				open={error !== null}
				message={error ?? ''}
				title="Couldn't load analytics"
				variant={ToastVariant.Error}
				onClose={() => setError(null)}
			/>
		</div>
	);
};
