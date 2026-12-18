// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import { HighlightedSql } from '@/common/HighlightedSql';
import { useEffect, useState } from 'react';
import NextLink from 'next/link';

import { datasources } from '@/api/datasources';
import { termsApi } from '@/api/terms';
import { CertificationBadge } from '@/common/CertificationBadge';
import { TagOverflow } from '@/common/TagOverflow';
import type { CertificationStatus } from '@/enums/certification';
import type { TagChip } from '@/types/tags';
import { explorationApi } from '@/api/exploration';
import { Icon, IconName } from '@/common/icons';
import { Button, CopyButton } from '@/common/Button';
import { Hint } from '@/common/Hint';
import { EmptyState } from '@/common/EmptyState';
import { Size, ButtonTheme } from '@/enums/button';
import { EmptyStateVariant } from '@/enums/emptyState';
import { catalogPathFromFocusId } from '@/lib/data/data-catalog-path';
import type { Column } from '@/types/datasources';
import type { TableExplorationDetails } from '@/types/exploration';
import type { TableColumn } from '@/types/table';
import { SkeletonSqlBlocks, SkeletonTable } from '@/common/Skeleton';
import { Table, TablePager } from '@/common/Table';
import { usePagination } from '@/hooks/usePagination';
import { type SemanticFkRow, semanticFkRows } from '@/lib/semanticFk';
import { Modal } from './Modal';

const QUERIES_PAGE_SIZE = 1;

export type DataDetailsType = 'columns' | 'queries' | 'terms' | 'semanticFks';

/** The server lists at most this many semantic FKs for one table (`_MAX_TABLE_SEMANTIC_FKS`). */
const SEMANTIC_FKS_CAP = 100;

/** Minimal data-object reference — decoupled from any specific page's node shape. */
export type DataDetailsModalTarget = {
	id: string;
	name: string;
	databaseId: string;
	schemaId: string;
};

type DataDetailsModalProps = {
	target: DataDetailsModalTarget | null;
	type: DataDetailsType | null;
	onClose: () => void;
};

/** Generic modal for a Table/View's columns, SQL queries, related Terms, or semantic FKs. */
export const DataDetailsModal = ({ target, type, onClose }: DataDetailsModalProps) => {
	const [columns, setColumns] = useState<Column[]>([]);
	const [details, setDetails] = useState<TableExplorationDetails>({
		queries: [],
		terms: [],
		terms_total: 0,
		semantic_fks: [],
	});
	const [columnsTotal, setColumnsTotal] = useState(0);
	// Certification and tags of the listed Terms, which the exploration details do not carry.
	const [termMeta, setTermMeta] = useState<
		Record<string, { certification: CertificationStatus; tags: TagChip[] }>
	>({});
	const [loading, setLoading] = useState(false);
	const [error, setError] = useState<string | null>(null);
	// Columns are read a page at a time, so `columns` already holds one page.
	const columnsPage = usePagination({
		totalItems: columnsTotal,
		resetKey: target?.id ?? null,
	});
	const { skip: columnsSkip, pageSize: columnsPageSize } = columnsPage;
	// Terms are read from the server one page at a time.
	const termsPage = usePagination({
		totalItems: details.terms_total,
		resetKey: target?.id ?? null,
	});

	// Queries come back whole, so they are paged here, one card to a page.
	const queriesPage = usePagination({
		totalItems: details.queries.length,
		pageSize: QUERIES_PAGE_SIZE,
		resetKey: target?.id ?? null,
	});

	useEffect(() => {
		if (target == null || type !== 'columns') return undefined;
		let cancelled = false;

		const load = async () => {
			setLoading(true);
			setError(null);
			const response = await datasources.getColumnsForTable(target.id, {
				skip: columnsSkip,
				limit: columnsPageSize,
			});
			if (cancelled) return;
			if (response.error) {
				setError(response.message ?? 'Failed to load columns');
			} else {
				setColumns(response.data ?? []);
				setColumnsTotal(response.total ?? 0);
			}
			setLoading(false);
		};

		void load();
		return () => {
			cancelled = true;
		};
	}, [target, type, columnsSkip, columnsPageSize]);

	useEffect(() => {
		if (target == null || type == null || type === 'columns') return undefined;
		let cancelled = false;

		const load = async () => {
			setLoading(true);
			setError(null);
			const response = await explorationApi.getTableExplorationDetails(target.id, {
				skip: termsPage.skip,
				limit: termsPage.pageSize,
			});
			if (cancelled) return;
			if (response.error) {
				setError(response.message ?? 'Failed to load details');
			} else {
				setDetails(response.data);
			}
			setLoading(false);
		};

		void load();
		return () => {
			cancelled = true;
		};
	}, [type, target, termsPage.skip, termsPage.pageSize]);

	// Term certification and tags are read afresh each time the pop-up opens, so a change
	// made meanwhile shows when it is reopened.
	const isOpen = target != null && type != null;
	const [wasOpen, setWasOpen] = useState(isOpen);
	if (wasOpen !== isOpen) {
		setWasOpen(isOpen);
		if (!isOpen) setTermMeta({});
	}

	useEffect(() => {
		if (type !== 'terms') return undefined;
		const missing = details.terms.filter((term) => termMeta[term.id] == null);
		if (missing.length === 0) return undefined;
		let cancelled = false;
		void Promise.all(missing.map((term) => termsApi.get(term.id))).then((responses) => {
			if (cancelled) return;
			const next: typeof termMeta = {};
			responses.forEach((response, index) => {
				if (response.error || !response.data) return;
				next[missing[index].id] = {
					certification: response.data.certification,
					tags: response.data.tags ?? [],
				};
			});
			// Nothing new (every read failed) leaves the state alone, so the effect cannot loop.
			if (Object.keys(next).length > 0) setTermMeta((current) => ({ ...current, ...next }));
		});
		return () => {
			cancelled = true;
		};
	}, [type, details.terms, termMeta]);

	const title =
		type === 'columns'
			? 'Columns'
			: type === 'queries'
				? 'SQL Queries'
				: type === 'semanticFks'
					? 'Semantic FKs'
					: 'Terms';

	const fkRows: SemanticFkRow[] =
		target == null ? [] : semanticFkRows(target.id, details.semantic_fks ?? []);

	const titleCount =
		type === 'columns'
			? columnsTotal
			: type === 'queries'
				? details.queries.length
				: type === 'semanticFks'
					? fkRows.length
					: details.terms_total;

	const tableColumns: TableColumn<Column>[] = [
		{
			key: 'column',
			header: 'Name',
			cell: (row) => row.column_name,
			title: (row) => row.column_name,
			truncate: true,
		},
		{
			key: 'link',
			header: '',
			width: 'w-14',
			headerClassName: 'px-0!',
			className: 'px-0! text-center',
			cell: (row) =>
				target != null ? (
					<div className="flex justify-center">
						<Hint text={`Go to ${row.column_name}`}>
							<NextLink
								href={catalogPathFromFocusId(
									`${target.databaseId}|${target.schemaId}|${target.id}|${row.id}`,
								)}
								className="flex h-6 w-6 items-center justify-center rounded text-secondary transition-colors hover:bg-action-light-hover hover:text-action-fill dark:hover:bg-action-selected dark:hover:text-action-fill-hover"
								aria-label={`Open ${row.column_name} in Data`}
							>
								<Icon name={IconName.ExternalLink} className="h-6 w-6" />
							</NextLink>
						</Hint>
					</div>
				) : null,
		},
	];

	const termTableColumns: TableColumn<TableExplorationDetails['terms'][number]>[] = [
		{ key: 'name', header: 'Term', width: 'w-48', cell: (row) => row.name },
		{
			key: 'description',
			header: 'Description',
			cell: (row) => row.description || 'No Description',
			title: (row) => row.description ?? '',
			truncate: true,
		},
		{
			key: 'certification',
			header: 'Certification',
			width: 'w-32',
			headerClassName: 'text-center',
			className: 'text-center',
			cell: (row) => {
				const meta = termMeta[row.id];
				return meta == null ? null : (
					<CertificationBadge status={meta.certification} iconOnly focusable={false} />
				);
			},
		},
		{
			key: 'tags',
			header: 'Tags',
			width: 'w-64',
			className: 'max-w-0 whitespace-nowrap',
			cell: (row) => (
				<TagOverflow tags={(termMeta[row.id]?.tags ?? []).map((tag) => tag.name)} />
			),
		},
		{
			key: 'link',
			header: '',
			width: 'w-14',
			headerClassName: 'px-0!',
			className: 'px-0! text-center',
			cell: (row) => (
				<div className="flex justify-center">
					<Hint text={`Go to ${row.name}`}>
						<NextLink
							href={`/terms?focus=${encodeURIComponent(row.id)}`}
							className="flex h-6 w-6 items-center justify-center rounded text-secondary transition-colors hover:bg-action-light-hover hover:text-action-fill dark:hover:bg-action-selected dark:hover:text-action-fill-hover"
							aria-label={`Open ${row.name} term`}
						>
							<Icon name={IconName.ExternalLink} className="h-6 w-6" />
						</NextLink>
					</Hint>
				</div>
			),
		},
	];

	const semanticFkColumns: TableColumn<SemanticFkRow>[] = [
		{
			key: 'direction',
			header: '',
			width: 'w-10',
			headerClassName: 'px-0!',
			className: 'px-0! text-center',
			cell: (row) => (
				<Hint
					text={
						row.direction === 'outgoing'
							? 'References another column'
							: 'Referenced by another column'
					}
				>
					<span aria-label={row.direction === 'outgoing' ? 'Outgoing' : 'Incoming'}>
						{row.direction === 'outgoing' ? '→' : '←'}
					</span>
				</Hint>
			),
		},
		{
			key: 'link',
			header: 'Columns',
			cell: (row) => (
				<span>
					<span className="font-medium text-heading">{row.here}</span>
					{row.direction === 'outgoing' ? ' → ' : ' ← '}
					{row.there}
					{!row.usedInJoinPaths && (
						<span className="ml-2 text-xs text-secondary">
							(not used in join paths)
						</span>
					)}
					{row.rationale != null && (
						<span className="mt-0.5 block text-xs text-secondary">{row.rationale}</span>
					)}
				</span>
			),
			title: (row) => `${row.here} ${row.direction === 'outgoing' ? '→' : '←'} ${row.there}`,
		},
		{
			key: 'method',
			header: 'Method',
			width: 'w-40',
			cell: (row) => (
				<Hint text={row.methodHint}>
					<code className="rounded bg-surface-code px-1.5 py-0.5 text-xs text-action-text">
						{row.method}
					</code>
				</Hint>
			),
		},
		{
			key: 'backed',
			header: 'Data',
			width: 'w-28',
			cell: (row) =>
				row.dataBacked ? (
					<span className="rounded px-1.5 py-0.5 text-xs bg-success-bg text-success">
						Verified
					</span>
				) : (
					<Hint text="The data does not back this edge; join routes over it are marked unverified.">
						<span className="rounded px-1.5 py-0.5 text-xs bg-warning-bg text-warning">
							Unverified
						</span>
					</Hint>
				),
		},
		{
			key: 'containment',
			header: 'Containment',
			width: 'w-28',
			headerClassName: 'text-right',
			className: 'text-right tabular-nums',
			cell: (row) => row.containment,
		},
		{
			key: 'distance',
			header: 'Distance',
			width: 'w-24',
			headerClassName: 'text-right',
			className: 'text-right tabular-nums',
			cell: (row) => row.distance,
		},
		{
			key: 'join',
			header: 'Join returns rows',
			width: 'w-36',
			headerClassName: 'text-center',
			className: 'text-center',
			cell: (row) => row.joinVerified,
		},
	];

	const renderTable = () => {
		if (type === 'semanticFks') {
			return (
				<>
					<Table
						columns={semanticFkColumns}
						rows={fkRows}
						rowKey={(row) => row.key}
						emptyMessage="No Semantic FKs"
					/>
					{fkRows.length >= SEMANTIC_FKS_CAP && (
						<p className="mt-2 text-xs text-secondary">
							Showing the first {SEMANTIC_FKS_CAP}, outgoing first.
						</p>
					)}
				</>
			);
		}

		if (type === 'columns') {
			return (
				<Table
					columns={tableColumns}
					rows={columns}
					rowKey={(row) => row.id}
					emptyMessage="No Columns"
				/>
			);
		}

		if (type === 'queries') {
			if (details.queries.length === 0) {
				return <EmptyState variant={EmptyStateVariant.Inline} title="No SQL Queries" />;
			}
			// As in the SQL Attributes pop-up: each query is a card with its SQL in a code
			// block and a copy button. The app has no usage or last-queried data for a query.
			return (
				<ul className="space-y-4">
					{details.queries
						.slice(queriesPage.skip, queriesPage.skip + queriesPage.pageSize)
						.map((query, offset) => {
							const index = queriesPage.skip + offset;
							return (
								<li
									key={query.id || index}
									className="rounded-lg border border-divider bg-surface-default p-3"
								>
									<div className="flex items-center justify-between gap-2">
										<h3 className="min-w-0 truncate text-sm font-semibold text-heading">
											Query {index + 1}
										</h3>
										<CopyButton
											className="rounded! border-0! p-0! opacity-100!"
											text={query.sql}
										/>
									</div>
									<pre className="mt-2 rounded-lg bg-surface-code p-3 text-sm whitespace-pre-wrap wrap-anywhere text-action-text">
										<code>
											<HighlightedSql code={query.sql} />
										</code>
									</pre>
								</li>
							);
						})}
				</ul>
			);
		}

		return (
			<Table
				columns={termTableColumns}
				rows={details.terms}
				rowKey={(row) => row.id}
				emptyMessage="No Terms"
			/>
		);
	};

	// Queries arrive as a list of SQL cards, the other two tabs as a table, so
	// the placeholder follows whichever one is about to appear.
	const renderSkeleton = () => {
		if (type === 'queries') return <SkeletonSqlBlocks />;
		if (type === 'semanticFks')
			return <SkeletonTable columns={semanticFkColumns.length} rows={5} />;
		return type === 'columns' ? (
			<SkeletonTable columns={tableColumns.length} rows={columnsPage.pageRowCount} />
		) : (
			<SkeletonTable columns={termTableColumns.length} rows={termsPage.pageRowCount} />
		);
	};

	const footerPagination =
		type === 'columns'
			? columnsPage.pagination
			: type === 'terms'
				? termsPage.pagination
				: type === 'queries' && details.queries.length > 0
					? queriesPage.pagination
					: null;

	return (
		<Modal
			open={target != null && type != null}
			onClose={onClose}
			className={`w-full ${type === 'queries' ? 'max-w-2xl' : 'max-w-[1100px]'} overflow-hidden rounded-lg! shadow-[0_6px_12px_var(--color-shadow-key),0_8px_24px_var(--color-shadow-ambient)]!`}
		>
			<header className="flex items-center justify-between border-b border-[var(--color-menu-divider)] bg-surface-default px-4 py-3">
				<div className="flex min-w-0 items-center gap-2">
					<Icon
						name={
							type === 'columns'
								? IconName.Column
								: type === 'terms'
									? IconName.Terms
									: type === 'semanticFks'
										? IconName.Connection
										: IconName.CodeBracket
						}
						className="h-6 w-6 shrink-0 text-body"
					/>
					<h2 className="truncate text-sm font-semibold text-heading">
						{title} - {target?.name} ({titleCount})
					</h2>
				</div>
				<Button
					theme={ButtonTheme.Icon}
					size={Size.SMALL}
					iconOnly
					type="button"
					onClick={onClose}
					aria-label={`Close ${title}`}
				>
					<Icon name={IconName.CloseX} className="h-6 w-6" aria-hidden />
				</Button>
			</header>
			<div className="max-h-[70dvh] overflow-y-auto bg-surface-system p-4">
				{loading ? (
					<div role="status" aria-label={`Loading ${title}`}>
						{renderSkeleton()}
					</div>
				) : error != null ? (
					<p className="text-sm text-error-text">{error}</p>
				) : (
					renderTable()
				)}
			</div>
			{!loading && error == null && footerPagination != null && (
				<footer className="border-t border-[var(--color-menu-divider)] bg-surface-default px-4 py-3">
					<TablePager pagination={footerPagination} />
				</footer>
			)}
		</Modal>
	);
};
