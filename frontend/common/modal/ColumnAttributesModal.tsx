// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import { useEffect, useState } from 'react';

import { termsApi } from '@/api/terms';
import { Icon, IconName } from '@/common/icons';
import { Button } from '@/common/Button';
import { Size, ButtonTheme } from '@/enums/button';
import type { ColumnAttribute } from '@/types/terms';
import type { TableColumn } from '@/types/table';
import NextLink from 'next/link';
import { Hint } from '@/common/Hint';
import { Text } from '@/common/Text';
import { catalogPathFromFocusId } from '@/lib/data/data-catalog-path';
import { TagOverflow } from '@/common/TagOverflow';
import { SkeletonTable } from '@/common/Skeleton';
import { Table, TablePager } from '@/common/Table';
import { usePagination } from '@/hooks/usePagination';
import { Modal } from './Modal';

/** Minimal Term reference — decoupled from any specific page's node/row shape. */
export type ColumnAttributesModalTerm = {
	id: string;
	name: string;
};

type ColumnAttributesModalProps = {
	term: ColumnAttributesModalTerm | null;
	onClose: () => void;
};

/** Generic modal listing a Term's attribute Columns. Reusable from any page that has a term id. */
export const ColumnAttributesModal = ({ term, onClose }: ColumnAttributesModalProps) => {
	const termId = term?.id ?? null;
	const [attributes, setAttributes] = useState<ColumnAttribute[]>([]);
	const [total, setTotal] = useState(0);
	const [loading, setLoading] = useState(false);
	const [error, setError] = useState<string | null>(null);
	const { skip, pageSize, pageRowCount, pagination } = usePagination({
		totalItems: total,
		resetKey: termId,
	});

	useEffect(() => {
		if (termId == null) return undefined;
		let cancelled = false;

		const load = async () => {
			setLoading(true);
			setError(null);
			const response = await termsApi.getColumnAttributes(termId, {
				skip,
				limit: pageSize,
			});
			if (cancelled) return;
			if (response.error) {
				setError(response.message ?? 'Failed to load attribute columns');
			} else {
				setAttributes(response.data ?? []);
				setTotal(response.total ?? 0);
			}
			setLoading(false);
		};

		void load();
		return () => {
			cancelled = true;
		};
	}, [termId, skip, pageSize]);

	const columns: TableColumn<ColumnAttribute>[] = [
		{
			key: 'name',
			header: 'Attribute Name',
			cell: (row) => {
				const column = row.primary_column;
				const href =
					column == null
						? null
						: catalogPathFromFocusId(
								`${column.db_id}|${column.schema_id}|${column.table_id}|${column.id}`,
							);
				return (
					<div className="flex items-center justify-between gap-2">
						<Text text={row.name} fill />
						{href != null && (
							<Hint text={`Open ${column?.column_name ?? row.name}`}>
								<NextLink
									href={href}
									className="flex h-6 w-6 shrink-0 items-center justify-center rounded text-secondary transition-colors hover:bg-action-light-hover hover:text-action-fill dark:hover:bg-action-selected dark:hover:text-action-fill-hover"
									aria-label={`Open ${row.name}`}
								>
									<Icon name={IconName.ExternalLink} className="h-6 w-6" />
								</NextLink>
							</Hint>
						)}
					</div>
				);
			},
			width: 'w-56',
		},
		{
			key: 'description',
			header: 'Description',
			cell: (row) => row.description || '—',
			title: (row) => row.description ?? '',
			truncate: true,
		},
		{
			key: 'datatype',
			header: 'Type',
			width: 'w-32',
			cell: (row) => row.datatype || '—',
			title: (row) => row.datatype ?? '',
			truncate: true,
		},
		{
			key: 'sample_values',
			header: 'Sample Values',
			width: 'w-80',
			className: 'max-w-0 whitespace-nowrap',
			cell: (row) => <TagOverflow tags={row.sample_values ?? []} />,
		},
	];

	return (
		<Modal
			open={term != null}
			onClose={onClose}
			className="w-full max-w-[1100px] overflow-hidden rounded-lg! shadow-[0_6px_12px_var(--color-shadow-key),0_8px_24px_var(--color-shadow-ambient)]!"
		>
			<header className="flex items-center justify-between border-b border-[var(--color-menu-divider)] bg-surface-default px-4 py-3">
				<div className="flex min-w-0 items-center gap-2">
					<Icon name={IconName.Column} className="h-6 w-6 shrink-0 text-body" />
					<h2 className="truncate text-sm font-semibold text-heading">
						Attribute Columns - {term?.name} ({total})
					</h2>
				</div>
				<Button
					theme={ButtonTheme.Icon}
					size={Size.SMALL}
					iconOnly
					type="button"
					onClick={onClose}
					aria-label="Close attribute columns"
				>
					<Icon name={IconName.CloseX} className="h-6 w-6" aria-hidden />
				</Button>
			</header>
			<div className="max-h-[70dvh] overflow-y-auto bg-surface-system p-4">
				{loading ? (
					<div role="status" aria-label="Loading attribute columns">
						<SkeletonTable columns={columns.length} rows={pageRowCount} />
					</div>
				) : error != null ? (
					<p className="text-sm text-error-text">{error}</p>
				) : (
					<Table
						columns={columns}
						rows={attributes}
						rowKey={(row) => row.id}
						emptyMessage="No Attribute Columns"
					/>
				)}
			</div>
			{!loading && error == null && pagination && (
				<footer className="border-t border-[var(--color-menu-divider)] bg-surface-default px-4 py-3">
					<TablePager pagination={pagination} />
				</footer>
			)}
		</Modal>
	);
};
