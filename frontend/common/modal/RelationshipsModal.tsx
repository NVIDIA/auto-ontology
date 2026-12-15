// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import { useEffect, useState } from 'react';
import NextLink from 'next/link';

import { explorationApi } from '@/api/exploration';
import { catalogNodeInfo } from '@/components/dataPage/catalog-node-utils';
import { ExplorationLayer } from '@/enums/exploration';
import { catalogPathFromFocusId } from '@/lib/data/data-catalog-path';
import type { ExplorationNode } from '@/types/exploration';
import type { TableColumn } from '@/types/table';
import { Icon, IconName } from '@/common/icons';
import { Button } from '@/common/Button';
import { Text } from '@/common/Text';
import { Hint } from '@/common/Hint';
import { Size, ButtonTheme } from '@/enums/button';
import { SkeletonTable } from '@/common/Skeleton';
import { Table, TablePager } from '@/common/Table';
import { usePagination } from '@/hooks/usePagination';
import { Modal } from './Modal';

type RelationshipsModalProps = {
	node: ExplorationNode | null;
	onClose: () => void;
	/** A press outside the docked pop-up, when that should do more than close it. */
	onOutsidePress?: () => void;
	onFocus: (nodeId: string) => void;
	focusableNodeIds: ReadonlySet<string>;
};

/**
 * Destination of a row's external link, or `null` when there is nowhere to go.
 *
 * A related table is listed even when no Database/Schema sits above it (see
 * `_data_related_tables_match` in auto_ontology/dal/exploration.py — requiring the
 * catalog path there would make the list shorter than the node's degree on
 * the graph). The `/data` page addresses a table by its full
 * `dbId|schemaId|tableId` path, so such a row has no address to link to.
 */
const nodeHref = (row: ExplorationNode): string | null => {
	if (row.layer === ExplorationLayer.Semantic) {
		return `/terms?focus=${encodeURIComponent(row.id)}`;
	}
	if (!row.databaseId || !row.schemaId) return null;
	return catalogPathFromFocusId(`${row.databaseId}|${row.schemaId}|${row.id}`);
};

/** Related-entities modal shared by both Exploration layers (Terms and Tables/Views). */
export const RelationshipsModal = ({
	node,
	onClose,
	onOutsidePress,
	onFocus,
	focusableNodeIds,
}: RelationshipsModalProps) => {
	const nodeId = node?.id ?? null;
	const [rows, setRows] = useState<ExplorationNode[]>([]);
	const [total, setTotal] = useState(0);
	const [loading, setLoading] = useState(false);
	const [error, setError] = useState<string | null>(null);
	const { skip, pageSize, pageRowCount, pagination } = usePagination({
		totalItems: total,
		resetKey: nodeId,
	});

	useEffect(() => {
		if (node == null) return undefined;
		let cancelled = false;

		const load = async () => {
			setLoading(true);
			setError(null);
			const response = await explorationApi.getRelatedNodes(node.id, node.layer, {
				skip,
				limit: pageSize,
			});
			if (cancelled) return;
			if (response.error) {
				setError(response.message ?? 'Failed to load related entities');
			} else {
				setRows(response.data ?? []);
				setTotal(response.total ?? 0);
			}
			setLoading(false);
		};

		void load();
		return () => {
			cancelled = true;
		};
	}, [node, pageSize, skip]);

	const columns: TableColumn<ExplorationNode>[] = [
		{
			key: 'type',
			header: 'Type',
			width: 'w-16',
			cell: (row) => {
				const typeLabel =
					row.layer === ExplorationLayer.Semantic
						? 'Term'
						: catalogNodeInfo[row.nodeType].title;
				return (
					<Hint text={typeLabel}>
						<span className="inline-flex" aria-label={typeLabel}>
							<Icon
								name={
									row.layer === ExplorationLayer.Semantic
										? IconName.Terms
										: catalogNodeInfo[row.nodeType].icon
								}
								className={`h-6 w-6 ${
									row.layer === ExplorationLayer.Semantic
										? 'text-objv-term'
										: 'text-body'
								}`}
							/>
						</span>
					</Hint>
				);
			},
		},
		{
			key: 'name',
			header: 'Name',
			cell: (row) => {
				const href = nodeHref(row);
				return (
					<div className="flex items-center justify-between gap-2">
						<Text text={row.name} fill />
						{href == null ? (
							<Hint text={`${row.name} has no catalog location to open`}>
								<span className="flex h-6 w-6 shrink-0 items-center justify-center rounded text-disabled">
									<Icon name={IconName.ExternalLink} className="h-6 w-6" />
								</span>
							</Hint>
						) : (
							<Hint text={`Go to ${row.name}`}>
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
		},
		{
			key: 'relationships',
			header: 'Relationships',
			width: 'w-32',
			headerClassName: 'text-center!',
			className: 'text-center',
			cell: (row) => row.relationshipCount,
		},
		{
			key: 'focus',
			header: 'Focus on graph',
			width: 'w-36',
			headerClassName: 'px-0! text-center!',
			className: 'px-0! text-center',
			cell: (row) => {
				// The graph is capped at a fixed number of nodes, so a related
				// entity can exist without being drawn — there is nothing on the
				// canvas to focus in that case.
				const focusable = focusableNodeIds.has(row.id);
				return (
					<Hint
						text={
							focusable
								? `Focus ${row.name} on the graph`
								: `${row.name} is not shown on the current graph`
						}
					>
						{/* A disabled button gets no pointer events, so the span carries the hint. */}
						<span className="flex justify-center">
							<Button
								theme={ButtonTheme.IconNeutral}
								size={Size.SMALL}
								iconOnly
								type="button"
								onClick={() => onFocus(row.id)}
								disabled={!focusable}
								aria-label={`Focus ${row.name} on the graph`}
							>
								<Icon name={IconName.Focus} className="h-6 w-6" />
							</Button>
						</span>
					</Hint>
				);
			},
		},
	];

	// Named for what the layer relates: terms, or tables and views.
	const related = node?.layer === ExplorationLayer.Semantic ? 'Related Terms' : 'Related Tables';
	return (
		<Modal
			docked
			open={node != null}
			onClose={onClose}
			onOutsidePress={onOutsidePress}
			className="w-full max-w-[1100px] overflow-hidden rounded-lg! shadow-[0_6px_12px_var(--color-shadow-key),0_8px_24px_var(--color-shadow-ambient)]!"
		>
			<header className="flex items-center justify-between border-b border-[var(--color-menu-divider)] bg-surface-default px-4 py-3">
				<div className="flex min-w-0 items-center gap-2">
					<Icon name={IconName.Connection} className="h-6 w-6 shrink-0 text-body" />
					<h2 className="truncate text-sm font-semibold text-heading">
						{related} - {node?.name} ({total})
					</h2>
				</div>
				<Button
					theme={ButtonTheme.Icon}
					size={Size.SMALL}
					iconOnly
					type="button"
					onClick={onClose}
					aria-label={`Close ${related.toLowerCase()}`}
				>
					<Icon name={IconName.CloseX} className="h-6 w-6" aria-hidden />
				</Button>
			</header>
			<div className="max-h-[45dvh] overflow-y-auto bg-surface-system p-4">
				{loading ? (
					<div role="status" aria-label={`Loading ${related.toLowerCase()}`}>
						<SkeletonTable columns={columns.length} rows={pageRowCount} />
					</div>
				) : error != null ? (
					<p className="text-sm text-error-text">{error}</p>
				) : (
					<Table
						columns={columns}
						rows={rows}
						rowKey={(row) => row.id}
						emptyMessage={`No ${related}`}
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
