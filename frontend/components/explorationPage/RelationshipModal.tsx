// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import { useEffect, useRef, useState } from 'react';
import NextLink from 'next/link';

import { Button } from '@/common/Button';
import { Hint } from '@/common/Hint';
import { EmptyState } from '@/common/EmptyState';
import { Icon, IconName } from '@/common/icons';
import { Table } from '@/common/Table';
import { Text } from '@/common/Text';
import { Size, ButtonTheme } from '@/enums/button';
import { catalogPathFromFocusId } from '@/lib/data/data-catalog-path';
import { EmptyStateVariant } from '@/enums/emptyState';
import type { TableColumn } from '@/types/table';
import type {
	ExplorationLinkPathHopDto,
	ExplorationLinkPathNodeDto,
	ExpansionEntity,
} from '@/types/exploration';

// A path hop's node is always a Term, Table, Column or ColumnAttribute.
const NODE_ICON: Record<string, IconName> = {
	term: IconName.Terms,
	table: IconName.Table,
	column: IconName.Column,
	columnAttribute: IconName.Attributes,
};

const NODE_LABEL: Record<string, string> = {
	term: 'Term',
	table: 'Table',
	column: 'Column',
	columnAttribute: 'Column Attribute',
};

/** The page a hop's node lives on; a column attribute opens on its Term's page. */
const nodeHref = (
	node: ExplorationLinkPathNodeDto,
	hops: ExplorationLinkPathHopDto[] = [],
): string | null => {
	if (node.type === 'columnAttribute') {
		// An attribute is opened on the Term it is a property of, which the path names.
		const owner = hops.find((hop) => hop.source.id === node.id && hop.target.type === 'term');
		return owner == null
			? null
			: `/terms?focus=${encodeURIComponent(owner.target.id)}&colAttr=${encodeURIComponent(node.id)}`;
	}
	if (node.type === 'term') return `/terms?focus=${encodeURIComponent(node.id)}`;
	if (node.type === 'table' && node.database_id != null && node.schema_id != null) {
		return catalogPathFromFocusId(`${node.database_id}|${node.schema_id}|${node.id}`);
	}
	if (
		node.type === 'column' &&
		node.database_id != null &&
		node.schema_id != null &&
		node.table_id != null
	) {
		return catalogPathFromFocusId(
			`${node.database_id}|${node.schema_id}|${node.table_id}|${node.id}`,
		);
	}
	return null;
};

const NodeCell = ({
	node,
	hops,
}: {
	node: ExplorationLinkPathNodeDto;
	hops: ExplorationLinkPathHopDto[];
}) => {
	const name = node.name ?? node.id;
	const href = nodeHref(node, hops);
	return (
		<div className="flex items-center justify-between gap-2">
			<div className="flex min-w-0 flex-1 items-center gap-2">
				<Icon
					name={NODE_ICON[node.type] ?? IconName.Connection}
					className={`h-6 w-6 shrink-0 ${node.type === 'term' ? 'text-objv-term' : 'text-body'}`}
					aria-label={NODE_LABEL[node.type] ?? node.type}
				/>
				<Text text={name} fill />
			</div>
			{href == null ? (
				<Hint text={`${name} has no page to go to`}>
					<span className="flex h-6 w-6 shrink-0 items-center justify-center rounded text-disabled">
						<Icon name={IconName.ExternalLink} className="h-6 w-6" />
					</span>
				</Hint>
			) : (
				<Hint text={`Go to ${name}`}>
					<NextLink
						href={href}
						className="flex h-6 w-6 shrink-0 items-center justify-center rounded text-secondary transition-colors hover:bg-action-light-hover hover:text-action-fill dark:hover:bg-action-selected dark:hover:text-action-fill-hover"
						aria-label={`Go to ${name}`}
					>
						<Icon name={IconName.ExternalLink} className="h-6 w-6" />
					</NextLink>
				</Hint>
			)}
		</div>
	);
};

const columnsFor = (
	hops: ExplorationLinkPathHopDto[],
): TableColumn<ExplorationLinkPathHopDto>[] => [
	{
		key: 'source',
		header: 'From',
		cell: (hop) => <NodeCell node={hop.source} hops={hops} />,
		className: 'max-w-0',
	},
	{
		key: 'relationship',
		header: 'Relationship',
		width: 'w-56',
		cell: (hop) => (
			<span className="inline-flex h-6 items-center rounded-lg bg-surface-header px-2 text-sm text-body">
				{hop.relationship}
			</span>
		),
	},
	{
		key: 'target',
		header: 'To',
		cell: (hop) => <NodeCell node={hop.target} hops={hops} />,
		className: 'max-w-0',
	},
];

// Each hop node follows the design system's "System Button Wrap" holding a System Tag icon: an
// circle of the object colour at 20% with no white gap (and a drop shadow when it links), the darker object colour
// on the icon.
const NODE_TINT: Record<string, string> = {
	term: 'border-obj-term/20 bg-obj-term/20 text-objv-term',
	table: 'border-obj-table/20 bg-obj-table/20 text-objv-table',
	column: 'border-obj-column/20 bg-obj-column/20 text-objv-column',
	columnAttribute: 'border-obj-visualization/20 bg-obj-visualization/20 text-objv-visualization',
};

/** One node of the path: its ring and name, linking to its page when it has one. */
const DiagramNode = ({
	node,
	hops,
}: {
	node: ExplorationLinkPathNodeDto;
	hops: ExplorationLinkPathHopDto[];
}) => {
	const name = node.name ?? node.id;
	const href = nodeHref(node, hops);
	const shape = node.type === 'table' ? 'rounded-lg' : 'rounded-full';
	const content = (
		<>
			<span
				className={`flex h-9 w-9 items-center justify-center overflow-hidden bg-surface-default transition-colors ${shape} ${
					href == null ? '' : 'shadow-backdrop group-hover/node:shadow-menu'
				}`}
			>
				<span
					className={`flex h-full w-full items-center justify-center border-2 ${shape} ${
						href == null
							? 'border-surface-header bg-surface-header text-divider-strong'
							: (NODE_TINT[node.type] ??
								'border-surface-header bg-surface-header text-divider-strong')
					}`}
				>
					<Icon
						name={NODE_ICON[node.type] ?? IconName.Connection}
						className="h-6 w-6 shrink-0"
						aria-label={NODE_LABEL[node.type] ?? node.type}
					/>
				</span>
			</span>
			<span
				className={`w-full truncate text-center text-xs ${href == null ? 'text-secondary' : 'text-body'}`}
			>
				{name}
			</span>
		</>
	);
	const className = 'group/node flex w-24 flex-col items-center gap-1 rounded-lg';
	return href == null ? (
		<div className={className}>{content}</div>
	) : (
		<Hint text={`Go to ${name}`}>
			<NextLink
				href={href}
				className={`${className} cursor-pointer focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-action-fill`}
				aria-label={`Go to ${name}`}
			>
				{content}
			</NextLink>
		</Hint>
	);
};

/** The chain of nodes and relationships behind the line, drawn as a small graph. */
export const RelationshipDiagram = ({ hops }: { hops: ExplorationLinkPathHopDto[] }) => {
	const nodes = [hops[0].source, ...hops.map((hop) => hop.target)];
	return (
		<section
			aria-label="Relationship path"
			className="overflow-x-auto rounded-lg border border-divider bg-surface-default p-4"
		>
			<ol className="mx-auto flex w-max min-w-full items-start justify-center">
				{nodes.map((node, index) => (
					<li key={`${node.id}:${index}`} className="flex items-start">
						<DiagramNode node={node} hops={hops} />
						{index < hops.length && (
							<div className="flex w-32 flex-col items-center pt-0.5">
								<span className="max-w-full truncate px-1 text-[11px] leading-4 text-secondary">
									{hops[index].relationship}
								</span>
								<span className="h-px w-full bg-divider" aria-hidden />
							</div>
						)}
					</li>
				))}
			</ol>
		</section>
	);
};

type RelationshipModalProps = {
	/** The clicked Term↔Term edge as a `connection` entity; null keeps the dialog closed. */
	entity: ExpansionEntity | null;
	/** The hop lookup failed, as opposed to succeeding with no hops. */
	failed?: boolean;
	onRetry?: () => void;
	onClose: () => void;
};

/**
 * What lies behind a line between two Terms in the Semantic layer: the relationship
 * type(s) on the line itself and the real chain of hops that connects the two.
 */
export const RelationshipModal = ({
	entity,
	failed = false,
	onRetry,
	onClose,
}: RelationshipModalProps) => {
	const [collapsed, setCollapsed] = useState(false);
	const hops = entity?.connectionHops;
	const types = entity?.relationshipTypes ?? [];

	// A docked card, not a modal: the graph stays live behind it, spotlighting the two terms and the
	// line, like the "Showing info on this …" window of a node.
	const cardRef = useRef<HTMLElement>(null);
	useEffect(() => {
		if (entity == null) return;
		const onKeyDown = (event: KeyboardEvent) => {
			if (event.key === 'Escape') onClose();
		};
		// It stays until its X or a press anywhere outside it.
		const onPointerDown = (event: PointerEvent) => {
			const card = cardRef.current;
			if (card != null && event.target instanceof Node && card.contains(event.target)) return;
			onClose();
		};
		window.addEventListener('keydown', onKeyDown);
		document.addEventListener('pointerdown', onPointerDown);
		return () => {
			window.removeEventListener('keydown', onKeyDown);
			document.removeEventListener('pointerdown', onPointerDown);
		};
	}, [entity, onClose]);

	if (entity == null) return null;

	return (
		<section
			ref={cardRef}
			aria-label="Relationship"
			className="absolute bottom-4 left-4 z-20 flex w-[720px] max-w-[calc(100%-2rem)] flex-col overflow-hidden rounded-lg bg-surface-default shadow-menu dark:bg-surface-system"
		>
			<header className="flex items-center justify-between bg-surface-header py-1 pl-3 pr-2">
				<p className="text-xs font-semibold text-body">Showing info on this Relationship</p>
				<div className="flex items-center">
					<Button
						theme={ButtonTheme.IconNeutral}
						size={Size.SMALL}
						iconOnly
						type="button"
						onClick={() => setCollapsed((value) => !value)}
						aria-label={collapsed ? 'Expand details' : 'Collapse details'}
						aria-expanded={!collapsed}
					>
						<Icon
							name={collapsed ? IconName.ExpandDiagonal : IconName.CollapseDiagonal}
							className="h-6 w-6"
						/>
					</Button>
					<Button
						theme={ButtonTheme.IconNeutral}
						size={Size.SMALL}
						iconOnly
						type="button"
						onClick={onClose}
						aria-label="Close relationship"
					>
						<Icon name={IconName.CloseX} className="h-6 w-6" aria-hidden />
					</Button>
				</div>
			</header>
			<div className="flex items-center gap-1 px-3 py-2 text-body">
				<Icon name={IconName.Connection} className="h-6 w-6 shrink-0" aria-hidden />
				<h2 className="truncate text-sm font-semibold">
					{entity.connectionSource?.name} ↔ {entity.connectionTarget?.name}
				</h2>
			</div>
			<div
				className={`${collapsed ? 'hidden' : 'flex'} max-h-[40dvh] flex-col gap-3 overflow-y-auto bg-surface-system p-3`}
			>
				{hops != null && hops.length > 0 && <RelationshipDiagram hops={hops} />}
				{types.length > 0 && (
					<section className="flex flex-wrap items-center gap-2 rounded-lg border border-divider bg-surface-default p-3">
						<h3 className="text-sm font-semibold text-heading">Relationship Types</h3>
						{types.map((type) => (
							<span
								key={type}
								className="inline-flex h-6 items-center rounded-lg bg-[var(--color-action-selected)] px-2 text-sm text-action-text"
							>
								{type}
							</span>
						))}
					</section>
				)}
				{failed ? (
					<div role="alert" className="flex items-center gap-3 text-sm text-error-text">
						<span>Could not load the relationship.</span>
						{onRetry != null && (
							<Button
								theme={ButtonTheme.Secondary}
								size={Size.SMALL}
								type="button"
								onClick={onRetry}
							>
								Retry
							</Button>
						)}
					</div>
				) : hops == null ? (
					<p role="status" className="text-sm text-secondary">
						Loading relationship…
					</p>
				) : hops.length === 0 ? (
					<EmptyState
						variant={EmptyStateVariant.Inline}
						icon={IconName.Link}
						title="No Relationship Found"
						description="These terms no longer share a common table."
					/>
				) : (
					<Table
						columns={columnsFor(hops)}
						rows={hops}
						rowKey={(hop, index) => `${hop.source.id}:${hop.target.id}:${index}`}
					/>
				)}
			</div>
		</section>
	);
};
