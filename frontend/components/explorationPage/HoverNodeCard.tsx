// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import { TermCertificationIcon } from './TermCertificationIcon';
import { Icon, IconName } from '@/common/icons';
import { Tag } from '@/common/Tag';
import { catalogNodeInfo } from '@/components/dataPage/catalog-node-utils';
import { ExplorationLayer } from '@/enums/exploration';
import type { ExplorationNode } from '@/types/exploration';
import { Hint } from '@/common/Hint';

type HoverNodeCardProps = {
	node: ExplorationNode;
	x: number;
	y: number;
};

type StatChip = { icon: IconName; label: string; value: number };

/** One bordered count: a 24px icon and the number (Figma "Exploration / Tooltips"). */
const StatBox = ({ icon, label, value }: StatChip) => (
	<Hint text={label}>
		<div className="flex h-8 min-w-0 flex-1 items-center gap-0.5 rounded-lg border border-divider px-2 text-xs text-body">
			<Icon name={icon} className="h-6 w-6 shrink-0" aria-hidden />
			<span aria-label={label}>{value}</span>
		</div>
	</Hint>
);

/**
 * Read-only preview card that follows the cursor while hovering a graph node.
 * Laid out as the Figma "Exploration / Tooltips" card: type icon and name on the
 * first row, the description under it, then bordered counts, then tags.
 */
export const HoverNodeCard = ({ node, x, y }: HoverNodeCardProps) => {
	const isSemantic = node.layer === ExplorationLayer.Semantic;

	const stats: StatChip[] = isSemantic
		? [
				{
					icon: IconName.Connection,
					label: 'Related terms',
					value: node.relationshipCount,
				},
				{
					icon: IconName.Attributes,
					label: 'Column attributes',
					value: node.columnAttributesCount,
				},
				{
					icon: IconName.SystemMetric,
					label: 'SQL attributes',
					value: node.sqlAttributesCount,
				},
			]
		: [
				{
					icon: IconName.Connection,
					label: 'Related tables',
					value: node.relationshipCount,
				},
				{ icon: IconName.Column, label: 'Columns', value: node.columnsCount },
				{ icon: IconName.CodeBracket, label: 'SQL queries', value: node.sqlCount },
				{ icon: IconName.Terms, label: 'Terms', value: node.termsCount },
			];

	const zones = node.zones.filter((zone) => zone.enabled);
	const tags = isSemantic ? (node.tags ?? []) : [];

	return (
		<aside
			// Graph canvas positions are runtime coordinates and cannot be static Tailwind classes.
			// Read-only preview: pointer-events-none so it never intercepts hover/click
			// on the graph beneath it. Actionable links only live in the click card.
			style={{ left: x, top: y }}
			className="pointer-events-none absolute z-30 flex w-[327px] max-w-[calc(100%-2rem)] flex-col gap-2 rounded-lg bg-surface-default dark:bg-surface-system p-2 shadow-menu"
		>
			<div className="flex flex-col">
				<div className="flex items-center gap-0 text-body">
					<Icon
						name={isSemantic ? IconName.Terms : catalogNodeInfo[node.nodeType].icon}
						className="h-6 w-6 shrink-0"
						aria-hidden
					/>
					<div className="flex min-w-0 items-baseline gap-1">
						<h2 className="truncate text-sm font-semibold">{node.name}</h2>
						{!isSemantic && (
							<span className="shrink-0 truncate text-xs text-secondary">
								{node.databaseName} • {node.schemaName}
							</span>
						)}
					</div>
					{isSemantic && (
						<span className="ml-auto shrink-0 pl-2">
							<TermCertificationIcon termId={node.id} />
						</span>
					)}
				</div>
				<p className="line-clamp-2 pl-1 text-xs text-secondary">
					{node.description || 'No description'}
				</p>
			</div>

			<div className="flex gap-1">
				{stats.map((stat) => (
					<StatBox key={stat.label} {...stat} />
				))}
			</div>

			{(zones.length > 0 || tags.length > 0) && (
				<div className="flex items-center gap-1 rounded-lg border border-divider px-1 py-1 text-body">
					<Icon name={IconName.Tag} className="h-6 w-6 shrink-0" aria-hidden />
					<div className="flex min-w-0 flex-wrap gap-1">
						{zones.map((zone) => (
							<Tag key={zone.id} label={zone.name} />
						))}
						{tags.map((tag) => (
							<Tag key={tag.id} label={tag.name} tagId={tag.id} />
						))}
					</div>
				</div>
			)}
		</aside>
	);
};
