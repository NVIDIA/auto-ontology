// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import { Button } from '@/common/Button';
import { Size, ButtonTheme } from '@/enums/button';
import { IconName } from '@/common/icons';
import { NodeInfoCard } from './NodeInfoCard';
import { ExplorationLayer } from '@/enums/exploration';
import type {
	ExplorationGraph,
	ExplorationTermNode,
	SemanticExplorationGraph,
} from '@/types/exploration';

/** Build the semantic-layer graph (Terms + their relationships) from the server DTO. */
export const buildSemanticGraph = (graph: SemanticExplorationGraph): ExplorationGraph => ({
	nodes: graph.nodes.map((node) => ({
		id: node.id,
		name: node.name,
		description: node.description,
		synonyms: node.synonyms,
		zones: node.zones,
		layer: ExplorationLayer.Semantic as const,
		nodeType: 'term' as const,
		relationshipCount: node.relationship_count,
		columnAttributesCount: node.column_attributes_count,
		sqlAttributesCount: node.sql_attributes_count,
	})),
	links: graph.links.map((link) => ({
		source: link.source,
		target: link.target,
		queries: [],
		relationshipTypes: link.relationship_types ?? [],
	})),
});

type ActiveTermCardProps = {
	node: ExplorationTermNode;
	onClose: () => void;
	onView: () => void;
	onShowRelationships: () => void;
	onShowColumnAttributes: () => void;
	onShowSqlAttributes: () => void;
	/** Opens the Terms page filtered to this tag. */
	onShowTag: (tagId: string) => void;
};

/** Detail card shown when a Term node is selected on the semantic graph. */
export const ActiveTermCard = ({
	node,
	onClose,
	onView,
	onShowRelationships,
	onShowColumnAttributes,
	onShowSqlAttributes,
	onShowTag,
}: ActiveTermCardProps) => (
	<NodeInfoCard
		heading="Semantic Object"
		icon={IconName.Terms}
		name={node.name}
		description={node.description ?? null}
		extra={node.synonyms.length > 0 ? `Synonyms: ${node.synonyms.join(', ')}` : undefined}
		id={node.id}
		stats={[
			{
				icon: IconName.Connection,
				label: 'Related Terms',
				value: node.relationshipCount,
				onOpen: onShowRelationships,
			},
			{
				icon: IconName.Attributes,
				label: 'Attribute Columns',
				value: node.columnAttributesCount,
				onOpen: onShowColumnAttributes,
			},
			{
				icon: IconName.SystemMetric,
				label: 'SQL Attributes',
				value: node.sqlAttributesCount,
				onOpen: onShowSqlAttributes,
			},
		]}
		tags={[
			...node.zones
				.filter((zone) => zone.enabled)
				.map((zone) => ({ key: `zone:${zone.id}`, label: zone.name })),
			...(node.tags ?? []).map((tag) => ({
				key: `tag:${tag.id}`,
				label: tag.name,
				onClick: () => onShowTag(tag.id),
			})),
		]}
		actions={
			<Button theme={ButtonTheme.Primary} size={Size.SMALL} type="button" onClick={onView}>
				View Term
			</Button>
		}
		onClose={onClose}
		closeLabel="Close term details"
	/>
);
