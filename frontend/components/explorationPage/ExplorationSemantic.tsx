// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import { Button } from '@/common/Button';
import { Size, ButtonTheme } from '@/enums/button';
import { Icon, IconName } from '@/common/icons';
import { TermCertificationIcon } from './TermCertificationIcon';
import { NodeInfoCard } from './NodeInfoCard';
import { ExplorationLayer } from '@/enums/exploration';
import type {
	ExplorationGraph,
	ExplorationTermNode,
	SemanticExplorationGraph,
} from '@/types/exploration';

/** Build the semantic-layer graph (Terms + their relationships) from the server DTO. */
export const buildSemanticGraph = (graph: SemanticExplorationGraph): ExplorationGraph => ({
	hasMoreNodes: graph.has_more_nodes,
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
	onView: () => void;
	onShowRelationships: () => void;
	onShowColumnAttributes: () => void;
	onShowSqlAttributes: () => void;
	/** Opens the Terms page filtered to this tag. */
	onShowTag: (tagId: string) => void;
	/** Opens the Tags settings page. */
	onShowTags: () => void;
};

/** Detail card shown when a Term node is selected on the semantic graph. */
export const ActiveTermCard = ({
	node,
	onView,
	onShowRelationships,
	onShowColumnAttributes,
	onShowSqlAttributes,
	onShowTag,
	onShowTags,
}: ActiveTermCardProps) => (
	<NodeInfoCard
		heading="Semantic Object"
		icon={IconName.Terms}
		name={node.name}
		description={node.description ?? null}
		extra={node.synonyms.length > 0 ? `Synonyms: ${node.synonyms.join(', ')}` : undefined}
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
				icon: IconName.CodeBracket,
				label: 'SQL Attributes',
				value: node.sqlAttributesCount,
				onOpen: onShowSqlAttributes,
			},
		]}
		tags={[
			...node.zones
				.filter((zone) => zone.enabled)
				.map((zone) => ({
					key: `zone:${zone.id}`,
					label: zone.name,
					onClick: onShowTags,
				})),
			...(node.tags ?? []).map((tag) => ({
				key: `tag:${tag.id}`,
				label: tag.name,
				onClick: () => onShowTag(tag.id),
			})),
		]}
		indicators={<TermCertificationIcon termId={node.id} focusable />}
		actions={
			<Button
				theme={ButtonTheme.Primary}
				size={Size.REGULAR}
				type="button"
				iconPosition="right"
				onClick={onView}
			>
				View Term
				<Icon name={IconName.GoToLink} className="h-6 w-6" aria-hidden />
			</Button>
		}
	/>
);
