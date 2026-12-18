// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import { Button } from '@/common/Button';
import { Size, ButtonTheme } from '@/enums/button';
import { Icon, IconName } from '@/common/icons';
import { catalogNodeInfo } from '@/components/dataPage/catalog-node-utils';
import { getTableType } from '@/components/dataPage/get-table-type';
import { NodeInfoCard } from './NodeInfoCard';
import { ExplorationLayer } from '@/enums/exploration';
import type {
	DataExplorationGraph,
	ExplorationDataNode,
	ExplorationGraph,
	ExplorationLink,
} from '@/types/exploration';
/** Build the data-layer graph (Tables/Views + their relationships) from the server DTO. */
export const buildDataGraph = (graph: DataExplorationGraph): ExplorationGraph => {
	const nodes: ExplorationDataNode[] = graph.nodes.map((table) => ({
		id: table.id,
		name: table.name,
		description: table.description ?? null,
		layer: ExplorationLayer.Data,
		nodeType: getTableType(table.table_type),
		relationshipCount: table.relationship_count ?? 0,
		databaseId: table.database_id,
		databaseName: table.database_name,
		schemaId: table.schema_id,
		schemaName: table.schema_name,
		columnsCount: table.columns_count,
		sqlCount: table.sql_count ?? 0,
		termsCount: table.terms_count ?? 0,
		zones: table.zones ?? [],
		tagIds: table.tag_ids ?? [],
	}));

	const tableIds = new Set(nodes.map((node) => node.id));
	const links: ExplorationLink[] = graph.links
		.filter(
			(link) =>
				tableIds.has(link.source) &&
				tableIds.has(link.target) &&
				(link.queries.length > 0 || link.via_foreign_key),
		)
		.map((link) => ({
			source: link.source,
			target: link.target,
			queries: link.queries,
			viaForeignKey: link.via_foreign_key,
			foreignKeys: (link.foreign_keys ?? []).map((fk) => ({
				sourceColumn: fk.source_column,
				targetColumn: fk.target_column,
				sourceSampleValues: fk.source_sample_values,
				targetSampleValues: fk.target_sample_values,
			})),
			relationshipTypes: link.relationship_types ?? [],
		}));

	// `relationshipCount` is taken from the server rather than counted off
	// `links`: the graph is capped at a fixed number of nodes, so a table can
	// have neighbours that were never drawn — counting the drawn ones would
	// disagree with the related-entities modal the card opens.
	return { nodes, links, hasMoreNodes: graph.has_more_nodes };
};

type ActiveDataCardProps = {
	node: ExplorationDataNode;
	onView: () => void;
	onShowRelationships: () => void;
	onShowColumns: () => void;
	onShowQueries: () => void;
	onShowTerms: () => void;
	/** Opens the semantic FKs leaving or reaching the table, with how each was made. */
	onShowSemanticFks: () => void;
	/** Opens the Tags settings page. */
	onShowTags: () => void;
};

/** Detail card shown when a Table/View node is selected on the data graph. */
export const ActiveDataCard = ({
	node,
	onView,
	onShowRelationships,
	onShowColumns,
	onShowQueries,
	onShowTerms,
	onShowSemanticFks,
	onShowTags,
}: ActiveDataCardProps) => (
	<NodeInfoCard
		heading="Data Object"
		icon={catalogNodeInfo[node.nodeType].icon}
		name={node.name}
		subtitle={`${node.databaseName} • ${node.schemaName}`}
		description={node.description}
		stats={[
			{
				icon: IconName.Connection,
				label: 'Related Tables',
				value: node.relationshipCount,
				onOpen: onShowRelationships,
			},
			{
				icon: IconName.Column,
				label: 'Columns',
				value: node.columnsCount,
				onOpen: onShowColumns,
			},
			{
				icon: IconName.CodeBracket,
				label: 'SQL Queries',
				value: node.sqlCount,
				onOpen: onShowQueries,
			},
			{
				icon: IconName.Terms,
				label: 'Terms',
				value: node.termsCount,
				onOpen: onShowTerms,
			},
			{
				icon: IconName.Connection,
				label: 'Semantic FKs',
				// The graph payload carries no count of them; the modal lists them.
				value: 'Show',
				onOpen: onShowSemanticFks,
			},
		]}
		tags={node.zones
			.filter((zone) => zone.enabled)
			.map((zone) => ({ key: zone.id, label: zone.name, onClick: onShowTags }))}
		actions={
			<Button
				theme={ButtonTheme.Primary}
				size={Size.REGULAR}
				type="button"
				iconPosition="right"
				onClick={onView}
			>
				View in Data
				<Icon name={IconName.GoToLink} className="h-6 w-6" aria-hidden />
			</Button>
		}
	/>
);
