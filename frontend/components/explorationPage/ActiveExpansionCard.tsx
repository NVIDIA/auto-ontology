// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import { Button } from '@/common/Button';
import { Size, ButtonTheme } from '@/enums/button';
import { EmptyState } from '@/common/EmptyState';
import { EmptyStateVariant } from '@/enums/emptyState';
import { Icon, IconName } from '@/common/icons';
import { PropertyRow } from '@/common/PropertyRow';
import { SqlBlock } from '@/common/SqlBlock';
import { Text } from '@/common/Text';
import { CertificationBadge } from '@/common/CertificationBadge';
import { CertificationStatus } from '@/enums/certification';
import { catalogPathFromFocusId } from '@/lib/data/data-catalog-path';
import { NodeInfoCard, type NodeInfoStat } from './NodeInfoCard';
import { TextVariant } from '@/enums/text';
import type {
	ExpansionEntity,
	ExpansionEntityKind,
	ExplorationLinkPathHopDto,
} from '@/types/exploration';

const TYPE_ICON: Record<ExpansionEntityKind, IconName> = {
	schema: IconName.Schema,
	column: IconName.Column,
	term: IconName.Terms,
	table: IconName.Table,
	columnAttribute: IconName.Attributes,
	sqlAttribute: IconName.ChartLine,
	sql: IconName.CodeBracket,
	customAnalysis: IconName.Analyses,
	connection: IconName.Connection,
};

const TYPE_LABEL: Record<ExpansionEntityKind, string> = {
	schema: 'Schema',
	column: 'Column',
	term: 'Term',
	table: 'Table',
	columnAttribute: 'Column Attribute',
	sqlAttribute: 'SQL Attribute',
	sql: 'SQL Query',
	customAnalysis: 'Custom Analysis',
	connection: 'Connection',
};

const TYPE_ICON_COLOR: Record<ExpansionEntityKind, string> = {
	schema: 'text-obj-schema',
	column: 'text-obj-column',
	term: 'text-action-text',
	table: 'text-obj-table',
	columnAttribute: 'text-obj-visualization',
	sqlAttribute: 'text-obj-metric',
	sql: 'text-obj-project',
	customAnalysis: 'text-obj-analysis',
	connection: 'text-action-text',
};

// The graph id `ExplorationView.tsx` gives most expansion node kinds is
// prefixed (`column:${id}`, `attribute:${id}` for both `columnAttribute`
// and `sqlAttribute`, `sql:${id}`, `customAnalysis:${id}`, `schema:${id}`)
// so it can't collide with a Table/Term's own raw catalog id sharing the
// graph — meaningless to a user reading the "ID" row below, which wants
// the raw catalog/Term id alone. `table`/`term` ids are never prefixed to
// begin with, so they're simply absent here.
const TYPE_ID_PREFIX: Partial<Record<ExpansionEntityKind, string>> = {
	schema: 'schema:',
	column: 'column:',
	columnAttribute: 'attribute:',
	sqlAttribute: 'attribute:',
	sql: 'sql:',
	customAnalysis: 'customAnalysis:',
};

const displayId = (node: ExpansionEntity): string => {
	const prefix = TYPE_ID_PREFIX[node.kind];
	return prefix != null && node.id.startsWith(prefix) ? node.id.slice(prefix.length) : node.id;
};

// No single per-kind "View" destination makes sense for a `connection`
// entity (it names *two* terms, not one) — see the button's own guard
// below, which skips rendering it entirely for that kind instead of
// reading this map.
const TYPE_VIEW_LABEL: Record<Exclude<ExpansionEntityKind, 'connection'>, string> = {
	schema: 'View in Data',
	column: 'View in Data',
	term: 'View Term',
	table: 'View in Data',
	columnAttribute: 'View in Data',
	sqlAttribute: 'View Term',
	sql: 'View Term',
	customAnalysis: 'View in Analysis',
};

// Matches `ExplorationLinkPathNodeDto.type`/this file's own `TYPE_ICON`/
// `TYPE_ICON_COLOR` — a path hop's node is always one of these four kinds
// (see `find_term_link_path` in `auto_ontology/dal/attributes.py`).
const PATH_NODE_ICON: Record<string, IconName> = {
	term: IconName.Terms,
	table: IconName.Table,
	column: IconName.Column,
	columnAttribute: IconName.Attributes,
};

const PATH_NODE_ICON_COLOR: Record<string, string> = {
	term: 'text-action-text',
	table: 'text-obj-table',
	column: 'text-obj-column',
	columnAttribute: 'text-obj-visualization',
};

/** One Term/Table/Column/ColumnAttribute stop, connected to the next by its own relationship type. */
const PathChain = ({ hops }: { hops: ExplorationLinkPathHopDto[] }) => {
	// Every hop's `target` chains into the next hop's `source` (see
	// `find_term_link_path`'s ordered chain) — so the full node sequence is
	// just the first hop's source followed by every hop's target.
	const nodes = [hops[0].source, ...hops.map((hop) => hop.target)];

	return (
		<div className="flex flex-col">
			{nodes.map((node, index) => (
				<div key={`${node.type}:${node.id}:${index}`} className="flex flex-col">
					<div className="flex items-center gap-2">
						<Icon
							name={PATH_NODE_ICON[node.type] ?? IconName.Connection}
							className={`h-6 w-6 shrink-0 ${PATH_NODE_ICON_COLOR[node.type] ?? 'text-secondary'}`}
						/>
						<Text as="p" text={node.name ?? node.id} variant={TextVariant.Heading} />
					</div>
					{index < hops.length && (
						<div className="ml-2 flex items-center gap-1.5 py-1 pl-[7px]">
							<div className="h-4 w-px bg-divider" />
							<span className="rounded bg-surface-header px-1.5 py-0.5 text-sm font-semibold text-secondary">
								{hops[index].relationship}
							</span>
						</div>
					)}
				</div>
			))}
		</div>
	);
};

/**
 * The real path connecting a `connection` entity's two terms — `null`
 * while `ExplorationView`'s `getSemanticLinkPath` request is still in
 * flight, `[]` on the (now rare — see `find_term_link_path`'s own doc
 * comment) case where they genuinely share no traceable path.
 */
const ConnectionDetails = ({ hops }: { hops: ExplorationLinkPathHopDto[] | null | undefined }) => {
	if (hops == null) {
		return <p className="text-sm text-secondary">Loading connection…</p>;
	}
	if (hops.length === 0) {
		return (
			<EmptyState
				variant={EmptyStateVariant.Inline}
				icon={IconName.Link}
				title="No Connection Found"
				description="These terms no longer share a common table."
			/>
		);
	}
	return (
		<div className="flex flex-col gap-1.5">
			<p className="text-sm text-secondary">Details</p>
			<PathChain hops={hops} />
		</div>
	);
};

/** The muted line under an attribute's description: its Term, type and sample values. */
const attributeExtra = (node: ExpansionEntity): string | undefined => {
	const record = node.attributeRecord;
	if (record == null) return undefined;
	const parts = [`Term: ${record.term_name}`];
	if ('datatype' in record && record.datatype != null) parts.push(`Type: ${record.datatype}`);
	if (
		'sample_values' in record &&
		record.sample_values != null &&
		record.sample_values.length > 0
	) {
		parts.push(`Samples: ${record.sample_values.slice(0, 3).join(', ')}`);
	}
	return parts.join(' · ');
};

/** The bordered boxes of an attribute's info window, as a Term's window has for its counts. */
const attributeStats = (node: ExpansionEntity, onOpen: (href: string) => void): NodeInfoStat[] => {
	const record = node.attributeRecord;
	if (record == null) return [];
	const termHref = `/terms?focus=${encodeURIComponent(node.termId ?? '')}`;
	if (!('source_column' in record)) {
		return [
			{
				icon: IconName.Terms,
				label: 'Term',
				value: record.term_name,
				onOpen: () => onOpen(`/terms?focus=${encodeURIComponent(record.term_id)}`),
			},
			...(record.source != null
				? [{ icon: IconName.CodeBracket, label: 'Source', value: record.source }]
				: []),
		];
	}
	const column = record.primary_column;
	return [
		{
			icon: IconName.Column,
			label: 'Source Column',
			value:
				column != null
					? `${column.table_name}.${column.column_name}`
					: record.source_column,
			onOpen:
				column != null
					? () =>
							onOpen(
								catalogPathFromFocusId(
									`${column.db_id}|${column.schema_id}|${column.table_id}|${column.id}`,
								),
							)
					: undefined,
		},
		{
			icon: IconName.Connection,
			label: 'Referenced By',
			value: record.referenced_columns.length,
		},
		{
			icon: IconName.Terms,
			label: 'Term',
			value: record.term_name,
			onOpen: () => onOpen(termHref),
		},
	];
};

/** An attribute's zones and tags, which open the Tags settings and the Terms page. */
const attributeTags = (node: ExpansionEntity, onOpen: (href: string) => void) => {
	const record = node.attributeRecord;
	if (record == null) return [];
	return [
		...(record.zones ?? [])
			.filter((zone) => zone.enabled)
			.map((zone) => ({
				key: `zone:${zone.id}`,
				label: zone.name,
				onClick: () => onOpen('/settings/tags'),
			})),
		...(record.tags ?? []).map((tag) => ({
			key: `tag:${tag.id}`,
			label: tag.name,
			onClick: () => onOpen(`/terms?tag=${encodeURIComponent(tag.id)}`),
		})),
	];
};

type ActiveExpansionCardProps = {
	node: ExpansionEntity;
	onClose: () => void;
	onView: () => void;
	/** Opens another page (a term, a table, a tag) in a new tab. */
	onOpen: (href: string) => void;
};

/**
 * Trimmed sibling of `ActiveTermCard`/`ActiveDataCard` for the Schema/Column/Term
 * nodes grafted onto the graph by expanding a Table node, and the Table/
 * ColumnAttribute/SqlAttribute nodes grafted on in turn by expanding one of
 * those Terms — see `expandTableNode`/`expandTermNode` in
 * `ExplorationView.tsx`. These aren't part of the base graph payload, so
 * all that's known about them is their name/description/id, not the full
 * stats the other two cards show. A `sql` node — grafted by expanding a
 * SqlAttribute in turn (see `expandSqlAttributeNode`) — shows its own raw
 * query text via `SqlBlock` instead of the plain-text Description row
 * every other kind gets. A `connection` entity is the odd one out — not a
 * graph node, but a clicked Semantic-layer term↔term *edge* itself (see
 * `activeSemanticConnectionEntity` in `ExplorationView.tsx`); it shows the
 * real hop chain connecting the two terms in place of a Description, ends
 * with one "ID" row per Term endpoint (`connectionSource`/`connectionTarget`)
 * instead of a single row for the raw composite `id`, and skips the "View"
 * button entirely since it doesn't name a single entity to view.
 */
export const ActiveExpansionCard = ({ node, onClose, onView, onOpen }: ActiveExpansionCardProps) =>
	node.kind === 'columnAttribute' || node.kind === 'sqlAttribute' ? (
		// Attributes are presented like Terms: the bottom info window.
		<NodeInfoCard
			heading={TYPE_LABEL[node.kind]}
			icon={TYPE_ICON[node.kind]}
			name={node.name}
			description={node.description ?? null}
			extra={attributeExtra(node)}
			stats={attributeStats(node, onOpen)}
			tags={attributeTags(node, onOpen)}
			indicators={
				node.attributeRecord != null && (
					<CertificationBadge
						status={
							node.attributeRecord.certified
								? CertificationStatus.Certified
								: CertificationStatus.Pending
						}
						iconOnly
						focusable
					/>
				)
			}
			actions={
				<Button
					theme={ButtonTheme.Primary}
					size={Size.REGULAR}
					type="button"
					iconPosition="right"
					onClick={onView}
				>
					{node.viewHref.startsWith('/terms')
						? 'View Attribute'
						: TYPE_VIEW_LABEL[node.kind]}
					<Icon name={IconName.GoToLink} className="h-6 w-6" aria-hidden />
				</Button>
			}
		/>
	) : (
		<section className="absolute right-4 top-20 bottom-28 z-20 flex w-[380px] flex-col overflow-hidden rounded-lg border border-divider bg-surface-default dark:bg-surface-system shadow-xl">
			<header className="flex shrink-0 items-center justify-between border-b border-divider px-4 py-2.5">
				<p className="text-sm font-semibold text-body">
					Showing info on this {TYPE_LABEL[node.kind]}
				</p>
				<Button
					theme={ButtonTheme.IconNeutral}
					size={Size.SMALL}
					iconOnly
					type="button"
					onClick={onClose}
					aria-label={`Close ${TYPE_LABEL[node.kind].toLowerCase()} details`}
				>
					<Icon name={IconName.Close} className="h-6 w-6" />
				</Button>
			</header>
			<div className="flex min-h-0 flex-1 flex-col gap-3 overflow-y-auto p-4">
				<div className="flex items-start gap-2">
					<Icon
						name={TYPE_ICON[node.kind]}
						className={`mt-0.5 h-6 w-6 shrink-0 ${TYPE_ICON_COLOR[node.kind]}`}
					/>
					<div className="min-w-0 flex-1 space-y-1">
						<Text as="h2" text={node.name} variant={TextVariant.Heading} />
						<p className="text-sm text-secondary">{TYPE_LABEL[node.kind]}</p>
					</div>
				</div>
				{node.kind !== 'connection' && (
					<div className="self-start">
						<Button
							theme={ButtonTheme.Primary}
							size={Size.SMALL}
							type="button"
							onClick={onView}
						>
							{TYPE_VIEW_LABEL[node.kind]}
						</Button>
					</div>
				)}
				<div className="flex flex-col gap-2">
					<PropertyRow label="Name" value={node.name} />
					{node.kind === 'column' && node.dataType != null && (
						<PropertyRow label="Data Type" value={node.dataType} monospace />
					)}
					{node.kind === 'sql' ? (
						<SqlBlock sql={node.sqlText ?? ''} />
					) : node.kind === 'connection' ? (
						<ConnectionDetails hops={node.connectionHops} />
					) : (
						<PropertyRow
							label="Description"
							value={
								node.description ??
								(node.kind === 'column'
									? 'No description on record for this column.'
									: '')
							}
						/>
					)}
					{node.kind === 'connection' ? (
						<>
							<PropertyRow
								label={node.connectionSource?.name ?? 'Term 1'}
								value={node.connectionSource?.id ?? node.id}
								monospace
							/>
							<PropertyRow
								label={node.connectionTarget?.name ?? 'Term 2'}
								value={node.connectionTarget?.id ?? node.id}
								monospace
							/>
						</>
					) : (
						<PropertyRow label="ID" value={displayId(node)} monospace />
					)}
				</div>
			</div>
		</section>
	);
