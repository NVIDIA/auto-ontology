// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import { HighlightedSql } from '@/common/HighlightedSql';
import { useState, type ReactNode } from 'react';
import NextLink from 'next/link';

import { Button, CopyButton } from '@/common/Button';
import { Hint } from '@/common/Hint';
import { Icon, IconName } from '@/common/icons';
import { Modal } from '@/common/modal';
import { catalogNodeInfo } from '@/components/dataPage/catalog-node-utils';
import { Size, ButtonTheme } from '@/enums/button';
import { ExplorationLayer } from '@/enums/exploration';
import { catalogPathFromFocusId } from '@/lib/data/data-catalog-path';
import type {
	ExplorationDataNode,
	ExplorationLink,
	ExplorationLinkPathHopDto,
	ExplorationLinkPathNodeDto,
} from '@/types/exploration';
import { RelationshipDiagram } from './RelationshipModal';

type ConnectionQueryModalProps = {
	/** The clicked Data-layer link; null keeps the dialog closed. */
	link: ExplorationLink | null;
	/** The two tables the link joins, in graph order. */
	tables: ExplorationDataNode[];
	onClose: () => void;
};

/** A bordered section with an icon and title, as in the Figma "Popup / Lineage Query". */
const Section = ({
	icon,
	title,
	action,
	children,
}: {
	icon: IconName;
	title: string;
	action?: ReactNode;
	children: ReactNode;
}) => (
	<section className="overflow-hidden rounded-lg border border-divider bg-surface-default">
		<div className="flex h-10 items-center justify-between gap-2 px-3">
			<h3 className="flex items-center gap-1 text-sm font-semibold text-heading">
				<Icon name={icon} className="h-6 w-6 shrink-0 text-body" aria-hidden />
				{title}
			</h3>
			{action}
		</div>
		<div className="flex flex-col gap-2 px-3 pb-3">{children}</div>
	</section>
);

/** The most foreign keys drawn as their own chain; the rest are listed under More Foreign Keys. */
const MAX_FOREIGN_KEY_CHAINS = 3;

const tablePathNode = (table: ExplorationDataNode): ExplorationLinkPathNodeDto => ({
	id: table.id,
	name: table.name,
	type: 'table',
	database_id: table.layer === ExplorationLayer.Data ? table.databaseId : null,
	schema_id: table.layer === ExplorationLayer.Data ? table.schemaId : null,
});

/**
 * The connection as the chains the Relationship pop-up draws: each foreign key as
 * table -CONTAINS-> column -FOREIGN_KEY-> column <-CONTAINS- table, and the two tables with
 * the join between them when the link joins in SQL (the only chain for a SQL-only link). A
 * column has no page of its own here, so it carries no catalog ids and draws unlinked.
 */
const connectionChains = (
	link: ExplorationLink,
	source: ExplorationDataNode,
	target: ExplorationDataNode,
): ExplorationLinkPathHopDto[][] => {
	const from = tablePathNode(source);
	const to = tablePathNode(target);
	const keys = link.foreignKeys ?? [];
	const sqlChain: ExplorationLinkPathHopDto[] = [
		{ source: from, relationship: 'JOINED_IN_QUERY', target: to },
	];
	if (keys.length === 0) return [sqlChain];
	const foreignKeyChains = keys.slice(0, MAX_FOREIGN_KEY_CHAINS).map((key) => {
		const sourceColumn = {
			id: `${source.id}:${key.sourceColumn}`,
			name: key.sourceColumn,
			type: 'column',
		};
		const targetColumn = {
			id: `${target.id}:${key.targetColumn}`,
			name: key.targetColumn,
			type: 'column',
		};
		return [
			{ source: from, relationship: 'CONTAINS', target: sourceColumn },
			{ source: sourceColumn, relationship: 'FOREIGN_KEY', target: targetColumn },
			{ source: targetColumn, relationship: 'CONTAINED_IN', target: to },
		];
	});
	// A connection can join in SQL as well as by foreign key; show both.
	return (link.queries?.length ?? 0) > 0 ? [sqlChain, ...foreignKeyChains] : foreignKeyChains;
};

/**
 * The details behind a Data-layer connection (Figma "Exploration - Data - Lines
 * Relationships"): the SQL that joins the two tables, paged when there are several, and
 * the tables themselves. Usage, frequency and last-queried are not data the app has.
 */
export const ConnectionQueryModal = ({ link, tables, onClose }: ConnectionQueryModalProps) => {
	const [state, setState] = useState<{ linkKey: string | null; index: number }>({
		linkKey: null,
		index: 0,
	});
	const linkKey = link ? `${link.source}:${link.target}` : null;
	// The page returns to the first query whenever another connection opens.
	const index = state.linkKey === linkKey ? state.index : 0;
	const queries = link?.queries ?? [];
	const sql = queries[index];
	const sourceTable = tables.find(({ id }) => id === link?.source);
	const targetTable = tables.find(({ id }) => id === link?.target);

	return (
		<Modal
			open={link != null}
			onClose={onClose}
			dismissible
			ariaLabel="Connection query"
			className="w-full max-w-[1100px] overflow-hidden rounded-lg! outline-none! shadow-[0_6px_12px_var(--color-shadow-key),0_8px_24px_var(--color-shadow-ambient)]!"
		>
			<header className="flex items-center justify-between border-b border-[var(--color-menu-divider)] bg-surface-default px-4 py-3">
				<div className="flex min-w-0 items-center gap-2">
					<Icon name={IconName.SystemQuery} className="h-6 w-6 shrink-0 text-body" />
					<h2 className="truncate text-sm font-semibold text-heading">Query</h2>
				</div>
				<div className="flex items-center gap-2">
					{queries.length > 1 && (
						<div className="flex items-center gap-1 text-xs text-body">
							<Button
								theme={ButtonTheme.Icon}
								size={Size.SMALL}
								iconOnly
								type="button"
								disabled={index === 0}
								onClick={() => setState({ linkKey, index: index - 1 })}
								aria-label="Previous query"
							>
								<Icon name={IconName.ChevronLeft} className="h-6 w-6" aria-hidden />
							</Button>
							<span>
								{index + 1}/{queries.length}
							</span>
							<Button
								theme={ButtonTheme.Icon}
								size={Size.SMALL}
								iconOnly
								type="button"
								disabled={index === queries.length - 1}
								onClick={() => setState({ linkKey, index: index + 1 })}
								aria-label="Next query"
							>
								<Icon
									name={IconName.ChevronRight}
									className="h-6 w-6"
									aria-hidden
								/>
							</Button>
						</div>
					)}
					<Button
						theme={ButtonTheme.Icon}
						size={Size.SMALL}
						iconOnly
						type="button"
						onClick={onClose}
						aria-label="Close query"
					>
						<Icon name={IconName.CloseX} className="h-6 w-6" aria-hidden />
					</Button>
				</div>
			</header>
			<div className="flex max-h-[70dvh] flex-col gap-3 overflow-y-auto bg-surface-system p-4">
				{link != null &&
					sourceTable != null &&
					targetTable != null &&
					connectionChains(link, sourceTable, targetTable).map((hops, chainIndex) => (
						<RelationshipDiagram key={chainIndex} hops={hops} />
					))}
				{sql != null && (
					<Section
						icon={IconName.CodeBracket}
						title="SQL Code"
						action={
							<CopyButton
								className="rounded! border-0! p-0! opacity-100!"
								text={sql}
							/>
						}
					>
						<pre className="rounded-lg bg-surface-code p-3 text-sm whitespace-pre-wrap wrap-anywhere text-action-text">
							<code>
								<HighlightedSql code={sql} />
							</code>
						</pre>
					</Section>
				)}
				{(link?.foreignKeys?.length ?? 0) > MAX_FOREIGN_KEY_CHAINS && (
					// The chains above draw the first few keys; only the rest are listed.
					<Section icon={IconName.Column} title="More Foreign Keys">
						{link?.foreignKeys?.slice(MAX_FOREIGN_KEY_CHAINS).map((key) => (
							<p
								key={`${key.sourceColumn}:${key.targetColumn}`}
								className="text-sm text-body"
							>
								{key.sourceColumn} → {key.targetColumn}
							</p>
						))}
					</Section>
				)}
				<Section icon={IconName.Table} title={`Data Objects (${tables.length})`}>
					{tables.map((table) => (
						<div
							key={table.id}
							className="flex h-10 items-center justify-between gap-2 rounded-lg border border-divider px-3 text-sm text-body"
						>
							<span className="flex min-w-0 items-center gap-1">
								<Icon
									name={catalogNodeInfo[table.nodeType].icon}
									className="h-6 w-6 shrink-0"
									aria-hidden
								/>
								<span className="truncate">{table.name}</span>
							</span>
							{table.layer === ExplorationLayer.Data &&
								table.databaseId &&
								table.schemaId && (
									<Hint text={`Go to ${table.name}`}>
										<NextLink
											href={catalogPathFromFocusId(
												`${table.databaseId}|${table.schemaId}|${table.id}`,
											)}
											className="flex h-6 w-6 items-center justify-center rounded text-secondary transition-colors hover:bg-action-light-hover hover:text-action-fill dark:hover:bg-action-selected dark:hover:text-action-fill-hover"
											aria-label={`Open ${table.name} in Data`}
										>
											<Icon
												name={IconName.ExternalLink}
												className="h-6 w-6"
											/>
										</NextLink>
									</Hint>
								)}
						</div>
					))}
				</Section>
			</div>
		</Modal>
	);
};
