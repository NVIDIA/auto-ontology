// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import { useQuery } from '@tanstack/react-query';
import { useEffect, useRef, useState, type ReactNode } from 'react';

import { analyses } from '@/api/analyses';
import { datasources } from '@/api/datasources';

import { CERTIFICATION_OPTIONS } from '@/components/discoveryPage/DiscoveryFiltersPanel';
import { FilterDropdown, FilterPill, type FilterOption } from '@/common/FilterMenu';
import { MultiSelectFilter } from '@/components/discoveryPage/FilterControls';
import { Tooltip } from '@nvidia/foundations-react-core';
import { TOOLTIP_CLASS } from '@/common/Text';
import { Icon, IconName } from '@/common/icons';
import { Popover } from '@/common/Popover';
import { Toggle } from '@/common/Toggle';
import { ConnectionType } from '@/enums/connection';
import { tagQueries } from '@/lib/queries/tags';
import { PopoverAlign } from '@/enums/popover';
import type { TermAttributeKind } from '@/types/exploration';

import { NOTHING_SELECTED } from './termFilter';
import { isTermAttributeKind } from './graph/attributeReveal';
import type { NodeType } from './graph/nodeTypeColors';

export type SettingsSchema = { id: string; name: string };

type ExplorationSettingsProps = {
	/** Data layer offers schema filtering, data-object kinds and details; the semantic layer offers its own kinds. */
	isDataLayer: boolean;
	schemas: SettingsSchema[];
	/** The one database the graph is limited to, or null for all. */
	selectedDatabaseId: string | null;
	onSelectedDatabaseIdChange: (next: string | null) => void;
	/** Semantic layer: only Terms with one of these certifications. */
	selectedCertifications: string[];
	onSelectedCertificationsChange: (next: string[]) => void;
	/** Semantic layer: only Terms carrying one of these tags. */
	selectedTagIds: string[];
	onSelectedTagIdsChange: (next: string[]) => void;
	hiddenSchemaIds: ReadonlySet<string>;
	onHiddenSchemaIdsChange: (next: ReadonlySet<string>) => void;
	hiddenKinds: ReadonlySet<NodeType>;
	autoRevealAttributeKinds: ReadonlySet<TermAttributeKind>;
	allowBulkReveal: boolean;
	/** Whether the loaded data graph has any materialized view; false switches that row off. */
	hasMaterializedViews: boolean;
	onToggleKind: (kind: NodeType) => void;
	showDetails: boolean;
	onShowDetailsChange: (next: boolean) => void;
	showGrid: boolean;
	onShowGridChange: (next: boolean) => void;
	showEdges: boolean;
	onShowEdgesChange: (next: boolean) => void;
	onReset: () => void;
};

const SectionLabel = ({ children, action }: { children: ReactNode; action?: ReactNode }) => (
	<div className="flex items-start justify-between py-1.5 pl-3 pr-2 text-sm">
		<span className="text-secondary">{children}</span>
		{action}
	</div>
);

const Divider = () => (
	<div className="py-1.5" role="separator">
		<div className="h-px bg-divider" />
	</div>
);

const Row = ({
	icon,
	label,
	title,
	children,
}: {
	icon: IconName;
	label: string;
	/** Tooltip shown on hover, for a row that is switched off. */
	title?: string;
	children: ReactNode;
}) => {
	const row = (
		<div className="flex items-center justify-between px-2 py-1">
			<span className="flex items-center gap-1 text-sm text-body">
				<Icon name={icon} className="h-6 w-6 shrink-0" aria-hidden />
				{label}
			</span>
			{children}
		</div>
	);
	if (!title) return row;
	return (
		<Tooltip slotContent={title} side="bottom" align="start" className={TOOLTIP_CLASS}>
			{row}
		</Tooltip>
	);
};

const SEMANTIC_KIND_ROWS: { kind: NodeType; icon: IconName; label: string }[] = [
	{ kind: 'term', icon: IconName.Terms, label: 'Terms' },
	{ kind: 'columnAttribute', icon: IconName.Attributes, label: 'Column Attributes' },
	{ kind: 'sqlAttribute', icon: IconName.SystemMetric, label: 'SQL Attributes' },
];

/** A filter row: label on the left, the app's "All / Filtered" pill on the right, its options in a dropdown below. */
const SettingSelect = ({
	icon,
	label,
	isOpen,
	onToggle,
	options,
	selected,
	single = false,
	searchable,
	allLabel,
	onChange,
}: {
	icon: IconName;
	label: string;
	isOpen: boolean;
	onToggle: () => void;
	options: FilterOption[];
	selected: string[];
	single?: boolean;
	searchable?: boolean;
	allLabel?: string;
	onChange: (values: string[]) => void;
}) => {
	const ref = useRef<HTMLDivElement>(null);
	// A press anywhere outside this row (the dropdown included) closes the dropdown.
	useEffect(() => {
		if (!isOpen) return undefined;
		const onPress = (event: PointerEvent) => {
			if (ref.current && !ref.current.contains(event.target as Node)) onToggle();
		};
		document.addEventListener('pointerdown', onPress, true);
		return () => document.removeEventListener('pointerdown', onPress, true);
	}, [isOpen, onToggle]);

	return (
		<div ref={ref} className="relative">
			<button
				type="button"
				aria-haspopup="menu"
				aria-expanded={isOpen}
				onClick={onToggle}
				className="group flex w-full cursor-pointer items-center justify-between px-2 py-1 text-left text-sm text-body"
			>
				<span className="flex items-center gap-1">
					<Icon name={icon} className="h-6 w-6 shrink-0" aria-hidden />
					{label}
				</span>
				<FilterPill isOpen={isOpen} filtered={selected.length > 0} />
			</button>
			{isOpen && (
				<FilterDropdown
					options={options}
					selected={selected}
					single={single}
					searchable={searchable}
					allLabel={allLabel}
					onChange={onChange}
				/>
			)}
		</div>
	);
};

/** A filter row in Discovery's style: the label on the left, Discovery's select field and menu on the right. */
const SettingField = ({
	icon,
	label,
	children,
}: {
	icon: IconName;
	label: string;
	children: ReactNode;
}) => (
	<div className="flex min-h-11 items-center justify-between gap-2 px-2 py-1">
		<span className="flex shrink-0 items-center gap-1 text-sm text-body">
			<Icon name={icon} className="h-6 w-6 shrink-0" aria-hidden />
			<span>{label}</span>
		</span>
		<span className="flex w-[140px] shrink-0 justify-end">{children}</span>
	</div>
);

/** Exploration holds "no filter" as an empty list, Discovery as null: this converts between the two. */
const asDiscovery = (selected: string[]): string[] | null =>
	selected.length === 0 ? null : selected.includes(NOTHING_SELECTED) ? [] : selected;
const fromDiscovery = (next: string[] | null): string[] =>
	next === null ? [] : next.length === 0 ? [NOTHING_SELECTED] : next;

// Discovery's status menu, minus "Error": an exploration only has the three statuses an object can be certified with.
const EXPLORATION_CERTIFICATION_OPTIONS = CERTIFICATION_OPTIONS.filter(
	(option) => option.value !== 'error',
);

const DATA_KIND_ROWS: { kind: NodeType; icon: IconName; label: string }[] = [
	{ kind: 'table', icon: IconName.Table, label: 'Tables' },
	{ kind: 'view', icon: IconName.View, label: 'Views' },
	{ kind: 'materializedView', icon: IconName.MaterializedView, label: 'Materialized Views' },
	{ kind: 'column', icon: IconName.Column, label: 'Columns' },
];

/**
 * The data-layer "Settings" menu (Figma "Exploration / Settings Menu", Data Exploration):
 * filter by schema, which data objects to view, whether to show their details, and
 * the canvas environment. Only what the graph carries data for is offered.
 */
export const ExplorationSettings = ({
	isDataLayer,
	selectedDatabaseId,
	onSelectedDatabaseIdChange,
	selectedCertifications,
	onSelectedCertificationsChange,
	selectedTagIds,
	onSelectedTagIdsChange,
	schemas,
	hiddenSchemaIds,
	onHiddenSchemaIdsChange,
	hiddenKinds,
	autoRevealAttributeKinds,
	allowBulkReveal,
	hasMaterializedViews,
	onToggleKind,
	showDetails,
	onShowDetailsChange,
	showGrid,
	onShowGridChange,
	showEdges,
	onShowEdgesChange,
	onReset,
}: ExplorationSettingsProps) => {
	// Analyses can only be viewed when the app has some: until the count is known the
	// toggle is left alone, and with none it is off and disabled.
	const [hasAnalyses, setHasAnalyses] = useState<boolean | null>(null);
	useEffect(() => {
		let cancelled = false;
		void analyses.list({ limit: 1 }).then((response) => {
			if (!cancelled) setHasAnalyses(response.error ? null : (response.total ?? 0) > 0);
		});
		return () => {
			cancelled = true;
		};
	}, []);
	const { data: tagList = [] } = useQuery(tagQueries.vocabulary());
	const [expanded, setExpanded] = useState<
		'database' | 'schema' | 'certification' | 'tag' | null
	>(null);
	const [databases, setDatabases] = useState<{ id: string; name: string; icon: IconName }[]>([]);
	useEffect(() => {
		let cancelled = false;
		void datasources.getDBs().then((response) => {
			if (cancelled) return;
			setDatabases(
				(response.data ?? []).map((db) => ({
					id: db.id,
					name: db.name,
					// Same connector icon the Data page shows: Snowflake's, else the generic database.
					icon:
						db.dialect === ConnectionType.SNOWFLAKE
							? IconName.Snowflake
							: IconName.Database,
				})),
			);
		});
		return () => {
			cancelled = true;
		};
	}, []);
	const filtered = hiddenSchemaIds.size > 0;
	const resetButton = (
		<button
			type="button"
			onClick={onReset}
			className="cursor-pointer text-link hover:text-[var(--color-link-hover)]"
		>
			Reset
		</button>
	);

	return (
		<Popover
			align={PopoverAlign.Right}
			surfaceClassName="rounded-lg bg-[var(--color-menu-surface)] shadow-menu"
			panelClassName="w-[350px] p-3"
			// The filter dropdowns open as panels of their own, outside this one: a press in them is not a press outside.
			ignorePress={(target) => !!(target as Element).closest?.('[data-popover-panel]')}
			trigger={({ open, toggle }) => (
				<button
					type="button"
					onClick={toggle}
					aria-expanded={open}
					className="flex h-10 cursor-pointer items-center gap-1 rounded-lg border border-transparent bg-surface-default pl-[7px] pr-[15px] text-sm text-body shadow-menu transition-colors hover:border-action-selected hover:bg-action-light-hover hover:text-action-text"
				>
					<Icon name={IconName.Settings} className="h-6 w-6 shrink-0" aria-hidden />
					Settings
				</button>
			)}
		>
			{() => (
				<div className="flex flex-col">
					<SectionLabel action={resetButton}>Filter by</SectionLabel>
					<SettingField
						icon={IconName.Database}
						label={isDataLayer ? 'Databases' : 'Data'}
					>
						<MultiSelectFilter
							label={isDataLayer ? 'Databases' : 'Data'}
							selected={
								selectedDatabaseId == null
									? null
									: selectedDatabaseId === NOTHING_SELECTED
										? []
										: [selectedDatabaseId]
							}
							onChange={(next) => {
								// The graph shows one database at a time, so of several ticked
								// the one just ticked wins; every one ticked is "All", none "nothing".
								const held = next ?? [];
								onSelectedDatabaseIdChange(
									next === null || held.length === databases.length
										? null
										: held.length === 0
											? NOTHING_SELECTED
											: (held.find((id) => id !== selectedDatabaseId) ??
												held[0]),
								);
							}}
							options={databases.map((db) => ({ value: db.id, label: db.name }))}
							emptyText="No databases are connected"
							searchPlaceholder="Search databases…"
							panelClassName="w-[220px] overflow-hidden !border-0 !shadow-menu pb-1.5"
						/>
					</SettingField>
					{!isDataLayer && (
						<>
							<SettingField icon={IconName.Certification} label="Certification">
								<MultiSelectFilter
									label="Certification"
									selected={asDiscovery(selectedCertifications)}
									onChange={(next) =>
										onSelectedCertificationsChange(fromDiscovery(next))
									}
									options={EXPLORATION_CERTIFICATION_OPTIONS}
									allLabel="All Status"
									emptyText="No statuses"
									panelClassName="w-[197px] overflow-hidden !border-0 !shadow-menu pb-1.5"
								/>
							</SettingField>
						</>
					)}
					{isDataLayer && (
						<>
							<SettingSelect
								icon={IconName.Schema}
								label="Schemas"
								isOpen={expanded === 'schema'}
								onToggle={() =>
									setExpanded(expanded === 'schema' ? null : 'schema')
								}
								options={schemas.map((schema) => ({
									value: schema.id,
									label: schema.name,
									icon: IconName.Schema,
								}))}
								selected={
									filtered
										? schemas
												.filter((schema) => !hiddenSchemaIds.has(schema.id))
												.map((schema) => schema.id)
										: []
								}
								onChange={(values) =>
									onHiddenSchemaIdsChange(
										values.length === 0
											? new Set()
											: new Set(
													schemas
														.filter(
															(schema) => !values.includes(schema.id),
														)
														.map((schema) => schema.id),
												),
									)
								}
							/>
						</>
					)}
					<SettingField icon={IconName.Tag} label="Tags">
						<MultiSelectFilter
							label="Tags"
							selected={asDiscovery(selectedTagIds)}
							onChange={(next) => onSelectedTagIdsChange(fromDiscovery(next))}
							options={tagList.map((tag) => ({ value: tag.id, label: tag.name }))}
							emptyText="No tags exist yet"
							searchPlaceholder="Search tags…"
							panelClassName="w-[220px] overflow-hidden !border-0 !shadow-menu pb-1.5"
						/>
					</SettingField>

					<Divider />
					<SectionLabel>Data to View</SectionLabel>
					{(isDataLayer ? DATA_KIND_ROWS : SEMANTIC_KIND_ROWS).map((row) => {
						const { kind } = row;
						const isTermAttribute = isTermAttributeKind(kind);
						const checked = isTermAttribute
							? autoRevealAttributeKinds.has(kind)
							: !hiddenKinds.has(kind);
						// Switched off rather than left out: the rows come and go with every filter
						// reload otherwise, and the whole menu jumps with them.
						const revealUnavailable =
							!allowBulkReveal && (kind === 'column' || isTermAttribute);
						const unavailable =
							revealUnavailable ||
							(row.kind === 'customAnalysis' && hasAnalyses === false) ||
							(row.kind === 'materializedView' && !hasMaterializedViews);
						return (
							<Row
								key={row.kind}
								icon={row.icon}
								label={row.label}
								title={
									unavailable
										? revealUnavailable
											? 'Not available while the graph is loading or too large'
											: row.kind === 'materializedView'
												? 'There are no materialized views'
												: 'There are no analyses'
										: isTermAttribute
											? 'Automatically show attributes for every visible term'
											: undefined
								}
							>
								<Toggle
									checked={!unavailable && checked}
									disabled={unavailable}
									onChange={() => onToggleKind(row.kind)}
									aria-label={row.label}
								/>
							</Row>
						);
					})}

					{isDataLayer && (
						<>
							<Divider />
							<SectionLabel>Informations to View</SectionLabel>
							<Row icon={IconName.Description} label="Details">
								<Toggle
									checked={showDetails}
									onChange={onShowDetailsChange}
									aria-label="Details"
								/>
							</Row>
						</>
					)}
					<Divider />
					<SectionLabel>Environment</SectionLabel>
					<Row icon={IconName.GridDots} label="Grid Dots">
						<Toggle
							checked={showGrid}
							onChange={onShowGridChange}
							aria-label="Grid Dots"
						/>
					</Row>
					<Row icon={IconName.RelationshipView} label="Relationship View">
						<Toggle
							checked={showEdges}
							onChange={onShowEdgesChange}
							aria-label="Relationship View"
						/>
					</Row>
				</div>
			)}
		</Popover>
	);
};
