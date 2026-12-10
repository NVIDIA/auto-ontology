// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import { useState, type ReactNode } from 'react';

import { Checkbox } from '@/common/Checkbox';
import { Icon, IconName } from '@/common/icons';
import { Popover } from '@/common/Popover';
import { Toggle } from '@/common/Toggle';
import { PopoverAlign } from '@/enums/popover';

import type { NodeType } from './graph/nodeTypeColors';

export type SettingsSchema = { id: string; name: string };

type ExplorationSettingsProps = {
	schemas: SettingsSchema[];
	hiddenSchemaIds: ReadonlySet<string>;
	onHiddenSchemaIdsChange: (next: ReadonlySet<string>) => void;
	hiddenKinds: ReadonlySet<NodeType>;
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

const Row = ({ icon, label, children }: { icon: IconName; label: string; children: ReactNode }) => (
	<div className="flex items-center justify-between px-2 py-1">
		<span className="flex items-center gap-1 text-sm text-body">
			<Icon name={icon} className="h-6 w-6 shrink-0" aria-hidden />
			{label}
		</span>
		{children}
	</div>
);

const DATA_KIND_ROWS: { kind: NodeType; icon: IconName; label: string }[] = [
	{ kind: 'table', icon: IconName.Table, label: 'Tables' },
	{ kind: 'view', icon: IconName.View, label: 'Views' },
	{ kind: 'materializedView', icon: IconName.MaterializedView, label: 'Materialized Views' },
];

/**
 * The data-layer "Settings" menu (Figma "Exploration / Settings Menu", Data Exploration):
 * filter by schema, which data objects to view, whether to show their details, and
 * the canvas environment. Only what the graph carries data for is offered.
 */
export const ExplorationSettings = ({
	schemas,
	hiddenSchemaIds,
	onHiddenSchemaIdsChange,
	hiddenKinds,
	onToggleKind,
	showDetails,
	onShowDetailsChange,
	showGrid,
	onShowGridChange,
	showEdges,
	onShowEdgesChange,
	onReset,
}: ExplorationSettingsProps) => {
	const [schemasOpen, setSchemasOpen] = useState(false);
	const filtered = hiddenSchemaIds.size > 0;

	return (
		<Popover
			align={PopoverAlign.Right}
			panelClassName="w-[266px] p-3"
			trigger={({ open, toggle }) => (
				<button
					type="button"
					onClick={toggle}
					aria-expanded={open}
					className="flex h-10 cursor-pointer items-center gap-1 rounded-lg border border-transparent bg-surface-default px-3 text-sm text-body shadow-menu transition-colors hover:border-action-selected hover:bg-action-light-hover hover:text-action-text"
				>
					<Icon name={IconName.Settings} className="h-6 w-6 shrink-0" aria-hidden />
					Settings
				</button>
			)}
		>
			{() => (
				<div className="flex flex-col">
					<SectionLabel
						action={
							<button
								type="button"
								onClick={onReset}
								className="cursor-pointer text-link hover:text-[var(--color-link-hover)]"
							>
								Reset
							</button>
						}
					>
						Filter by
					</SectionLabel>
					<Row icon={IconName.Schema} label="Schemas">
						<button
							type="button"
							onClick={() => setSchemasOpen((open) => !open)}
							aria-expanded={schemasOpen}
							disabled={schemas.length === 0}
							className="flex h-6 w-[100px] cursor-pointer items-center justify-between rounded-lg border border-action py-px pl-2 pr-1 text-xs text-action-text disabled:cursor-default disabled:opacity-50"
						>
							{filtered ? 'Filtered' : 'All'}
							<Icon
								name={IconName.ChevronRight}
								className={`h-6 w-6 shrink-0 ${schemasOpen ? '-rotate-90' : 'rotate-90'}`}
								aria-hidden
							/>
						</button>
					</Row>
					{schemasOpen && (
						<ul className="mb-1 ml-8 max-h-48 overflow-y-auto">
							{schemas.map((schema) => (
								<li key={schema.id}>
									<label className="flex cursor-pointer items-center gap-1 py-0.5 text-sm text-body">
										<Checkbox
											checked={!hiddenSchemaIds.has(schema.id)}
											onChange={(checked) => {
												const next = new Set(hiddenSchemaIds);
												if (checked) next.delete(schema.id);
												else next.add(schema.id);
												onHiddenSchemaIdsChange(next);
											}}
										/>
										<span className="min-w-0 truncate">{schema.name}</span>
									</label>
								</li>
							))}
						</ul>
					)}

					<Divider />
					<SectionLabel>Data to View</SectionLabel>
					{DATA_KIND_ROWS.map((row) => (
						<Row key={row.kind} icon={row.icon} label={row.label}>
							<Toggle
								checked={!hiddenKinds.has(row.kind)}
								onChange={() => onToggleKind(row.kind)}
								aria-label={row.label}
							/>
						</Row>
					))}

					<Divider />
					<SectionLabel>Informations to View</SectionLabel>
					<Row icon={IconName.Description} label="Details">
						<Toggle
							checked={showDetails}
							onChange={onShowDetailsChange}
							aria-label="Details"
						/>
					</Row>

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
