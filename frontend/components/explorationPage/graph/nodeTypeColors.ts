// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { TableType } from '../../../enums/datasources';

export type NodeType =
	| 'term'
	| 'table'
	| 'view'
	| 'materializedView'
	| 'dynamicTable'
	| 'schema'
	| 'column'
	| 'columnAttribute'
	| 'sqlAttribute'
	| 'sql'
	| 'customAnalysis';

// Each node type uses its AO object color (Figma: Objects/*) so the graph, legend and
// cards match the design system. Canvas drawing needs literal hex, so the values are
// mirrored here from the `--color-obj-*` tokens in `globals.css`.
const SQL_OBJECT_ICON_COLOR = '#da4430'; // AO obj-project
const TABLE_OBJECT_ICON_COLOR = '#f19f7a'; // AO obj-table
const TERM_OBJECT_ICON_COLOR = '#a7cb77'; // AO obj-term
const COLUMN_ATTRIBUTE_OBJECT_ICON_COLOR = '#4c6bba'; // AO obj-visualization
const CUSTOM_ANALYSIS_OBJECT_ICON_COLOR = '#bb3bdc'; // AO obj-analysis
const SQL_ATTRIBUTE_OBJECT_ICON_COLOR = '#f3c65b'; // AO obj-metric
const COLUMN_OBJECT_ICON_COLOR = '#da308b'; // AO obj-column
const VIEW_OBJECT_ICON_COLOR = '#7ac297'; // AO obj-published-ds (System Tag "View")
const MATERIALIZED_VIEW_OBJECT_ICON_COLOR = '#2da9d7'; // Figma Exploration nodes: Materialized View
const SCHEMA_OBJECT_ICON_COLOR = '#7cd49f'; // AO obj-schema

/**
 * Each type's own accent color — used on the canvas as a node's border (see
 * `NODE_TYPE_BORDER_COLOR`'s own former doc comment in `GraphCanvas.tsx`)
 * and, via this same map, as the swatch color for its entry in
 * `ExplorationView.tsx`'s "Viewing: ..." legend — one source of truth so the
 * two never drift apart.
 */
export const NODE_TYPE_ACCENT_COLOR: Record<NodeType, string> = {
	term: TERM_OBJECT_ICON_COLOR,
	table: TABLE_OBJECT_ICON_COLOR,
	view: VIEW_OBJECT_ICON_COLOR,
	materializedView: MATERIALIZED_VIEW_OBJECT_ICON_COLOR,
	dynamicTable: '#0d9488',
	schema: SCHEMA_OBJECT_ICON_COLOR,
	column: COLUMN_OBJECT_ICON_COLOR,
	columnAttribute: COLUMN_ATTRIBUTE_OBJECT_ICON_COLOR,
	sqlAttribute: SQL_ATTRIBUTE_OBJECT_ICON_COLOR,
	sql: SQL_OBJECT_ICON_COLOR,
	customAnalysis: CUSTOM_ANALYSIS_OBJECT_ICON_COLOR,
};

/**
 * The same AO object colors in dark mode (the Dark values of Objects/*, mirrored from the
 * `--color-obj-*` tokens in `globals.css`).
 */
export const NODE_TYPE_ACCENT_COLOR_DARK: Record<NodeType, string> = {
	term: '#b6d48b', // AO obj-term
	table: '#f4aa90', // AO obj-table
	view: '#70c1d7', // System Tag "View" (dark)
	materializedView: '#2da9d7', // Figma Exploration nodes: Materialized View
	dynamicTable: '#0d9488',
	schema: '#90dec4', // AO obj-schema
	column: '#e34ba0', // AO obj-column
	columnAttribute: '#5d8fb3', // AO obj-visualization
	sqlAttribute: '#f5ca63', // AO obj-metric
	sql: '#e55c4c', // AO obj-project
	customAnalysis: '#b160e8', // AO obj-analysis
};

/**
 * The text/icon colour of each type's AO "System Tag" (✓System Tags page): the darker
 * Object Visual (`--color-objv-*`) value in light mode.
 */
export const NODE_TYPE_TAG_TEXT_COLOR: Record<NodeType, string> = {
	term: '#58762d',
	table: '#b94714',
	view: '#377750',
	materializedView: '#2da9d7',
	dynamicTable: '#0d9488',
	schema: '#287b49',
	column: '#b62171',
	columnAttribute: '#4361ae',
	sqlAttribute: '#845e03',
	sql: '#b63321',
	customAnalysis: '#a123c1',
};

/** The same System Tag text/icon colours in dark mode (Tags - Dark). */
export const NODE_TYPE_TAG_TEXT_COLOR_DARK: Record<NodeType, string> = {
	term: '#b6d48b',
	table: '#f4aa90',
	view: '#70c1d7',
	materializedView: '#2da9d7',
	dynamicTable: '#0d9488',
	schema: '#90dec4',
	column: '#ea77b7',
	columnAttribute: '#7ca5c2',
	sqlAttribute: '#f5ca63',
	sql: '#eb8074',
	customAnalysis: '#c284ed',
};

/** The Exploration kind of a Data-layer node. */
export const dataNodeKind = (tableType: TableType): NodeType =>
	tableType === TableType.DYNAMIC_TABLE
		? 'dynamicTable'
		: tableType === TableType.VIEW
			? 'view'
			: tableType === TableType.MATERIALIZED_VIEW
				? 'materializedView'
				: 'table';

/** Data objects are drawn as rounded squares; everything else is a circle. */
export const isSquareKind = (kind: NodeType): boolean =>
	kind === 'dynamicTable' || kind === 'table' || kind === 'view' || kind === 'materializedView';
