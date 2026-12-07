// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

export type NodeType =
	| 'term'
	| 'table'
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
const TERM_OBJECT_ICON_COLOR = '#47bac5'; // AO obj-term
const COLUMN_ATTRIBUTE_OBJECT_ICON_COLOR = '#4c6bba'; // AO obj-visualization
const CUSTOM_ANALYSIS_OBJECT_ICON_COLOR = '#bb3bdc'; // AO obj-analysis
const SQL_ATTRIBUTE_OBJECT_ICON_COLOR = '#f3c65b'; // AO obj-metric
const COLUMN_OBJECT_ICON_COLOR = '#da308b'; // AO obj-column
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
	term: '#5ec4dc', // AO obj-term
	table: '#f4aa90', // AO obj-table
	schema: '#90dec4', // AO obj-schema
	column: '#e34ba0', // AO obj-column
	columnAttribute: '#5d8fb3', // AO obj-visualization
	sqlAttribute: '#f5ca63', // AO obj-metric
	sql: '#e55c4c', // AO obj-project
	customAnalysis: '#b160e8', // AO obj-analysis
};
