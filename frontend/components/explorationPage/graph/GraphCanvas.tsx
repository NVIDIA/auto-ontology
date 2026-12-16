// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import { useEffect, useMemo, useRef } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { UndirectedGraph } from 'graphology';
import Sigma from 'sigma';
import type { EdgeDisplayData, MouseCoords, NodeDisplayData } from 'sigma/types';
import { forceSimulation, forceManyBody, forceLink, forceCollide, forceX, forceY } from 'd3-force';
import type { SimulationNodeDatum, SimulationLinkDatum } from 'd3-force';
import { createNodeBorderProgram } from '@sigma/node-border';
import type {
	NodeHoverDrawingFunction,
	NodeLabelDrawingFunction,
	NodeProgramType,
} from 'sigma/rendering';

import { Icon, IconName } from '@/common/icons';
import { ExplorationLayer } from '@/enums/exploration';
import type { ExplorationGraph } from '@/types/exploration';
import {
	NODE_TYPE_ACCENT_COLOR,
	NODE_TYPE_ACCENT_COLOR_DARK,
	NODE_TYPE_TAG_TEXT_COLOR,
	NODE_TYPE_TAG_TEXT_COLOR_DARK,
} from './nodeTypeColors';
import {
	NODE_BAND_PX,
	NODE_OUTLINE_PX,
	NodeSquareProgram,
	SQUARE_CORNER_RATIO,
} from './NodeSquareProgram';
import { dataNodeKind, isSquareKind, type NodeType } from './nodeTypeColors';

export type HoveredNode = {
	id: string;
	x: number;
	y: number;
};

// A node's border reuses its own icon accent color (rather than a single
// neutral outline for every kind) so the ring reads as "this node's own
// color, just more saturated" instead of a generic UI chrome line — the same
// pastel-fill/vivid-accent pairing this file uses throughout.
// `NODE_TYPE_ACCENT_COLOR` lives in `nodeTypeColors.ts` (rather than here)
// so `ExplorationView.tsx`'s own "Viewing: ..." legend can color its
// per-kind swatches with these exact same values too, without a
// value-level import of this file — see that module's own doc comment.
const NODE_TYPE_BORDER_COLOR = NODE_TYPE_ACCENT_COLOR;

// A fixed screen-pixel width (via the border program's `mode: 'pixels'`
// below) rather than a fraction of the node's radius, so the ring reads the
// same crisp thickness on a small Column node and a large hub Table alike.
// 4 CSS px. Sigma's border program already scales its pixel sizes by the device pixel
// ratio, so these are plain CSS px values (no devicePixelRatio factor).
const NODE_BORDER_WIDTH = NODE_OUTLINE_PX;
const NODE_HOVER_RING_WIDTH = 12;

// Figma Exploration nodes: a 4px accent outline, then an 8px white band, then the
// tinted disc (the node's own `color`). `bandColor` is white in light mode and
// follows the canvas in dark mode.
const NODE_BAND_WIDTH = NODE_BAND_PX;
const NodeCircleBorderProgram = createNodeBorderProgram({
	borders: [
		{ size: { value: NODE_BORDER_WIDTH, mode: 'pixels' }, color: { attribute: 'borderColor' } },
		{ size: { value: NODE_BAND_WIDTH, mode: 'pixels' }, color: { attribute: 'bandColor' } },
		{ size: { fill: true }, color: { attribute: 'color' } },
	],
});

// Sigma always redraws whichever node is currently under the mouse a
// second time, on its own WebGL layer stacked *above* the one captions are
// drawn on — purely so a hovered node visually sits in front of any
// overlapping siblings. For Sigma's own default label placement (beside the
// node) that second draw doesn't matter, but `drawNodeLabel` below instead
// draws each caption centered *inside* its own node's circle — so
// redrawing that same opaque disc a second time, on a layer
// above the one the caption was just drawn on, blots it right back out, in
// the exact place users look right when they mouse over a node. Bringing
// hovered/active nodes to the front is already handled by the `zIndex`
// reducer output below (sorted within the *normal* node layer), so this
// second draw is redundant for us — swapping in a program that renders
// nothing keeps the caption visible under the cursor instead of losing it.
class NoopNodeProgram {
	drawLabel: NodeLabelDrawingFunction | undefined;

	drawHover: NodeHoverDrawingFunction | undefined;

	kill(): void {
		// Nothing was ever allocated for this no-op program.
	}

	reallocate(): void {
		// Nothing to allocate — see the class comment above.
	}

	process(): void {
		// Nothing to process — see the class comment above.
	}

	render(): void {
		// Nothing to render — see the class comment above.
	}
}

// The canvas is plain WebGL/Canvas2D, not DOM, so it can't pick up Tailwind's
// `dark:` variants — node/label colors have to be swapped by hand based on
// the OS-level color scheme instead. Light values are pale tints of each
// type's own `NODE_TYPE_ACCENT_COLOR` hue (the same pastel-fill/vivid-accent
// node styling used throughout, with evenly spread hues — see that module's
// own doc comment); dark values are muted
// tints of the same hues (rather than that same near-white pastel) so nodes
// read as colored shapes instead of glowing white blobs against a black
// canvas.
const LABEL_COLOR_LIGHT = '#171b20'; // AO text heading (--color-heading)
const LABEL_COLOR_DARK = '#ffffff'; // AO text heading, dark
const LABEL_DETAIL_COLOR_LIGHT = '#85878a'; // Texts/Secondary
const LABEL_DETAIL_COLOR_DARK = '#a0a3a8';

// Matches the `bg-surface-header`/`` canvas backdrop set by
// `ExplorationData.tsx`, so dimmed nodes below can be pre-mixed toward it.
const CANVAS_BACKGROUND_LIGHT = '#f5f7f9';
const CANVAS_BACKGROUND_DARK = '#121214';

// AO icon drawn inside each node, per kind (same glyphs as the legend chips).
const NODE_KIND_ICON: Record<NodeType, IconName> = {
	term: IconName.Terms,
	table: IconName.Table,
	view: IconName.View,
	materializedView: IconName.MaterializedView,
	schema: IconName.Schema,
	column: IconName.Column,
	columnAttribute: IconName.Attributes,
	sqlAttribute: IconName.SystemMetric,
	sql: IconName.CodeBracket,
	customAnalysis: IconName.Analyses,
};

// Canvas can't draw a React icon, so each kind's AO svg is rendered once to
// markup and loaded as an image per accent colour.
const nodeIconImages = new Map<string, HTMLImageElement>();
// Redraw once an icon finishes loading: after the layout settles nothing else repaints, so
// a colour not drawn yet (e.g. the dark-mode accents) would otherwise stay missing.
const iconLoadListeners = new Set<() => void>();
const getNodeIconImage = (kind: NodeType, color: string): HTMLImageElement | null => {
	if (typeof Image === 'undefined') return null;
	const key = `${kind}:${color}`;
	const cached = nodeIconImages.get(key);
	if (cached) return cached;
	const markup = renderToStaticMarkup(<Icon name={NODE_KIND_ICON[kind]} />).replace(
		/currentColor/g,
		color,
	);
	const image = new Image();
	image.onload = () => iconLoadListeners.forEach((listener) => listener());
	image.src = `data:image/svg+xml;charset=utf-8,${encodeURIComponent(markup)}`;
	nodeIconImages.set(key, image);
	return image;
};

const prefersDarkMode = () =>
	typeof document !== 'undefined' && document.documentElement.dataset.theme === 'dark';

// The accent colour (`--color-action`, Settings > Themes): Term nodes and the exploration
// lines follow it. Lines are the action at 40% over white in light mode and over the
// canvas in dark mode; the lines of the selected node are the action colour itself.
const actionColor = () => {
	if (typeof document === 'undefined') return DEFAULT_ACTION_COLOR;
	const value = getComputedStyle(document.documentElement)
		.getPropertyValue('--color-action')
		.trim();
	return /^#[0-9a-f]{6}$/i.test(value) ? value : DEFAULT_ACTION_COLOR;
};
const DEFAULT_ACTION_COLOR = '#76b900';

const edgeColor = (isDark: boolean) =>
	isDark
		? mixTowardColor(actionColor(), CANVAS_BACKGROUND_DARK, 0.4)
		: mixTowardColor(actionColor(), '#ffffff', 0.4);

const hexToRgb = (hex: string) => {
	const value = hex.replace('#', '');
	return [
		parseInt(value.substring(0, 2), 16),
		parseInt(value.substring(2, 4), 16),
		parseInt(value.substring(4, 6), 16),
	] as const;
};

/** Converts a `#rrggbb` color into an `rgba(...)` string at the given alpha. */
const withAlpha = (hex: string, alpha: number) => {
	const [r, g, b] = hexToRgb(hex);
	return `rgba(${r}, ${g}, ${b}, ${alpha})`;
};

// Sigma's own node programs read a plain (non-`rgba`) hex `color` attribute,
// so a dimmed node needs its own pre-mixed hex color rather than a
// translucent `rgba(...)` layered over whatever's behind it — the approach
// that works fine for edges below, which really are drawn as translucent
// strokes over one another. Pre-mixing toward the canvas background as a
// *flat, fully-opaque* color instead means dimmed nodes end up looking like
// an honest faded copy of the active ones rather than blending toward white.
const mixTowardColor = (hex: string, target: string, opacity: number) => {
	const [r1, g1, b1] = hexToRgb(hex);
	const [r2, g2, b2] = hexToRgb(target);
	const mix = (a: number, b: number) =>
		Math.round(a * opacity + b * (1 - opacity))
			.toString(16)
			.padStart(2, '0');
	return `#${mix(r1, r2)}${mix(g1, g2)}${mix(b1, b2)}`;
};

// Node fills follow the design system's "Object BG/*": each object color at the tag tint, laid over
// the canvas backdrop. Flattened here because Sigma's node programs take an opaque hex.
// Figma Exploration nodes: the accent at 20% over white (measured from the Normal nodes).
const OBJECT_BG_OPACITY = 0.2;
const objectFills = (accents: Record<NodeType, string>, canvas: string) =>
	Object.fromEntries(
		(Object.keys(accents) as NodeType[]).map((type) => [
			type,
			mixTowardColor(accents[type], canvas, OBJECT_BG_OPACITY),
		]),
	) as Record<NodeType, string>;
const NODE_TYPE_COLOR_LIGHT = objectFills(NODE_TYPE_ACCENT_COLOR, '#ffffff');
const NODE_TYPE_COLOR_DARK = objectFills(NODE_TYPE_ACCENT_COLOR_DARK, CANVAS_BACKGROUND_DARK);

// How much of the original color survives in a dimmed node — applied
// uniformly to both the disc and its border (see
// `NODE_TYPE_BORDER_COLOR_DIMMED_LIGHT`/`_DARK` below) so a dimmed node
// reads as the exact same node, just faded. Kept low so active/connected
// nodes (drawn at full color) stand out clearly against the dimmed ones
// rather than reading as a similar, only-slightly-lighter hue.
const NODE_DIMMED_OPACITY = 0.3;

// Flat, opaque fade of every colour in `colors` toward `canvas`.
const fadeToward = (colors: Record<NodeType, string>, canvas: string) =>
	Object.fromEntries(
		(Object.keys(colors) as NodeType[]).map((type) => [
			type,
			mixTowardColor(colors[type], canvas, NODE_DIMMED_OPACITY),
		]),
	) as Record<NodeType, string>;

const NODE_TYPE_COLOR_DIMMED_LIGHT: Record<NodeType, string> = fadeToward(
	NODE_TYPE_COLOR_LIGHT,
	CANVAS_BACKGROUND_LIGHT,
);
const NODE_TYPE_COLOR_DIMMED_DARK: Record<NodeType, string> = fadeToward(
	NODE_TYPE_COLOR_DARK,
	CANVAS_BACKGROUND_DARK,
);

// Faded the same way as `NODE_TYPE_COLOR_DIMMED_LIGHT`/`_DARK` above so a
// dimmed node's ring fades in step with its disc.
const NODE_TYPE_BORDER_COLOR_DIMMED_LIGHT: Record<NodeType, string> = fadeToward(
	NODE_TYPE_BORDER_COLOR,
	CANVAS_BACKGROUND_LIGHT,
);
const NODE_TYPE_BORDER_COLOR_DIMMED_DARK: Record<NodeType, string> = fadeToward(
	NODE_TYPE_BORDER_COLOR,
	CANVAS_BACKGROUND_DARK,
);

// Every edge uses the one solid AO Grey 300; only line thickness (see
// `edgeReducer` below) signals emphasis.

// Dimmed edges (unrelated to the active node) mix toward the canvas background
// as a flat, opaque color (same trick used for dimmed nodes above).
const EDGE_DIMMED_OPACITY_LIGHT = 0.8;
const EDGE_DIMMED_OPACITY_DARK = 0.7;
// How much of a dimmed node's icon and caption stays visible.
const NODE_DIMMED_CONTENT_ALPHA = 0.4;

const getEdgeColors = (isDark: boolean) => {
	const canvasBackground = isDark ? CANVAS_BACKGROUND_DARK : CANVAS_BACKGROUND_LIGHT;
	const dimmedOpacity = isDark ? EDGE_DIMMED_OPACITY_DARK : EDGE_DIMMED_OPACITY_LIGHT;
	return {
		base: edgeColor(isDark),
		active: actionColor(),
		dimmed: mixTowardColor(edgeColor(isDark), canvasBackground, dimmedOpacity),
	};
};

// How close (screen px) the pointer must be to a line to hover or click it.
const EDGE_HIT_RADIUS_PX = 6;

// Width of the lines touching the selected node (or lying on a highlighted path).
const SELECTED_EDGE_SIZE = 2.5;

// Below this zoom (the percentage `ZoomControls` shows, as a fraction) a caption is too small to read,
// and a name drawn that small only clutters: it shows as three dots instead.
const LABEL_MIN_ZOOM = 0.35;

// Captions also fall back to dots when they would crowd the canvas: the share of the visible area
// the captions of the nodes in view would cover (a node and its caption take about 90 x 40 px). Dots start above
// the first number and captions come back below the second, so it does not flicker at the edge.
const CAPTION_AREA_PX = 90 * 40;
const DENSE_CAPTIONS_ON = 0.35;
const DENSE_CAPTIONS_OFF = 0.25;
const DENSITY_REFRESH_MS = 150;

// How close the camera is ever allowed to zoom in — the `minCameraRatio`
// Sigma setting below.
const MIN_CAMERA_RATIO = 0.2;
// Node radii (Sigma sizes are radii).
// Node radii (half of the previous Cytoscape diameters, since Sigma sizes are radii).
// Figma Exploration nodes: 32 / 50 / 66 / 82px diameters (Unused / Low / Medium / High).
const getNodeRadius = (relationshipCount: number) => {
	if (relationshipCount >= 8) return 41;
	if (relationshipCount >= 4) return 33;
	if (relationshipCount >= 1) return 25;
	return 16;
};

// Schema/column/columnAttribute/sqlAttribute/sql/customAnalysis nodes have
// no `relationshipCount` of their own (they're structural/leaf, not
// analytical), so they get one fixed size each instead of scaling like
// tables/terms do — small enough that a table's whole column list (or a
// term's whole attribute list) doesn't dominate the canvas once expanded.
const NODE_TYPE_FIXED_SIZE: Partial<Record<NodeType, number>> = {
	schema: 26,
	column: 14,
	columnAttribute: 14,
	sqlAttribute: 14,
	sql: 14,
	customAnalysis: 14,
};

const getNodeSize = (kind: NodeType, relationshipCount: number) =>
	NODE_TYPE_FIXED_SIZE[kind] ?? getNodeRadius(relationshipCount);

/** Attributes stored on every Sigma/graphology node for the Exploration graph. */
type GraphNodeAttributes = {
	x: number;
	y: number;
	size: number;
	label: string;
	color: string;
	/** Sigma program: data objects are `square`, the rest `circle`. */
	type: 'circle' | 'square';
	kind: NodeType;
	/** Data objects only: the schema they belong to, and their "database • schema" line. */
	schemaId?: string;
	detail?: string;
	/** Read by `NodeBorderProgram` (see `NodeCircleBorderProgram` above). */
	borderColor: string;
	/** Band between the outline and the tinted disc; set per frame by the node reducer. */
	bandColor?: string;
};

/** Attributes stored on every Sigma/graphology edge for the Exploration graph. */
type GraphEdgeAttributes = {
	color: string;
	size: number;
	/**
	 * `relationship` edges come from the base graph payload (shared SQL/FK
	 * between tables, or shared-table between terms) and are clickable —
	 * selecting one shows the real hop chain behind it (see
	 * `ExplorationView`'s `highlightedPath`) rather than naming the
	 * relationship type(s) on the edge itself. `structural` edges are added
	 * by `addExpansion` (table→schema, table→column, table→term) and are
	 * click-inert.
	 */
	/**
	 * `connection` edges are the base Data-layer links between two tables: hovering shows a
	 * "View Connection" tooltip and clicking opens that link's query details.
	 */
	kind: 'relationship' | 'structural' | 'connection';
};

/** A d3-force particle mirroring one graphology node, kept in sync by ID. */
type SimNode = SimulationNodeDatum & { id: string; size: number; satellite: boolean };
// Nodes that belong to one owner (a table's columns, a term's attributes): they hug it instead of
// spreading over the canvas, so the owner stays visible as the hub of its own cluster.
const SATELLITE_KINDS = new Set<NodeType>(['column', 'columnAttribute', 'sqlAttribute']);
const SATELLITE_LINK_DISTANCE = 150;
const SATELLITE_CHARGE = -250;
type SimLink = SimulationLinkDatum<SimNode>;

/**
 * One node to graft onto the live graph from `GraphController.addExpansion`.
 * `kind` can be any `NodeType` — a Table expansion only ever grafts on
 * `schema`/`column`/`term` nodes, but a Term expansion (see `expandTermNode`
 * in `ExplorationView.tsx`) grafts on the `table`/`term` nodes it links to
 * (some of which may already be permanent nodes on the base graph — see
 * `GraphController`'s own doc comment for how those are told apart) plus
 * its own `columnAttribute`/`sqlAttribute` nodes.
 */
export type ExpansionNodeInput = {
	id: string;
	kind: NodeType;
	label: string;
	/** Owning schema, so the Schemas filter (`hiddenSchemaIds`) can hide a grafted node with its schema's other nodes. */
	schemaId?: string;
	/** The line under the caption while Settings > Details is on. */
	detail?: string;
};

/** One edge to graft onto the live graph from `GraphController.addExpansion`. */
export type ExpansionEdgeInput = {
	source: string;
	target: string;
};

/**
 * Imperative handle shared with `ZoomControls`/`ExplorationView`. `addExpansion`
 * mutates the live graphology graph and d3-force simulation directly instead of
 * going through the `graph` prop, so growing the graph on a node click doesn't
 * replay the full teardown/rebuild (and its fade-out/re-scatter/fade-in intro)
 * that a `graph` prop change triggers below.
 */
export type GraphController = {
	getCamera: () => ReturnType<Sigma<GraphNodeAttributes, GraphEdgeAttributes>['getCamera']>;
	refresh: () => void;
	/**
	 * Re-derives the frozen graph-to-viewport mapping (see `setCustomBBox`
	 * below) from every node's *current* position — including any node
	 * dragged/pinned outside the last-frozen box — then re-renders. Plain
	 * `refresh()` above only reprocesses/re-renders against whatever box is
	 * already frozen; it never touches that box itself, so it can't bring a
	 * node dragged past it back into frame. This is what `ZoomControls`'
	 * "reset view" actually needs to recover one.
	 */
	resetExtent: () => void;
	/**
	 * Pans/zooms the camera to bring the given node into view when it's
	 * currently off-screen (a no-op when it's already visible) — the same
	 * "only move the camera when it actually needs to" behavior
	 * `addExpansion` gets from `focusExpansionIfOffscreen` below, exposed
	 * standalone for callers that select a node without expanding it (e.g.
	 * picking a result from the search dropdown or a `?semanticId=`/
	 * `?dataId=` deep link).
	 */
	focusNode: (nodeId: string) => void;
	/**
	 * Also pans/zooms the camera to bring the origin and its newly-connected
	 * nodes into view when any of them land off-screen — see
	 * `focusExpansionIfOffscreen`'s own comment below for why that matters
	 * most for a Term's expansion onto Tables elsewhere in the base graph.
	 * A no-op camera-wise when everything's already visible.
	 */
	addExpansion: (
		originNodeId: string,
		nodes: ExpansionNodeInput[],
		edges: ExpansionEdgeInput[],
	) => void;
	/**
	 * Reverses one origin's `addExpansion` call (a double click collapsing a
	 * table or term back down). Nodes/edges shared with another still-live
	 * expansion (e.g. a Schema or Term reachable from two expanded tables, or
	 * a structural edge two different expansions both grafted) are kept —
	 * only removed once every origin referencing them has been collapsed.
	 * That includes the origin node itself: if it has its own still-live
	 * expansion rooted on it (e.g. a Column grafted by a Table's expansion,
	 * then separately double-clicked to graft its own children), it stays
	 * put — collapsing whichever expansion first grafted it on must never
	 * orphan its own children. A node that was already part of the *base*
	 * graph when this origin expanded onto it (e.g. a Term expanding onto
	 * one of its tables that's already on the graph) is never removed at
	 * all, no matter how many origins referenced it — only nodes an
	 * expansion itself created are ever dropped. Returns the node ids that
	 * were actually dropped from the graph (which may include the origin
	 * itself) so callers can prune their own id → entity lookups, or `null`
	 * if this origin has no recorded expansion yet (e.g. its `addExpansion`
	 * fetch is still in flight) — callers use that to know a pending expand
	 * should be cancelled instead of grafted on once it resolves.
	 */
	removeExpansion: (originNodeId: string) => string[] | null;
	/**
	 * Calls `listener` now and after every node add/drop with how many nodes
	 * of each kind are on the live graph (base nodes plus any expansion), so
	 * the legend can list only the kinds actually visible. Returns the
	 * unsubscribe function.
	 */
	subscribeNodeKinds: (
		listener: (counts: Partial<Record<NodeType, number>>) => void,
	) => () => void;
};

const buildGraphologyGraph = (
	graph: ExplorationGraph,
	nodeTypeColor: Record<NodeType, string>,
	edgeColor: string,
	containerAspectRatio: number,
) => {
	const graphology = new UndirectedGraph<GraphNodeAttributes, GraphEdgeAttributes>();

	graph.nodes.forEach((node) => {
		const kind: NodeType =
			node.layer === ExplorationLayer.Data ? dataNodeKind(node.nodeType) : 'term';
		graphology.addNode(node.id, {
			x: 0,
			y: 0,
			size: getNodeSize(kind, node.relationshipCount),
			label: node.layer === ExplorationLayer.Data ? node.name.toUpperCase() : node.name,
			color: nodeTypeColor[kind],
			type: isSquareKind(kind) ? 'square' : 'circle',
			kind,
			schemaId: node.layer === ExplorationLayer.Data ? node.schemaId : undefined,
			detail:
				node.layer === ExplorationLayer.Data
					? `${node.databaseName} • ${node.schemaName}`
					: undefined,
			borderColor: NODE_TYPE_BORDER_COLOR[kind],
		});
	});

	graph.links.forEach((link) => {
		if (!graphology.hasNode(link.source) || !graphology.hasNode(link.target)) return;
		if (link.source === link.target || graphology.hasEdge(link.source, link.target)) return;
		// A Data-layer (Table↔Table) edge used to open its own `LinkPathCard`
		// with the SQL query/foreign key behind it — no longer wanted, so
		// these are drawn as plain `structural` edges instead: click-inert,
		// so hover keeps the canvas `grab` cursor rather than `pointer` (see
		// `syncCanvasCursor`). A Semantic-layer (Term↔Term) edge still
		// opens its own `connection` card, so it keeps the `relationship` kind.
		const isDataLayerEdge = isSquareKind(graphology.getNodeAttribute(link.source, 'kind'));
		graphology.addEdgeWithKey(`${link.source}:${link.target}`, link.source, link.target, {
			color: edgeColor,
			size: 2,
			kind: isDataLayerEdge ? 'connection' : 'relationship',
		});
	});

	// Nodes just need *some* non-zero, non-overlapping starting position
	// before the force simulation below can take over; a plain random
	// scatter (rather than a perfect circle) is enough, since d3-force
	// doesn't need — and shouldn't get — a pre-arranged shape to relax away
	// from. Sigma auto-fits whatever bounding box the nodes occupy to the
	// container on every frame, but it preserves aspect ratio rather than
	// stretching — so a square-ish scatter inside a wide container would
	// only fill the height, leaving big empty margins on the sides instead
	// of the "spread across the whole page" look from before the Sigma
	// migration. Shaping the scatter after the container's own aspect ratio
	// avoids that from the very first frame, before physics has even had a
	// chance to run.
	const area = Math.max(200 * 200, graphology.order * 6000);
	const scatterHeight = Math.sqrt(area / containerAspectRatio);
	const scatterWidth = scatterHeight * containerAspectRatio;
	graphology.forEachNode((node) => {
		graphology.mergeNodeAttributes(node, {
			x: (Math.random() - 0.5) * scatterWidth,
			y: (Math.random() - 0.5) * scatterHeight,
		});
	});

	return graphology;
};

/**
 * Node/edge ids to keep at full color while everything else on the canvas
 * dims — the same visual treatment `nodeReducer`/`edgeReducer` already give
 * an active node's neighbourhood, generalized so selecting an edge (see
 * `ExplorationView`'s `highlightedPath`) can highlight the real hop chain
 * behind it instead. Takes precedence over `activeNodeId`'s own dimming
 * while set.
 */
export type HighlightedPath = {
	nodeIds: string[];
	/** Edge keys in the same `${source}:${target}` form used everywhere else. */
	edgeKeys: string[];
};

type GraphCanvasProps = {
	graph: ExplorationGraph;
	activeNodeId: string | null;
	highlightedPath: HighlightedPath | null;
	/** Node kinds hidden by the legend filter (with every line touching them). */
	hiddenKinds: ReadonlySet<NodeType>;
	/** Schema ids switched off in Settings (their data objects and lines are hidden). */
	hiddenSchemaIds: ReadonlySet<string>;
	/** When set, only these Terms are shown (Settings > Certification / Tags); null shows all. */
	visibleTermIds: ReadonlySet<string> | null;
	/** When set, only these data objects are shown (Settings > Tags); null shows all. */
	visibleDataIds: ReadonlySet<string> | null;
	/** Settings > Details: a "database • schema" line under each data object's name. */
	showDetails: boolean;
	/** Settings > Relationship View: draws the lines between nodes. */
	showEdges: boolean;
	/** Clicking empty canvas — deselects whatever node/edge is active. */
	onSelectNode: (nodeId: string | null) => void;
	onSelectEdge: (edgeId: string) => void;
	/** Single-clicking a node — selects/opens it (its side panel), without
	 * touching its expansion state. Sigma still tells this apart from a
	 * node drag (see `draggedEventsTolerance` in its own mouse captor), so
	 * this doesn't fire while repositioning a node. */
	onClickNode: (nodeId: string) => void;
	/** Double-clicking a node — toggles expanding/collapsing a table, or a
	 * term grafted onto the graph by expanding one, on top of whatever
	 * `onClickNode` already did for the click that started this double
	 * click. */
	onDoubleClickNode: (nodeId: string) => void;
	onHoverNode: (hoveredNode: HoveredNode | null) => void;
	/** A Data-layer connection under the cursor (null once it leaves). */
	onHoverEdge: (hoveredEdge: HoveredNode | null) => void;
	/** A Data-layer connection was clicked. */
	onOpenConnection: (edgeId: string) => void;
	onControllerChange: (controller: GraphController | null) => void;
};

/** Sigma.js-backed graph canvas shared by both the semantic and data Exploration layers. */
export const GraphCanvas = ({
	graph,
	activeNodeId,
	highlightedPath,
	hiddenKinds,
	hiddenSchemaIds,
	visibleTermIds,
	visibleDataIds,
	showDetails,
	showEdges,
	onSelectNode: onSelectNodeProp,
	onSelectEdge: onSelectEdgeProp,
	onClickNode: onClickNodeProp,
	onDoubleClickNode: onDoubleClickNodeProp,
	onHoverNode: onHoverNodeProp,
	onHoverEdge: onHoverEdgeProp,
	onOpenConnection: onOpenConnectionProp,
	onControllerChange: onControllerChangeProp,
}: GraphCanvasProps) => {
	// The mount effect below rebuilds the renderer, which throws away the camera: the zoom and
	// the spot the user was looking at. The parent hands these over as fresh closures whenever
	// its own state moves (coming back to the tab refreshes some of it), so they are called
	// through a ref instead of being dependencies, and only a new `graph` rebuilds the view.
	const callbacksRef = useRef({
		onSelectNode: onSelectNodeProp,
		onSelectEdge: onSelectEdgeProp,
		onClickNode: onClickNodeProp,
		onDoubleClickNode: onDoubleClickNodeProp,
		onHoverNode: onHoverNodeProp,
		onHoverEdge: onHoverEdgeProp,
		onOpenConnection: onOpenConnectionProp,
		onControllerChange: onControllerChangeProp,
	});
	useEffect(() => {
		callbacksRef.current = {
			onSelectNode: onSelectNodeProp,
			onSelectEdge: onSelectEdgeProp,
			onClickNode: onClickNodeProp,
			onDoubleClickNode: onDoubleClickNodeProp,
			onHoverNode: onHoverNodeProp,
			onHoverEdge: onHoverEdgeProp,
			onOpenConnection: onOpenConnectionProp,
			onControllerChange: onControllerChangeProp,
		};
	});
	const stable = useMemo(
		() => ({
			onSelectNode: ((...args) =>
				callbacksRef.current.onSelectNode(...args)) as GraphCanvasProps['onSelectNode'],
			onSelectEdge: ((...args) =>
				callbacksRef.current.onSelectEdge(...args)) as GraphCanvasProps['onSelectEdge'],
			onClickNode: ((...args) =>
				callbacksRef.current.onClickNode(...args)) as GraphCanvasProps['onClickNode'],
			onDoubleClickNode: ((...args) =>
				callbacksRef.current.onDoubleClickNode(
					...args,
				)) as GraphCanvasProps['onDoubleClickNode'],
			onHoverNode: ((...args) =>
				callbacksRef.current.onHoverNode(...args)) as GraphCanvasProps['onHoverNode'],
			onHoverEdge: ((...args) =>
				callbacksRef.current.onHoverEdge(...args)) as GraphCanvasProps['onHoverEdge'],
			onOpenConnection: ((...args) =>
				callbacksRef.current.onOpenConnection(
					...args,
				)) as GraphCanvasProps['onOpenConnection'],
			onControllerChange: ((...args) =>
				callbacksRef.current.onControllerChange(
					...args,
				)) as GraphCanvasProps['onControllerChange'],
		}),
		[],
	);
	const {
		onSelectNode,
		onSelectEdge,
		onClickNode,
		onDoubleClickNode,
		onHoverNode,
		onHoverEdge,
		onOpenConnection,
		onControllerChange,
	} = stable;
	const containerRef = useRef<HTMLDivElement>(null);
	const activeNodeIdRef = useRef<string | null>(activeNodeId);
	const highlightedPathRef = useRef<{ nodeIds: Set<string>; edgeKeys: Set<string> } | null>(null);
	// The renderer itself, mirrored out of the big mount effect below so
	// these two small prop-sync effects can force a repaint right after
	// updating their ref. The node/edge reducers only ever read
	// `activeNodeIdRef`/`highlightedPathRef` — never the `activeNodeId`/
	// `highlightedPath` props directly — so without an explicit `refresh()`
	// here, a selection made while the force simulation has already
	// settled (alpha decayed to 0, no more per-frame repaints) would sync
	// the ref but never actually redraw, leaving whichever node was
	// active/highlighted *before* stuck looking selected until some
	// unrelated repaint happens to come along.
	const rendererRef = useRef<Sigma<GraphNodeAttributes, GraphEdgeAttributes> | null>(null);

	const hiddenKindsRef = useRef<ReadonlySet<NodeType>>(hiddenKinds);
	useEffect(() => {
		hiddenKindsRef.current = hiddenKinds;
		rendererRef.current?.refresh();
	}, [hiddenKinds]);

	const displaySettingsRef = useRef({
		hiddenSchemaIds,
		visibleTermIds,
		visibleDataIds,
		showDetails,
		showEdges,
	});
	useEffect(() => {
		displaySettingsRef.current = {
			hiddenSchemaIds,
			visibleTermIds,
			visibleDataIds,
			showDetails,
			showEdges,
		};
		rendererRef.current?.refresh();
	}, [hiddenSchemaIds, visibleTermIds, visibleDataIds, showDetails, showEdges]);

	useEffect(() => {
		activeNodeIdRef.current = activeNodeId;
		rendererRef.current?.refresh();
	}, [activeNodeId]);

	useEffect(() => {
		highlightedPathRef.current =
			highlightedPath == null
				? null
				: {
						nodeIds: new Set(highlightedPath.nodeIds),
						edgeKeys: new Set(highlightedPath.edgeKeys),
					};
		rendererRef.current?.refresh();
	}, [highlightedPath]);

	useEffect(() => {
		if (containerRef.current == null) return undefined;

		let isDark = prefersDarkMode();
		let edgeColors = getEdgeColors(isDark);
		const containerRect = containerRef.current.getBoundingClientRect();
		const containerAspectRatio =
			containerRect.height > 0 ? containerRect.width / containerRect.height : 1;
		const graphology = buildGraphologyGraph(
			graph,
			isDark ? NODE_TYPE_COLOR_DARK : NODE_TYPE_COLOR_LIGHT,
			edgeColors.base,
			containerAspectRatio,
		);
		// Permanent nodes from the base graph payload — an expansion (see
		// `addExpansion` below) can graft an edge onto one of these (e.g. a
		// Term expanding onto a Table already drawn from `graph.nodes`), but
		// must never ref-count or remove it: it stays on the graph regardless
		// of any expansion's own collapsed/expanded state.
		const baseNodeIds = new Set(graph.nodes.map((node) => node.id));
		const hoveredNodeIdRef = { current: null as string | null };
		const hoveredEdgeIdRef = { current: null as string | null };

		// Sigma's own `drawDiscNodeHover` (and our previous reimplementation
		// of it) drew the node's name a second time, in a side pill — right
		// next to the exact same caption `drawNodeLabel` below already draws
		// centered inside the node once zoomed in, and redundant with the
		// separate `HoverNodeCard`/active-node panel shown in the DOM for
		// hovered/selected nodes. A soft shadow ring is enough to mark a
		// node as hovered/active without duplicating its name on screen.
		const drawNodeHover: NodeHoverDrawingFunction<GraphNodeAttributes, GraphEdgeAttributes> = (
			context,
			data,
		) => {
			// Figma Exploration nodes, Hover: a 12px ring of the node's accent colour
			// at 20% opacity around the node, outside its own 1px border.
			const { borderColor } = data as typeof data & Pick<GraphNodeAttributes, 'borderColor'>;
			context.strokeStyle = withAlpha(borderColor, 0.2);
			context.lineWidth = NODE_HOVER_RING_WIDTH;
			context.beginPath();
			const ringHalf = NODE_HOVER_RING_WIDTH / 2;
			if (isSquareKind((data as typeof data & Pick<GraphNodeAttributes, 'kind'>).kind)) {
				const side = (data.size + ringHalf) * 2;
				context.roundRect(
					data.x - side / 2,
					data.y - side / 2,
					side,
					side,
					data.size * SQUARE_CORNER_RATIO + ringHalf,
				);
			} else {
				context.arc(data.x, data.y, data.size + ringHalf, 0, Math.PI * 2);
			}
			context.stroke();
		};

		// The persistent (non-hover) caption: always drawn, centered *inside*
		// the node's own circle rather than Sigma's default placement to
		// the right of it. A stroked halo behind the
		// fill keeps the caption legible over the node's own color and icon
		// artwork underneath, the same trick used for text labels on maps.
		// Whether the captions in view would crowd the canvas (see `DENSE_CAPTIONS_ON`). Worked out at
		// most every `DENSITY_REFRESH_MS`, however many captions are drawn in between.
		const density = { checkedAt: -Infinity, crowded: false };
		const isCrowded = (): boolean => {
			const now = performance.now();
			if (now - density.checkedAt < DENSITY_REFRESH_MS) return density.crowded;
			density.checkedAt = now;
			const activeRenderer = rendererRef.current;
			if (activeRenderer == null) return density.crowded;
			const { width, height } = activeRenderer.getDimensions();
			if (width === 0 || height === 0) return density.crowded;
			let inView = 0;
			graphology.forEachNode((node) => {
				const display = activeRenderer.getNodeDisplayData(node);
				if (display == null || display.hidden) return;
				const { x, y } = activeRenderer.framedGraphToViewport(display);
				if (x >= 0 && x <= width && y >= 0 && y <= height) inView += 1;
			});
			const coverage = (inView * CAPTION_AREA_PX) / (width * height);
			density.crowded = density.crowded
				? coverage > DENSE_CAPTIONS_OFF
				: coverage > DENSE_CAPTIONS_ON;
			return density.crowded;
		};

		const drawNodeLabel: NodeLabelDrawingFunction<GraphNodeAttributes, GraphEdgeAttributes> = (
			context,
			data,
			settings,
		) => {
			if (!data.label) return;

			const kind = (data as typeof data & Pick<GraphNodeAttributes, 'kind'>).kind;
			// Everything unrelated to the selected node fades, icon and caption included.
			const dimmed = (data as typeof data & { dimmed?: boolean }).dimmed === true;
			context.save();
			if (dimmed) context.globalAlpha = NODE_DIMMED_CONTENT_ALPHA;
			const icon = getNodeIconImage(
				kind,
				(isDark ? NODE_TYPE_TAG_TEXT_COLOR_DARK : NODE_TYPE_TAG_TEXT_COLOR)[kind],
			);
			if (icon?.complete && icon.naturalWidth > 0) {
				const iconSize = Math.min(24, data.size * 1.2);
				context.drawImage(
					icon,
					data.x - iconSize / 2,
					data.y - iconSize / 2,
					iconSize,
					iconSize,
				);
			}

			const { labelFont: font, labelWeight: weight } = settings;
			// Caption sits under the node, like the design: 12px, truncated with an
			// ellipsis when it would be much wider than the node.
			const fontSize = 12;
			context.font = `${weight} ${fontSize}px ${font}`;
			context.textAlign = 'center';
			context.textBaseline = 'top';

			const maxWidth = Math.max(72, data.size * 2.6);
			// Zoom is the inverse of the camera ratio, the same number ZoomControls shows.
			const camera = rendererRef.current?.getCamera();
			// Too small to read, or too many to read: the name shows as three dots instead.
			const zoomedOut =
				camera != null &&
				(1 / camera.ratio < LABEL_MIN_ZOOM || (!data.highlighted && isCrowded()));
			let { label } = data;
			if (zoomedOut) {
				label = '...';
			} else if (context.measureText(label).width > maxWidth) {
				while (label.length > 1 && context.measureText(`${label}…`).width > maxWidth) {
					label = label.slice(0, -1);
				}
				label = `${label}…`;
			}

			const labelY = data.y + data.size + 4 + (data.highlighted ? NODE_HOVER_RING_WIDTH : 0);
			context.fillStyle = isDark ? LABEL_COLOR_DARK : LABEL_COLOR_LIGHT;
			context.fillText(label, data.x, labelY);

			const { detail } = data as typeof data & Pick<GraphNodeAttributes, 'detail'>;
			if (!zoomedOut && displaySettingsRef.current.showDetails && detail != null) {
				context.fillStyle = isDark ? LABEL_DETAIL_COLOR_DARK : LABEL_DETAIL_COLOR_LIGHT;
				context.fillText(detail, data.x, labelY + fontSize + 2);
			}
			context.restore();
		};

		// Re-evaluated every frame by the continuously running physics layout
		// below, so selection/hover state changes surface within one frame
		// without needing to force a manual re-render.
		// Sigma's own `NodeDisplayData` type doesn't know about the
		// `borderColor` attribute `NodeBorderProgram` reads off the merged
		// node data at render time, so the reducer's return type has to be
		// widened past what `Sigma.Settings['nodeReducer']` declares in
		// order to swap it per-node below.
		// Terms the Certification / Tags settings leave out.
		const isTermFilteredOut = (nodeId: string, kind: NodeType) => {
			const { visibleTermIds: terms, visibleDataIds: data } = displaySettingsRef.current;
			if (kind === 'term') return terms != null && !terms.has(nodeId);
			return isSquareKind(kind) && data != null && !data.has(nodeId);
		};

		const nodeReducer = (
			node: string,
			data: GraphNodeAttributes,
		): Partial<NodeDisplayData> &
			Pick<GraphNodeAttributes, 'borderColor' | 'bandColor'> & { dimmed: boolean } => {
			const currentActiveNodeId = activeNodeIdRef.current;
			const isActive = currentActiveNodeId === node;
			const isHovered = hoveredNodeIdRef.current === node;
			const currentHighlightedPath = highlightedPathRef.current;
			// A highlighted path (see `HighlightedPath`) takes over dimming
			// entirely while set — `ExplorationView` clears `activeNodeId`
			// whenever it sets one, so the two never actually compete, but
			// checking it first keeps that an implementation detail of this
			// component rather than something callers have to guarantee.
			// `currentActiveNodeId` is a React-state value mirrored into this
			// ref by an effect one render behind — if the active node is a
			// Schema/Column/Term that `removeExpansion` just dropped from the
			// graph (e.g. collapsing its origin table drops it too, in the
			// same synchronous click handler that's also re-selecting the
			// table), this ref can transiently point at an id that no longer
			// exists. `areNeighbors` throws on an unknown node, so guard with
			// `hasNode` first rather than let one stale frame crash Sigma.
			const isDimmed =
				currentHighlightedPath != null
					? !currentHighlightedPath.nodeIds.has(node)
					: currentActiveNodeId != null &&
						graphology.hasNode(currentActiveNodeId) &&
						!isActive &&
						!graphology.areNeighbors(currentActiveNodeId, node);

			const nodeTypeColorDimmed = isDark
				? NODE_TYPE_COLOR_DIMMED_DARK
				: NODE_TYPE_COLOR_DIMMED_LIGHT;
			const nodeTypeBorderColorDimmed = isDark
				? NODE_TYPE_BORDER_COLOR_DIMMED_DARK
				: NODE_TYPE_BORDER_COLOR_DIMMED_LIGHT;

			return {
				...data,
				color: isDimmed ? nodeTypeColorDimmed[data.kind] : data.color,
				bandColor: isDark
					? CANVAS_BACKGROUND_DARK
					: mixTowardColor(
							'#ffffff',
							CANVAS_BACKGROUND_LIGHT,
							isDimmed ? NODE_DIMMED_OPACITY : 1,
						),
				borderColor: isDimmed
					? nodeTypeBorderColorDimmed[data.kind]
					: NODE_TYPE_BORDER_COLOR[data.kind],
				hidden:
					hiddenKindsRef.current.has(data.kind) ||
					(data.schemaId != null &&
						displaySettingsRef.current.hiddenSchemaIds.has(data.schemaId)) ||
					isTermFilteredOut(node, data.kind),
				zIndex: isActive || isHovered ? 1 : 0,
				highlighted: isActive || isHovered,
				dimmed: isDimmed,
			};
		};

		const edgeReducer = (edge: string, data: GraphEdgeAttributes): Partial<EdgeDisplayData> => {
			const currentActiveNodeId = activeNodeIdRef.current;
			const currentHighlightedPath = highlightedPathRef.current;
			const isHovered = hoveredEdgeIdRef.current === edge;
			const isConnected =
				currentHighlightedPath != null
					? currentHighlightedPath.edgeKeys.has(edge)
					: currentActiveNodeId != null &&
						graphology.extremities(edge).includes(currentActiveNodeId);
			const isDimmed =
				currentHighlightedPath != null
					? !isConnected
					: currentActiveNodeId != null && !isConnected;
			const isStructural = data.kind === 'structural';
			const [edgeSource, edgeTarget] = graphology.extremities(edge);
			const endpointHidden = (endpoint: string) => {
				const schemaId = graphology.getNodeAttribute(endpoint, 'schemaId');
				return (
					hiddenKindsRef.current.has(graphology.getNodeAttribute(endpoint, 'kind')) ||
					(schemaId != null &&
						displaySettingsRef.current.hiddenSchemaIds.has(schemaId)) ||
					isTermFilteredOut(endpoint, graphology.getNodeAttribute(endpoint, 'kind'))
				);
			};
			if (
				!displaySettingsRef.current.showEdges ||
				endpointHidden(edgeSource) ||
				endpointHidden(edgeTarget)
			) {
				return { ...data, hidden: true };
			}

			// Edges connected to the selected node switch to the primary colour and a
			// 2.5px line, whatever kind they are; a hovered edge is 2.5px.
			let size = isConnected ? SELECTED_EDGE_SIZE : data.size;
			if (isHovered) size = 2.5;

			const color =
				isConnected || (isHovered && !isStructural)
					? edgeColors.active
					: isDimmed
						? edgeColors.dimmed
						: edgeColors.base;

			return { ...data, color, size, zIndex: isConnected ? 1 : 0 };
		};

		const renderer = new Sigma<GraphNodeAttributes, GraphEdgeAttributes>(
			graphology,
			containerRef.current,
			{
				// "screen" (the default) still makes nodes grow when zooming in
				// (scaled by camera ratio), but keeps their pixel size decoupled
				// from the graph's raw coordinate spread. With "positions" the
				// on-screen size is scaled by how spread out the *whole* graph
				// currently is, which constantly shifts while the physics runs
				// forever — nodes would balloon or shrink to invisible dots as
				// the simulation's bounding box changes, independently of zoom.
				itemSizesReference: 'screen',
				minCameraRatio: MIN_CAMERA_RATIO,
				maxCameraRatio: 5,
				// Sigma zooms by a fixed step per wheel tick, and only skips ticks closer than a
				// fifth of `zoomDuration`. Its defaults (1.7x, 250ms) jump a long way on one flick
				// of the wheel or a trackpad swipe: a smaller step, spread over a longer glide,
				// makes the scroll gentle and spaces the steps further apart.
				zoomingRatio: 1.17,
				zoomDuration: 400,
				// The container can briefly report a zero size during layer
				// switches/route transitions before the surrounding flex layout
				// settles; falling back to a 1px size for that one frame avoids a
				// hard crash instead of forcing every consumer to guard against it.
				allowInvalidContainer: true,
				enableEdgeEvents: true,
				zIndex: true,
				labelColor: { color: isDark ? LABEL_COLOR_DARK : LABEL_COLOR_LIGHT },
				// Sigma normally shows only as many labels per screen area as fit
				// without overlapping (its density-based label grid), which at the
				// default density hides most node captions until zoomed in close.
				// Cranked up so every node's caption is a candidate regardless of
				// on-screen crowding — `drawNodeLabel` below always draws once
				// selected, so this is what actually makes "all titles visible by
				// default" happen.
				labelDensity: 100,
				defaultDrawNodeHover: drawNodeHover,
				defaultDrawNodeLabel: drawNodeLabel,
				// Sigma's own program classes are typed generically over the
				// default `Attributes` type; our stricter node attributes are a
				// compatible subtype at runtime, so this cast is safe.
				nodeProgramClasses: {
					square: NodeSquareProgram as unknown as NodeProgramType<
						GraphNodeAttributes,
						GraphEdgeAttributes
					>,
					circle: NodeCircleBorderProgram as unknown as NodeProgramType<
						GraphNodeAttributes,
						GraphEdgeAttributes
					>,
				},
				// See `NoopNodeProgram`'s own comment above for why hovered nodes
				// get a do-nothing program here instead of redrawing the disc.
				nodeHoverProgramClasses: {
					square: NoopNodeProgram as unknown as NodeProgramType<
						GraphNodeAttributes,
						GraphEdgeAttributes
					>,
					circle: NoopNodeProgram as unknown as NodeProgramType<
						GraphNodeAttributes,
						GraphEdgeAttributes
					>,
				},
				nodeReducer,
				edgeReducer,
			},
		);
		rendererRef.current = renderer;
		const refreshOnIconLoad = () => renderer.refresh();
		iconLoadListeners.add(refreshOnIconLoad);

		// Mirror the graphology graph as a d3-force simulation. This replaces
		// graphology-layout-force, whose repulsion never decays with distance
		// (it's a constant push per node pair, regardless of how far apart
		// they already are). That makes any group of nodes with similar
		// connectivity — e.g. dozens of terms all linked only to one shared
		// "User"/"Zone" node — settle at the *same* radius from their hub no
		// matter how the force constants are tuned, since nothing but the
		// (identical, quadratic-in-distance) attraction differs between them:
		// the whole graph reliably collapses onto one big ring.
		//
		// d3-force's `forceManyBody` charge decays with distance (Barnes-Hut
		// approximated), so only nodes that are *actually* pulled together by
		// real edges end up close, while unrelated nodes/clusters can settle
		// at very different distances — producing the same kind of organic,
		// clustered layout the previous Cytoscape/euler setup had.
		// `forceLink` also weakens its own pull automatically for high-degree
		// hub nodes, so one heavily-connected node doesn't flatten all its
		// neighbours onto a uniform circle either.
		const simNodesById = new Map<string, SimNode>();
		// `simNodes`/`simLinks` are reassigned (not just pushed to) by
		// `removeExpansion` below when collapsing a table drops nodes/edges, so
		// both are `let` rather than `const` — every reference to them here is
		// a closure over the binding, which continues to see later reassignments.
		let simNodes: SimNode[] = graphology.mapNodes((node, attributes) => {
			const simNode: SimNode = {
				id: node,
				size: attributes.size,
				satellite: SATELLITE_KINDS.has(attributes.kind),
				x: attributes.x,
				y: attributes.y,
			};
			simNodesById.set(node, simNode);
			return simNode;
		});
		let simLinks: SimLink[] = graphology.mapEdges((_edge, _attributes, source, target) => ({
			source,
			target,
		}));

		// Kept as its own binding (rather than looked up via `simulation.force('link')`
		// later) so `addExpansion` below can re-feed it a grown `simLinks` array
		// without an `as` cast back to `ForceLink`.
		const linkForce = forceLink<SimNode, SimLink>(simLinks)
			.id((node) => node.id)
			.distance((link) =>
				(link.source as SimNode).satellite || (link.target as SimNode).satellite
					? SATELLITE_LINK_DISTANCE
					: 520,
			);

		// Bookkeeping for `addExpansion`/`removeExpansion`: how many *live*
		// expanded tables currently depend on a given expansion node (a Schema
		// or Term can be shared by more than one expanded table), and exactly
		// which node ids/edge keys each origin table's own `addExpansion` call
		// contributed — so collapsing one table only removes what it uniquely
		// added, leaving anything still shared with another expanded table in
		// place. `edgeRefCount` mirrors `nodeRefCount` for the same reason on
		// the edge side — e.g. a link-path graft and a Column's own expansion
		// can both want the exact same Table↔Column structural edge; whichever
		// grafted it *second* still needs it to survive should the first one
		// collapse.
		const nodeRefCount = new Map<string, number>();
		const edgeRefCount = new Map<string, number>();
		const expansionsByOrigin = new Map<string, { nodeIds: string[]; edgeKeys: string[] }>();
		const structuralEdgeKey = (source: string, target: string) => `${source}:${target}`;
		const simLinkEndpointId = (endpoint: SimLink['source'] | SimLink['target']): string =>
			typeof endpoint === 'string' ? endpoint : (endpoint as SimNode).id;

		// Whether the `'end'` handler below (physics naturally settling) is
		// allowed to re-freeze `customBBox`. Only ever armed right before a
		// `simulation...restart()` call that grows/shrinks the *graph itself*
		// (the initial layout, or `addExpansion`/`removeExpansion` below) —
		// never by a node drag. Dragging pins every node and stops the
		// simulation (see `handleDownNode`), so a drop has nothing new to
		// fit; re-freezing the box there would still hop the canvas if the
		// dragged node had been pulled past the last-frozen extent.
		let bboxFreezeArmed = true;

		// Isolated drag pins every existing node (see `handleDownNode`), so
		// filtering to unpinned nodes would after an expansion fit only the
		// handful of newly grafted children and zoom the canvas onto that
		// cluster. Always use the full live extent; `setCustomBBox` is not
		// applied during drag, so a node pulled off-frame still doesn't
		// rescale the canvas live. `resetExtent` remains the way to bring
		// it back.
		const computeStableBBox = (): { x: [number, number]; y: [number, number] } | null => {
			let minX = Infinity;
			let maxX = -Infinity;
			let minY = Infinity;
			let maxY = -Infinity;
			simNodes.forEach((node) => {
				if (node.x == null || node.y == null) return;
				minX = Math.min(minX, node.x);
				maxX = Math.max(maxX, node.x);
				minY = Math.min(minY, node.y);
				maxY = Math.max(maxY, node.y);
			});
			if (!Number.isFinite(minX) || !Number.isFinite(minY)) return null;
			return { x: [minX, maxX], y: [minY, maxY] };
		};

		// `setCustomBBox` itself is a single synchronous jump — it swaps the
		// graph-to-framed-space mapping that *every* node's rendered position
		// derives from in one frame, so applying it directly on every re-arm
		// (an `addExpansion`/`removeExpansion`, or clicking a semantic edge —
		// which grafts the path via `addExpansion` under the hood) reads as
		// the whole graph abruptly hopping, the same jarring "shake" freezing
		// the box was meant to prevent in the first place. Tweening it over a
		// short animation — mirroring `focusExpansionIfOffscreen`'s own
		// camera animations below — turns that hop into a smooth zoom/pan
		// instead, while still keeping the mapping perfectly static (hence
		// jitter-free) the rest of the time, between animations.
		const BBOX_FREEZE_ANIMATION_DURATION_MS = 350;
		let bboxAnimationFrame: number | null = null;
		const animateCustomBBoxTo = (target: { x: [number, number]; y: [number, number] }) => {
			if (bboxAnimationFrame != null) cancelAnimationFrame(bboxAnimationFrame);
			const start = renderer.getCustomBBox();
			if (start == null) {
				renderer.setCustomBBox(target);
				return;
			}
			const startTime = performance.now();
			const lerp = (from: number, to: number, t: number) => from + (to - from) * t;
			const step = (now: number) => {
				const t = Math.min(1, (now - startTime) / BBOX_FREEZE_ANIMATION_DURATION_MS);
				// Quadratic ease-out, matching the "quadraticOut" easing Sigma's
				// own camera animations (e.g. `focusExpansionIfOffscreen`) use.
				const eased = 1 - (1 - t) * (1 - t);
				renderer.setCustomBBox({
					x: [lerp(start.x[0], target.x[0], eased), lerp(start.x[1], target.x[1], eased)],
					y: [lerp(start.y[0], target.y[0], eased), lerp(start.y[1], target.y[1], eased)],
				});
				bboxAnimationFrame = t < 1 ? requestAnimationFrame(step) : null;
			};
			bboxAnimationFrame = requestAnimationFrame(step);
		};

		// d3-force's own default `alphaDecay` (`1 - alphaMin^(1/300)`, ≈0.0228)
		// gives a reheat ~300 ticks (~4-5s) to fully cool — plenty of time for
		// the charge/collision forces to finish re-relaxing a newly-grown or
		// -shrunk graph after `addExpansion`/`removeExpansion` below.
		const DEFAULT_ALPHA_DECAY = 1 - 0.001 ** (1 / 300);

		const simulation = forceSimulation<SimNode>(simNodes)
			// More damping than d3-force's own default (0.4) so a reheated
			// simulation settles into place rather than visibly overshooting
			// and bouncing back a few times first.
			.velocityDecay(0.55)
			// Stronger repulsion (and a proportionally longer reach) plus a
			// wider collision margin than the link `distance` above alone
			// would give, so unconnected/loosely-connected nodes settle with
			// visible breathing room between them instead of packing in
			// tight, even in dense clusters.
			.force(
				'charge',
				forceManyBody<SimNode>()
					.strength((node) => (node.satellite ? SATELLITE_CHARGE : -4000))
					.distanceMax(1800),
			)
			.force('link', linkForce)
			.force(
				'collide',
				forceCollide<SimNode>(
					(node) => node.size * 2.4 + (node.satellite ? 24 : 110),
				).iterations(3),
			)
			// A very weak pull toward the origin — just enough to stop the
			// whole graph drifting off-center over time, far too weak to
			// override the clustering forces above (that imbalance, gravity
			// dominating attraction, was what caused the ring artifact).
			//
			// Crucially, the x/y strengths are *not* equal: repulsion and
			// collision are radially symmetric, so an equal pull in both
			// axes always relaxes toward a roughly circular/square blob,
			// regardless of how wide the initial scatter was — leaving big
			// empty margins on the sides of a wide container. Weakening the
			// pull along the container's long axis (and strengthening it
			// along the short one) biases the settled shape itself into an
			// ellipse matching the container, so the layout actually uses
			// the full width instead of shrinking back to a centered blob.
			.force('x', forceX<SimNode>(0).strength(0.035 / containerAspectRatio))
			.force('y', forceY<SimNode>(0).strength(0.035 * containerAspectRatio))
			.on('tick', () => {
				graphology.updateEachNodeAttributes(
					(node, attributes) => {
						const simNode = simNodesById.get(node);
						if (simNode?.x == null || simNode.y == null) return attributes;
						return { ...attributes, x: simNode.x, y: simNode.y };
					},
					{ attributes: ['x', 'y'] },
				);
			})
			// Re-freezes the custom bounding box (see the `bboxFreezeArmed`/
			// `computeStableBBox` comments above) every time the physics
			// naturally comes to rest with a structural change armed — the
			// initial layout, or an `addExpansion`/`removeExpansion` grows or
			// shrinks the graph — but never after a drag. Doing it only here
			// (never mid-tick) is what keeps the canvas's scale/pan rock
			// steady while nodes are actually moving, while still letting it
			// grow to fit legitimately new content.
			.on('end', () => {
				if (!bboxFreezeArmed) return;
				animateCustomBBoxTo(computeStableBBox() ?? renderer.getBBox());
				bboxFreezeArmed = false;
			});

		let draggedNode: string | null = null;
		// Empty-canvas pan (mousedown on the stage, not a node). Distinct
		// from `draggedNode`: that one moves a single term, this one slides
		// the whole camera. Cursor language matches the two gestures —
		// `pointer` on a node ("this is clickable/draggable"), `grab` /
		// `grabbing` on the background ("you can pan the view"), never
		// `pointer` on empty space, which would promise a click target.
		let isPanning = false;

		const setCanvasCursor = (cursor: string) => {
			if (containerRef.current) containerRef.current.style.cursor = cursor;
		};
		const syncCanvasCursor = () => {
			if (draggedNode != null) {
				setCanvasCursor('pointer');
				return;
			}
			if (isPanning) {
				setCanvasCursor('grabbing');
				return;
			}
			if (hoveredNodeIdRef.current != null) {
				setCanvasCursor('pointer');
				return;
			}
			if (
				hoveredEdgeIdRef.current != null &&
				graphology.hasEdge(hoveredEdgeIdRef.current) &&
				graphology.getEdgeAttribute(hoveredEdgeIdRef.current, 'kind') !== 'structural'
			) {
				setCanvasCursor('pointer');
				return;
			}
			setCanvasCursor('grab');
		};

		const handleDownNode = ({ node, event }: { node: string; event: MouseCoords }) => {
			// Stop Sigma treating this as a camera pan — otherwise the whole
			// graph slides with the cursor even when node positions are frozen.
			event.preventSigmaDefault();
			draggedNode = node;
			// Pin *every* node at its current position and stop the simulation
			// for the whole drag. The previous reheat-on-drag let link /
			// charge forces pull neighbours (and, transitively, the rest of
			// the graph) along with the dragged node — first-degree children
			// of a Term especially, since they're on a short, strong edge.
			// Isolated drag is what the exploration-page review asked for:
			// only the grabbed node moves, everyone else stays put. Leaving
			// `fx`/`fy` set after drop (see `endDrag`) keeps that freeze so
			// nothing settles into a new equilibrium the instant the mouse
			// is released. Newly grafted expansion nodes stay unpinned until
			// the next drag, so `addExpansion` can still lay them out.
			simNodes.forEach((simNode) => {
				simNode.fx = simNode.x;
				simNode.fy = simNode.y;
				simNode.vx = 0;
				simNode.vy = 0;
			});
			bboxFreezeArmed = false;
			simulation.alphaTarget(0).alpha(0).stop();
			// Camera pan is a second, independent gesture on the same
			// mousedown+move. Even with the per-move `preventSigmaDefault()`
			// that `handleMoveBody` below issues, one un-prevented move (mouse
			// slipping off the node disc, or onto a chrome overlay at the
			// canvas edge) would slide the *whole* graph. Lock panning for the
			// duration of the node drag.
			renderer.getCamera().enabledPanning = false;
			syncCanvasCursor();
		};
		const handleDownStage = () => {
			isPanning = true;
			syncCanvasCursor();
		};
		// Single funnel for "the gesture is over": the real `mouseup` plus the
		// recovery paths below, for releases the page never sees at all.
		// Idempotent, so calling it spuriously costs nothing.
		const endDrag = () => {
			const wasNodeDrag = draggedNode != null;
			isPanning = false;
			// Sigma's captor bails out of its own `handleUp` unless
			// `isMouseDown` is set, and pans the camera on every move while it
			// stays set. On the recovery paths it never got its `mouseup`
			// either, so clear it here or the graph slides along with a cursor
			// that isn't pressing anything. No-op after a real `mouseup`,
			// which clears the flag before emitting.
			renderer.getMouseCaptor().isMouseDown = false;
			if (wasNodeDrag) {
				// Deliberately leaves every node's `fx`/`fy` set (rather than
				// nulling the non-dragged ones back out) so the rest of the graph
				// cannot start sliding toward a new equilibrium after drop.
				draggedNode = null;
				renderer.getCamera().enabledPanning = true;
				renderer.refresh();
			}
			syncCanvasCursor();
		};
		const handleMoveBody = (coords: MouseCoords) => {
			// Also bound on `document`, so this fires for the move back *into*
			// the page after a release the page never saw — the button let go
			// outside the browser window delivers no `mouseup`, and no `blur`
			// either, since focus never left. No button held while a gesture is
			// still armed is the earliest available evidence that it ended.
			const { original } = coords;
			if ('buttons' in original && original.buttons === 0) {
				if (draggedNode != null || isPanning) endDrag();
				return;
			}
			if (draggedNode == null) return;
			const simNode = simNodesById.get(draggedNode);
			if (!simNode) return;
			const position = renderer.viewportToGraph({ x: coords.x, y: coords.y });
			simNode.fx = position.x;
			simNode.fy = position.y;
			simNode.x = position.x;
			simNode.y = position.y;
			// The simulation is stopped for the drag, so the `'tick'` handler
			// above will not copy this over — write the live graphology
			// position ourselves. `partialGraph` + `skipIndexation` updates
			// only this node and its edges: a full `refresh()` would re-run
			// `process()`, recompute `nodeExtent` from the dragged-out
			// position, and (if `customBBox` isn't frozen yet) rescale the
			// entire canvas every frame — the "whole graph follows the node
			// to the border" glitch.
			graphology.mergeNodeAttributes(draggedNode, { x: position.x, y: position.y });
			renderer.refresh({
				skipIndexation: true,
				partialGraph: {
					nodes: [draggedNode],
					edges: graphology.hasNode(draggedNode) ? graphology.edges(draggedNode) : [],
				},
			});
			coords.preventSigmaDefault();
		};

		// A Term's own expansion (see `expandTermNode` in `ExplorationView.tsx`)
		// almost always grafts onto Tables that are *already* permanent nodes
		// somewhere else in the base graph (`baseNodeIds` below) — often far
		// outside the current viewport, or already linked by an edge from the
		// reverse direction — so the only change `addExpansion` makes can be a
		// single edge stretching off past the container's edge, easy to miss
		// entirely. Panning/zooming just enough to bring the whole
		// newly-connected cluster into view (but doing nothing when it's
		// already fully on screen) makes every expansion visibly register,
		// without the camera jumping around for the common table expansion
		// case where the new Schema/Column/Term nodes are already jittered
		// right next to the origin.
		const FIT_VIEWPORT_PADDING_PX = 72;
		const FIT_ANIMATION_DURATION_MS = 400;
		const focusExpansionIfOffscreen = (nodeIds: string[]) => {
			const viewportPoints = nodeIds
				.filter((nodeId) => graphology.hasNode(nodeId))
				.map((nodeId) => {
					const attributes = graphology.getNodeAttributes(nodeId);
					return renderer.graphToViewport({ x: attributes.x, y: attributes.y });
				});
			if (viewportPoints.length === 0) return;

			const { width, height } = renderer.getDimensions();
			const minX = Math.min(...viewportPoints.map((point) => point.x));
			const maxX = Math.max(...viewportPoints.map((point) => point.x));
			const minY = Math.min(...viewportPoints.map((point) => point.y));
			const maxY = Math.max(...viewportPoints.map((point) => point.y));
			const alreadyVisible = minX >= 0 && maxX <= width && minY >= 0 && maxY <= height;
			if (alreadyVisible) return;

			const availableWidth = Math.max(width - FIT_VIEWPORT_PADDING_PX * 2, 40);
			const availableHeight = Math.max(height - FIT_VIEWPORT_PADDING_PX * 2, 40);
			const zoomOutFactor = Math.max(
				1,
				(maxX - minX) / availableWidth,
				(maxY - minY) / availableHeight,
			);
			const centerFramed = renderer.viewportToFramedGraph({
				x: (minX + maxX) / 2,
				y: (minY + maxY) / 2,
			});
			const camera = renderer.getCamera();
			void camera.animate(
				{ x: centerFramed.x, y: centerFramed.y, ratio: camera.ratio * zoomOutFactor },
				{ duration: FIT_ANIMATION_DURATION_MS },
			);
		};

		// Grafts new nodes/edges onto the *live* graphology graph and d3-force
		// arrays, bypassing the `graph` prop entirely — see the `GraphController`
		// type comment above for why. Idempotent: nodes/edges that already exist
		// (a shared schema, or a table expanded twice) aren't recreated, but are
		// still ref-counted (`nodeRefCount`/`edgeRefCount`) and recorded in this
		// origin's own entry, so a later `removeExpansion` for *this* origin
		// behaves correctly either way and every origin that shares a node/edge
		// has to let go before it actually disappears.
		const addExpansion: GraphController['addExpansion'] = (originNodeId, nodes, edges) => {
			const origin = graphology.hasNode(originNodeId)
				? graphology.getNodeAttributes(originNodeId)
				: null;
			const originX = origin?.x ?? 0;
			const originY = origin?.y ?? 0;
			const nodeTypeColor = isDark ? NODE_TYPE_COLOR_DARK : NODE_TYPE_COLOR_LIGHT;
			const addedNodeIds: string[] = [];
			const addedEdgeKeys: string[] = [];

			// Self-protects a non-base origin (e.g. a Column grafted on by a
			// Table's own expansion, then itself double-clicked to graft its
			// *own* Table/ColumnAttribute/FK-column children) against some
			// *other* origin's `removeExpansion` dropping it later — without
			// this, collapsing (or `clearHighlightedPath`-ing) whichever
			// expansion first grafted this node would rip it out from under
			// its own still-live children, orphaning them even though the
			// node they're rooted on is still very much in active use. Never
			// applies to a virtual origin (no real
			// node exists for it) or a base-graph origin (already exempt from
			// `nodeRefCount` entirely). Released in `removeExpansion` below.
			if (origin != null && !baseNodeIds.has(originNodeId)) {
				nodeRefCount.set(originNodeId, (nodeRefCount.get(originNodeId) ?? 0) + 1);
			}

			nodes.forEach((node) => {
				addedNodeIds.push(node.id);
				if (baseNodeIds.has(node.id)) {
					// Already a permanent node — record it above so this
					// origin's own edge to it is still created below, but
					// never ref-count it: `removeExpansion` must never drop
					// a node from the base graph payload.
					return;
				}
				if (graphology.hasNode(node.id)) {
					nodeRefCount.set(node.id, (nodeRefCount.get(node.id) ?? 0) + 1);
					// A node first grafted without a schema (e.g. a column attribute
					// from a column expansion) adopts the one a later expansion knows,
					// so the Schemas filter hides it with that schema.
					if (
						node.schemaId != null &&
						graphology.getNodeAttribute(node.id, 'schemaId') == null
					) {
						graphology.setNodeAttribute(node.id, 'schemaId', node.schemaId);
					}
					// Likewise a detail line supplied later (a column's "table • type").
					if (
						node.detail != null &&
						graphology.getNodeAttribute(node.id, 'detail') == null
					) {
						graphology.setNodeAttribute(node.id, 'detail', node.detail);
					}
					return;
				}
				nodeRefCount.set(node.id, 1);
				// Scattered in a small ring around the table that was just
				// expanded, rather than at a fixed offset, so a table with many
				// new nodes blooms outward instead of stacking them all in the
				// same spot for the simulation to untangle from scratch.
				const jitterRadius = 60;
				const angle = Math.random() * Math.PI * 2;
				const x = originX + Math.cos(angle) * jitterRadius;
				const y = originY + Math.sin(angle) * jitterRadius;
				const size = getNodeSize(node.kind, 0);
				graphology.addNode(node.id, {
					x,
					y,
					size,
					label: node.label,
					color: nodeTypeColor[node.kind],
					type: isSquareKind(node.kind) ? 'square' : 'circle',
					kind: node.kind,
					schemaId: node.schemaId,
					detail: node.detail,
					borderColor: NODE_TYPE_BORDER_COLOR[node.kind],
				});
				const simNode: SimNode = {
					id: node.id,
					size,
					satellite: SATELLITE_KINDS.has(node.kind),
					x,
					y,
				};
				simNodesById.set(node.id, simNode);
				simNodes.push(simNode);
			});

			edges.forEach((edge) => {
				if (!graphology.hasNode(edge.source) || !graphology.hasNode(edge.target)) return;
				if (edge.source === edge.target) return;
				// The graph is undirected, so a *different* origin describing
				// this same pair of nodes in the opposite order still resolves
				// to the one edge graphology already created for it —
				// `graph.edge` (unlike the `structuralEdgeKey` we'd otherwise
				// compute) looks it up by node pair and returns whichever key
				// actually won that race, so ref-counting/removal later keys
				// off the same string every origin agrees on.
				const existingEdgeKey = graphology.hasEdge(edge.source, edge.target)
					? graphology.edge(edge.source, edge.target)
					: null;
				if (existingEdgeKey != null) {
					edgeRefCount.set(existingEdgeKey, (edgeRefCount.get(existingEdgeKey) ?? 1) + 1);
					addedEdgeKeys.push(existingEdgeKey);
					return;
				}
				const edgeKey = structuralEdgeKey(edge.source, edge.target);
				graphology.addEdgeWithKey(edgeKey, edge.source, edge.target, {
					color: edgeColors.base,
					size: 2,
					kind: 'structural',
				});
				simLinks.push({ source: edge.source, target: edge.target });
				edgeRefCount.set(edgeKey, 1);
				addedEdgeKeys.push(edgeKey);
			});

			expansionsByOrigin.set(originNodeId, {
				nodeIds: addedNodeIds,
				edgeKeys: addedEdgeKeys,
			});

			// d3-force snapshots `nodes`/`links` when assigned rather than
			// watching the arrays live, so the grown arrays have to be re-fed in —
			// existing nodes keep their current position/velocity either way,
			// only the newly-pushed ones get initialized.
			simulation.nodes(simNodes);
			linkForce.links(simLinks);
			bboxFreezeArmed = true;
			simulation.alphaDecay(DEFAULT_ALPHA_DECAY).alpha(0.5).restart();
			renderer.refresh();
			// Also frames every *pre-existing* neighbour of the origin (e.g. another
			// Table already linked to it by a direct SQL/FOREIGN_KEY edge on the base
			// graph) — not just the nodes/edges this specific expansion just grafted
			// on. A Table's own expansion never re-states that already-drawn edge in
			// `nodes`/`edges` above (it's already on the canvas), so without this, a
			// real, already-visible connection sitting off-screen looks exactly like
			// a missing one the moment a user expands the table expecting to see it.
			const neighborIds = graphology.hasNode(originNodeId)
				? graphology.neighbors(originNodeId)
				: [];
			focusExpansionIfOffscreen([originNodeId, ...addedNodeIds, ...neighborIds]);
		};

		// Reverses one origin's `addExpansion` — see the `GraphController` type
		// comment for the shared-node semantics. Drops nodes and edges whose
		// ref count reaches zero (dropping a node also drops its incident
		// edges via graphology's own `dropNode`, so those are simply skipped
		// when the edge loop below gets to them), leaving anything still kept
		// alive by another expansion — including, since `addExpansion` self-
		// protects a non-base origin, this very node's *own* still-live
		// expansion rooted on it — in place.
		const removeExpansion: GraphController['removeExpansion'] = (originNodeId) => {
			const entry = expansionsByOrigin.get(originNodeId);
			if (entry == null) return null;
			expansionsByOrigin.delete(originNodeId);

			const removedNodeIds: string[] = [];
			entry.nodeIds.forEach((nodeId) => {
				if (baseNodeIds.has(nodeId)) return;
				const nextCount = (nodeRefCount.get(nodeId) ?? 1) - 1;
				if (nextCount > 0) {
					nodeRefCount.set(nodeId, nextCount);
					return;
				}
				nodeRefCount.delete(nodeId);
				removedNodeIds.push(nodeId);
			});

			// Releases the self-protection `addExpansion` granted this origin
			// (see the comment there) now that its own expansion is gone. If
			// whichever *other* expansion originally grafted this node is
			// still live, it survives here exactly as it did before self-
			// protection existed; only once every referrer — including this
			// origin's own now-closed expansion — has let go does it finally
			// get swept up alongside its former children above.
			if (!baseNodeIds.has(originNodeId) && graphology.hasNode(originNodeId)) {
				const nextOriginCount = (nodeRefCount.get(originNodeId) ?? 1) - 1;
				if (nextOriginCount > 0) {
					nodeRefCount.set(originNodeId, nextOriginCount);
				} else {
					nodeRefCount.delete(originNodeId);
					removedNodeIds.push(originNodeId);
				}
			}

			const removedNodeIdSet = new Set(removedNodeIds);
			// The React-state `activeNodeId` this ref mirrors updates one render
			// behind (it's set from an effect) — if it currently points at a node
			// this collapse is about to drop (e.g. a Column/Term whose panel was
			// open), null it out immediately rather than leaving it dangling
			// until that effect catches up, since `renderer.refresh()` below
			// re-runs `nodeReducer` synchronously against the *already*-mutated
			// graph.
			if (activeNodeIdRef.current != null && removedNodeIdSet.has(activeNodeIdRef.current)) {
				activeNodeIdRef.current = null;
			}
			removedNodeIds.forEach((nodeId) => {
				if (graphology.hasNode(nodeId)) graphology.dropNode(nodeId);
				simNodesById.delete(nodeId);
			});
			// Mirrors the node ref-counting above: an edge this origin
			// contributed to `edgeRefCount` (whether it created it outright or
			// just found another origin's already there — see `addExpansion`)
			// only actually gets dropped once every origin that wanted it has
			// let go. Edges to a node dropped above are already gone via
			// graphology's own `dropNode` cascade, hence the `hasEdge` guard.
			const removedEdgeKeys: string[] = [];
			entry.edgeKeys.forEach((edgeKey) => {
				const nextCount = (edgeRefCount.get(edgeKey) ?? 1) - 1;
				if (nextCount > 0) {
					edgeRefCount.set(edgeKey, nextCount);
					return;
				}
				edgeRefCount.delete(edgeKey);
				removedEdgeKeys.push(edgeKey);
			});
			removedEdgeKeys.forEach((edgeKey) => {
				if (graphology.hasEdge(edgeKey)) graphology.dropEdge(edgeKey);
			});

			simNodes = simNodes.filter((node) => !removedNodeIdSet.has(node.id));
			const removedEdgeKeySet = new Set(removedEdgeKeys);
			simLinks = simLinks.filter((link) => {
				const sourceId = simLinkEndpointId(link.source);
				const targetId = simLinkEndpointId(link.target);
				if (removedNodeIdSet.has(sourceId) || removedNodeIdSet.has(targetId)) return false;
				return (
					!removedEdgeKeySet.has(structuralEdgeKey(sourceId, targetId)) &&
					!removedEdgeKeySet.has(structuralEdgeKey(targetId, sourceId))
				);
			});

			simulation.nodes(simNodes);
			linkForce.links(simLinks);
			bboxFreezeArmed = true;
			simulation.alphaDecay(DEFAULT_ALPHA_DECAY).alpha(0.4).restart();
			renderer.refresh();

			return removedNodeIds;
		};

		const handleClickStage = () => onSelectNode(null);
		const handleClickNode = ({ node }: { node: string }) => onClickNode(node);
		const handleDoubleClickNode = ({ node, event }: { node: string; event: MouseCoords }) => {
			// Sigma's default double-click behavior is to zoom the camera in on
			// the node — toggling its expansion instead, so suppress that zoom.
			event.preventSigmaDefault();
			onDoubleClickNode(node);
		};
		const handleClickEdge = ({ edge }: { edge: string }) => {
			// Structural edges (see `GraphEdgeAttributes.kind`) have no real
			// hop chain of their own — they're already the raw structural link.
			const kind = graphology.getEdgeAttribute(edge, 'kind');
			if (kind === 'structural') return;
			if (kind === 'connection') {
				onOpenConnection(edge);
				return;
			}
			onSelectEdge(edge);
		};
		const handleEnterNode = ({ node, event }: { node: string; event: MouseCoords }) => {
			hoveredNodeIdRef.current = node;
			syncCanvasCursor();
			const displayData = renderer.getNodeDisplayData(node);
			const radius = displayData ? renderer.scaleSize(displayData.size) : 0;
			// Figma (Exploration, Count of relationship): the card opens just under the node's caption,
			// its left edge on the cursor, so neighbouring nodes to the side stay clickable.
			onHoverNode({ id: node, x: event.x + 2, y: event.y + radius + 28 });
		};
		const handleLeaveNode = () => {
			hoveredNodeIdRef.current = null;
			onHoverNode(null);
			syncCanvasCursor();
		};
		const handleEnterEdge = ({ edge, event }: { edge: string; event: MouseCoords }) => {
			hoveredEdgeIdRef.current = edge;
			syncCanvasCursor();
			// Only Data-layer connections get a tooltip; a Term-Term line just takes the hover colour.
			if (graphology.getEdgeAttribute(edge, 'kind') === 'connection') {
				onHoverEdge({ id: edge, x: event.x + 12, y: event.y + 16 });
			}
			// Repaint now: once the layout has settled nothing else would apply the hover colour.
			renderer.refresh();
		};
		const handleLeaveEdge = () => {
			hoveredEdgeIdRef.current = null;
			onHoverEdge(null);
			syncCanvasCursor();
			renderer.refresh();
		};
		const handleCameraUpdated = () => {
			onHoverNode(null);
			// A pan/zoom — whether the user's own scroll/drag or a
			// programmatic one like `focusNode`/`focusExpansionIfOffscreen`
			// re-centering on a newly-selected or -expanded node — moves
			// every node relative to a cursor that hasn't itself moved, so
			// Sigma never gets the real `mousemove` it needs to notice the
			// node underneath changed (or disappeared). Left alone,
			// whichever node was hovered right before the camera moved
			// stays stuck "hovered" — and, since the node reducer above
			// draws the exact same ring for `isHovered` as for `isActive`,
			// that stale ring can visually read as the new selection
			// itself sitting on the wrong node once the camera settles.
			// Clearing both refs here (rather than waiting for a `leaveNode`
			// that may never come) and forcing one reducer pass drops it
			// immediately; a real hover resumes on the next actual
			// `mousemove` regardless.
			let staleHoverCleared = false;
			if (hoveredNodeIdRef.current != null) {
				hoveredNodeIdRef.current = null;
				staleHoverCleared = true;
			}
			if (hoveredEdgeIdRef.current != null) {
				hoveredEdgeIdRef.current = null;
				staleHoverCleared = true;
				onHoverEdge(null);
			}
			if (staleHoverCleared) {
				syncCanvasCursor();
				renderer.refresh();
			}
		};

		// Sigma picks an edge only on the pixels it draws, so a 2px line is hard to hit. Fall back
		// to the nearest visible line within a few pixels of the pointer (Sigma only asks while no
		// node is under it).
		// `getEdgeAtPoint` is private in Sigma's typings but is the one hook its edge events use.
		const edgePicker = renderer as unknown as {
			getEdgeAtPoint: (x: number, y: number) => string | null;
		};
		const pickEdgeExactly = edgePicker.getEdgeAtPoint.bind(renderer);
		edgePicker.getEdgeAtPoint = (x: number, y: number) => {
			const exact = pickEdgeExactly(x, y);
			if (exact != null) return exact;
			let nearest: string | null = null;
			let nearestDistance = EDGE_HIT_RADIUS_PX;
			graphology.forEachEdge((edge, _attributes, source, target) => {
				if (renderer.getEdgeDisplayData(edge)?.hidden) return;
				// Structural lines (an expansion's own grafts) are never clickable.
				if (graphology.getEdgeAttribute(edge, 'kind') === 'structural') return;
				if (
					renderer.getNodeDisplayData(source)?.hidden ||
					renderer.getNodeDisplayData(target)?.hidden
				) {
					return;
				}
				const from = renderer.graphToViewport(graphology.getNodeAttributes(source));
				const to = renderer.graphToViewport(graphology.getNodeAttributes(target));
				const dx = to.x - from.x;
				const dy = to.y - from.y;
				const lengthSquared = dx * dx + dy * dy;
				const t =
					lengthSquared === 0
						? 0
						: Math.max(
								0,
								Math.min(
									1,
									((x - from.x) * dx + (y - from.y) * dy) / lengthSquared,
								),
							);
				const distance = Math.hypot(x - (from.x + t * dx), y - (from.y + t * dy));
				if (distance < nearestDistance) {
					nearestDistance = distance;
					nearest = edge;
				}
			});
			return nearest;
		};

		renderer.on('downNode', handleDownNode);
		renderer.on('downStage', handleDownStage);
		renderer.on('clickStage', handleClickStage);
		renderer.on('clickNode', handleClickNode);
		renderer.on('doubleClickNode', handleDoubleClickNode);
		renderer.on('clickEdge', handleClickEdge);
		renderer.on('enterNode', handleEnterNode);
		renderer.on('leaveNode', handleLeaveNode);
		renderer.on('enterEdge', handleEnterEdge);
		renderer.on('leaveEdge', handleLeaveEdge);
		renderer.getMouseCaptor().on('mousemovebody', handleMoveBody);
		// mouseup is bound on `document` inside Sigma's captor, so a release
		// outside the canvas still drops the node. Deliberately *not* also
		// listening to `mouseleave`: treating "cursor hit the canvas edge /
		// a chrome overlay" as a drop cancelled the drag and let the next
		// move pan the camera, which is the "graph goes weird at the border"
		// bug.
		renderer.getMouseCaptor().on('mouseup', endDrag);
		// Alt-tabbing mid-gesture (or anything else that pulls focus away:
		// devtools, an OS dialog) means the eventual release lands in another
		// window and no `mouseup` ever reaches the captor. Without this, a node
		// drag leaves `enabledPanning` `false` for the rest of the component's
		// life, and a stage pan leaves `isPanning` — hence a "grabbing" cursor
		// — stuck the same way.
		const handleWindowBlur = () => endDrag();
		window.addEventListener('blur', handleWindowBlur);
		renderer.getCamera().on('updated', handleCameraUpdated);

		// The graph starts from a random scatter (see `buildGraphologyGraph`
		// above), so for the first moment every edge is stretched across a
		// huge, chaotic area rather than connecting its two settled
		// endpoints. Those long, criss-crossing, mostly-empty-space edges
		// read as faint/washed-out at the same alpha that looks like a solid
		// brand green once the layout has actually settled — not a wrong
		// color, just a much sparser one. Hiding the canvas for that one
		// unsettled beat (instead of trying to make the color read correctly
		// while mid-scatter) means the very first thing anyone sees is
		// already-settled, correctly-colored edges.
		containerRef.current.style.transition = 'none';
		containerRef.current.style.opacity = '0';
		// Sigma's mouse/touch captors keep listening even while the canvas is
		// invisible — without this, hovering over the still-scattering (but
		// unseen) initial layout fires `enterNode` for whatever happens to be
		// under the cursor, popping a hover card for a node the user can't
		// see and never touched.
		containerRef.current.style.pointerEvents = 'none';
		// Also clear out any hover state left over from a previous graph (e.g.
		// switching Data/Semantic layers while the cursor sits over the
		// canvas) — otherwise its popover would keep floating on screen for
		// this entire hidden window, over a graph it no longer refers to.
		onHoverNode(null);

		// Give the layout a moment to settle from its random scatter, then
		// fit/center the view once, mirroring the previous "layout stop" reset.
		const centerTimeout = window.setTimeout(() => {
			renderer.refresh();
			// Freezes the graph-to-viewport scale to this just-settled bounding
			// box instead of Sigma's default of recomputing it from *live* node
			// positions on every single simulation tick (`autoRescale`). Without
			// this, dragging one node far outside the rest of the graph — or
			// even just the physics still gently resettling after a drag —
			// keeps shifting that box, which rescales/repans the *entire*
			// canvas in lockstep every frame: every other node visibly
			// trembles even though only the one node actually moved. Freezing
			// it means a node dragged past this box simply goes off-frame
			// (pan/zoom to see it) instead of dragging the whole graph's scale
			// along with it.
			renderer.setCustomBBox(renderer.getBBox());
			// Always opens at 100%, centred on the whole graph: the reset is the default
			// view, so nothing is zoomed in further.
			void renderer
				.getCamera()
				.animatedReset()
				.then(() => {
					// Opened on a node (a `?semanticId=`/`?dataId=` deep link, such as
					// Discovery's Quick View): put it in the middle of the view rather than
					// wherever the whole-graph fit left it.
					const focusId = activeNodeIdRef.current;
					if (focusId == null || !graphology.hasNode(focusId)) return;
					const { x, y } = graphology.getNodeAttributes(focusId);
					const centered = renderer.viewportToFramedGraph(
						renderer.graphToViewport({ x, y }),
					);
					void renderer
						.getCamera()
						.animate(
							{ x: centered.x, y: centered.y },
							{ duration: FIT_ANIMATION_DURATION_MS },
						);
				});
			if (containerRef.current) {
				containerRef.current.style.transition = 'opacity 300ms ease-out';
				containerRef.current.style.opacity = '1';
				containerRef.current.style.pointerEvents = 'auto';
				syncCanvasCursor();
			}
		}, 1200);

		// The OS color scheme can change without remounting this component
		// (e.g. the system switching themes at sunset); react to it live
		// instead of leaving stale light/dark colors until the next navigation.
		const handleColorSchemeChange = () => {
			isDark = prefersDarkMode();
			edgeColors = getEdgeColors(isDark);
			const nextNodeTypeColor = isDark ? NODE_TYPE_COLOR_DARK : NODE_TYPE_COLOR_LIGHT;
			graphology.forEachNode((node, attributes) => {
				graphology.setNodeAttribute(node, 'color', nextNodeTypeColor[attributes.kind]);
			});
			renderer.setSetting('labelColor', {
				color: isDark ? LABEL_COLOR_DARK : LABEL_COLOR_LIGHT,
			});
			renderer.refresh();
		};
		const themeObserver = new MutationObserver(handleColorSchemeChange);
		themeObserver.observe(document.documentElement, {
			attributes: true,
			attributeFilter: ['data-theme'],
		});

		const resizeObserver = new ResizeObserver((entries) => {
			// ResizeObserver fires immediately on observe() and again during
			// layer/route transitions where the flex layout can momentarily
			// collapse the container to 0×0; skip those frames instead of
			// resizing into (and rendering at) an invalid size.
			const { width, height } = entries[0]?.contentRect ?? { width: 0, height: 0 };
			if (width === 0 || height === 0) return;
			renderer.resize();
		});
		resizeObserver.observe(containerRef.current);

		onControllerChange({
			getCamera: () => renderer.getCamera(),
			refresh: () => renderer.refresh(),
			resetExtent: () => {
				renderer.setCustomBBox(renderer.getBBox());
				renderer.refresh();
			},
			focusNode: (nodeId) => focusExpansionIfOffscreen([nodeId]),
			addExpansion,
			removeExpansion,
			subscribeNodeKinds: (listener) => {
				const emit = () => {
					const counts: Partial<Record<NodeType, number>> = {};
					graphology.forEachNode((_node, attributes) => {
						counts[attributes.kind] = (counts[attributes.kind] ?? 0) + 1;
					});
					listener(counts);
				};
				// A reveal can add thousands of nodes in a burst: count once per frame, not once
				// per node.
				let frame = 0;
				const emitSoon = () => {
					if (frame !== 0) return;
					frame = window.requestAnimationFrame(() => {
						frame = 0;
						emit();
					});
				};
				graphology.on('nodeAdded', emitSoon);
				graphology.on('nodeDropped', emitSoon);
				emit();
				return () => {
					window.cancelAnimationFrame(frame);
					graphology.off('nodeAdded', emitSoon);
					graphology.off('nodeDropped', emitSoon);
				};
			},
		});

		return () => {
			window.clearTimeout(centerTimeout);
			if (bboxAnimationFrame != null) cancelAnimationFrame(bboxAnimationFrame);
			iconLoadListeners.delete(refreshOnIconLoad);
			themeObserver.disconnect();
			window.removeEventListener('blur', handleWindowBlur);
			resizeObserver.disconnect();
			onControllerChange(null);
			onHoverNode(null);
			simulation.stop();
			rendererRef.current = null;
			renderer.kill();
		};
	}, [
		graph,
		onClickNode,
		onControllerChange,
		onDoubleClickNode,
		onHoverNode,
		onHoverEdge,
		onOpenConnection,
		onSelectEdge,
		onSelectNode,
	]);

	return <div ref={containerRef} className="h-full w-full" aria-label="Exploration graph" />;
};
