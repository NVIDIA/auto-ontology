// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import Link from 'next/link';
import { useQuery } from '@tanstack/react-query';

import { explorationApi } from '@/api/exploration';

import { Icon, IconName } from '@/common/icons';
import { getTableType } from '@/components/dataPage/get-table-type';
import { dataNodeKind, type NodeType } from '@/components/explorationPage/graph/nodeTypeColors';

const WIDTH = 220;
const HEIGHT = 172;
const CENTER = { x: WIDTH / 2, y: HEIGHT / 2 };
/** The most neighbours drawn: a busy Term fills the frame, as it does in Exploration. */
const MAX_NEIGHBOURS = 12;
/** Lines drawn: one per connection, however many have no node in view. */
const MAX_CONNECTIONS = 60;
const GOLDEN_ANGLE = Math.PI * (3 - Math.sqrt(5));
/** How far past the centre an unseen node sits, beyond the frame's corner. */
const OFF_FRAME = 200;
const MAX_LABEL = 14;

const label = (name: string) =>
	name.length > MAX_LABEL ? `${name.slice(0, MAX_LABEL - 1)}…` : name;

/** A repeatable 0..1 sequence for a Term, so its map looks the same on every visit. */
const seeded = (seed: string) => {
	let state = 0;
	for (const char of seed) state = (state * 31 + char.charCodeAt(0)) >>> 0;
	return () => {
		state = (state * 1664525 + 1013904223) >>> 0;
		return state / 2 ** 32;
	};
};

/** `kind` is what a Data-layer node is (table, view, materialized view); Terms have none. */
type Neighbour = { id: string; name: string; kind?: NodeType };

type DataKind = Extract<NodeType, 'table' | 'view' | 'materializedView'>;

// Each Data-layer kind in its AO object colour and icon, as Exploration draws it. Every class
// is spelled out in full so Tailwind finds it.
const DATA_STYLE: Record<
	DataKind,
	{ icon: IconName; halo: string; fill: string; stroke: string; text: string }
> = {
	table: {
		icon: IconName.Table,
		halo: 'fill-obj-table/20',
		fill: 'fill-obj-table/15',
		stroke: 'stroke-obj-table',
		text: 'text-obj-table',
	},
	view: {
		icon: IconName.View,
		halo: 'fill-obj-published-ds/20',
		fill: 'fill-obj-published-ds/15',
		stroke: 'stroke-obj-published-ds',
		text: 'text-obj-published-ds',
	},
	materializedView: {
		icon: IconName.MaterializedView,
		halo: 'fill-obj-database/20',
		fill: 'fill-obj-database/15',
		stroke: 'stroke-obj-database',
		text: 'text-obj-database',
	},
};

const dataStyle = (kind: NodeType | undefined) =>
	DATA_STYLE[kind === 'view' || kind === 'materializedView' ? kind : 'table'];

/**
 * The "View in Exploration" card of a Term's page: a small map of the Term and the Terms it is
 * connected to, which opens the Exploration graph on that Term (the same `?semanticId=` link
 * Discovery uses), where its connections show.
 */
export const ExplorationMiniMap = ({
	href,
	name: termName,
	related,
	layer = 'semantic',
	kind,
}: {
	/** Where the Exploration graph opens on this object. */
	href: string;
	name: string;
	related: Neighbour[];
	/** Which Exploration layer it opens on: Terms as discs, or the Data layer's tables as squares. */
	layer?: 'semantic' | 'data';
	/** The focused object's Data-layer kind. */
	kind?: NodeType;
}) => {
	const random = seeded(href);
	// Every connection gets a line. The first few also get a node, near the Term; the rest sit
	// past the frame, so only their line shows, running out of view as in the zoomed-in graph.
	const connections = related.slice(0, MAX_CONNECTIONS).map((term, index) => {
		const angle = index * GOLDEN_ANGLE + random() * 0.3;
		const shown = index < MAX_NEIGHBOURS;
		const distance = shown ? 42 + random() * 60 : OFF_FRAME;
		return {
			...term,
			shown,
			x: CENTER.x + Math.cos(angle) * distance * 1.3,
			y: CENTER.y + Math.sin(angle) * distance,
			r: 10 + random() * 6,
		};
	});
	// The surface of the Data page's clickable cards (`CARD_SURFACE`): the backdrop shadow at rest,
	// the menu shadow on hover and focus, and a lighter stroke on hover in dark mode.
	return (
		<div className="group relative min-w-0 overflow-hidden rounded-lg border border-divider bg-surface-default cursor-pointer shadow-backdrop transition-shadow hover:shadow-menu has-[:focus-visible]:shadow-menu dark:hover:border-secondary">
			<div className="flex h-9 items-center justify-between gap-2 border-b border-divider py-0.5 pr-[7px] pl-3 transition-colors group-hover:bg-action-light-hover dark:group-hover:bg-action-selected">
				<h2 className="text-sm font-semibold text-secondary transition-colors group-hover:text-action-fill dark:group-hover:text-action-fill-hover">
					View in Exploration
				</h2>
				<Link
					href={href}
					aria-label={`View ${termName} in Exploration`}
					className="inline-flex h-[26px] w-[26px] shrink-0 items-center justify-center rounded-lg border border-transparent text-secondary transition-colors after:absolute after:inset-0 group-hover:text-action-fill dark:group-hover:text-action-fill-hover"
				>
					<Icon name={IconName.GoToLink} className="h-6 w-6" aria-hidden />
				</Link>
			</div>
			<div className="block h-[172px] overflow-hidden bg-surface-system">
				<svg viewBox={`0 0 ${WIDTH} ${HEIGHT}`} className="h-full w-full" aria-hidden>
					{connections.map((node) => (
						<line
							key={`edge-${node.id}`}
							x1={CENTER.x}
							y1={CENTER.y}
							x2={node.x}
							y2={node.y}
							className={layer === 'data' ? 'stroke-action' : 'stroke-obj-term/60'}
							strokeWidth={1.5}
						/>
					))}
					{connections
						.filter((node) => node.shown)
						.map((node) => (
							<MapNode
								key={node.id}
								layer={layer}
								kind={node.kind}
								x={node.x}
								y={node.y}
								r={node.r}
								name={node.name}
							/>
						))}
					<MapNode
						layer={layer}
						kind={kind}
						x={CENTER.x}
						y={CENTER.y}
						r={22}
						name={termName}
						active
					/>
				</svg>
			</div>
		</div>
	);
};

/**
 * An object as Exploration draws it: a Term is a soft green disc with the Term mark, a table
 * a soft orange rounded square with the table mark, each with its name below.
 */
const MapNode = ({
	layer,
	kind,
	x,
	y,
	r,
	name,
	active = false,
}: {
	layer: 'semantic' | 'data';
	kind?: NodeType;
	x: number;
	y: number;
	r: number;
	name: string;
	active?: boolean;
}) => (
	<g>
		{layer === 'data' ? (
			<>
				{active && (
					<rect
						x={x - r - 5}
						y={y - r - 5}
						width={2 * r + 10}
						height={2 * r + 10}
						rx={r * 0.5}
						className={dataStyle(kind).halo}
					/>
				)}
				<rect
					x={x - r}
					y={y - r}
					width={2 * r}
					height={2 * r}
					rx={r * 0.35}
					className={`fill-surface-default ${dataStyle(kind).stroke}`}
					strokeWidth={active ? 2 : 1.5}
				/>
				<rect
					x={x - r}
					y={y - r}
					width={2 * r}
					height={2 * r}
					rx={r * 0.35}
					className={dataStyle(kind).fill}
				/>
			</>
		) : (
			<>
				<circle
					cx={x}
					cy={y}
					r={r}
					className={`fill-surface-default stroke-obj-term ${active ? '' : 'opacity-80'}`}
					strokeWidth={active ? 2 : 1.5}
				/>
				<circle cx={x} cy={y} r={r} className="fill-obj-term/15" />
			</>
		)}
		<foreignObject x={x - r / 2} y={y - r / 2} width={r} height={r}>
			<Icon
				name={layer === 'data' ? dataStyle(kind).icon : IconName.Terms}
				className={`h-full w-full ${layer === 'data' ? dataStyle(kind).text : 'text-obj-term'}`}
				aria-hidden
			/>
		</foreignObject>
		{active ? (
			<text
				x={x}
				y={y + r + 13}
				textAnchor="middle"
				className="fill-secondary text-[12px] font-semibold"
			>
				{label(name)}
			</text>
		) : (
			// Too small to read, so a name shows as three dots, as Exploration draws it.
			[-4, 0, 4].map((dx) => (
				<circle key={dx} cx={x + dx} cy={y + r + 5} r={1.2} className="fill-secondary" />
			))
		)}
	</g>
);

/** Where Exploration's Semantic layer opens on a Term. */
export const termExplorationHref = (termId: string) =>
	`/exploration?semanticId=${encodeURIComponent(termId)}`;

/** Where Exploration's Data layer opens on a table or view. */
export const dataExplorationHref = (tableId: string) =>
	`/exploration?view=data&dataId=${encodeURIComponent(tableId)}`;

/**
 * The same card for a table or view: its connections are the tables the Data layer's graph
 * joins it to, read from that graph (the same read Exploration makes) for its database.
 */
export const DataExplorationMiniMap = ({
	databaseId,
	tableId,
	name,
	tableType,
}: {
	databaseId: string;
	tableId: string;
	name: string;
	tableType?: string | null;
}) => {
	const { data } = useQuery({
		queryKey: ['exploration', 'data-graph', databaseId],
		queryFn: () => explorationApi.getDataExplorationGraph(databaseId),
		staleTime: 5 * 60 * 1000,
	});
	const graph = data?.data;
	const related: Neighbour[] = [];
	if (graph != null) {
		const nodes = new Map(graph.nodes.map((node) => [node.id, node]));
		const seen = new Set<string>();
		for (const link of graph.links) {
			const other =
				link.source === tableId
					? link.target
					: link.target === tableId
						? link.source
						: null;
			if (other == null || seen.has(other)) continue;
			seen.add(other);
			const node = nodes.get(other);
			related.push({
				id: other,
				name: node?.name ?? '',
				kind: dataNodeKind(getTableType(node?.table_type)),
			});
		}
	}
	return (
		<ExplorationMiniMap
			href={dataExplorationHref(tableId)}
			name={name}
			related={related}
			layer="data"
			kind={dataNodeKind(getTableType(tableType))}
		/>
	);
};
