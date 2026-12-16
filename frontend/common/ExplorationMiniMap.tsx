// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import Link from 'next/link';

import { Icon, IconName } from '@/common/icons';

const WIDTH = 220;
const HEIGHT = 172;
const CENTER = { x: WIDTH / 2, y: HEIGHT / 2 };
/** The most neighbours drawn: past this the map would only be clutter at this size. */
const MAX_NEIGHBOURS = 6;
const RADIUS_X = 78;
const RADIUS_Y = 48;
const MAX_LABEL = 14;

const label = (name: string) =>
	name.length > MAX_LABEL ? `${name.slice(0, MAX_LABEL - 1)}…` : name;

type Neighbour = { id: string; name: string };

/**
 * The "View in Exploration" card of a Term's page: a small map of the Term and the Terms it is
 * connected to, which opens the Exploration graph on that Term (the same `?semanticId=` link
 * Discovery uses), where its connections show.
 */
export const ExplorationMiniMap = ({
	termId,
	termName,
	related,
}: {
	termId: string;
	termName: string;
	related: Neighbour[];
}) => {
	const href = `/exploration?semanticId=${encodeURIComponent(termId)}`;
	const neighbours = related.slice(0, MAX_NEIGHBOURS).map((term, index, all) => {
		const angle = (index / all.length) * 2 * Math.PI - Math.PI / 2;
		return {
			...term,
			x: CENTER.x + RADIUS_X * Math.cos(angle),
			y: CENTER.y + RADIUS_Y * Math.sin(angle),
		};
	});
	return (
		<div className="min-w-0 overflow-hidden rounded-lg border border-divider bg-surface-default">
			<div className="flex h-9 items-center justify-between gap-2 border-b border-divider py-0.5 pr-[7px] pl-3">
				<h2 className="text-sm font-semibold text-secondary">View in Exploration</h2>
				<Link
					href={href}
					aria-label={`View ${termName} in Exploration`}
					className="inline-flex h-[26px] w-[26px] shrink-0 items-center justify-center rounded-lg border border-transparent text-secondary transition-colors hover:bg-action-light-hover hover:text-action-fill dark:hover:bg-action-selected dark:hover:text-action-fill-hover"
				>
					<Icon name={IconName.GoToLink} className="h-6 w-6" aria-hidden />
				</Link>
			</div>
			<Link
				href={href}
				aria-label={`Open ${termName} in Exploration`}
				className="block h-[172px] bg-surface-system"
			>
				<svg viewBox={`0 0 ${WIDTH} ${HEIGHT}`} className="h-full w-full" aria-hidden>
					{neighbours.map((node) => (
						<line
							key={`edge-${node.id}`}
							x1={CENTER.x}
							y1={CENTER.y}
							x2={node.x}
							y2={node.y}
							className="stroke-obj-term/50"
							strokeWidth={1}
						/>
					))}
					{neighbours.map((node) => (
						<TermNode key={node.id} x={node.x} y={node.y} r={11} name={node.name} />
					))}
					<TermNode x={CENTER.x} y={CENTER.y} r={16} name={termName} active />
				</svg>
			</Link>
		</div>
	);
};

/** A Term as Exploration draws it: a soft green disc with the Term mark, its name below. */
const TermNode = ({
	x,
	y,
	r,
	name,
	active = false,
}: {
	x: number;
	y: number;
	r: number;
	name: string;
	active?: boolean;
}) => (
	<g>
		<circle
			cx={x}
			cy={y}
			r={r}
			className={`fill-surface-default stroke-obj-term ${active ? '' : 'opacity-80'}`}
			strokeWidth={active ? 2 : 1.5}
		/>
		<circle cx={x} cy={y} r={r} className="fill-obj-term/15" />
		<foreignObject x={x - r / 2} y={y - r / 2} width={r} height={r}>
			<Icon name={IconName.Terms} className="h-full w-full text-obj-term" aria-hidden />
		</foreignObject>
		<text
			x={x}
			y={y + r + 9}
			textAnchor="middle"
			className={`text-[7px] ${active ? 'fill-heading font-semibold' : 'fill-secondary'}`}
		>
			{label(name)}
		</text>
	</g>
);
