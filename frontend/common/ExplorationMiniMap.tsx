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
const RADIUS_Y = 52;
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
		<Link
			href={href}
			aria-label={`View ${termName} in Exploration`}
			className="group block min-w-0 overflow-hidden rounded-lg border border-divider bg-surface-default"
		>
			<span className="flex h-9 items-center justify-between gap-2 border-b border-divider py-0.5 pr-[7px] pl-3">
				<span className="text-sm font-semibold text-secondary">View in Exploration</span>
				<Icon
					name={IconName.GoToLink}
					className="h-6 w-6 shrink-0 text-secondary transition-colors group-hover:text-action-text"
					aria-hidden
				/>
			</span>
			<span className="block h-[172px] bg-surface-system bg-[radial-gradient(var(--color-divider-strong)_1px,transparent_1px)] bg-[length:12px_12px]">
				<svg
					viewBox={`0 0 ${WIDTH} ${HEIGHT}`}
					className="h-full w-full"
					role="img"
					aria-hidden
				>
					{neighbours.map((node) => (
						<line
							key={`edge-${node.id}`}
							x1={CENTER.x}
							y1={CENTER.y}
							x2={node.x}
							y2={node.y}
							className="stroke-divider-strong"
							strokeWidth={1}
						/>
					))}
					{neighbours.map((node) => (
						<g key={node.id}>
							<circle
								cx={node.x}
								cy={node.y}
								r={8}
								className="fill-surface-default stroke-divider-strong"
							/>
							<text
								x={node.x}
								y={node.y + 18}
								textAnchor="middle"
								className="fill-secondary text-[7px]"
							>
								{label(node.name)}
							</text>
						</g>
					))}
					<circle
						cx={CENTER.x}
						cy={CENTER.y}
						r={14}
						className="fill-surface-default stroke-action"
						strokeWidth={1.5}
					/>
					<text
						x={CENTER.x}
						y={CENTER.y + 26}
						textAnchor="middle"
						className="fill-secondary text-[7px] font-semibold"
					>
						{label(termName)}
					</text>
				</svg>
			</span>
		</Link>
	);
};
