// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import { useState, type ReactNode } from 'react';

import { Button } from '@/common/Button';
import { Icon, IconName } from '@/common/icons';
import { Tag } from '@/common/Tag';
import { Text, TOOLTIP_CLASS } from '@/common/Text';
import { Tooltip } from '@nvidia/foundations-react-core';
import { ButtonTheme, Size } from '@/enums/button';

export type NodeInfoStat = {
	icon: IconName;
	label: string;
	/** A count, or text such as a column's name. */
	value: number | string;
	/** Opens the full list; the go-to arrow is only drawn when there is something to open. Without it nothing is drawn. */
	onOpen?: () => void;
};

type NodeInfoCardProps = {
	/** "Semantic Object" or "Data Object". */
	heading: string;
	icon: IconName;
	name: string;
	/** Muted text next to the name, e.g. "database • schema". */
	subtitle?: string;
	description: string | null;
	/** Shown muted under the description, e.g. "Synonyms: …". */
	extra?: string;
	stats: NodeInfoStat[];
	/** Tags in display order; one with `onClick` is a clickable tag, one without is read-only. */
	tags: { key: string; label: string; onClick?: () => void }[];
	actions: ReactNode;
	/** Status icons shown just before the actions (e.g. a Term's certification). */
	indicators?: ReactNode;
};

/** One bordered count with a go-to arrow (Figma "Exploration / Informational Window"). */
const StatBox = ({ icon, label, value, onOpen }: NodeInfoStat) => (
	<div className="flex min-w-0 flex-1 items-center justify-between rounded-lg border border-divider p-2 text-xs text-body">
		<span className="flex min-w-0 items-center gap-0.5">
			<Icon name={icon} className="h-6 w-6 shrink-0" aria-hidden />
			<span className="truncate">{label}:</span>
			<span className="ml-0.5 truncate">{value}</span>
		</span>
		{onOpen == null ? null : typeof value === 'string' || value > 0 ? (
			<Tooltip
				slotContent={`View ${label}`}
				side="bottom"
				align="end"
				className={TOOLTIP_CLASS}
			>
				<Button
					theme={ButtonTheme.Icon}
					size={Size.SMALL}
					iconOnly
					type="button"
					onClick={onOpen}
					aria-label={`View ${label}`}
				>
					<Icon name={IconName.GoToLink} className="h-6 w-6" aria-hidden />
				</Button>
			</Tooltip>
		) : (
			// Nothing to open: the arrow stays, greyed out.
			<Button
				theme={ButtonTheme.Icon}
				size={Size.SMALL}
				iconOnly
				type="button"
				disabled
				aria-label={`View ${label}`}
			>
				<Icon name={IconName.GoToLink} className="h-6 w-6" aria-hidden />
			</Button>
		)}
	</div>
);

/**
 * Bottom "Showing info on this …" window opened by clicking a graph node,
 * laid out as the Figma "Exploration / Informational Window".
 */
export const NodeInfoCard = ({
	heading,
	icon,
	name,
	subtitle,
	description,
	extra,
	stats,
	tags,
	actions,
	indicators,
}: NodeInfoCardProps) => {
	const [collapsed, setCollapsed] = useState(false);
	return (
		<section className="absolute bottom-4 left-4 z-20 flex w-[720px] max-w-[calc(100%-2rem)] flex-col overflow-hidden rounded-lg bg-surface-default dark:bg-surface-system shadow-menu">
			<header className="flex items-center justify-between bg-surface-header py-1 pl-3 pr-2">
				<p className="text-xs font-semibold text-body">Showing info on this {heading}</p>
				<Button
					theme={ButtonTheme.IconNeutral}
					size={Size.SMALL}
					iconOnly
					type="button"
					onClick={() => setCollapsed((value) => !value)}
					aria-label={collapsed ? 'Expand details' : 'Collapse details'}
					aria-expanded={!collapsed}
				>
					<Icon
						name={collapsed ? IconName.ExpandDiagonal : IconName.CollapseDiagonal}
						className="h-6 w-6"
					/>
				</Button>
			</header>
			{collapsed ? (
				<div className="flex items-center gap-1 px-3 py-2 text-body">
					<Icon name={icon} className="h-6 w-6 shrink-0" aria-hidden />
					<h2 className="truncate text-sm font-semibold">{name}</h2>
					<div className="ml-auto flex shrink-0 items-center gap-2">
						{indicators}
						<div className="flex items-center gap-1">{actions}</div>
					</div>
				</div>
			) : (
				<div className="flex flex-col gap-2 p-3">
					<div className="flex items-start justify-between gap-5">
						<div className="flex min-w-0 flex-col">
							<div className="flex items-center gap-1 text-body">
								<Icon name={icon} className="h-6 w-6 shrink-0" aria-hidden />
								<h2 className="truncate text-sm font-semibold">{name}</h2>
								{subtitle != null && (
									<span className="shrink-0 truncate text-xs text-secondary">
										{subtitle}
									</span>
								)}
							</div>
							<div className="pl-1 text-xs text-body">
								<Text as="p" text={description ?? ''}>
									{description || 'No description'}
								</Text>
							</div>
							{extra != null && (
								<div className="pl-1 text-xs text-secondary">
									<Text as="p" text={extra} />
								</div>
							)}
						</div>
						<div className="flex shrink-0 items-center gap-2">
							{indicators}
							<div className="flex items-center gap-1">{actions}</div>
						</div>
					</div>
					<div className="flex gap-1">
						{stats.map((stat) => (
							<StatBox key={stat.label} {...stat} />
						))}
					</div>
					{tags.length > 0 && (
						<div className="flex items-center gap-1 rounded-lg border border-divider p-2 text-body">
							<Icon name={IconName.Tag} className="h-6 w-6 shrink-0" aria-hidden />
							<div className="flex min-w-0 flex-wrap gap-1">
								{tags.map((tag) => (
									<Tag key={tag.key} label={tag.label} onClick={tag.onClick} />
								))}
							</div>
						</div>
					)}
				</div>
			)}
		</section>
	);
};
