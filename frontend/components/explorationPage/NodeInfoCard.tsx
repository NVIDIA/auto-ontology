// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import type { ReactNode } from 'react';

import { Button } from '@/common/Button';
import { Icon, IconName } from '@/common/icons';
import { Tag } from '@/common/Tag';
import { ButtonTheme, Size } from '@/enums/button';

export type NodeInfoStat = {
	icon: IconName;
	label: string;
	value: number;
	/** Opens the full list; the go-to arrow is only drawn when there is something to open. */
	onOpen: () => void;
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
	/** The raw catalog id. */
	id: string;
	stats: NodeInfoStat[];
	/** Tags in display order; one with `onClick` is a clickable tag, one without is read-only. */
	tags: { key: string; label: string; onClick?: () => void }[];
	actions: ReactNode;
	onClose: () => void;
	closeLabel: string;
};

/** One bordered count with a go-to arrow (Figma "Exploration / Informational Window"). */
const StatBox = ({ icon, label, value, onOpen }: NodeInfoStat) => (
	<div className="flex min-w-0 flex-1 items-center justify-between rounded-lg border border-divider p-2 text-xs text-body">
		<span className="flex items-center gap-0.5" title={label}>
			<Icon name={icon} className="h-6 w-6 shrink-0" aria-hidden />
			<span aria-label={label}>{value}</span>
		</span>
		{value > 0 && (
			<Button
				theme={ButtonTheme.Icon}
				size={Size.SMALL}
				iconOnly
				type="button"
				onClick={onOpen}
				aria-label={`View ${label}`}
				title={`View ${label}`}
			>
				<Icon name={IconName.GoToLink} className="h-6 w-6" />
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
	id,
	stats,
	tags,
	actions,
	onClose,
	closeLabel,
}: NodeInfoCardProps) => (
	<section className="absolute bottom-4 left-4 z-20 flex w-[720px] max-w-[calc(100%-2rem)] flex-col overflow-hidden rounded-lg bg-surface-default shadow-menu">
		<header className="flex items-center justify-between bg-surface-header py-1 pl-3 pr-2">
			<p className="text-xs font-semibold text-body">Showing info on this {heading}</p>
			<Button
				theme={ButtonTheme.IconNeutral}
				size={Size.SMALL}
				iconOnly
				type="button"
				onClick={onClose}
				aria-label={closeLabel}
			>
				<Icon name={IconName.Close} className="h-6 w-6" />
			</Button>
		</header>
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
					<p className="truncate pl-1 text-xs text-body" title={description ?? undefined}>
						{description || 'No description'}
					</p>
					{extra != null && (
						<p className="truncate pl-1 text-xs text-secondary" title={extra}>
							{extra}
						</p>
					)}
					<p className="truncate pl-1 font-mono text-xs text-secondary" title={id}>
						ID: {id}
					</p>
				</div>
				<div className="flex shrink-0 items-center gap-1">{actions}</div>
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
	</section>
);
