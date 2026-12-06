// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import { Icon, IconName } from '@/common/icons';
import { ACCENT_THEMES } from '@/lib/accent-themes';
import { useAccentTheme } from '@/lib/theme';
import type { AccentTheme } from '@/types/theme';

const NAV_ICONS: IconName[] = [
	IconName.ChatBubble,
	IconName.Discovery,
	IconName.Terms,
	IconName.Exploration,
];

const Bar = ({ className }: { className: string }) => (
	<div className={`h-4 rounded-[10px] bg-zinc-100 dark:bg-zinc-800 ${className}`} />
);

/**
 * Each card's preview colors, fixed to the design's light values so a card shows
 * the same in light and dark mode and whichever theme is active. Whole class names
 * are written out because Tailwind reads them from source.
 */
const PREVIEW: Record<
	AccentTheme,
	{
		bar: string;
		row: string;
		dot: string;
		hover: string;
		selectedBg: string;
		text: string;
	}
> = {
	sushi: {
		bar: 'bg-[#007880]',
		row: 'bg-[#cce4e5]',
		dot: 'bg-[#339399]',
		hover: 'group-hover:bg-[#edf6f6] group-hover:text-[#339399]',
		selectedBg: 'bg-[#cce4e5]',
		text: 'text-[#339399]',
	},
	lagoon: {
		bar: 'bg-[#26a2ae]',
		row: 'bg-[#d4ecef]',
		dot: 'bg-[#4cafb9]',
		hover: 'group-hover:bg-[#f0f9f9] group-hover:text-[#4cafb9]',
		selectedBg: 'bg-[#d4ecef]',
		text: 'text-[#4cafb9]',
	},
	waterfall: {
		bar: 'bg-[#1483d3]',
		row: 'bg-[#c3dff4]',
		dot: 'bg-[#439cdc]',
		hover: 'group-hover:bg-[#eef6fc] group-hover:text-[#439cdc]',
		selectedBg: 'bg-[#c3dff4]',
		text: 'text-[#439cdc]',
	},
	lime: {
		bar: 'bg-[#56a700]',
		row: 'bg-[#ddedbf]',
		dot: 'bg-[#76b900]',
		hover: 'group-hover:bg-[#f1f8e5] group-hover:text-[#76b900]',
		selectedBg: 'bg-[#ddedbf]',
		text: 'text-[#76b900]',
	},
	purple: {
		bar: 'bg-[#aa25bf]',
		row: 'bg-[#eac8ef]',
		dot: 'bg-[#bb50cc]',
		hover: 'group-hover:bg-[#f9f0fa] group-hover:text-[#bb50cc]',
		selectedBg: 'bg-[#eac8ef]',
		text: 'text-[#bb50cc]',
	},
	lollipop: {
		bar: 'bg-[#d13276]',
		row: 'bg-[#f7c3d9]',
		dot: 'bg-[#e54489]',
		hover: 'group-hover:bg-[#fdeff5] group-hover:text-[#e54489]',
		selectedBg: 'bg-[#f7c3d9]',
		text: 'text-[#e54489]',
	},
	flamingo: {
		bar: 'bg-[#fb607b]',
		row: 'bg-[#ffd7de]',
		dot: 'bg-[#fc8095]',
		hover: 'group-hover:bg-[#fff4f6] group-hover:text-[#fc8095]',
		selectedBg: 'bg-[#ffd7de]',
		text: 'text-[#fc8095]',
	},
	orange: {
		bar: 'bg-[#ee7700]',
		row: 'bg-[#fbdcbe]',
		dot: 'bg-[#f19233]',
		hover: 'group-hover:bg-[#fef6ed] group-hover:text-[#f19233]',
		selectedBg: 'bg-[#fbdcbe]',
		text: 'text-[#f19233]',
	},
	yellow: {
		bar: 'bg-[#e9a800]',
		row: 'bg-[#fcebbe]',
		dot: 'bg-[#f6c033]',
		hover: 'group-hover:bg-[#fef9ed] group-hover:text-[#f6c033]',
		selectedBg: 'bg-[#fcebbe]',
		text: 'text-[#f6c033]',
	},
};

/**
 * A miniature of the app in one accent, drawn in that theme's fixed colors.
 */
const ThemeCard = ({
	id,
	label,
	selected,
	onSelect,
}: {
	id: AccentTheme;
	label: string;
	selected: boolean;
	onSelect: (id: AccentTheme) => void;
}) => {
	const colors = PREVIEW[id];
	return (
		<button
			type="button"
			role="radio"
			aria-checked={selected}
			onClick={() => onSelect(id)}
			className="group flex h-[248px] w-full min-w-0 cursor-pointer flex-col overflow-hidden rounded-[20px] border border-zinc-200 bg-surface-default text-left transition-shadow hover:shadow-md focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-zinc-400 dark:border-zinc-800"
		>
			<div className="flex min-h-0 flex-1 overflow-hidden border-b border-zinc-200 dark:border-zinc-800">
				<div className="flex shrink-0 flex-col items-center gap-3 border-r border-zinc-200 px-3 py-4 dark:border-zinc-800">
					{NAV_ICONS.map((name) => (
						<Icon key={name} name={name} className="size-6 shrink-0 text-body" />
					))}
				</div>
				<div className="flex min-w-0 flex-1 flex-col gap-4 pt-4">
					<div className="flex flex-col gap-2 pl-3">
						<Bar className="w-[90px]" />
						<div className="flex gap-1">
							<Bar className="w-[120px]" />
							<div className={`h-4 w-[60px] rounded-[10px] ${colors.bar}`} />
						</div>
					</div>
					<div className="flex flex-col gap-2">
						<div className={`h-4 ${colors.row}`} />
						<Bar className="mr-6 ml-3" />
						<Bar className="mr-6 ml-3" />
						<div className="mr-3 flex justify-end">
							<div className={`size-5 rounded-full ${colors.dot}`} />
						</div>
					</div>
				</div>
			</div>
			<div
				className={`flex h-[60px] shrink-0 items-center px-[18px] text-sm transition-colors ${
					selected ? `${colors.selectedBg} ${colors.text}` : `text-body ${colors.hover}`
				}`}
			>
				<span className="min-w-0 flex-1 truncate">{label}</span>
			</div>
		</button>
	);
};

export const ThemesView = () => {
	const [accent, setAccent] = useAccentTheme();

	return (
		<div className="flex h-full flex-col overflow-auto bg-surface-system px-10 pb-10 pt-8">
			<div className="mb-10 flex items-center gap-1">
				<Icon name={IconName.Theme} className="size-6 shrink-0 text-body" />
				<h1 className="text-base font-semibold text-heading">Themes</h1>
			</div>
			<div
				role="radiogroup"
				aria-label="Accent color"
				className="grid max-w-[1190px] grid-cols-[repeat(auto-fill,minmax(260px,1fr))] gap-5"
			>
				{ACCENT_THEMES.map((theme) => (
					<ThemeCard
						key={theme.id}
						id={theme.id}
						label={theme.label}
						selected={accent === theme.id}
						onSelect={setAccent}
					/>
				))}
			</div>
		</div>
	);
};
