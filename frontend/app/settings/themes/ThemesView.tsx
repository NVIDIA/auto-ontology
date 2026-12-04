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
 * A miniature of the app in one accent. `data-accent` scopes that theme's
 * Action/* tokens to the card, so the swatches show the real colours in the
 * current light or dark mode.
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
}) => (
	<button
		type="button"
		data-accent={id}
		role="radio"
		aria-checked={selected}
		onClick={() => onSelect(id)}
		className={`flex h-[248px] w-full min-w-0 cursor-pointer flex-col overflow-hidden rounded-[20px] border bg-surface-default text-left transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-action ${
			selected
				? 'border-action ring-1 ring-action'
				: 'border-zinc-200 hover:border-action dark:border-zinc-800'
		}`}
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
						<div className="h-4 w-[60px] rounded-[10px] bg-action-dark-hover" />
					</div>
				</div>
				<div className="flex flex-col gap-2">
					<div className="h-4 rounded-r-none bg-action-selected pl-3" />
					<Bar className="mr-6 ml-3" />
					<Bar className="mr-6 ml-3" />
					<div className="mr-3 flex justify-end">
						<div className="size-5 rounded-full bg-action" />
					</div>
				</div>
			</div>
		</div>
		<div className="flex h-[60px] shrink-0 items-center gap-2 px-[18px] text-sm text-body">
			<span className="min-w-0 flex-1 truncate">{label}</span>
			{selected && <Icon name={IconName.Check} className="size-5 shrink-0 text-action" />}
		</div>
	</button>
);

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
