// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import { StickyPageHeader } from '@/common/StickyPageHeader';
import { Text } from '@/common/Text';
import { TextVariant } from '@/enums/text';
import { Icon, IconName } from '@/common/icons';
import { ACCENT_THEMES } from '@/lib/accent-themes';
import { useAccentTheme } from '@/lib/theme';
import type { AccentTheme } from '@/types/theme';

/** The system side menu's icons in its order; the card clips the ones that do not fit. */
const NAV_ICONS = [
	'chat',
	'discovery',
	'glossary',
	'exploration',
	'data',
	'observability',
	'settings',
] as const;

// Static, fixed-size design files, so plain <img>s. Both schemes are rendered and CSS shows one.
/* eslint-disable @next/next/no-img-element */
const NavIcon = ({ name }: { name: (typeof NAV_ICONS)[number] }) => (
	<>
		<img
			src={`/nav/${name}-default.svg`}
			alt=""
			width={36}
			height={36}
			className="block size-9 shrink-0 dark:hidden"
		/>
		<img
			src={`/nav/dark/${name}-default.svg`}
			alt=""
			width={36}
			height={36}
			className="hidden size-9 shrink-0 dark:block"
		/>
	</>
);
/* eslint-enable @next/next/no-img-element */

// Skeleton bars: the design's fixed #ededf0 in light, the menu header tone in dark.
const Bar = ({ className }: { className: string }) => (
	<div className={`shrink-0 bg-[#ededf0] dark:bg-[var(--color-menu-header)] ${className}`} />
);

/**
 * Each card's preview colors (the hover tint is the active theme's, not the card's), fixed to the design's light values so a card shows
 * the same in light and dark mode and whichever theme is active. Whole class names
 * are written out because Tailwind reads them from source.
 */
const PREVIEW: Record<
	AccentTheme,
	{
		bar: string;
		band: string;
		row: string;
		dot: string;
		selectedBg: string;
		text: string;
	}
> = {
	sushi: {
		bar: 'bg-[#007880]',
		band: 'bg-[#edf6f6] dark:bg-[#339399]/12',
		row: 'bg-[#cce4e5] dark:bg-[#339399]/28',
		dot: 'bg-[#339399]',
		selectedBg: 'bg-[#cce4e5] dark:bg-[#339399]/28',
		text: 'text-[#266c71] dark:text-[#339399]',
	},
	lagoon: {
		bar: 'bg-[#26a2ae]',
		band: 'bg-[#f0f9f9] dark:bg-[#4cafb9]/12',
		row: 'bg-[#d4ecef] dark:bg-[#4cafb9]/28',
		dot: 'bg-[#4cafb9]',
		selectedBg: 'bg-[#d4ecef] dark:bg-[#4cafb9]/28',
		text: 'text-[#2f7178] dark:text-[#4cafb9]',
	},
	waterfall: {
		bar: 'bg-[#1483d3]',
		band: 'bg-[#eef6fc] dark:bg-[#439cdc]/12',
		row: 'bg-[#c3dff4] dark:bg-[#439cdc]/28',
		dot: 'bg-[#439cdc]',
		selectedBg: 'bg-[#c3dff4] dark:bg-[#439cdc]/28',
		text: 'text-[#236494] dark:text-[#439cdc]',
	},
	lime: {
		bar: 'bg-[#56a700]',
		band: 'bg-[#f1f8e5] dark:bg-[#76b900]/12',
		row: 'bg-[#ddedbf] dark:bg-[#76b900]/28',
		dot: 'bg-[#76b900]',
		selectedBg: 'bg-[#ddedbf] dark:bg-[#76b900]/28',
		text: 'text-[#76b900]',
	},
	grass: {
		bar: 'bg-[#2f945e]',
		band: 'bg-[#f0f7f4] dark:bg-[#59a97e]/12',
		row: 'bg-[#cae4d6] dark:bg-[#59a97e]/28',
		dot: 'bg-[#59a97e]',
		selectedBg: 'bg-[#cae4d6] dark:bg-[#59a97e]/28',
		text: 'text-[#386c50] dark:text-[#59a97e]',
	},
	purple: {
		bar: 'bg-[#aa25bf]',
		band: 'bg-[#f9f0fa] dark:bg-[#bb50cc]/12',
		row: 'bg-[#eac8ef] dark:bg-[#bb50cc]/28',
		dot: 'bg-[#bb50cc]',
		selectedBg: 'bg-[#eac8ef] dark:bg-[#bb50cc]/28',
		text: 'text-[#8f2e9f] dark:text-[#bb50cc]',
	},
	lollipop: {
		bar: 'bg-[#de156b]',
		band: 'bg-[#fdeff5] dark:bg-[#e54489]/12',
		row: 'bg-[#f7c3d9] dark:bg-[#e54489]/28',
		dot: 'bg-[#e54489]',
		selectedBg: 'bg-[#f7c3d9] dark:bg-[#e54489]/28',
		text: 'text-[#a4275c] dark:text-[#e54489]',
	},
	flamingo: {
		bar: 'bg-[#fb607b]',
		band: 'bg-[#fff4f6] dark:bg-[#fc8095]/12',
		row: 'bg-[#ffd7de] dark:bg-[#fc8095]/28',
		dot: 'bg-[#fc8095]',
		selectedBg: 'bg-[#ffd7de] dark:bg-[#fc8095]/28',
		text: 'text-[#ba2c44] dark:text-[#fc8095]',
	},
	orange: {
		bar: 'bg-[#ee7700]',
		band: 'bg-[#fef6ed] dark:bg-[#f19233]/12',
		row: 'bg-[#fbdcbe] dark:bg-[#f19233]/28',
		dot: 'bg-[#f19233]',
		selectedBg: 'bg-[#fbdcbe] dark:bg-[#f19233]/28',
		text: 'text-[#8e5721] dark:text-[#f19233]',
	},
	black: {
		bar: 'bg-[#171b20] dark:bg-[#9a9aa5]',
		band: 'bg-[#f1f2f3] dark:bg-[#b8b8c1]/10',
		row: 'bg-[#dcdee0] dark:bg-[#b8b8c1]/20',
		dot: 'bg-[#2b3036] dark:bg-[#b8b8c1]',
		selectedBg: 'bg-[#dcdee0] dark:bg-[#b8b8c1]/20',
		text: 'text-[#2b3036] dark:text-[#b8b8c1]',
	},
	yellow: {
		bar: 'bg-[#e9a800]',
		band: 'bg-[#fef9ed] dark:bg-[#f6c033]/12',
		row: 'bg-[#fcebbe] dark:bg-[#f6c033]/28',
		dot: 'bg-[#f6c033]',
		selectedBg: 'bg-[#fcebbe] dark:bg-[#f6c033]/28',
		text: 'text-[#83671f] dark:text-[#f6c033]',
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
			className={`group flex h-[248px] w-full min-w-0 cursor-pointer flex-col overflow-hidden rounded-[20px] border border-[var(--color-menu-divider)] bg-surface-default text-left shadow-backdrop transition-shadow focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-action ${
				selected ? '' : 'hover:shadow-menu'
			}`}
		>
			<div className="flex h-[188px] shrink-0 overflow-hidden">
				<div className="flex shrink-0 flex-col items-center gap-3 border-r border-[var(--color-menu-divider)] bg-surface-default px-3 py-4">
					{NAV_ICONS.map((name) => (
						<NavIcon key={name} name={name} />
					))}
				</div>
				<div className="flex min-w-0 flex-1 flex-col gap-3 overflow-hidden px-3 pt-3">
					<Bar className="h-4 w-[90px] rounded-lg" />
					<div className="flex gap-2">
						<Bar className="h-4 w-[120px] rounded-lg" />
						<div className={`h-4 w-[60px] shrink-0 rounded-lg ${colors.bar}`} />
					</div>
					{/* The band runs edge to edge; its pill sits at the content inset. */}
					<div className={`-mx-3 flex h-7 shrink-0 items-center px-3 ${colors.band}`}>
						<div className={`h-3 w-full rounded-md ${colors.row}`} />
					</div>
					<Bar className="h-3 w-full rounded-[5px]" />
					<Bar className="h-3 w-full rounded-[5px]" />
					<div className="flex items-start gap-3">
						<Bar className="h-3 min-w-px flex-1 rounded-[5px]" />
						<div className={`size-6 shrink-0 rounded-full ${colors.dot}`} />
					</div>
				</div>
			</div>
			<div
				className={`flex h-[60px] shrink-0 items-center border-t border-[var(--color-menu-divider)] px-[18px] text-sm transition-colors ${
					selected
						? `${colors.selectedBg} ${colors.text}`
						: 'text-body group-hover:bg-action-light-hover group-hover:text-action-text'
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
		// Same frame as the Configuration page: 40px padding around a 900px column.
		<div className="h-full overflow-auto bg-surface-system p-10">
			<StickyPageHeader contentClassName="max-w-[900px]">
				<div className="flex items-center gap-2">
					<Icon name={IconName.Theme} className="h-6 w-6 shrink-0 text-body" />
					<Text as="h1" variant={TextVariant.PageTitle}>
						Themes
					</Text>
				</div>
			</StickyPageHeader>
			<div className="mx-auto max-w-[900px]">
				<div role="radiogroup" aria-label="Accent color" className="grid grid-cols-3 gap-5">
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
		</div>
	);
};
