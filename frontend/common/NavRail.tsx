// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import Link from 'next/link';
import { usePathname } from 'next/navigation';
import { Icon, IconName } from '@/common/icons';

/** Menu icons the design ships, each in default, hover and selected versions. */
type DesignIconName =
	| 'chat'
	| 'discovery'
	| 'glossary'
	| 'observability'
	| 'exploration'
	| 'data'
	| 'settings';

type NavItem = {
	/** Icon from the design. Items the design has no icon for use `icon` instead. */
	designIcon?: DesignIconName;
	icon?: IconName;
	href: string;
	label: string;
	adminOnly?: boolean;
};

const navItems: NavItem[] = [
	{ designIcon: 'chat', href: '/chat', label: 'Chat' },
	{ designIcon: 'discovery', href: '/discovery', label: 'Discovery' },
	{ designIcon: 'glossary', href: '/terms', label: 'Glossary' },
	{ designIcon: 'observability', href: '/analysis', label: 'Analysis' },
	{ designIcon: 'exploration', href: '/exploration', label: 'Exploration' },
	{ designIcon: 'data', href: '/data', label: 'Data' },
	{ icon: IconName.ChartLine, href: '/analytics', label: 'Analytics', adminOnly: true },
	// Settings is admin-only and now also contains Users and Single Sign-On
	// (see app/settings/*). Viewers don't see it.
	{
		designIcon: 'settings',
		href: '/settings',
		label: 'Settings',
		adminOnly: true,
	},
];

const TILE = 'relative block size-9 max-w-none shrink-0';

const TILE_CLIP = 'block w-9 shrink-0';

// Open, the label's color carries on from the icon tile. The tile's own rounded
// right corners would leave a notch where the two meet, so these two corner
// pieces fill just that gap, outside the tile's curve, with the row's color
// (`--row`; `--r` is the tile's corner radius, which differs per state).
const NOTCH =
	'pointer-events-none absolute hidden size-[var(--r)] [left:calc(var(--r)*-1)] group-hover/rail:block group-has-[:focus-visible]/rail:block';
const NOTCH_TOP =
	'top-0 [background:radial-gradient(circle_at_0_100%,transparent_var(--r),var(--row)_var(--r))]';
const NOTCH_BOTTOM =
	'bottom-0 [background:radial-gradient(circle_at_0_0,transparent_var(--r),var(--row)_var(--r))]';

type Theme = 'light' | 'dark';

// The icons are static, fixed-size files, so a plain <img> is all they need.
/* eslint-disable @next/next/no-img-element */

// The default glyphs are drawn in the text color, so they double as masks: the hover and
// selected states paint them with the accent (`bg-action`) on an accent tile, which the
// design's baked-in lime files could not follow. Tailwind needs each URL written out whole.
const GLYPH_MASK: Record<DesignIconName, string> = {
	chat: '[mask-image:url(/nav/chat-default.svg)]',
	discovery: '[mask-image:url(/nav/discovery-default.svg)]',
	glossary: '[mask-image:url(/nav/glossary-default.svg)]',
	observability: '[mask-image:url(/nav/observability-default.svg)]',
	exploration: '[mask-image:url(/nav/exploration-default.svg)]',
	data: '[mask-image:url(/nav/data-default.svg)]',
	settings: '[mask-image:url(/nav/settings-default.svg)]',
};

const Glyph = ({ name }: { name: DesignIconName }) => (
	<span
		aria-hidden
		className={`${TILE} bg-action [mask-position:center] [mask-repeat:no-repeat] [mask-size:36px_36px] ${GLYPH_MASK[name]}`}
	/>
);

// One theme's icon states. Which theme shows is the page's color scheme,
// decided in CSS by the wrapper in `DesignIcon`, so nothing waits on JavaScript.
// Hover and selected sit on an accent tile; the tile is a span so it follows the theme.
const IconStates = ({
	name,
	active,
	theme,
}: {
	name: DesignIconName;
	active: boolean;
	theme: Theme;
}) => {
	const dir = theme === 'dark' ? '/nav/dark' : '/nav';

	if (active) {
		return (
			<span
				className={`${TILE} rounded-lg bg-action-selected group-hover/rail:rounded-r-none group-has-[:focus-visible]/rail:rounded-r-none`}
			>
				<Glyph name={name} />
			</span>
		);
	}

	return (
		<>
			<img
				src={`${dir}/${name}-default.svg`}
				alt=""
				width={36}
				height={36}
				className={`${TILE} group-hover:hidden`}
			/>
			<span
				className={`${TILE} hidden rounded bg-action-light-hover group-hover:block group-hover/rail:rounded-r-none group-has-[:focus-visible]/rail:rounded-r-none`}
			>
				<Glyph name={name} />
			</span>
		</>
	);
};
/* eslint-enable @next/next/no-img-element */

const DesignIcon = ({ name, active }: { name: DesignIconName; active: boolean }) => (
	<>
		<span className={`${TILE_CLIP} dark:hidden`}>
			<IconStates name={name} active={active} theme="light" />
		</span>
		<span className={`${TILE_CLIP} hidden dark:block`}>
			<IconStates name={name} active={active} theme="dark" />
		</span>
	</>
);

// The rail opens on hover with CSS alone (`group/rail`), not state, and with no
// animation: the width, the row highlight, the label and the icon's hover then
// all change in the same frame. An animated width would show the icon's hover
// first and the rest of the row only as it caught up.
export const NavRail = ({
	isAdmin = false,
	showAnalysis = true,
}: {
	isAdmin?: boolean;
	/** False when no kind of analysis is enabled, so the page is not offered. */
	showAnalysis?: boolean;
}) => {
	const pathname = usePathname();
	const visibleItems = navItems.filter(
		(item) => (!item.adminOnly || isAdmin) && (showAnalysis || item.href !== '/analysis'),
	);

	const renderItem = (item: NavItem) => {
		const isActive = pathname.startsWith(item.href);

		// Open, the row's color runs on past the icon tile behind the label: pale
		// green on hover, a stronger green for the current page. The tile carries
		// its own color, so the two meet without doubling up.
		const labelColor = isActive
			? '[--r:8px] [--row:var(--color-action-selected)] bg-action-selected text-action'
			: '[--r:4px] [--row:transparent] text-body group-hover:[--row:var(--color-action-light-hover)] group-hover:bg-action-light-hover group-hover:text-action';

		const fallbackIconColor = isActive
			? 'rounded-lg group-hover/rail:rounded-r-none group-has-[:focus-visible]/rail:rounded-r-none bg-action-selected text-action'
			: 'rounded group-hover/rail:rounded-r-none group-has-[:focus-visible]/rail:rounded-r-none text-body group-hover:bg-action-light-hover group-hover:text-action';

		return (
			<Link
				key={item.href}
				href={item.href}
				className="group flex h-9 w-full shrink-0 items-center overflow-hidden rounded-lg"
			>
				{item.designIcon ? (
					<DesignIcon name={item.designIcon} active={isActive} />
				) : (
					<span className={`${TILE_CLIP} h-9 ${fallbackIconColor}`}>
						<span className="flex size-9 items-center justify-center">
							{item.icon ? (
								<Icon name={item.icon} className="h-6 w-6 shrink-0" />
							) : null}
						</span>
					</span>
				)}
				<span
					className={`relative flex h-9 min-w-0 flex-1 items-center rounded-r-lg pr-3 text-sm whitespace-nowrap ${labelColor}`}
				>
					<span aria-hidden className={`${NOTCH} ${NOTCH_TOP}`} />
					<span aria-hidden className={`${NOTCH} ${NOTCH_BOTTOM}`} />
					<span className="truncate">{item.label}</span>
				</span>
			</Link>
		);
	};

	return (
		<nav className="relative h-full w-[60px] shrink-0 border-r border-[#e9eaea] bg-surface-default font-sf dark:border-[#3a3a43] dark:bg-[#202026]">
			<div className="group/rail absolute inset-y-0 left-0 flex w-full flex-col gap-3 overflow-hidden bg-surface-default px-3 py-4 hover:z-30 hover:w-[148px] hover:shadow-[0_2px_6px_rgba(80,80,80,0.25)] has-[:focus-visible]:z-30 has-[:focus-visible]:w-[148px] has-[:focus-visible]:shadow-[0_2px_6px_rgba(80,80,80,0.25)] dark:bg-[#202026] dark:hover:shadow-[0_2px_6px_rgba(0,0,0,0.4)] dark:has-[:focus-visible]:shadow-[0_2px_6px_rgba(0,0,0,0.4)]">
				{visibleItems.map(renderItem)}
			</div>
		</nav>
	);
};
