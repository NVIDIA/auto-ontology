// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import { useState } from 'react';
import { useRouter } from 'next/navigation';
import { signOut, useSession } from '@/auth/auth-client';
import { userCan } from '@/auth/permissions';
import { SelectButton } from '@/common/Button';
import { UserAvatar } from '@/common/UserAvatar';
import { Popover } from '@/common/Popover';
import { SelectButtonTheme } from '@/enums/button';
import { useThemeMode } from '@/lib/theme';
import type { MenuIconName, ThemeMode } from '@/types/theme';
import { initials } from '@/lib/initials';

const MODE_OPTIONS: { value: ThemeMode; label: string }[] = [
	{ value: 'light', label: 'Light' },
	{ value: 'dark', label: 'Dark' },
	{ value: 'device', label: 'Default' },
];

/**
 * The design ships these as single-color SVGs; painting them as a mask lets
 * one file take the row's text color in both schemes and on hover.
 */
const ICON_MASKS: Record<MenuIconName, string> = {
	user: 'mask-[url(/user-menu/user.svg)]',
	'api-tokens': 'mask-[url(/user-menu/api-tokens.svg)]',
	theme: 'mask-[url(/user-menu/theme.svg)]',
	'sign-out': 'mask-[url(/user-menu/sign-out.svg)]',
	chevron: 'mask-[url(/user-menu/chevron.svg)]',
};

const MenuIcon = ({ name }: { name: MenuIconName }) => (
	<span
		aria-hidden="true"
		className={`block size-6 shrink-0 bg-current mask-contain mask-no-repeat ${ICON_MASKS[name]}`}
	/>
);

const isInModeList = (target: Node): boolean =>
	target instanceof Element && target.closest('[data-mode-menu]') !== null;

const itemClasses =
	'flex w-full items-center gap-1 py-1 pl-3 text-left text-sm leading-5 text-body transition-colors hover:bg-action-light-hover hover:text-action-text active:bg-action-selected active:text-action-text disabled:cursor-not-allowed disabled:text-disabled disabled:hover:bg-transparent';

export const UserMenu = ({ version }: { version?: string }) => {
	const { data } = useSession();
	const router = useRouter();
	const [signingOut, setSigningOut] = useState(false);
	const [mode, setMode] = useThemeMode();

	if (!data) return null;

	const { user } = data;
	const initial = initials(user.name || user.email || '');
	const fullName = user.name || user.email;
	// Title-case the role, e.g. "admin" → "Admin".
	const roleLabel = user.role
		? user.role.charAt(0).toUpperCase() + user.role.slice(1).toLowerCase()
		: null;
	// The second line is the email, unless the name already is the email.
	const secondaryLine = user.name && user.name !== user.email ? user.email : roleLabel;

	const canManageTokens = userCan(
		{ id: user.id, role: user.role ?? null },
		{ apiToken: ['manage'] },
	);

	const handleSignOut = async () => {
		setSigningOut(true);
		await signOut();
		// Hard navigation so the root layout re-runs server-side without a
		// session and drops the app shell (NavRail / top bar).
		window.location.href = '/login';
	};

	return (
		<Popover
			// Return focus to the avatar button when the menu closes.
			restoreFocus
			// The Mode list is portaled out of this panel, so a press in it would
			// otherwise count as outside and close the menu before the click lands.
			ignorePress={isInModeList}
			panelClassName="w-[230px] overflow-clip pb-3"
			surfaceClassName="rounded-lg bg-[var(--color-menu-surface)] shadow-menu"
			trigger={({ open, toggle }) => (
				<SelectButton
					theme={SelectButtonTheme.Avatar}
					onClick={toggle}
					aria-haspopup="menu"
					aria-expanded={open}
					aria-label="User menu"
				>
					<UserAvatar size="lg" image={user.image}>
						{initial}
					</UserAvatar>
				</SelectButton>
			)}
		>
			{({ close }) => (
				<>
					<div className="flex items-center gap-2 bg-[var(--color-menu-header)] py-4 pl-3">
						<UserAvatar size="xl" image={user.image}>
							{initial}
						</UserAvatar>
						<div className="min-w-0 pr-3">
							<p className="truncate text-sm leading-5 font-semibold text-heading">
								{fullName}
							</p>
							{secondaryLine ? (
								<p className="truncate text-sm leading-5 text-body">
									{secondaryLine}
								</p>
							) : null}
						</div>
					</div>
					<div className="mt-3 flex flex-col gap-1">
						<button
							type="button"
							className={itemClasses}
							onClick={() => {
								close();
								router.push('/account/profile');
							}}
						>
							<MenuIcon name="user" />
							My Profile
						</button>
						{canManageTokens ? (
							<button
								type="button"
								className={itemClasses}
								onClick={() => {
									close();
									router.push('/account/api-tokens');
								}}
							>
								<MenuIcon name="api-tokens" />
								API Tokens
							</button>
						) : null}
						<div className="flex items-center justify-between py-1 pr-3 pl-3 text-sm leading-5 text-body">
							<span className="flex items-center gap-1">
								<MenuIcon name="theme" />
								Mode
							</span>
							<Popover
								// `menu` gives the list arrow-key navigation, focus on the checked
								// option when it opens, and focus back on Mode when it closes.
								menu
								surfaceClassName="rounded-lg bg-[var(--color-menu-surface)] drop-shadow-[0_2px_3px_var(--color-shadow-menu)]"
								panelClassName="w-24 py-1.5"
								trigger={({ open, toggle }) => (
									<button
										type="button"
										onClick={toggle}
										aria-haspopup="menu"
										aria-expanded={open}
										aria-label="Mode"
										className={`flex items-center rounded-lg border border-action py-px pr-1 pl-2 text-xs leading-[18px] text-action-text transition-colors hover:bg-action-button-hover hover:text-on-button ${open ? 'bg-action-button-hover text-on-button' : ''}`}
									>
										{MODE_OPTIONS.find((o) => o.value === mode)?.label}
										<MenuIcon name="chevron" />
									</button>
								)}
							>
								{({ close: closeModes }) => (
									<div data-mode-menu role="menu" aria-label="Mode">
										{MODE_OPTIONS.map((option) => (
											<button
												key={option.value}
												type="button"
												role="menuitemradio"
												aria-checked={mode === option.value}
												onClick={() => {
													setMode(option.value);
													closeModes();
												}}
												className={`block w-full py-1.5 pl-4 text-left text-xs leading-[18px] transition-colors hover:bg-action-light-hover hover:text-action-text ${
													mode === option.value
														? 'bg-action-selected text-action-text'
														: 'text-body'
												}`}
											>
												{option.label}
											</button>
										))}
									</div>
								)}
							</Popover>
						</div>
						<button
							type="button"
							className={itemClasses}
							disabled={signingOut}
							onClick={() => {
								void handleSignOut();
							}}
						>
							<MenuIcon name="sign-out" />
							{signingOut ? 'Signing Out…' : 'Sign Out'}
						</button>
						{version ? (
							<>
								<div className="py-1.5">
									<div className="h-px bg-[var(--color-menu-divider)]" />
								</div>
								<p className="py-1.5 pl-3 text-left text-xs leading-[18px] text-disabled">
									Version {version}
								</p>
							</>
						) : null}
					</div>
				</>
			)}
		</Popover>
	);
};
