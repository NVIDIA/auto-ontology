// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import { useState } from 'react';
import { useRouter } from 'next/navigation';
import { signOut, useSession } from '@/auth/auth-client';
import { userCan } from '@/auth/permissions';
import { SelectButton } from '@/common/Button';
import { PopoverMenu } from '@/common/PopoverMenu';
import { Text } from '@/common/Text';
import { SelectButtonTheme } from '@/enums/button';
import { Role } from '@/enums/auth';
import type { TranslationKey } from '@/i18n/en';
import { useTranslate } from '@/hooks/useTranslate';
import { TextVariant } from '@/enums/text';

/**
 * The catalogue entry naming a role.
 *
 * Keyed by the roles the catalogue names, so a role outside this map has no
 * entry to look up and `titleCase` below is what labels it.
 */
const ROLE_LABEL_KEY: Partial<Record<Role, TranslationKey>> = {
	[Role.Admin]: 'roles.admin',
	[Role.Viewer]: 'roles.viewer',
};

/**
 * Title-cases a role the catalogue does not name.
 *
 * Kept as the fallback rather than dropped: a deployment can hold a role this
 * build has never heard of, and an empty line under the name would be less
 * use than an untranslated one.
 */
const titleCase = (role: string): string =>
	role.charAt(0).toUpperCase() + role.slice(1).toLowerCase();

export const UserMenu = ({ version }: { version?: string }) => {
	const { data } = useSession();
	const router = useRouter();
	const t = useTranslate();
	const [signingOut, setSigningOut] = useState(false);

	if (!data) return null;

	const { user } = data;
	const initial = (user.name || user.email || '?').charAt(0).toUpperCase();
	const fullName = user.name || user.email;
	const roleLabelKey = user.role == null ? null : (ROLE_LABEL_KEY[user.role as Role] ?? null);
	const roleLabel =
		user.role == null ? null : roleLabelKey == null ? titleCase(user.role) : t(roleLabelKey);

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
		<PopoverMenu
			header={
				// The fixed width is what gives a long email something to be
				// clipped against, since the menu is otherwise as wide as its
				// widest item.
				<div className="w-56 px-3 py-1 text-xs text-secondary dark:text-zinc-500">
					{version ? (
						<p>
							{t('chrome.version')} {version}
						</p>
					) : null}
					<Text text={fullName} variant={TextVariant.Strong} />
					{roleLabel ? <p className="text-[10px]">{roleLabel}</p> : null}
				</div>
			}
			items={[
				...(canManageTokens
					? [
							{
								label: t('chrome.apiTokens'),
								onClick: () => router.push('/account/api-tokens'),
							},
						]
					: []),
				{
					label: signingOut ? t('chrome.signingOut') : t('chrome.signOut'),
					onClick: () => {
						void handleSignOut();
					},
					disabled: signingOut,
				},
			]}
			trigger={({ open, toggle }) => (
				<SelectButton
					theme={SelectButtonTheme.Avatar}
					onClick={toggle}
					aria-haspopup="menu"
					aria-expanded={open}
					aria-label={t('chrome.userMenuAriaLabel')}
				>
					{initial}
				</SelectButton>
			)}
		/>
	);
};
