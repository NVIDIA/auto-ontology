// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import Link from 'next/link';
import { usePathname } from 'next/navigation';
import type { TranslationKey } from '@/i18n/en';
import { useTranslate } from '@/hooks/useTranslate';

type NavItem = { labelKey: TranslationKey; href: string };

const CONNECTIONS_NAV_ITEM: NavItem = { labelKey: 'settingsNav.connections', href: '/settings/connections' };
const ZONES_NAV_ITEM: NavItem = { labelKey: 'settingsNav.zones', href: '/settings/zones' };
const TAGS_NAV_ITEM: NavItem = { labelKey: 'settingsNav.tags', href: '/settings/tags' };
const RULES_NAV_ITEM: NavItem = { labelKey: 'settingsNav.rules', href: '/settings/rules' };
const PII_SETTINGS_NAV_ITEM: NavItem = {
	labelKey: 'settingsNav.pii',
	href: '/settings/pii',
};
const SEMANTIC_INPUT_NAV_ITEM: NavItem = {
	labelKey: 'settingsNav.semantic-input',
	href: '/settings/semantic-input',
};
const USERS_NAV_ITEM: NavItem = { labelKey: 'settingsNav.users', href: '/settings/users' };
const SSO_NAV_ITEM: NavItem = { labelKey: 'settingsNav.sso', href: '/settings/sso' };
const SEMANTIC_COMPILATION_NAV_ITEM: NavItem = {
	labelKey: 'settingsNav.semantic-compilation',
	href: '/settings/semantic-compilation',
};
const AGENT_SETTINGS_NAV_ITEM: NavItem = {
	labelKey: 'settingsNav.agent-settings',
	href: '/settings/agent-settings',
};
const IMPORT_EXPORT_NAV_ITEM: NavItem = {
	labelKey: 'settingsNav.import-export',
	href: '/settings/import-export',
};

function rowClassName(selected: boolean) {
	return `flex min-h-9 items-center rounded-lg px-3 text-sm no-underline transition-colors ${
		selected
			? 'bg-[#76b900]/15 font-medium text-heading shadow-sm ring-1 ring-[#76b900]/30 dark:text-zinc-100'
			: 'text-heading hover:bg-zinc-100/90 dark:text-zinc-200 dark:hover:bg-zinc-800/70'
	}`;
}

export type SettingsNavProps = {
	/**
	 * Connections come from the CONNECTION_STRINGS env var, so they are fixed by
	 * config and the section is dropped. Resolved by the server layout rather
	 * than fetched here: a client-side lookup rendered the link for as long as
	 * the request took, then took it away again.
	 */
	connectionsEnvManaged: boolean;
};

// The whole Settings section is admin-only (gated in app/settings/layout.tsx),
// so no per-item role checks are needed here.
export const SettingsNav = ({ connectionsEnvManaged }: SettingsNavProps) => {
	const pathname = usePathname();
	const t = useTranslate();

	const items: NavItem[] = [];
	if (!connectionsEnvManaged) items.push(CONNECTIONS_NAV_ITEM);
	items.push(
		ZONES_NAV_ITEM,
		TAGS_NAV_ITEM,
		RULES_NAV_ITEM,
		PII_SETTINGS_NAV_ITEM,
		SEMANTIC_INPUT_NAV_ITEM,
		USERS_NAV_ITEM,
		SSO_NAV_ITEM,
		SEMANTIC_COMPILATION_NAV_ITEM,
		AGENT_SETTINGS_NAV_ITEM,
		IMPORT_EXPORT_NAV_ITEM,
	);

	return (
		<nav
			className="flex min-h-0 flex-1 flex-col gap-y-1 overflow-y-auto px-3 py-2 sm:px-4"
			aria-label={t('settingsNav.sectionsAriaLabel')}
		>
			{items.map((item) => {
				const selected = pathname === item.href || pathname.startsWith(`${item.href}/`);
				return (
					<Link key={item.href} href={item.href} className={rowClassName(selected)}>
						{t(item.labelKey)}
					</Link>
				);
			})}
		</nav>
	);
};
