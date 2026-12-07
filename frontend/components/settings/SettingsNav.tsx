// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import Link from 'next/link';
import { usePathname } from 'next/navigation';
import { Icon, IconName } from '@/common/icons';
import { ZONES_UI_ENABLED } from '@/lib/zonesUi';

type NavItem = { label: string; href: string; icon: IconName };
type NavSection = { title: string; items: NavItem[] };

const CONNECTIONS_NAV_ITEM: NavItem = {
	label: 'Connections',
	href: '/settings/connections',
	icon: IconName.Connection,
};
const ZONES_NAV_ITEM: NavItem = { label: 'Zones', href: '/settings/zones', icon: IconName.Zone };
const TAGS_NAV_ITEM: NavItem = { label: 'Tags', href: '/settings/tags', icon: IconName.Tag };
const RULES_NAV_ITEM: NavItem = {
	label: 'Rules',
	href: '/settings/rules',
	icon: IconName.Lightning,
};
const SEMANTIC_INPUT_NAV_ITEM: NavItem = {
	label: 'Semantic Input',
	href: '/settings/semantic-input',
	icon: IconName.SemanticFabric,
};
// The route keeps its original `/settings/management` path; only the label changed.
const CONFIGURATION_NAV_ITEM: NavItem = {
	label: 'Configuration',
	href: '/settings/management',
	icon: IconName.Settings,
};
const THEMES_NAV_ITEM: NavItem = {
	label: 'Themes',
	href: '/settings/themes',
	icon: IconName.Theme,
};
const PROFILE_NAV_ITEM: NavItem = {
	label: 'My Profile',
	href: '/settings/profile',
	icon: IconName.UserRole,
};
const USERS_NAV_ITEM: NavItem = {
	label: 'Users',
	href: '/settings/users',
	icon: IconName.UserManagement,
};
const GROUPS_NAV_ITEM: NavItem = {
	label: 'Groups',
	href: '/settings/groups',
	icon: IconName.Users,
};
const SSO_NAV_ITEM: NavItem = {
	label: 'Single Sign-On',
	href: '/settings/sso',
	icon: IconName.Access,
};
const IMPORT_EXPORT_NAV_ITEM: NavItem = {
	label: 'Import / Export',
	href: '/settings/import-export',
	icon: IconName.Upload,
};
const FILE_MANAGEMENT_NAV_ITEM: NavItem = {
	label: 'File Management',
	href: '/settings/file-management',
	icon: IconName.File,
};

const rowClassName = (selected: boolean) =>
	`flex items-center gap-1 rounded-lg py-1.5 pl-1 pr-2 text-sm no-underline transition-colors ${
		selected
			? 'bg-action-selected text-action-text'
			: 'text-body hover:bg-action-light-hover hover:text-action-text'
	}`;

export type SettingsNavProps = {
	/**
	 * Connections come from the CONNECTION_STRINGS env var, so they are fixed by
	 * config and the section is dropped. Resolved by the server layout rather
	 * than fetched here: a client-side lookup rendered the link for as long as
	 * the request took, then took it away again.
	 */
	connectionsEnvManaged: boolean;
	/** Icon-only rail with a divider between sections, for the collapsed panel. */
	collapsed?: boolean;
};

// The whole Settings section is admin-only (gated in app/settings/layout.tsx),
// so no per-item role checks are needed here.
export const SettingsNav = ({ connectionsEnvManaged, collapsed = false }: SettingsNavProps) => {
	const pathname = usePathname();

	const sections: NavSection[] = [
		{
			title: 'Settings',
			items: [...(ZONES_UI_ENABLED ? [ZONES_NAV_ITEM] : []), TAGS_NAV_ITEM, RULES_NAV_ITEM],
		},
		{
			title: 'System Configurations',
			items: [
				...(connectionsEnvManaged ? [] : [CONNECTIONS_NAV_ITEM]),
				SEMANTIC_INPUT_NAV_ITEM,
				CONFIGURATION_NAV_ITEM,
				THEMES_NAV_ITEM,
			],
		},
		{
			title: 'Management',
			items: [
				PROFILE_NAV_ITEM,
				USERS_NAV_ITEM,
				GROUPS_NAV_ITEM,
				SSO_NAV_ITEM,
				IMPORT_EXPORT_NAV_ITEM,
				FILE_MANAGEMENT_NAV_ITEM,
			],
		},
	];

	const isSelected = (item: NavItem) =>
		pathname === item.href || pathname.startsWith(`${item.href}/`);

	if (collapsed) {
		return (
			<nav
				className="flex flex-col items-center gap-3 px-1 pt-4"
				aria-label="Settings sections"
			>
				{sections.map((section, index) => (
					<div key={section.title} className="flex w-full flex-col items-center gap-3">
						{index > 0 && (
							<div className="h-px w-full bg-[var(--color-menu-divider)]" />
						)}
						{section.items.map((item) => (
							<Link
								key={item.href}
								href={item.href}
								aria-label={item.label}
								title={item.label}
								aria-current={isSelected(item) ? 'page' : undefined}
								className={`flex h-6 w-6 items-center justify-center rounded ${
									isSelected(item)
										? 'bg-action-selected text-action-text'
										: 'text-body hover:bg-action-light-hover hover:text-action-text'
								}`}
							>
								<Icon name={item.icon} className="h-6 w-6" aria-hidden />
							</Link>
						))}
					</div>
				))}
			</nav>
		);
	}

	return (
		<nav
			className="flex min-h-0 flex-1 flex-col gap-y-1 overflow-y-auto p-4"
			aria-label="Settings sections"
		>
			{sections.map((section) => (
				<div key={section.title} className="flex flex-col gap-y-1">
					<p className="py-1.5 text-xs text-secondary">{section.title}</p>
					{section.items.map((item) => (
						<Link
							key={item.href}
							href={item.href}
							aria-current={isSelected(item) ? 'page' : undefined}
							className={rowClassName(isSelected(item))}
						>
							<Icon name={item.icon} className="h-6 w-6 shrink-0" aria-hidden />
							<span className="whitespace-nowrap">{item.label}</span>
						</Link>
					))}
				</div>
			))}
		</nav>
	);
};
