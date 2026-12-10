// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import {
	createContext,
	useCallback,
	useContext,
	useEffect,
	useMemo,
	useState,
	type ReactNode,
} from 'react';
import { usePathname } from 'next/navigation';
import type { BreadcrumbItem, CrumbIconName } from '@/common/Breadcrumbs';

const SECTION_LABELS: Record<string, string> = {
	'/chat': 'Chat',
	'/discovery': 'Discovery',
	'/terms': 'Glossary',
	'/analysis': 'Analyses',
	'/exploration': 'Exploration',
	'/data': 'Data',
	'/analytics': 'Analytics',
	'/settings': 'Settings',
	'/account/profile': 'My Profile',
	'/account/api-tokens': 'API Tokens',
};

// Each page's icon, from the design library, on its crumb.
const SECTION_ICONS: Record<string, CrumbIconName> = {
	'/chat': 'chat',
	'/discovery': 'discovery',
	'/terms': 'glossary',
	'/analysis': 'analytics',
	'/exploration': 'exploration',
	'/data': 'data',
	'/analytics': 'analytics',
	'/settings': 'settings',
	'/account/profile': 'user',
	'/account/api-tokens': 'key',
};

const SETTINGS_SECTION_LABELS: Record<string, string> = {
	connections: 'Connections',
	zones: 'Zones',
	groups: 'Groups',
	tags: 'Tags',
	rules: 'Rules',
	'semantic-input': 'Semantic Input',
	users: 'Users',
	sso: 'Single Sign-On',
	'import-export': 'Import / Export',
	management: 'Configurations',
	themes: 'Themes',
};

// Each settings page's icon, the same ones its side panel row wears.
const SETTINGS_SECTION_ICONS: Record<string, CrumbIconName> = {
	connections: 'connection',
	zones: 'zone',
	groups: 'groups',
	tags: 'tag',
	rules: 'rules',
	'semantic-input': 'semantic-input',
	users: 'users',
	sso: 'sso',
	'import-export': 'import-export',
	management: 'settings',
	themes: 'theme',
};

const EMPTY_TRAIL: BreadcrumbItem[] = [];

const sectionForPath = (path: string): BreadcrumbItem | null => {
	const href = Object.keys(SECTION_LABELS).find(
		(prefix) => path === prefix || path.startsWith(`${prefix}/`),
	);
	const label = href == null ? undefined : SECTION_LABELS[href];
	return href != null && label != null ? { label, href, icon: SECTION_ICONS[href] } : null;
};

const crumbsForPath = (path: string): BreadcrumbItem[] => {
	const section = sectionForPath(path);
	if (section == null) return EMPTY_TRAIL;
	if (section.href !== '/settings') return [section];

	const slug = path.split('/')[2];
	const label = slug == null ? undefined : SETTINGS_SECTION_LABELS[slug];
	return label == null
		? [section]
		: [section, { label, href: `/settings/${slug}`, icon: SETTINGS_SECTION_ICONS[slug ?? ''] }];
};

const trailKey = (items: BreadcrumbItem[]): string =>
	items.map((item) => `${item.label}\u0000${item.href ?? ''}`).join('\u0001');

type BreadcrumbContextValue = {
	items: BreadcrumbItem[];
	setTrail: (items: BreadcrumbItem[]) => void;
	rightSlot: ReactNode;
	setRightSlot: (node: ReactNode) => void;
};

const BreadcrumbContext = createContext<BreadcrumbContextValue>({
	items: EMPTY_TRAIL,
	setTrail: () => {},
	rightSlot: null,
	setRightSlot: () => {},
});

export const BreadcrumbProvider = ({ children }: { children: ReactNode }) => {
	const pathname = usePathname();
	const [prevPath, setPrevPath] = useState<string | null>(null);
	const [routeCrumbs, setRouteCrumbs] = useState<BreadcrumbItem[]>(EMPTY_TRAIL);
	const [trail, setTrailRaw] = useState<BreadcrumbItem[]>(EMPTY_TRAIL);
	const [rightSlot, setRightSlotRaw] = useState<ReactNode>(null);

	const setRightSlot = useCallback((node: ReactNode) => setRightSlotRaw(node), []);

	const setTrail = useCallback((next: BreadcrumbItem[]) => {
		setTrailRaw((prev) => (trailKey(prev) === trailKey(next) ? prev : next));
	}, []);

	// The trail names the page you are on, and whatever you have zoomed into on
	// it (a database, a term). Where you came from is not part of it.
	if (pathname !== prevPath) {
		setRouteCrumbs(crumbsForPath(pathname));
		setTrailRaw(EMPTY_TRAIL);
		setPrevPath(pathname);
	}

	const items = useMemo(
		() => (trail.length === 0 ? routeCrumbs : [...routeCrumbs, ...trail]),
		[routeCrumbs, trail],
	);

	const value = useMemo(
		() => ({ items, setTrail, rightSlot, setRightSlot }),
		[items, setTrail, rightSlot, setRightSlot],
	);

	return <BreadcrumbContext.Provider value={value}>{children}</BreadcrumbContext.Provider>;
};

export const useBreadcrumbs = () => useContext(BreadcrumbContext);

export const useBreadcrumbTrail = (items: BreadcrumbItem[]) => {
	const { setTrail } = useBreadcrumbs();

	useEffect(() => {
		setTrail(items);
	});

	useEffect(() => () => setTrail(EMPTY_TRAIL), [setTrail]);
};
