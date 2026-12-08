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
import type { BreadcrumbItem } from '@/common/Breadcrumbs';
import type { TranslationKey } from '@/i18n/en';
import type { Translate } from '@/i18n/translate';
import { useTranslateWithLocale } from '@/hooks/useTranslate';

/**
 * The route each section lives at, and the catalogue entry naming it.
 *
 * Keys rather than names, so a crumb follows the language switcher: the trail
 * is drawn from the URL on every navigation, which happens in a client render
 * and can therefore read the catalogue rather than a module-level constant.
 */
const SECTION_LABELS: Record<string, TranslationKey> = {
	'/chat': 'sections.chat',
	'/discovery': 'sections.discovery',
	'/terms': 'sections.terms',
	'/analysis': 'sections.analysis',
	'/exploration': 'sections.exploration',
	'/data': 'sections.data',
	'/analytics': 'sections.analytics',
	'/settings': 'sections.settings',
};

const SETTINGS_SECTION_LABELS: Record<string, TranslationKey> = {
	connections: 'settingsSections.connections',
	zones: 'settingsSections.zones',
	tags: 'settingsSections.tags',
	rules: 'settingsSections.rules',
	'semantic-input': 'settingsSections.semantic-input',
	'semantic-compilation': 'settingsSections.semantic-compilation',
	pii: 'settingsSections.pii',
	'agent-settings': 'settingsSections.agent-settings',
	users: 'settingsSections.users',
	sso: 'settingsSections.sso',
	'import-export': 'settingsSections.import-export',
};

const EMPTY_TRAIL: BreadcrumbItem[] = [];

const sectionForPath = (path: string, t: Translate): BreadcrumbItem | null => {
	const href = Object.keys(SECTION_LABELS).find(
		(prefix) => path === prefix || path.startsWith(`${prefix}/`),
	);
	if (href == null) return null;
	return { label: t(SECTION_LABELS[href]), href };
};

const crumbsForPath = (path: string, t: Translate): BreadcrumbItem[] => {
	const section = sectionForPath(path, t);
	if (section == null) return EMPTY_TRAIL;
	if (section.href !== '/settings') return [section];

	const slug = path.split('/')[2];
	const labelKey =
		slug != null && Object.hasOwn(SETTINGS_SECTION_LABELS, slug)
			? SETTINGS_SECTION_LABELS[slug]
			: undefined;
	const label = labelKey == null ? undefined : t(labelKey);
	return label == null ? [section] : [section, { label, href: `/settings/${slug}` }];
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
	const { locale, t } = useTranslateWithLocale();
	const [prevPath, setPrevPath] = useState<string | null>(null);
	const [prevLocale, setPrevLocale] = useState<string>(locale);
	const [routeCrumbs, setRouteCrumbs] = useState<BreadcrumbItem[]>(EMPTY_TRAIL);
	const [trail, setTrailRaw] = useState<BreadcrumbItem[]>(EMPTY_TRAIL);
	const [rightSlot, setRightSlotRaw] = useState<ReactNode>(null);

	const setRightSlot = useCallback((node: ReactNode) => setRightSlotRaw(node), []);

	const setTrail = useCallback((next: BreadcrumbItem[]) => {
		setTrailRaw((prev) => (trailKey(prev) === trailKey(next) ? prev : next));
	}, []);

	if (pathname !== prevPath || locale !== prevLocale) {
		const current = crumbsForPath(pathname, t);
		const parent = prevPath == null ? null : sectionForPath(prevPath, t);
		const first = current[0];
		setRouteCrumbs(
			first != null && parent != null && parent.href !== first.href
				? [parent, ...current]
				: current,
		);

		// Only clear the caller-supplied trail when the route changed, not when
		// only the locale did: the caller's trail is rebuilt by their own effect
		// on locale change, and clearing it here would race that rebuild.
		if (pathname !== prevPath) {
			setTrailRaw(EMPTY_TRAIL);
		}
		setPrevPath(pathname);
		setPrevLocale(locale);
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
