// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import { Fragment, type ReactNode } from 'react';
import Link from 'next/link';
import { tagPath } from '@/app/settings/tags/tags-path';
import { Button } from '@/common/Button';
import { CertificationBadge } from '@/common/CertificationBadge';
import { hrefForGlobalSearchItem } from '@/common/GlobalSearchResults';
import { SEARCH_TYPE_ICON, searchObjectTypeFromHit } from '@/common/globalSearchMeta';
import { Icon, IconName } from '@/common/icons';
import { ButtonTheme, Size } from '@/enums/button';
import { CertificationStatus } from '@/enums/certification';
import { SearchObjectType } from '@/enums/search';
import type { GlobalSearchItem } from '@/types/search';
import {
	AnalysisBody,
	AttributeBody,
	ColumnBody,
	DatabaseBody,
	SchemaBody,
	SqlAttributeBody,
	TableBody,
	TagBody,
	TermBody,
} from './QuickViewBodies';

const certificationOf = (certified: GlobalSearchItem['certified']): CertificationStatus | null => {
	if (certified === true || certified === CertificationStatus.Certified) {
		return CertificationStatus.Certified;
	}
	if (certified === CertificationStatus.Partial) return CertificationStatus.Partial;
	if (certified === CertificationStatus.Pending) return CertificationStatus.Pending;
	return null;
};

/** The design's outlined action button in the header, hovering like the app's outline buttons: filled. */
const HEADER_LINK =
	'inline-flex items-center gap-1 rounded-lg border border-action py-px pr-2 pl-1 text-sm text-action-text transition-colors hover:border-transparent hover:bg-action-button-hover hover:text-on-button';

type HeaderLink = { label: string; icon: IconName; href: string };

/** Where the Exploration graph opens on an object, for the kinds it draws. */
const explorationHref = (item: GlobalSearchItem): string | null => {
	const id = encodeURIComponent(item.id);
	switch (searchObjectTypeFromHit(item)) {
		case SearchObjectType.Term:
			return `/exploration?semanticId=${id}`;
		case SearchObjectType.Db:
		case SearchObjectType.Schema:
		case SearchObjectType.Table:
		case SearchObjectType.View:
		case SearchObjectType.Column:
			return `/exploration?view=data&dataId=${id}`;
		default:
			return null;
	}
};

/**
 * The header's buttons, as the design lists them per kind: "Single Page" for what
 * has a page of its own, "Data" for catalog objects, "Tag" for a tag, plus
 * "Exploration" where the graph draws the object.
 */
const headerLinks = (item: GlobalSearchItem, kind: SearchObjectType): HeaderLink[] => {
	const page = hrefForGlobalSearchItem(item);
	const exploration = explorationHref(item);
	// The page's own kind of object, drawn as the result cards draw it.
	const kindIcon = SEARCH_TYPE_ICON[kind] ?? IconName.Description;
	const main: HeaderLink =
		kind === SearchObjectType.Tag
			? { label: 'Tag', icon: kindIcon, href: tagPath(item.id) }
			: [
						SearchObjectType.Db,
						SearchObjectType.Schema,
						SearchObjectType.Table,
						SearchObjectType.View,
						SearchObjectType.Column,
				  ].includes(kind)
				? { label: 'Data', icon: kindIcon, href: page }
				: kind === SearchObjectType.Analysis || kind === SearchObjectType.PqlAnalysis
					? { label: 'Analyses Page', icon: kindIcon, href: page }
					: { label: 'Single Page', icon: kindIcon, href: page };
	return [
		main,
		...(exploration != null
			? [{ label: 'Exploration', icon: IconName.Exploration, href: exploration }]
			: []),
	];
};

/** The body of the panel for one kind of result. */
const QuickViewBody = ({ item, kind }: { item: GlobalSearchItem; kind: SearchObjectType }) => {
	switch (kind) {
		case SearchObjectType.Term:
			return <TermBody item={item} />;
		case SearchObjectType.Attribute:
			return <AttributeBody item={item} />;
		case SearchObjectType.SqlAttribute:
			return <SqlAttributeBody item={item} />;
		case SearchObjectType.Analysis:
		case SearchObjectType.PqlAnalysis:
			return <AnalysisBody item={item} />;
		case SearchObjectType.Table:
		case SearchObjectType.View:
			return <TableBody item={item} />;
		case SearchObjectType.Column:
			return <ColumnBody item={item} />;
		case SearchObjectType.Tag:
			return <TagBody item={item} />;
		case SearchObjectType.Db:
			return <DatabaseBody item={item} />;
		case SearchObjectType.Schema:
			return <SchemaBody item={item} />;
		default:
			return null;
	}
};

type QuickViewProps = {
	item: GlobalSearchItem;
	onClose: () => void;
	/** Called when a link inside the panel leaves Discovery, as a result card's link does. */
	onNavigate: () => void;
};

/**
 * Quick View: the panel a Discovery result opens beside the list, so an object
 * can be read without leaving the search. Its header and cards follow the
 * design's panel for each kind, and show the data that kind has: the search hit
 * supplies the name, the description and where the object lives, and each kind's
 * body reads the rest from the same places its own page does.
 */
export const QuickView = ({ item, onClose, onNavigate }: QuickViewProps): ReactNode => {
	const kind = searchObjectTypeFromHit(item);
	const status = certificationOf(item.certified);
	const links = headerLinks(item, kind);

	return (
		<aside
			aria-label={`Quick View: ${item.name ?? item.id}`}
			className="flex h-full min-h-0 flex-col bg-surface-system"
		>
			<header className="flex shrink-0 flex-col gap-2 border-b border-divider bg-surface-default p-5">
				<div className="flex items-center justify-between gap-2 px-1">
					<div className="flex min-w-0 items-center gap-0.5">
						<Icon
							name={SEARCH_TYPE_ICON[kind] ?? IconName.Table}
							className="h-6 w-6 shrink-0 text-secondary"
						/>
						<h2 className="min-w-0 truncate text-base font-semibold text-body">
							{item.name ?? item.id}
						</h2>
						{status != null && (
							<CertificationBadge status={status} iconOnly focusable={false} />
						)}
					</div>
					<Button
						onClick={onClose}
						theme={ButtonTheme.Icon}
						size={Size.SMALL}
						iconOnly
						aria-label="Close Quick View"
					>
						<Icon name={IconName.CloseX} className="h-6 w-6" aria-hidden />
					</Button>
				</div>
				{item.breadcrumbs.length > 0 && (
					<nav
						aria-label="Location"
						className="flex min-w-0 flex-wrap items-center gap-x-1 px-1 text-sm text-secondary"
					>
						{item.breadcrumbs.map((crumb, index) => (
							<Fragment key={`${crumb.type}:${crumb.id ?? crumb.name}`}>
								{index > 0 && (
									<Icon
										name={IconName.ChevronRight}
										className="h-6 w-6 shrink-0"
										aria-hidden
									/>
								)}
								<span className="min-w-0 truncate">{crumb.name}</span>
							</Fragment>
						))}
					</nav>
				)}
				<div className="flex flex-wrap items-center gap-2 px-1">
					{links.map((link) => (
						<Link
							key={link.label}
							href={link.href}
							onClick={onNavigate}
							target="_blank"
							rel="noopener noreferrer"
							className={HEADER_LINK}
						>
							<Icon name={link.icon} className="h-6 w-6 shrink-0" />
							{link.label}
						</Link>
					))}
				</div>
			</header>
			<div className="flex min-h-0 flex-1 flex-col gap-5 overflow-y-auto p-5">
				<QuickViewBody item={item} kind={kind} />
			</div>
		</aside>
	);
};
