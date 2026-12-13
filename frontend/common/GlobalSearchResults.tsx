// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import type { CSSProperties, ReactNode } from 'react';
import Link from 'next/link';
import { CertificationBadge } from '@/common/CertificationBadge';
import {
	SEARCH_TYPE_ICON,
	SEARCH_TYPE_LABEL,
	SEARCH_TYPE_TAG_COLORS,
	searchObjectTypeFromHit,
} from '@/common/globalSearchMeta';
import { HeaderIcon } from '@/common/HeaderIcon';
import { Icon, IconName } from '@/common/icons';
import { SkeletonBlock } from '@/common/Skeleton';
import { SkeletonVariant } from '@/enums/skeleton';
import { CertificationStatus } from '@/enums/certification';
import { SearchObjectType } from '@/enums/search';
// The Tags screen's own URL, from the module that owns it rather than spelled
// again here — it is a leaf of plain constants, so importing it pulls in no
// page.
import { tagPath } from '@/app/settings/tags/tags-path';
import { catalogPathFromFocusId } from '@/lib/data/data-catalog-path';
import { searchTokens, synonymWordTokens } from '@/lib/searchTokens';
import type { GlobalSearchItem } from '@/types/search';

const parentTermName = (item: GlobalSearchItem): string | null => {
	const termCrumb =
		item.breadcrumbs.find((crumb) => crumb.type === SearchObjectType.Term) ??
		item.breadcrumbs[0];
	const name = termCrumb?.name?.trim();
	return name ? name : null;
};

const catalogFocusId = (item: GlobalSearchItem): string => {
	const ancestorIds = item.breadcrumbs
		.map((crumb) => crumb.id)
		.filter((id): id is string => typeof id === 'string' && id !== '');
	return [...ancestorIds, item.id].filter((id) => id !== '').join('|');
};

export const hrefForGlobalSearchItem = (item: GlobalSearchItem): string => {
	switch (searchObjectTypeFromHit(item)) {
		case SearchObjectType.Term:
			return `/terms?focus=${encodeURIComponent(item.id)}`;
		case SearchObjectType.Attribute:
			return item.parent_id
				? `/terms?focus=${encodeURIComponent(item.parent_id)}&colAttr=${encodeURIComponent(item.id)}`
				: '/terms';
		case SearchObjectType.SqlAttribute:
			return item.parent_id
				? `/terms?focus=${encodeURIComponent(item.parent_id)}&sqlAttr=${encodeURIComponent(item.id)}`
				: '/terms';
		case SearchObjectType.Analysis:
			return `/analysis?focus=${encodeURIComponent(item.id)}`;
		case SearchObjectType.PqlAnalysis:
			return `/analysis?mode=pql&focus=${encodeURIComponent(item.id)}`;
		case SearchObjectType.Db:
		case SearchObjectType.Schema:
		case SearchObjectType.Table:
		case SearchObjectType.View:
		case SearchObjectType.Column:
			return catalogPathFromFocusId(catalogFocusId(item));
		case SearchObjectType.Tag:
			return tagPath(item.id);
		default:
			return '/data';
	}
};

const certificationStatus = (
	certified: GlobalSearchItem['certified'],
): CertificationStatus | null => {
	if (certified === true || certified === CertificationStatus.Certified) {
		return CertificationStatus.Certified;
	}
	if (certified === CertificationStatus.Partial) return CertificationStatus.Partial;
	if (certified === CertificationStatus.Pending) return CertificationStatus.Pending;
	return null;
};

const DESCRIPTION_LEAD_LENGTH = 50;

const escapeRegExp = (value: string): string => value.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');

const tokenHighlightRegex = (tokens: string[]): RegExp => {
	const escaped = [...tokens]
		.sort((left, right) => right.length - left.length)
		.map(escapeRegExp)
		.join('|');
	return new RegExp(`(${escaped})`, 'gi');
};

const descriptionWithVisibleMatch = (description: string, query: string): string => {
	const tokens = searchTokens(query);
	if (tokens.length === 0) return description;

	const match = tokenHighlightRegex(tokens).exec(description);
	if (match == null || match.index <= DESCRIPTION_LEAD_LENGTH) return description;

	const lead = description.slice(0, DESCRIPTION_LEAD_LENGTH).trimEnd();
	return `${lead}... ${description.slice(match.index)}`;
};

const HighlightedText = ({ text, query }: { text: string; query: string }) => {
	const tokens = searchTokens(query);
	if (tokens.length === 0) return <>{text}</>;

	const needle = new Set(tokens);
	const parts = text.split(tokenHighlightRegex(tokens));

	return (
		<>
			{parts.map((part, index) =>
				needle.has(part.toLowerCase()) ? (
					<mark
						key={`${part}-${index}`}
						className="rounded-sm bg-action-selected text-inherit"
					>
						{part}
					</mark>
				) : (
					<span key={`${part}-${index}`}>{part}</span>
				),
			)}
		</>
	);
};

const HighlightedWholeWords = ({ text, query }: { text: string; query: string }) => {
	const tokens = synonymWordTokens(query);
	if (tokens.length === 0) return <>{text}</>;
	const escaped = tokens.map(escapeRegExp).join('|');
	const matcher = new RegExp(`(^|[^a-z0-9])(${escaped})(?=[^a-z0-9]|$)`, 'gi');
	const nodes: ReactNode[] = [];
	let cursor = 0;
	for (const match of text.matchAll(matcher)) {
		const prefix = match[1] ?? '';
		const word = match[2] ?? '';
		const start = match.index ?? 0;
		const wordStart = start + prefix.length;
		if (wordStart > cursor) {
			nodes.push(text.slice(cursor, wordStart));
		}
		nodes.push(
			<mark
				key={`${word}-${wordStart}`}
				className="rounded-sm bg-action-selected text-inherit"
			>
				{word}
			</mark>,
		);
		cursor = wordStart + word.length;
	}
	if (cursor < text.length) nodes.push(text.slice(cursor));
	return <>{nodes}</>;
};

type GlobalSearchResultsProps = {
	items: GlobalSearchItem[];
	query: string;
	/**
	 * Whether the search that produced these hits matched descriptions.
	 *
	 * A highlight is a claim about why a row is here, so with the filter off
	 * the description is shown plain however much of the query it happens to
	 * contain: the hit came from the name, and marking the prose green would
	 * name a cause the search did not use.
	 *
	 * Required rather than defaulted to `true`, because the wrong answer is
	 * invisible — the page renders, it just lies about itself.
	 */
	descriptionSearched: boolean;
	onNavigate: () => void;
};

const RESULT_SKELETON_TITLE_WIDTHS = [
	'w-2/5',
	'w-1/3',
	'w-1/2',
	'w-2/5',
	'w-1/4',
	'w-3/5',
] as const;

// The cards' shared shell, as the Discovery design draws "GSV2 - Card UI": a
// surface card with the soft AO shadow, and on hover the action colour as a 1px
// border. The border is a ring so the card does not shift by a pixel.
const CARD_BASE =
	'min-w-0 overflow-hidden rounded-lg bg-surface-default shadow-[0_0_6px_rgb(80_80_80/0.1)] ring-1 ring-transparent transition-shadow';
// Where a card's content sits beneath its title row: past the type icon (24px)
// and the gap after it (4px), inside the row's own 4px of padding.
const CARD_INDENT = 'pl-8';

export const GlobalSearchResultsSkeleton = () => (
	<ul className="flex flex-col gap-3 p-5" aria-hidden>
		{RESULT_SKELETON_TITLE_WIDTHS.map((titleWidth, index) => (
			<li key={index}>
				<div className={`flex flex-col ${CARD_BASE}`}>
					<div className="flex flex-col gap-2 p-3">
						<SkeletonBlock
							variant={SkeletonVariant.RECTANGLE}
							className="h-6 w-16 rounded-lg"
						/>
						<div className="flex min-w-0 items-center gap-1 px-1">
							<SkeletonBlock
								variant={SkeletonVariant.CIRCLE}
								className="h-6 w-6 shrink-0"
							/>
							<SkeletonBlock className={`h-4 ${titleWidth}`} />
						</div>
						<SkeletonBlock
							className={`${CARD_INDENT} h-3 ${index % 2 === 0 ? 'w-3/4' : 'w-2/3'}`}
						/>
					</div>
				</div>
			</li>
		))}
	</ul>
);

/**
 * The AO "System Tags - Textual" tag that names a hit's kind, as `#Term`.
 *
 * Its colours are set as variables on the tag, light and dark, since they are
 * not static class names.
 */
const TypeTag = ({ kind, label }: { kind: SearchObjectType; label: string }) => {
	const colors = SEARCH_TYPE_TAG_COLORS[kind];
	const vars = {
		'--tag-fill': colors.fill,
		'--tag-text': colors.text,
		'--tag-fill-dark': colors.fillDark,
		'--tag-text-dark': colors.textDark,
	} as CSSProperties;
	return (
		<span
			className="inline-flex h-6 w-fit max-w-full items-center rounded-lg bg-[var(--tag-fill)] px-2 text-sm font-semibold text-[var(--tag-text)] dark:bg-[var(--tag-fill-dark)] dark:text-[var(--tag-text-dark)]"
			style={vars}
		>
			<span className="truncate">#{label}</span>
		</span>
	);
};

/**
 * Where a catalog object lives, as the design's breadcrumb row: each ancestor
 * with its own icon, separated by the AO double arrow. Drawn as plain text
 * rather than as links, because the whole card is already one.
 */
const CardBreadcrumbs = ({ crumbs }: { crumbs: GlobalSearchItem['breadcrumbs'] }) => (
	<div
		className="flex min-w-0 items-center gap-0.5 border-t border-divider px-3 py-1.5"
		aria-label="Location"
	>
		{crumbs.map((crumb, index) => {
			const icon = SEARCH_TYPE_ICON[crumb.type as SearchObjectType];
			return (
				<span key={`${crumb.type}:${crumb.id ?? crumb.name}:${index}`} className="contents">
					{index > 0 && <HeaderIcon name="arrows" />}
					<span className="flex min-w-0 max-w-64 items-center gap-1 py-1 pr-2 pl-1 text-sm text-body">
						{icon != null && (
							<Icon name={icon} className="h-6 w-6 shrink-0 text-secondary" />
						)}
						<span className="truncate">{crumb.name}</span>
					</span>
				</span>
			);
		})}
	</div>
);

export const GlobalSearchResults = ({
	items,
	query,
	descriptionSearched,
	onNavigate,
}: GlobalSearchResultsProps) => (
	<ul className="flex flex-col gap-3 p-5">
		{items.map((item) => {
			const status = certificationStatus(item.certified);
			const kind = searchObjectTypeFromHit(item);
			const isAttributeCard =
				kind === SearchObjectType.Attribute || kind === SearchObjectType.SqlAttribute;
			const termName = isAttributeCard ? parentTermName(item) : null;
			const crumbs = isAttributeCard ? [] : item.breadcrumbs;
			const href = hrefForGlobalSearchItem(item);
			const typeIcon = SEARCH_TYPE_ICON[kind] ?? IconName.Table;
			const typeLabel = SEARCH_TYPE_LABEL[kind] ?? kind;
			const hasDetail =
				(item.synonyms != null && item.synonyms.length > 0) ||
				Boolean(item.description) ||
				termName != null;

			return (
				<li key={`${item.type}:${item.id}`}>
					<Link
						href={href}
						onClick={onNavigate}
						className={`flex cursor-pointer flex-col select-none focus-visible:outline-none [&_*]:cursor-pointer hover:ring-action focus-visible:ring-action ${CARD_BASE}`}
					>
						<div className="flex min-w-0 flex-col gap-2 p-3">
							<TypeTag kind={kind} label={typeLabel} />
							<div className="flex min-w-0 items-center gap-1 px-1">
								<Icon name={typeIcon} className="h-6 w-6 shrink-0 text-secondary" />
								<span className="min-w-0 truncate text-sm text-body">
									<HighlightedText text={item.name ?? item.id} query={query} />
								</span>
								{/* The whole card is one link, and the badge's name folds
								    into it, so the badge does not take focus of its own. */}
								{status != null && (
									<CertificationBadge
										status={status}
										iconOnly
										focusable={false}
									/>
								)}
							</div>
							{hasDetail && (
								<div className={`flex min-w-0 flex-col gap-1 ${CARD_INDENT}`}>
									{item.synonyms && item.synonyms.length > 0 ? (
										<p className="min-w-0 truncate text-xs text-secondary">
											<span className="text-secondary">Synonyms: </span>
											{item.synonyms.map((synonym, index) => (
												<span key={`${item.id}-${synonym}`}>
													{index > 0 ? ', ' : null}
													<HighlightedWholeWords
														text={synonym}
														query={query}
													/>
												</span>
											))}
										</p>
									) : null}
									{item.description ? (
										<p className="line-clamp-2 min-w-0 overflow-hidden text-xs text-secondary">
											{descriptionSearched ? (
												<HighlightedText
													text={descriptionWithVisibleMatch(
														item.description,
														query,
													)}
													query={query}
												/>
											) : (
												// Shown from its start, not wound forward to a
												// match: the eliding only earns its "..." by
												// revealing why the row is here, and here it
												// would skip the opening line to land on a word
												// nothing was looking for.
												item.description
											)}
										</p>
									) : null}
									{termName != null ? (
										<p className="flex min-w-0 items-center gap-1 text-xs text-secondary">
											<Icon
												name={SEARCH_TYPE_ICON[SearchObjectType.Term]}
												className="h-6 w-6 shrink-0 text-secondary"
											/>
											<span className="shrink-0 text-secondary">Term: </span>
											<span className="min-w-0 truncate">{termName}</span>
										</p>
									) : null}
								</div>
							)}
						</div>
						{crumbs.length > 0 && <CardBreadcrumbs crumbs={crumbs} />}
					</Link>
				</li>
			);
		})}
	</ul>
);
