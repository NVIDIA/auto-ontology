// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import type { CSSProperties, MouseEvent, ReactNode } from 'react';
import Link from 'next/link';
import { useRouter } from 'next/navigation';
import { useQuery } from '@tanstack/react-query';
import { CertificationBadge } from '@/common/CertificationBadge';
import {
	SEARCH_TYPE_ICON,
	SEARCH_TYPE_LABEL,
	SEARCH_TYPE_TAG_COLORS,
	searchObjectTypeFromHit,
} from '@/common/globalSearchMeta';
import { HeaderIcon } from '@/common/HeaderIcon';
import { Hint } from '@/common/Hint';
import { OwnerAvatar } from '@/common/OwnerLabel';
import { Tag } from '@/common/Tag';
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
import { findOwner } from '@/lib/owners';
import { ownerQueries } from '@/lib/queries/owners';
import { searchTokens, synonymWordTokens } from '@/lib/searchTokens';
import { timeAgo } from '@/lib/relativeTime';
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

export const certificationStatus = (
	certified: GlobalSearchItem['certified'],
): CertificationStatus | null => {
	if (certified === true || certified === CertificationStatus.Certified) {
		return CertificationStatus.Certified;
	}
	if (certified === CertificationStatus.Partial) return CertificationStatus.Partial;
	// Not certified reads as pending approval. Null is a kind that carries no
	// certification at all (a Column, a Table, a Schema), which shows nothing.
	if (certified === false || certified === CertificationStatus.Pending) {
		return CertificationStatus.Pending;
	}
	return null;
};

const escapeRegExp = (value: string): string => value.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');

const tokenHighlightRegex = (tokens: string[]): RegExp => {
	const escaped = [...tokens]
		.sort((left, right) => right.length - left.length)
		.map(escapeRegExp)
		.join('|');
	return new RegExp(`(${escaped})`, 'gi');
};

const SNIPPET_LEAD = 20;
const SNIPPET_TAIL = 40;

/**
 * The part of a description around its first match, as a one-line excerpt for the card's
 * title row: "... the matching words ...". Null when no query word is in the description.
 */
const descriptionSnippet = (description: string, query: string): string | null => {
	const tokens = searchTokens(query);
	if (tokens.length === 0) return null;
	const match = tokenHighlightRegex(tokens).exec(description);
	if (match == null) return null;

	const wordStart = (index: number): number => {
		const space = description.lastIndexOf(' ', index);
		return space < 0 ? 0 : space + 1;
	};
	const wordEnd = (index: number): number => {
		const space = description.indexOf(' ', index);
		return space < 0 ? description.length : space;
	};
	const start = wordStart(Math.max(0, match.index - SNIPPET_LEAD));
	const end = wordEnd(Math.min(description.length, match.index + match[0].length + SNIPPET_TAIL));
	const excerpt = description.slice(start, end).trim();
	return `... ${excerpt}${end < description.length ? ' ...' : ''}`;
};

// The typed words are marked the way the Exploration search marks them: a light fill behind the text.
const MATCH_MARK = 'rounded-sm bg-action-selected text-inherit';

const HighlightedText = ({ text, query }: { text: string; query: string }) => {
	const tokens = searchTokens(query);
	if (tokens.length === 0) return <>{text}</>;

	const needle = new Set(tokens);
	const parts = text.split(tokenHighlightRegex(tokens));

	return (
		<>
			{parts.map((part, index) =>
				needle.has(part.toLowerCase()) ? (
					<mark key={`${part}-${index}`} className={MATCH_MARK}>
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
			<mark key={`${word}-${wordStart}`} className={MATCH_MARK}>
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
	/** The list's padding, `p-5` by default. */
	className?: string;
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
	/** Opens each result in a new tab, for a page of results the reader keeps open. */
	openInNewTab?: boolean;
	/** Opens a hit's Quick View instead of its page, when given. */
	onSelect?: (item: GlobalSearchItem) => void;
	/** Puts a go-to button beside each card's type tag, for a list whose cards do something else on click. */
	showGoTo?: boolean;
	/** The hit whose Quick View is open, marked on its card. */
	selectedKey?: string | null;
};

const RESULT_SKELETON_TITLE_WIDTHS = [
	'w-2/5',
	'w-1/3',
	'w-1/2',
	'w-2/5',
	'w-1/4',
	'w-3/5',
] as const;

// The cards' shared shell, as the Discovery design draws "GSV2 - Card UI": a surface card
// with a 1px divider border and no shadow at rest; hovering a card adds the menu shadow. The
// border is a ring so the card does not shift by a pixel.
const CARD_BASE =
	'min-w-0 overflow-hidden rounded-lg bg-surface-default ring-1 ring-inset ring-divider shadow-backdrop transition-shadow';
// Where a card's content sits beneath its title row: past the type icon (24px)
// and the gap after it (4px), inside the row's own 4px of padding.
const CARD_INDENT = 'pl-8';

/**
 * A result card, block for block: the type tag and last-used time, the icon and name with the owner
 * at the right, then the footer row (the path, or the Term an attribute belongs to) under its line.
 */
export const GlobalSearchResultsSkeleton = ({ className = 'p-5' }: { className?: string }) => (
	<ul className={`flex flex-col gap-3 ${className}`} aria-hidden>
		{RESULT_SKELETON_TITLE_WIDTHS.map((titleWidth, index) => (
			<li key={index}>
				<div className={`flex flex-col ${CARD_BASE}`}>
					<div className="flex min-w-0 flex-col gap-2 p-3">
						<div className="flex min-w-0 items-center justify-between gap-5">
							<SkeletonBlock
								variant={SkeletonVariant.RECTANGLE}
								className="h-6 w-32 rounded-lg"
							/>
							<SkeletonBlock className="h-4 w-20 shrink-0" />
						</div>
						<div className="flex min-w-0 items-center gap-1 px-1">
							<SkeletonBlock
								variant={SkeletonVariant.CIRCLE}
								className="h-6 w-6 shrink-0"
							/>
							<SkeletonBlock className={`h-4 ${titleWidth}`} />
							<SkeletonBlock
								variant={SkeletonVariant.CIRCLE}
								className="ml-auto h-6 w-6 shrink-0"
							/>
						</div>
					</div>
					<div className="flex min-w-0 items-center gap-2 border-t border-divider px-3 py-1.5">
						<SkeletonBlock
							variant={SkeletonVariant.CIRCLE}
							className="h-6 w-6 shrink-0"
						/>
						<SkeletonBlock className={`h-4 ${index % 2 === 0 ? 'w-40' : 'w-56'}`} />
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

/** The term an attribute belongs to, in the footer a location trail takes on other cards. */
const CardTermFooter = ({ name }: { name: string }) => (
	<div
		className="flex min-w-0 items-center gap-1 border-t border-divider px-3 py-1.5"
		aria-label="Term"
	>
		<Icon
			name={SEARCH_TYPE_ICON[SearchObjectType.Term]}
			className="h-6 w-6 shrink-0 text-secondary"
		/>
		<span className="min-w-0 truncate py-1 pr-2 pl-1 text-sm text-secondary">{name}</span>
	</div>
);

// Shared so an unloaded owner directory keeps one identity across renders.
const NO_OWNERS: never[] = [];

/** More than this many tags on a card are left to the object's own page. */
const MAX_CARD_TAGS = 3;

/** The key a hit is listed and selected by. */
export const globalSearchItemKey = (item: GlobalSearchItem): string => `${item.type}:${item.id}`;

const isPlainClick = (event: MouseEvent<HTMLAnchorElement>): boolean =>
	event.button === 0 && !event.metaKey && !event.ctrlKey && !event.shiftKey && !event.altKey;

export const GlobalSearchResults = ({
	items,
	query,
	descriptionSearched,
	onNavigate,
	openInNewTab = false,
	className = 'p-5',
	onSelect,
	showGoTo = false,
	selectedKey = null,
}: GlobalSearchResultsProps) => {
	const { data: owners = NO_OWNERS } = useQuery(ownerQueries.all());
	const router = useRouter();
	return (
		<ul className={`flex flex-col gap-3 ${className}`}>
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
				const hasDetail = item.synonyms != null && item.synonyms.length > 0;
				// Why the row is here when only its description matched, told beside the name.
				const snippet =
					descriptionSearched && item.description
						? descriptionSnippet(item.description, query)
						: null;

				return (
					<li key={globalSearchItemKey(item)}>
						<Link
							href={href}
							aria-current={
								globalSearchItemKey(item) === selectedKey ? 'true' : undefined
							}
							onClick={(event) => {
								// A Term opens its Quick View; a modifier-click still follows the link.
								if (onSelect != null && isPlainClick(event)) {
									event.preventDefault();
									onSelect(item);
									return;
								}
								onNavigate();
							}}
							target={openInNewTab ? '_blank' : undefined}
							rel={openInNewTab ? 'noopener noreferrer' : undefined}
							className={`flex cursor-pointer flex-col select-none focus-visible:outline-none [&_*]:cursor-pointer hover:shadow-menu dark:hover:ring-secondary focus-visible:ring-action ${CARD_BASE} ${
								globalSearchItemKey(item) === selectedKey
									? 'shadow-none! ring-1! ring-action!'
									: ''
							}`}
						>
							<div className="flex min-w-0 flex-col gap-2 p-3">
								<div className="flex min-w-0 items-center justify-between gap-5">
									<div className="flex min-w-0 items-center gap-1">
										<TypeTag kind={kind} label={typeLabel} />
										{/* A quick way to the object's own page. The card is already a link, so
										    this is a button role rather than a second link inside it. */}
										{showGoTo && (
											<Hint text="Go to Single Page">
												<span
													role="button"
													tabIndex={0}
													aria-label={`Go to ${item.name ?? item.id}`}
													onClick={(event) => {
														event.preventDefault();
														event.stopPropagation();
														if (openInNewTab) {
															window.open(
																href,
																'_blank',
																'noopener,noreferrer',
															);
															return;
														}
														onNavigate();
														router.push(href);
													}}
													onKeyDown={(event) => {
														if (
															event.key !== 'Enter' &&
															event.key !== ' '
														)
															return;
														event.preventDefault();
														event.stopPropagation();
														event.currentTarget.click();
													}}
													className="flex h-6 w-6 shrink-0 cursor-pointer items-center justify-center rounded text-body transition-colors hover:bg-action-light-hover hover:text-action-text focus-visible:bg-action-light-hover focus-visible:text-action-text focus-visible:outline-none"
												>
													<Icon
														name={IconName.GoToLink}
														className="h-6 w-6"
														aria-hidden
													/>
												</span>
											</Hint>
										)}
									</div>
									<span className="flex shrink-0 items-center gap-1 text-sm text-secondary">
										<Icon
											name={IconName.LastUsed}
											className="h-6 w-6 shrink-0"
										/>
										{timeAgo(item.modified)}
									</span>
								</div>
								<div className="flex min-w-0 items-center gap-1 px-1">
									<Icon
										name={typeIcon}
										className="h-6 w-6 shrink-0 text-secondary"
									/>
									<span className="min-w-0 truncate text-sm font-semibold text-body">
										<HighlightedText
											text={item.name ?? item.id}
											query={query}
										/>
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
									{snippet != null && (
										<span className="min-w-0 flex-1 truncate text-sm text-body">
											(match description:{' '}
											<HighlightedText text={snippet} query={query} />)
										</span>
									)}
									<div className="ml-auto flex shrink-0 items-center gap-2 pl-5">
										{item.tags != null && item.tags.length > 0 && (
											<span className="flex items-center gap-1">
												<Icon
													name={IconName.Tag}
													className="h-6 w-6 shrink-0 text-body"
												/>
												<span className="text-sm font-semibold text-body">
													Tags
												</span>
												{item.tags.slice(0, MAX_CARD_TAGS).map((tag) => (
													<Tag
														key={tag.id}
														label={tag.name}
														tagId={tag.id}
													/>
												))}
												{item.tags.length > MAX_CARD_TAGS && (
													<span
														className="text-sm text-secondary"
														aria-label={`${item.tags.length - MAX_CARD_TAGS} more tags`}
													>
														…
													</span>
												)}
											</span>
										)}
										{(item.owner_id != null ||
											item.type === SearchObjectType.Term) && (
											<OwnerAvatar owner={findOwner(owners, item.owner_id)} />
										)}
									</div>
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
									</div>
								)}
							</div>
							{crumbs.length > 0 && <CardBreadcrumbs crumbs={crumbs} />}
							{termName != null && <CardTermFooter name={termName} />}
						</Link>
					</li>
				);
			})}
		</ul>
	);
};
