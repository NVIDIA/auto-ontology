// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import type { ReactNode } from 'react';
import Link from 'next/link';
import { useQuery } from '@tanstack/react-query';
import { tagPath } from '@/app/settings/tags/tags-path';
import { catalogPathFromFocusId } from '@/lib/data/data-catalog-path';
import { termsApi } from '@/api/terms';
import { Button } from '@/common/Button';
import { CertificationBadge } from '@/common/CertificationBadge';
import { hrefForGlobalSearchItem } from '@/common/GlobalSearchResults';
import { SEARCH_TYPE_ICON, searchObjectTypeFromHit } from '@/common/globalSearchMeta';
import { formatDate } from '@/common/date';
import { Icon, IconName } from '@/common/icons';
import { OwnerLabel } from '@/common/OwnerLabel';
import { Tag } from '@/common/Tag';
import { UserAvatar } from '@/common/UserAvatar';
import { ButtonTheme, Size } from '@/enums/button';
import { AUTO_GENERATED_LABEL } from '@/constants/tags';
import { CertificationStatus } from '@/enums/certification';
import { SearchObjectType } from '@/enums/search';
import { initials } from '@/lib/initials';
import { ownerQueries } from '@/lib/queries/owners';
import type { GlobalSearchItem } from '@/types/search';
import type { TagAuthor } from '@/types/tags';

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

/** One white card of the panel: a title row over a hairline, then its body. */
const Card = ({
	icon,
	title,
	children,
}: {
	icon: IconName;
	title: string;
	children: ReactNode;
}) => (
	<section className="shrink-0 overflow-hidden rounded-lg border border-divider bg-surface-default">
		<h3 className="flex h-8 items-center gap-1 border-b border-divider px-2 py-1 text-sm font-semibold text-body">
			<Icon name={icon} className="h-6 w-6 shrink-0 text-secondary" />
			<span className="min-w-0 truncate">{title}</span>
		</h3>
		<div className="px-3 py-2 text-sm text-body">{children}</div>
	</section>
);

/** Opens a page in a new tab, as the panel's other links do. */
const openInNewTab = (href: string): void => {
	window.open(href, '_blank', 'noopener,noreferrer');
};

/** A titled card of clickable chips, for the Term's entities and related terms. */
const ChipsCard = ({
	icon,
	title,
	chips,
}: {
	icon: IconName;
	title: string;
	chips: { id: string; name: string; href: string }[];
}) => (
	<Card icon={icon} title={`${title} (${chips.length})`}>
		{chips.length > 0 ? (
			<div className="flex flex-wrap gap-2">
				{chips.map((chip) => (
					<Tag key={chip.id} label={chip.name} onClick={() => openInNewTab(chip.href)} />
				))}
			</div>
		) : (
			<p className="text-secondary">None</p>
		)}
	</Card>
);

/** Who saved it; "Auto Generated" when no account is on record, as the term page reads it. */
const Person = ({ author }: { author: TagAuthor | null | undefined }) => {
	const name = author?.name || author?.email || '';
	const label = name || AUTO_GENERATED_LABEL;
	return (
		<span className="inline-flex min-w-0 items-center gap-1">
			<UserAvatar image={author?.image} muted={name === ''}>
				{initials(label)}
			</UserAvatar>
			<span className="truncate">{label}</span>
		</span>
	);
};

const Activity = ({
	icon,
	title,
	author,
	date,
}: {
	icon: IconName;
	title: string;
	author: TagAuthor | null | undefined;
	date: string | null | undefined;
}) => {
	if (date == null) return null;
	return (
		<Card icon={icon} title={title}>
			<div className="flex flex-col gap-3">
				<Person author={author} />
				{date != null && (
					<span className="inline-flex items-center gap-1">
						<Icon name={IconName.Date} className="h-6 w-6 shrink-0 text-secondary" />
						{formatDate(date, 'MMM D,YYYY')}
					</span>
				)}
			</div>
		</Card>
	);
};

type QuickViewProps = {
	item: GlobalSearchItem;
	onClose: () => void;
	/** Called when a link inside the panel leaves Discovery, as a result card's link does. */
	onNavigate: () => void;
};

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
 * Quick View: the panel a Discovery result opens beside the list, so an object
 * can be read without leaving the search. "Single Page" is the way through to
 * the object's own page.
 *
 * The search hit carries a name, a description and where the object lives. A
 * Term's owner, tags, entities and history are read on top of that, the same
 * way its own page reads them; the other kinds show what the hit holds.
 */
export const QuickView = ({ item, onClose, onNavigate }: QuickViewProps) => {
	const kind = searchObjectTypeFromHit(item);
	const isTerm = kind === SearchObjectType.Term;
	const termId = item.id;

	const term = useQuery({
		queryKey: ['terms', termId, 'detail'] as const,
		queryFn: async () => {
			const res = await termsApi.get(termId);
			if (res.error || !res.data) throw new Error(res.message ?? 'Failed to load the term.');
			return res.data;
		},
		enabled: isTerm && termId !== '',
		staleTime: 60_000,
	});
	const owners = useQuery({ ...ownerQueries.all(), enabled: isTerm });

	const detail = isTerm ? term.data : undefined;
	const owner =
		detail?.owner_id != null
			? (owners.data?.find((o) => o.id === detail.owner_id) ?? null)
			: null;
	const status = certificationOf(detail?.certification ?? item.certified);
	const description = detail?.description ?? item.description;
	const synonyms = detail?.synonyms ?? item.synonyms ?? [];
	const tags = detail?.tags ?? [];
	const location = item.breadcrumbs.map((crumb) => crumb.name).join(' / ');
	const exploration = explorationHref(item);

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
				<div className="flex flex-wrap items-center gap-2 px-1">
					<Link
						href={hrefForGlobalSearchItem(item)}
						onClick={onNavigate}
						target="_blank"
						rel="noopener noreferrer"
						className={HEADER_LINK}
					>
						<Icon name={IconName.Description} className="h-6 w-6 shrink-0" />
						Single Page
					</Link>
					{exploration != null && (
						<Link
							href={exploration}
							onClick={onNavigate}
							target="_blank"
							rel="noopener noreferrer"
							className={HEADER_LINK}
						>
							<Icon name={IconName.Exploration} className="h-6 w-6 shrink-0" />
							Exploration
						</Link>
					)}
				</div>
			</header>
			<div className="flex min-h-0 flex-1 flex-col gap-5 overflow-y-auto p-5">
				<Card icon={IconName.Description} title="Description">
					{description ? (
						<p className="wrap-anywhere">{description}</p>
					) : (
						<p className="text-secondary">No description</p>
					)}
				</Card>
				{synonyms.length > 0 && (
					<Card icon={IconName.Alias} title={`Synonyms (${synonyms.length})`}>
						<div className="flex flex-wrap gap-2">
							{synonyms.map((synonym) => (
								<Tag key={synonym} label={synonym} />
							))}
						</div>
					</Card>
				)}
				{isTerm && (
					<>
						<Card icon={IconName.UserRole} title="Term Owner">
							<OwnerLabel owner={owner} />
						</Card>
						<Card icon={IconName.Tag} title="Tags">
							{tags.length > 0 ? (
								<div className="flex flex-wrap gap-2">
									{tags.map((tag) => (
										<Tag
											key={tag.id}
											label={tag.name}
											onClick={() =>
												window.open(
													tagPath(tag.id),
													'_blank',
													'noopener,noreferrer',
												)
											}
										/>
									))}
								</div>
							) : (
								<p className="text-secondary">No tags</p>
							)}
						</Card>
						<ChipsCard
							icon={IconName.DataObjects}
							title="Entities"
							chips={(detail?.tables ?? []).map((table) => ({
								id: table.id,
								name: table.name,
								href: catalogPathFromFocusId(
									[table.db_id, table.schema_id, table.id].join('|'),
								),
							}))}
						/>
						<ChipsCard
							icon={IconName.Connection}
							title="Related Terms"
							chips={(detail?.related_terms ?? []).map((related) => ({
								id: related.id,
								name: related.name,
								href: `/terms?focus=${encodeURIComponent(related.id)}`,
							}))}
						/>
					</>
				)}
				{location !== '' && (
					<Card icon={IconName.Schema} title="Location">
						<p className="wrap-anywhere">{location}</p>
					</Card>
				)}
				<Activity
					icon={IconName.User}
					title="Created by"
					author={detail?.created_by_user}
					date={detail?.created}
				/>
				<Activity
					icon={IconName.Refresh}
					title="Last Modified"
					author={detail?.modified_by_user}
					date={detail?.modified}
				/>
			</div>
		</aside>
	);
};
