// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import type { ReactNode } from 'react';
import { Button } from '@/common/Button';
import { formatDate } from '@/common/date';
import { ButtonTheme, Size } from '@/enums/button';
import { SkeletonBlock } from '@/common/Skeleton';
import { SkeletonVariant } from '@/enums/skeleton';
import { Icon, IconName } from '@/common/icons';
import { OwnerLabel } from '@/common/OwnerLabel';
import { SqlBlock } from '@/common/SqlBlock';
import { Tag } from '@/common/Tag';
import { Text } from '@/common/Text';
import { UserAvatar } from '@/common/UserAvatar';
import { AUTO_GENERATED_LABEL } from '@/constants/tags';
import { findOwner } from '@/lib/owners';
import { initials } from '@/lib/initials';
import type { Owner } from '@/types/owners';
import type { TagAuthor, TagChip } from '@/types/tags';
import { tagPath } from '@/app/settings/tags/tags-path';

/** Placeholder bars shaped like the content a card will hold once it loads. */
const CardSkeleton = ({
	shape,
}: {
	shape: 'text' | 'chips' | 'rows' | 'person' | 'code' | 'value';
}) => {
	switch (shape) {
		case 'chips':
			return (
				<div className="flex flex-wrap gap-2" aria-hidden>
					<SkeletonBlock className="h-6 w-16" />
					<SkeletonBlock className="h-6 w-24" />
					<SkeletonBlock className="h-6 w-20" />
				</div>
			);
		case 'rows':
			return (
				<div className="flex flex-col gap-3" aria-hidden>
					{[0, 1].map((row) => (
						<div key={row} className="flex items-center justify-between gap-3">
							<SkeletonBlock className="h-3 w-1/3" />
							<SkeletonBlock className="h-3 w-12" />
						</div>
					))}
				</div>
			);
		case 'person':
			return (
				<div className="flex flex-col gap-3" aria-hidden>
					<div className="flex items-center gap-2">
						<SkeletonBlock
							variant={SkeletonVariant.CIRCLE}
							className="h-6 w-6 shrink-0"
						/>
						<SkeletonBlock className="h-3 w-32" />
					</div>
					<SkeletonBlock className="h-3 w-24" />
				</div>
			);
		case 'code':
			return (
				<div className="flex flex-col gap-2" aria-hidden>
					<SkeletonBlock className="h-3 w-full" />
					<SkeletonBlock className="h-3 w-5/6" />
					<SkeletonBlock className="h-3 w-2/3" />
				</div>
			);
		case 'value':
			return <SkeletonBlock className="h-3 w-10" />;
		default:
			return (
				<div className="flex flex-col gap-2" aria-hidden>
					<SkeletonBlock className="h-3 w-full" />
					<SkeletonBlock className="h-3 w-2/3" />
				</div>
			);
	}
};

/** One white card of the panel: a title row over a hairline, then its body. */
export const Card = ({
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
			<span className="min-w-0 flex-1">
				<Text>{title}</Text>
			</span>
		</h3>
		<div className="px-3 py-2 text-sm text-body">{children}</div>
	</section>
);

/** The "Description" card; a missing text reads as such rather than hiding the card. */
export const DescriptionCard = ({
	text,
	loading = false,
}: {
	text: string | null | undefined;
	loading?: boolean;
}) => (
	<Card icon={IconName.Description} title="Description">
		{loading ? (
			<CardSkeleton shape="text" />
		) : text ? (
			<p className="wrap-anywhere">{text}</p>
		) : (
			<p className="text-secondary">No description</p>
		)}
	</Card>
);

const UNAVAILABLE = <p className="text-secondary">Could not be loaded</p>;

/** The reads behind a body that failed, with one Retry for all of them. Nothing when none failed. */
export const LoadError = ({
	queries,
}: {
	queries: { isError: boolean; refetch: () => unknown }[];
}) => {
	const failed = queries.filter((query) => query.isError);
	if (failed.length === 0) return null;
	return (
		<div
			role="alert"
			className="flex shrink-0 items-center justify-between gap-3 rounded-lg border border-divider bg-surface-default px-3 py-2 text-sm text-error-text"
		>
			<span>Some details could not be loaded.</span>
			<Button
				theme={ButtonTheme.Secondary}
				size={Size.SMALL}
				type="button"
				onClick={() => failed.forEach((query) => void query.refetch())}
			>
				Retry
			</Button>
		</div>
	);
};

/** A titled card of chips; each one with an `href` links to its page. */
export const ChipsCard = ({
	icon,
	title,
	chips,
	count,
	loading = false,
	unavailable = false,
}: {
	icon: IconName;
	title: string;
	chips: { id: string; name: string; href?: string }[];
	/** The full count, when the chips are only the first page of it. */
	count?: number;
	loading?: boolean;
	/** The read behind the card failed: say so rather than show it as empty. */
	unavailable?: boolean;
}) => (
	<Card
		icon={icon}
		title={loading || unavailable ? title : `${title} (${count ?? chips.length})`}
	>
		{loading ? (
			<CardSkeleton shape="chips" />
		) : unavailable ? (
			UNAVAILABLE
		) : chips.length > 0 ? (
			<div className="flex flex-wrap gap-2">
				{chips.map((chip) => (
					<Tag key={chip.id} label={chip.name} href={chip.href} />
				))}
			</div>
		) : (
			<p className="text-secondary">None</p>
		)}
	</Card>
);

/** The "Tags" card: the object's own tags, each linking to its tag page. */
export const TagsCard = ({
	tags,
	loading = false,
	unavailable = false,
}: {
	tags: TagChip[];
	loading?: boolean;
	/** The read behind the tags failed: say so rather than "No tags". */
	unavailable?: boolean;
}) => (
	<Card icon={IconName.Tag} title="Tags">
		{loading ? (
			<CardSkeleton shape="chips" />
		) : unavailable ? (
			UNAVAILABLE
		) : tags.length > 0 ? (
			<div className="flex flex-wrap gap-2">
				{tags.map((tag) => (
					<Tag key={tag.id} label={tag.name} href={tagPath(tag.id)} />
				))}
			</div>
		) : (
			<p className="text-secondary">No tags</p>
		)}
	</Card>
);

/** An owner card, "Term Owner", "Table Owner" and so on, resolved against the owner directory. */
export const OwnerCard = ({
	title,
	ownerId,
	owners,
	loading = false,
	unavailable = false,
}: {
	title: string;
	ownerId: string | null | undefined;
	owners: Owner[] | undefined;
	loading?: boolean;
	/** The owner or the owner directory failed to load: say so rather than "Unassigned". */
	unavailable?: boolean;
}) => (
	<Card icon={IconName.UserRole} title={title}>
		{loading ? (
			<CardSkeleton shape="person" />
		) : unavailable ? (
			UNAVAILABLE
		) : (
			<OwnerLabel owner={findOwner(owners ?? [], ownerId) ?? null} />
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
			<span className="min-w-0">
				<Text>{label}</Text>
			</span>
		</span>
	);
};

const DateRow = ({ date }: { date: string }) => (
	<span className="inline-flex items-center gap-1">
		<Icon name={IconName.Date} className="h-6 w-6 shrink-0 text-secondary" />
		{formatDate(date, 'MMM D,YYYY')}
	</span>
);

/** "Created by" / "Last Modified": the person, then the date. Nothing without a date. */
export const Activity = ({
	icon,
	title,
	author,
	date,
	loading = false,
}: {
	icon: IconName;
	title: string;
	author: TagAuthor | null | undefined;
	date: string | null | undefined;
	loading?: boolean;
}) => {
	if (loading) {
		return (
			<Card icon={icon} title={title}>
				<CardSkeleton shape="person" />
			</Card>
		);
	}
	if (date == null) return null;
	return (
		<Card icon={icon} title={title}>
			<div className="flex flex-col gap-3">
				<Person author={author} />
				<DateRow date={date} />
			</div>
		</Card>
	);
};

/** A card holding only a date, as the Database's "Created At" and "Last Pulled". */
export const DateCard = ({
	icon,
	title,
	date,
	loading = false,
}: {
	icon: IconName;
	title: string;
	date: string | null | undefined;
	loading?: boolean;
}) =>
	loading ? (
		<Card icon={icon} title={title}>
			<SkeletonBlock className="h-3 w-24" />
		</Card>
	) : date == null ? null : (
		<Card icon={icon} title={title}>
			<DateRow date={date} />
		</Card>
	);

/** A card with a single value, as the Schema's "Tables". */
export const ValueCard = ({
	icon,
	title,
	value,
	loading = false,
}: {
	icon: IconName;
	title: string;
	value: ReactNode;
	loading?: boolean;
}) => (
	<Card icon={icon} title={title}>
		{loading ? <CardSkeleton shape="value" /> : value}
	</Card>
);

/** An icon, label and value per row: the "Information" and "Popularity" cards. */
export const InfoCard = ({
	icon,
	title,
	rows,
	loading = false,
	unavailable = false,
}: {
	icon: IconName;
	title: string;
	rows: { icon: IconName; label: string; value: ReactNode }[];
	loading?: boolean;
	/** The read behind the card failed: say so rather than show it as empty. */
	unavailable?: boolean;
}) => (
	<Card icon={icon} title={title}>
		{unavailable && !loading ? (
			UNAVAILABLE
		) : loading ? (
			<div className="flex flex-col gap-3" aria-hidden>
				{rows.map((row) => (
					<div key={row.label} className="flex items-center justify-between gap-3">
						<span className="inline-flex min-w-0 items-center gap-1">
							<Icon name={row.icon} className="h-6 w-6 shrink-0 text-secondary" />
							<span className="min-w-0">
								<Text>{row.label}</Text>
							</span>
						</span>
						<SkeletonBlock className="h-3 w-10" />
					</div>
				))}
			</div>
		) : (
			<ul className="flex flex-col gap-2">
				{rows.map((row) => (
					<li key={row.label} className="flex items-center justify-between gap-3">
						<span className="inline-flex min-w-0 items-center gap-1">
							<Icon name={row.icon} className="h-6 w-6 shrink-0 text-secondary" />
							<span className="min-w-0">
								<Text>{row.label}</Text>
							</span>
						</span>
						<span className="min-w-0 text-secondary">
							{typeof row.value === 'string' ? <Text>{row.value}</Text> : row.value}
						</span>
					</li>
				))}
			</ul>
		)}
	</Card>
);

/** A code card: the SQL (or PQL) as the object stores it. */
export const CodeCard = ({
	title,
	icon = IconName.CodeBracket,
	code,
	loading = false,
}: {
	title: string;
	icon?: IconName;
	code: string | null | undefined;
	loading?: boolean;
}) =>
	loading ? (
		<Card icon={icon} title={title}>
			<CardSkeleton shape="code" />
		</Card>
	) : code ? (
		<section className="shrink-0 overflow-hidden rounded-lg border border-divider bg-surface-default">
			<h3 className="flex h-8 items-center gap-1 border-b border-divider px-2 py-1 text-sm font-semibold text-body">
				<Icon name={icon} className="h-6 w-6 shrink-0 text-secondary" />
				<span className="min-w-0 flex-1">
					<Text>{title}</Text>
				</span>
			</h3>
			<div className="p-2">
				<SqlBlock sql={code} label={title} />
			</div>
		</section>
	) : null;

export type FieldRow = {
	id: string;
	type: string;
	name: string;
	tags?: TagChip[];
	icon?: IconName;
};

/** The "Fields (n)" table: a type, a name, and when the rows carry them, their tags. */
export const FieldsCard = ({
	title,
	rows,
	showTags,
	typeHeader = 'Type',
	loading = false,
	unavailable = false,
}: {
	title: string;
	rows: FieldRow[];
	showTags: boolean;
	typeHeader?: string;
	loading?: boolean;
	/** The read behind the card failed: say so rather than show it as empty. */
	unavailable?: boolean;
}) => (
	<section className="shrink-0 overflow-hidden rounded-lg border border-divider bg-surface-default">
		<h3 className="flex h-8 items-center gap-1 border-b border-divider px-2 py-1 text-sm font-semibold text-body">
			<Icon name={IconName.Column} className="h-6 w-6 shrink-0 text-secondary" />
			<span className="min-w-0 flex-1">
				<Text>{title}</Text>
			</span>
		</h3>
		{loading ? (
			<div className="flex flex-col gap-3 px-3 py-3" aria-hidden>
				{[0, 1, 2, 3].map((row) => (
					<div key={row} className="flex items-center gap-4">
						<SkeletonBlock className="h-3 w-1/4" />
						<SkeletonBlock className="h-3 flex-1" />
					</div>
				))}
			</div>
		) : unavailable ? (
			<p className="px-3 py-2 text-sm text-secondary">Could not be loaded</p>
		) : rows.length === 0 ? (
			<p className="px-3 py-2 text-sm text-secondary">None</p>
		) : (
			<table className="w-full table-fixed text-left text-sm text-body">
				<thead className="bg-surface-header text-sm font-semibold text-body">
					<tr>
						<th className="w-[34%] px-3 py-1.5">{typeHeader}</th>
						<th className="px-3 py-1.5">Name</th>
						{showTags && <th className="w-[26%] px-3 py-1.5">Tags</th>}
					</tr>
				</thead>
				<tbody>
					{rows.map((row) => (
						<tr key={row.id} className="border-t border-divider">
							<td className="px-3 py-1.5">
								<span className="inline-flex max-w-full items-center gap-1">
									{row.icon != null && (
										<Icon
											name={row.icon}
											className="h-6 w-6 shrink-0 text-secondary"
										/>
									)}
									<span className="min-w-0">
										<Text>{row.type}</Text>
									</span>
								</span>
							</td>
							<td className="px-3 py-1.5">
								<Text>{row.name}</Text>
							</td>
							{showTags && (
								<td className="px-3 py-1.5">
									<span className="block text-secondary">
										<Text>
											{(row.tags ?? []).map((tag) => tag.name).join(', ')}
										</Text>
									</span>
								</td>
							)}
						</tr>
					))}
				</tbody>
			</table>
		)}
	</section>
);
