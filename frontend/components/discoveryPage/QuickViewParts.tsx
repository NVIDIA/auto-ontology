// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import type { ReactNode } from 'react';
import { formatDate } from '@/common/date';
import { Icon, IconName } from '@/common/icons';
import { OwnerLabel } from '@/common/OwnerLabel';
import { SqlBlock } from '@/common/SqlBlock';
import { Tag } from '@/common/Tag';
import { UserAvatar } from '@/common/UserAvatar';
import { AUTO_GENERATED_LABEL } from '@/constants/tags';
import { findOwner } from '@/lib/owners';
import { initials } from '@/lib/initials';
import type { Owner } from '@/types/owners';
import type { TagAuthor, TagChip } from '@/types/tags';
import { tagPath } from '@/app/settings/tags/tags-path';

/** Opens a page in a new tab, as the panel's links do. */
export const openInNewTab = (href: string): void => {
	window.open(href, '_blank', 'noopener,noreferrer');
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
			<span className="min-w-0 truncate">{title}</span>
		</h3>
		<div className="px-3 py-2 text-sm text-body">{children}</div>
	</section>
);

/** The "Description" card; a missing text reads as such rather than hiding the card. */
export const DescriptionCard = ({ text }: { text: string | null | undefined }) => (
	<Card icon={IconName.Description} title="Description">
		{text ? (
			<p className="wrap-anywhere">{text}</p>
		) : (
			<p className="text-secondary">No description</p>
		)}
	</Card>
);

/** A titled card of clickable chips; each opens its page in a new tab. */
export const ChipsCard = ({
	icon,
	title,
	chips,
}: {
	icon: IconName;
	title: string;
	chips: { id: string; name: string; href?: string }[];
}) => (
	<Card icon={icon} title={`${title} (${chips.length})`}>
		{chips.length > 0 ? (
			<div className="flex flex-wrap gap-2">
				{chips.map((chip) =>
					chip.href == null ? (
						<Tag key={chip.id} label={chip.name} />
					) : (
						<Tag
							key={chip.id}
							label={chip.name}
							onClick={() => openInNewTab(chip.href as string)}
						/>
					),
				)}
			</div>
		) : (
			<p className="text-secondary">None</p>
		)}
	</Card>
);

/** The "Tags" card: the object's own tags, each opening its tag page. */
export const TagsCard = ({ tags }: { tags: TagChip[] }) => (
	<Card icon={IconName.Tag} title="Tags">
		{tags.length > 0 ? (
			<div className="flex flex-wrap gap-2">
				{tags.map((tag) => (
					<Tag
						key={tag.id}
						label={tag.name}
						onClick={() => openInNewTab(tagPath(tag.id))}
					/>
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
}: {
	title: string;
	ownerId: string | null | undefined;
	owners: Owner[] | undefined;
}) => (
	<Card icon={IconName.UserRole} title={title}>
		<OwnerLabel owner={findOwner(owners ?? [], ownerId) ?? null} />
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
}: {
	icon: IconName;
	title: string;
	date: string | null | undefined;
}) =>
	date == null ? null : (
		<Card icon={icon} title={title}>
			<DateRow date={date} />
		</Card>
	);

/** A card with a single value, as the Schema's "Tables". */
export const ValueCard = ({
	icon,
	title,
	value,
}: {
	icon: IconName;
	title: string;
	value: ReactNode;
}) => (
	<Card icon={icon} title={title}>
		{value}
	</Card>
);

/** An icon, label and value per row: the "Information" and "Popularity" cards. */
export const InfoCard = ({
	icon,
	title,
	rows,
}: {
	icon: IconName;
	title: string;
	rows: { icon: IconName; label: string; value: ReactNode }[];
}) => (
	<Card icon={icon} title={title}>
		<ul className="flex flex-col gap-2">
			{rows.map((row) => (
				<li key={row.label} className="flex items-center justify-between gap-3">
					<span className="inline-flex min-w-0 items-center gap-1">
						<Icon name={row.icon} className="h-6 w-6 shrink-0 text-secondary" />
						<span className="truncate">{row.label}</span>
					</span>
					<span className="min-w-0 truncate text-secondary">{row.value}</span>
				</li>
			))}
		</ul>
	</Card>
);

/** A code card: the SQL (or PQL) as the object stores it. */
export const CodeCard = ({
	title,
	icon = IconName.CodeBracket,
	code,
}: {
	title: string;
	icon?: IconName;
	code: string | null | undefined;
}) =>
	code ? (
		<section className="shrink-0 overflow-hidden rounded-lg border border-divider bg-surface-default">
			<h3 className="flex h-8 items-center gap-1 border-b border-divider px-2 py-1 text-sm font-semibold text-body">
				<Icon name={icon} className="h-6 w-6 shrink-0 text-secondary" />
				<span className="min-w-0 truncate">{title}</span>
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
}: {
	title: string;
	rows: FieldRow[];
	showTags: boolean;
	typeHeader?: string;
}) => (
	<section className="shrink-0 overflow-hidden rounded-lg border border-divider bg-surface-default">
		<h3 className="flex h-8 items-center gap-1 border-b border-divider px-2 py-1 text-sm font-semibold text-body">
			<Icon name={IconName.Column} className="h-6 w-6 shrink-0 text-secondary" />
			<span className="min-w-0 truncate">{title}</span>
		</h3>
		{rows.length === 0 ? (
			<p className="px-3 py-2 text-sm text-secondary">None</p>
		) : (
			<table className="w-full table-fixed text-left text-sm text-body">
				<thead className="bg-surface-header text-xs font-semibold text-secondary">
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
									<span className="truncate">{row.type}</span>
								</span>
							</td>
							<td className="truncate px-3 py-1.5">{row.name}</td>
							{showTags && (
								<td className="px-3 py-1.5">
									<span className="block truncate text-secondary">
										{(row.tags ?? []).map((tag) => tag.name).join(', ')}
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
