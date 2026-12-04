// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import { useEffect, useState } from 'react';

import { usersApi } from '@/api/users';
import { Icon, IconName } from '@/common/icons';
import { Popover } from '@/common/Popover';
import { TOOLBAR_BUTTON } from '@/common/SortMenu';
import type { User } from '@/types/auth';

export type TagsFilterValue = {
	/** An account id, or `null` for everyone. */
	createdBy: string | null;
	modifiedBy: string | null;
};

type TagsFilterProps = {
	value: TagsFilterValue;
	/** Only the part that changed, so two quick choices cannot overwrite each other with a stale copy of the rest. */
	onChange: (change: Partial<TagsFilterValue>) => void;
};

/** "AO-IL Menu Items": the same 32px row the sort menu uses. */
const ITEM =
	'flex h-8 w-full items-center justify-between pr-2 pl-4 text-left text-sm text-[#2b3036] transition-colors hover:bg-[#f1f8e5] hover:text-[#76b900] dark:text-[#f0f0f3] dark:hover:bg-[#8ad21a]/12 dark:hover:text-[#8ad21a]';

const HEADING = 'py-1.5 pl-4 text-sm text-[#5a5e64] dark:text-[#b8b8c1]';

const userLabel = (user: User): string => user.name || user.email;

const Group = ({
	heading,
	users,
	selected,
	onSelect,
}: {
	heading: string;
	users: User[];
	selected: string | null;
	onSelect: (id: string | null) => void;
}) => (
	<div role="group" aria-label={heading}>
		<p className={HEADING}>{heading}</p>
		<div className="max-h-40 overflow-y-auto">
			{[
				{ id: null, label: 'All' },
				...users.map((u) => ({ id: u.id, label: userLabel(u) })),
			].map((option) => (
				<button
					key={option.id ?? 'all'}
					type="button"
					role="menuitemradio"
					aria-checked={selected === option.id}
					className={ITEM}
					onClick={() => onSelect(option.id)}
				>
					<span className="min-w-0 truncate">{option.label}</span>
					{selected === option.id ? (
						<Icon name={IconName.Checked} className="h-6 w-6 shrink-0" />
					) : null}
				</button>
			))}
		</div>
	</div>
);

/**
 * The Tags list's filter: who created a tag, and who last renamed it.
 *
 * Narrowed by the server, not by the rows on screen, for the reason the search
 * box is: the list is read a page at a time, so filtering what has arrived
 * would answer from a fraction of the vocabulary.
 */
export const TagsFilter = ({ value, onChange }: TagsFilterProps) => {
	const [users, setUsers] = useState<User[]>([]);

	useEffect(() => {
		let active = true;
		void usersApi.list().then((result) => {
			// A caller who may not list accounts gets a filter with only "All",
			// which is honest: there is nobody they can pick.
			if (active) setUsers(result.users);
		});
		return () => {
			active = false;
		};
	}, []);

	const active = value.createdBy != null || value.modifiedBy != null;

	return (
		<Popover
			menu
			className="flex items-center"
			trigger={({ open, toggle }) => (
				<button
					type="button"
					onClick={toggle}
					aria-label="Filter"
					aria-haspopup="menu"
					aria-expanded={open}
					className={`inline-flex items-center justify-center transition-colors ${TOOLBAR_BUTTON}`}
				>
					<Icon
						name={active ? IconName.FilterFilled : IconName.Filter}
						className="h-6 w-6"
					/>
				</button>
			)}
			panelClassName="w-[240px] overflow-hidden !border-0 !shadow-menu py-1.5"
		>
			{() => (
				<div role="menu">
					<Group
						heading="Created By"
						users={users}
						selected={value.createdBy}
						onSelect={(createdBy) => onChange({ createdBy })}
					/>
					<div className="py-1.5" role="separator">
						<div className="h-px bg-[#e9eaea] dark:bg-[#2e2e33]" />
					</div>
					<Group
						heading="Modified By"
						users={users}
						selected={value.modifiedBy}
						onSelect={(modifiedBy) => onChange({ modifiedBy })}
					/>
				</div>
			)}
		</Popover>
	);
};
