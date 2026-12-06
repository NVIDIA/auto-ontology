// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import { useState } from 'react';
import { Button } from '@/common/Button';
import { Icon, IconName } from '@/common/icons';
import { TextInput } from '@/common/Input';
import { OwnerLabel } from '@/common/OwnerLabel';
import { Popover } from '@/common/Popover';
import { Tag } from '@/common/Tag';
import { ButtonTheme, Size } from '@/enums/button';
import { PopoverAlign } from '@/enums/popover';
import type { Owner } from '@/types/owners';

/**
 * Picks any number of users and groups: the chosen ones as removable tags, and
 * a plus that opens the rest, filtered by what is typed.
 */
export const MembersSelect = ({
	options,
	value,
	onChange,
	id,
}: {
	options: Owner[];
	value: string[];
	onChange: (value: string[]) => void;
	id?: string;
}) => {
	const [query, setQuery] = useState('');
	const chosen = value
		.map((memberId) => options.find((option) => option.id === memberId))
		.filter((option): option is Owner => option != null);
	const needle = query.trim().toLowerCase();
	const available = options.filter(
		(option) => !value.includes(option.id) && option.name.toLowerCase().includes(needle),
	);

	return (
		<div id={id} className="flex flex-wrap items-center gap-2">
			{chosen.map((member) => (
				<Tag
					key={member.id}
					label={member.name}
					onRemove={() => onChange(value.filter((memberId) => memberId !== member.id))}
				/>
			))}
			<Popover
				align={PopoverAlign.Left}
				placement="auto"
				panelClassName="w-72 p-2"
				onOpenChange={(open) => {
					if (!open) setQuery('');
				}}
				trigger={({ toggle }) => (
					<Button
						theme={ButtonTheme.Icon}
						size={Size.SMALL}
						iconOnly
						type="button"
						onClick={toggle}
						aria-label="Add member"
					>
						<Icon name={IconName.AddPlus} className="h-6 w-6" aria-hidden />
					</Button>
				)}
			>
				{() => (
					<div className="flex flex-col gap-2">
						<TextInput
							value={query}
							onChange={(event) => setQuery(event.target.value)}
							placeholder="Search Users And Groups"
							aria-label="Search users and groups"
							autoComplete="off"
						/>
						<ul className="max-h-56 overflow-y-auto" role="listbox">
							{available.length === 0 ? (
								<li className="px-3 py-2 text-sm text-disabled">No matches</li>
							) : (
								available.map((option) => (
									<li key={option.id}>
										<button
											type="button"
											role="option"
											aria-selected={false}
											onClick={() => onChange([...value, option.id])}
											className="flex w-full cursor-pointer items-center py-1 pr-2 pl-3 text-left text-sm text-body transition-colors hover:bg-action-light-hover hover:text-action-text"
										>
											<OwnerLabel owner={option} inheritColor />
										</button>
									</li>
								))
							)}
						</ul>
					</div>
				)}
			</Popover>
		</div>
	);
};
