// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { Icon, IconName } from '@/common/icons';
import { groupColorClass } from '@/lib/owners';
import type { Owner } from '@/types/owners';

type OwnerLabelOwner = Pick<Owner, 'name' | 'kind' | 'color'>;

export const initials = (name: string): string => {
	const parts = name.trim().split(/\s+/).filter(Boolean);
	const letters = parts.slice(0, 2).map((part) => part[0] ?? '');
	return letters.join('').toUpperCase() || '?';
};

/**
 * The design system's "AO-IL System / Unassigned" avatar. Its Hover state is
 * the same artwork on a transparent ground, so the icon takes the row's hover
 * tint instead of painting its own.
 */
const UnassignedIcon = () => (
	<>
		{/* Plain <img>s: static, fixed-size design icons that need no optimization. */}
		{/* eslint-disable-next-line @next/next/no-img-element */}
		<img
			src="/unassigned/default.svg"
			alt=""
			aria-hidden
			width={24}
			height={24}
			className="h-6 w-6 shrink-0 rounded-full dark:hidden"
		/>
		{/* eslint-disable-next-line @next/next/no-img-element */}
		<img
			src="/unassigned/default-dark.svg"
			alt=""
			aria-hidden
			width={24}
			height={24}
			className="hidden h-6 w-6 shrink-0 rounded-full dark:block"
		/>
	</>
);

/** The owner's name, or "Unassigned" when the id names nobody. */
export const OwnerLabel = ({
	owner,
	inheritColor = false,
}: {
	owner?: OwnerLabelOwner | null;
	/** No longer changes anything: the unassigned avatar is always the design system's. */
	brandUnassigned?: boolean;
	/** Takes the text colour from the parent instead of the default body tone, so it can follow the parent's hover. */
	inheritColor?: boolean;
}) => {
	if (owner == null) {
		return (
			<span
				className={`inline-flex min-w-0 items-center gap-2 text-sm ${
					inheritColor ? '' : 'text-body dark:text-zinc-300'
				}`}
			>
				<UnassignedIcon />
				<span className="truncate">Unassigned</span>
			</span>
		);
	}
	return (
		<span
			className={`inline-flex min-w-0 items-center gap-2 text-sm ${
				inheritColor ? '' : 'text-body dark:text-zinc-300'
			}`}
		>
			{owner.kind === 'group' ? (
				<span
					className={`inline-flex h-6 w-6 shrink-0 items-center justify-center rounded-full text-white ${groupColorClass(owner.color)}`}
				>
					<Icon name={IconName.Users} className="h-3.5 w-3.5" />
				</span>
			) : (
				<span className="inline-flex h-6 w-6 shrink-0 items-center justify-center rounded-full bg-[#76b900] text-[10px] font-semibold text-white">
					{initials(owner.name)}
				</span>
			)}
			<span className="truncate">{owner.name}</span>
		</span>
	);
};
