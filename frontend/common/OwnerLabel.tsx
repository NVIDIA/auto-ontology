// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { UserAvatar } from '@/common/UserAvatar';
import { Icon, IconName } from '@/common/icons';
import { groupAvatarStyle } from '@/lib/owners';
import type { Owner } from '@/types/owners';
import { initials } from '@/lib/initials';

type OwnerLabelOwner = Pick<Owner, 'name' | 'kind' | 'color' | 'image'>;

export { initials };

/**
 * The design system's "AO-IL System / Unassigned" avatar: the user glyph on the
 * action tint, drawn from the tokens so it follows the theme and dark mode.
 * Its Hover state is the same artwork on a transparent ground, so the icon takes
 * the row's hover tint instead of painting its own.
 */
const UnassignedIcon = () => (
	<span
		aria-hidden
		className="inline-flex h-6 w-6 shrink-0 items-center justify-center rounded-full bg-action-selected text-action-text"
	>
		<Icon name={IconName.User} className="h-6 w-6" />
	</span>
);

/** Just the owner's avatar: a photo or initials, the group glyph, or the unassigned mark. */
export const OwnerAvatar = ({ owner }: { owner?: OwnerLabelOwner | null }) => {
	// The avatar is a picture; the name rides beside it as text for a screen reader.
	const name = owner == null ? 'Unassigned' : owner.name;
	const avatar =
		owner == null ? (
			<UnassignedIcon />
		) : owner.kind === 'group' ? (
			<span
				aria-hidden
				className="inline-flex h-6 w-6 shrink-0 items-center justify-center rounded-full"
				// The group's colour is user data, so it cannot be a Tailwind class.
				style={groupAvatarStyle(owner.color)}
			>
				<Icon name={IconName.Users} className="h-5 w-5" />
			</span>
		) : (
			<UserAvatar size="md" image={owner.image}>
				{initials(owner.name)}
			</UserAvatar>
		);
	return (
		<>
			{avatar}
			<span className="sr-only">{`Owner: ${name}`}</span>
		</>
	);
};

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
					inheritColor ? '' : 'text-body'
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
				inheritColor ? '' : 'text-body'
			}`}
		>
			{owner.kind === 'group' ? (
				<span
					className="inline-flex h-6 w-6 shrink-0 items-center justify-center rounded-full"
					// The group's colour is user data, so it cannot be a Tailwind class; tint and glyph as on the Groups page.
					style={groupAvatarStyle(owner.color)}
				>
					<Icon name={IconName.Users} className="h-5 w-5" />
				</span>
			) : (
				<UserAvatar size="md" image={owner.image}>
					{initials(owner.name)}
				</UserAvatar>
			)}
			<span className="truncate">{owner.name}</span>
		</span>
	);
};
