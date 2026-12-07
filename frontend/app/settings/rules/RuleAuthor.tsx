// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import { UserAvatar } from '@/common/UserAvatar';
import { AUTO_GENERATED_LABEL } from '@/constants/tags';
import type { TagAuthor } from '@/types/tags';
import { initials } from '@/lib/initials';

/**
 * A person a rule records, with the initial the rest of the app draws one as.
 *
 * Takes the resolved account rather than the rule, because a rule records two —
 * whoever saved it and whoever last renamed it — and they read identically. The
 * label above each is what says which is which.
 *
 * "Auto Generated" when the id resolved to nobody, as everywhere else in the
 * app. For an author that means the account has since been deleted, which these
 * ids outlive because they are not foreign keys; a rule always has one, since
 * the backend refuses a create it cannot attribute. For an editor it also
 * covers a rename that carried no identity to record, which nothing on the
 * deployed path does.
 */
export const RuleAuthor = ({
	author,
	size = 'sm',
	nameFirst = false,
}: {
	author?: TagAuthor | null;
	/** `md` is the 24px avatar the rule cards draw; `sm` is the compact one. */
	size?: 'sm' | 'md';
	/** The rule cards put the name before the avatar and set it at 12px, as the design does. */
	nameFirst?: boolean;
}) => {
	const name = author?.name || author?.email || '';
	const label = name || AUTO_GENERATED_LABEL;

	return (
		<span className="flex min-w-0 items-center gap-2">
			{nameFirst ? (
				<span className="min-w-0 truncate text-xs leading-[18px] text-body">{label}</span>
			) : null}
			<UserAvatar size={size} image={author?.image} muted={name === ''}>
				{initials(label)}
			</UserAvatar>
			{nameFirst ? null : <span className="min-w-0 truncate text-xs text-body">{label}</span>}
		</span>
	);
};
