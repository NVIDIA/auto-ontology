// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import type { ReactNode } from 'react';

const SIZE_CLASS = {
	/** 20px, in table cells. */
	sm: 'h-5 w-5 text-[9px]',
	/** 24px, in owner labels and side panels. */
	md: 'h-6 w-6 text-xs',
	/** 28px, the top bar. */
	lg: 'size-7 text-xs',
	/** 40px, the user menu header. */
	xl: 'size-10 text-base',
	/** 80px, My Profile. */
	xxl: 'h-20 w-20 text-3xl',
} as const;

export type UserAvatarSize = keyof typeof SIZE_CLASS;

type UserAvatarProps = {
	/** What to draw where there is no photo, usually the person's initial. */
	children: ReactNode;
	/** The photo: an address, or a data URL held on the account. */
	image?: string | null;
	size?: UserAvatarSize;
	/** The grey ground for "Auto Generated" and other non-people. */
	muted?: boolean;
};

/**
 * A person as the app draws them: their photo when they set one on My Profile,
 * their initial on the action colour when they did not.
 */
export const UserAvatar = ({ children, image, size = 'md', muted = false }: UserAvatarProps) =>
	image ? (
		// eslint-disable-next-line @next/next/no-img-element -- a photo served from the account, which next/image cannot optimise
		<img
			src={image}
			alt=""
			aria-hidden="true"
			className={`${SIZE_CLASS[size]} shrink-0 rounded-full object-cover`}
		/>
	) : (
		<span
			aria-hidden="true"
			className={`flex ${SIZE_CLASS[size]} shrink-0 items-center justify-center rounded-full font-semibold ${
				muted
					? 'bg-[var(--color-menu-divider)] text-secondary [tr:hover_&]:bg-action-selected [tr:hover_&]:text-action-text'
					: 'bg-action text-on-main'
			}`}
		>
			{children}
		</span>
	);
