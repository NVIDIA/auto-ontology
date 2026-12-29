// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

const KEY = 'ao-chat-seen';

/** When each chat was last open, as its `updated_at` then: anything newer than this is unread. */
export type SeenStore = Record<string, number>;

export const readSeen = (): SeenStore => {
	if (typeof window === 'undefined') return {};
	try {
		const parsed: unknown = JSON.parse(window.localStorage.getItem(KEY) ?? '{}');
		return parsed && typeof parsed === 'object' ? (parsed as SeenStore) : {};
	} catch {
		return {};
	}
};

export const writeSeen = (store: SeenStore): void => {
	try {
		window.localStorage.setItem(KEY, JSON.stringify(store));
	} catch {
		// storage unavailable: unread marks just reset on the next load
	}
};
