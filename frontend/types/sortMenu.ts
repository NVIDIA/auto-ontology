// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

export type SortDirection = 'asc' | 'desc';

/** One field a list can be sorted by. `K` keeps the caller's own key type. */
export type SortMenuOption<K extends string = string> = {
	key: K;
	label: string;
};
