// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import type { GlobalSearchItem } from '@/types/search';

/**
 * The part of a search hit a Starred card needs to draw itself and link to the
 * object, so the list renders without a request per item.
 */
export type StarredSnapshot = Pick<
	GlobalSearchItem,
	| 'id'
	| 'name'
	| 'type'
	| 'table_type'
	| 'parent_id'
	| 'breadcrumbs'
	| 'certified'
	| 'certification_status'
>;

export type StarredItem = {
	/** `type:id`, the key a hit is listed by (see `globalSearchItemKey`). */
	key: string;
	item: StarredSnapshot;
	/** When it was starred, in epoch milliseconds. */
	starredAt: number;
};
