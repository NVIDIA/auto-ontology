// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { datasources } from '../../api/datasources';
import { TagItemType } from '../../enums/tags';
import type { TagChip } from '../../types/tags';
import { syncTags } from '../tags';

/** Read current tags from the catalog, even if the explorer has never loaded this schema. */
export const saveSchemaTags = async (
	databaseId: string,
	schemaId: string,
	nextTags: TagChip[],
): Promise<{ error: string | null; tags?: TagChip[] }> => {
	// Read again on each save so a retry can tell which writes already landed.
	const response = await datasources.getSchemasForDatabase(databaseId);
	if (response.error) return { error: response.message ?? 'Failed to read schema tags' };
	const schema = response.data?.find(({ id }) => id === schemaId);
	if (schema == null) return { error: 'Schema not found' };

	return syncTags({
		type: TagItemType.Schema,
		itemId: schemaId,
		current: schema.tags ?? [],
		nextIds: nextTags.map(({ id }) => id),
	});
};
