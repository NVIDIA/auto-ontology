// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { IconName } from '@/common/icons';
import { StatBox } from '@/components/dataPage/CatalogListParts';
import type { TermStatValues } from '@/types/termsListing';

const STATS: { key: keyof TermStatValues; label: string; icon: IconName }[] = [
	{ key: 'columnAttributes', label: 'Column Attributes', icon: IconName.Attributes },
	{ key: 'sqlAttributes', label: 'SQL Attributes', icon: IconName.Attributes },
	{ key: 'relatedTerms', label: 'Related Terms', icon: IconName.Terms },
];

/**
 * What a glossary card says about a term, in the same stat boxes the Data cards use: Column
 * Attributes, SQL Attributes and Related Terms, each an icon and title over its count.
 */
export const TermStats = ({ values }: { values: TermStatValues }) => (
	<div className="mt-3 grid grid-cols-3 gap-3">
		{STATS.map(({ key, label, icon }) => (
			<StatBox key={key} icon={icon} label={label}>
				{values[key]}
			</StatBox>
		))}
	</div>
);
