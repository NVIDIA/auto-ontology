// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { formatDate } from '@/common/date';
import { Icon, IconName } from '@/common/icons';
import { UserAvatar } from '@/common/UserAvatar';
import { CARD_SURFACE, StatBox } from '@/components/dataPage/CatalogListParts';
import { initials } from '@/lib/initials';
import type { ConversationAnalytics } from '@/types/analytics';

/**
 * One recorded question as a card, laid out like the glossary's term card: the
 * question as the title row with who asked it, the reasoning as its description,
 * then the stat boxes (when, and the SQL that answered).
 */
export const AnalyticsCard = ({ row }: { row: ConversationAnalytics }) => {
	const person = row.user.name || row.user.email;
	return (
		<li className={`${CARD_SURFACE} p-5`}>
			<div className="flex flex-wrap items-center justify-between gap-x-5 gap-y-2">
				<div className="flex min-w-0 items-center gap-1">
					<Icon name={IconName.ChartLine} className="h-6 w-6 shrink-0 text-body" />
					<h2
						className="min-w-0 truncate text-xl font-semibold text-body"
						title={row.question ?? ''}
					>
						{row.question || '—'}
					</h2>
				</div>
				<div className="flex shrink-0 items-center gap-3 text-sm text-body">
					{row.source != null && row.source !== '' && (
						<span className="uppercase">{row.source}</span>
					)}
					<span className="flex items-center gap-1">
						<UserAvatar size="md" image={row.user.image}>
							{initials(person)}
						</UserAvatar>
						{person}
					</span>
				</div>
			</div>

			<div className="py-1">
				{row.response != null && row.response.trim() !== '' ? (
					<p className="line-clamp-3 text-sm whitespace-pre-wrap wrap-anywhere text-body">
						{row.response}
					</p>
				) : (
					<p className="text-sm text-secondary italic">No Reasoning Recorded</p>
				)}
			</div>

			<div className="mt-3 grid grid-cols-[minmax(0,1fr)_minmax(0,2fr)] gap-3">
				<StatBox icon={IconName.ChartLine} label="Timestamp">
					{formatDate(row.question_timestamp)}
				</StatBox>
				<StatBox icon={IconName.CodeBracket} label="SQL">
					<span className="block truncate font-mono" title={row.sql ?? ''}>
						{row.sql || '—'}
					</span>
				</StatBox>
			</div>
		</li>
	);
};
