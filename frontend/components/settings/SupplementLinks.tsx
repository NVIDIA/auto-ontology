// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import Link from 'next/link';

import { Button } from '@/common/Button';
import { Icon, IconName } from '@/common/icons';
import { Popover } from '@/common/Popover';
import { ButtonTheme, Size } from '@/enums/button';
import type { EnrichmentGroup } from '@/lib/supplements';

const countLabel = (count: number): string => `${count} ${count === 1 ? 'page' : 'pages'}`;

/**
 * The pages a Supplement's digest enriched, behind a button on its row.
 *
 * A panel rather than a tooltip because it holds links, which a tooltip cannot
 * be relied on to keep open long enough to reach. With no pages, the row says
 * whether a compile digested the Supplement: if so, it added nothing, or a
 * person removed all it added.
 */
export const SupplementLinks = ({
	name,
	groups,
	digested,
}: {
	name: string;
	groups: EnrichmentGroup[];
	/** Undefined while that is not known. */
	digested: boolean | undefined;
}) => {
	const count = groups.reduce((sum, group) => sum + group.links.length, 0);
	if (count === 0) {
		if (digested == null) return <span className="text-sm text-secondary">—</span>;
		return digested ? (
			<span
				className="text-sm text-secondary"
				title="Digested, but nothing it added is left: it added nothing, or its notes were removed"
			>
				No pages
			</span>
		) : (
			<span
				className="text-sm text-secondary"
				title="No semantic compile has digested this text yet"
			>
				Not digested yet
			</span>
		);
	}
	return (
		<Popover
			placement="auto"
			restoreFocus
			panelClassName="w-[360px] max-w-[calc(100vw-2rem)] max-h-[min(480px,calc(100vh-8rem))] overflow-y-auto"
			trigger={({ toggle }) => (
				<Button
					theme={ButtonTheme.Minimal}
					size={Size.SMALL}
					type="button"
					onClick={toggle}
					iconPosition="left"
					aria-label={`Pages enriched by ${name}: ${countLabel(count)}`}
				>
					<Icon name={IconName.Link} className="h-5 w-5" />
					{countLabel(count)}
				</Button>
			)}
		>
			{({ close }) => (
				<div className="flex flex-col gap-3 p-3">
					<p className="text-xs text-secondary">
						Pages the semantic compile enriched from this Supplement
					</p>
					{groups.map((group) => (
						<section key={group.title} className="flex flex-col gap-1">
							<h3 className="text-xs font-semibold text-heading">
								{group.title} ({group.links.length})
							</h3>
							<ul className="flex flex-col gap-0.5">
								{group.links.map((link) => (
									<li key={link.href}>
										<Link
											href={link.href}
											onClick={close}
											className="block truncate text-sm text-link no-underline transition-colors hover:text-link-hover"
										>
											{link.label}
										</Link>
									</li>
								))}
							</ul>
						</section>
					))}
				</div>
			)}
		</Popover>
	);
};
