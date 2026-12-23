// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import { useEffect, useRef, useState } from 'react';
import { StarredCard } from '@/components/starred/StarredCard';
import { Button } from '@/common/Button';
import { EmptyState } from '@/common/EmptyState';
import { Icon, IconName } from '@/common/icons';
import { InputsSearch } from '@/common/InputsSearch';
import { ButtonTheme, Size } from '@/enums/button';
import { EmptyStateVariant } from '@/enums/emptyState';
import { moveStarred, unstarItem, useStarredItems } from '@/lib/starred';
import { searchTokens, containsAllSearchTokens } from '@/lib/searchTokens';

type StarredPanelProps = {
	onClose: () => void;
};

/**
 * The "Starred" pop-up from the system menu: a header with the count and an Edit
 * toggle, a search over the list, and one card per starred object.
 */
export const StarredPanel = ({ onClose }: StarredPanelProps) => {
	const starred = useStarredItems();
	const [query, setQuery] = useState('');
	const [editing, setEditing] = useState(false);
	const [dragKey, setDragKey] = useState<string | null>(null);
	const panelRef = useRef<HTMLElement>(null);

	// Escape closes the panel.
	useEffect(() => {
		const onKeyDown = (event: KeyboardEvent) => {
			if (event.key === 'Escape') onClose();
		};
		document.addEventListener('keydown', onKeyDown);
		return () => document.removeEventListener('keydown', onKeyDown);
	}, [onClose]);

	const tokens = searchTokens(query);
	const filtering = tokens.length > 0;
	const visible = filtering
		? starred.filter((entry) =>
				containsAllSearchTokens(
					[
						entry.item.name ?? '',
						...entry.item.breadcrumbs.map((crumb) => crumb.name),
					].join(' '),
					tokens,
				),
			)
		: starred;
	// An empty list has nothing to edit.
	const isEditing = editing && starred.length > 0;

	return (
		<aside
			ref={panelRef}
			aria-label="Starred"
			className="fixed top-[52px] right-0 bottom-0 z-40 flex w-[365px] max-w-full flex-col bg-surface-system shadow-menu"
		>
			<div className="flex shrink-0 items-center justify-between border-b border-divider bg-surface-default px-4 py-3">
				<div className="flex items-center gap-2">
					<div className="flex h-6 items-center gap-2 p-1">
						<Icon name={IconName.Star} className="h-6 w-6 text-heading" aria-hidden />
						<h2 className="text-sm font-semibold text-heading">Starred</h2>
					</div>
					<span className="rounded bg-divider px-1 text-sm text-body">
						{filtering ? `${visible.length}/${starred.length}` : starred.length}
					</span>
				</div>
				{starred.length > 0 ? (
					<Button
						theme={ButtonTheme.Outline}
						size={Size.SMALL}
						iconPosition={isEditing ? undefined : 'left'}
						onClick={() => setEditing(!isEditing)}
					>
						{isEditing ? (
							'Done'
						) : (
							<>
								<Icon name={IconName.Pencil} className="h-6 w-6" aria-hidden />
								Edit
							</>
						)}
					</Button>
				) : null}
			</div>

			{starred.length === 0 ? (
				<EmptyState
					variant={EmptyStateVariant.Borderless}
					icon={IconName.Star}
					title="No items were starred yet"
					description="You can star your most frequent used items by clicking the star icon on the relevant card / page"
				/>
			) : (
				<div className="flex min-h-0 flex-1 flex-col gap-2 p-4">
					<div className="shrink-0 border-b border-divider pb-2">
						<InputsSearch
							value={query}
							onChange={setQuery}
							aria-label="Search starred items"
						/>
					</div>
					{visible.length === 0 ? (
						<EmptyState
							variant={EmptyStateVariant.Borderless}
							title="No starred items match your search"
						/>
					) : (
						<ul className="flex min-h-0 flex-1 flex-col gap-2 overflow-y-auto">
							{visible.map((entry) => (
								<li
									key={entry.key}
									draggable={!filtering}
									onDragStart={() => setDragKey(entry.key)}
									onDragEnd={() => setDragKey(null)}
									onDragOver={(event) => {
										if (dragKey !== null) event.preventDefault();
									}}
									onDrop={(event) => {
										event.preventDefault();
										if (dragKey !== null) moveStarred(dragKey, entry.key);
										setDragKey(null);
									}}
									className={dragKey === entry.key ? 'opacity-50' : undefined}
								>
									<StarredCard
										starred={entry}
										editing={isEditing}
										reorderable={!filtering}
										onNavigate={onClose}
										onRemove={() => unstarItem(entry.key)}
									/>
								</li>
							))}
						</ul>
					)}
				</div>
			)}
		</aside>
	);
};
