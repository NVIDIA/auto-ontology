// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import { useState, type Ref } from 'react';
import { Icon, IconName } from '@/common/icons';
import { InputsSearch } from '@/common/InputsSearch';
import { Popover } from '@/common/Popover';
import { Text } from '@/common/Text';
import type { TagChip } from '@/types/tags';

type TagPickerProps = {
	/** The tags the object is to end up with, which the menu's header shows. */
	selected: TagChip[];
	/** Every tag that exists. */
	options: TagChip[];
	onAdd: (tag: TagChip) => void;
	onRemove: (tag: TagChip) => void;
	/**
	 * Makes a tag out of what was typed. Answers the error to show when it could
	 * not (the name is taken, say); on success the caller has added the tag.
	 */
	onCreate: (name: string) => Promise<{ error?: string }>;
	/** The button that opens the menu: the plus (default), or the pencil of an edit-mode card. */
	trigger?: 'plus' | 'edit';
	/** The plus button, for a caller that has another surface open the menu by clicking it. */
	triggerRef?: Ref<HTMLButtonElement>;
	/** Blocks the trigger, and closes the menu if it is open. */
	disabled?: boolean;
	/** Presses on a surface that opens the menu itself, which must not close it first. */
	ignorePress?: (target: Node) => boolean;
};

/** "AO-IL Tags" as a menu item: a "+ name" pill in the action's selected colours. */
const PILL =
	'inline-flex h-6 max-w-full items-center rounded-lg border border-action bg-[var(--color-action-selected)] px-2 text-sm text-action-text';

/**
 * The design's "Add Tags" dropdown, behind a plus button.
 *
 * The header holds what has been picked, as removable chips, or "Add Tag/s..."
 * while nothing is. Below it a search narrows the tags that are left, each a
 * "+ name" pill; once the search matches no tag, it offers to create one by
 * that name. "Manage Tags" opens the tag settings. Choosing keeps the menu open,
 * so several tags can be added in one go.
 */
export const TagPicker = ({
	selected,
	options,
	onAdd,
	onRemove,
	onCreate,
	trigger: triggerKind = 'plus',
	triggerRef,
	ignorePress,
	disabled = false,
}: TagPickerProps) => {
	const [query, setQuery] = useState('');
	const [error, setError] = useState<string | null>(null);
	const [creating, setCreating] = useState(false);

	const needle = query.trim().toLowerCase();
	const chosen = new Set(selected.map((tag) => tag.id));
	// Newest first: the tag made last is the one most likely wanted next.
	const byNewest = (a: TagChip, b: TagChip) =>
		(b.created ?? '').localeCompare(a.created ?? '') || a.name.localeCompare(b.name);
	const left = options
		.filter((tag) => !chosen.has(tag.id) && tag.name.toLowerCase().includes(needle))
		.sort(byNewest);
	const exists = options.some((tag) => tag.name.toLowerCase() === needle);
	const offerCreate = needle !== '' && !exists;

	const create = async () => {
		if (creating) return;
		setCreating(true);
		setError(null);
		const submitted = query.trim();
		const result = await onCreate(submitted);
		setCreating(false);
		if (result.error != null) {
			setError(result.error);
			return;
		}
		// Typing while the tag was being made is a new search, which must stay.
		setQuery((current) => (current.trim() === submitted ? '' : current));
	};

	return (
		<Popover
			className="flex items-center"
			disabled={disabled}
			restoreFocus
			placement="auto"
			ignorePress={ignorePress}
			trigger={({ open, toggle }) => (
				<button
					ref={triggerRef}
					type="button"
					disabled={disabled}
					onClick={toggle}
					aria-label={triggerKind === 'edit' ? 'Edit tags' : 'Add tags'}
					aria-haspopup="dialog"
					aria-expanded={open}
					className="inline-flex h-6 w-6 items-center justify-center rounded text-[#2b3036] transition-colors hover:bg-action-light-hover hover:text-action-text dark:text-[#f0f0f3]"
				>
					<Icon
						name={triggerKind === 'edit' ? IconName.Edit : IconName.AddPlusSmall}
						className="h-6 w-6"
					/>
				</button>
			)}
			surfaceClassName="rounded-lg bg-[var(--color-menu-surface)] shadow-menu"
			panelClassName="w-[406px] max-w-[calc(100vw-32px)] overflow-hidden"
		>
			{() => (
				<div
					role="dialog"
					aria-label="Add tags"
					className="flex max-h-[min(560px,calc(100vh-32px))] flex-col"
				>
					{/* The picked tags: two rows and the padding above and below them, scrolling inside
					    when there are more, with the scroll bar always showing. Just the label while empty. */}
					<div
						className={`flex shrink-0 flex-wrap border-b border-[#e9eaea] bg-[#f4f4f5] text-sm text-[#171b20] dark:border-[#3a3a43] dark:bg-[#27272e] dark:text-[#f0f0f3] [&::-webkit-scrollbar]:w-2 [&::-webkit-scrollbar-thumb]:rounded-full [&::-webkit-scrollbar-thumb]:bg-[#d3d4d6] dark:[&::-webkit-scrollbar-thumb]:bg-[#52525c] ${
							selected.length === 0
								? 'h-11 items-center px-3 py-1'
								: 'h-[72px] content-start gap-1 overflow-y-auto px-4 py-2.5'
						}`}
					>
						{selected.length === 0 ? (
							<span className="flex items-center gap-1">
								<Icon name={IconName.Tag} className="h-6 w-6 shrink-0" />
								Add Tag/s...
							</span>
						) : (
							selected.map((tag) => (
								// "AO-IL Tags" with the "Close X small" icon on the right: the whole chip is
								// the button that takes the tag off, filled on hover.
								<button
									key={tag.id}
									type="button"
									aria-label={`Remove ${tag.name}`}
									onClick={() => onRemove(tag)}
									className={`${PILL} cursor-pointer gap-0 pr-0 transition-colors hover:bg-action-button hover:text-on-button`}
								>
									<Text text={tag.name} />
									<Icon
										name={IconName.CloseXSmall}
										className="h-6 w-6 shrink-0"
									/>
								</button>
							))
						)}
					</div>
					<div className="border-b border-[#e9eaea] px-3 py-2 dark:border-[#3a3a43]">
						<InputsSearch
							value={query}
							onChange={(next) => {
								setQuery(next);
								setError(null);
							}}
							placeholder="Select or Search to Add a Tag..."
							onKeyDown={(event) => {
								// Enter does what the create row below does, when it is offered.
								// Enter that confirms an IME candidate is not a request to create.
								if (event.key !== 'Enter' || event.nativeEvent.isComposing) return;
								event.preventDefault();
								if (offerCreate) void create();
							}}
							className="w-full dark:!border-[#3a3a43] dark:!bg-[var(--color-menu-surface)]"
							autoFocus
						/>
					</div>
					{/* Only the options scroll, so the search box and Manage Tags stay reachable. */}
					<div className="min-h-0 flex-1 overflow-y-auto py-1.5">
						{left.map((tag) => (
							<div key={tag.id} className="flex items-center px-4 py-1">
								<button
									type="button"
									onClick={() => onAdd(tag)}
									className={`${PILL} cursor-pointer transition-colors hover:bg-action-button hover:text-on-button`}
								>
									<Text text={`+ ${tag.name}`} />
								</button>
							</div>
						))}
						{offerCreate ? (
							<button
								type="button"
								disabled={creating}
								onClick={() => void create()}
								className="flex w-full items-center gap-1 bg-[var(--color-surface-text-edit)] px-3 dark:bg-[#232a35] py-1 text-left text-sm text-[#3172c6] transition-colors enabled:hover:text-[#0a95ff] disabled:text-[#8d9096] dark:text-[#589bf2] dark:enabled:hover:text-[#80bfff] dark:disabled:text-[#8a8a94]"
							>
								<Icon name={IconName.AddPlus} className="h-6 w-6 shrink-0" />
								<span className="min-w-0 truncate">
									{query.trim()} (Create Tag- Max. 25 Characters)
								</span>
							</button>
						) : null}
						{left.length === 0 && !offerCreate ? (
							// The animated "Empty Tag" placeholder, with the text under it. Its animation is CSS inside
							// the SVG, so it plays only when loaded as an image.
							<div className="flex flex-col items-center gap-2 px-4 py-6 text-center text-xs leading-[18px] text-[#5a5e64] dark:text-[#b8b8c1]">
								{/* Plain <img>s: static, fixed-size design illustrations. */}
								{/* eslint-disable-next-line @next/next/no-img-element */}
								<img
									src="/empty-state/tags-light.svg"
									alt=""
									aria-hidden
									width={135}
									height={122}
									className="dark:hidden"
								/>
								{/* eslint-disable-next-line @next/next/no-img-element */}
								<img
									src="/empty-state/tags-dark.svg"
									alt=""
									aria-hidden
									width={135}
									height={122}
									className="hidden dark:block"
								/>
								<p>
									{options.length === 0
										? 'No tags were created.'
										: 'No additional tags were created.'}
									<br />
									Create a new tag in the field above.
								</p>
							</div>
						) : null}
					</div>
					{error != null ? (
						<p
							role="alert"
							className="px-3 pb-2 text-sm text-[#d92b48] dark:text-[#fb6262]"
						>
							{error}
						</p>
					) : null}
					<a
						href="/settings/tags"
						target="_blank"
						rel="noopener noreferrer"
						className="flex items-center gap-1 border-t border-[#e9eaea] px-3 py-2 text-sm text-[#3172c6] transition-colors hover:bg-[var(--color-surface-text-edit)] hover:text-[#0a95ff] dark:border-[#3a3a43] dark:hover:bg-[#232a35] dark:text-[#589bf2] dark:hover:text-[#80bfff]"
					>
						<Icon name={IconName.Tag} className="h-6 w-6 shrink-0" />
						Manage Tags
						<Icon name={IconName.GoToLink} className="h-6 w-6 shrink-0" />
					</a>
				</div>
			)}
		</Popover>
	);
};
