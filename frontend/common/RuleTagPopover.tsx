// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import Link from 'next/link';
import { useState } from 'react';
import { useQuery, useQueryClient } from '@tanstack/react-query';

import { tagsApi } from '@/api/tags';
import { Button } from '@/common/Button';
import { Hint } from '@/common/Hint';
import { InfoHint } from '@/common/InfoHint';
import { Icon, IconName } from '@/common/icons';
import { Tag } from '@/common/Tag';
import { Popover } from '@/common/Popover';
import { InputsSearch } from '@/common/InputsSearch';
import { TextInput } from '@/common/Input';
import { SkeletonBlock } from '@/common/Skeleton';
import { MAX_TAG_NAME_LENGTH } from '@/constants/tags';
import { ButtonTheme, Size } from '@/enums/button';
import { SkeletonVariant } from '@/enums/skeleton';
import { addTagToVocabulary, tagQueries } from '@/lib/queries/tags';
import type { RuleTagDraft } from '@/types/rules';
import type { TagChip } from '@/types/tags';

export type RuleTagPopoverProps = {
	/** How many items the rule would tag. */
	itemsCount: number;
	/**
	 * How many the search matched in all, when that is more than the rule can
	 * reach. Omitted — or equal to `itemsCount` — when the two are the same.
	 *
	 * They come apart for two reasons, and this panel is where a person agrees
	 * to both: the list a rule replays is capped at `GLOBAL_SEARCH_LIST_LIMIT`
	 * while the count behind the tabs is not, and a Database, a Schema or an
	 * analysis cannot carry a tag however well it matched.
	 */
	matchedCount?: number;
	/** How many results the list in hand holds, before untaggable kinds are dropped. Lets the panel tell the cap from the untaggable kinds. */
	listedCount?: number;
	/**
	 * Saves the finished rule, and resolves to what went wrong or to null when
	 * it went through.
	 *
	 * The panel holds only the two halves a person fills in — the search a rule
	 * replays belongs to the screen the panel was opened from, so that screen
	 * completes the payload and owns the write. Required rather than optional so
	 * that a caller cannot mount a form whose Apply button silently does
	 * nothing.
	 */
	onSubmit: (rule: RuleTagDraft) => Promise<string | null>;
	/** Called when the panel navigates away, so its opener can close too. */
	onNavigate?: () => void;
	/** Told whether the panel is showing, so its opener can hold still behind it. */
	onOpenChange?: (open: boolean) => void;
	/**
	 * Why a rule cannot be saved from this search, when that is so. The button
	 * stays in place but disabled, with the reason in a tooltip, rather than
	 * vanishing and leaving a person to wonder where it went.
	 */
	disabledReason?: string;
};

const byName = (left: TagChip, right: TagChip): number =>
	left.name.toLowerCase().localeCompare(right.name.toLowerCase());

/** Placeholder chips, at tag-name widths so the box looks like what replaces it. */
const SKELETON_TAG_WIDTHS = ['w-20', 'w-16', 'w-24', 'w-14', 'w-20'];

type RuleTagFormProps = Pick<
	RuleTagPopoverProps,
	'itemsCount' | 'matchedCount' | 'listedCount' | 'onSubmit' | 'onNavigate'
> & {
	/** Dismisses the panel this form fills. */
	onDone: () => void;
};

/**
 * What the rule will label, in the one number that matters: how many items it can tag.
 *
 * The rest of the search never shows as a second number. When some results are
 * left out, the reason sits behind an "i" instead, because the two causes read
 * differently: a result cap is something a person can search their way around,
 * an untaggable kind (a Database, a Schema, an analysis) is not.
 */
const taggableLabel = (count: number): string =>
	`${count} taggable ${count === 1 ? 'item' : 'items'}`;

const RULE_HINT = [
	'All search results will be labelled with the selected tags. Future items that match the search will be tagged automatically as well.',
	'To manage or delete the rule, use the link below or go to Settings → Rules.',
];

const ruleHint = (skipped: string | null): string[] =>
	skipped ? [...RULE_HINT, skipped] : RULE_HINT;

const skippedHint = (
	count: number,
	matched: number | undefined,
	listed: number | undefined,
): string | null => {
	const total = matched ?? count;
	if (total <= count) return null;
	const capped = listed != null ? Math.max(matched ? matched - listed : 0, 0) : 0;
	const untaggable = total - count - capped;
	const parts: string[] = [];
	if (untaggable > 0) {
		parts.push(
			`${untaggable} of the ${total} results can't carry tags (Databases, Schemas and analyses can't), so the rule skips ${untaggable === 1 ? 'it' : 'them'}.`,
		);
	}
	if (capped > 0) {
		parts.push(
			`The rule only reaches the first ${listed} results; narrow the search to include the other ${capped}.`,
		);
	}
	return parts.join(' ');
};

/**
 * The rule being built.
 *
 * Split from the panel so that it is mounted only while the panel is open,
 * which is what discards a half-filled rule on dismissal — there is no reset
 * to write. Only the half-filled rule goes: the tags it offers live in the
 * shared cache and outlast the mounting.
 */
const RuleTagForm = ({
	itemsCount,
	matchedCount,
	listedCount,
	onSubmit,
	onNavigate,
	onDone,
}: RuleTagFormProps) => {
	const queryClient = useQueryClient();
	const skipped = skippedHint(itemsCount, matchedCount, listedCount);
	const [selected, setSelected] = useState<TagChip[]>([]);
	const [search, setSearch] = useState('');
	const [name, setName] = useState('');
	const [creating, setCreating] = useState(false);
	const [saving, setSaving] = useState(false);
	const [writeError, setWriteError] = useState<string | null>(null);

	// The vocabulary the rest of the app is already holding, rather than a read
	// of this panel's own: the layout has usually finished it before anyone
	// reaches the button, so the panel opens on the tags instead of on the
	// skeleton below.
	const {
		data: options = [],
		isPending: loading,
		error: loadError,
	} = useQuery(tagQueries.vocabulary());
	// One box for both: a panel that couldn't read the tags and one whose write
	// was refused each have a single thing to say. Both can hold at once — a
	// failed read leaves `offerCreate` open, since a vocabulary that never
	// arrived matches nothing — and the refused write is then the newer of the
	// two, so it is the one shown.
	const error = writeError ?? loadError?.message ?? null;

	const trimmedSearch = search.trim();
	const selectedIds = new Set(selected.map((tag) => tag.id));
	const unselected = options.filter((tag) => !selectedIds.has(tag.id));
	const matches = unselected.filter((tag) =>
		tag.name.toLowerCase().includes(trimmedSearch.toLowerCase()),
	);
	// Offered only when nothing existing matches, so the row cannot compete with
	// picking a tag that is already there.
	const offerCreate =
		!loading &&
		trimmedSearch !== '' &&
		trimmedSearch.length <= MAX_TAG_NAME_LENGTH &&
		!options.some((tag) => tag.name.toLowerCase() === trimmedSearch.toLowerCase());
	// A rule with no tags applies nothing, so both halves are required.
	const canSubmit = name.trim() !== '' && selected.length > 0 && !saving;

	const handleCreateTag = async () => {
		if (!offerCreate || creating) return;
		setCreating(true);
		const response = await tagsApi.create({ name: trimmedSearch });
		setCreating(false);

		if (response.error) {
			setWriteError(response.message ?? 'Failed to create tag.');
			return;
		}
		const created = response.data;
		if (created == null) return;

		setWriteError(null);
		// Written into the shared vocabulary, not into a list of this panel's
		// own: a tag made here exists for every picker in the app, and putting
		// it there saves re-reading the whole list to learn about it.
		await addTagToVocabulary(queryClient, { id: created.id, name: created.name });
		setSelected((prev) => [...prev, { id: created.id, name: created.name }].sort(byName));
		setSearch('');
	};

	/**
	 * The panel closes only once the rule is saved.
	 *
	 * A failed save leaves the form standing with what was typed in it, because
	 * that is the only copy of it — the form is unmounted on dismissal, so
	 * closing first and reporting the failure elsewhere would ask someone to
	 * fill the whole rule in again.
	 */
	const handleApply = async () => {
		if (!canSubmit) return;
		setSaving(true);
		const message = await onSubmit({ name: name.trim(), tags: selected });

		if (message !== null) {
			setWriteError(message);
			setSaving(false);
			return;
		}
		onDone();
	};

	return (
		<>
			<div className="flex items-center gap-2 border-b border-divider px-4 py-3">
				<Icon
					name={IconName.Lightning}
					className="h-6 w-6 shrink-0 self-center text-body"
				/>
				<h3 className="text-sm font-semibold text-heading">Create a New Rule Based Tag</h3>
				<span className="text-xs text-secondary">{taggableLabel(itemsCount)}</span>
				<InfoHint hint={ruleHint(skipped)} />
			</div>

			<div className="space-y-4 bg-surface-system p-4">
				<div>
					<div className="mb-1.5 flex items-center gap-2">
						<Icon
							name={IconName.Lightning}
							className="h-6 w-6 shrink-0 text-secondary"
						/>
						<label htmlFor="rule-name" className="text-sm font-semibold text-heading">
							Rule Name
						</label>
						<InfoHint hint="Every item this search matches is labelled with these tags, and so is every item that matches it later." />
					</div>
					<TextInput
						id="rule-name"
						type="text"
						value={name}
						onChange={(event) => setName(event.target.value)}
						placeholder="Name This Rule and Save It!"
						autoFocus
					/>
				</div>

				<div>
					<p className="mb-1.5 flex items-center gap-2 text-sm font-semibold text-heading">
						<Icon name={IconName.Tag} className="h-6 w-6 shrink-0 text-secondary" />
						Add Tag/s…
					</p>

					{selected.length > 0 ? (
						<ul className="mb-2 flex max-h-[84px] flex-wrap gap-2 overflow-y-auto [scrollbar-gutter:stable]">
							{selected.map((tag) => (
								<li key={tag.id}>
									<Tag
										outline
										label={tag.name}
										onRemove={() =>
											setSelected((prev) =>
												prev.filter((item) => item.id !== tag.id),
											)
										}
									/>
								</li>
							))}
						</ul>
					) : null}

					<div className="space-y-3">
						<InputsSearch
							value={search}
							onChange={setSearch}
							placeholder="Select or Search to Add a Tag…"
							aria-label="Search tags"
							className="w-full"
						/>
						{/* Fixed rather than fitted: the panel hangs off its trigger, so a
						    box that resizes when the tags arrive — or when a search
						    narrows the list — would make the whole panel jump. Long tag
						    lists scroll in here, with the scrollbar's gutter always
						    reserved so the chips do not shift when it appears. */}
						<div className="h-[120px] overflow-y-auto rounded-lg p-2 [scrollbar-gutter:stable]">
							{loading ? (
								<div className="flex flex-wrap gap-2" role="status">
									{SKELETON_TAG_WIDTHS.map((width, index) => (
										<SkeletonBlock
											key={index}
											variant={SkeletonVariant.CIRCLE}
											className={`h-[26px] ${width}`}
										/>
									))}
									<span className="sr-only">Loading tags</span>
								</div>
							) : matches.length > 0 ? (
								<ul className="flex flex-wrap gap-2">
									{matches.map((tag) => (
										<li key={tag.id}>
											<Tag
												outline
												label={tag.name}
												onClick={() =>
													setSelected((prev) =>
														[...prev, tag].sort(byName),
													)
												}
											/>
										</li>
									))}
								</ul>
							) : offerCreate ? (
								<button
									type="button"
									onClick={() => {
										void handleCreateTag();
									}}
									disabled={creating}
									className="flex w-full cursor-pointer items-center gap-2 rounded-md px-2 py-1.5 text-left text-sm text-action-fill transition-colors hover:bg-action-light-hover disabled:cursor-default disabled:opacity-60 dark:text-action-text dark:hover:bg-action-light-hover"
								>
									<Icon name={IconName.Plus} className="h-6 w-6 shrink-0" />
									{`${trimmedSearch} (Create Tag - Max. ${MAX_TAG_NAME_LENGTH})`}
								</button>
							) : (
								<p className="px-2 text-xs text-secondary">
									{options.length === 0
										? 'No tags exist yet'
										: unselected.length === 0
											? 'Every tag is already selected'
											: 'No tag matches this search'}
								</p>
							)}
						</div>
					</div>
				</div>

				{error !== null ? (
					<div className="rounded-lg border border-error-bg bg-error-bg px-3 py-2 text-xs text-error-text dark:border-error-bg dark:bg-error-bg">
						{error}
					</div>
				) : null}
			</div>

			<div className="flex items-center justify-between gap-3 border-t border-divider px-4 py-3">
				<Link
					href="/settings/rules"
					onClick={onNavigate}
					className="inline-flex items-center gap-1.5 text-sm text-link no-underline transition-colors hover:text-link-hover"
				>
					<Icon name={IconName.Tag} className="h-6 w-6 shrink-0" />
					Manage Rule Based Tags
				</Link>
				<Button
					theme={ButtonTheme.Primary}
					size={Size.REGULAR}
					type="button"
					disabled={!canSubmit}
					loading={saving}
					onClick={() => {
						void handleApply();
					}}
				>
					{saving ? 'Creating…' : 'Create'}
				</Button>
			</div>
		</>
	);
};

/**
 * The "Create a Ruled Tag" button and the panel it opens under itself.
 *
 * A panel rather than a dialog because the search it builds a rule from stays
 * on screen behind it — the results are the rule's subject, and covering them
 * with a modal would hide what is about to be tagged.
 */
export const RuleTagPopover = ({
	itemsCount,
	matchedCount,
	listedCount,
	onSubmit,
	onNavigate,
	onOpenChange,
	disabledReason,
}: RuleTagPopoverProps) =>
	disabledReason !== undefined ? (
		<Hint text={disabledReason}>
			{/* A disabled button swallows pointer events, so the tooltip hangs off this wrapper. */}
			<span
				tabIndex={0}
				role="group"
				aria-label={`Create a Ruled Tag (unavailable): ${disabledReason}`}
				className="inline-flex shrink-0 rounded-lg focus-visible:outline-2 focus-visible:outline-[var(--color-action)]"
			>
				<Button
					theme={ButtonTheme.Primary}
					size={Size.REGULAR}
					type="button"
					disabled
					iconPosition="left"
				>
					<Icon name={IconName.Lightning} className="h-6 w-6" />
					Create a Ruled Tag
				</Button>
			</span>
		</Hint>
	) : (
		<Popover
			onOpenChange={onOpenChange}
			panelClassName="w-[480px] max-w-[calc(100vw-2rem)] max-h-[calc(100vh-8rem)] overflow-y-auto"
			trigger={({ toggle }) => (
				<Button
					theme={ButtonTheme.Primary}
					size={Size.REGULAR}
					type="button"
					onClick={toggle}
					iconPosition="left"
				>
					<Icon name={IconName.Lightning} className="h-6 w-6" />
					Create a Ruled Tag
				</Button>
			)}
		>
			{({ close }) => (
				<RuleTagForm
					itemsCount={itemsCount}
					matchedCount={matchedCount}
					listedCount={listedCount}
					onSubmit={onSubmit}
					onNavigate={onNavigate}
					onDone={close}
				/>
			)}
		</Popover>
	);
