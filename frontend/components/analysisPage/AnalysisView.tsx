// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import { TextInput, Textarea } from '@/common/Input';
import { useCallback, useEffect, useState } from 'react';
import { useSearchParams } from 'next/navigation';

import { Button, SelectButton } from '@/common/Button';
import { EmptyState } from '@/common/EmptyState';
import { Size, ButtonTheme, SelectButtonTheme } from '@/enums/button';
import { EmptyStateVariant } from '@/enums/emptyState';
import { Icon, IconName } from '@/common/icons';
import { InfiniteScroll } from '@/common/InfiniteScroll';
import { PopoverMenu } from '@/common/PopoverMenu';
import { InputsSearch } from '@/common/InputsSearch';
import { SkeletonCard } from '@/common/Skeleton';
import { ConfirmModal, ModalCreateNewItem } from '@/common/modal';
import { SqlBlock, SqlEditor } from '@/common/SqlBlock';
import { Text } from '@/common/Text';
import { TextVariant } from '@/enums/text';
import { analyses } from '@/api/analyses';
import { pqlAnalyses } from '@/api/pqlAnalyses';
import { useDebouncedValue } from '@/hooks/useDebouncedValue';
import { DEFAULT_PAGE_SIZE, useInfiniteList } from '@/hooks/useInfiniteList';

export type AnalysisViewProps = {
	/** The `custom_analysis_enabled` flag: SQL analyses. */
	customAnalysisEnabled: boolean;
	/** The `kumo_prediction_enabled` flag: PQL analyses. */
	pqlAnalysisEnabled: boolean;
};

type AnalysisMode = 'sql' | 'pql';

// Normalized item so the SQL and PQL variants share one rendering/edit path.
type AnalysisItem = {
	id: string;
	name: string;
	description: string;
	code: string;
};

const FIELD_LABEL_CLASSNAME = 'mb-1.5 block text-sm font-semibold text-heading';

const MODE_LABEL: Record<AnalysisMode, string> = { sql: 'SQL', pql: 'PQL' };
const SKELETON_CARD_HEIGHT = 184;
const SKELETON_CARD_GAP = 16;
const LOADING_AREA_RESERVED_HEIGHT = 112;
const MAX_LOADING_SKELETON_COUNT = 4;

const getLoadingSkeletonCount = () =>
	Math.max(
		1,
		Math.min(
			MAX_LOADING_SKELETON_COUNT,
			Math.floor(
				(window.innerHeight - LOADING_AREA_RESERVED_HEIGHT + SKELETON_CARD_GAP) /
					(SKELETON_CARD_HEIGHT + SKELETON_CARD_GAP),
			),
		),
	);

export const AnalysisView = ({ customAnalysisEnabled, pqlAnalysisEnabled }: AnalysisViewProps) => {
	const searchParams = useSearchParams();
	const focusId = searchParams.get('focus');
	// With only one kind on there is only one mode, whatever the URL asks for.
	const urlMode: AnalysisMode = !customAnalysisEnabled
		? 'pql'
		: !pqlAnalysisEnabled
			? 'sql'
			: searchParams.get('mode') === 'pql'
				? 'pql'
				: 'sql';
	const [tabOverride, setTabOverride] = useState<AnalysisMode | null>(null);
	const [focusSeen, setFocusSeen] = useState<string | null>(null);
	if (focusId !== focusSeen) {
		setFocusSeen(focusId);
		setTabOverride(null);
	}
	// A remembered tab only applies while both kinds are on. Otherwise the
	// override can keep loading PQL after that flag was turned off.
	const bothEnabled = customAnalysisEnabled && pqlAnalysisEnabled;
	const mode: AnalysisMode = bothEnabled ? (tabOverride ?? urlMode) : urlMode;
	const setMode = (next: AnalysisMode) => setTabOverride(next);
	const [searchQuery, setSearchQuery] = useState('');
	const debouncedSearchQuery = useDebouncedValue(searchQuery.trim(), 1000);
	const [hasLoaded, setHasLoaded] = useState(false);
	const [loadingSkeletonCount, setLoadingSkeletonCount] = useState(3);

	const [modalOpen, setModalOpen] = useState(false);
	const [editingId, setEditingId] = useState<string | null>(null);
	const [name, setName] = useState('');
	const [description, setDescription] = useState('');
	const [code, setCode] = useState('');
	const [submitting, setSubmitting] = useState(false);
	const [submitError, setSubmitError] = useState<string | null>(null);
	const [validating, setValidating] = useState(false);
	const [validationMessage, setValidationMessage] = useState<string | null>(null);
	// SQL requires an explicit validation pass before saving; PQL does not
	// (it is validated against the prediction graph at predict time).
	const [sqlValidated, setSqlValidated] = useState(false);

	const [deletingItem, setDeletingItem] = useState<AnalysisItem | null>(null);
	const [deleting, setDeleting] = useState(false);
	const [deleteError, setDeleteError] = useState<string | null>(null);

	const isEditing = editingId !== null;
	const isPql = mode === 'pql';

	useEffect(() => {
		const updateLoadingSkeletonCount = () => setLoadingSkeletonCount(getLoadingSkeletonCount());

		updateLoadingSkeletonCount();
		window.addEventListener('resize', updateLoadingSkeletonCount);

		return () => window.removeEventListener('resize', updateLoadingSkeletonCount);
	}, []);

	const fetchAnalysesPage = useCallback(
		async (skip: number, limit: number) => {
			const params = {
				...(debouncedSearchQuery ? { query: debouncedSearchQuery } : {}),
				skip,
				limit,
			};
			if (isPql) {
				const res = await pqlAnalyses.list(params);
				if (res.error) return { error: res.message ?? 'Failed to load PQL analyses' };
				setHasLoaded(true);
				return {
					items: (res.data ?? []).map((a) => ({
						id: a.id,
						name: a.name,
						description: a.description,
						code: a.pql,
					})),
					total: res.total ?? 0,
				};
			}
			const res = await analyses.list(params);
			if (res.error) return { error: res.message ?? 'Failed to load custom analyses' };
			setHasLoaded(true);
			return {
				items: (res.data ?? []).map((a) => ({
					id: a.id,
					name: a.name,
					description: a.description,
					code: a.sql,
				})),
				total: res.total ?? 0,
			};
		},
		[debouncedSearchQuery, isPql],
	);

	const {
		items,
		setItems,
		isLoading: loading,
		isLoadingMore,
		error,
		hasMore,
		loadMore,
		reload,
	} = useInfiniteList(fetchAnalysesPage, {
		pageSize: DEFAULT_PAGE_SIZE,
		itemKey: (item) => item.id,
	});

	useEffect(() => {
		// `error` stops this as it stops `InfiniteScroll`'s sentinel: a failed
		// page leaves `hasMore` true and clears `isLoadingMore`, and `loadMore`
		// clears the error before retrying, so without the guard a server that
		// keeps failing is retried in a loop. The Retry control owns that.
		if (focusId == null || loading || isLoadingMore || !hasMore || error != null) return;
		if (items.some((item) => item.id === focusId)) return;
		loadMore();
	}, [focusId, items, loading, isLoadingMore, hasMore, error, loadMore]);

	useEffect(() => {
		if (focusId == null || loading) return;
		document
			.getElementById(`analysis-${focusId}`)
			?.scrollIntoView({ block: 'center', behavior: 'smooth' });
	}, [focusId, items, loading]);

	const openCreateModal = () => {
		setEditingId(null);
		setName('');
		setDescription('');
		setCode('');
		setSubmitError(null);
		setValidationMessage(null);
		setSqlValidated(false);
		setModalOpen(true);
	};

	const openEditModal = (item: AnalysisItem) => {
		setEditingId(item.id);
		setName(item.name);
		setDescription(item.description);
		setCode(item.code);
		setSubmitError(null);
		setValidationMessage(null);
		setSqlValidated(true);
		setModalOpen(true);
	};

	const handleCodeChange = (value: string) => {
		setCode(value);
		setSqlValidated(false);
		setValidationMessage(null);
	};

	const handleClose = () => {
		if (submitting || validating) return;
		setModalOpen(false);
		setSubmitError(null);
		setValidationMessage(null);
		setSqlValidated(false);
	};

	const openDeleteModal = (item: AnalysisItem) => {
		setDeletingItem(item);
		setDeleteError(null);
	};

	const handleDeleteClose = () => {
		if (deleting) return;
		setDeletingItem(null);
		setDeleteError(null);
	};

	const handleDeleteConfirm = async () => {
		if (deletingItem == null) return;
		setDeleting(true);
		const res = isPql
			? await pqlAnalyses.delete(deletingItem.id)
			: await analyses.delete(deletingItem.id);
		setDeleting(false);
		if (res.error) {
			setDeleteError(res.message ?? `Failed to delete ${MODE_LABEL[mode]} analysis`);
			return;
		}
		// Not a client-side filter: the next page is read from the count of
		// rows fetched so far, and the delete shifted every later row up one,
		// so one analysis would never be read at all.
		reload();
		setDeletingItem(null);
	};

	const trimmedName = name.trim();
	const trimmedDescription = description.trim();
	const trimmedCode = code.trim();

	const canSubmit =
		!submitting &&
		trimmedName.length > 0 &&
		trimmedDescription.length > 0 &&
		trimmedCode.length > 0 &&
		// PQL has no client-side validation gate; SQL must be validated first.
		(isPql || sqlValidated);

	const handleValidateSql = async () => {
		if (trimmedCode.length === 0) return;
		setValidating(true);
		setValidationMessage(null);
		setSqlValidated(false);
		const res = await analyses.validate(trimmedCode);
		setValidating(false);
		if (res.error) {
			setValidationMessage(res.message ?? 'SQL validation failed');
			return;
		}
		const isValid = res.data.valid === true;
		setSqlValidated(isValid);
		setValidationMessage(isValid ? 'SQL is valid.' : 'SQL validation failed');
	};

	const handleSubmit = async () => {
		if (!canSubmit) return;
		setSubmitting(true);
		setSubmitError(null);

		let savedItem: AnalysisItem | null = null;
		let failure: string | null = null;

		if (isPql) {
			const payload = {
				name: trimmedName,
				description: trimmedDescription,
				pql: trimmedCode,
			};
			const res =
				editingId !== null
					? await pqlAnalyses.update(editingId, payload)
					: await pqlAnalyses.create(payload);
			if (res.error) {
				failure = res.message ?? null;
			} else {
				savedItem = {
					id: res.data.id,
					name: res.data.name,
					description: res.data.description,
					code: res.data.pql,
				};
			}
		} else {
			const payload = {
				name: trimmedName,
				description: trimmedDescription,
				sql: trimmedCode,
			};
			const res =
				editingId !== null
					? await analyses.update(editingId, payload)
					: await analyses.create(payload);
			if (res.error) {
				failure = res.message ?? null;
			} else {
				savedItem = {
					id: res.data.id,
					name: res.data.name,
					description: res.data.description,
					code: res.data.sql,
				};
			}
		}

		setSubmitting(false);

		if (savedItem === null) {
			setSubmitError(
				failure ??
					(editingId !== null
						? `Failed to update ${MODE_LABEL[mode]} analysis`
						: `Failed to create ${MODE_LABEL[mode]} analysis`),
			);
			return;
		}

		const saved = savedItem;
		// A create and a rename both move rows in the server's name order,
		// which leaves the next page read from a window that no longer lines
		// up with what is held. An edit that keeps the name cannot reorder
		// anything, so it patches the card in place.
		const renamed = items.some((a) => a.id === editingId && a.name !== saved.name);
		if (editingId === null || renamed) {
			reload();
		} else {
			setItems((prev) => prev.map((a) => (a.id === editingId ? saved : a)));
		}
		setModalOpen(false);
	};

	return (
		<div className="flex h-full w-full flex-col bg-surface-default dark:bg-[#0b0b0d]">
			<header className="flex items-center gap-3 border-b border-zinc-200 px-6 py-4 dark:border-zinc-800">
				<Icon name={IconName.ChartBar} className="h-6 w-6 text-body" />
				<h1 className="text-xl font-semibold text-heading">
					{isPql ? 'PQL Analyses' : 'Custom Analyses'}
				</h1>
				{customAnalysisEnabled && pqlAnalysisEnabled && (
					<div className="ml-4 flex items-center gap-1 rounded-lg bg-zinc-100 p-1 dark:bg-zinc-800">
						<SelectButton
							theme={SelectButtonTheme.Switcher}
							selected={mode === 'sql'}
							onClick={() => setMode('sql')}
						>
							SQL
						</SelectButton>
						<SelectButton
							theme={SelectButtonTheme.Switcher}
							selected={mode === 'pql'}
							onClick={() => setMode('pql')}
						>
							PQL
						</SelectButton>
					</div>
				)}
				<div className="ml-auto">
					<Button
						theme={ButtonTheme.Primary}
						size={Size.REGULAR}
						onClick={openCreateModal}
						iconPosition="left"
						shadow
					>
						<Icon name={IconName.Plus} className="h-6 w-6" />
						Create New {MODE_LABEL[mode]} Analysis
					</Button>
				</div>
			</header>

			<InfiniteScroll
				className="flex-1 px-6 py-6"
				onLoadMore={loadMore}
				isLoading={isLoadingMore}
				hasMore={hasMore}
				error={items.length > 0 ? error : null}
			>
				{hasLoaded && (
					<InputsSearch
						value={searchQuery}
						onChange={setSearchQuery}
						placeholder={`Search ${MODE_LABEL[mode]} Analyses…`}
						aria-label={`Search ${MODE_LABEL[mode]} analyses`}
						className="mb-6 w-full"
					/>
				)}

				{loading && (
					<div
						className="flex min-h-[calc(100dvh-7rem)] flex-col gap-4"
						role="status"
						aria-label={`Loading ${MODE_LABEL[mode]} analyses`}
					>
						{Array.from({ length: loadingSkeletonCount }).map((_, index) => (
							<SkeletonCard key={index} rows={4} />
						))}
					</div>
				)}

				{!loading && error != null && items.length === 0 && (
					<div className="mx-auto max-w-lg rounded-2xl border border-error-bg bg-surface-default/90 px-8 py-10 text-center shadow-xl shadow-error-bg dark:border-error-bg dark:bg-zinc-950/80 dark:shadow-none">
						<h2 className="text-xl font-semibold text-error-text">
							Couldn&apos;t load {MODE_LABEL[mode]} analyses
						</h2>
						<pre className="mt-4 max-w-full overflow-x-auto rounded-lg border border-error-bg bg-error-bg p-3 text-left text-xs text-error-text dark:border-error-bg dark:bg-error-bg">
							{error}
						</pre>
						{/* `reload`, not `loadMore`: a failed first page leaves
						    nothing fetched, so `loadMore` sees the list as ended
						    and returns without asking for anything. */}
						<div className="mt-4 flex justify-center">
							<Button
								theme={ButtonTheme.Secondary}
								size={Size.SMALL}
								type="button"
								onClick={reload}
							>
								Retry
							</Button>
						</div>
					</div>
				)}

				{!loading && error == null && items.length === 0 && (
					<EmptyState
						variant={EmptyStateVariant.Borderless}
						title={
							debouncedSearchQuery
								? `No ${MODE_LABEL[mode]} Analyses Match Your Search`
								: `No ${MODE_LABEL[mode]} Analyses Created Yet`
						}
					/>
				)}

				{!loading && items.length > 0 && (
					<ul className="flex flex-col gap-4">
						{items.map((a) => (
							<li
								key={a.id}
								id={`analysis-${a.id}`}
								className={`rounded-2xl border bg-surface-default p-5 shadow-sm dark:bg-zinc-900 ${
									a.id === focusId
										? 'border-action ring-2 ring-action/30 dark:border-action'
										: 'border-zinc-200 dark:border-zinc-800'
								}`}
							>
								<div className="flex items-start justify-between gap-3">
									<div className="flex min-w-0 flex-1 items-center gap-2">
										<Icon
											name={IconName.ChartBar}
											className="h-6 w-6 shrink-0 text-body"
										/>
										<Text
											as="h2"
											text={a.name}
											variant={TextVariant.CardTitle}
											fill
										/>
									</div>
									<PopoverMenu
										className="shrink-0"
										items={[
											{
												label: 'Edit',
												icon: (
													<Icon
														name={IconName.Pencil}
														className="h-6 w-6"
													/>
												),
												onClick: () => openEditModal(a),
											},
											{
												label: 'Delete',
												icon: (
													<Icon
														name={IconName.Trash}
														className="h-6 w-6"
													/>
												),
												onClick: () => openDeleteModal(a),
												danger: true,
											},
										]}
										trigger={({ toggle }) => (
											<Button
												theme={ButtonTheme.IconNeutral}
												size={Size.SMALL}
												iconOnly
												type="button"
												onClick={toggle}
												aria-label={`Actions for ${a.name}`}
											>
												<Icon
													name={IconName.DotsVertical}
													className="h-6 w-6"
												/>
											</Button>
										)}
									/>
								</div>
								{a.description.trim() !== '' && (
									<div className="mt-2">
										<Text
											as="p"
											text={a.description}
											lines={3}
											variant={TextVariant.Body}
										/>
									</div>
								)}
								{a.code.trim() !== '' && (
									<SqlBlock
										sql={a.code}
										label={MODE_LABEL[mode]}
										className="mt-4"
									/>
								)}
							</li>
						))}
					</ul>
				)}
			</InfiniteScroll>

			<ModalCreateNewItem
				open={modalOpen}
				onClose={handleClose}
				title={
					isEditing
						? `Edit ${MODE_LABEL[mode]} Analysis`
						: `Create New ${MODE_LABEL[mode]} Analysis`
				}
				submitLabel={submitting ? 'Saving…' : 'Save'}
				onSubmit={handleSubmit}
				canSubmit={canSubmit}
				secondaryAction={
					isPql
						? undefined
						: {
								label: validating ? 'Validating…' : 'Validate SQL',
								onClick: handleValidateSql,
								disabled: trimmedCode.length === 0 || validating,
							}
				}
			>
				<div>
					<label className={FIELD_LABEL_CLASSNAME}>Name</label>
					<TextInput
						type="text"
						value={name}
						onChange={(e) => setName(e.target.value)}
						placeholder={`${MODE_LABEL[mode]} Analysis Name`}
					/>
				</div>

				<div>
					<label className={FIELD_LABEL_CLASSNAME}>Description</label>
					<Textarea
						value={description}
						onChange={(e) => setDescription(e.target.value)}
						placeholder="Add Short Description"
						rows={3}
					/>
				</div>

				<div>
					<SqlEditor
						value={code}
						onChange={handleCodeChange}
						label={MODE_LABEL[mode]}
						placeholder={isPql ? 'PREDICT ...' : 'SELECT ...'}
					/>
				</div>

				{validationMessage != null && (
					<p className="rounded-lg border border-zinc-200 bg-zinc-50 px-3 py-2 text-sm text-body dark:border-zinc-700 dark:bg-zinc-900/60">
						{validationMessage}
					</p>
				)}

				{submitError != null && (
					<p className="rounded-lg border border-error-bg bg-error-bg px-3 py-2 text-sm text-error-text dark:border-error-bg dark:bg-error-bg">
						{submitError}
					</p>
				)}
			</ModalCreateNewItem>

			<ConfirmModal
				open={deletingItem !== null}
				onCancel={handleDeleteClose}
				onConfirm={handleDeleteConfirm}
				title={`Delete ${MODE_LABEL[mode]} Analysis`}
				message={
					<>
						Are you sure you want to delete <strong>{deletingItem?.name}</strong>? This
						action cannot be undone.
					</>
				}
				confirming={deleting}
				error={deleteError}
			/>
		</div>
	);
};
