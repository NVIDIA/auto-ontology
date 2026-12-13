// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import { TextInput, Textarea } from '@/common/Input';
import { useCallback, useEffect, useMemo, useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import { useSearchParams } from 'next/navigation';

import { Button } from '@/common/Button';
import { FilterMenu } from '@/common/FilterMenu';
import { OwnerLabel } from '@/common/OwnerLabel';
import { SortMenu, TOOLBAR_BUTTON } from '@/common/SortMenu';
import { Tabs } from '@/common/Tabs';
import { AnalysisActionsMenu } from './AnalysisActionsMenu';
import { AnalysisEmptyState } from './AnalysisEmptyState';
import { AnalysisLoadingSkeleton } from './AnalysisLoadingSkeleton';
import { AnalysisTable } from './AnalysisTable';
import { Toast } from '@/common/Toast';
import { ToastVariant } from '@/enums/toast';
import { NoResults } from '@/common/EmptyState';
import { Size, ButtonTheme } from '@/enums/button';
import { Icon, IconName } from '@/common/icons';
import { InfiniteScroll } from '@/common/InfiniteScroll';
import { InputsSearch } from '@/common/InputsSearch';
import { ConfirmModal, ModalCreateNewItem, type ModalMessage } from '@/common/modal';
import { SqlCodeCard, SqlCodeEditor } from '@/common/SqlCodeCard';
import { formatSql } from '@/lib/sql';
import { Text } from '@/common/Text';
import { PageTitle } from '@/common/PageTitle';
import { TextVariant } from '@/enums/text';
import { findOwner } from '@/lib/owners';
import { ownerQueries } from '@/lib/queries/owners';
import type { AnalysisItem } from '@/types/analysis';
import type { SortDirection } from '@/types/sortMenu';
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

type AnalysisSortKey = 'name' | 'created_by';

const SORT_OPTIONS: { key: AnalysisSortKey; label: string }[] = [
	{ key: 'name', label: 'Name' },
	{ key: 'created_by', label: 'Created By' },
];

type AuditFields = {
	owner_id?: string | null;
	created_by?: string | null;
	created?: string | null;
	modified?: string | null;
};

// A row nobody has edited shows when it was created.
const auditOf = (a: AuditFields) => ({
	ownerId: a.owner_id ?? null,
	createdBy: a.created_by ?? null,
	modified: a.modified ?? a.created ?? null,
});

// The server words a duplicate for a log; the footer says it plainly.
const friendlyFailure = (message: string | null, mode: AnalysisMode): string | null => {
	if (message == null) return null;
	if (/already uses name/i.test(message)) return 'Name Already Exists';
	if (/already used by/i.test(message))
		return `${MODE_LABEL[mode]} code is already saved as analysis`;
	return message;
};

const FIELD_LABEL_CLASSNAME = 'mb-1.5 block text-sm font-semibold text-heading';

const MODE_LABEL: Record<AnalysisMode, string> = { sql: 'SQL', pql: 'PQL' };
// Shared so an unloaded owner directory keeps one identity across renders.
const NO_OWNERS: never[] = [];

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
	const [viewMode, setViewMode] = useState<'card' | 'table'>('card');
	const [sortBy, setSortBy] = useState<AnalysisSortKey>('name');
	const [sortDirection, setSortDirection] = useState<SortDirection>('asc');
	const [ownerFilter, setOwnerFilter] = useState<string[]>([]);
	const { data: owners = NO_OWNERS } = useQuery(ownerQueries.all());
	// The server holds ids, not names, so "Created By" sends the ids in name order. It is only
	// sent for that sort: the list would otherwise start over each time the directory reloads.
	const creatorOrder = useMemo(
		() =>
			sortBy === 'created_by'
				? [...owners].sort((a, b) => a.name.localeCompare(b.name)).map((owner) => owner.id)
				: undefined,
		[owners, sortBy],
	);
	const ownerOptions = useMemo(
		() =>
			owners
				// Only a person creates an analysis, so groups are not offered.
				.filter((owner) => owner.kind === 'user')
				.map((owner) => ({ value: owner.id, label: owner.name, owner }))
				.sort((a, b) => a.label.localeCompare(b.label)),
		[owners],
	);

	const [modalOpen, setModalOpen] = useState(false);
	const [editingId, setEditingId] = useState<string | null>(null);
	const [name, setName] = useState('');
	const [description, setDescription] = useState('');
	const [code, setCode] = useState('');
	const [submitting, setSubmitting] = useState(false);
	const [submitError, setSubmitError] = useState<string | null>(null);
	const [validating, setValidating] = useState(false);
	const [validationMessage, setValidationMessage] = useState<ModalMessage | null>(null);
	// SQL requires an explicit validation pass before saving; PQL does not
	// (it is validated against the prediction graph at predict time).
	const [sqlValidated, setSqlValidated] = useState(false);

	const [createdToast, setCreatedToast] = useState<string | null>(null);
	const [deletingItem, setDeletingItem] = useState<AnalysisItem | null>(null);
	const [deleting, setDeleting] = useState(false);
	const [deleteError, setDeleteError] = useState<string | null>(null);

	const isEditing = editingId !== null;
	const isPql = mode === 'pql';

	const fetchAnalysesPage = useCallback(
		async (skip: number, limit: number) => {
			const params = {
				...(debouncedSearchQuery ? { query: debouncedSearchQuery } : {}),
				sortBy,
				creatorOrder,
				descending: sortDirection === 'desc',
				filterOwnerIds: ownerFilter,
				skip,
				limit,
			};
			if (isPql) {
				const res = await pqlAnalyses.list(params);
				if (res.error) return { error: res.message ?? 'Failed to load PQL analyses' };
				return {
					items: (res.data ?? []).map((a) => ({
						id: a.id,
						name: a.name,
						description: a.description,
						code: a.pql,
						...auditOf(a),
					})),
					total: res.total ?? 0,
				};
			}
			const res = await analyses.list(params);
			if (res.error) return { error: res.message ?? 'Failed to load custom analyses' };
			return {
				items: (res.data ?? []).map((a) => ({
					id: a.id,
					name: a.name,
					description: a.description,
					code: a.sql,
					...auditOf(a),
				})),
				total: res.total ?? 0,
			};
		},
		[debouncedSearchQuery, isPql, sortBy, creatorOrder, sortDirection, ownerFilter],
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
		setCode(isPql ? item.code : formatSql(item.code));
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
		// A SQL analysis may go without a description; a PQL one is retrieved by its question text.
		(!isPql || trimmedDescription.length > 0) &&
		trimmedCode.length > 0 &&
		// PQL has no client-side validation gate; SQL must be validated first.
		(isPql || sqlValidated);

	const handleValidateSql = async () => {
		if (trimmedCode.length === 0) return;
		// Laid out as the cards show it; only whitespace changes, so the SQL means the same.
		const formatted = formatSql(trimmedCode);
		setCode(formatted);
		setValidating(true);
		setValidationMessage(null);
		setSqlValidated(false);
		const res = await analyses.validate(formatted);
		setValidating(false);
		if (res.error) {
			setValidationMessage({ label: 'SQL Invalid:', text: res.message || undefined });
			return;
		}
		const isValid = res.data.valid === true;
		setSqlValidated(isValid);
		setValidationMessage(isValid ? 'SQL Is Valid' : { label: 'SQL Invalid' });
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
				failure = friendlyFailure(res.message ?? null, mode);
			} else {
				savedItem = {
					id: res.data.id,
					name: res.data.name,
					description: res.data.description,
					code: res.data.pql,
					...auditOf(res.data),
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
				failure = friendlyFailure(res.message ?? null, mode);
			} else {
				savedItem = {
					id: res.data.id,
					name: res.data.name,
					description: res.data.description,
					code: res.data.sql,
					...auditOf(res.data),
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
		if (editingId === null)
			setCreatedToast(`${MODE_LABEL[mode]} analysis created successfully`);
		setModalOpen(false);
	};

	return (
		<div className="flex h-full w-full flex-col bg-surface-default dark:bg-surface-system">
			<InfiniteScroll
				className="flex-1 bg-surface-system px-10 pt-10 pb-6"
				onLoadMore={loadMore}
				isLoading={isLoadingMore}
				hasMore={hasMore}
				error={items.length > 0 ? error : null}
			>
				<PageTitle icon={IconName.Analyses} className="mb-5">
					Analyses
				</PageTitle>
				<div className="mb-5 flex items-center gap-2">
					<InputsSearch
						value={searchQuery}
						onChange={setSearchQuery}
						placeholder={`Search ${MODE_LABEL[mode]} Analyses…`}
						aria-label={`Search ${MODE_LABEL[mode]} analyses`}
						className="min-w-0 flex-1"
					/>
					<div className="flex shrink-0 items-center gap-2">
						<FilterMenu
							groups={[
								{ key: 'ownerIds', label: 'Created By', options: ownerOptions },
							]}
							selected={{ ownerIds: ownerFilter }}
							onChange={(_, values) => setOwnerFilter(values)}
							onReset={() => setOwnerFilter([])}
						/>
						<SortMenu
							bordered
							options={SORT_OPTIONS}
							sortBy={sortBy}
							direction={sortDirection}
							onChange={(nextSortBy, nextDirection) => {
								setSortBy(nextSortBy);
								setSortDirection(nextDirection);
							}}
						/>
						<button
							type="button"
							onClick={() => setViewMode(viewMode === 'card' ? 'table' : 'card')}
							aria-label={
								viewMode === 'card' ? 'Switch to table view' : 'Switch to card view'
							}
							className={`inline-flex items-center justify-center transition-colors ${TOOLBAR_BUTTON}`}
						>
							<Icon
								name={viewMode === 'card' ? IconName.ViewList : IconName.ViewCard}
								className="h-6 w-6"
							/>
						</button>
						{/* Analyses are created from the SQL tab only. */}
						{!isPql && (
							<Button
								theme={ButtonTheme.Primary}
								size={Size.REGULAR}
								onClick={openCreateModal}
								iconPosition="left"
								shadow
							>
								<Icon name={IconName.Analyses} className="h-6 w-6" />
								Create New SQL Analysis
							</Button>
						)}
					</div>
				</div>

				{customAnalysisEnabled && pqlAnalysisEnabled && (
					<Tabs
						className="mb-6 border-b-4 border-divider [&_[role=tab]]:-mb-1"
						aria-label="Analysis type"
						selected={mode}
						onSelect={setMode}
						tabs={[
							{
								id: 'sql',
								label: 'SQL',
								icon: <Icon name={IconName.SystemQuery} className="h-6 w-6" />,
							},
							{
								id: 'pql',
								label: 'PQL',
								icon: <Icon name={IconName.SystemAnalysis} className="h-6 w-6" />,
							},
						]}
					/>
				)}

				{loading && (
					<AnalysisLoadingSkeleton
						view={viewMode}
						label={`Loading ${MODE_LABEL[mode]} analyses`}
					/>
				)}

				{!loading && error != null && items.length === 0 && (
					<div className="mx-auto max-w-lg rounded-2xl border border-error-bg bg-surface-default/90 px-8 py-10 text-center shadow-xl shadow-error-bg dark:border-error-bg dark:shadow-none">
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
					<div className="flex min-h-[calc(100dvh-14rem)] flex-col">
						{debouncedSearchQuery || ownerFilter.length > 0 ? (
							<NoResults
								className="flex-1"
								message={
									debouncedSearchQuery
										? `'${debouncedSearchQuery}' Analysis Not Found`
										: 'No Analyses Match The Filters'
								}
							/>
						) : (
							<AnalysisEmptyState
								title={
									isPql
										? 'No PQL Analyses Added Yet'
										: 'No SQL Analyses Created Yet'
								}
								// PQL analyses are not made from here, so its tab offers neither text nor button.
								description={
									isPql
										? undefined
										: 'Save a verified SQL query to reuse when answering questions about your data.'
								}
								onCreate={isPql ? undefined : openCreateModal}
								createLabel="Create New SQL Analysis"
							/>
						)}
					</div>
				)}

				{!loading && items.length > 0 && viewMode === 'table' && (
					<AnalysisTable
						items={items}
						owners={owners}
						codeLabel={MODE_LABEL[mode]}
						onEdit={openEditModal}
						onDelete={openDeleteModal}
					/>
				)}

				{!loading && items.length > 0 && viewMode === 'card' && (
					<ul className="flex flex-col gap-4">
						{items.map((a) => {
							const creator = findOwner(owners, a.createdBy ?? a.ownerId);
							return (
								<li
									key={a.id}
									id={`analysis-${a.id}`}
									className={`rounded-2xl border bg-surface-default p-5 transition-shadow hover:shadow-menu ${
										a.id === focusId
											? 'border-action ring-2 ring-action/30 dark:border-action'
											: 'border-divider'
									}`}
								>
									<div className="flex items-center justify-between gap-3">
										<div className="flex min-w-0 flex-1 items-center gap-2">
											<Icon
												name={IconName.Analyses}
												className="h-6 w-6 shrink-0 text-body"
											/>
											<Text
												as="h2"
												text={a.name}
												variant={TextVariant.CardTitle}
												fill
											/>
										</div>
										<div className="flex shrink-0 items-center gap-3">
											<span className="flex items-center gap-2">
												<span className="text-sm text-secondary">
													Created by
												</span>
												<OwnerLabel owner={creator} />
											</span>
											<AnalysisActionsMenu
												name={a.name}
												onEdit={() => openEditModal(a)}
												onDelete={() => openDeleteModal(a)}
											/>
										</div>
									</div>
									<div className="mt-2">
										{a.description.trim() !== '' ? (
											<Text
												as="p"
												text={a.description}
												lines={3}
												variant={TextVariant.Body}
											/>
										) : (
											<p className="text-sm text-secondary">
												No Description Added
											</p>
										)}
									</div>
									{a.code.trim() !== '' && (
										<SqlCodeCard
											code={isPql ? a.code : formatSql(a.code)}
											title={`${MODE_LABEL[mode]} Code`}
											className="mt-4"
										/>
									)}
								</li>
							);
						})}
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
				error={submitError ?? (sqlValidated ? null : validationMessage)}
				success={sqlValidated ? validationMessage : null}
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
					<label className={FIELD_LABEL_CLASSNAME}>
						Name
						<span aria-hidden className="ml-0.5 text-error-text">
							*
						</span>
					</label>
					<TextInput
						type="text"
						value={name}
						onChange={(e) => setName(e.target.value)}
						placeholder={`${MODE_LABEL[mode]} Analysis Name`}
					/>
				</div>

				<div>
					<label className={FIELD_LABEL_CLASSNAME}>
						Description
						{isPql && (
							<span aria-hidden className="ml-0.5 text-error-text">
								*
							</span>
						)}
					</label>
					<Textarea
						value={description}
						onChange={(e) => setDescription(e.target.value)}
						placeholder="Add Short Description"
						rows={3}
					/>
				</div>

				<div>
					<SqlCodeEditor
						value={code}
						onChange={handleCodeChange}
						title={`${MODE_LABEL[mode]} Code`}
						placeholder={isPql ? 'PREDICT ...' : 'SELECT ...'}
					/>
				</div>
			</ModalCreateNewItem>

			<Toast
				open={createdToast !== null}
				message={createdToast ?? ''}
				variant={ToastVariant.Success}
				onClose={() => setCreatedToast(null)}
			/>

			<ConfirmModal
				open={deletingItem !== null}
				onCancel={handleDeleteClose}
				onConfirm={handleDeleteConfirm}
				title={`Delete ${MODE_LABEL[mode]} Analysis`}
				message={
					<>
						Are you sure you want to delete{' '}
						<strong>&apos;{deletingItem?.name}&apos;</strong>? This action cannot be
						undone.
					</>
				}
				confirming={deleting}
				error={deleteError}
			/>
		</div>
	);
};
