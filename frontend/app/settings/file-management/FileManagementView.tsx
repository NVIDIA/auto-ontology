// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import { UserAvatar } from '@/common/UserAvatar';
import { useEffect, useState } from 'react';
import Image from 'next/image';
import { useQuery, useQueryClient } from '@tanstack/react-query';
import { documentsApi } from '@/api/documents';
import { Button } from '@/common/Button';
import { formatDate } from '@/common/date';
import { FilterMenu } from '@/common/FilterMenu';
import { NoResults } from '@/common/EmptyState';
import { Hint } from '@/common/Hint';
import { Icon, IconName } from '@/common/icons';
import { InputsSearch } from '@/common/InputsSearch';
import { ConfirmModal } from '@/common/modal';
import { PopoverMenu } from '@/common/PopoverMenu';
import { SortMenu } from '@/common/SortMenu';
import { Spinner } from '@/common/Spinner';
import { Table } from '@/common/Table';
import { Text } from '@/common/Text';
import { TextVariant } from '@/enums/text';
import { Toast } from '@/common/Toast';
import { ButtonTheme, Size } from '@/enums/button';
import { UploadKind } from '@/enums/documents';
import { ToastVariant } from '@/enums/toast';
import {
	documentQueries,
	invalidateDocuments,
	isProcessing,
	nextIngestLapse,
} from '@/lib/queries/documents';
import { useDebouncedValue } from '@/hooks/useDebouncedValue';
import type { UploadedConversation, UploadedFile, UploadedFileState } from '@/types/documents';
import type { SortDirection, SortMenuOption } from '@/types/sortMenu';
import type { TableColumn } from '@/types/table';
import { TAGS_PANEL_PADDING } from '../tags/tags-path';
import {
	baseName,
	canRebuild,
	deleteMessage,
	fileTypeLabel,
	formatFileSize,
	rebuildBlockedReason,
	shownNames,
	SORT_PARAM,
	STATE_LABEL,
	statusDetail,
	statusLabel,
	typeLabel,
	uploaderName,
	type FileSortField,
} from './files';
import { FileUploadModal, type UploadOutcome } from './FileUploadModal';
import { ALREADY_UPLOADED, isAlreadyUploaded, uploadErrorMessage } from './uploads';
import { initials } from '@/lib/initials';

const PAGE_SIZE = 10;
const TOAST_MS = 5000;

type UploadToast = { message: string; variant: ToastVariant };

/** Announced once every file of a round went through; problems are told in the popup. */
const successToast = (total: number): UploadToast => ({
	message: `${total}/${total} ${total === 1 ? 'file' : 'files'} successfully uploaded. Processing continues in the background.`,
	variant: ToastVariant.Success,
});

const errorToast = (message: string): UploadToast => ({ message, variant: ToastVariant.Error });

/** Long enough that typing a name sends one search, not one per letter. */
const SEARCH_DEBOUNCE_MS = 300;

const SORT_OPTIONS: SortMenuOption<FileSortField>[] = [
	{ key: 'name', label: 'File Name' },
	{ key: 'type', label: 'File Type' },
	{ key: 'size', label: 'File Size' },
	{ key: 'status', label: 'Status' },
	{ key: 'uploadedBy', label: 'Uploaded By' },
	{ key: 'uploadedAt', label: 'Uploaded Date' },
];

/** Who uploaded, with the initial the rest of the app draws a person as. */
const UploaderCell = ({ name, image }: { name: string; image?: string | null }) => (
	<span className="flex min-w-0 items-center gap-2">
		<UserAvatar size="sm" image={image}>
			{initials(name)}
		</UserAvatar>
		<span>{name}</span>
	</span>
);

/** Pill colours per state; same shape as the design system's Tag (h-6, rounded-lg, px-2). */
const statusPillClass = (upload: UploadedFile): string => {
	if (isProcessing(upload)) return 'bg-[var(--color-menu-divider)] text-secondary';
	if (upload.status === 'ready')
		return 'bg-[var(--color-success-bg)] text-[var(--color-success)]';
	return 'bg-[var(--color-error-bg)] text-[var(--color-error-text)]';
};

/** The status as a pill, with the error a failed one carries as its tooltip. */
const StatusCell = ({ upload }: { upload: UploadedFile }) => (
	<span
		className={`inline-flex h-6 items-center gap-1.5 rounded-lg px-2 text-sm ${statusPillClass(upload)}`}
		title={statusDetail(upload)}
	>
		<span
			aria-hidden
			className={`h-2 w-2 shrink-0 rounded-full bg-current ${
				isProcessing(upload)
					? 'status-breathe animate-[status-breathe_1.8s_ease-in-out_infinite]'
					: ''
			}`}
		/>
		<span>{statusLabel(upload)}</span>
	</span>
);

const CONVERSATION_HINT = 'Conversation transcript';

/** The extension, and a tag icon on a file that was taken for a chat transcript. */
const TypeCell = ({ upload }: { upload: UploadedFile }) => (
	<span className="inline-flex items-center gap-2">
		<span>{typeLabel(upload)}</span>
		{upload.kind === UploadKind.Conversation && (
			<Hint text={CONVERSATION_HINT}>
				<span
					role="img"
					tabIndex={0}
					aria-label={CONVERSATION_HINT}
					className="flex shrink-0 rounded-lg text-secondary focus-visible:outline-2 focus-visible:outline-action"
				>
					<Icon name={IconName.Tag} className="h-6 w-6" aria-hidden />
				</span>
			</Hint>
		)}
	</span>
);

export const FileManagementView = () => {
	const queryClient = useQueryClient();

	const [query, setQuery] = useState('');
	const debouncedQuery = useDebouncedValue(query.trim(), SEARCH_DEBOUNCE_MS);
	const [sortBy, setSortBy] = useState<FileSortField>('uploadedAt');
	const [direction, setDirection] = useState<SortDirection>('desc');
	const [filter, setFilter] = useState<{ type: string[]; status: string[] }>({
		type: [],
		status: [],
	});

	// Another search, filter or order starts the list over at page one.
	const listingKey = JSON.stringify([debouncedQuery, sortBy, direction, filter]);
	const [pageState, setPageState] = useState({ key: listingKey, page: 1 });
	// Stored, not only read as page one, so going back to an earlier listing starts it over too.
	if (pageState.key !== listingKey) setPageState({ key: listingKey, page: 1 });
	const page = pageState.key === listingKey ? pageState.page : 1;
	const setPage = (next: number) => setPageState({ key: listingKey, page: next });

	const uploadsQuery = useQuery(
		documentQueries.list({
			query: debouncedQuery || undefined,
			fileTypes: filter.type,
			states: filter.status as UploadedFileState[],
			sortBy: SORT_PARAM[sortBy],
			descending: direction === 'desc',
			skip: (page - 1) * PAGE_SIZE,
			limit: PAGE_SIZE,
		}),
	);
	const listing = uploadsQuery.data;
	const uploads = listing?.data ?? [];
	const total = listing?.total ?? 0;
	const lastPage = Math.max(1, Math.ceil(total / PAGE_SIZE));
	// Files can leave this listing between reads: deleted elsewhere, or out of a Status filter.
	// A cached page shows its old total while it refetches, so only a settled read clamps.
	if (listing && !uploadsQuery.isPlaceholderData && !uploadsQuery.isFetching && page > lastPage)
		setPage(lastPage);
	// The file types ignore the filters, so they say whether anything was uploaded at all.
	const hasFiles = (listing?.file_types.length ?? 0) > 0;

	const [uploadOpen, setUploadOpen] = useState(false);
	const [confirmDelete, setConfirmDelete] = useState<UploadedFile | null>(null);
	const [toast, setToast] = useState<UploadToast | null>(null);

	// The toast dismisses itself; a newer one restarts the timer.
	useEffect(() => {
		if (toast == null) return;
		const timer = window.setTimeout(() => setToast(null), TOAST_MS);
		return () => window.clearTimeout(timer);
	}, [toast]);

	// A lapsed ingest reads as stalled on this clock, which the backend's need not
	// agree with: polling can have stopped by then and nothing else re-renders the
	// list, so the next lapse is waited for here.
	const [lapsedAt, setLapsedAt] = useState(0);
	useEffect(() => {
		const now = Date.now();
		const next = nextIngestLapse(listing?.data ?? [], now);
		if (next == null) return;
		const timer = window.setTimeout(() => setLapsedAt(Date.now()), next - now + 1);
		return () => window.clearTimeout(timer);
	}, [listing, lapsedAt]);

	const refresh = () => void invalidateDocuments(queryClient);

	const uploadFile = async (file: File, replace: boolean): Promise<UploadOutcome> => {
		const res = await documentsApi.upload({ file, replace });
		// A failed ingest is cleaned up, but one whose cleanup failed stays listed
		// as failed, so the list is re-read either way.
		refresh();
		if (!res.error) {
			if (!replace && isAlreadyUploaded(res.data))
				return { ok: false, message: ALREADY_UPLOADED, conflict: true };
			return { ok: true };
		}
		return {
			ok: false,
			message: uploadErrorMessage(res),
			// Only a file that is already there can be replaced; one still
			// being processed would refuse a replace too.
			conflict: res.status === 409 && res.code === 'exists',
		};
	};

	const rebuild = async (upload: UploadedConversation) => {
		const res = await documentsApi.rebuild(upload.id);
		refresh();
		if (res.error) setToast(errorToast(res.message ?? 'The graph could not be rebuilt.'));
	};

	const remove = async (upload: UploadedFile) => {
		const res = await documentsApi.delete(upload.id);
		refresh();
		if (res.error) {
			setToast(errorToast(res.message ?? 'The file could not be deleted.'));
			return;
		}
		setToast({ message: `"${upload.file_name}" deleted`, variant: ToastVariant.Success });
	};

	const types = (listing?.file_types ?? []).map((value) => ({
		value,
		label: fileTypeLabel(value),
	}));
	const statuses = (listing?.states ?? []).map((value) => ({
		value,
		label: STATE_LABEL[value],
	}));
	const names = shownNames(uploads);

	const columns: TableColumn<UploadedFile>[] = [
		{
			key: 'name',
			header: 'File Name',
			cell: (upload) => <Text text={names.get(upload.id) ?? baseName(upload.file_name)} />,
			className: 'text-heading',
		},
		{
			key: 'type',
			header: 'File Type',
			width: 'w-px',
			nowrap: true,
			className: 'text-body',
			cell: (upload) => <TypeCell upload={upload} />,
		},
		{
			key: 'size',
			header: 'File Size',
			width: 'w-px',
			nowrap: true,
			className: 'text-body',
			cell: (upload) => formatFileSize(upload.size_bytes),
		},
		{
			key: 'status',
			header: 'Status',
			width: 'w-px',
			nowrap: true,
			className: 'text-body',
			cell: (upload) => <StatusCell upload={upload} />,
		},
		{
			key: 'uploadedBy',
			header: 'Uploaded By',
			width: 'w-px',
			nowrap: true,
			cell: (upload) => (
				<UploaderCell name={uploaderName(upload)} image={upload.uploaded_by_user?.image} />
			),
		},
		{
			key: 'uploadedAt',
			header: 'Uploaded Date',
			width: 'w-px',
			nowrap: true,
			className: 'text-body',
			cell: (upload) => formatDate(upload.uploaded_at),
		},
		{
			key: 'actions',
			header: <span className="sr-only">Actions</span>,
			width: 'w-px',
			nowrap: true,
			// Hugs the menu button: tighter side padding than the other columns.
			headerClassName: 'px-2!',
			className: 'px-2!',
			cell: (upload) => (
				<span className="flex justify-end">
					<PopoverMenu
						items={[
							// A document has no graph to rebuild.
							...(upload.kind === UploadKind.Conversation
								? [
										{
											label: 'Rebuild Graph',
											icon: (
												<Icon name={IconName.Refresh} className="h-6 w-6" />
											),
											onClick: () => void rebuild(upload),
											disabled: !canRebuild(upload),
											disabledReason: rebuildBlockedReason(upload),
										},
									]
								: []),
							{
								label: 'Delete',
								icon: <Icon name={IconName.Trash} className="h-6 w-6" />,
								onClick: () => setConfirmDelete(upload),
								danger: true,
							},
						]}
						trigger={({ toggle }) => (
							<Button
								theme={ButtonTheme.Icon}
								size={Size.SMALL}
								iconOnly
								type="button"
								onClick={toggle}
								aria-label={`Actions for ${upload.file_name}`}
							>
								<Icon name={IconName.DotsVertical} className="h-6 w-6" />
							</Button>
						)}
					/>
				</span>
			),
		},
	];

	const uploadButton = (
		<Button
			theme={ButtonTheme.Primary}
			size={Size.REGULAR}
			type="button"
			iconPosition="left"
			onClick={() => setUploadOpen(true)}
		>
			<Icon name={IconName.File} className="h-6 w-6" />
			{hasFiles ? 'Upload New Files' : 'Upload Files'}
		</Button>
	);

	let body;
	if (uploadsQuery.isPending) {
		body = (
			<div role="status" className="flex flex-1 items-center justify-center">
				<Spinner aria-label="Loading files" />
			</div>
		);
	} else if (uploadsQuery.isError && listing == null) {
		body = (
			<div role="alert" className="flex flex-1 items-center justify-center">
				<p className="text-sm text-error-text">{uploadsQuery.error.message}</p>
			</div>
		);
	} else if (!hasFiles) {
		body = (
			<div className="mx-auto flex w-full max-w-[900px] flex-1 flex-col gap-5">
				{/* Same layout and art as the Zones empty state. */}
				<div
					role="status"
					className="flex w-full flex-1 flex-col items-center justify-center gap-4 text-center"
				>
					<Image
						src="/empty-state/files-light.svg"
						alt=""
						width={684}
						height={291}
						unoptimized
						className="block h-auto w-full max-w-[684px] dark:hidden"
					/>
					<Image
						src="/empty-state/files-dark.svg"
						alt=""
						width={684}
						height={291}
						unoptimized
						className="hidden h-auto w-full max-w-[684px] dark:block"
					/>
					<p className="text-sm font-semibold text-body">No Files Were Uploaded Yet</p>
					{uploadButton}
				</div>
			</div>
		);
	} else {
		body = (
			<div className="flex w-full flex-1 flex-col gap-5">
				<div className="flex items-center gap-3">
					<Icon name={IconName.File} className="h-6 w-6 shrink-0 text-body" />
					<Text as="h1" variant={TextVariant.PageTitle}>
						File Management
					</Text>
				</div>

				<div className="flex items-center gap-3">
					<InputsSearch
						value={query}
						onChange={setQuery}
						placeholder="Search Files…"
						aria-label="Search files"
						className="min-w-0 flex-1"
					/>
					<FilterMenu
						groups={[
							{ key: 'type', label: 'File Type', options: types },
							{ key: 'status', label: 'Status', options: statuses },
						]}
						selected={filter}
						onChange={(key, values) =>
							setFilter((current) => ({ ...current, [key]: values }))
						}
						onReset={() => setFilter({ type: [], status: [] })}
					/>
					<SortMenu
						bordered
						options={SORT_OPTIONS}
						sortBy={sortBy}
						direction={direction}
						onChange={(nextSortBy, nextDirection) => {
							setSortBy(nextSortBy);
							setDirection(nextDirection);
						}}
					/>
					{uploadButton}
				</div>

				{uploads.length > 0 ? (
					<Table
						columns={columns}
						layout="auto"
						rows={uploads}
						rowKey={(upload) => upload.id}
						pagination={
							total > PAGE_SIZE
								? {
										page,
										pageSize: PAGE_SIZE,
										totalItems: total,
										onPageChange: setPage,
										rangeTextFormatFn: ({
											firstItemIndex,
											lastItemIndex,
											totalItems,
										}) =>
											`${firstItemIndex}-${lastItemIndex} out of ${totalItems}`,
									}
								: undefined
						}
					/>
				) : (
					<NoResults
						className="flex-1"
						message={
							debouncedQuery !== ''
								? `'${debouncedQuery}' File Not Found`
								: 'No Files Match The Filters'
						}
					/>
				)}
			</div>
		);
	}

	return (
		<main className="flex min-h-0 min-w-0 flex-1 flex-col overflow-y-auto bg-surface-system">
			<div className={`flex w-full flex-1 flex-col ${TAGS_PANEL_PADDING}`}>{body}</div>

			<FileUploadModal
				open={uploadOpen}
				onClose={() => setUploadOpen(false)}
				onUpload={uploadFile}
				unavailableTypes={listing?.unavailable_types}
				onResult={({ total }) => setToast(successToast(total))}
			/>

			<Toast
				open={toast !== null}
				message={toast?.message ?? ''}
				// No title: the design's toast is the icon and the sentence.
				title=""
				variant={toast?.variant}
				onClose={() => setToast(null)}
			/>

			<ConfirmModal
				open={confirmDelete !== null}
				title="Delete File"
				message={confirmDelete == null ? '' : deleteMessage(confirmDelete)}
				onConfirm={() => {
					if (confirmDelete != null) void remove(confirmDelete);
					setConfirmDelete(null);
				}}
				onCancel={() => setConfirmDelete(null)}
			/>
		</main>
	);
};
