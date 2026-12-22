// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import { UserAvatar } from '@/common/UserAvatar';
import { useEffect, useState } from 'react';
import Image from 'next/image';
import { useQuery, useQueryClient } from '@tanstack/react-query';
import { conversationUploadsApi } from '@/api/conversationUploads';
import { Button } from '@/common/Button';
import { formatDate } from '@/common/date';
import { FilterMenu } from '@/common/FilterMenu';
import { NoResults } from '@/common/EmptyState';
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
import { ConversationUploadStatus } from '@/enums/conversationUploads';
import { ToastVariant } from '@/enums/toast';
import {
	conversationUploadQueries,
	invalidateConversationUploads,
	isProcessing,
	nextIngestLapse,
} from '@/lib/queries/conversationUploads';
import type { ConversationUpload } from '@/types/conversationUploads';
import type { SortDirection, SortMenuOption } from '@/types/sortMenu';
import type { TableColumn } from '@/types/table';
import { TAGS_PANEL_PADDING } from '../tags/tags-path';
import {
	baseName,
	canRebuild,
	fileType,
	formatFileSize,
	rebuildBlockedReason,
	shownNames,
	statusLabel,
	uploaderName,
	type FileSortField,
} from './files';
import { FileUploadModal, type UploadOutcome } from './FileUploadModal';
import { initials } from '@/lib/initials';

const PAGE_SIZE = 10;
const TOAST_MS = 5000;

type UploadToast = { message: string; variant: ToastVariant };

/** Announced once every file of a round went through; problems are told in the popup. */
const successToast = (total: number): UploadToast => ({
	message: `${total}/${total} ${total === 1 ? 'file' : 'files'} successfully uploaded. The graph is built in the background.`,
	variant: ToastVariant.Success,
});

const errorToast = (message: string): UploadToast => ({ message, variant: ToastVariant.Error });

const SORT_OPTIONS: SortMenuOption<FileSortField>[] = [
	{ key: 'name', label: 'File Name' },
	{ key: 'type', label: 'File Type' },
	{ key: 'size', label: 'File Size' },
	{ key: 'status', label: 'Status' },
	{ key: 'uploadedBy', label: 'Uploaded By' },
	{ key: 'uploadedAt', label: 'Uploaded Date' },
];

const sortText = (upload: ConversationUpload, field: FileSortField): string => {
	if (field === 'status') return statusLabel(upload);
	if (field === 'uploadedBy') return uploaderName(upload);
	if (field === 'type') return fileType(upload.file_name);
	return baseName(upload.file_name);
};

const compareUploads = (
	a: ConversationUpload,
	b: ConversationUpload,
	field: FileSortField,
): number => {
	if (field === 'size') return a.size_bytes - b.size_bytes;
	if (field === 'uploadedAt') return a.uploaded_at.localeCompare(b.uploaded_at);
	return sortText(a, field).localeCompare(sortText(b, field), undefined, {
		sensitivity: 'base',
	});
};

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
const statusPillClass = (upload: ConversationUpload): string => {
	if (isProcessing(upload)) return 'bg-[var(--color-menu-divider)] text-secondary';
	if (upload.status === ConversationUploadStatus.Ready)
		return 'bg-[var(--color-success-bg)] text-[var(--color-success)]';
	return 'bg-[var(--color-error-bg)] text-[var(--color-error-text)]';
};

/** The status as a pill, with the error a failed one carries as its tooltip. */
const StatusCell = ({ upload }: { upload: ConversationUpload }) => (
	<span
		className={`inline-flex h-6 items-center gap-1.5 rounded-lg px-2 text-sm ${statusPillClass(upload)}`}
		title={
			upload.error ??
			(statusLabel(upload) === 'Ingest stalled'
				? 'This ingest has run for over an hour and will not finish. Delete the file and upload it again.'
				: undefined)
		}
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

/** The File type column's text, so the filter matches what the table shows. */
const typeLabel = (upload: ConversationUpload): string => fileType(upload.file_name) || '—';

const deleteMessage = (upload: ConversationUpload): string =>
	`Are you sure you want to delete "${upload.file_name}"? Its turns and graph are removed with it. This action cannot be undone.`;

export const FileManagementView = () => {
	const queryClient = useQueryClient();
	const uploadsQuery = useQuery(conversationUploadQueries.list());
	// App chats are remembered by the ingestion service, not uploaded, so only files are listed.
	const uploads = (uploadsQuery.data ?? []).filter((upload) => upload.origin !== 'app');

	const [uploadOpen, setUploadOpen] = useState(false);
	const [confirmDelete, setConfirmDelete] = useState<ConversationUpload | null>(null);
	const [toast, setToast] = useState<UploadToast | null>(null);

	// The toast dismisses itself; a newer one restarts the timer.
	useEffect(() => {
		if (toast == null) return;
		const timer = window.setTimeout(() => setToast(null), TOAST_MS);
		return () => window.clearTimeout(timer);
	}, [toast]);

	// A lapsed ingest reads as stalled, but polling has stopped by then and nothing
	// else re-renders the list, so the next lapse is waited for here.
	const [lapsedAt, setLapsedAt] = useState(0);
	useEffect(() => {
		const now = Date.now();
		const next = nextIngestLapse(uploadsQuery.data ?? [], now);
		if (next == null) return;
		const timer = window.setTimeout(() => setLapsedAt(Date.now()), next - now + 1);
		return () => window.clearTimeout(timer);
	}, [uploadsQuery.data, lapsedAt]);

	const [query, setQuery] = useState('');
	const [sortBy, setSortBy] = useState<FileSortField>('uploadedAt');
	const [direction, setDirection] = useState<SortDirection>('desc');
	const [filter, setFilter] = useState<{ type: string[]; status: string[] }>({
		type: [],
		status: [],
	});
	const [page, setPage] = useState(1);

	const refresh = () => void invalidateConversationUploads(queryClient);

	const uploadFile = async (file: File, replace: boolean): Promise<UploadOutcome> => {
		const res = await conversationUploadsApi.upload({ file, replace });
		// A failed ingest is cleaned up, but one whose cleanup failed stays listed
		// as failed, so the list is re-read either way.
		refresh();
		if (!res.error) return { ok: true };
		return {
			ok: false,
			message: res.message ?? 'The file could not be uploaded.',
			// Only a conversation that is already there can be replaced; one still
			// being processed would refuse a replace too.
			conflict: res.status === 409 && res.code === 'exists',
		};
	};

	const rebuild = async (upload: ConversationUpload) => {
		const res = await conversationUploadsApi.rebuild(upload.id);
		refresh();
		if (res.error) setToast(errorToast(res.message ?? 'The graph could not be rebuilt.'));
	};

	const remove = async (upload: ConversationUpload) => {
		const res = await conversationUploadsApi.delete(upload.id);
		refresh();
		if (res.error) {
			setToast(errorToast(res.message ?? 'The file could not be deleted.'));
			return;
		}
		setToast({ message: `"${upload.file_name}" deleted`, variant: ToastVariant.Success });
	};

	const needle = query.trim().toLowerCase();
	const visible = uploads
		.filter(
			(upload) =>
				(needle === '' || upload.file_name.toLowerCase().includes(needle)) &&
				(filter.type.length === 0 || filter.type.includes(typeLabel(upload))) &&
				(filter.status.length === 0 || filter.status.includes(statusLabel(upload))),
		)
		.sort((a, b) => compareUploads(a, b, sortBy) * (direction === 'asc' ? 1 : -1));

	const lastPage = Math.max(1, Math.ceil(visible.length / PAGE_SIZE));
	const currentPage = Math.min(page, lastPage);
	const pageRows = visible.slice((currentPage - 1) * PAGE_SIZE, currentPage * PAGE_SIZE);
	const searching = needle !== '' || filter.status.length > 0 || filter.type.length > 0;

	const types = [...new Set(uploads.map(typeLabel))].sort();
	const statuses = [...new Set(uploads.map(statusLabel))].sort();
	const names = shownNames(uploads);

	const columns: TableColumn<ConversationUpload>[] = [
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
			cell: typeLabel,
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
							{
								label: 'Rebuild Graph',
								icon: <Icon name={IconName.Refresh} className="h-6 w-6" />,
								onClick: () => void rebuild(upload),
								disabled: !canRebuild(upload),
								disabledReason: rebuildBlockedReason(upload),
							},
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
			{uploads.length === 0 ? 'Upload Files' : 'Upload New Files'}
		</Button>
	);

	let body;
	if (uploadsQuery.isPending) {
		body = (
			<div role="status" className="flex flex-1 items-center justify-center">
				<Spinner aria-label="Loading files" />
			</div>
		);
	} else if (uploadsQuery.isError && uploads.length === 0) {
		body = (
			<div role="alert" className="flex flex-1 items-center justify-center">
				<p className="text-sm text-error-text">{uploadsQuery.error.message}</p>
			</div>
		);
	} else if (uploads.length === 0) {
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
						onChange={(next) => {
							setQuery(next);
							setPage(1);
						}}
						placeholder="Search Files…"
						aria-label="Search files"
						className="min-w-0 flex-1"
					/>
					<FilterMenu
						groups={[
							{
								key: 'type',
								label: 'File Type',
								options: types.map((value) => ({ value, label: value })),
							},
							{
								key: 'status',
								label: 'Status',
								options: statuses.map((value) => ({ value, label: value })),
							},
						]}
						selected={filter}
						onChange={(key, values) => {
							setFilter((current) => ({ ...current, [key]: values }));
							setPage(1);
						}}
						onReset={() => {
							setFilter({ type: [], status: [] });
							setPage(1);
						}}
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

				{visible.length > 0 ? (
					<Table
						columns={columns}
						layout="auto"
						rows={pageRows}
						rowKey={(upload) => upload.id}
						pagination={
							visible.length > PAGE_SIZE
								? {
										page: currentPage,
										pageSize: PAGE_SIZE,
										totalItems: visible.length,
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
				) : searching ? (
					<NoResults
						className="flex-1"
						message={
							needle !== ''
								? `'${query.trim()}' File Not Found`
								: 'No Files Match The Filters'
						}
					/>
				) : null}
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
