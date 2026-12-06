// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import { UserAvatar } from '@/common/UserAvatar';
import { useEffect, useState } from 'react';
import Image from 'next/image';
import { useSession } from '@/auth/auth-client';
import { Button } from '@/common/Button';
import { formatDate } from '@/common/date';
import { FilterMenu } from '@/common/FilterMenu';
import { NoResults } from '@/common/EmptyState';
import { Icon, IconName } from '@/common/icons';
import { InputsSearch } from '@/common/InputsSearch';
import { ConfirmModal } from '@/common/modal';
import { PopoverMenu } from '@/common/PopoverMenu';
import { SortMenu } from '@/common/SortMenu';
import { Table, TABLE_CARD_CONTAINER_CLASSNAME } from '@/common/Table';
import { Text } from '@/common/Text';
import { TextVariant } from '@/enums/text';
import { Toast } from '@/common/Toast';
import { ButtonTheme, Size } from '@/enums/button';
import { ToastVariant } from '@/enums/toast';
import type { SortDirection, SortMenuOption } from '@/types/sortMenu';
import type { TableColumn } from '@/types/table';
import { TAGS_PANEL_PADDING } from '../tags/tags-path';
import { fileFormat, formatFileSize, type FileSortField, type UploadedFile } from './files';
import { FileUploadModal } from './FileUploadModal';
import { initials } from '@/lib/initials';

const PAGE_SIZE = 10;
const TOAST_MS = 5000;

type UploadToast = { message: string; variant: ToastVariant };

/** Announced once every file of a round went through; problems are told in the popup. */
const successToast = (total: number): UploadToast => ({
	message: `${total}/${total} ${total === 1 ? 'file' : 'files'} successfully uploaded`,
	variant: ToastVariant.Success,
});

const SORT_OPTIONS: SortMenuOption<FileSortField>[] = [
	{ key: 'name', label: 'File Name' },
	{ key: 'format', label: 'File Format' },
	{ key: 'size', label: 'File Size' },
	{ key: 'uploadedBy', label: 'Uploaded By' },
	{ key: 'uploadedAt', label: 'Uploaded Date' },
];

const compareFiles = (a: UploadedFile, b: UploadedFile, field: FileSortField): number => {
	if (field === 'size') return a.size - b.size;
	if (field === 'uploadedAt') return a.uploadedAt.localeCompare(b.uploadedAt);
	return a[field].localeCompare(b[field], undefined, { sensitivity: 'base' });
};

/** Who uploaded, with the initial the rest of the app draws a person as. */
const UploaderCell = ({ name, image }: { name: string; image?: string | null }) => (
	<span className="flex min-w-0 items-center gap-2">
		<UserAvatar size="sm" image={image}>
			{initials(name)}
		</UserAvatar>
		<span className="text-body">{name}</span>
	</span>
);

export const FileManagementView = () => {
	const { data: session } = useSession();
	const uploader = session?.user?.name || session?.user?.email || 'Unknown';

	// No file storage exists on the server yet, so the list lives here and is
	// gone on reload; only each file's details are kept, never its contents.
	const [files, setFiles] = useState<UploadedFile[]>([]);
	const [uploadOpen, setUploadOpen] = useState(false);
	const [confirmDelete, setConfirmDelete] = useState<UploadedFile | null>(null);
	const [toast, setToast] = useState<UploadToast | null>(null);

	// The toast dismisses itself; a newer one restarts the timer.
	useEffect(() => {
		if (toast == null) return;
		const timer = window.setTimeout(() => setToast(null), TOAST_MS);
		return () => window.clearTimeout(timer);
	}, [toast]);

	const [query, setQuery] = useState('');
	const [sortBy, setSortBy] = useState<FileSortField>('name');
	const [direction, setDirection] = useState<SortDirection>('asc');
	const [filter, setFilter] = useState<{ format: string[]; uploadedBy: string[] }>({
		format: [],
		uploadedBy: [],
	});
	const [page, setPage] = useState(1);

	const addFile = async (file: File): Promise<void> => {
		const entry: UploadedFile = {
			id: crypto.randomUUID(),
			name: file.name,
			format: fileFormat(file.name),
			size: file.size,
			uploadedBy: uploader,
			uploadedAt: new Date().toISOString(),
		};
		setFiles((held) => [...held, entry]);
	};

	const needle = query.trim().toLowerCase();
	const visible = files
		.filter(
			(file) =>
				(needle === '' || file.name.toLowerCase().includes(needle)) &&
				(filter.format.length === 0 || filter.format.includes(file.format)) &&
				(filter.uploadedBy.length === 0 || filter.uploadedBy.includes(file.uploadedBy)),
		)
		.sort((a, b) => compareFiles(a, b, sortBy) * (direction === 'asc' ? 1 : -1));

	const lastPage = Math.max(1, Math.ceil(visible.length / PAGE_SIZE));
	const currentPage = Math.min(page, lastPage);
	const pageRows = visible.slice((currentPage - 1) * PAGE_SIZE, currentPage * PAGE_SIZE);
	const searching = needle !== '' || filter.format.length > 0 || filter.uploadedBy.length > 0;

	const formats = [...new Set(files.map((file) => file.format))].sort();
	const uploaders = [...new Set(files.map((file) => file.uploadedBy))].sort();

	const columns: TableColumn<UploadedFile>[] = [
		{
			key: 'name',
			header: 'File Name',
			cell: (file) => <Text text={file.name} />,
			className: 'text-heading',
		},
		{
			key: 'format',
			header: 'File Format',
			width: 'w-px',
			nowrap: true,
			className: 'text-body',
			cell: (file) => file.format,
		},
		{
			key: 'size',
			header: 'File Size',
			width: 'w-px',
			nowrap: true,
			className: 'text-body',
			cell: (file) => formatFileSize(file.size),
		},
		{
			key: 'uploadedBy',
			header: 'Uploaded By',
			width: 'w-px',
			nowrap: true,
			cell: (file) => (
				<UploaderCell
					name={file.uploadedBy}
					image={file.uploadedBy === uploader ? session?.user?.image : null}
				/>
			),
		},
		{
			key: 'uploadedAt',
			header: 'Uploaded Date',
			width: 'w-px',
			nowrap: true,
			className: 'text-body',
			cell: (file) => formatDate(file.uploadedAt),
		},
		{
			key: 'actions',
			header: <span className="sr-only">Actions</span>,
			width: 'w-px',
			nowrap: true,
			// Hugs the menu button: tighter side padding than the other columns.
			headerClassName: 'px-2! text-right',
			className: 'px-2!',
			cell: (file) => (
				<span className="flex justify-end">
					<PopoverMenu
						items={[
							{
								label: 'Delete',
								icon: <Icon name={IconName.Trash} className="h-6 w-6" />,
								onClick: () => setConfirmDelete(file),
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
								aria-label={`Actions for ${file.name}`}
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
			{files.length === 0 ? 'Upload Files' : 'Upload New Files'}
		</Button>
	);

	return (
		<main className="flex min-h-0 min-w-0 flex-1 flex-col overflow-y-auto bg-surface-system">
			<div className={`flex w-full flex-1 flex-col ${TAGS_PANEL_PADDING}`}>
				{files.length === 0 ? (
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
							<p className="text-sm font-semibold text-body">
								No Files Were Uploaded Yet
							</p>
							{uploadButton}
						</div>
					</div>
				) : (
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
										key: 'format',
										label: 'File Format',
										options: formats.map((value) => ({ value, label: value })),
									},
									{
										key: 'uploadedBy',
										label: 'Uploaded By',
										options: uploaders.map((value) => ({
											value,
											label: value,
										})),
									},
								]}
								selected={filter}
								onChange={(key, values) => {
									setFilter((current) => ({ ...current, [key]: values }));
									setPage(1);
								}}
								onReset={() => {
									setFilter({ format: [], uploadedBy: [] });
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
								rowKey={(file) => file.id}
								containerClassName={TABLE_CARD_CONTAINER_CLASSNAME}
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
				)}
			</div>

			<FileUploadModal
				open={uploadOpen}
				onClose={() => setUploadOpen(false)}
				onUpload={addFile}
				onResult={({ total }) => setToast(successToast(total))}
				existingNames={files.map((file) => file.name)}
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
				message={
					confirmDelete == null
						? ''
						: `Are you sure you want to delete "${confirmDelete.name}"? This action cannot be undone.`
				}
				onConfirm={() => {
					if (confirmDelete != null) {
						setFiles((held) => held.filter((file) => file.id !== confirmDelete.id));
					}
					setConfirmDelete(null);
				}}
				onCancel={() => setConfirmDelete(null)}
			/>
		</main>
	);
};
