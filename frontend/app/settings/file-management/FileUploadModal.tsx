// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import { useEffect, useRef, useState, type ChangeEvent, type DragEvent } from 'react';
import { Button } from '@/common/Button';
import { Icon, IconName } from '@/common/icons';
import { Modal } from '@/common/modal';
import { Spinner } from '@/common/Spinner';
import { Text } from '@/common/Text';
import { ButtonTheme, Size } from '@/enums/button';
import { TextVariant } from '@/enums/text';

const MAX_FILES = 10;
const NOTICE_MS = 4000;
const DUPLICATE_MESSAGE = 'File already exists';
const failedMessage = (count: number): string =>
	`${count} File upload failed. Make sure file type is in the correct format.`;
const uploadFailedMessage = (failed: number, total: number): string =>
	failed < total
		? `${failed} of ${total} files could not be uploaded due to a problem. Please try again.`
		: `The ${total === 1 ? 'file' : 'files'} could not be uploaded due to a problem. Please try again.`;
const SUPPORTED_EXTENSIONS = ['json'];
const ACCEPT = SUPPORTED_EXTENSIONS.map((extension) => `.${extension}`).join(',');

type FileStatus = 'pending' | 'uploading' | 'success' | 'error';

type QueuedFile = { id: number; file: File; status: FileStatus };

const hasSupportedExtension = (file: File): boolean => {
	// A dot has to come before the suffix: a file named just "json" has no extension.
	const dot = file.name.lastIndexOf('.');
	if (dot < 0) return false;
	return SUPPORTED_EXTENSIONS.includes(file.name.slice(dot + 1).toLowerCase());
};

export type FileUploadModalProps = {
	open: boolean;
	onClose: () => void;
	/** Sends one file. Reject to mark that file as failed. */
	onUpload: (file: File) => Promise<void>;
	/** Names already uploaded, so adding one of them again is refused. */
	existingNames?: string[];
	/** Called when a round of uploads ends, with how many files were sent and how many failed. */
	onResult?: (result: { total: number; failed: number }) => void;
	/** Called with the message when files are refused as they are added: a duplicate, or the wrong format. */
};

const StatusMark = ({ status }: { status: FileStatus }) => {
	if (status === 'uploading') return <Spinner aria-label="Uploading" />;
	if (status === 'success') {
		return <Icon name={IconName.StatusSuccess} className="h-6 w-6" aria-label="Uploaded" />;
	}
	if (status === 'error') {
		return <Icon name={IconName.StatusError} className="h-6 w-6" aria-label="Upload failed" />;
	}
	return null;
};

export const FileUploadModal = ({
	open,
	onClose,
	onUpload,
	existingNames = [],
	onResult,
}: FileUploadModalProps) => {
	const [files, setFiles] = useState<QueuedFile[]>([]);
	/** Footer message for the last action that went wrong; it dismisses itself. */
	const [notice, setNotice] = useState<string | null>(null);
	const [uploading, setUploading] = useState(false);
	const nextId = useRef(0);
	const inputRef = useRef<HTMLInputElement>(null);

	// A failed file stays in the queue and goes again on the next Upload.
	const isUploadable = (item: QueuedFile): boolean =>
		item.status === 'pending' || item.status === 'error';
	const hasPending = files.some(isUploadable);

	const reset = () => {
		setFiles([]);
		setNotice(null);
		setUploading(false);
	};

	// The message clears itself; a newer one restarts the timer.
	useEffect(() => {
		if (notice == null) return;
		const timer = window.setTimeout(() => setNotice(null), NOTICE_MS);
		return () => window.clearTimeout(timer);
	}, [notice]);

	const handleClose = () => {
		if (uploading) return;
		reset();
		onClose();
	};

	const addFiles = (incoming: File[]) => {
		if (uploading) return;
		const seen = new Set([...existingNames, ...files.map((item) => item.file.name)]);
		const supported = incoming.filter(hasSupportedExtension);
		const fresh = supported.filter((file) => {
			if (seen.has(file.name)) return false;
			seen.add(file.name);
			return true;
		});
		const room = Math.max(0, MAX_FILES - files.length);
		const accepted = fresh.slice(0, room);
		const rejected = incoming.length - supported.length + (fresh.length - accepted.length);
		const problem =
			supported.length > fresh.length
				? DUPLICATE_MESSAGE
				: rejected > 0
					? failedMessage(rejected)
					: null;
		setNotice(problem);
		setFiles((held) => [
			...held,
			...accepted.map((file) => ({ id: nextId.current++, file, status: 'pending' as const })),
		]);
	};

	const handleInputChange = (event: ChangeEvent<HTMLInputElement>) => {
		addFiles(Array.from(event.target.files ?? []));
		event.target.value = '';
	};

	const handleDrop = (event: DragEvent<HTMLDivElement>) => {
		event.preventDefault();
		addFiles(Array.from(event.dataTransfer.files));
	};

	const removeFile = (id: number) => {
		setNotice(null);
		setFiles((held) => held.filter((item) => item.id !== id));
	};

	const setStatus = (id: number, status: FileStatus) =>
		setFiles((held) => held.map((item) => (item.id === id ? { ...item, status } : item)));

	const handleUpload = async () => {
		const queue = files.filter(isUploadable);
		if (queue.length === 0) return;
		setUploading(true);
		setNotice(null);
		let failed = 0;
		await Promise.all(
			queue.map(async (item) => {
				setStatus(item.id, 'uploading');
				try {
					await onUpload(item.file);
					setStatus(item.id, 'success');
				} catch {
					failed += 1;
					setStatus(item.id, 'error');
				}
			}),
		);
		setUploading(false);
		if (failed > 0) {
			// Keep the popup open so the files that failed can be seen and retried;
			// the problem is told here only, never repeated as a toast.
			setNotice(uploadFailedMessage(failed, queue.length));
			return;
		}
		onResult?.({ total: queue.length, failed });
		// Everything went through: the files are listed behind, so the popup is done.
		reset();
		onClose();
	};

	return (
		<Modal
			open={open}
			onClose={handleClose}
			dismissible={false}
			className="w-[760px] max-w-full"
		>
			<div className="flex items-center justify-between border-b border-[var(--color-menu-divider)] px-4 py-3">
				<div className="flex items-center gap-2">
					<Icon name={IconName.File} className="h-6 w-6 shrink-0 text-body" aria-hidden />
					<Text as="h2" variant={TextVariant.Heading} text="File Upload" />
				</div>
				<Button
					theme={ButtonTheme.Icon}
					size={Size.SMALL}
					iconOnly
					onClick={handleClose}
					aria-label="Close"
				>
					<Icon name={IconName.CloseX} className="h-6 w-6" aria-hidden />
				</Button>
			</div>

			<div
				onDragOver={(event) => event.preventDefault()}
				onDrop={handleDrop}
				className="border-b border-[var(--color-menu-divider)]"
			>
				{files.length === 0 ? (
					<div>
						<div className="flex h-[286px] flex-col items-center justify-center gap-2.5 border border-dashed border-text-edit bg-surface-upload px-3 py-5 text-center transition-colors hover:border-link hover:[&_button]:text-link-hover">
							<div className="text-sm text-body">
								<Text
									as="p"
									variant={TextVariant.Strong}
									text="Drag your file here"
								/>
								<Text as="p" variant={TextVariant.Body} text="-or-" />
							</div>
							<Button
								theme={ButtonTheme.HyperlinkOutline}
								size={Size.REGULAR}
								iconPosition="left"
								onClick={() => inputRef.current?.click()}
							>
								<Icon name={IconName.Upload} className="h-6 w-6" />
								Upload from your computer
							</Button>
							<Text
								as="p"
								variant={TextVariant.Note}
								text={`JSON file type format Only (Max. ${MAX_FILES} files)`}
							/>
						</div>
					</div>
				) : (
					<ul
						className="flex h-[284px] flex-col gap-[9px] overflow-y-auto bg-surface-system p-5"
						aria-label="Files to upload"
					>
						{files.map((item) => (
							<li
								key={item.id}
								className="flex shrink-0 items-center gap-1 rounded-lg border border-[var(--color-menu-divider)] bg-surface-default px-2 py-1.5"
							>
								<Icon
									name={IconName.File}
									className="h-6 w-6 shrink-0 text-body"
									aria-hidden
								/>
								<Text variant={TextVariant.NoteStrong} fill text={item.file.name} />
								<div className="flex items-center gap-0.5">
									<StatusMark status={item.status} />
									<Button
										theme={ButtonTheme.Icon}
										size={Size.SMALL}
										iconOnly
										disabled={item.status === 'uploading'}
										onClick={() => removeFile(item.id)}
										aria-label={`Remove ${item.file.name}`}
									>
										<Icon
											name={IconName.Trash}
											className="h-6 w-6"
											aria-hidden
										/>
									</Button>
								</div>
							</li>
						))}
					</ul>
				)}
				<input
					ref={inputRef}
					type="file"
					multiple
					accept={ACCEPT}
					onChange={handleInputChange}
					className="hidden"
				/>
			</div>

			<div className="flex items-center justify-between gap-4 border-t border-divider px-4 py-3">
				{notice != null ? (
					<div role="alert" className="flex min-w-0 items-center gap-1">
						<Icon
							name={IconName.StatusError}
							className="h-6 w-6 shrink-0"
							aria-hidden
						/>
						<Text variant={TextVariant.Body} text={notice} />
					</div>
				) : (
					<span />
				)}
				<div className="flex shrink-0 items-center gap-2">
					<Button theme={ButtonTheme.Outline} size={Size.REGULAR} onClick={handleClose}>
						Cancel
					</Button>
					<Button
						theme={ButtonTheme.Primary}
						size={Size.REGULAR}
						iconPosition="left"
						disabled={!hasPending}
						loading={uploading}
						onClick={() => {
							void handleUpload();
						}}
					>
						{uploading ? (
							<Spinner aria-label="Uploading" />
						) : (
							<Icon name={IconName.Upload} className="h-6 w-6" />
						)}
						Upload
					</Button>
				</div>
			</div>
		</Modal>
	);
};
