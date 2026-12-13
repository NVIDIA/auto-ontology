// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import { useEffect, useRef, useState, type ChangeEvent, type DragEvent } from 'react';
import { Button } from '@/common/Button';
import { Icon, IconName } from '@/common/icons';
import { TextInput } from '@/common/Input';
import { Dropdown } from '@/common/Input/Dropdown';
import { Modal } from '@/common/modal';
import { Spinner } from '@/common/Spinner';
import { Text } from '@/common/Text';
import { ButtonTheme, Size } from '@/enums/button';
import { TextVariant } from '@/enums/text';
import { fileStem, scopeName } from './files';

const MAX_FILES = 10;
const NOTICE_MS = 4000;
const DUPLICATE_MESSAGE = 'File already added';
const failedMessage = (count: number): string =>
	`${count} File upload failed. Make sure file type is in the correct format.`;
const uploadFailedMessage = (failed: number, total: number): string =>
	failed < total
		? `${failed} of ${total} files could not be uploaded due to a problem. Please try again.`
		: `The ${total === 1 ? 'file' : 'files'} could not be uploaded due to a problem. Please try again.`;
const SUPPORTED_EXTENSIONS = ['json'];
const ACCEPT = SUPPORTED_EXTENSIONS.map((extension) => `.${extension}`).join(',');
/** Not a database name: `scopeName` never leaves a leading underscore. */
const NEW_SCOPE = '_new';

type FileStatus = 'pending' | 'uploading' | 'success' | 'error';

type QueuedFile = {
	id: number;
	file: File;
	/** The database the file joins, or `NEW_SCOPE`; editable until it is sent. */
	scope: string;
	/** A new scope's name; empty takes the file's name. */
	newScope: string;
	status: FileStatus;
	/** Why the last attempt failed, as the server put it. */
	message?: string;
	/** The scope already has the conversation: only Replace sends it again. */
	conflict?: boolean;
};

/** How one upload went. A conflict is a refusal the file can be replaced past. */
export type UploadOutcome = { ok: true } | { ok: false; message: string; conflict: boolean };

const hasSupportedExtension = (file: File): boolean => {
	// A dot has to come before the suffix: a file named just "json" has no extension.
	const dot = file.name.lastIndexOf('.');
	if (dot < 0) return false;
	return SUPPORTED_EXTENSIONS.includes(file.name.slice(dot + 1).toLowerCase());
};

/**
 * The scope sent with the file: the chosen database, or the new name, or the file's.
 * The file's name goes as it is: the backend matches it to a database before normalizing it.
 */
const targetScope = (item: QueuedFile): string =>
	item.scope !== NEW_SCOPE ? item.scope : item.newScope.trim() || fileStem(item.file.name);

export type FileUploadModalProps = {
	open: boolean;
	onClose: () => void;
	/** Sends one file into a scope, replacing the conversation there when asked to. */
	onUpload: (file: File, scope: string, replace: boolean) => Promise<UploadOutcome>;
	/** Scopes that exist already, offered as the file's scope; any other name makes a new one. */
	scopes?: string[];
	/** Called when a round of uploads ends with every file through, with how many were sent. */
	onResult?: (result: { total: number; failed: number }) => void;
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
	scopes = [],
	onResult,
}: FileUploadModalProps) => {
	const [files, setFiles] = useState<QueuedFile[]>([]);
	/** Footer message for the last action that went wrong; it dismisses itself. */
	const [notice, setNotice] = useState<string | null>(null);
	const [uploading, setUploading] = useState(false);
	const nextId = useRef(0);
	const inputRef = useRef<HTMLInputElement>(null);

	// A failed file stays in the queue and goes again on the next Upload; one
	// refused as a conflict would only be refused again, so it waits for Replace.
	const isUploadable = (item: QueuedFile): boolean =>
		item.status === 'pending' || (item.status === 'error' && !item.conflict);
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
		const seen = new Set(files.map((item) => item.file.name));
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
			...accepted.map((file) => ({
				id: nextId.current++,
				file,
				scope: NEW_SCOPE,
				newScope: '',
				status: 'pending' as const,
			})),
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

	const updateFile = (id: number, change: Partial<QueuedFile>) =>
		setFiles((held) => held.map((item) => (item.id === id ? { ...item, ...change } : item)));

	const scopeOptions = [
		{ value: NEW_SCOPE, label: 'New scope' },
		...scopes.map((scope) => ({ value: scope, label: scope })),
	];

	const locked = (item: QueuedFile): boolean =>
		item.status === 'uploading' || item.status === 'success';

	const changeScope = (
		item: QueuedFile,
		change: Pick<Partial<QueuedFile>, 'scope' | 'newScope'>,
	) =>
		updateFile(item.id, {
			...change,
			// A conflict was with the old scope; a new one may have room.
			...(item.conflict ? { status: 'pending', conflict: false } : {}),
		});

	/**
	 * The database a new scope's name lands on, matched as the backend does: ignoring
	 * case, the name as given first and its normalized form only when that matches none.
	 */
	const existingFor = (item: QueuedFile): string | undefined => {
		if (item.scope !== NEW_SCOPE) return undefined;
		const requested = targetScope(item).toLowerCase();
		const named = scopeName(requested);
		return (
			scopes.find((scope) => scope.toLowerCase() === requested) ??
			scopes.find((scope) => scope.toLowerCase() === named)
		);
	};

	/** Sends one file and records how it went; true when it went through. */
	const send = async (item: QueuedFile, replace: boolean): Promise<boolean> => {
		updateFile(item.id, { status: 'uploading', message: undefined, conflict: false });
		let outcome: UploadOutcome;
		try {
			outcome = await onUpload(item.file, targetScope(item), replace);
		} catch {
			outcome = { ok: false, message: 'The upload could not be sent.', conflict: false };
		}
		if (outcome.ok) {
			updateFile(item.id, { status: 'success' });
			return true;
		}
		updateFile(item.id, {
			status: 'error',
			message: outcome.message,
			conflict: outcome.conflict,
		});
		return false;
	};

	/** Closes the popup once nothing is left to send. */
	const finish = (total: number, remaining: QueuedFile[]) => {
		if (remaining.some((item) => item.status !== 'success')) return;
		onResult?.({ total, failed: 0 });
		reset();
		onClose();
	};

	const handleUpload = async () => {
		const queue = files.filter(isUploadable);
		if (queue.length === 0) return;
		setUploading(true);
		setNotice(null);
		const results = await Promise.all(queue.map((item) => send(item, false)));
		setUploading(false);
		const failed = results.filter((ok) => !ok).length;
		if (failed > 0) {
			// Keep the popup open so the files that failed can be seen and retried;
			// the problem is told here only, never repeated as a toast.
			setNotice(uploadFailedMessage(failed, queue.length));
			return;
		}
		// Everything went through: the files are listed behind, so the popup is
		// done — unless an earlier conflict is still waiting on Replace.
		const sent = new Set(queue.map((item) => item.id));
		finish(
			queue.length,
			files.filter((item) => !sent.has(item.id)),
		);
	};

	const handleReplace = async (item: QueuedFile) => {
		setUploading(true);
		setNotice(null);
		const ok = await send(item, true);
		setUploading(false);
		if (!ok) return;
		finish(
			1,
			files.filter((held) => held.id !== item.id),
		);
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
						<div className="flex h-[286px] flex-col items-center justify-center gap-2.5 border border-dashed border-link bg-surface-upload px-3 py-5 text-center transition-colors hover:border-link hover:[&_button]:text-link-hover">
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
					<div className="flex h-[284px] flex-col bg-surface-system">
						<div className="px-5 pt-4">
							<Text
								as="p"
								variant={TextVariant.Note}
								text="Choose the data each file belongs with: an existing database, or a new scope named after the file unless you give it a name."
							/>
						</div>
						<ul
							className="flex min-h-0 flex-1 flex-col gap-[9px] overflow-y-auto p-5 pt-3"
							aria-label="Files to upload"
						>
							{files.map((item) => (
								<li
									key={item.id}
									className="flex shrink-0 flex-col gap-1 rounded-lg border border-[var(--color-menu-divider)] bg-surface-default px-2 py-1.5"
								>
									<div className="flex items-center gap-1">
										<Icon
											name={IconName.File}
											className="h-6 w-6 shrink-0 text-body"
											aria-hidden
										/>
										<Text
											variant={TextVariant.NoteStrong}
											fill
											text={item.file.name}
										/>
										<div className="w-44 shrink-0">
											<Dropdown
												value={item.scope}
												options={scopeOptions}
												disabled={locked(item)}
												onChange={(scope) => changeScope(item, { scope })}
												aria-label={`Data for ${item.file.name}`}
											/>
										</div>
										{item.scope === NEW_SCOPE && (
											<TextInput
												size="small"
												className="w-44 shrink-0"
												value={item.newScope}
												placeholder={`Scope name (${scopeName(fileStem(item.file.name))})`}
												disabled={locked(item)}
												onChange={(event) =>
													changeScope(item, {
														newScope: event.target.value,
													})
												}
												aria-label={`New scope name for ${item.file.name}`}
												title="Leave empty to name the scope after the file"
											/>
										)}
										<div className="flex items-center gap-0.5">
											{item.conflict && (
												<Button
													theme={ButtonTheme.HyperlinkOutline}
													size={Size.SMALL}
													disabled={uploading}
													onClick={() => {
														void handleReplace(item);
													}}
												>
													Replace
												</Button>
											)}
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
									</div>
									{item.status === 'error' && item.message != null && (
										<p className="pl-7 text-xs text-error-text">
											{item.message}
										</p>
									)}
									{item.status !== 'error' && existingFor(item) != null && (
										<p className="pl-7 text-xs text-secondary">
											{`"${existingFor(item)}" already exists, so the file is added to it.`}
										</p>
									)}
								</li>
							))}
						</ul>
					</div>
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
