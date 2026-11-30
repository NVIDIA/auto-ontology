// SPDX-FileCopyrightText: Copyright (c) 2026, andersonlin
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import { useEffect, useRef, useState } from 'react';
import { connectionsApi } from '@/api/connections';
import type { ConnectionField, ConnectionType } from '@/enums/connection';
import { isUploadedPath, uploadName, uploadVersion } from '@/lib/database-uploads';

type Props = {
	type: ConnectionType;
	field: ConnectionField;
	value: string;
	onChange: (value: string) => void;
	onUploaded: (path: string) => void;
	onUploadingChange: (uploading: boolean) => void;
	className: string;
};

export const DatabaseFileField = ({
	type,
	field,
	value,
	onChange,
	onUploaded,
	onUploadingChange,
	className,
}: Props) => {
	const [mode, setMode] = useState<'upload' | 'path'>(() =>
		!value || value.startsWith('.uploads/') ? 'upload' : 'path',
	);
	const [progress, setProgress] = useState<number | null>(null);
	const [error, setError] = useState('');
	const uploading = progress !== null;
	useEffect(() => {
		onUploadingChange(uploading);
		return () => onUploadingChange(false);
	}, [onUploadingChange, uploading]);
	const pending = useRef<AbortController | null>(null);
	useEffect(() => () => pending.current?.abort(), []);

	const changeMode = (next: 'upload' | 'path') => {
		pending.current?.abort();
		setProgress(null);
		setError('');
		setMode(next);
		onChange('');
	};

	const upload = async (file?: File) => {
		if (!file) return;
		pending.current?.abort();
		onChange('');
		setError('');
		setProgress(null);
		if (file.size === 0 || file.size > 1024 ** 3) {
			setError(
				file.size === 0
					? 'Choose a non-empty database file.'
					: 'Database uploads are limited to 1 GiB.',
			);
			return;
		}
		const controller = new AbortController();
		pending.current = controller;
		setProgress(0);
		try {
			const result = await connectionsApi.upload(type, file, controller.signal, (percent) => {
				if (!controller.signal.aborted) setProgress(percent);
			});
			if (controller.signal.aborted) return;
			if (result.error || !result.file_path)
				setError(result.message || 'Database upload failed.');
			else {
				onUploaded(result.file_path);
				onChange(result.file_path);
			}
		} catch {
			if (!controller.signal.aborted) setError('Database upload failed.');
		} finally {
			if (!controller.signal.aborted) setProgress(null);
		}
	};

	return (
		<fieldset className="flex flex-col gap-2">
			<legend className="mb-2 text-sm font-medium text-heading dark:text-zinc-200">
				Database file source
			</legend>
			<div className="flex flex-wrap gap-x-5 gap-y-2 text-sm text-body dark:text-zinc-300">
				{(['upload', 'path'] as const).map((option) => (
					<label key={option} className="flex cursor-pointer items-center gap-2">
						<input
							type="radio"
							name="database-file-source"
							checked={mode === option}
							onChange={() => changeMode(option)}
							className="accent-[#76b900]"
						/>
						{option === 'upload' ? 'Upload database file' : 'Shared directory path'}
					</label>
				))}
			</div>
			{mode === 'upload' ? (
				<>
					<label className="block">
						<input
							type="file"
							aria-label="Upload database file"
							className={className}
							onClick={(event) => {
								event.currentTarget.value = '';
							}}
							onChange={(event) => {
								void upload(event.currentTarget.files?.[0]);
							}}
						/>
					</label>
					<p role="status" className="text-xs text-secondary dark:text-zinc-400">
						{progress !== null
							? progress === 100
								? 'Validating database file…'
								: `Uploading ${progress}%`
							: value
								? isUploadedPath(value)
									? `Current file: ${uploadName(value)} (version ${uploadVersion(value)})`
									: `Uploaded file: ${uploadName(value)}`
								: 'Select a standalone database file (up to 1 GiB).'}
					</p>
					{error && (
						<p role="alert" className="text-xs text-red-600 dark:text-red-400">
							{error}
						</p>
					)}
				</>
			) : (
				<label className="flex flex-col gap-1.5">
					<span className="text-sm font-medium text-heading dark:text-zinc-200">
						{field.label} *
					</span>
					<input
						value={value}
						onChange={(event) => onChange(event.target.value)}
						className={className}
						data-testid="connection-field-file_path"
						placeholder={field.placeholder}
						autoComplete="off"
					/>
					{field.hint && (
						<span className="text-xs text-secondary dark:text-zinc-400">
							{field.hint}
						</span>
					)}
				</label>
			)}
		</fieldset>
	);
};
