// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import { useRef, useState, type ChangeEvent, type DragEvent } from 'react';
import { Button } from '@/common/Button';
import { Icon, IconName } from '@/common/icons';
import { Spinner } from '@/common/Spinner';
import { ButtonTheme, Size } from '@/enums/button';

export type FileUploadProps = {
	/** Currently selected file, or `null` when the zone is empty. */
	value: File | null;
	/** Called with the chosen file (or `null` when cleared). Not called when `validate` rejects the file. */
	onChange: (file: File | null) => void;
	/** Forwarded to the underlying `<input type="file" accept="...">`. */
	accept?: string;
	disabled?: boolean;
	/** Shows the design system's inline spinner in place of the upload icon and locks the zone while the chosen file is being sent. */
	uploading?: boolean;
	/** Leading label, e.g. "Click to upload". */
	label?: string;
	/** Caption under the label, e.g. "YAML files (.yaml, .yml)". */
	description?: string;
	/** Return an error message to reject a file (e.g. wrong extension), or `null` to accept it. */
	validate?: (file: File) => string | null;
	/** An upload failure, shown under the zone with the design system's error mark. */
	error?: string | null;
	/** A confirmation, such as "File uploaded successfully", shown under the zone with the success mark. */
	success?: string | null;
	/** Called with the message returned by `validate` when a file is rejected. */
	onError?: (message: string) => void;
	'aria-label'?: string;
	className?: string;
};

export const FileUpload = ({
	value,
	onChange,
	accept,
	disabled: disabledProp = false,
	uploading = false,
	label = 'Click to upload',
	description,
	validate,
	error = null,
	success = null,
	onError,
	'aria-label': ariaLabel = 'Upload a file',
	className = '',
}: FileUploadProps) => {
	const disabled = disabledProp || uploading;
	const [isDragOver, setIsDragOver] = useState(false);
	const fileInputRef = useRef<HTMLInputElement>(null);

	const applyFile = (file: File | null) => {
		if (disabled) return;
		if (file && validate) {
			const message = validate(file);
			if (message) {
				onError?.(message);
				return;
			}
		}
		onChange(file);
	};

	const handleBrowseClick = () => {
		if (!disabled) fileInputRef.current?.click();
	};

	const handleInputChange = (event: ChangeEvent<HTMLInputElement>) => {
		applyFile(event.target.files?.[0] ?? null);
	};

	const handleClear = () => {
		applyFile(null);
		if (fileInputRef.current) fileInputRef.current.value = '';
	};

	const handleDragOver = (event: DragEvent<HTMLDivElement>) => {
		event.preventDefault();
		if (!disabled) setIsDragOver(true);
	};

	const handleDragLeave = (event: DragEvent<HTMLDivElement>) => {
		event.preventDefault();
		setIsDragOver(false);
	};

	const handleDrop = (event: DragEvent<HTMLDivElement>) => {
		event.preventDefault();
		setIsDragOver(false);
		applyFile(event.dataTransfer.files?.[0] ?? null);
	};

	return (
		<div className="flex flex-col items-stretch gap-2">
			<div
				onDragOver={handleDragOver}
				onDragLeave={handleDragLeave}
				onDrop={handleDrop}
				aria-disabled={disabled || undefined}
				aria-busy={uploading || undefined}
				className={`flex min-h-[160px] flex-col items-center justify-center gap-2 rounded-lg border border-dashed px-4 py-6 text-center transition-colors focus-visible:ring-2 focus-visible:ring-action/40 focus-visible:outline-none ${
					disabled
						? `cursor-default border-link bg-surface-upload ${uploading ? '' : 'opacity-60'}`
						: isDragOver
							? 'border-link-hover bg-surface-upload'
							: `border-link bg-surface-upload hover:border-link-hover ${value ? '' : 'hover:[&_button:enabled]:text-link-hover'}`
				} ${className}`}
			>
				{value ? (
					<div className="flex items-center gap-1 text-sm text-link">
						<span>{value.name}</span>
						<button
							type="button"
							disabled={disabled}
							onClick={(event) => {
								event.stopPropagation();
								handleClear();
							}}
							aria-label="Remove selected file"
							className="cursor-pointer text-link transition-colors hover:text-link-hover disabled:cursor-default disabled:hover:text-link"
						>
							<Icon name={IconName.Trash} className="h-6 w-6" />
						</button>
					</div>
				) : (
					<>
						<div className="flex flex-col items-center gap-2 text-sm text-body">
							<p className="text-sm/5 font-semibold text-body">Drag and drop</p>
							<p className="text-xs/[18px] text-secondary">-or-</p>
						</div>
						<Button
							theme={ButtonTheme.HyperlinkOutline}
							size={Size.REGULAR}
							type="button"
							iconPosition="left"
							disabled={disabled}
							onClick={handleBrowseClick}
							aria-label={ariaLabel}
						>
							<Icon name={IconName.Upload} className="h-6 w-6" />
							{label}
						</Button>
						{description ? (
							<p className="text-xs/[18px] text-secondary">{description}</p>
						) : null}
					</>
				)}
				<input
					ref={fileInputRef}
					type="file"
					accept={accept}
					disabled={disabled}
					onChange={handleInputChange}
					className="hidden"
				/>
			</div>
			{uploading ? (
				<div className="flex items-center gap-1 text-sm text-body">
					<Spinner aria-hidden />
					<span>Uploading file</span>
				</div>
			) : error ? (
				<div role="alert" className="flex items-center gap-1 text-sm text-body">
					<Icon
						name={IconName.StatusError}
						className="h-6 w-6 shrink-0 opacity-60"
						aria-hidden
					/>
					<span>{error}</span>
				</div>
			) : success ? (
				<div role="status" className="flex items-center gap-1 text-sm text-body">
					<Icon
						name={IconName.StatusSuccess}
						className="h-6 w-6 shrink-0 opacity-60"
						aria-hidden
					/>
					<span>{success}</span>
				</div>
			) : null}
		</div>
	);
};
