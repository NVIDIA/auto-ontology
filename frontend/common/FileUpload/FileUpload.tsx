// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import { useRef, useState, type ChangeEvent, type DragEvent } from 'react';
import { Button } from '@/common/Button';
import { Icon, IconName } from '@/common/icons';
import { Spinner } from '@/common/Spinner';
import { Text } from '@/common/Text';
import { TextVariant } from '@/enums/text';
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
		<div
			onDragOver={handleDragOver}
			onDragLeave={handleDragLeave}
			onDrop={handleDrop}
			aria-disabled={disabled || undefined}
			aria-busy={uploading || undefined}
			className={`flex min-h-[200px] flex-col items-center justify-center gap-2.5 rounded-lg border border-dashed px-3 py-5 text-center transition-colors focus-visible:ring-2 focus-visible:ring-action/40 focus-visible:outline-none ${
				disabled
					? `cursor-default border-text-edit bg-surface-text-edit ${uploading ? '' : 'opacity-60'}`
					: `${
							isDragOver
								? 'border-action bg-action-light-hover'
								: 'border-text-edit bg-surface-text-edit hover:border-link'
						}`
			} ${className}`}
		>
			{uploading ? <Spinner aria-label="Uploading" /> : null}
			{value ? (
				<div className="flex items-center gap-2">
					<span className="text-sm font-semibold text-heading">{value.name}</span>
					<Button
						theme={ButtonTheme.IconNeutral}
						size={Size.SMALL}
						iconOnly
						type="button"
						disabled={disabled}
						onClick={(event) => {
							event.stopPropagation();
							handleClear();
						}}
						aria-label="Remove selected file"
					>
						<Icon name={IconName.Close} className="h-6 w-6" />
					</Button>
				</div>
			) : (
				<>
					<div className="text-sm text-body">
						<Text as="p" variant={TextVariant.Strong} text="Drag and drop" />
						<Text as="p" variant={TextVariant.Body} text="-or-" />
					</div>
					{uploading ? null : (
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
					)}
					{description ? (
						<Text as="p" variant={TextVariant.Note} text={description} />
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
	);
};
