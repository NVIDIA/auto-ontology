// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/** Which files the upload dialog takes, and what it says about the ones it or the backend refuses. */

import type { ApiError } from '@/api/types';
import { DocumentStatus, UploadKind } from '@/enums/documents';
import type { UploadedFile } from '@/types/documents';

const SUPPORTED_EXTENSIONS = ['docx', 'pptx', 'html', 'pdf', 'txt', 'md', 'json'];

/** Extensions the backend reads as one of the supported ones. */
const OTHER_SPELLINGS: Record<string, string> = { htm: 'html', markdown: 'md' };

/** The name's extension in lower case, as the supported types spell it; a file named just "json" has none. */
const extensionOf = (fileName: string): string => {
	const dot = fileName.lastIndexOf('.');
	const extension = dot < 0 ? '' : fileName.slice(dot + 1).toLowerCase();
	return OTHER_SPELLINGS[extension] ?? extension;
};

/** The backend names unavailable types in upper case, as the File type column does. */
const isUnavailable = (extension: string, unavailableTypes: string[]): boolean =>
	unavailableTypes.includes(extension.toUpperCase());

export const acceptedExtensions = (unavailableTypes: string[]): string[] =>
	SUPPORTED_EXTENSIONS.filter((extension) => !isUnavailable(extension, unavailableTypes));

/** The file picker's filter: every extension that is accepted, with its dot. */
export const pickerFilter = (unavailableTypes: string[]): string => {
	const accepted = acceptedExtensions(unavailableTypes);
	const others = Object.keys(OTHER_SPELLINGS).filter((other) =>
		accepted.includes(OTHER_SPELLINGS[other]),
	);
	return [...accepted, ...others].map((extension) => `.${extension}`).join(',');
};

export const isAccepted = (fileName: string, unavailableTypes: string[]): boolean =>
	acceptedExtensions(unavailableTypes).includes(extensionOf(fileName));

const formatNames = (extensions: string[]): string =>
	extensions.map((extension) => extension.toUpperCase()).join(', ');

/** The supported types that are off, as "PDF is unavailable: …"; empty when none is. */
const unavailableNote = (unavailableTypes: string[]): string => {
	const off = SUPPORTED_EXTENSIONS.filter((extension) =>
		isUnavailable(extension, unavailableTypes),
	);
	if (off.length === 0) return '';
	return `${formatNames(off)} ${off.length === 1 ? 'is' : 'are'} unavailable: document parsing is not configured.`;
};

/** The line under the file picker. */
export const formatsNote = (unavailableTypes: string[], maxFiles: number): string =>
	[
		`${formatNames(acceptedExtensions(unavailableTypes))} (Max. ${maxFiles} files).`,
		unavailableNote(unavailableTypes),
	]
		.filter(Boolean)
		.join(' ');

/** Why some chosen files were not added; null when all were. */
export const rejectedMessage = (
	refusedNames: string[],
	overLimit: number,
	maxFiles: number,
	unavailableTypes: string[],
): string | null => {
	const count = refusedNames.length + overLimit;
	if (count === 0) return null;
	const added = `${count} ${count === 1 ? 'file was' : 'files were'} not added.`;
	if (refusedNames.length === 0) return `${added} The limit is ${maxFiles} files at a time.`;
	// Every refused file is of a type that would work with parsing set up.
	if (refusedNames.every((name) => isUnavailable(extensionOf(name), unavailableTypes)))
		return `${added} ${unavailableNote(unavailableTypes)}`;
	return `${added} Supported types: ${formatNames(acceptedExtensions(unavailableTypes))}.`;
};

export const ALREADY_UPLOADED =
	'This exact file is already uploaded. Use Replace to have it read again.';

/** Whether an upload's answer is the document already there: a new one is never ready yet. */
export const isAlreadyUploaded = (file: Pick<UploadedFile, 'kind' | 'status'>): boolean =>
	file.kind === UploadKind.Document && file.status === DocumentStatus.Ready;

/** What axios says when the answer carried no reason, as from a gateway's own error page. */
const NO_REASON = /^Request failed with status code \d+$/;

/** Why an upload was refused, in words the uploader can act on. */
export const uploadErrorMessage = ({ status, message }: Partial<ApiError>): string => {
	const reason = message != null && !NO_REASON.test(message) ? message : undefined;
	switch (status) {
		case 413:
			// The reason names the limit: a transcript's is lower than a document's.
			return reason ?? 'The file is too large. Split it into smaller files and upload them.';
		case 422:
			return reason ?? 'The file is not valid, or its type is not supported.';
		case 503:
			// The reason says whether the file may be queued all the same.
			return (
				reason ?? 'File processing is not available right now. Try again in a few minutes.'
			);
		default:
			return reason ?? 'The file could not be uploaded.';
	}
};
