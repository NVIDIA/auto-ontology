// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { ConversationUploadStatus } from '@/enums/conversationUploads';
import type { ConversationUpload } from '@/types/conversationUploads';

export type FileSortField = 'name' | 'scope' | 'status' | 'size' | 'uploadedBy' | 'uploadedAt';

/** What an upload's uploader renders as; no account reads as the rest of the app's authors do. */
export const uploaderName = (upload: ConversationUpload): string =>
	upload.origin === 'app'
		? 'App chat'
		: upload.uploaded_by_user?.name || upload.uploaded_by_user?.email || 'Auto Generated';

const MAX_SCOPE_CHARS = 63;

/**
 * The scope name the backend makes of a value (`name_from` in the upload
 * service), so the name offered for a new scope is the one it will get.
 */
export const scopeName = (value: string): string =>
	value
		.toLowerCase()
		.replace(/[^a-z0-9]+/g, '_')
		.replace(/^_+|_+$/g, '')
		.slice(0, MAX_SCOPE_CHARS)
		.replace(/_+$/, '');

/** The file's name without its folder or extension: the backend's default scope. */
export const fileStem = (fileName: string): string => {
	const base = fileName.split(/[\\/]/).pop() ?? fileName;
	const dot = base.lastIndexOf('.');
	return dot > 0 ? base.slice(0, dot) : base;
};

/** Its turns are in, so its graph can be built again: a ready one, or one whose build failed. */
export const canRebuild = (upload: ConversationUpload): boolean =>
	upload.turns > 0 &&
	(upload.status === ConversationUploadStatus.Ready ||
		upload.status === ConversationUploadStatus.Failed);

export const STATUS_LABEL: Record<ConversationUploadStatus, string> = {
	[ConversationUploadStatus.Ingesting]: 'Ingesting',
	[ConversationUploadStatus.Ingested]: 'Waiting for graph',
	[ConversationUploadStatus.Building]: 'Building graph',
	[ConversationUploadStatus.Ready]: 'Ready',
	[ConversationUploadStatus.Failed]: 'Failed',
	[ConversationUploadStatus.Deleting]: 'Deleting',
};

/** A failed build kept its turns; a failed ingest has none. A failed delete stays deleting. */
export const statusLabel = (upload: ConversationUpload): string => {
	if (upload.status === ConversationUploadStatus.Deleting && upload.error) return 'Delete failed';
	if (upload.status !== ConversationUploadStatus.Failed) return STATUS_LABEL[upload.status];
	return upload.turns > 0 ? 'Graph build failed' : 'Ingest failed';
};

export const formatFileSize = (bytes: number): string => {
	if (bytes < 1024) return `${bytes} B`;
	const units = ['KB', 'MB', 'GB'];
	let value = bytes / 1024;
	let unit = 0;
	while (value >= 1024 && unit < units.length - 1) {
		value /= 1024;
		unit += 1;
	}
	return `${value >= 10 ? Math.round(value) : value.toFixed(1)} ${units[unit]}`;
};
