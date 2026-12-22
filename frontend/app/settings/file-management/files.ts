// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { ConversationUploadStatus } from '@/enums/conversationUploads';
import { ingestLapsed, isProcessing } from '@/lib/queries/conversationUploads';
import type { ConversationUpload } from '@/types/conversationUploads';

export type FileSortField = 'name' | 'type' | 'status' | 'size' | 'uploadedBy' | 'uploadedAt';

/** What an upload's uploader renders as; no account reads as the rest of the app's authors do. */
export const uploaderName = (upload: ConversationUpload): string =>
	upload.uploaded_by_user?.name || upload.uploaded_by_user?.email || 'Auto Generated';

/** Its turns are in, so its graph can be built again: a ready one, or one whose build failed. */
export const canRebuild = (upload: ConversationUpload): boolean =>
	upload.turns > 0 &&
	(upload.status === ConversationUploadStatus.Ready ||
		upload.status === ConversationUploadStatus.Failed);

/** Why Rebuild Graph is unavailable for an upload; undefined when it is available. */
export const rebuildBlockedReason = (upload: ConversationUpload): string | undefined => {
	if (canRebuild(upload)) return undefined;
	// An ingest still running has no turns yet either; it is waited for, not redone.
	if (isProcessing(upload)) return 'Available once the current step has finished.';
	if (upload.turns === 0)
		return 'Nothing to rebuild: no turns were ingested from this file. Delete it and upload it again.';
	return 'Available once the current step has finished.';
};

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
	// An ingest that outlived its lease is not coming back by itself.
	if (upload.status === ConversationUploadStatus.Ingesting && ingestLapsed(upload, Date.now()))
		return 'Ingest stalled';
	if (upload.status !== ConversationUploadStatus.Failed) return STATUS_LABEL[upload.status];
	return upload.turns > 0 ? 'Graph build failed' : 'Ingest failed';
};

/** Index of the extension's dot; -1 when there is none. A leading dot (".env") is a name, not an extension. */
const extensionDot = (fileName: string): number => {
	const dot = fileName.lastIndexOf('.');
	return dot > 0 && dot < fileName.length - 1 ? dot : -1;
};

/** The file name without its last extension: "notes.final.csv" is "notes.final". */
export const baseName = (fileName: string): string => {
	const dot = extensionDot(fileName);
	return dot === -1 ? fileName : fileName.slice(0, dot);
};

/** The extension as shown in the File type column ("CSV"); empty when the name has none. */
export const fileType = (fileName: string): string => {
	const dot = extensionDot(fileName);
	return dot === -1 ? '' : fileName.slice(dot + 1).toUpperCase();
};

/**
 * What the File name column shows per upload id: the name without its extension,
 * or the whole name when another file would read the same. Uploads are told apart
 * case-sensitively, so "report.csv" and "report.CSV" are two files that both read
 * "report" and "CSV".
 */
export const shownNames = (uploads: ConversationUpload[]): Map<string, string> => {
	const looks = (fileName: string) => `${baseName(fileName)}\u0000${fileType(fileName)}`;
	const namesByLook = new Map<string, Set<string>>();
	for (const { file_name } of uploads) {
		const names = namesByLook.get(looks(file_name)) ?? new Set<string>();
		names.add(file_name);
		namesByLook.set(looks(file_name), names);
	}
	return new Map(
		uploads.map(({ id, file_name }) => [
			id,
			(namesByLook.get(looks(file_name))?.size ?? 0) > 1 ? file_name : baseName(file_name),
		]),
	);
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
