// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { ConversationUploadStatus, UploadKind } from '@/enums/documents';
import { ingestLapsed, isProcessing } from '@/lib/queries/documents';
import type {
	UploadedConversation,
	UploadedFile,
	UploadedFileSort,
	UploadedFileState,
} from '@/types/documents';

export type FileSortField = 'name' | 'type' | 'status' | 'size' | 'uploadedBy' | 'uploadedAt';

/** What an upload's uploader renders as; no account reads as the rest of the app's authors do. */
export const uploaderName = (upload: UploadedFile): string =>
	upload.uploaded_by_user?.name || upload.uploaded_by_user?.email || 'Auto Generated';

/** Its turns are in, so its graph can be built again: a ready one, or one whose build failed. */
export const canRebuild = (upload: UploadedConversation): boolean =>
	upload.conversation.turns > 0 &&
	(upload.status === ConversationUploadStatus.Ready ||
		upload.status === ConversationUploadStatus.Failed);

/** The Status filter's options are these states, which the backend filters by. */
export const STATE_LABEL: Record<UploadedFileState, string> = {
	ingesting: 'Ingesting',
	ingest_stalled: 'Ingest stalled',
	ingested: 'Waiting for graph',
	building: 'Building graph',
	queued: 'Queued',
	parsing: 'Reading file',
	embedding: 'Indexing',
	ready: 'Ready',
	build_failed: 'Graph build failed',
	ingest_failed: 'Ingest failed',
	failed: 'Failed',
	deleting: 'Deleting',
	delete_failed: 'Delete failed',
};

/**
 * The upload's state as the backend reads it. A failed build kept its turns; a
 * failed ingest has none. A failed delete stays deleting.
 */
export const uploadState = (upload: UploadedFile): UploadedFileState => {
	if (upload.status === 'deleting' && upload.error) return 'delete_failed';
	if (upload.kind === UploadKind.Document) return upload.status;
	// An ingest that outlived its lease is not coming back by itself.
	if (upload.status === ConversationUploadStatus.Ingesting && ingestLapsed(upload, Date.now()))
		return 'ingest_stalled';
	if (upload.status !== ConversationUploadStatus.Failed) return upload.status;
	return upload.conversation.turns > 0 ? 'build_failed' : 'ingest_failed';
};

export const statusLabel = (upload: UploadedFile): string => STATE_LABEL[uploadState(upload)];

/** What the status pill's tooltip adds; undefined when the label says it all. */
export const statusDetail = (upload: UploadedFile): string | undefined => {
	if (upload.kind === UploadKind.Document && upload.document.replaces_id != null) {
		// An update is listed beside the version it is to replace until it is ready.
		if (isProcessing(upload) && upload.status !== 'deleting')
			return 'This is an update. The version it replaces is kept until it is ready.';
		if (upload.status === 'failed')
			return `${upload.error ?? 'The update failed.'} The version it was to replace is kept.`;
	}
	if (upload.error) return upload.error;
	return uploadState(upload) === 'ingest_stalled'
		? 'This ingest has run for over an hour and will not finish. Delete the file and upload it again.'
		: undefined;
};

/** Who can find the file's content: a transcript is its uploader's memory, a document everyone's. */
export const visibilityLabel = (upload: UploadedFile): string =>
	upload.kind === UploadKind.Conversation ? 'Private to uploader' : 'Shared with everyone';

export const deleteMessage = (upload: UploadedFile): string => {
	const ask = `Are you sure you want to delete "${upload.file_name}"?`;
	const undo = 'This action cannot be undone.';
	if (upload.kind === UploadKind.Conversation)
		return `${ask} Its turns and graph are removed with it. ${undo}`;
	if (upload.document.replaces_id != null)
		return `${ask} Only this update is removed; the previous version stays. ${undo}`;
	const update = upload.document.has_update ? ' The update uploaded for it is deleted too.' : '';
	return `${ask} Its content will no longer be searchable.${update} ${undo}`;
};

/** Why Rebuild Graph is unavailable for an upload; undefined when it is available. */
export const rebuildBlockedReason = (upload: UploadedConversation): string | undefined => {
	if (canRebuild(upload)) return undefined;
	if (uploadState(upload) === 'delete_failed')
		return 'The delete stopped with an error. Delete the file again.';
	// An ingest still running has no turns yet either; it is waited for, not redone.
	if (isProcessing(upload)) return 'Available once the current step has finished.';
	if (upload.conversation.turns === 0)
		return 'Nothing to rebuild: no turns were ingested from this file. Delete it and upload it again.';
	return 'Available once the current step has finished.';
};

/** How the backend names each order the Sort menu offers. */
export const SORT_PARAM: Record<FileSortField, UploadedFileSort> = {
	name: 'name',
	type: 'type',
	status: 'status',
	size: 'size',
	uploadedBy: 'uploaded_by',
	uploadedAt: 'uploaded_at',
};

/** The File type filter's value for a name without an extension. */
export const NO_FILE_TYPE = 'none';

/** A File type filter option as the column shows it. */
export const fileTypeLabel = (value: string): string => (value === NO_FILE_TYPE ? '—' : value);

/** What can follow the last dot for it to be an extension; the backend reads names the same way. */
const EXTENSION = /^[A-Za-z0-9_-]+$/;

/**
 * Index of the extension's dot; -1 when there is none. A leading dot (".env") is
 * a name, not an extension, and so is text a comma-separated filter could not
 * carry ("report.data,old").
 */
const extensionDot = (fileName: string): number => {
	const dot = fileName.lastIndexOf('.');
	return dot > 0 && EXTENSION.test(fileName.slice(dot + 1)) ? dot : -1;
};

/** The file name without its last extension: "notes.final.csv" is "notes.final". */
export const baseName = (fileName: string): string => {
	const dot = extensionDot(fileName);
	return dot === -1 ? fileName : fileName.slice(0, dot);
};

/** The File type column's extension, so the filter matches what the table shows. */
export const typeLabel = (upload: UploadedFile): string => upload.file_type || '—';

/**
 * What the File name column shows per upload id: the name without its extension,
 * or the whole name when another file would read the same. Uploads are told apart
 * case-sensitively, so "report.csv" and "report.CSV" are two files that both read
 * "report" and "CSV".
 */
export const shownNames = (uploads: UploadedFile[]): Map<string, string> => {
	const looks = (upload: UploadedFile) =>
		`${baseName(upload.file_name)}\u0000${upload.file_type}`;
	const namesByLook = new Map<string, Set<string>>();
	for (const upload of uploads) {
		const names = namesByLook.get(looks(upload)) ?? new Set<string>();
		names.add(upload.file_name);
		namesByLook.set(looks(upload), names);
	}
	return new Map(
		uploads.map((upload) => [
			upload.id,
			(namesByLook.get(looks(upload))?.size ?? 0) > 1
				? upload.file_name
				: baseName(upload.file_name),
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
