// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import type { ConversationUploadStatus } from '@/enums/conversationUploads';
import type { TagAuthor } from '@/types/tags';

/** One conversation file uploaded through the app, as `/api/conversation-uploads` lists it. */
export type ConversationUpload = {
	id: string;
	/** The memory scope the turns were written under: an existing database, or one made for them. */
	database_name: string;
	conversation_id: string;
	file_name: string;
	size_bytes: number;
	/** Turns written; 0 until the ingest finishes, and for one that failed. */
	turns: number;
	status: ConversationUploadStatus;
	error: string | null;
	/** The uploader's user id; null for an upload that reached the backend without the gateway. */
	uploaded_by: string | null;
	/** The account `uploaded_by` names, added by the gateway. Null when it names none. */
	uploaded_by_user?: TagAuthor | null;
	/** ISO 8601. Also when the current attempt started: a replace resets it. */
	uploaded_at: string;
	/** ISO 8601 of the last graph that finished building. */
	graph_built_at: string | null;
	/** A file someone uploaded, a chat from the app, or a Slack channel, remembered by the ingestion service. */
	origin: 'upload' | 'app' | 'slack';
};

/**
 * What the File Management page tells apart about an upload, as the backend
 * filters and orders by it: finer than `status`, which says neither which step
 * failed nor that an ingest outlived its lease.
 */
export type ConversationUploadState =
	| 'ingesting'
	| 'ingest_stalled'
	| 'ingested'
	| 'building'
	| 'ready'
	| 'build_failed'
	| 'ingest_failed'
	| 'deleting'
	| 'delete_failed';

export type ConversationUploadSort =
	| 'name'
	| 'type'
	| 'status'
	| 'size'
	| 'uploaded_by'
	| 'uploaded_at';

export type ConversationUploadListParams = {
	/** A case-insensitive substring of the file name. */
	query?: string;
	/** Upper-case extensions, or `none` for a name without one. */
	fileTypes?: string[];
	states?: ConversationUploadState[];
	sortBy?: ConversationUploadSort;
	descending?: boolean;
	skip?: number;
	limit?: number;
};

/** One page of the uploaded files, and what the page needs about all of them. */
export type ConversationUploadPage = {
	data: ConversationUpload[];
	count: number;
	/** Every file matching the filters, not just this page. */
	total: number;
	/** The file types among every uploaded file, whatever the filters. */
	file_types: string[];
	/** The states among every uploaded file, whatever the filters, in the order a file moves through them. */
	states: ConversationUploadState[];
	/** Files still ingesting, building or deleting; while there are any, the page looks again. */
	processing: number;
};

/** What a delete removed. `scope_removed` when the upload was the last thing in its scope. */
export type DeletedConversationUpload = {
	database_name: string;
	conversation_id: string;
	scope_removed: boolean;
};

export type ConversationUploadInput = {
	file: File;
	/** An existing database to attach to, or a new scope's name. The backend defaults it to the file's name. */
	databaseName?: string;
	/** Replace the conversation if the scope already has it. */
	replace?: boolean;
};
