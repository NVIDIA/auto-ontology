// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import type { ConversationUploadStatus, DocumentStatus, UploadKind } from '@/enums/documents';
import type { TagAuthor } from '@/types/tags';

type UploadedFileBase = {
	id: string;
	name: string;
	file_name: string;
	/** The extension in upper case; empty when the name has none. */
	file_type: string;
	size_bytes: number;
	error: string | null;
	/** The uploader's user id; null for an upload that reached the backend without the gateway. */
	uploaded_by: string | null;
	/** The account `uploaded_by` names, added by the gateway. Null when it names none. */
	uploaded_by_user?: TagAuthor | null;
	/** ISO 8601. For a conversation, also when the current attempt started: a replace resets it. */
	uploaded_at: string;
};

/** A transcript. Chat recalls it for its uploader alone. */
export type UploadedConversation = UploadedFileBase & {
	kind: UploadKind.Conversation;
	status: ConversationUploadStatus;
	conversation: {
		conversation_id: string;
		/** Turns written; 0 until the ingest finishes, and for one that failed. */
		turns: number;
		/** ISO 8601 of the last graph that finished building. */
		graph_built_at: string | null;
		/** A file someone uploaded, or a chat from the app the ingestion service remembered. */
		origin: 'upload' | 'app';
	};
	document: null;
};

/** Any other file. Everyone can search it. */
export type UploadedDocument = UploadedFileBase & {
	kind: UploadKind.Document;
	status: DocumentStatus;
	conversation: null;
	document: {
		/** The same for every version of the document. */
		document_key: string;
		/** The version this one takes over from once it is ready; null for the current version. */
		replaces_id: string | null;
		/** An update is listed beside this version; deleting this one deletes both. */
		has_update: boolean;
		page_count: number | null;
		chunk_count: number | null;
		chunks_reused: number | null;
		picture_count: number | null;
		pictures_read: number | null;
		pictures_skipped: number | null;
		parser: string | null;
		parser_version: string | null;
		embedding_model: string | null;
	};
};

/** One uploaded file, as `/api/documents` lists it. */
export type UploadedFile = UploadedConversation | UploadedDocument;

/**
 * What the File Management page tells apart about an upload, as the backend
 * filters and orders by it: finer than `status`, which says neither which step
 * of a conversation failed nor that an ingest outlived its lease. `ready`,
 * `deleting` and `delete_failed` are either kind's.
 */
export type UploadedFileState =
	| 'ingesting'
	| 'ingest_stalled'
	| 'ingested'
	| 'building'
	| 'queued'
	| 'parsing'
	| 'embedding'
	| 'ready'
	| 'build_failed'
	| 'ingest_failed'
	| 'failed'
	| 'deleting'
	| 'delete_failed';

export type UploadedFileSort = 'name' | 'type' | 'status' | 'size' | 'uploaded_by' | 'uploaded_at';

export type UploadedFileListParams = {
	/** A case-insensitive substring of the file name. */
	query?: string;
	/** Upper-case extensions, or `none` for a name without one. */
	fileTypes?: string[];
	states?: UploadedFileState[];
	sortBy?: UploadedFileSort;
	descending?: boolean;
	skip?: number;
	limit?: number;
};

/** One page of the uploaded files, and what the page needs about all of them. */
export type UploadedFilePage = {
	data: UploadedFile[];
	count: number;
	/** Every file matching the filters, not just this page. */
	total: number;
	/** The file types among every uploaded file, whatever the filters. */
	file_types: string[];
	/** The states among every uploaded file, whatever the filters, in the order a file moves through them. */
	states: UploadedFileState[];
	/** Files still being processed or deleted; while there are any, the page looks again. */
	processing: number;
	/** Upper-case file types this deployment cannot read, as `PDF` without a Parse endpoint. */
	unavailable_types: string[];
};

/** The file a delete removed. */
export type DeletedUploadedFile = {
	id: string;
	kind: UploadKind;
};

export type DocumentUploadInput = {
	file: File;
	/** Replace the conversation or document if it is already uploaded. */
	replace?: boolean;
};

/** A markdown table of a document passage, its cells as plain text. */
export type PassageTableContent = { header: string[]; rows: string[][] };

/** A run of a document passage: its own text, or a table in it. */
export type PassageBlock =
	| { type: 'text'; text: string }
	| ({ type: 'table' } & PassageTableContent);
