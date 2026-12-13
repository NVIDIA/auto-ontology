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
	/** ISO 8601 of the running build's last heartbeat; null when none is running. */
	build_heartbeat_at?: string | null;
	/** ISO 8601 of when the current build attempt was claimed. */
	build_claimed_at?: string | null;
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
