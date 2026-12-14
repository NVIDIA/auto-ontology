// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * The File Management page's reads: the uploaded conversations, and the
 * databases a new one can be attached to.
 */

import { queryOptions, type QueryClient } from '@tanstack/react-query';

import { conversationUploadsApi } from '@/api/conversationUploads';
import { datasources } from '@/api/datasources';
import { ConversationUploadStatus } from '@/enums/conversationUploads';
import type { ConversationUpload } from '@/types/conversationUploads';

const UPLOADS_KEY = ['conversation-uploads'] as const;
const SCOPES_KEY = ['conversation-uploads', 'scopes'] as const;

/** Often enough to see a graph finish; the ingest itself is awaited, not polled. */
const POLL_MS = 5000;

/**
 * The backend's ingest lease. An upload still `ingesting` past it belongs to a
 * process that died, and will not move on by itself.
 */
const INGEST_LEASE_MS = 60 * 60 * 1000;

const ingestLapsed = (upload: ConversationUpload, now: number): boolean =>
	now - Date.parse(upload.uploaded_at) > INGEST_LEASE_MS;

/** Still on its way to a graph: the list keeps polling while any upload is. */
export const isProcessing = (upload: ConversationUpload, now: number = Date.now()): boolean =>
	(upload.status === ConversationUploadStatus.Ingesting && !ingestLapsed(upload, now)) ||
	upload.status === ConversationUploadStatus.Ingested ||
	upload.status === ConversationUploadStatus.Building ||
	// A delete that recorded an error has stopped; it waits to be deleted again.
	(upload.status === ConversationUploadStatus.Deleting && !upload.error);

const readUploads = async (): Promise<ConversationUpload[]> => {
	const res = await conversationUploadsApi.list();
	if (res.error) throw new Error(res.message ?? 'Failed to load the uploaded files.');
	return res.data ?? [];
};

const readScopes = async (): Promise<string[]> => {
	const res = await datasources.getDBs();
	if (res.error) throw new Error(res.message ?? 'Failed to load the databases.');
	return (res.data ?? []).map((database) => database.name).sort();
};

export const conversationUploadQueries = {
	/** Re-read while any upload is still on its way to a graph, and not otherwise. */
	list: () =>
		queryOptions({
			queryKey: UPLOADS_KEY,
			queryFn: readUploads,
			refetchInterval: (query) =>
				(query.state.data ?? []).some((upload) => isProcessing(upload)) ? POLL_MS : false,
		}),

	/** Every database's name: the scopes a file can be attached to. */
	scopes: () =>
		queryOptions({
			queryKey: SCOPES_KEY,
			queryFn: readScopes,
		}),
};

/** After an upload, a rebuild or a delete; a prefix match, so the scopes re-read too. */
export const invalidateConversationUploads = (queryClient: QueryClient): Promise<void> =>
	queryClient.invalidateQueries({ queryKey: UPLOADS_KEY });
