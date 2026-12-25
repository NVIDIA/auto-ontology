// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/** The File Management page's reads: the uploaded documents and conversations. */

import { keepPreviousData, queryOptions, type QueryClient } from '@tanstack/react-query';

import { documentsApi } from '@/api/documents';
import { ConversationUploadStatus, DocumentStatus, UploadKind } from '@/enums/documents';
import type { UploadedFile, UploadedFileListParams, UploadedFilePage } from '@/types/documents';

const UPLOADS_KEY = ['documents'] as const;

/** Often enough to see a graph or a document finish; a transcript's ingest is awaited, not polled. */
const POLL_MS = 5000;

/**
 * The backend's ingest lease. An upload still `ingesting` past it belongs to a
 * process that died, and will not move on by itself.
 */
const INGEST_LEASE_MS = 60 * 60 * 1000;

/** When an ingest started at `uploaded_at` stops being one that can still finish. */
const ingestLapsesAt = (upload: UploadedFile): number =>
	Date.parse(upload.uploaded_at) + INGEST_LEASE_MS;

export const ingestLapsed = (upload: UploadedFile, now: number): boolean =>
	now > ingestLapsesAt(upload);

/** The next moment an ingest still running lapses; null when none will. */
export const nextIngestLapse = (uploads: UploadedFile[], now: number): number | null => {
	const upcoming = uploads
		.filter((upload) => upload.status === ConversationUploadStatus.Ingesting)
		.map(ingestLapsesAt)
		.filter((at) => at >= now);
	return upcoming.length === 0 ? null : Math.min(...upcoming);
};

const DOCUMENT_STEPS: readonly DocumentStatus[] = [
	DocumentStatus.Queued,
	DocumentStatus.Parsing,
	DocumentStatus.Embedding,
];

/** Still on its way to being ready or gone: the list keeps polling while any upload is. */
export const isProcessing = (upload: UploadedFile, now: number = Date.now()): boolean => {
	if (upload.kind === UploadKind.Document) {
		return (
			DOCUMENT_STEPS.includes(upload.status) ||
			(upload.status === DocumentStatus.Deleting && !upload.error)
		);
	}
	return (
		(upload.status === ConversationUploadStatus.Ingesting && !ingestLapsed(upload, now)) ||
		upload.status === ConversationUploadStatus.Ingested ||
		upload.status === ConversationUploadStatus.Building ||
		// A delete that recorded an error has stopped; it waits to be deleted again.
		(upload.status === ConversationUploadStatus.Deleting && !upload.error)
	);
};

const readUploads = async (params: UploadedFileListParams): Promise<UploadedFilePage> => {
	const res = await documentsApi.list(params);
	if (res.error) throw new Error(res.message ?? 'Failed to load the uploaded files.');
	const {
		data = [],
		count = 0,
		total = 0,
		file_types = [],
		states = [],
		processing = 0,
		unavailable_types = [],
	} = res;
	return { data, count, total, file_types, states, processing, unavailable_types };
};

export const documentQueries = {
	/**
	 * One page of the uploaded files. Re-read only while the backend counts a file
	 * still on its way somewhere, on any page, and then only this page: the poll
	 * costs a page, however many files there are.
	 */
	list: (params: UploadedFileListParams) =>
		queryOptions({
			queryKey: [...UPLOADS_KEY, params],
			queryFn: () => readUploads(params),
			// Another page, search or order keeps the rows on screen until it lands.
			placeholderData: keepPreviousData,
			// The rows and the count are two reads, so a file can finish between them:
			// a row still showing it as processing keeps the poll going too.
			refetchInterval: (query) => {
				const page = query.state.data;
				const pending =
					(page?.processing ?? 0) > 0 ||
					(page?.data ?? []).some((upload) => isProcessing(upload));
				return pending ? POLL_MS : false;
			},
		}),
};

/** After an upload, a rebuild or a delete. */
export const invalidateDocuments = (queryClient: QueryClient): Promise<void> =>
	queryClient.invalidateQueries({ queryKey: UPLOADS_KEY });
