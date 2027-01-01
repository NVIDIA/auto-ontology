// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { pageQuery, requests } from './requests';
import type { DocumentCitation, DocumentPassage } from '@/types/chat';
import type {
	DeletedUploadedFile,
	DocumentUploadInput,
	UploadedFile,
	UploadedFileListParams,
	UploadedFilePage,
} from '@/types/documents';

/** Every uploaded file, conversation transcripts included. */
export const documentsApi = {
	/** One page of the uploaded files; filters left empty are left out of the URL. */
	list: ({
		query,
		fileTypes = [],
		states = [],
		sortBy,
		descending,
		skip,
		limit,
	}: UploadedFileListParams = {}) =>
		requests.get<UploadedFilePage>('documents', {
			...(query ? { query } : {}),
			...(fileTypes.length > 0 ? { file_types: fileTypes } : {}),
			...(states.length > 0 ? { states } : {}),
			...(sortBy ? { sort_by: sortBy } : {}),
			...(descending != null ? { descending } : {}),
			...pageQuery({ skip, limit }),
		}),

	/**
	 * Uploads one file; the backend tells a transcript from a document by its
	 * content. A transcript's turns are ingested before this returns and its
	 * graph is built after; a document is only queued, or returned as it is when this very file is
	 * already uploaded and `replace` is not set. A 409 means the file
	 * is already uploaded (`code` is `exists`, and `replace` gets past it), or
	 * it is still being processed (`in_progress`). A transcript is also refused
	 * when it changed meanwhile (`lost`), its conversation id is another user's
	 * (`owned`), or the uploader has several copies of it (`ambiguous`).
	 */
	upload: ({ file, replace = false }: DocumentUploadInput) => {
		const formData = new FormData();
		formData.append('file', file);
		return requests.postForm<{ data: UploadedFile }>('documents', formData, { replace });
	},

	/** Opens the passage a chat answer cites, if the document still has that text. */
	passage: ({ document_key, ordinal, content_hash }: DocumentCitation) =>
		requests.get<{ data: DocumentPassage }>('documents/passage', {
			document_key,
			ordinal,
			content_hash,
		}),

	/** Queues a conversation's graph to be built again; a document has none. */
	rebuild: (id: string) =>
		requests.post<{ data: UploadedFile }>(`documents/${encodeURIComponent(id)}/rebuild`),

	delete: (id: string) =>
		requests.delete<{ data: DeletedUploadedFile }>(`documents/${encodeURIComponent(id)}`),
};
