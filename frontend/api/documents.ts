// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { pageQuery, requests } from './requests';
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
	 * graph is built after; a document is only queued. A 409 means the scope
	 * already has the file (`code` is `exists`, and `replace` gets past it), or
	 * it is still being processed (`in_progress`). A transcript is also refused
	 * when it changed meanwhile (`lost`), its conversation id is another user's
	 * (`owned`), or it is already in several scopes and none was named
	 * (`ambiguous`).
	 */
	upload: ({ file, databaseName, replace = false }: DocumentUploadInput) => {
		const formData = new FormData();
		formData.append('file', file);
		if (databaseName != null && databaseName.trim() !== '') {
			formData.append('database_name', databaseName.trim());
		}
		return requests.postForm<{ data: UploadedFile }>('documents', formData, { replace });
	},

	/** Queues a conversation's graph to be built again; a document has none. */
	rebuild: (id: string) =>
		requests.post<{ data: UploadedFile }>(`documents/${encodeURIComponent(id)}/rebuild`),

	delete: (id: string) =>
		requests.delete<{ data: DeletedUploadedFile }>(`documents/${encodeURIComponent(id)}`),
};
