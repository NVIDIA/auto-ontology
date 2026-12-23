// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { pageQuery, requests } from './requests';
import type {
	ConversationUpload,
	ConversationUploadInput,
	ConversationUploadListParams,
	ConversationUploadPage,
	DeletedConversationUpload,
} from '@/types/conversationUploads';

export const conversationUploadsApi = {
	/** One page of the uploaded files; filters left empty are left out of the URL. */
	list: ({
		query,
		fileTypes = [],
		states = [],
		sortBy,
		descending,
		skip,
		limit,
	}: ConversationUploadListParams = {}) =>
		requests.get<ConversationUploadPage>('conversation-uploads', {
			...(query ? { query } : {}),
			...(fileTypes.length > 0 ? { file_types: fileTypes } : {}),
			...(states.length > 0 ? { states } : {}),
			...(sortBy ? { sort_by: sortBy } : {}),
			...(descending != null ? { descending } : {}),
			...pageQuery({ skip, limit }),
		}),

	/**
	 * Uploads one conversation file and waits for its turns to be ingested; the
	 * graph is built after this returns. A 409 means the scope already has the
	 * conversation (`code` is `exists`, and `replace` gets past it), or it is
	 * still being processed or changed meanwhile (`in_progress`, `lost`), a
	 * requested conversation id is another user's (`owned`), or the file is
	 * already in several scopes and none was named (`ambiguous`).
	 */
	upload: ({ file, databaseName, replace = false }: ConversationUploadInput) => {
		const formData = new FormData();
		formData.append('file', file);
		if (databaseName != null && databaseName.trim() !== '') {
			formData.append('database_name', databaseName.trim());
		}
		return requests.postForm<{ data: ConversationUpload }>('conversation-uploads', formData, {
			replace,
		});
	},

	/** Queues the upload's graph to be built again. */
	rebuild: (uploadId: string) =>
		requests.post<{ data: ConversationUpload }>(
			`conversation-uploads/${encodeURIComponent(uploadId)}/rebuild`,
		),

	delete: (uploadId: string) =>
		requests.delete<{ data: DeletedConversationUpload }>(
			`conversation-uploads/${encodeURIComponent(uploadId)}`,
		),
};
