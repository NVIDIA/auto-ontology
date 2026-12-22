// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { requests } from './requests';
import type {
	ConversationUpload,
	ConversationUploadInput,
	DeletedConversationUpload,
} from '@/types/conversationUploads';
import type { ApiResponse } from './types';

export const conversationUploadsApi = {
	list: (): Promise<ApiResponse<ConversationUpload[]>> => requests.get('conversation-uploads'),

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
