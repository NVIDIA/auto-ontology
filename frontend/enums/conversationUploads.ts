// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * Where an uploaded conversation is on its way to being searchable, as the
 * backend's `ConversationUploadStatus` names it.
 *
 * `Ingested` is searchable by its turns already, and waiting for its graph;
 * `Building` and `Ready` are that graph. A failed build keeps its turns.
 * `Deleting` is held while its turns and graph are cleared, and kept with an
 * error when that stopped part way, until it is deleted again.
 */
export enum ConversationUploadStatus {
	Ingesting = 'ingesting',
	Ingested = 'ingested',
	Building = 'building',
	Ready = 'ready',
	Failed = 'failed',
	Deleting = 'deleting',
}
