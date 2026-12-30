// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { describe, expect, it } from 'vitest';
import { ConversationUploadStatus, DocumentStatus, UploadKind } from '@/enums/documents';
import { isProcessing } from '@/lib/queries/documents';
import type { UploadedConversation, UploadedDocument } from '@/types/documents';
import {
	canRebuild,
	deleteMessage,
	shownNames,
	statusDetail,
	statusLabel,
	typeLabel,
	uploadState,
	visibilityLabel,
} from './files';

const base = {
	id: '1',
	name: 'report',
	size_bytes: 10,
	error: null,
	uploaded_by: null,
	uploaded_at: new Date().toISOString(),
};

const conversation = (
	change: Partial<UploadedConversation> = {},
	turns = 4,
): UploadedConversation => ({
	...base,
	file_name: 'report.json',
	file_type: 'JSON',
	kind: UploadKind.Conversation,
	status: ConversationUploadStatus.Ready,
	conversation: { conversation_id: 'c', turns, graph_built_at: null, origin: 'upload' },
	document: null,
	...change,
});

const uploadedDocument = (
	change: Partial<UploadedDocument> = {},
	replacesId: string | null = null,
): UploadedDocument => ({
	...base,
	file_name: 'report.docx',
	file_type: 'DOCX',
	kind: UploadKind.Document,
	status: DocumentStatus.Ready,
	conversation: null,
	document: {
		document_key: 'k',
		replaces_id: replacesId,
		has_update: false,
		page_count: null,
		chunk_count: null,
		chunks_reused: null,
		picture_count: null,
		pictures_read: null,
		pictures_skipped: null,
		parser: null,
		parser_version: null,
		embedding_model: null,
	},
	...change,
});

describe('document states', () => {
	it.each([
		[DocumentStatus.Queued, 'Queued', true],
		[DocumentStatus.Parsing, 'Reading file', true],
		[DocumentStatus.Embedding, 'Indexing', true],
		[DocumentStatus.Ready, 'Ready', false],
		[DocumentStatus.Failed, 'Failed', false],
		[DocumentStatus.Deleting, 'Deleting', true],
	])('%s reads as %s', (status, label, processing) => {
		const upload = uploadedDocument({ status });
		expect(statusLabel(upload)).toBe(label);
		expect(isProcessing(upload)).toBe(processing);
	});

	it('tells a delete that stopped with an error', () => {
		const upload = uploadedDocument({ status: DocumentStatus.Deleting, error: 'boom' });
		expect(uploadState(upload)).toBe('delete_failed');
		expect(isProcessing(upload)).toBe(false);
	});

	it('says the replaced version is kept while an update runs or when it fails', () => {
		expect(statusDetail(uploadedDocument({ status: DocumentStatus.Parsing }, 'old'))).toContain(
			'kept until it is ready',
		);
		const failed = uploadedDocument({ status: DocumentStatus.Failed, error: 'Bad.' }, 'old');
		expect(statusDetail(failed)).toBe('Bad. The version it was to replace is kept.');
		expect(statusDetail(uploadedDocument())).toBeUndefined();
	});
});

describe('conversation states', () => {
	it('tells a failed build from a failed ingest by its turns', () => {
		const failed = { status: ConversationUploadStatus.Failed };
		expect(uploadState(conversation(failed))).toBe('build_failed');
		expect(uploadState(conversation(failed, 0))).toBe('ingest_failed');
		expect(canRebuild(conversation(failed))).toBe(true);
		expect(canRebuild(conversation(failed, 0))).toBe(false);
	});

	it('reads an ingest past its lease as stalled', () => {
		const upload = conversation({
			status: ConversationUploadStatus.Ingesting,
			uploaded_at: new Date(Date.now() - 2 * 60 * 60 * 1000).toISOString(),
		});
		expect(uploadState(upload)).toBe('ingest_stalled');
		expect(isProcessing(upload)).toBe(false);
	});
});

describe('what a row says about its kind', () => {
	it('marks a conversation private and a document shared', () => {
		expect(visibilityLabel(conversation())).toBe('Private to uploader');
		expect(visibilityLabel(uploadedDocument())).toBe('Shared with everyone');
	});

	it('shows the extension, or a dash without one', () => {
		expect(typeLabel(conversation())).toBe('JSON');
		expect(typeLabel(uploadedDocument({ file_type: '' }))).toBe('—');
	});

	it('names what a delete removes', () => {
		expect(deleteMessage(conversation())).toContain('turns and graph');
		expect(deleteMessage(uploadedDocument())).toContain('no longer be searchable');
		expect(deleteMessage(uploadedDocument({}, 'old'))).toContain('previous version stays');
	});

	it('says that an update goes with the version it was to replace', () => {
		const current = uploadedDocument();
		expect(deleteMessage(current)).not.toContain('update');
		current.document.has_update = true;
		expect(deleteMessage(current)).toContain('The update uploaded for it is deleted too.');
	});
});

describe('shownNames', () => {
	it('drops the extension unless two files would read the same', () => {
		const names = shownNames([
			uploadedDocument({ id: 'a', file_name: 'x.docx' }),
			uploadedDocument({ id: 'b', file_name: 'y.docx' }),
			uploadedDocument({ id: 'c', file_name: 'y.DOCX' }),
			conversation({ id: 'd', file_name: 'x.json' }),
		]);
		expect(Object.fromEntries(names)).toEqual({
			a: 'x',
			b: 'y.docx',
			c: 'y.DOCX',
			d: 'x',
		});
	});
});
