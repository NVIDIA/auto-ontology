// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { describe, expect, it } from 'vitest';
import { DocumentStatus, UploadKind } from '@/enums/documents';
import {
	formatsNote,
	isAccepted,
	isAlreadyUploaded,
	pickerFilter,
	rejectedMessage,
	uploadErrorMessage,
} from './uploads';

describe('isAccepted', () => {
	it('takes every supported type, whatever the case', () => {
		for (const name of ['a.docx', 'a.pptx', 'a.html', 'a.PDF', 'a.txt', 'a.md', 'a.json'])
			expect(isAccepted(name, [])).toBe(true);
	});

	it('takes the other spellings the backend reads, and offers them in the picker', () => {
		for (const name of ['a.htm', 'a.MARKDOWN']) expect(isAccepted(name, [])).toBe(true);
		expect(pickerFilter(['PDF'])).toBe('.docx,.pptx,.html,.txt,.md,.json,.htm,.markdown');
	});

	it('refuses other types and names without an extension', () => {
		for (const name of ['a.doc', 'a.xlsx', 'a.jsonl', 'json'])
			expect(isAccepted(name, [])).toBe(false);
	});

	it('refuses only the type that is unavailable', () => {
		expect(isAccepted('a.pdf', ['PDF'])).toBe(false);
		expect(isAccepted('a.docx', ['PDF'])).toBe(true);
	});
});

describe('formatsNote', () => {
	it('lists pdf as unavailable instead of as accepted', () => {
		expect(formatsNote([], 10)).toBe('DOCX, PPTX, HTML, PDF, TXT, MD, JSON (Max. 10 files).');
		expect(formatsNote(['PDF'], 10)).toBe(
			'DOCX, PPTX, HTML, TXT, MD, JSON (Max. 10 files). PDF is unavailable: document parsing is not configured.',
		);
	});
});

describe('rejectedMessage', () => {
	it('says nothing when every file was added', () => {
		expect(rejectedMessage([], 0, 10, [])).toBeNull();
	});

	it('tells an unavailable type, an unsupported one and too many files apart', () => {
		expect(rejectedMessage(['a.pdf'], 0, 10, ['PDF'])).toContain('PDF is unavailable');
		expect(rejectedMessage(['a.pdf', 'a.xlsx'], 0, 10, ['PDF'])).toContain('Supported types');
		expect(rejectedMessage([], 2, 10, [])).toBe(
			'2 files were not added. The limit is 10 files at a time.',
		);
	});
});

describe('uploadErrorMessage', () => {
	it('keeps the reason the backend gave for a size or content refusal', () => {
		const message = 'Not valid JSON: line 3, column 7.';
		expect(uploadErrorMessage({ status: 422, message })).toBe(message);
		expect(uploadErrorMessage({ status: 413, message: 'Over 10 MB.' })).toBe('Over 10 MB.');
	});

	it('explains a refusal that came without a reason', () => {
		const bare = (status: number) =>
			uploadErrorMessage({ status, message: `Request failed with status code ${status}` });
		expect(bare(413)).toContain('too large');
		expect(bare(422)).toContain('not supported');
		expect(bare(500)).toBe('The file could not be uploaded.');
	});

	it('passes on why a 503 happened, as the file may still be queued', () => {
		expect(uploadErrorMessage({ status: 503, message: 'It may still be queued.' })).toBe(
			'It may still be queued.',
		);
		expect(uploadErrorMessage({ status: 503 })).toContain('Try again');
	});
});

describe('isAlreadyUploaded', () => {
	it('tells a document already there from one just queued', () => {
		expect(isAlreadyUploaded({ kind: UploadKind.Document, status: DocumentStatus.Ready })).toBe(
			true,
		);
		expect(
			isAlreadyUploaded({ kind: UploadKind.Document, status: DocumentStatus.Queued }),
		).toBe(false);
	});
});
