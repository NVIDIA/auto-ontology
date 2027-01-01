// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { describe, expect, it } from 'vitest';
import { isUnansweredReply, saysCouldNotAnswer } from './unansweredReply';
import type { ChatMessage } from '../types/chat';

const reply = (content: string, extra: Partial<ChatMessage> = {}): ChatMessage =>
	({ id: '1', role: 'assistant', content, timestamp: 0, ...extra }) as ChatMessage;

describe('isUnansweredReply', () => {
	it('flags replies that say they could not answer', () => {
		expect(
			isUnansweredReply(reply("I couldn't calculate revenue because no tables exist")),
		).toBe(true);
		expect(isUnansweredReply(reply('Something went wrong. Please try again'))).toBe(true);
	});

	it('flags failed runs whatever the wording', () => {
		expect(isUnansweredReply(reply('Here you go', { failed: true }))).toBe(true);
	});

	it('does not flag answers that ran a query or drew a chart', () => {
		expect(isUnansweredReply(reply("I couldn't find more", { sqlResponse: 'a,b' }))).toBe(
			false,
		);
		expect(isUnansweredReply(reply("I couldn't…\n```chart\n{}\n```"))).toBe(false);
	});

	it('does not flag an answer that cites a document, whatever the policy forbids', () => {
		const citation = { document_key: 'k', ordinal: 0, content_hash: 'h', label: 'Travel.docx' };
		expect(
			isUnansweredReply(
				reply('Contractors cannot expense flights', { documentCitations: [citation] }),
			),
		).toBe(false);
	});

	it('does not flag a normal answer or a user message', () => {
		expect(isUnansweredReply(reply('Archer Lamble has the most invoices'))).toBe(false);
		expect(isUnansweredReply({ ...reply("I can't"), role: 'user' })).toBe(false);
	});
});

describe('saysCouldNotAnswer', () => {
	const text = 'Contractors cannot expense flights.';
	const citation = { document_key: 'k', ordinal: 0, content_hash: 'h', label: 'travel.md' };

	it('does not take a rule quoted from a document for a failure', () => {
		expect(saysCouldNotAnswer(text, [citation])).toBe(false);
	});
	it('goes by the wording when no document is cited', () => {
		expect(saysCouldNotAnswer(text, [])).toBe(true);
		expect(saysCouldNotAnswer(text, null)).toBe(true);
	});
});
