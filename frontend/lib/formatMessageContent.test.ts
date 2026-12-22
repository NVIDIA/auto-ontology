// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { describe, expect, it } from 'vitest';

import { formatAndModifyContent, MessageType } from './formatMessageContent';

const link = { type: MessageType.LINK_BOLD, url: 'https://example.com', text: 'Report' };

describe('formatAndModifyContent', () => {
	it('keeps a link inside double-star emphasis', () => {
		expect(formatAndModifyContent('**<https://example.com|Report>**')).toEqual([link]);
		expect(formatAndModifyContent('# **<https://example.com|Report>**')).toEqual([link]);
	});

	it('keeps the text around that link bold', () => {
		expect(formatAndModifyContent('**See <https://example.com|Report> now**')).toEqual([
			{ type: MessageType.BOLD, text: 'See ' },
			link,
			{ type: MessageType.BOLD, text: ' now' },
		]);
	});

	it('starts the link at its own < when a bare one comes first', () => {
		expect(
			formatAndModifyContent('**Revenue < 100; see <https://example.com|Report>**'),
		).toEqual([{ type: MessageType.BOLD, text: 'Revenue < 100; see ' }, link]);
	});

	it('leaves a span holding a bare < as text', () => {
		expect(formatAndModifyContent('**Revenue < 100**')).toEqual([
			{ type: MessageType.TEXT, text: '**Revenue < 100**' },
		]);
	});
});
