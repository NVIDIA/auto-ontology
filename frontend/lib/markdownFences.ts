// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import type { MarkdownChunk } from '@/types/markdown';

/** Split Markdown block fences and Slack-style triple-backtick spans in source order. */
export function* splitCodeFences(markdown: string): Generator<MarkdownChunk, void> {
	let textStart = 0;
	let block: { start: number; marker: string; length: number; innerStart: number } | undefined;
	let slackStart: number | undefined;

	const prose = (start: number, end: number): MarkdownChunk => ({
		kind: 'text',
		start,
		text: markdown.slice(start, end),
		startsMidLine: start > 0 && markdown[start - 1] !== '\n',
		endsMidLine: end < markdown.length && markdown[end - 1] !== '\n',
	});

	// Only a backtick block's info string excludes backticks. Slack spans use backticks only.
	const delimiters = /^[ \t]*(?:(`{3,})([^`\r\n]*)|(~{3,})([^\r\n]*))\r?$|`{3,}/gm;
	for (const match of markdown.matchAll(delimiters)) {
		const [token, backticks, backtickInfo, tildes, tildeInfo] = match;
		const fence = backticks ?? tildes;
		const start = match.index;
		const length = (fence ?? token).length;
		const bareFence = (backtickInfo ?? tildeInfo)?.trim() === '';

		if (block) {
			if (bareFence && fence?.[0] === block.marker && length >= block.length) {
				textStart = start + token.length;
				yield {
					kind: 'code',
					text: markdown.slice(block.start, textStart),
					inner: markdown.slice(block.innerStart, start),
				};
				block = undefined;
			}
			continue;
		}

		if (length === 3 && (!fence || (backticks && bareFence && slackStart !== undefined))) {
			const delimiterStart = start + token.indexOf('`');
			if (slackStart === undefined) {
				slackStart = delimiterStart;
				continue;
			}
			if (slackStart > textStart) yield prose(textStart, slackStart);
			textStart = delimiterStart + length;
			yield {
				kind: 'code',
				text: markdown.slice(slackStart, textStart),
				inner: markdown.slice(slackStart + length, delimiterStart),
			};
			slackStart = undefined;
		} else if (fence) {
			// An unmatched Slack opener does not swallow a later independent Markdown block.
			slackStart = undefined;
			if (start > textStart) yield prose(textStart, start);
			const marker = fence[0];
			block = { start, marker, length, innerStart: start + token.indexOf(marker) + length };
		}
	}

	// A streaming reply may not have sent the closing fence yet.
	if (block) {
		yield {
			kind: 'code',
			text: markdown.slice(block.start),
			inner: markdown.slice(block.innerStart),
		};
	} else if (textStart < markdown.length) {
		yield prose(textStart, markdown.length);
	}
}
