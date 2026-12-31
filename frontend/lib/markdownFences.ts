// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

type MarkdownChunk =
	| { kind: 'text'; start: number; text: string }
	| { kind: 'code'; text: string; inner: string };

/** Split out backtick code blocks without mistaking shorter fences for closing ones. */
export function* splitBacktickFences(markdown: string): Generator<MarkdownChunk> {
	let textStart = 0;
	let open: { start: number; length: number; innerStart: number } | undefined;

	// Backticks are not allowed in an info string, so a same-line ```span``` is not a block fence.
	for (const match of markdown.matchAll(/^[ \t]*(`{3,})([^`\r\n]*)\r?$/gm)) {
		const [line, ticks, suffix] = match;
		const start = match.index;
		if (!open) {
			if (start > textStart) {
				yield { kind: 'text', start: textStart, text: markdown.slice(textStart, start) };
			}
			open = {
				start,
				length: ticks.length,
				innerStart: start + line.indexOf('`') + ticks.length,
			};
		} else if (ticks.length >= open.length && suffix.trim() === '') {
			textStart = start + line.length;
			yield {
				kind: 'code',
				text: markdown.slice(open.start, textStart),
				inner: markdown.slice(open.innerStart, start),
			};
			open = undefined;
		}
	}

	// A streaming reply may not have sent the closing fence yet.
	if (open) {
		yield {
			kind: 'code',
			text: markdown.slice(open.start),
			inner: markdown.slice(open.innerStart),
		};
	} else if (textStart < markdown.length) {
		yield { kind: 'text', start: textStart, text: markdown.slice(textStart) };
	}
}
