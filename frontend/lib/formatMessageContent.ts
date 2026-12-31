// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { splitBacktickFences } from './markdownFences';

export enum MessageType {
	TEXT = 'text',
	BOLD = 'bold',
	LINK = 'link',
	LINK_BOLD = 'link_bold',
	CODE = 'code',
	CHART = 'chart',
	CHART_CAROUSEL = 'chart_carousel',
	NEW_LINE = 'new_line',
	INLINE_CODE = 'inline_code',
	BULLET = 'bullet',
	TABLE = 'table',
}

export type ContentSegment =
	| { type: MessageType.TEXT; text: string }
	| { type: MessageType.BOLD; text: string }
	| { type: MessageType.LINK; url: string; text: string }
	| { type: MessageType.LINK_BOLD; url: string; text: string }
	| { type: MessageType.CODE; text: string }
	| { type: MessageType.CHART; text: string }
	| { type: MessageType.CHART_CAROUSEL; text: string }
	| { type: MessageType.NEW_LINE; text: string }
	| { type: MessageType.INLINE_CODE; text: string }
	| { type: MessageType.BULLET; children: ContentSegment[] }
	| { type: MessageType.TABLE; header: ContentSegment[][]; rows: ContentSegment[][][] };

const BULLET_RE = /^\s*[-•]\s+(.*)$/;
const TABLE_ROW_RE = /^\s*\|.*\|\s*$/;
const TABLE_SEPARATOR_RE = /^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$/;

const splitCells = (line: string): string[] =>
	line
		.trim()
		.replace(/^\||\|$/g, '')
		.split('|')
		.map((cell) => cell.trim());

/** Parses the inline syntax (bold, links, `code`) of one line. */
const parseInline = (line: string): ContentSegment[] => {
	const parts: ContentSegment[] = [];
	let lastIndex = 0;
	const regex = /\*?<([^|]+)\|([^>]+)>\*?|\*{1,2}([^*]+)\*{1,2}|`([^`]+)`/g;
	let match: RegExpExecArray | null;

	while ((match = regex.exec(line)) !== null) {
		if (match.index > lastIndex) {
			parts.push({ type: MessageType.TEXT, text: line.slice(lastIndex, match.index) });
		}

		if (match[4]) {
			parts.push({ type: MessageType.INLINE_CODE, text: match[4] });
		} else {
			const isWrappedInStars = match[0].startsWith('*') && match[0].endsWith('*');

			if (isWrappedInStars && !match[0].includes('<')) {
				parts.push({ type: MessageType.BOLD, text: match[3] });
			} else if (match[1] && match[2]) {
				parts.push({
					type: isWrappedInStars ? MessageType.LINK_BOLD : MessageType.LINK,
					url: match[1],
					text: match[2],
				});
			}
		}

		lastIndex = regex.lastIndex;
	}

	if (lastIndex < line.length) {
		parts.push({ type: MessageType.TEXT, text: line.slice(lastIndex) });
	}

	return parts;
};

const formatCode = (inner: string): ContentSegment => {
	const langMatch = inner.match(/^(\S*)\n?([\s\S]*)$/);
	const lang = (langMatch?.[1] ?? '').trim().toLowerCase();
	const body = (langMatch?.[2] ?? '').trimEnd();

	if (lang === 'chart') return { type: MessageType.CHART, text: body };
	if (lang === 'chart-carousel') return { type: MessageType.CHART_CAROUSEL, text: body };
	return { type: MessageType.CODE, text: inner };
};

/**
 * Parses a Slack-style mrkdwn string into a flat list of typed segments.
 *
 * Supported syntax:
 *   ```chart ...```         → CHART (ResultChart JSON)
 *   ```chart-carousel ...``` → CHART_CAROUSEL
 *   ```code block```       → CODE
 *   *bold*                 → BOLD
 *   `code`                 → INLINE_CODE
 *   - item / • item        → BULLET
 *   | a | b | + |---|---| → TABLE
 *   <url|label>            → LINK
 *   *<url|label>*          → LINK_BOLD
 *   "\n"                   → NEW_LINE (between lines, not at the very end)
 *
 * Any remaining text is emitted as TEXT segments.
 */
export const formatAndModifyContent = (input: string): ContentSegment[] => {
	const formattedText = input.trimStart().replace(/\.+$/, '');
	return Array.from(splitBacktickFences(formattedText)).flatMap<ContentSegment>((chunk) =>
		chunk.kind === 'code' ? [formatCode(chunk.inner)] : formatTextChunk(chunk.text),
	);
};

const formatTextChunk = (text: string): ContentSegment[] =>
	// Also keep Slack-style triple-backtick spans that don't occupy a block fence line.
	text.split(/(```[\s\S]*?```)/g).flatMap<ContentSegment>((segment) => {
		if (/^```[\s\S]*```$/.test(segment)) {
			return [formatCode(segment.slice(3, -3))];
		}

		const lines = segment.split('\n');
		const parts: ContentSegment[] = [];

		for (let i = 0; i < lines.length; i++) {
			const line = lines[i];
			const isLast = i === lines.length - 1;

			if (
				TABLE_ROW_RE.test(line) &&
				i + 1 < lines.length &&
				TABLE_SEPARATOR_RE.test(lines[i + 1])
			) {
				const header = splitCells(line).map(parseInline);
				const rows: ContentSegment[][][] = [];
				i += 2;
				while (i < lines.length && TABLE_ROW_RE.test(lines[i])) {
					rows.push(splitCells(lines[i]).map(parseInline));
					i++;
				}
				i--; // the loop increment moves past the last table row
				parts.push({ type: MessageType.TABLE, header, rows });
				continue;
			}

			const bullet = BULLET_RE.exec(line);
			if (bullet) {
				parts.push({ type: MessageType.BULLET, children: parseInline(bullet[1]) });
				continue;
			}

			parts.push(...parseInline(line));
			if (!isLast) {
				parts.push({ type: MessageType.NEW_LINE, text: '' });
			}
		}

		return parts;
	});

const segmentsToText = (segments: ContentSegment[]): string =>
	segments.map((segment) => ('text' in segment ? segment.text : '')).join('');

/** The first markdown table in an answer as plain columns and rows, or null. */
export const firstMarkdownTable = (
	input: string,
): { columns: string[]; rows: Record<string, string>[] } | null => {
	const table = formatAndModifyContent(input).find((s) => s.type === MessageType.TABLE);
	if (!table || table.type !== MessageType.TABLE) return null;
	const columns = table.header.map((cell, i) => segmentsToText(cell) || `Column ${i + 1}`);
	const rows = table.rows.map((row) => {
		const out: Record<string, string> = {};
		columns.forEach((column, i) => {
			out[column] = segmentsToText(row[i] ?? []);
		});
		return out;
	});
	return { columns, rows };
};

/**
 * An answer's text cut around its first markdown table: the prose before and after it, and
 * the table's own markdown. Fenced code blocks are skipped, never cut into, and stay in the
 * prose. Null when there is no table outside a fence, or more than one.
 */
export const splitAtMarkdownTable = (input: string): { prose: string; table: string } | null => {
	let start = -1;
	let end = -1;
	for (const chunk of splitBacktickFences(input)) {
		if (chunk.kind === 'code') continue;

		const lines = chunk.text.split('\n');
		let offset = chunk.start;
		for (let i = 0; i < lines.length; ) {
			if (
				!TABLE_ROW_RE.test(lines[i]) ||
				i + 1 >= lines.length ||
				!TABLE_SEPARATOR_RE.test(lines[i + 1])
			) {
				offset += lines[i++].length + 1;
				continue;
			}
			// A second table would be pulled out of its place among the prose: leave such answers whole.
			if (start >= 0) return null;
			start = offset;
			offset += lines[i].length + lines[i + 1].length + 2;
			i += 2;
			while (i < lines.length && TABLE_ROW_RE.test(lines[i])) offset += lines[i++].length + 1;
			end = offset - 1;
		}
	}
	if (start < 0) return null;
	const prose = (input.slice(0, start) + input.slice(end + 1)).trim();
	return { prose, table: input.slice(start, end) };
};
