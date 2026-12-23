// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

export enum MessageType {
	TEXT = 'text',
	BOLD = 'bold',
	LINK = 'link',
	LINK_BOLD = 'link_bold',
	CODE = 'code',
	CHART = 'chart',
	CHART_CAROUSEL = 'chart_carousel',
	NEW_LINE = 'new_line',
}

export type ContentSegment =
	| { type: MessageType.TEXT; text: string }
	| { type: MessageType.BOLD; text: string }
	| { type: MessageType.LINK; url: string; text: string }
	| { type: MessageType.LINK_BOLD; url: string; text: string }
	| { type: MessageType.CODE; text: string }
	| { type: MessageType.CHART; text: string }
	| { type: MessageType.CHART_CAROUSEL; text: string }
	| { type: MessageType.NEW_LINE; text: string };

const isWhitespace = (char: string | undefined): boolean => char !== undefined && /\s/.test(char);

/**
 * Returns the text of a Markdown ATX heading line (`# .. ######`), or `null`
 * when the line is not one. A closing `#` run is dropped only when whitespace
 * precedes it, so `# C#` keeps its `#`. Scans by index rather than by regex
 * so a long line of `#` stays linear.
 */
const parseHeading = (line: string): string | null => {
	const trimmed = line.trim();
	let level = 0;
	while (level < trimmed.length && trimmed[level] === '#') level++;
	if (level === 0 || level > 6 || !isWhitespace(trimmed[level])) return null;

	let text = trimmed.slice(level).trim();
	let end = text.length;
	while (end > 0 && text[end - 1] === '#') end--;
	if (end < text.length && (end === 0 || isWhitespace(text[end - 1]))) {
		text = text.slice(0, end).trimEnd();
	}
	return text || null;
};

/** Renders a heading's inline segments bold, keeping its links clickable. */
const emphasize = (segment: ContentSegment): ContentSegment => {
	if (segment.type === MessageType.TEXT) return { type: MessageType.BOLD, text: segment.text };
	if (segment.type === MessageType.LINK) return { ...segment, type: MessageType.LINK_BOLD };
	return segment;
};

/** Splits one line into TEXT, BOLD, LINK and LINK_BOLD segments. */
const parseInline = (line: string): ContentSegment[] => {
	const parts: ContentSegment[] = [];
	let lastIndex = 0;
	const regex = /\*?<([^<>|]+)\|([^>]+)>\*?|\*\*([^*]+)\*\*|\*([^*]+)\*/g;
	let match: RegExpExecArray | null;

	while ((match = regex.exec(line)) !== null) {
		if (match.index > lastIndex) {
			parts.push({
				type: MessageType.TEXT,
				text: line.slice(lastIndex, match.index),
			});
		}

		const isWrappedInStars = match[0].startsWith('*') && match[0].endsWith('*');
		const boldText = match[3] ?? match[4];

		if (isWrappedInStars && !match[0].includes('<') && boldText !== undefined) {
			parts.push({
				type: MessageType.BOLD,
				text: boldText,
			});
		} else if (match[1] && match[2]) {
			parts.push({
				type: isWrappedInStars ? MessageType.LINK_BOLD : MessageType.LINK,
				url: match[1],
				text: match[2],
			});
		} else if (match[3] && parseInline(match[3]).some((p) => p.type === MessageType.LINK)) {
			// `**...**` around a link. The span holds no `*`, so this recurses once.
			for (const part of parseInline(match[3])) {
				parts.push(emphasize(part));
			}
		} else {
			// A `*...*` span holding `<` that is not a link: keep it as text.
			parts.push({ type: MessageType.TEXT, text: match[0] });
		}

		lastIndex = regex.lastIndex;
	}

	if (lastIndex < line.length) {
		parts.push({
			type: MessageType.TEXT,
			text: line.slice(lastIndex),
		});
	}

	return parts;
};

/**
 * Parses a Slack-style mrkdwn string into a flat list of typed segments.
 *
 * Supported syntax:
 *   ```chart ...```         → CHART (ResultChart JSON)
 *   ```chart-carousel ...``` → CHART_CAROUSEL
 *   ```code block```       → CODE
 *   *bold* / **bold**      → BOLD
 *   # .. ###### heading     → its text as BOLD (links as LINK_BOLD)
 *   <url|label>            → LINK
 *   *<url|label>* / **...** → LINK_BOLD
 *   "\n"                   → NEW_LINE (between lines, not at the very end)
 *
 * Any remaining text is emitted as TEXT segments.
 */
export const formatAndModifyContent = (input: string): ContentSegment[] => {
	const formattedText = input.trimStart().replace(/\.+$/, '');
	const segments = formattedText.split(/(```[\s\S]*?```)/g);

	return segments.flatMap<ContentSegment>((segment) => {
		if (/^```[\s\S]*```$/.test(segment)) {
			const inner = segment.replace(/^```|```$/g, '');
			const langMatch = inner.match(/^(\S*)\n?([\s\S]*)$/);
			const lang = (langMatch?.[1] ?? '').trim().toLowerCase();
			const body = (langMatch?.[2] ?? '').trimEnd();

			if (lang === 'chart') {
				return [{ type: MessageType.CHART, text: body }];
			}
			if (lang === 'chart-carousel') {
				return [{ type: MessageType.CHART_CAROUSEL, text: body }];
			}

			return [
				{
					type: MessageType.CODE,
					// Preserve prior behaviour: CODE text is the fence body without fences.
					text: inner,
				},
			];
		}

		const lines = segment.split('\n');
		const parts: ContentSegment[] = [];

		lines.forEach((line, index) => {
			const heading = parseHeading(line);
			const lineParts =
				heading === null ? parseInline(line) : parseInline(heading).map(emphasize);
			// One push per segment: spreading a very long line would pass one
			// argument per segment and can exceed the engine's argument limit.
			for (const part of lineParts) {
				parts.push(part);
			}

			if (index < lines.length - 1) {
				parts.push({ type: MessageType.NEW_LINE, text: '' });
			}
		});

		return parts;
	});
};
