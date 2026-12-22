// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * Where `needle` occurs in `text`, found the way the list filters (lowercase, plain
 * substring) but reported as ranges of the original text, so a character whose lowercase
 * form is longer (an "İ" becomes "i̇") cannot shift where a highlight starts or ends.
 */
const findMatches = (text: string, needle: string): Array<[number, number]> => {
	const lowerNeedle = needle.toLowerCase();
	// The lowercase text with, for each of its characters, the index of its source character.
	let perChar = '';
	const sourceIndex: number[] = [];
	Array.from(text).reduce((offset, char) => {
		const folded = char.toLowerCase();
		for (let i = 0; i < folded.length; i += 1) sourceIndex.push(offset);
		perChar += folded;
		return offset + char.length;
	}, 0);
	// Lowercasing the whole string is what the filter does and is context-sensitive
	// ("ΟΣ" -> "ος", but per character "οσ"), so search that whenever the offsets still line up.
	const whole = text.toLowerCase();
	const lower = whole.length === perChar.length ? whole : perChar;
	const ranges: Array<[number, number]> = [];
	let from = 0;
	for (;;) {
		const at = lower.indexOf(lowerNeedle, from);
		if (at === -1) break;
		const start = sourceIndex[at];
		const lastChar = sourceIndex[at + lowerNeedle.length - 1];
		const end = lastChar + (String.fromCodePoint(text.codePointAt(lastChar) ?? 0).length || 1);
		if (ranges.length === 0 || start >= ranges[ranges.length - 1][1]) ranges.push([start, end]);
		from = at + lowerNeedle.length;
	}
	return ranges;
};

/**
 * Text with every occurrence of the typed query marked, as in global search, for a
 * list that is filtered by "contains the query".
 */
export const HighlightedMatch = ({ text, query }: { text: string; query: string }) => {
	const needle = query.trim();
	if (needle === '') return <>{text}</>;

	const ranges = findMatches(text, needle);
	const parts: Array<{ value: string; match: boolean }> = [];
	let cursor = 0;
	ranges.forEach(([start, end]) => {
		if (start > cursor) parts.push({ value: text.slice(cursor, start), match: false });
		parts.push({ value: text.slice(start, end), match: true });
		cursor = end;
	});
	if (cursor < text.length) parts.push({ value: text.slice(cursor), match: false });

	return (
		<>
			{parts.map((part, index) =>
				part.match ? (
					<mark
						key={`${part.value}-${index}`}
						className="rounded-sm bg-action-selected text-inherit"
					>
						{part.value}
					</mark>
				) : (
					<span key={`${part.value}-${index}`}>{part.value}</span>
				),
			)}
		</>
	);
};
