// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

export type PassageBlock =
	| { type: 'text'; text: string }
	| { type: 'table'; header: string[]; rows: string[][] };

const SEPARATOR_CELL = /^:?-+:?$/;

/** The cells of one markdown table row. An escaped pipe belongs to its cell. */
const cellsOf = (line: string): string[] => {
	const row = line
		.trim()
		.replace(/^\|/, '')
		.replace(/(?<!\\)\|$/, '');
	return row.split(/(?<!\\)\|/).map((cell) => cell.replaceAll('\\|', '|').trim());
};

const isTableStart = (line: string, next: string | undefined): boolean => {
	if (!line.includes('|') || !next?.includes('|')) return false;
	const separator = cellsOf(next);
	return (
		separator.every((cell) => SEPARATOR_CELL.test(cell)) &&
		separator.length === cellsOf(line).length
	);
};

/**
 * A document passage cut into its text and its markdown tables, in order.
 *
 * Only tables are read as markup. The rest is an uploaded file's own text and stays as it was
 * written, and so do the cells: a link or an image in one is never made live.
 */
export const passageBlocks = (passage: string): PassageBlock[] => {
	const lines = passage.split(/\r?\n/);
	const blocks: PassageBlock[] = [];
	let text: string[] = [];
	const endText = () => {
		// Blank lines beside a table are spacing, which the page adds itself.
		const joined = text.join('\n').replace(/^(?:[ \t]*\n)+|\s+$/g, '');
		if (joined.trim()) blocks.push({ type: 'text', text: joined });
		text = [];
	};

	for (let i = 0; i < lines.length; i++) {
		if (!isTableStart(lines[i], lines[i + 1])) {
			text.push(lines[i]);
			continue;
		}
		endText();
		const header = cellsOf(lines[i]);
		const rows: string[][] = [];
		for (i += 2; i < lines.length && lines[i].includes('|'); i++) {
			const row = cellsOf(lines[i]);
			while (row.length < header.length) row.push('');
			rows.push(row);
		}
		i--; // the loop increment moves past the last row
		blocks.push({ type: 'table', header, rows });
	}
	endText();
	return blocks;
};
