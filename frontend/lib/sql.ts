// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * A small SQL tokenizer and formatter for display. The formatter only ever changes
 * whitespace between tokens, never a token and never whitespace inside a string, a quoted
 * name or a comment, so formatted SQL means what the original did.
 */

export type SqlTokenType =
	| 'keyword'
	| 'word'
	| 'string'
	| 'number'
	| 'operator'
	| 'punctuation'
	| 'comment'
	| 'space';

export type SqlToken = { type: SqlTokenType; text: string };

const KEYWORDS = new Set(
	(
		'select from where group by order having limit offset union intersect except all distinct ' +
		'as and or not in is null like ilike between exists case when then else end with join inner ' +
		'left right full outer cross natural on using asc desc over partition rows range interval ' +
		'cast true false insert update delete values set into top predict for each'
	).split(' '),
);

// Escape strings have to come before words, and `<>` before `<` or `>`.
const TOKEN =
	/(--[^\n]*|\/\*[\s\S]*?\*\/)|([eE]'(?:\\[\s\S]|''|[^'\\])*'|'(?:[^']|'')*'|"(?:[^"]|"")*"|`[^`]*`)|(\d+(?:\.\d+)?)|([A-Za-z_][A-Za-z0-9_$]*)|(\s+)|(<>|<=|>=|!=|\|\||::|[=<>+\-*/%])|([\s\S])/y;

export const tokenizeSql = (sql: string): SqlToken[] => {
	const tokens: SqlToken[] = [];
	TOKEN.lastIndex = 0;
	while (TOKEN.lastIndex < sql.length) {
		const match = TOKEN.exec(sql);
		if (match === null) break;
		const [text, comment, quoted, number, word, space, operator] = match;
		if (comment !== undefined) tokens.push({ type: 'comment', text });
		else if (quoted !== undefined)
			tokens.push({ type: /^([eE])?'/.test(quoted) ? 'string' : 'word', text });
		else if (number !== undefined) tokens.push({ type: 'number', text });
		else if (word !== undefined)
			tokens.push({ type: KEYWORDS.has(word.toLowerCase()) ? 'keyword' : 'word', text });
		else if (space !== undefined) tokens.push({ type: 'space', text });
		else if (operator !== undefined) tokens.push({ type: 'operator', text });
		else tokens.push({ type: 'punctuation', text });
	}
	return tokens;
};

const INDENT = '  ';
const LIST_CLAUSES = new Set(['select', 'from', 'where', 'having', 'group by', 'order by']);
const JOIN_MODIFIERS = new Set(['inner', 'left', 'right', 'full', 'cross', 'natural', 'outer']);

/**
 * One clause per line, its items indented beneath it: a column or a table per line, and
 * each join and each `and`/`or` of a condition on its own. Anything in parentheses stays as
 * written, so a subquery is not reflowed.
 */
export const formatSql = (sql: string): string => {
	// Dollar-quoted bodies (`$$` or `$tag$`) are whitespace-sensitive, and this does not tokenize them.
	if (/\$(?:[A-Za-z_\u0080-\u{10FFFF}][A-Za-z0-9_\u0080-\u{10FFFF}]*)?\$/u.test(sql)) return sql;

	const tokens = tokenizeSql(sql);
	const significant: { token: SqlToken; spaced: boolean; newline: boolean }[] = [];
	let spaced = false;
	let newline = false;
	for (const token of tokens) {
		if (token.type === 'space') {
			spaced = true;
			newline ||= token.text.includes('\n');
		} else {
			significant.push({ token, spaced, newline });
			spaced = false;
			newline = false;
		}
	}

	const lines: string[] = [];
	let line = '';
	let breakBefore: string | null = null;
	let depth = 0;
	let caseDepth = 0;
	let betweenOpen = false;
	let clause = '';
	let previousWord = '';

	const lowerAt = (index: number): string =>
		significant[index]?.token.type === 'keyword' || significant[index]?.token.type === 'word'
			? significant[index].token.text.toLowerCase()
			: '';

	significant.forEach(({ token, spaced: hadSpace, newline: hadNewline }, index) => {
		const lower = lowerAt(index);
		const topLevel = depth === 0;

		// PostgreSQL joins two string literals into one only when a newline separates them.
		if (
			token.type === 'string' &&
			significant[index - 1]?.token.type === 'string' &&
			hadNewline
		)
			breakBefore = INDENT;

		if (topLevel && token.type === 'keyword') {
			const next = lowerAt(index + 1);
			const startsClause =
				[
					'select',
					'from',
					'where',
					'having',
					'limit',
					'offset',
					'union',
					'intersect',
					'except',
				].includes(lower) ||
				((lower === 'group' || lower === 'order') && next === 'by');
			if (startsClause && index > 0) breakBefore = '';
			if (lower === 'join' && !JOIN_MODIFIERS.has(previousWord)) breakBefore = INDENT;
			if (
				JOIN_MODIFIERS.has(lower) &&
				clause === 'from' &&
				!JOIN_MODIFIERS.has(previousWord) &&
				lower !== 'outer'
			)
				breakBefore = INDENT;
			if (
				(lower === 'and' || lower === 'or') &&
				(clause === 'where' || clause === 'having') &&
				caseDepth === 0
			) {
				if (lower === 'and' && betweenOpen) betweenOpen = false;
				else breakBefore = INDENT;
			}
			if (lower === 'between') betweenOpen = true;
			if (lower === 'case') caseDepth += 1;
			if (lower === 'end' && caseDepth > 0) caseDepth -= 1;
		}

		if (breakBefore !== null) {
			if (line !== '') lines.push(line);
			line = breakBefore;
			breakBefore = null;
		} else if (line !== '' && hadSpace) {
			line += ' ';
		}
		line += token.text;

		if (token.type === 'comment' && token.text.startsWith('--')) breakBefore = INDENT;
		if (token.text === '(') depth += 1;
		if (token.text === ')') depth = Math.max(0, depth - 1);

		if (topLevel && token.type === 'keyword') {
			const next = lowerAt(index + 1);
			const name =
				(lower === 'group' || lower === 'order') && next === 'by' ? `${lower} by` : lower;
			if (lower === 'by' && (previousWord === 'group' || previousWord === 'order')) {
				clause = `${previousWord} by`;
				breakBefore = INDENT;
			} else if (LIST_CLAUSES.has(name) && name !== 'group by' && name !== 'order by') {
				clause = name;
				// `select distinct` keeps its modifier beside it.
				if (!(name === 'select' && (next === 'distinct' || next === 'all')))
					breakBefore = INDENT;
			} else if (lower === 'distinct' && previousWord === 'select') {
				breakBefore = INDENT;
			} else if (lower === 'union' || lower === 'intersect' || lower === 'except') {
				clause = '';
			}
		}

		if (
			topLevel &&
			token.text === ',' &&
			(clause === 'select' ||
				clause === 'from' ||
				clause === 'group by' ||
				clause === 'order by')
		)
			breakBefore = INDENT;

		if (lower !== '') previousWord = lower;
	});

	if (line !== '') lines.push(line);
	return lines.join('\n');
};
