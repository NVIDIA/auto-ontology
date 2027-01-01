// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { tokenizeSql, type SqlToken } from '@/lib/sql';

/**
 * The standard SQL highlighting scheme: keywords blue, string literals red, comments green,
 * functions magenta, system objects green, stored procedures maroon, operators grey and
 * everything else (table and column names, aliases) the plain text colour. The block is dark
 * in both themes, so each colour is the standard hue lifted to read on it.
 */
type SqlColor =
	| 'keyword'
	| 'string'
	| 'comment'
	| 'function'
	| 'systemObject'
	| 'procedure'
	| 'operator'
	| 'identifier';

const COLOR_CLASS: Record<SqlColor, string> = {
	keyword: 'text-[#5aa9f0]',
	string: 'text-[#ff7b72]',
	comment: 'text-[#6a9955] italic',
	function: 'text-[#e17ce1]',
	systemObject: 'text-[#4ec98a]',
	procedure: 'text-[#c25b6b]',
	operator: 'text-[#9da3aa]',
	// Fixed white, not `text-on-main`: that token flips to near-black in dark mode, which vanishes on the code block.
	identifier: 'text-white',
};

const SYSTEM_OBJECTS = new Set([
	'sys',
	'information_schema',
	'pg_catalog',
	'pg_class',
	'pg_tables',
	'pg_namespace',
	'pg_stat_activity',
	'sysobjects',
	'syscolumns',
	'sysdatabases',
	'dual',
]);

// Words the tokenizer reads as keywords that are called like a function when a `(` follows.
const FUNCTION_KEYWORDS = new Set(['cast', 'left', 'right']);
// Words the standard scheme draws as operators, not keywords.
const OPERATOR_KEYWORDS = new Set(['and', 'or', 'not']);

const nextSignificant = (tokens: SqlToken[], from: number): SqlToken | undefined =>
	tokens.slice(from + 1).find((token) => token.type !== 'space');

const colorOf = (tokens: SqlToken[], index: number): SqlColor | null => {
	const { type, text } = tokens[index];
	const lower = text.toLowerCase();
	switch (type) {
		case 'comment':
			return 'comment';
		case 'string':
			return 'string';
		case 'operator':
		case 'punctuation':
			return 'operator';
		case 'keyword':
			if (OPERATOR_KEYWORDS.has(lower)) return 'operator';
			if (FUNCTION_KEYWORDS.has(lower) && nextSignificant(tokens, index)?.text === '(')
				return 'function';
			return 'keyword';
		case 'word':
			if (/^(sp|xp)_/i.test(text)) return 'procedure';
			if (SYSTEM_OBJECTS.has(lower)) return 'systemObject';
			if (nextSignificant(tokens, index)?.text === '(') return 'function';
			return 'identifier';
		case 'number':
			return 'identifier';
		default:
			return null;
	}
};

/** SQL coloured by the standard scheme, for the dark code block. */
export const HighlightedSql = ({ code }: { code: string }) => {
	const tokens = tokenizeSql(code);
	return (
		<>
			{tokens.map((token, index) => {
				const color = colorOf(tokens, index);
				return (
					<span key={index} className={color == null ? '' : COLOR_CLASS[color]}>
						{token.text}
					</span>
				);
			})}
		</>
	);
};
