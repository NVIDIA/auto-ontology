// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { describe, expect, it } from 'vitest';

import { formatSql, tokenizeSql } from './sql';

describe('formatSql', () => {
	it('puts each clause on a line and its items beneath', () => {
		expect(
			formatSql(
				'select o.orderid, o.orderdate, c.customername from sales.orders o inner join sales.customers c on o.customerid = c.customerid',
			),
		).toBe(
			[
				'select',
				'  o.orderid,',
				'  o.orderdate,',
				'  c.customername',
				'from',
				'  sales.orders o',
				'  inner join sales.customers c on o.customerid = c.customerid',
			].join('\n'),
		);
	});

	it('keeps BETWEEN ... AND together and splits other conditions', () => {
		expect(formatSql('select a from t where x between 1 and 5 and y = 2')).toBe(
			['select', '  a', 'from', '  t', 'where', '  x between 1 and 5', '  and y = 2'].join(
				'\n',
			),
		);
	});

	it('never touches whitespace inside a string', () => {
		expect(formatSql("select 'a   b' from t")).toContain("'a   b'");
	});

	it('preserves whitespace and keywords after an escaped apostrophe in a PostgreSQL escape string', () => {
		const literal = String.raw`E'it\'s from   here; where x = 1'`;
		const sql = `SELECT id FROM public.customers WHERE label = ${literal}`;
		expect(formatSql(sql)).toBe(
			['SELECT', '  id', 'FROM', '  public.customers', 'WHERE', `  label = ${literal}`].join(
				'\n',
			),
		);
	});

	it('is idempotent and only changes whitespace', () => {
		const sql = 'SELECT DISTINCT a, count(*) FROM t LEFT JOIN u ON t.id=u.id GROUP BY a';
		const once = formatSql(sql);
		expect(formatSql(once)).toBe(once);
		expect(once.replace(/\s+/g, '')).toBe(sql.replace(/\s+/g, ''));
	});

	it('leaves dollar-quoted SQL alone', () => {
		const sql = 'select $$ a   b $$';
		expect(formatSql(sql)).toBe(sql);
	});

	it('leaves tagged dollar-quoted literals alone', () => {
		const sql = 'SELECT $tag$a   b$tag$ FROM t';
		expect(formatSql(sql)).toBe(sql);
	});

	it('leaves literals with a non-ASCII dollar tag alone', () => {
		const sql = 'SELECT $é$a   b$é$ FROM t';
		expect(formatSql(sql)).toBe(sql);
	});

	it('leaves literals with a combining-mark dollar tag alone', () => {
		const sql = 'SELECT $e\u0301$a   b$e\u0301$ FROM t';
		expect(formatSql(sql)).toBe(sql);
	});

	it('keeps the newline that joins two adjacent string literals', () => {
		const formatted = formatSql("SELECT 'a'\n'b' FROM t");
		expect(formatted).toMatch(/'a'\s*\n\s*'b'/);
	});
});

describe('tokenizeSql', () => {
	it.each([String.raw`E'it\'s from   here'`, String.raw`e'a\\b and ''c'''`])(
		'tokenizes %s as a single string',
		(literal) => {
			expect(tokenizeSql(literal)).toEqual([{ type: 'string', text: literal }]);
		},
	);

	it('marks keywords and keeps every character', () => {
		const tokens = tokenizeSql('select a = 1');
		expect(tokens.find((t) => t.text === 'select')?.type).toBe('keyword');
		expect(tokens.find((t) => t.text === '=')?.type).toBe('operator');
		expect(tokens.map((t) => t.text).join('')).toBe('select a = 1');
	});
});
