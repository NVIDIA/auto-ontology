// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { useEffect, useState } from 'react';
import { tokenizeSql } from '@/lib/sql';
import { searchApi, globalSearchItemsFromResponse } from '@/api/search';
import { SearchObjectType } from '@/enums/search';
import { hrefForGlobalSearchItem } from '@/common/GlobalSearchResults';
import { catalogPathFromFocusId } from '@/lib/data/data-catalog-path';

export type Source = { name: string; schema: string | null };

/** `"Sales"` -> `Sales`, `` `orders` `` -> `orders`; a bare name is returned as is. */
const unquote = (name: string): string => {
	if (name.startsWith('"') && name.endsWith('"')) return name.slice(1, -1).replace(/""/g, '"');
	if (name.startsWith('`') && name.endsWith('`')) return name.slice(1, -1);
	return name;
};

/** Words that may stand between FROM or JOIN and the relation without being part of it. */
const RELATION_PREFIXES = new Set(['lateral', 'only']);

/**
 * The tables a query reads, in order of first use: every `schema.table` after FROM or JOIN.
 * FROM inside a function call (`EXTRACT(HOUR FROM t)`, `SUBSTRING(s FROM 2)`) and in
 * `IS DISTINCT FROM` does not name a table, a name followed by `(` is a table function
 * (`generate_series(0, 23)`), and a name bound by WITH is the query's own result.
 */
export const sourcesOf = (sql: string): Source[] => {
	const tokens = tokenizeSql(sql).filter((t) => t.type !== 'space' && t.type !== 'comment');
	const lower = (i: number): string => tokens[i]?.text.toLowerCase() ?? '';

	// `name AS (` or `name (columns) AS (` binds a WITH name.
	const ctes = new Set<string>();
	tokens.forEach((token, i) => {
		if (token.type !== 'word') return;
		let j = i + 1;
		if (tokens[j]?.text === '(') {
			while (j < tokens.length && tokens[j].text !== ')') j++;
			j++;
		}
		if (lower(j) !== 'as') return;
		if (lower(j + 1) === 'not') j++;
		if (lower(j + 1) === 'materialized') j++;
		if (tokens[j + 1]?.text === '(') ctes.add(unquote(token.text).toLowerCase());
	});

	// Whether each open parenthesis is a function call, which a FROM inside cannot be a table of.
	const parens: boolean[] = [];
	const found = new Map<string, Source>();
	for (let i = 0; i < tokens.length; i++) {
		const text = tokens[i].text;
		if (text === '(') {
			parens.push(tokens[i - 1]?.type === 'word');
			continue;
		}
		if (text === ')') {
			parens.pop();
			continue;
		}
		const word = text.toLowerCase();
		if (tokens[i].type !== 'keyword' || (word !== 'from' && word !== 'join')) continue;
		if (word === 'from' && (parens[parens.length - 1] || lower(i - 1) === 'distinct')) continue;
		let j = i + 1;
		while (tokens[j]?.type === 'word' && RELATION_PREFIXES.has(lower(j))) j++;
		const parts: string[] = [];
		while (tokens[j]?.type === 'word') {
			parts.push(unquote(tokens[j].text));
			if (tokens[j + 1]?.text === '.') j += 2;
			else break;
		}
		if (parts.length === 0 || tokens[j + 1]?.text === '(') continue;
		if (parts.length === 1 && ctes.has(parts[0].toLowerCase())) continue;
		const name = parts.join('.');
		if (!found.has(name.toLowerCase())) {
			found.set(name.toLowerCase(), {
				name,
				schema: parts.length > 1 ? parts[parts.length - 2] : null,
			});
		}
	}
	return [...found.values()];
};

export type SourceCrumb = { label: string; type: 'database' | 'schema'; href: string };

/** Where a table sits in the catalog: the page of the table and of each database and schema above it. */
export type ResolvedSource = { href: string; crumbs: SourceCrumb[] };

const resolved = new Map<string, Promise<ResolvedSource>>();

/**
 * Finds a table in the catalog by name, since the query only carries `schema.table`: its
 * page and the database it lives in. Looked up once per name for the life of the page.
 */
export const resolveSource = (source: Source): Promise<ResolvedSource> => {
	const key = source.name.toLowerCase();
	const cached = resolved.get(key);
	if (cached) return cached;
	const table = source.name.split('.').pop() ?? source.name;
	const lookup = searchApi
		.globalSearch({
			search_term: table,
			filters: { objects: [SearchObjectType.Table] },
		})
		.then((response): ResolvedSource => {
			const hits = globalSearchItemsFromResponse(response).filter(
				(hit) => hit.name?.toLowerCase() === table.toLowerCase(),
			);
			const hit =
				hits.find((h) =>
					source.schema == null
						? true
						: h.breadcrumbs.some(
								(c) => c.name?.toLowerCase() === source.schema?.toLowerCase(),
							),
				) ?? hits[0];
			if (!hit) return { href: '/data', crumbs: [] };
			const crumbs: SourceCrumb[] = [];
			const ids: string[] = [];
			for (const crumb of hit.breadcrumbs) {
				if (crumb.id) ids.push(crumb.id);
				const type =
					crumb.type === SearchObjectType.Db
						? 'database'
						: crumb.type === SearchObjectType.Schema
							? 'schema'
							: null;
				if (type && crumb.name) {
					crumbs.push({
						label: crumb.name,
						type,
						href: catalogPathFromFocusId(ids.join('|')),
					});
				}
			}
			return { href: hrefForGlobalSearchItem(hit), crumbs };
		})
		.catch((): ResolvedSource => ({ href: '/data', crumbs: [] }));
	resolved.set(key, lookup);
	return lookup;
};

/** The catalog page of a table. */
export const findTableHref = async (source: Source): Promise<string> =>
	(await resolveSource(source)).href;

/** What the catalog says about each source, by name, once it has answered. */
export const useResolvedSources = (sources: Source[]): Map<string, ResolvedSource> => {
	const [resolvedByName, setResolvedByName] = useState<Map<string, ResolvedSource>>(new Map());
	const key = sources.map((s) => s.name).join('|');
	useEffect(() => {
		let cancelled = false;
		void Promise.all(sources.map((source) => resolveSource(source))).then((all) => {
			if (cancelled) return;
			setResolvedByName(new Map(sources.map((source, i) => [source.name, all[i]])));
		});
		return () => {
			cancelled = true;
		};
		// `key` stands for the list: a new array with the same tables must not refetch.
		// eslint-disable-next-line react-hooks/exhaustive-deps
	}, [key]);
	return resolvedByName;
};
