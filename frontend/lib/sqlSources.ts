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

/** The tables a query reads, in order of first use: every `schema.table` after FROM or JOIN. */
export const sourcesOf = (sql: string): Source[] => {
	const tokens = tokenizeSql(sql).filter((t) => t.type !== 'space');
	const found = new Map<string, Source>();
	for (let i = 0; i < tokens.length; i++) {
		const word = tokens[i].text.toLowerCase();
		if (tokens[i].type !== 'keyword' || (word !== 'from' && word !== 'join')) continue;
		const parts: string[] = [];
		let j = i + 1;
		while (tokens[j]?.type === 'word') {
			parts.push(tokens[j].text);
			if (tokens[j + 1]?.text === '.') j += 2;
			else break;
		}
		if (parts.length === 0) continue;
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
