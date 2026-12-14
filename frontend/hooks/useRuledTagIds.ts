// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

/**
 * The ids of tags that some rule applies — what a tag pill marks with the
 * lightning icon. A tag carries no such flag itself, so the rules are read
 * once and shared by every pill on screen; a rule written elsewhere in the app
 * re-reads them.
 */

import { useEffect, useState } from 'react';

import { rulesApi } from '@/api/rules';
import { useRulesChanged } from '@/hooks/useRulesChanged';

let cache: Set<string> | null = null;
let inflight: Promise<Set<string>> | null = null;
const subscribers = new Set<(ids: Set<string>) => void>();

const load = (): Promise<Set<string>> => {
	inflight ??= (async () => {
		const ids = new Set<string>();
		// No limit: the route then returns every rule.
		const page = await rulesApi.getAll();
		page.data.forEach((rule) => rule.tags.forEach((tag) => ids.add(tag.id)));
		return ids;
	})()
		.then((ids) => {
			cache = ids;
			subscribers.forEach((notify) => notify(ids));
			return ids;
		})
		.catch(() => cache ?? new Set<string>())
		.finally(() => {
			inflight = null;
		});
	return inflight;
};

const EMPTY: ReadonlySet<string> = new Set();

/** Ids of every tag a rule applies; empty until the rules have loaded. */
export const useRuledTagIds = (): ReadonlySet<string> => {
	const [ids, setIds] = useState<ReadonlySet<string>>(cache ?? EMPTY);

	useEffect(() => {
		subscribers.add(setIds);
		if (cache == null) void load();
		return () => {
			subscribers.delete(setIds);
		};
	}, []);

	useRulesChanged(() => {
		void load();
	});

	return ids;
};
