// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import type { FeatureFlagKey } from '@/lib/featureFlags';
import { requests } from './requests';
import type { ResponseWithError } from './types';
import type { SupplementNote } from '@/types/terms';

export type Prompt = {
	id: string;
	content: string;
};

export type Acronym = {
	id: string;
	name: string;
	description: string;
	created_at: string;
	updated_at: string;
};

async function json<T>(input: RequestInfo, init?: RequestInit): Promise<T> {
	const res = await fetch(input, init);
	if (!res.ok) throw new Error(`API ${res.status}: ${res.statusText}`);
	return res.json() as Promise<T>;
}

export const promptsApi = {
	get: () => json<Prompt[]>('/api/custom-prompts'),

	create: (data: { content?: string } = {}) =>
		json<Prompt>('/api/custom-prompts', {
			method: 'POST',
			headers: { 'Content-Type': 'application/json' },
			body: JSON.stringify(data),
		}),

	update: (id: string, data: { content?: string }) =>
		json<Prompt>(`/api/custom-prompts/${id}`, {
			method: 'PATCH',
			headers: { 'Content-Type': 'application/json' },
			body: JSON.stringify(data),
		}),

	delete: (id: string) => fetch(`/api/custom-prompts/${id}`, { method: 'DELETE' }),
};

export const acronymsApi = {
	get: () => json<Acronym[]>('/api/acronyms'),

	checkName: (name: string) => json<{ exists: boolean }>(`/api/acronyms?name=${name}`),

	create: (data: { name: string; description?: string }) =>
		json<Acronym>('/api/acronyms', {
			method: 'POST',
			headers: { 'Content-Type': 'application/json' },
			body: JSON.stringify(data),
		}),

	update: (id: string, data: { name?: string; description?: string }) =>
		json<Acronym>(`/api/acronyms/${id}`, {
			method: 'PATCH',
			headers: { 'Content-Type': 'application/json' },
			body: JSON.stringify(data),
		}),

	delete: (id: string) => fetch(`/api/acronyms/${id}`, { method: 'DELETE' }),
};

/** A Term, ColumnAttribute or SqlAttribute; `term_id` is the Term whose page shows an attribute. */
export type EnrichedNode = { id: string; name: string | null; term_id?: string | null };

export type EnrichedTable = {
	id: string;
	name: string | null;
	schema_id: string | null;
	database_id: string | null;
};

export type EnrichedColumn = EnrichedTable & { table_id: string | null; table_name: string | null };

/** The pages a Supplement's digest enriched, each list ordered by name. */
export type SupplementEnrichment = {
	supplement_id: string;
	terms: EnrichedNode[];
	column_attributes: EnrichedNode[];
	sql_attributes: EnrichedNode[];
	tables: EnrichedTable[];
	columns: EnrichedColumn[];
};

export const supplementsApi = {
	getEnrichments: () =>
		json<{ data: SupplementEnrichment[]; count: number }>('/api/supplements/enrichments'),

	/** The notes on one catalog table (its own, not its columns') or one column. */
	getNotes: (on: { tableId: string } | { columnId: string }) =>
		json<{ data: SupplementNote[]; count: number }>(
			'tableId' in on
				? `/api/supplements/notes?table_id=${encodeURIComponent(on.tableId)}`
				: `/api/supplements/notes?column_id=${encodeURIComponent(on.columnId)}`,
		),

	/** Removes the note from the page of *pageId*, the node that page shows; it stays on its others. */
	removeNote: (id: string, pageId: string) =>
		json<{ data: { id: string } }>(
			`/api/supplements/notes/${encodeURIComponent(id)}?page_id=${encodeURIComponent(pageId)}`,
			{ method: 'DELETE' },
		),
};

export const semanticCompilationApi = {
	get: () => json<{ enabled: boolean }>('/api/configurations/semantic-compilation'),

	getStatus: () =>
		json<{
			calculated: boolean;
			running: boolean;
			last_success_at: string | null;
			last_failure_at: string | null;
		}>('/api/semantic-compilation/status'),

	setEnabled: (enabled: boolean) =>
		json<{ enabled: boolean }>('/api/configurations/semantic-compilation', {
			method: 'PUT',
			headers: { 'Content-Type': 'application/json' },
			body: JSON.stringify({ enabled }),
		}),

	reset: () => json<{ status: string }>('/api/semantic-compilation/reset', { method: 'POST' }),
};

export const distinctValueProbingApi = {
	get: () => json<{ enabled: boolean }>('/api/configurations/distinct-value-probing'),

	setEnabled: (enabled: boolean) =>
		json<{ enabled: boolean }>('/api/configurations/distinct-value-probing', {
			method: 'PUT',
			headers: { 'Content-Type': 'application/json' },
			body: JSON.stringify({ enabled }),
		}),
};

export const piiDetectionApi = {
	get: () => json<{ enabled: boolean }>('/api/configurations/pii-detection'),

	setEnabled: (enabled: boolean) =>
		json<{ enabled: boolean }>('/api/configurations/pii-detection', {
			method: 'PUT',
			headers: { 'Content-Type': 'application/json' },
			body: JSON.stringify({ enabled }),
		}),
};

// Instance-wide "Visualize Query Results" toggle (Settings > Management).
export const visualizationApi = {
	get: (): Promise<ResponseWithError<{ enabled: boolean }>> =>
		requests.get('configurations/visualization'),

	setEnabled: (enabled: boolean): Promise<ResponseWithError<{ enabled: boolean }>> =>
		requests.put('configurations/visualization', { enabled }),
};

// Every registered feature flag (Settings > Management).
export const featureFlagsApi = {
	setEnabled: (
		key: FeatureFlagKey,
		enabled: boolean,
	): Promise<ResponseWithError<{ key: FeatureFlagKey; enabled: boolean }>> =>
		requests.put('configurations/feature-flags', { key, enabled }),
};

// Instance-wide timeout for SQL the text-to-SQL agent runs (Settings > Management).
export const sqlQueryTimeoutApi = {
	get: (): Promise<ResponseWithError<{ seconds: number }>> =>
		requests.get('configurations/sql-query-timeout'),

	set: (seconds: number): Promise<ResponseWithError<{ seconds: number }>> =>
		requests.put('configurations/sql-query-timeout', { seconds }),
};
