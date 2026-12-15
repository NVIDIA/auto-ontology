// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { pageQuery, requests } from './requests';
import type { PqlAnalysis } from '@/types/analysis';
import type { ApiPagedResponse, PageParams, ResponseWithCount, ResponseWithError } from './types';

/** One page of the list: `count` is this page, `total` every match. */
type ListResult = ResponseWithCount<PqlAnalysis[]> & { total: number };
type ListResponse = ApiPagedResponse<PqlAnalysis[]>;

export type PqlAnalysesListParams = PageParams & {
	/** Case-insensitive substring filter on the analysis name. */
	query?: string;
	/** What to order by. The server breaks ties by name, then id. */
	sortBy?: 'name' | 'created' | 'modified' | 'created_by';
	/** For `created_by`: user and group ids already ordered by name, which the server orders by. */
	creatorOrder?: string[];
	descending?: boolean;
	/** Only analyses owned by any of these user or group ids. */
	filterOwnerIds?: string[];
	/** Only analyses created by any of these user ids. */
	filterCreatorIds?: string[];
};

export type PqlAnalysisCreatePayload = {
	name: string;
	description: string;
	pql: string;
};

type CreateResponse = ResponseWithError<{ data: PqlAnalysis }>;
type UpdateResponse = ResponseWithError<{ data: PqlAnalysis }>;
type DeleteResponse = ResponseWithError<{ data: { id: string } }>;

export const pqlAnalyses = {
	list: (params?: PqlAnalysesListParams): Promise<ListResponse> =>
		requests.get<ListResult>('pql-analyses', {
			...(params?.query ? { query: params.query } : {}),
			...(params?.sortBy ? { sort_by: params.sortBy } : {}),
			...(params?.descending ? { descending: true } : {}),
			...(params?.sortBy === 'created_by' && params.creatorOrder?.length
				? { creator_order: params.creatorOrder }
				: {}),
			...(params?.filterOwnerIds?.length ? { filter_owner_ids: params.filterOwnerIds } : {}),
			...(params?.filterCreatorIds?.length
				? { filter_creator_ids: params.filterCreatorIds }
				: {}),
			...pageQuery(params),
		}),
	create: (payload: PqlAnalysisCreatePayload): Promise<CreateResponse> =>
		requests.post<{ data: PqlAnalysis }>('pql-analyses', payload),
	update: (id: string, payload: PqlAnalysisCreatePayload): Promise<UpdateResponse> =>
		requests.put<{ data: PqlAnalysis }>(`pql-analyses/${encodeURIComponent(id)}`, payload),
	delete: (id: string): Promise<DeleteResponse> =>
		requests.delete<{ data: { id: string } }>(`pql-analyses/${encodeURIComponent(id)}`),
};
