// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { queryOptions } from '@tanstack/react-query';

import { termsApi } from '@/api/terms';
import type { CertificationStatus } from '@/enums/certification';

export const termQueries = {
	/** A Term's aggregate certification, which the Exploration graph payload does not carry. */
	certification: (termId: string) =>
		queryOptions({
			queryKey: ['terms', termId, 'certification'] as const,
			queryFn: async (): Promise<CertificationStatus> => {
				const res = await termsApi.get(termId);
				if (res.error || !res.data) {
					throw new Error(res.message ?? 'Failed to load the term.');
				}
				return res.data.certification;
			},
			staleTime: 60_000,
		}),
};
