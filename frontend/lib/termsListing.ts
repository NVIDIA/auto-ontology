// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import type { TermFilters } from '@/types/termsListing';

export const EMPTY_TERM_FILTERS: TermFilters = {
	ownerIds: [],
	certifications: [],
	tagIds: [],
};

export const hasActiveFilters = (filters: TermFilters): boolean =>
	filters.ownerIds.length > 0 || filters.certifications.length > 0 || filters.tagIds.length > 0;
