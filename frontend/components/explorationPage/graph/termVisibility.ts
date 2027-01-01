// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import type { NodeType } from './nodeTypeColors';

/** A term filter applies to the term itself and to nodes with that known owner. */
export const isTermExcluded = (
	termId: string | undefined,
	matchingTermIds: ReadonlySet<string> | null,
): boolean => termId != null && matchingTermIds != null && !matchingTermIds.has(termId);

/** An attribute's own ID is not part of the term filter; its owner's ID is. */
export const isExcludedByTermFilter = (
	nodeId: string,
	{ kind, ownerTermId }: { kind: NodeType; ownerTermId?: string },
	visibleTermIds: ReadonlySet<string> | null,
): boolean => isTermExcluded(kind === 'term' ? nodeId : ownerTermId, visibleTermIds);
