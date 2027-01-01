// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import type { TermAttributeKind } from '@/types/exploration';
import type { NodeType } from './nodeTypeColors';

const MAX_BULK_REVEAL_NODES = 500;

/** A capped graph counts as large until filters narrow the nodes actually on the canvas. */
export const isBulkRevealAvailable = (
	visibleParentCount: number,
	hasMoreNodes?: boolean,
	isNarrowed = false,
): boolean => (!hasMoreNodes || isNarrowed) && visibleParentCount <= MAX_BULK_REVEAL_NODES;

export const isTermAttributeKind = (kind: string): kind is TermAttributeKind =>
	kind === 'columnAttribute' || kind === 'sqlAttribute';

/** Making a kind visible in the legend cannot opt it into loading on every term. */
export const canAutoRevealAttributes = (
	kind: TermAttributeKind,
	settingsKinds: ReadonlySet<TermAttributeKind>,
	hiddenKinds: ReadonlySet<NodeType>,
): boolean => settingsKinds.has(kind) && !hiddenKinds.has(kind);
