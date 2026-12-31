// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import type { NodeType } from '@/components/explorationPage/graph/nodeTypeColors';

/** `kind` is what a Data-layer node is (table, dynamic table, view, materialized view); Terms have none. */
export type Neighbour = { id: string; name: string; kind?: NodeType };

export type DataKind = Extract<NodeType, 'table' | 'view' | 'materializedView' | 'dynamicTable'>;

/** Which Exploration layer a mini-map opens on: Terms as discs, or the Data layer's tables as squares. */
export type MiniMapLayer = 'semantic' | 'data';

export type ExplorationMiniMapProps = {
	/** Where the Exploration graph opens on this object. */
	href: string;
	name: string;
	related: Neighbour[];
	layer?: MiniMapLayer;
	/** The focused object's Data-layer kind. */
	kind?: NodeType;
};

export type MapNodeProps = {
	layer: MiniMapLayer;
	kind?: NodeType;
	x: number;
	y: number;
	r: number;
	name: string;
	active?: boolean;
};

export type DataExplorationMiniMapProps = {
	databaseId: string;
	tableId: string;
	name: string;
	tableType?: string | null;
};
