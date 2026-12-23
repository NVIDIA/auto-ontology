// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/** The "View in Exploration" card: a Term with its related Terms, or a table or view. */
export type SidePanelExploration = { kind: 'exploration' } & (
	| { termId: string; termName: string; related: { id: string; name: string }[] }
	| { tableId: string; databaseId: string; tableName: string; tableType?: string | null }
);

export type DistributiveOmit<T, K extends keyof T> = T extends unknown ? Omit<T, K> : never;
