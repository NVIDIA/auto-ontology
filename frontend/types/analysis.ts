// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

export type CustomAnalysis = {
	id: string;
	/** A user id or a group id. Null when the analysis is unassigned. */
	owner_id?: string | null;
	/** ISO timestamp the analysis was saved. */
	created?: string | null;
	name: string;
	description: string;
	sql: string;
};

export type PqlAnalysis = {
	id: string;
	/** A user id or a group id. Null when the analysis is unassigned. */
	owner_id?: string | null;
	/** ISO timestamp the analysis was saved. */
	created?: string | null;
	name: string;
	description: string;
	pql: string;
};
