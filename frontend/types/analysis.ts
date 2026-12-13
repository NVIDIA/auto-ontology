// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

export type CustomAnalysis = {
	id: string;
	name: string;
	description: string;
	sql: string;
	/** A user id or a group id; the creator owns an analysis. Null reads as unassigned. */
	owner_id?: string | null;
	created?: string | null;
	modified?: string | null;
	created_by?: string | null;
	modified_by?: string | null;
};

export type PqlAnalysis = {
	id: string;
	name: string;
	description: string;
	pql: string;
	/** A user id or a group id; the creator owns an analysis. Null reads as unassigned. */
	owner_id?: string | null;
	created?: string | null;
	modified?: string | null;
	created_by?: string | null;
	modified_by?: string | null;
};

/** One analysis as the Analyses page shows it, SQL or PQL alike. */
export type AnalysisItem = {
	id: string;
	name: string;
	description: string;
	/** The SQL or the PQL. */
	code: string;
	ownerId: string | null;
	createdBy: string | null;
	modified: string | null;
};
