// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

export const mcpResource = (): string => {
	const publicUrl = process.env.AUTO_ONTOLOGY_MCP_PUBLIC_URL?.replace(/\/+$/, '');
	if (publicUrl) return `${publicUrl}/mcp`;
	if (process.env.NEXT_PHASE === 'phase-production-build') return 'https://mcp.invalid/mcp';
	return 'http://localhost:3003/mcp';
};
