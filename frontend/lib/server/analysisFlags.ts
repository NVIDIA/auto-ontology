// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { isFlagEnabled } from '@/lib/configurations';

/**
 * Which kinds of saved analysis exist: SQL ones follow `custom_analysis_enabled`,
 * PQL ones (examples for Kumo predictions) follow `kumo_prediction_enabled`.
 * With neither on there is nothing to show on the Analysis page.
 */
export async function getAnalysisFlags(): Promise<{
	customAnalysisEnabled: boolean;
	pqlAnalysisEnabled: boolean;
}> {
	const [customAnalysisEnabled, pqlAnalysisEnabled] = await Promise.all([
		isFlagEnabled('custom_analysis_enabled'),
		isFlagEnabled('kumo_prediction_enabled'),
	]);
	return { customAnalysisEnabled, pqlAnalysisEnabled };
}
