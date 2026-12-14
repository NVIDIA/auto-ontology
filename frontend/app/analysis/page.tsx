// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { notFound } from 'next/navigation';
import { Suspense } from 'react';
import { AnalysisView } from '@/components/analysisPage';
import { SkeletonCard } from '@/common/Skeleton';
import { getAnalysisFlags } from '@/lib/server/analysisFlags';

export default async function AnalysisPage() {
	// Read on the server so the page renders with the right tabs on first paint.
	const { customAnalysisEnabled, pqlAnalysisEnabled } = await getAnalysisFlags();
	// Neither kind is on: there is no Analysis page.
	if (!customAnalysisEnabled && !pqlAnalysisEnabled) notFound();
	return (
		<Suspense
			fallback={
				<div className="flex h-full w-full flex-col bg-surface-default dark:bg-surface-system">
					<div className="flex-1 px-6 py-6">
						<SkeletonCard rows={4} />
					</div>
				</div>
			}
		>
			<AnalysisView
				customAnalysisEnabled={customAnalysisEnabled}
				pqlAnalysisEnabled={pqlAnalysisEnabled}
			/>
		</Suspense>
	);
}
