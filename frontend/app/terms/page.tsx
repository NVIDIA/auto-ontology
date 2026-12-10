// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { Suspense } from 'react';
import { TermsLoadingSkeleton, TermsView } from '@/components/termsPage';

export default function TermsPage() {
	return (
		<Suspense
			fallback={
				<div className="flex h-full w-full flex-col bg-surface-default dark:bg-surface-system">
					<div className="flex-1 px-6 py-6">
						<TermsLoadingSkeleton />
					</div>
				</div>
			}
		>
			<TermsView />
		</Suspense>
	);
}
