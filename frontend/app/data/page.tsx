// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { Suspense } from 'react';
import { DataWorkspaceSkeleton } from '@/components/dataPage/CatalogListParts';
import { DataWorkspaceView } from '@/components/dataPage';

export default function DataPage() {
	return (
		<Suspense fallback={<DataWorkspaceSkeleton />}>
			<DataWorkspaceView />
		</Suspense>
	);
}
