// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { ImportExportView } from './ImportExportView';

export default function ImportExportSettingsPage() {
	return (
		<main className="min-h-0 min-w-0 flex-1 overflow-y-auto bg-surface-system px-7 pt-[100px] pb-6 sm:px-10 sm:pb-7">
			<div className="mx-auto w-full max-w-[900px]">
				<ImportExportView />
			</div>
		</main>
	);
}
