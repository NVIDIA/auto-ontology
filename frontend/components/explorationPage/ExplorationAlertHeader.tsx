// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { Icon, IconName } from '@/common/icons';

/**
 * The design system's "AO-IL Alerts Headers" strip: a full-width notice under the system
 * header, with a semibold label followed by its detail.
 */
export const ExplorationAlertHeader = ({ label, text }: { label: string; text: string }) => (
	<div
		role="status"
		className="absolute inset-x-0 top-0 z-30 flex items-center gap-1 overflow-hidden bg-surface-notification px-5 py-2 shadow-[0_1px_0_0_var(--color-divider)]"
	>
		<Icon name={IconName.Info} className="h-6 w-6 shrink-0 text-body" aria-hidden />
		<p className="text-xs leading-[18px] text-body">
			<span className="font-semibold">{label} </span>
			{text}
		</p>
	</div>
);
