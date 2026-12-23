// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import type { ReactNode } from 'react';
import { InfoHint } from '@/common/InfoHint';

type SettingsSectionProps = {
	title: string;
	/** Explains the section: shown in a tooltip from an Info icon beside the title. */
	hint?: string;
	/** A control on the right of the title row, such as the section's main button. */
	action?: ReactNode;
	children: ReactNode;
	/** Layout of the content area, e.g. `flex flex-col gap-4`. */
	bodyClassName?: string;
};

/**
 * The box every settings page groups its content in: a 20px-padded card with
 * rounded corners and a stroke, a title row (title, optional "i" tooltip, and
 * an optional action on the right), then the content.
 */
export const SettingsSection = ({
	title,
	hint,
	action,
	children,
	bodyClassName,
}: SettingsSectionProps) => (
	<section className="rounded-lg border border-[#e9eaea] bg-white p-5 dark:border-[#2e2e33] dark:bg-[#18181b]">
		<div className="mb-3 flex min-h-9 items-center justify-between gap-4">
			<div className="flex min-w-0 items-center gap-1">
				<h2 className="text-base font-semibold text-heading">{title}</h2>
				{hint ? <InfoHint hint={hint} /> : null}
			</div>
			{action}
		</div>
		<div className={bodyClassName}>{children}</div>
	</section>
);
