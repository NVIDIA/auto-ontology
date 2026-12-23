// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { InfoHint } from '@/common/InfoHint';

type SectionTitleWithInfoProps = {
	title: string;
	/** Explains the section: shown in a tooltip from an Info icon to the right of the title. */
	hint: string;
	className?: string;
};

/** A settings section title with its description tucked into an "i" tooltip beside it. */
export const SectionTitleWithInfo = ({
	title,
	hint,
	className = '',
}: SectionTitleWithInfoProps) => (
	<div className={`mb-3 flex items-center gap-1 ${className}`}>
		<h2 className="text-base font-semibold text-heading">{title}</h2>
		<InfoHint hint={hint} />
	</div>
);
