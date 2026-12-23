// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { Tooltip } from '@nvidia/foundations-react-core';

import { Icon, IconName } from '@/common/icons';

type InfoHintProps = {
	/** The explanation, shown in a tooltip on hover or focus and used as the button's label. */
	hint: string;
};

/** An "i" icon that holds a subtitle, to sit right of the title it explains. */
export const InfoHint = ({ hint }: InfoHintProps) => (
	<Tooltip
		slotContent={hint}
		side="bottom"
		align="start"
		className="z-[1000] max-w-[min(360px,90vw)] rounded-lg border border-zinc-200 bg-white p-2 text-xs leading-5 text-body shadow-xl dark:border-zinc-700 dark:bg-zinc-800 dark:text-zinc-300"
	>
		<button
			type="button"
			aria-label={hint}
			className="flex shrink-0 cursor-pointer items-center text-secondary transition-colors hover:text-heading dark:hover:text-zinc-100"
		>
			<Icon name={IconName.Info} className="h-6 w-6" />
		</button>
	</Tooltip>
);
