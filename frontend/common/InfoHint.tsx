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
		className="z-[1000] max-w-[min(360px,90vw)] rounded-lg border border-divider bg-surface-default p-2 text-xs leading-5 text-body shadow-xl"
	>
		<button
			type="button"
			aria-label={hint}
			className="flex shrink-0 cursor-pointer items-center text-secondary transition-colors hover:text-action-fill dark:hover:text-action-fill-hover"
		>
			<Icon name={IconName.Info} className="h-6 w-6" />
		</button>
	</Tooltip>
);
