// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import type { ReactNode } from 'react';
import { Tooltip } from '@nvidia/foundations-react-core';

import { Icon, IconName } from '@/common/icons';
import { TOOLTIP_CLASS } from '@/common/Text';

type InfoHintProps = {
	/** The explanation, shown in a tooltip on hover or focus and used as the button's label. */
	hint: string | string[];
	/**
	 * Richer tooltip content, such as steps; `hint` stays the button's label. Nothing in it may be
	 * interactive: the tooltip closes when the button loses focus, so a keyboard cannot reach a link.
	 */
	content?: ReactNode;
};

/**
 * An "i" icon that holds a subtitle, to sit right of the title it explains. The design
 * system's Info icon: Text/Primary, and on hover a light-green pill with the action green.
 */
export const InfoHint = ({ hint, content }: InfoHintProps) => {
	const text = Array.isArray(hint) ? hint.join(' ') : hint;
	const body =
		content ??
		(Array.isArray(hint) ? (
			<ul className="list-disc space-y-1 pl-4">
				{hint.map((line) => (
					<li key={line}>{line}</li>
				))}
			</ul>
		) : (
			hint
		));
	return (
		<Tooltip slotContent={body} side="bottom" align="start" className={TOOLTIP_CLASS}>
			<button
				type="button"
				aria-label={text}
				className="flex shrink-0 cursor-pointer items-center rounded-full text-body transition-colors hover:bg-action-light-hover hover:text-action focus-visible:bg-action-light-hover focus-visible:text-action focus-visible:outline-2 focus-visible:outline-action"
			>
				<Icon name={IconName.Info} className="h-6 w-6" />
			</button>
		</Tooltip>
	);
};
