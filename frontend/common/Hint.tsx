// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

'use client';

import type { ReactNode } from 'react';
import { Tooltip } from '@nvidia/foundations-react-core';

import { TOOLTIP_CLASS } from '@/common/Text';

/** The app tooltip for a control's hint, in place of the browser's native `title`. */
export const Hint = ({ text, children }: { text: string; children: ReactNode }) =>
	text === '' ? (
		<>{children}</>
	) : (
		<Tooltip slotContent={text} side="bottom" align="start" className={TOOLTIP_CLASS}>
			{children}
		</Tooltip>
	);
