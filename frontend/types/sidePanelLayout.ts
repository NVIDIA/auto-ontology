// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import type { ReactNode } from 'react';

export type SidePanelLayoutProps = {
	panel: ReactNode;
	/** Icon-only rail shown under the expand button while collapsed. */
	collapsedPanel?: ReactNode;
	children: ReactNode;
	panelAriaLabel?: string;
	expandAriaLabel?: string;
	collapseAriaLabel?: string;
	className?: string;
	defaultCollapsed?: boolean;
	expandedWidthClass?: string;
	collapsedWidthClass?: string;
	/** Adds the design system's drag bar on the panel's right edge to resize it. */
	resizable?: boolean;
	minWidth?: number;
	maxWidth?: number;
};
