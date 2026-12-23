// SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import type { ChartColor } from './types';

/** Named series colors. All AO theme tokens: green is the brand color, the rest are Objects and Status colors. */
export const PALETTE: Record<ChartColor, string> = {
	green: 'var(--color-brand)',
	blue: 'var(--color-obj-database)',
	amber: 'var(--color-warning)',
	red: 'var(--color-error)',
	neutral: 'var(--color-secondary)',
};

/**
 * Series colors, in order. The first four are the named colors; the rest are AO Objects
 * colors, so a chart with many series (one line per salesperson) never repeats a color until
 * it has used ten.
 */
export const CYCLE: string[] = [
	PALETTE.green,
	PALETTE.blue,
	PALETTE.amber,
	PALETTE.red,
	'var(--color-obj-dashboard)',
	'var(--color-obj-column)',
	'var(--color-obj-tag)',
	'var(--color-obj-table)',
	'var(--color-obj-site)',
	PALETTE.neutral,
];

/** Diverging colors for delta charts; gain/loss is also encoded by bar direction. */
export const GAIN = PALETTE.green;
export const LOSS = PALETTE.red;

/**
 * The color for series `index`. Always from the AO list, in order: the agent's own color
 * choice is ignored, so two series never share a color and nothing falls outside the theme.
 */
export function seriesColor(_color: ChartColor | undefined, index: number): string {
	return CYCLE[index % CYCLE.length];
}
