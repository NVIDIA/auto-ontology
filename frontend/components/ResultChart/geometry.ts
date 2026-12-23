// SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import type { ChartSpec } from './types';

/** Default SVG viewBox width, used until the card's real width is measured. */
export const CHART_WIDTH = 760;
export const PAD = { l: 54, r: 18, t: 18, b: 60 } as const;
/** Horizontal-bar charts label only the bottom axis, so they need far less room below the plot. */
export const PAD_B_HORIZONTAL = 20;

/** The inner plotting rectangle (axes excluded) for a given height and gutters. */
export interface PlotBox {
	x0: number;
	x1: number;
	y0: number;
	y1: number;
	w: number;
	h: number;
}

export function plotBox(
	height: number,
	padLeft: number = PAD.l,
	padRight: number = PAD.r,
	padBottom: number = PAD.b,
	width: number = CHART_WIDTH,
): PlotBox {
	return {
		x0: padLeft,
		x1: width - padRight,
		y0: height - padBottom,
		y1: PAD.t,
		w: width - padLeft - padRight,
		h: height - padBottom - PAD.t,
	};
}

/** Horizontal-bar charts grow with row count; every other type has a fixed height. */
export function chartHeight(spec: ChartSpec): number {
	if (spec.type === 'hbar' || spec.type === 'delta') {
		return Math.max(110, Math.min(1400, PAD.t + PAD_B_HORIZONTAL + spec.data.length * 32));
	}
	// Several lines or bar groups on one plot need room to be told apart.
	if (spec.series.length >= 3 && (spec.type === 'line' || spec.type === 'area')) return 440;
	return 308;
}

/** Project a value onto the vertical axis (y grows downward). */
export function projectY(value: number, box: PlotBox, min: number, max: number): number {
	const span = max - min || 1;
	return box.y0 - ((value - min) / span) * box.h;
}

/** Project a value onto the horizontal axis. */
export function projectX(value: number, box: PlotBox, min: number, max: number): number {
	const span = max - min || 1;
	return box.x0 + ((value - min) / span) * box.w;
}
