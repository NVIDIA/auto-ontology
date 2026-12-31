// SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import type { PlotBox } from '../geometry';
import type { ChartSpec, ValueFormat } from '../types';

/** A single primitive drawing instruction. Renderers emit these; the shell maps them to SVG. */
export type Mark =
	| { kind: 'gridline'; x1: number; y1: number; x2: number; y2: number }
	| {
			kind: 'rect';
			x: number;
			y: number;
			width: number;
			height: number;
			color: string;
			tip: string;
			/** Index of the series this mark belongs to, for hover focus. */
			series?: number;
	  }
	| {
			kind: 'path';
			d: string;
			variant: 'line' | 'area';
			color: string;
			series?: number;
			/** For one series that crosses zero: where zero and the plot edges are, so the part above
			 * zero is drawn in the gain color and the part below it in the loss color. */
			split?: { zeroY: number; top: number; bottom: number };
	  }
	| { kind: 'dot'; cx: number; cy: number; color: string; tip: string; series?: number }
	| {
			kind: 'text';
			x: number;
			y: number;
			text: string;
			anchor: 'start' | 'middle' | 'end';
			variant: 'tick' | 'cat' | 'value' | 'unit';
			/** Degrees to rotate about (x, y); negative tilts the text up to the right. */
			rotate?: number;
	  };

/** Everything a renderer needs; domain and colors are resolved once by the shell. */
export interface RenderInput {
	spec: ChartSpec;
	box: PlotBox;
	min: number;
	max: number;
	colors: string[];
	fmt: ValueFormat;
}

export type Renderer = (input: RenderInput) => Mark[];
