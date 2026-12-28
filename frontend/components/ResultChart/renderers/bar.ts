// SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { projectY } from '../geometry';
import { toNumber } from '../parse';
import { formatValueFull } from '../scale';
import { formatCategories, truncate, verticalAxis } from './axis';
import type { Mark, RenderInput } from './types';

/**
 * Vertical bars, single-series or grouped. Bars rise from a zero baseline (or
 * the axis minimum when data dips negative); single-series bars carry a value
 * label, grouped bars rely on the legend and tooltip.
 */
export function renderBar({ spec, box, min, max, colors, fmt }: RenderInput): Mark[] {
	const marks: Mark[] = verticalAxis(box, min, max, fmt);
	const raw = spec.data.map((row) => String(row[spec.x.key] ?? ''));
	const cats = formatCategories(raw);
	const axisCats = formatCategories(raw, true);
	const baselineY = projectY(Math.max(min, 0), box, min, max);
	const band = box.w / Math.max(cats.length, 1);
	const seriesCount = spec.series.length;
	const groupWidth = band * 0.8;
	const barWidth = groupWidth / seriesCount;

	cats.forEach((cat, i) => {
		const center = box.x0 + band * i + band / 2;
		spec.series.forEach((series, si) => {
			const value = toNumber(spec.data[i][series.key]);
			if (value == null) return;
			const x = center - (barWidth * seriesCount) / 2 + barWidth * si;
			const y = projectY(value, box, min, max);
			const tip = `${cat}${seriesCount > 1 ? ` · ${series.label ?? series.key}` : ''}: ${formatValueFull(value, fmt)}`;
			marks.push({
				kind: 'rect',
				x,
				y: Math.min(y, baselineY),
				width: Math.max(seriesCount > 1 ? barWidth - 2 : barWidth, 1),
				height: Math.max(Math.abs(baselineY - y), 0.5),
				color: colors[si],
				tip,
				series: si,
			});
		});
	});

	const step = cats.length <= 10 ? 1 : Math.ceil(cats.length / 8);
	const labelLimit = cats.length <= 6 ? 16 : 11;
	axisCats.forEach((cat, i) => {
		if (i % step !== 0) return;
		marks.push({
			kind: 'text',
			x: box.x0 + band * i + band / 2,
			y: box.y0 + 22,
			text: cat === raw[i] ? truncate(cat, labelLimit) : cat,
			anchor: 'end',
			variant: 'cat',
			rotate: -50,
		});
	});

	return marks;
}
