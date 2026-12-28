// SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import type { PlotBox } from '../geometry';
import { formatTick, ticks } from '../scale';
import type { ValueFormat } from '../types';
import type { Mark } from './types';

const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];

/**
 * Read an ISO date category as words: "2013-01-01" -> "Jan 2013" (the first of a month stands
 * for the month), "2013-01-15" -> "15 Jan 2013", "2013-01" -> "Jan 2013". Anything that is not
 * an ISO date is returned unchanged.
 */
export function formatCategory(text: string): string {
	const match = /^(\d{4})-(\d{2})(?:-(\d{2}))?(?:[T ][\d:.]+(?:Z|[+-]\d{2}:?\d{2})?)?$/.exec(
		text.trim(),
	);
	if (!match) return text;
	const month = Number(match[2]);
	if (month < 1 || month > 12) return text;
	const day = match[3] ? Number(match[3]) : 1;
	return day === 1
		? `${MONTHS[month - 1]} ${match[1]}`
		: `${day} ${MONTHS[month - 1]} ${match[1]}`;
}

/**
 * The span an ordered date axis covers, in words: "Jan 2013 – May 2016". Reads the first and
 * last category, so pass them in axis order. Returns undefined unless both are ISO dates, so a
 * chart over names or numbers gets no range. One date alone, or the same date twice, reads as
 * that date.
 */
export function dateRange(categories: string[]): string | undefined {
	if (categories.length === 0) return undefined;
	const first = categories[0].trim();
	const last = categories[categories.length - 1].trim();
	const from = formatCategory(first);
	const to = formatCategory(last);
	// formatCategory hands non-dates back unchanged, so a changed string means a date.
	if (from === first || to === last) return undefined;
	return from === to ? from : `${from} – ${to}`;
}

/** Truncate a label to `max` characters with an ellipsis. */
export function truncate(text: string, max: number): string {
	return text.length > max ? `${text.slice(0, max - 1)}…` : text;
}

/**
 * Shorten a label to `max` characters by dropping its middle. Long names often differ
 * only at the end (sizes, years), so keeping the tail tells siblings apart where an
 * end cut would show the same text for both.
 */
export function truncateMiddle(text: string, max: number): string {
	if (text.length <= max) return text;
	const keep = max - 1;
	const head = Math.ceil(keep / 2);
	return `${text.slice(0, head).trimEnd()}…${text.slice(text.length - (keep - head)).trimStart()}`;
}

/** Value-axis gridlines + tick labels along the left edge (vertical chart types). */
export function verticalAxis(
	box: PlotBox,
	min: number,
	max: number,
	fmt: ValueFormat,
	unit?: string,
): Mark[] {
	const marks: Mark[] = [];
	const span = max - min || 1;
	for (const value of ticks(min, max)) {
		const y = box.y0 - ((value - min) / span) * box.h;
		marks.push({ kind: 'gridline', x1: box.x0, y1: y, x2: box.x1, y2: y });
		marks.push({
			kind: 'text',
			x: box.x0 - 8,
			y: y + 3.5,
			text: formatTick(value, fmt),
			anchor: 'end',
			variant: 'tick',
		});
	}
	if (unit) {
		marks.push({
			kind: 'text',
			x: box.x0,
			y: box.y1 - 6,
			text: truncate(unit, 22),
			anchor: 'start',
			variant: 'unit',
		});
	}
	return marks;
}

/** Value-axis gridlines + tick labels along the bottom edge (horizontal bar types). */
export function horizontalAxis(box: PlotBox, min: number, max: number, fmt: ValueFormat): Mark[] {
	const marks: Mark[] = [];
	const span = max - min || 1;
	for (const value of ticks(min, max)) {
		const x = box.x0 + ((value - min) / span) * box.w;
		marks.push({ kind: 'gridline', x1: x, y1: box.y1, x2: x, y2: box.y0 });
		marks.push({
			kind: 'text',
			x,
			y: box.y0 + 16,
			text: formatTick(value, fmt),
			anchor: 'middle',
			variant: 'tick',
		});
	}
	return marks;
}
