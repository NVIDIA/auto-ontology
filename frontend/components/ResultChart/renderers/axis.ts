// SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import type { PlotBox } from '../geometry';
import { formatTick, ticks } from '../scale';
import type { ValueFormat } from '../types';
import type { Mark } from './types';

const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];

interface IsoDate {
	year: string;
	month: number;
	day: number | null;
	/** "HH:MM", or null when there is no time or it is midnight. */
	time: string | null;
}

function parseIsoDate(text: string): IsoDate | null {
	const match =
		/^(\d{4})-(\d{2})(?:-(\d{2}))?(?:[T ](\d{2}):(\d{2})[\d:.]*(?:Z|[+-]\d{2}:?\d{2})?)?$/.exec(
			text.trim(),
		);
	if (!match) return null;
	const month = Number(match[2]);
	if (month < 1 || month > 12) return null;
	const time =
		match[4] && `${match[4]}:${match[5]}` !== '00:00' ? `${match[4]}:${match[5]}` : null;
	return { year: match[1], month, day: match[3] ? Number(match[3]) : null, time };
}

/**
 * Read the ISO date categories of one axis as words. The format is chosen for the whole axis,
 * because a single label cannot tell a month from its first day: when every date falls on the
 * first of a month the axis is monthly ("Jan 2013"); otherwise each date shows its day
 * ("1 Jan 2013", "15 Jan 2013"), and its time when any date carries one ("18 Dec 2026, 17:00").
 * Anything that is not an ISO date is returned unchanged.
 *
 * `short` is for axis labels, which are cut to 11 characters: an intraday axis drops the year
 * ("18 Dec 17:00"), and the date too when every point falls on the same day ("17:00").
 */
export function formatCategories(texts: string[], short = false): string[] {
	const dates = texts.map(parseIsoDate);
	const parsed = dates.filter((d): d is IsoDate => d != null);
	const intraday = parsed.some((d) => d.time != null);
	const monthly = !intraday && parsed.every((d) => d.day == null || d.day === 1);
	const sameDay =
		parsed.length > 0 &&
		parsed.every(
			(d) =>
				d.year === parsed[0].year && d.month === parsed[0].month && d.day === parsed[0].day,
		);
	return dates.map((d, i) => {
		if (!d) return texts[i];
		const month = `${MONTHS[d.month - 1]} ${d.year}`;
		if (monthly) return month;
		const date = `${d.day ?? 1} ${month}`;
		if (!intraday) return date;
		const time = d.time ?? '00:00';
		if (!short) return `${date}, ${time}`;
		return sameDay ? time : `${d.day ?? 1} ${MONTHS[d.month - 1]} ${time}`;
	});
}

/**
 * The span an ordered date axis covers, in words: "Jan 2013 – May 2016". Reads the first and
 * last category, so pass them in axis order. Returns undefined unless both are ISO dates, so a
 * chart over names or numbers gets no range. One date alone, or the same date twice, reads as
 * that date.
 */
export function dateRange(categories: string[]): string | undefined {
	if (categories.length === 0) return undefined;
	const first = categories[0];
	const last = categories[categories.length - 1];
	// Read as the whole axis is, so the range uses the format its labels do.
	const words = formatCategories(categories);
	const from = words[0];
	const to = words[words.length - 1];
	// Non-dates come back unchanged, padding included, so a changed string means a date.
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
