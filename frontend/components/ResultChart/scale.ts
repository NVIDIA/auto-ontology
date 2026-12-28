// SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import type { ValueFormat } from './types';

/**
 * Round a positive value up to a "nice" axis bound (1, 1.5, 2, 2.5, 3, 4, 5, 6, 8 x 10^n),
 * so axes end on readable numbers without leaving a bar floating in empty space.
 */
export function niceCeil(value: number): number {
	if (!Number.isFinite(value) || value <= 0) return 1;
	const exponent = Math.pow(10, Math.floor(Math.log10(value)));
	const mantissa = value / exponent;
	const nice = [1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10].find((step) => mantissa <= step) ?? 10;
	return nice * exponent;
}

/**
 * Compute a sensible [min, max] domain for a set of values. Non-negative data
 * gets a 0 baseline (the natural reading for counts / amounts / probabilities)
 * and a nice upper bound with a little headroom; data that dips negative gets
 * nice bounds on both sides. `percent` data already in 0-1 is pinned to 0-1.
 */
export function computeDomain(
	values: number[],
	percent = false,
	zoom = false,
): { min: number; max: number } {
	const finite = values.filter((v) => Number.isFinite(v));
	if (finite.length === 0) return { min: 0, max: 1 };
	const lo = Math.min(...finite);
	const hi = Math.max(...finite);

	// A plain line shows movement, not size: when its values sit well above zero, the axis closes
	// in on them instead of starting at 0. Callers ask for this only for lines that are not
	// shaded: a filled area reads as a quantity, so it keeps the 0 baseline.
	if (zoom && !percent && lo > 0 && hi > lo && (hi - lo) / hi < 0.6) return zoomDomain(lo, hi);

	if (percent && lo >= 0 && hi <= 1) return { min: 0, max: 1 };

	if (lo >= 0) {
		return { min: 0, max: hi > 0 ? niceCeil(hi * 1.08) : 1 };
	}
	return {
		min: -niceCeil(-lo * 1.08),
		max: hi > 0 ? niceCeil(hi * 1.08) : 0,
	};
}

/** A [min, max] hugging [lo, hi] on round numbers, four tick intervals apart. */
function zoomDomain(lo: number, hi: number): { min: number; max: number } {
	const pad = (hi - lo) * 0.03;
	const magnitude = Math.pow(10, Math.floor(Math.log10((hi - lo) / 6)));
	for (const unit of [1, 2, 2.5, 5, 10, 20, 25, 50, 100]) {
		const step = unit * magnitude;
		const min = Math.max(0, Math.floor((lo - pad) / step) * step);
		const max = Math.ceil((hi + pad) / step) * step;
		// Rounding can leave a candidate that misses the data when the values differ by only a few
		// floating-point units; such a one is skipped, and the fallback below holds the data.
		if (max > min && min <= lo && max >= hi && (max - min) / step <= 6) return { min, max };
	}
	return { min: 0, max: niceCeil(hi * 1.08) };
}

/** How many equal intervals (3 to 6) put every tick on a round number; 4 when none does. */
export function tickCount(min: number, max: number): number {
	for (const count of [4, 5, 6, 3]) {
		const step = (max - min) / count;
		if (!(step > 0)) break;
		const mantissa = step / Math.pow(10, Math.floor(Math.log10(step)));
		if ([1, 2, 2.5, 5, 10].some((m) => Math.abs(mantissa - m) < 1e-9)) return count;
	}
	return 4;
}

/** Evenly-spaced tick values across [min, max] (inclusive of both ends). */
export function ticks(min: number, max: number, count = tickCount(min, max)): number[] {
	if (!(max > min) || count < 1) return [min];
	const step = (max - min) / count;
	return Array.from({ length: count + 1 }, (_, i) => min + step * i);
}

function localeNumber(value: number, maxFractionDigits = 2): string {
	return value.toLocaleString('en-US', {
		maximumFractionDigits: Number.isInteger(value) ? 0 : maxFractionDigits,
	});
}

/** One decimal place, with a trailing ".0" stripped (11.5 -> "11.5", 11.0 -> "11"). */
function oneDecimal(value: number): string {
	const text = value.toFixed(1);
	return text.endsWith('.0') ? text.slice(0, -2) : text;
}

/** 11463 -> "11.5K", 1_200_000 -> "1.2M", 2e9 -> "2B"; < 1000 falls back to a plain number. */
export function compactNumber(value: number): string {
	if (!Number.isFinite(value)) return '–';
	const abs = Math.abs(value);
	const sign = value < 0 ? '-' : '';
	if (abs >= 1e9) return `${sign}${oneDecimal(abs / 1e9)}B`;
	if (abs >= 1e6) return `${sign}${oneDecimal(abs / 1e6)}M`;
	if (abs >= 1e3) return `${sign}${oneDecimal(abs / 1e3)}K`;
	return localeNumber(value);
}

/** Format a value for an axis tick / label, per the spec's `y.format` (compact for space). */
export function formatValue(value: number, format: ValueFormat = 'number'): string {
	if (!Number.isFinite(value)) return '–';
	switch (format) {
		case 'percent': {
			const pct = value * 100;
			return `${Number.isInteger(pct) ? pct.toFixed(0) : pct.toFixed(1)}%`;
		}
		case 'compact':
			return compactNumber(value);
		case 'currency':
			return `$${compactNumber(value)}`;
		default:
			return localeNumber(value);
	}
}

/** 4_437_119.2 -> "4.44M": two decimals, trailing zeros dropped, for a headline number. */
function headlineCompact(abs: number): string {
	const [divisor, suffix] = abs >= 1e9 ? [1e9, 'B'] : abs >= 1e6 ? [1e6, 'M'] : [1e3, 'K'];
	return `${Number((abs / divisor).toFixed(2))}${suffix}`;
}

/**
 * A headline number a reader can scan. A value of a million or more is shortened ("4,437,119.20"
 * -> "4.44M") and the exact figure is handed back to show beneath it; anything smaller, or
 * anything that is not a number, comes back as given. A currency format, or a "$" already on the
 * value, puts "$" in front of both.
 */
export function kpiHeadline(raw: string, format?: ValueFormat): { text: string; exact?: string } {
	// Both "-$950" and "$-950" are read: the signs are taken off independently.
	const negative = /^\s*(-\s*\$?|\$\s*-)/.test(raw);
	const cleaned = raw.trim().replace(/[$,]/g, '').replace(/^-/, '');
	const n = Number(cleaned);
	if (cleaned === '' || !Number.isFinite(n)) return { text: raw };
	const money = format === 'currency' || raw.includes('$');
	const prefix = money ? '$' : '';
	const sign = negative && n !== 0 ? '-' : '';
	const plain = raw.trim().replace(/^[-$\s]+/, '');
	if (n < 1e6) return { text: money ? `${sign}${prefix}${plain}` : raw };
	return {
		text: `${sign}${prefix}${headlineCompact(n)}`,
		exact: `${sign}${prefix}${plain}`,
	};
}

/**
 * Format a value for an axis tick. Large plain numbers are compacted so they fit
 * the axis gutter ("2,000,000,000" -> "2B"); every other format defers to
 * {@link formatValue} (currency already compacts, percent stays short).
 */
export function formatTick(value: number, format: ValueFormat = 'number'): string {
	if (format === 'number' && Math.abs(value) >= 10000) return compactNumber(value);
	return formatValue(value, format);
}

/** Format the exact value (never abbreviated) for hover tooltips, in the best human-readable form. */
export function formatValueFull(value: number, format: ValueFormat = 'number'): string {
	if (!Number.isFinite(value)) return '–';
	switch (format) {
		case 'percent': {
			const pct = value * 100;
			return `${pct.toLocaleString('en-US', { maximumFractionDigits: 2 })}%`;
		}
		case 'currency':
			return value.toLocaleString('en-US', { style: 'currency', currency: 'USD' });
		default:
			return localeNumber(value);
	}
}
