// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { describe, expect, it } from 'vitest';
import { dateRange, formatCategory } from './renderers/axis';
import { computeDomain, kpiHeadline, niceCeil, tickCount, ticks } from './scale';

describe('niceCeil', () => {
	it('rounds up to a readable bound', () => {
		expect(niceCeil(224_000)).toBe(250_000);
		expect(niceCeil(207_300 * 1.08)).toBe(250_000);
		expect(niceCeil(3)).toBe(3);
		expect(niceCeil(0)).toBe(1);
	});
});

describe('computeDomain', () => {
	it('starts counts at zero', () => {
		expect(computeDomain([10, 40])).toEqual({ min: 0, max: 50 });
	});

	it('zooms a line whose values sit well above zero', () => {
		expect(computeDomain([108, 150, 231], false, true)).toEqual({ min: 100, max: 250 });
	});

	it('does not zoom data that really starts near zero', () => {
		expect(computeDomain([5, 150, 231], false, true).min).toBe(0);
	});

	it('does not zoom bars or percentages', () => {
		expect(computeDomain([102, 231]).min).toBe(0);
		expect(computeDomain([0.4, 0.5], true, true)).toEqual({ min: 0, max: 1 });
	});
});

describe('ticks', () => {
	it('lands every tick on a round number', () => {
		expect(tickCount(0, 250_000)).toBe(5);
		expect(ticks(100, 250)).toEqual([100, 125, 150, 175, 200, 225, 250]);
		expect(ticks(0, 200)).toEqual([0, 50, 100, 150, 200]);
	});
});

describe('formatCategory', () => {
	it('reads ISO dates as words', () => {
		expect(formatCategory('2013-01-01')).toBe('Jan 2013');
		expect(formatCategory('2013-02-01T00:00:00.000')).toBe('Feb 2013');
		expect(formatCategory('2013-01-15')).toBe('15 Jan 2013');
		expect(formatCategory('2013-07')).toBe('Jul 2013');
	});

	it('leaves everything else alone', () => {
		expect(formatCategory('Black and orange tape')).toBe('Black and orange tape');
		expect(formatCategory('2013')).toBe('2013');
		expect(formatCategory('2013-13-01')).toBe('2013-13-01');
	});
});

describe('dateRange', () => {
	it('spans the first and last date', () => {
		expect(dateRange(['2013-01-01', '2014-06-01', '2016-05-01'])).toBe('Jan 2013 – May 2016');
	});

	it('reads one date, or a repeated date, as that date', () => {
		expect(dateRange(['2013-01-01'])).toBe('Jan 2013');
		expect(dateRange(['2013-01-01', '2013-01-01'])).toBe('Jan 2013');
	});

	it('gives no range for anything but dates', () => {
		expect(dateRange([])).toBeUndefined();
		expect(dateRange(['Black tape', 'Blue tape'])).toBeUndefined();
		expect(dateRange(['2013-01-01', 'Blue tape'])).toBeUndefined();
	});
});

describe('kpiHeadline', () => {
	it('shortens a number of a million or more and keeps the exact figure', () => {
		expect(kpiHeadline('4,437,119.20')).toEqual({ text: '4.44M', exact: '4,437,119.20' });
		expect(kpiHeadline('2,000,000')).toEqual({ text: '2M', exact: '2,000,000' });
		expect(kpiHeadline('3,200,000,000')).toEqual({ text: '3.2B', exact: '3,200,000,000' });
	});

	it('puts a dollar sign on both for currency', () => {
		expect(kpiHeadline('4,437,119.20', 'currency')).toEqual({
			text: '$4.44M',
			exact: '$4,437,119.20',
		});
		expect(kpiHeadline('$4,437,119.20')).toEqual({ text: '$4.44M', exact: '$4,437,119.20' });
		expect(kpiHeadline('950.50', 'currency')).toEqual({ text: '$950.50' });
	});

	it('leaves small numbers and text as they are', () => {
		expect(kpiHeadline('12,345')).toEqual({ text: '12,345' });
		expect(kpiHeadline('Archer Lamble')).toEqual({ text: 'Archer Lamble' });
		expect(kpiHeadline('—')).toEqual({ text: '—' });
	});
});
