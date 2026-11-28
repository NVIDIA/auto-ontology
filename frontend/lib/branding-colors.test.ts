// SPDX-License-Identifier: Apache-2.0

import { describe, expect, it } from 'vitest';
import { automaticForeground, contrastRatio, hexColor } from './branding-colors';

describe('branding colors', () => {
	it('accepts six-digit hex colors and rejects invalid CSS values', () => {
		expect(hexColor('#76B900')).toBe('#76B900');
		expect(hexColor('#abc')).toBeNull();
		expect(hexColor('red; color: white')).toBeNull();
		expect(hexColor(undefined)).toBeNull();
	});

	it.each([
		['#ffffff', '#000000'],
		['#000000', '#ffffff'],
		['#76b900', '#000000'],
		['#007aff', '#000000'],
		['#6c33f0', '#ffffff'],
	])('chooses readable text for %s', (background, expected) => {
		const foreground = automaticForeground(background);
		expect(foreground).toBe(expected);
		expect(contrastRatio(background, foreground)).toBeGreaterThanOrEqual(4.5);
	});

	it('reports a low contrast ratio for white text on bright blue', () => {
		expect(contrastRatio('#007aff', '#ffffff')).toBeCloseTo(4.02, 2);
	});
});
