// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { describe, expect, it } from 'vitest';
import {
	findOracleSchemaCaseConflict,
	oracleSchemaConflictMessage,
	unicodeCasefold,
} from './oracleSchemaValidation';

describe('unicodeCasefold', () => {
	it('matches Python str.casefold() for ASCII, Unicode C+F, and astral code points', () => {
		expect(unicodeCasefold('I')).toBe('i');
		expect(unicodeCasefold('\u0131')).toBe('\u0131');
		expect(unicodeCasefold('\u0130')).toBe('i\u0307');
		expect(unicodeCasefold('HR')).toBe('hr');
		expect(unicodeCasefold('hr')).toBe('hr');
		expect(unicodeCasefold('Σ')).toBe('σ');
		expect(unicodeCasefold('ς')).toBe('σ');
		expect(unicodeCasefold('AΣ')).toBe('aσ');
		expect(unicodeCasefold('ß')).toBe('ss');
		expect(unicodeCasefold('ẞ')).toBe('ss');
		expect(unicodeCasefold('SS')).toBe('ss');
		expect(unicodeCasefold('ﬁ')).toBe('fi');
		expect(unicodeCasefold('FI')).toBe('fi');
		expect(unicodeCasefold('Ꭰ')).toBe('Ꭰ');
		expect(unicodeCasefold('ꭰ')).toBe('Ꭰ');
		expect(unicodeCasefold('\u{10400}')).toBe('\u{10428}');
	});
});

describe('oracleSchemaValidation', () => {
	it('rejects Oracle schema selections that differ only in case', () => {
		expect(findOracleSchemaCaseConflict(['HR', 'hr'])).toEqual(['HR', 'hr']);
		expect(findOracleSchemaCaseConflict(['HR', '"hr"'])).toEqual(['HR', 'hr']);
		expect(findOracleSchemaCaseConflict(['SALES', 'hr', 'HR'])).toEqual(['HR', 'hr']);
		expect(findOracleSchemaCaseConflict(['Σ', 'ς'])).toEqual(['Σ', 'ς']);
		expect(findOracleSchemaCaseConflict(['AΣ', 'aς'])).toEqual(['AΣ', 'aς']);
		expect(findOracleSchemaCaseConflict(['ß', 'SS'])).toEqual(['SS', 'ß']);
		expect(findOracleSchemaCaseConflict(['ẞ', 'ss'])).toEqual(['ss', 'ẞ']);
		expect(findOracleSchemaCaseConflict(['ﬁ', 'FI'])).toEqual(['FI', 'ﬁ']);
		expect(findOracleSchemaCaseConflict(['İ', 'i\u0307'])).toEqual(['i\u0307', 'İ']);
		expect(findOracleSchemaCaseConflict(['Ꭰ', 'ꭰ'])).toEqual(['Ꭰ', 'ꭰ']);
		expect(findOracleSchemaCaseConflict(['\u{10400}', '\u{10428}'])).toEqual([
			'\u{10400}',
			'\u{10428}',
		]);

		const message = oracleSchemaConflictMessage(['HR', 'hr']);
		expect(message).toContain('"HR"');
		expect(message).toContain('"hr"');
		expect(message).toContain('differ only in case');
	});

	it('accepts Latin capital I (U+0049) alongside dotless i (U+0131)', () => {
		expect(findOracleSchemaCaseConflict(['I', 'ı'])).toBeNull();
		expect(findOracleSchemaCaseConflict(['I', '"ı"'])).toBeNull();
		expect(findOracleSchemaCaseConflict(['i', 'ı'])).toBeNull();
		expect(oracleSchemaConflictMessage(['I', 'ı'])).toBeNull();
	});

	it('allows either case-distinct schema on its own', () => {
		expect(findOracleSchemaCaseConflict(['HR'])).toBeNull();
		expect(findOracleSchemaCaseConflict(['hr'])).toBeNull();
		expect(findOracleSchemaCaseConflict(['"hr"'])).toBeNull();
		expect(findOracleSchemaCaseConflict(['Σ'])).toBeNull();
		expect(findOracleSchemaCaseConflict(['ς'])).toBeNull();
		expect(oracleSchemaConflictMessage(['HR'])).toBeNull();
		expect(oracleSchemaConflictMessage(['hr'])).toBeNull();
	});

	it('allows non-colliding schemas, empty selections, and exact duplicates', () => {
		expect(findOracleSchemaCaseConflict([])).toBeNull();
		expect(findOracleSchemaCaseConflict(['HR', 'SALES'])).toBeNull();
		expect(findOracleSchemaCaseConflict(['HR', 'HR'])).toBeNull();
	});
});
