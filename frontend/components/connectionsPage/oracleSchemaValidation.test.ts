// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { describe, expect, it } from 'vitest';
import {
	findOracleSchemaCaseConflict,
	oracleSchemaConflictMessage,
} from './oracleSchemaValidation';

describe('oracleSchemaValidation', () => {
	it('rejects Oracle schema selections that differ only in case', () => {
		expect(findOracleSchemaCaseConflict(['HR', 'hr'])).toEqual(['HR', 'hr']);
		expect(findOracleSchemaCaseConflict(['HR', '"hr"'])).toEqual(['HR', 'hr']);
		expect(findOracleSchemaCaseConflict(['SALES', 'hr', 'HR'])).toEqual(['HR', 'hr']);
		expect(findOracleSchemaCaseConflict(['Σ', 'ς'])).toEqual(['Σ', 'ς']);
		expect(findOracleSchemaCaseConflict(['ß', 'SS'])).toEqual(['SS', 'ß']);

		const message = oracleSchemaConflictMessage(['HR', 'hr']);
		expect(message).toContain('"HR"');
		expect(message).toContain('"hr"');
		expect(message).toContain('differ only in case');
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
