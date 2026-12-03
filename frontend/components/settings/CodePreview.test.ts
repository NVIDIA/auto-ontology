// SPDX-License-Identifier: Apache-2.0
import { expect, test } from 'vitest';
import { formatJson } from './CodePreview';

test('formatting keeps the original JSON keys and numeric literals', () => {
	const draft = '{"id":12345678901234567890,"id":1e-800,"value":[true,null]}';
	const formatted = formatJson(draft);
	expect(formatted).toContain('\n  "id": 12345678901234567890,');
	expect(formatted).toContain('\n  "id": 1e-800,');
	expect(JSON.parse(formatted)).toEqual(JSON.parse(draft));
});

test('invalid drafts cannot be replaced by partially formatted JSON', () => {
	expect(() => formatJson('{"id":')).toThrow();
});
