// SPDX-License-Identifier: Apache-2.0

import { readFileSync } from 'node:fs';
import { expect, test } from 'vitest';
import { tools } from '../components/settings/integration-guides';
import type { OpenApiDocument } from '../types/openapi';
import {
	openApiDescription,
	openApiParameterDescription,
	openApiRequestBodyDescription,
} from './openapi-localization';

const spec: OpenApiDocument = JSON.parse(
	readFileSync(
		new URL('../public/agent-resources/auto-ontology-api.json', import.meta.url),
		'utf8',
	),
);

test.each(['en', 'zh-CN', 'ja'] as const)(
	'covers MCP cards and the published OpenAPI UI in %s',
	(locale) => {
		const ids = new Set<string>();
		for (const [path, methods] of Object.entries(spec.paths)) {
			for (const [method, operation] of Object.entries(methods)) {
				const id = operation?.operationId;
				if (!operation || !id) continue;
				ids.add(id);
				expect(openApiDescription(locale, id), id).toBeTruthy();

				const runnable =
					method === 'get' ||
					(method === 'post' &&
						['/api/chat/completions', '/api/question-entity-coverage'].includes(path));
				if (!runnable) continue;
				for (const parameter of operation.parameters ?? []) {
					if (!['path', 'query'].includes(parameter.in)) continue;
					expect(
						openApiParameterDescription(locale, id, parameter.in, parameter.name),
						`${id} ${parameter.name}`,
					).toBeTruthy();
				}
				if (operation.requestBody)
					expect(openApiRequestBodyDescription(locale, id), id).toBeTruthy();
			}
		}

		for (const [name, en, zh, ja, operations] of tools) {
			expect({ en, 'zh-CN': zh, ja }[locale], name).toBeTruthy();
			for (const id of operations) expect(ids.has(id), id).toBe(true);
		}
	},
);

test('operation-specific help reflects the actual effect', () => {
	expect(
		openApiParameterDescription('en', 'post_api_chat_cancel', 'query', 'conversation_id'),
	).toContain('stop');
	expect(
		openApiParameterDescription('en', 'get_api_chat_watch', 'query', 'conversation_id'),
	).toContain('follow');
	expect(
		openApiParameterDescription(
			'en',
			'post_api_semantic_compilation_reset',
			'query',
			'database_name',
		),
	).toContain('every database');
	expect(
		openApiParameterDescription('en', 'get_api_tables_schema_id_', 'query', 'database_name'),
	).toContain('compatibility');
});
