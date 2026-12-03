// SPDX-License-Identifier: Apache-2.0
'use client';

import { useMemo } from 'react';
import hljs from 'highlight.js/lib/core';
import json from 'highlight.js/lib/languages/json';
import yaml from 'highlight.js/lib/languages/yaml';
import python from 'highlight.js/lib/languages/python';
import javascript from 'highlight.js/lib/languages/javascript';
import rust from 'highlight.js/lib/languages/rust';
import bash from 'highlight.js/lib/languages/bash';
import sql from 'highlight.js/lib/languages/sql';
import { applyEdits, format } from 'jsonc-parser';

const grammars = { json, yaml, python, javascript, rust, bash, sql };
for (const [name, grammar] of Object.entries(grammars)) hljs.registerLanguage(name, grammar);

export const languages = {
	json: 'JSON',
	yaml: 'YAML',
	python: 'Python',
	javascript: 'Node.js / JavaScript',
	rust: 'Rust',
	bash: 'Shell',
	sql: 'SQL',
};

export function formatJson(text: string): string {
	JSON.parse(text);
	return applyEdits(
		text,
		format(text, undefined, { insertSpaces: true, tabSize: 2, eol: '\n' }),
	).trim();
}

export const CodePreview = ({ text, language }: { text: string; language: string }) => {
	const markup = useMemo(
		() => (Object.hasOwn(grammars, language) ? hljs.highlight(text, { language }).value : null),
		[text, language],
	);
	return (
		<pre className="agent-code-preview">
			{markup === null ? (
				<code>{text}</code>
			) : (
				<code dangerouslySetInnerHTML={{ __html: markup }} />
			)}
		</pre>
	);
};
