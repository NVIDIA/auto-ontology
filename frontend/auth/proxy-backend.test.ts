// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { afterEach, describe, expect, it, vi } from 'vitest';
import { proxyToBackend } from './proxy-backend';

afterEach(() => vi.unstubAllGlobals());

const upload = (body: ReadableStream<Uint8Array>): Request =>
	new Request('http://app.test/api/documents?replace=true', {
		method: 'POST',
		headers: { 'Content-Type': 'multipart/form-data; boundary=x' },
		body,
		duplex: 'half',
	} as RequestInit);

describe('proxyToBackend with streamBody', () => {
	it('sends the first bytes on before the last have arrived', async () => {
		let source!: ReadableStreamDefaultController<Uint8Array>;
		const body = new ReadableStream<Uint8Array>({
			start: (controller) => {
				source = controller;
			},
		});
		const received: number[] = [];
		vi.stubGlobal('fetch', async (target: string, init: RequestInit) => {
			expect(new URL(target).pathname + new URL(target).search).toBe(
				'/api/documents?replace=true',
			);
			expect(new Headers(init.headers).get('content-type')).toContain('boundary=x');
			const reader = (init.body as ReadableStream<Uint8Array>).getReader();
			received.push((await reader.read()).value?.length ?? 0);
			// Only now does the client send the rest: a buffering proxy would never get here.
			source.enqueue(new Uint8Array(2));
			source.close();
			received.push((await reader.read()).value?.length ?? 0);
			return Response.json({ data: {} }, { status: 202 });
		});

		const answer = proxyToBackend(upload(body), { userId: 'u', streamBody: true });
		source.enqueue(new Uint8Array(3));

		expect((await answer).status).toBe(202);
		expect(received).toEqual([3, 2]);
	});

	it('answers with a reason when the connection breaks', async () => {
		vi.stubGlobal('fetch', () => Promise.reject(new TypeError('fetch failed')));
		const answer = await proxyToBackend(upload(new Blob(['x']).stream()), {
			streamBody: true,
		});
		expect(answer.status).toBe(502);
		expect((await answer.json()).detail).toContain('connection was lost');
	});
});
